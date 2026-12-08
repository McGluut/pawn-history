"""Load exactly reconstructed Pawn weights from either supported packing format."""

import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import zstandard as zstd

from pawn_features import Model, bf16


MAX_CHECKPOINT_BYTES = 1_996_117
FRAME_LENGTHS = struct.Struct('<7I')


def header_end(data):
    size, = struct.unpack_from('<Q', data)
    end = 8 + size
    if end > len(data):
        raise ValueError('Truncated checkpoint header')
    return end


def tensors(data, end):
    return {key: entry for key, entry in json.loads(data[8:end]).items() if key != '__metadata__'}


def plane_count(dtype):
    if dtype == 'BF16':
        return 2
    if dtype == 'F32':
        return 4
    raise ValueError(f'Unsupported Pawn tensor {dtype}')


def decode_tensor(planes, dtype):
    if dtype == 'BF16':
        exponent = planes[0].astype('uint16')
        sign_mantissa = planes[1].astype('uint16')
        return ((exponent << 7) | (sign_mantissa & 127) | ((sign_mantissa & 128) << 8)).astype('<u2').tobytes()
    return np.stack(planes, axis=-1).tobytes()


def decode_interleaved(payload):
    transformed = zstd.ZstdDecompressor().decompress(payload, max_output_size=MAX_CHECKPOINT_BYTES)
    end = header_end(transformed)
    raw = bytearray(transformed)
    for entry in tensors(transformed, end).values():
        left, right = (end + offset for offset in entry['data_offsets'])
        dtype = entry['dtype']
        planes = np.frombuffer(transformed[left:right], dtype='u1').reshape(plane_count(dtype), -1)
        raw[left:right] = decode_tensor(planes, dtype)
    return bytes(raw)


def read_frames(payload):
    sizes = FRAME_LENGTHS.unpack_from(payload)
    if FRAME_LENGTHS.size + sum(sizes) != len(payload):
        raise ValueError('Incorrect packed Pawn frame lengths')
    pools = []
    offset = FRAME_LENGTHS.size
    total_raw = 0
    decoder = zstd.ZstdDecompressor()
    for size in sizes:
        frame = payload[offset:offset + size]
        size_raw = zstd.frame_content_size(frame)
        if size_raw < 0 or total_raw + size_raw > MAX_CHECKPOINT_BYTES:
            raise ValueError('Invalid Pawn frame content size')
        pool = decoder.decompress(frame, max_output_size=MAX_CHECKPOINT_BYTES, allow_extra_data=False)
        if len(pool) != size_raw:
            raise ValueError('Incorrect Pawn frame content size')
        pools.append(pool)
        offset += size
        total_raw += size_raw
    return pools


def decode_separate(payload):
    header, *pools = read_frames(payload)
    end = header_end(header)
    if end != len(header):
        raise ValueError('Incorrect length of the Pawn header frame')
    raw = bytearray(header)
    cursors = [0] * len(pools)
    for entry in tensors(header, end).values():
        left, right = (end + offset for offset in entry['data_offsets'])
        dtype = entry['dtype']
        width = plane_count(dtype)
        if left != len(raw) or right < left or (right - left) % width:
            raise ValueError('Incorrect Pawn tensor offsets')
        count = (right - left) // width
        indices = range(2) if width == 2 else range(2, 6)
        planes = []
        for index in indices:
            if cursors[index] + count > len(pools[index]):
                raise ValueError('Truncated Pawn tensor frame')
            planes.append(np.frombuffer(pools[index], dtype='u1', count=count, offset=cursors[index]))
            cursors[index] += count
        raw.extend(decode_tensor(planes, dtype))
    if cursors != [len(pool) for pool in pools]:
        raise ValueError('Unused bytes in a Pawn tensor frame')
    return bytes(raw)


def unpack_weights(payload, expected_hash, version=1):
    if version == 1:
        raw = decode_interleaved(payload)
    elif version == 2:
        raw = decode_separate(payload)
    else:
        raise ValueError(f'Unsupported Pawn packing version {version}')
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError('Decoded checkpoint SHA-256 does not match the pinned original')
    return raw


class PackedModel(Model):
    """Use exactly Pawn's layers and move head with decoded weights in memory."""

    def __init__(self, base, round_bf16=False):
        base = Path(base)
        self.cfg = json.loads(base.with_suffix('.json').read_bytes())
        metadata = json.loads(base.with_suffix('.pack.json').read_bytes())
        payload = base.with_suffix('.st.zst').read_bytes()
        if hashlib.sha256(payload).hexdigest() != metadata['packed_sha256']:
            raise ValueError('Packed checkpoint SHA-256 does not match its manifest')
        raw = unpack_weights(payload, metadata['original_sha256'], metadata['version'])
        end = header_end(raw)
        weights = {}
        for key, entry in tensors(raw, end).items():
            left, right = (end + offset for offset in entry['data_offsets'])
            if entry['dtype'] == 'BF16':
                values = (np.frombuffer(raw[left:right], dtype='<u2').astype('uint32') << 16).view('float32')
            else:
                values = np.frombuffer(raw[left:right], dtype='<f4')
            weights[key] = values.reshape(entry['shape'])
        self.w = weights
        self.round = bf16 if round_bf16 else lambda z: z
