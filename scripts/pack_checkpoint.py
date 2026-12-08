"""Create exact Pawn policy-only archives without changing any policy tensor."""

import argparse
import json
import struct
import sys

import numpy as np
import zstandard as zstd

from fetch_checkpoint import EXPECTED, ORIGINAL, ROOT, checked

sys.path.insert(0, str(ROOT))

from packed_pawn import FRAME_LENGTHS, header_end, plane_count, tensors, unpack_weights


PROJECTED = "f48d153d60282ea3d828adf5352d5795c5905c9e61ae51ae11a2cdd5875a496d"
PACKED = {
    1: "79224a08d6809b40c758fad966a3f8fc921f5f960c2a380cc942cde9ad5d82db",
    2: "b2cfa4bf41c729959b73da97a2ffb601ed030764baf43c09124dd0cf47435884",
}
VALUE_HEAD = {f"v{layer}.{field}" for layer in (1, 2, 3) for field in ("weight", "bias")}


def project(raw):
    end = header_end(raw)
    directory = json.loads(raw[8:end])
    if not VALUE_HEAD <= directory.keys():
        raise ValueError("The pinned checkpoint has an unexpected value head")
    body = bytearray()
    projected = {}
    for key, entry in directory.items():
        if key == "__metadata__":
            projected[key] = entry
        elif key not in VALUE_HEAD:
            left, right = entry["data_offsets"]
            offset = len(body)
            body.extend(raw[end + left:end + right])
            projected[key] = entry | {"data_offsets": [offset, len(body)]}
    header = json.dumps(projected, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + body


def byte_planes(storage, width):
    if width == 2:
        value = storage.view("<u2")
        planes = [(value >> 7) & 255, (value & 127) | ((value >> 8) & 128)]
    else:
        planes = storage.reshape(-1, width).T
    return [plane.astype("u1").tobytes() for plane in planes]


def pack(raw, version):
    end = header_end(raw)
    encoder = zstd.ZstdCompressor(level=19, threads=0)
    interleaved = [raw[:end]]
    pools = [[raw[:end]], [], [], [], [], [], []]
    for entry in tensors(raw, end).values():
        left, right = (end + offset for offset in entry["data_offsets"])
        storage = np.frombuffer(raw[left:right], dtype="u1")
        width = plane_count(entry["dtype"])
        planes = byte_planes(storage, width)
        if version == 1:
            interleaved.extend(planes)
        else:
            for pool, plane in zip(pools[1:3] if width == 2 else pools[3:7], planes, strict=True):
                pool.append(plane)
    if version == 1:
        return encoder.compress(b"".join(interleaved))
    frames = [encoder.compress(b"".join(pool)) for pool in pools]
    return FRAME_LENGTHS.pack(*(len(frame) for frame in frames)) + b"".join(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=PACKED, default=2)
    version = parser.parse_args().version
    original_hash = EXPECTED[".safetensors"][0]
    raw = checked(ORIGINAL.with_suffix(".safetensors").read_bytes(), original_hash, "upstream weights")
    config = checked(ORIGINAL.with_suffix(".json").read_bytes(), EXPECTED[".json"][0], "upstream config")
    projected = checked(project(raw), PROJECTED, "projected weights")
    payload = checked(pack(projected, version), PACKED[version], f"v{version} packed weights")
    if unpack_weights(payload, PROJECTED, version) != projected:
        raise ValueError("Packed checkpoint did not round-trip")

    base = ROOT / "weights" / f"v{version}" / "pawn-1m"
    base.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": version,
        "packed_sha256": PACKED[version],
        "original_sha256": PROJECTED,
        "source_original_sha256": original_hash,
    }
    base.with_suffix(".json").write_bytes(config)
    base.with_suffix(".pack.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    base.with_suffix(".st.zst").write_bytes(payload)
    print(f"Verified v{version} package ({len(payload):,} bytes) and exact policy round-trip")


if __name__ == "__main__":
    main()
