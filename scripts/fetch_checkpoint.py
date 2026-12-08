"""Fetch the pinned MIT-licensed Pawn checkpoint and verify it before saving."""

import hashlib
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "https://huggingface.co/d3xvn/pawn/resolve/9ea0dd5fe91b95b2cb8b1cb8b7960c6a2f23a616"
ORIGINAL = ROOT / "weights" / "upstream" / "pawn-1m"
EXPECTED = {
    ".safetensors": ("330720d3a321d8572cc6a805634c88c74c4cfb7fa348c944172b60c9a516f16e", 1_996_117),
    ".json": ("87589ba07bb5fc78ebcff84e733775c2bb1501ffff36d7957f1a8b6493b10098", 154),
}


def checked(data, expected_hash, label):
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 mismatch for {label}")
    return data


def main():
    ORIGINAL.parent.mkdir(parents=True, exist_ok=True)
    for suffix, (digest, size) in EXPECTED.items():
        path = ORIGINAL.with_suffix(suffix)
        if path.is_file():
            checked(path.read_bytes(), digest, path.name)
        else:
            with urlopen(f"{UPSTREAM}/weights/{path.name}", timeout=30) as response:
                data = checked(response.read(size + 1), digest, path.name)
            path.write_bytes(data)
        print(f"Verified {path.relative_to(ROOT)} ({size:,} bytes)")


if __name__ == "__main__":
    main()
