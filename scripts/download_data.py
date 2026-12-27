"""Download Curated BUSI from Zenodo and verify every file against its published checksum.

Usage:
  uv run python scripts/download_data.py            # into data/curated_busi/
"""

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pinkscan.config import DATASET  # noqa: E402

RECORD_API = "https://zenodo.org/api/records/" + DATASET["doi"].rsplit(".", 1)[-1]
CHUNK = 1 << 20


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def download(url: str, target: Path, expected_checksum: str) -> None:
    """Stream ``url`` to ``target`` and check it against Zenodo's "algo:hex" checksum."""
    algorithm, expected = expected_checksum.split(":", 1)
    digest = hashlib.new(algorithm)
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
        while chunk := response.read(CHUNK):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != expected:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch for {target.name}")
    tmp.replace(target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "curated_busi")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    record = fetch_json(RECORD_API)
    metadata = record["metadata"]
    print(f"{metadata['title']} (version {metadata.get('version', '-')})")
    (args.out / "zenodo_record.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    for entry in record["files"]:
        target = args.out / entry["key"]
        if not target.exists():
            print(f"Downloading {entry['key']} ({entry['size'] / 1e6:.1f} MB)...")
            download(entry["links"]["self"], target, entry["checksum"])
        if zipfile.is_zipfile(target):
            with zipfile.ZipFile(target) as archive:
                archive.extractall(args.out)
    print(f"Done: {args.out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
