"""Download the ExtractGPT OA-Mine splits (Apache-2.0) at a pinned commit.

Usage: python scripts/download_data.py [--dataset oa-mine|wdc-pave] [--force]

Tries urllib (with truststore, so the macOS keychain / corporate CA is used) and
falls back to `curl -L`, which uses the system trust store. Writes the pinned SHA
and file checksums to data/raw/oa-mine/SOURCE.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.helpers.data import EXTRACTGPT_COMMIT, RAW_DIR, SPLITS  # noqa: E402

REPO = "wbsg-uni-mannheim/ExtractGPT"
BASE_URL = f"https://raw.githubusercontent.com/{REPO}/{EXTRACTGPT_COMMIT}/data/processed_datasets/oa-mine"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path) -> str:
    try:
        import truststore

        truststore.inject_into_ssl()
        with urllib.request.urlopen(url, timeout=60) as r:
            dest.write_bytes(r.read())
        return "urllib+truststore"
    except Exception as e:  # noqa: BLE001 - fall back to curl on any failure
        print(f"  urllib failed ({type(e).__name__}: {e}); falling back to curl", file=sys.stderr)
        subprocess.run(["curl", "-sSfL", "-o", str(dest), url], check=True)
        return "curl"


WDC_REPO = "wbsg-uni-mannheim/wdc-pave"
# main as of 2026-11-09 (GET /repos/wbsg-uni-mannheim/wdc-pave/commits/main); no LICENSE file -> research use,
# raw files stay git-ignored.
WDC_COMMIT = "66a4cfd75087353d05471ae452a1a4a1fc9075af"
WDC_FOLDERS = {
    "ext": "wdc_with_all_attributes",
    "norm": "wdc_with_all_attributes_normalized",
    "norm37": "wdc_normalized",
}
WDC_SPLITS = ("train", "train_large", "test")


def download_wdc(force: bool) -> None:
    root = RAW_DIR.parent / "wdc-pave"
    meta = {"repo": WDC_REPO, "commit": WDC_COMMIT, "license": "none published", "folders": WDC_FOLDERS, "files": {}}
    for key, folder in WDC_FOLDERS.items():
        (root / key).mkdir(parents=True, exist_ok=True)
        for split in WDC_SPLITS:
            dest = root / key / f"{split}.jsonl"
            url = f"https://raw.githubusercontent.com/{WDC_REPO}/{WDC_COMMIT}/data/processed_datasets/{folder}/{split}.jsonl"
            method = "cached"
            if force or not dest.exists():
                print(f"Downloading {url}")
                method = _fetch(url, dest)
            n_lines = sum(1 for line in dest.open() if line.strip())
            meta["files"][f"{key}/{split}.jsonl"] = {"url": url, "sha256": _sha256(dest), "lines": n_lines, "via": method}
            print(f"  {dest.relative_to(ROOT)}: {n_lines} lines")
    (root / "SOURCE.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {(root / 'SOURCE.json').relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="oa-mine", choices=["oa-mine", "wdc-pave"])
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = ap.parse_args()
    if args.dataset == "wdc-pave":
        return download_wdc(args.force)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"repo": REPO, "commit": EXTRACTGPT_COMMIT, "license": "Apache-2.0", "files": {}}
    for split in SPLITS:
        dest = RAW_DIR / f"{split}.jsonl"
        url = f"{BASE_URL}/{split}.jsonl"
        method = "cached"
        if args.force or not dest.exists():
            print(f"Downloading {url}")
            method = _fetch(url, dest)
        n_lines = sum(1 for line in dest.open() if line.strip())
        meta["files"][dest.name] = {"url": url, "sha256": _sha256(dest), "lines": n_lines, "via": method}
        print(f"  {dest.relative_to(ROOT)}: {n_lines} lines")
    (RAW_DIR / "SOURCE.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {(RAW_DIR / 'SOURCE.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
