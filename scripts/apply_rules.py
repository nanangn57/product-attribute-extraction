"""WDC plan step 1.11: apply the frozen rule normaliser to a saved extraction prediction file.

Usage: python scripts/apply_rules.py results/predictions/wdc-pave/<method>.jsonl [--out PATH]
Writes results/predictions/wdc-pave-norm/<method>__rules.jsonl (CPU only, no model inference). Each row keeps the
original fields and gets `pred` = normalised values, `pred_raw` = the extraction values, `how` (per attribute),
`normalizer_version`, `dataset` = "wdc-pave-norm" and `normalizer_ms` (time spent normalising that product).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import normalize_rules as NR  # noqa: E402

OUT_DIR = ROOT / "results" / "predictions" / "wdc-pave-norm"


def apply_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        t0 = time.perf_counter()
        pred, how = {}, {}
        for attr, v in r["pred"].items():
            pred[attr], how[attr] = NR.normalize(r["category"], attr, v)
        out.append({**r, "pred_raw": r["pred"], "pred": pred, "how": how, "dataset": "wdc-pave-norm",
                    "normalizer_version": NR.NORMALIZER_VERSION,
                    "normalizer_ms": round((time.perf_counter() - t0) * 1000, 4)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_file")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    src = Path(a.pred_file)
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = apply_rows(rows)
    dest = Path(a.out) if a.out else OUT_DIR / f"{src.stem}__rules.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"wrote {dest} ({len(out)} rows, normalizer {NR.NORMALIZER_VERSION})")


if __name__ == "__main__":
    main()
