"""WDC plan step 1.4: few-shot pool (3 examples per category, from train_large minus dev).

Usage: python scripts/make_wdc_fewshot.py
Writes data/fewshot/wdc-pave.json (raw values) and data/fewshot/wdc-pave-norm.json (same ids, normalised
values). Selection = `data.select_fewshot` greedy attribute coverage on the extraction records (seed 42).
Output value per attribute = first gold value (target_scores key order) or "n/a".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402

K = 3


def _example(rec: dict) -> dict:
    return {
        "id": rec["id"],
        "title": rec["title"],
        "description": rec["description"],
        "output": {a: (v[0] if v else "n/a") for a, v in rec["gold"].items()},
    }


def main() -> None:
    dev = data.load_dev_ids("wdc-pave")
    ext = [r for r in data.load_split("train", "wdc-pave") if r["id"] not in dev]
    norm = {r["id"]: r for r in data.load_split("train", "wdc-pave-norm")}
    schema = data.load_schema("wdc-pave")
    chosen = data.select_fewshot(ext, schema, k_min=K, k_max=K)
    for ds, recs_of in (("wdc-pave", lambda r: r), ("wdc-pave-norm", lambda r: norm[r["id"]])):
        cats = {c: [_example(recs_of(r)) for r in rs] for c, rs in chosen.items()}
        payload = {"dataset": ds, "seed": 42, "source_split": "train_large minus dev", "k_per_category": K,
                   "categories": cats}
        path = data.DATA_DIR / "fewshot" / f"{ds}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", path.relative_to(ROOT))
    for c, rs in chosen.items():
        covered = {a for r in rs for a, v in r["gold"].items() if v}
        assert not {r["id"] for r in rs} & dev
        print(c, [r["id"] for r in rs], "coverage", f"{len(covered)}/{len(schema[c])}",
              "chars", [len(r["text"]) for r in rs])


if __name__ == "__main__":
    main()
