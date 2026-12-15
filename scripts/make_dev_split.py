"""Wave 2: carve the 10% dev split from OA-Mine train (seed 42, stratified by category).

Usage: python scripts/make_dev_split.py [--dataset oa-mine|wdc-pave]
WDC-PAVE: 10% of train_large, stratified by category and grouped by cluster_id / identical title,
seed 42, shared by wdc-pave and wdc-pave-norm. Few-shot examples are chosen afterwards from train minus dev.
Writes data/splits/oa-mine_dev_ids.json. Few-shot examples (data/fewshot/oa-mine.json) and train
records with a duplicated title are never put in dev. Use `src.helpers.data.load_partition("train_minus_dev"
| "dev" | "test")` to load the partitions.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.helpers import data  # noqa: E402


def main_wdc() -> None:
    ds = "wdc-pave"
    train = data.load_split("train", ds)
    dev_ids = data.make_dev_ids_grouped(train)
    dev_set = set(dev_ids)
    dev = [r for r in train if r["id"] in dev_set]
    rest = [r for r in train if r["id"] not in dev_set]
    test = data.load_split("test", ds)
    key = data._title_key
    checks = {
        "dev_clusters_in_train_minus_dev": len({r["cluster_id"] for r in dev} & {r["cluster_id"] for r in rest}),
        "dev_titles_in_train_minus_dev": len({key(r["title"]) for r in dev} & {key(r["title"]) for r in rest}),
        "dev_clusters_in_test": len({r["cluster_id"] for r in dev} & {r["cluster_id"] for r in test}),
    }
    if checks["dev_clusters_in_train_minus_dev"] or checks["dev_titles_in_train_minus_dev"]:
        raise SystemExit(f"dev split leak: {checks}")
    per_cat, train_cat = Counter(r["category"] for r in dev), Counter(r["category"] for r in train)
    out = {
        "dataset": ds, "shared_with": ["wdc-pave", "wdc-pave-norm"], "source_split": "train_large",
        "frac": data.DEV_FRAC, "seed": data.DEV_SEED, "stratify": "category",
        "rule": "per category whole groups (same cluster_id or identical title) from a seeded shuffle until "
                "round(frac*n) records",
        "n_dev": len(dev), "n_train_minus_dev": len(rest), "dev_gold_pairs": data.gold_pairs(dev),
        "per_category": {c: {"dev": per_cat[c], "train": train_cat[c]} for c in sorted(train_cat)},
        "checks": checks, "ids": dev_ids,
    }
    path = data.dev_split_path(ds)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "ids"}, indent=2))
    print(f"wrote {path.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="oa-mine", choices=["oa-mine", "wdc-pave"])
    if ap.parse_args().dataset == "wdc-pave":
        return main_wdc()
    train = data.load_split("train")
    fewshot_ids = {ex["id"] for exs in data.load_fewshot().values() for ex in exs}
    dev_ids = data.make_dev_ids(train, fewshot_ids)
    by_id = {r["id"]: r for r in train}
    dev = [by_id[i] for i in dev_ids]
    test_titles = {r["title"].strip().lower() for r in data.load_split("test")}

    per_cat = Counter(r["category"] for r in dev)
    train_cat = Counter(r["category"] for r in train)
    checks = {
        "fewshot_in_dev": len(fewshot_ids & set(dev_ids)),
        "dev_titles_in_test": sum(r["title"].strip().lower() in test_titles for r in dev),
        "dev_titles_in_train_minus_dev": len(
            {r["title"].strip().lower() for r in dev}
            & {r["title"].strip().lower() for r in train if r["id"] not in set(dev_ids)}
        ),
    }
    if checks["fewshot_in_dev"] or checks["dev_titles_in_train_minus_dev"]:
        raise SystemExit(f"dev split leak: {checks}")
    out = {
        "dataset": data.DATASET,
        "source_split": "train",
        "frac": data.DEV_FRAC,
        "seed": data.DEV_SEED,
        "stratify": "category",
        "rule": "per category round(frac*n) from id-sorted, seeded-shuffled train records; "
                "few-shot examples and duplicated train titles excluded",
        "n_dev": len(dev),
        "n_train_minus_dev": len(train) - len(dev),
        "dev_gold_pairs": data.gold_pairs(dev),
        "per_category": {c: {"dev": per_cat[c], "train": train_cat[c]} for c in sorted(train_cat)},
        "checks": checks,
        "ids": dev_ids,
    }
    path = data.dev_split_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "ids"}, indent=2))
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
