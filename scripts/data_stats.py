"""Plan steps 1.2 + 1.4: verify OA-Mine format/counts, write results/metrics/data_stats.{csv,md},
and generate data/fewshot/oa-mine.json (seed 42).

Usage: python scripts/data_stats.py [--dataset wdc-pave]   (wdc-pave -> scripts/wdc_data_stats.py)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402

EXPECTED = {"test": {"offers": 491, "pairs": 2451}, "train": {"offers": 1452, "pairs": 7360}}


def main() -> None:
    if "--dataset" in sys.argv:
        if sys.argv[sys.argv.index("--dataset") + 1] != "wdc-pave":
            raise SystemExit("--dataset must be oa-mine (default) or wdc-pave")
        from scripts.wdc_data_stats import main as wdc_main
        return wdc_main()
    data.write_schema()
    schema = data.load_schema()
    rows = []
    for split in data.SPLITS:
        raw = data.load_raw(split)
        recs = data.load_split(split)
        raw_pairs = sum(len(r["target_scores"]) for r in raw)
        literal_na = sum(1 for r in raw for v in r["target_scores"].values() for k in v if k.strip().lower() == "n/a")
        multi = sum(1 for r in raw for v in r["target_scores"].values() if len(v) > 1)
        ws = sum(1 for r in raw for v in r["target_scores"].values() for k in v if k != k.strip())
        attrs = {(r["category"], a) for r in raw for a in r["target_scores"]}
        rows.append(
            {
                "split": split,
                "offers": len(raw),
                "gold_pairs": data.gold_pairs(recs),
                "raw_pairs": raw_pairs,
                "literal_na_values": literal_na,
                "multi_value_pairs": multi,
                "values_with_edge_whitespace": ws,
                "category_attr_pairs": len(attrs),
                "distinct_attr_names": len({a for _, a in attrs}),
                "categories": len({r["category"] for r in raw}),
                "avg_attrs_per_offer": round(raw_pairs / len(raw), 2),
                "absent_slots(schema-gold)": sum(1 for r in recs for v in r["gold"].values() if not v),
            }
        )
    df = pd.DataFrame(rows)

    titles = {s: {r["title"].strip().lower() for r in data.load_split(s)} for s in data.SPLITS}
    dup_within = {s: len(data.load_split(s)) - len(titles[s]) for s in data.SPLITS}
    overlap = {
        "train&test": len(titles["train"] & titles["test"]),
        "train_0.2&test": len(titles["train_0.2"] & titles["test"]),
        "train_0.2-not-in-train": len(titles["train_0.2"] - titles["train"]),
    }
    df["duplicate_titles_within_split"] = df["split"].map(dup_within)
    out = ROOT / "results" / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "data_stats.csv", index=False)

    per_cat = []
    for split in ("train", "test"):
        c = Counter(r["category"] for r in data.load_split(split))
        for cat in schema:
            per_cat.append({"split": split, "category": cat, "offers": c[cat], "schema_attrs": len(schema[cat])})
    pc = pd.DataFrame(per_cat).pivot(index="category", columns="split", values="offers")
    pc["schema_attrs"] = pd.Series({c: len(a) for c, a in schema.items()})

    problems = []
    for split, exp in EXPECTED.items():
        got = df.set_index("split").loc[split]
        if got["offers"] != exp["offers"] or got["gold_pairs"] != exp["pairs"]:
            problems.append(f"{split}: got {got['offers']}/{got['gold_pairs']}, expected {exp['offers']}/{exp['pairs']}")
    n_pairs = sum(len(a) for a in schema.values())
    if n_pairs != 115 or len(schema) != 10:
        problems.append(f"schema has {n_pairs} (category, attribute) pairs / {len(schema)} categories, expected 115 / 10")

    md = ["# OA-Mine data stats", "", f"ExtractGPT commit `{data.EXTRACTGPT_COMMIT}`", "", df.to_markdown(index=False), "",
          "Title overlap (case-insensitive exact): " + json.dumps(overlap), "",
          pc.to_markdown(), "", "Discrepancies vs plan: " + ("; ".join(problems) if problems else "none"), ""]
    (out / "data_stats.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    fs = data.select_fewshot(data.load_split("train"), schema)
    payload = {
        "dataset": data.DATASET,
        "seed": 42,
        "source_split": "train",
        "categories": {
            cat: [
                {"id": r["id"], "title": r["title"], "output": {a: (v[0] if v else data.NA) for a, v in r["gold"].items()}}
                for r in recs
            ]
            for cat, recs in fs.items()
        },
    }
    data.FEWSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.FEWSHOT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for cat, recs in fs.items():
        cov = {a for r in recs for a, v in r["gold"].items() if v}
        print(f"fewshot {cat}: {len(recs)} examples, covers {len(cov)}/{len(schema[cat])} attrs")


if __name__ == "__main__":
    main()
