"""Score a prediction JSONL and write per-method metrics CSVs (plan step 2.3 + Wave 2 additions).

Usage:
    python scripts/evaluate.py results/predictions/oa-mine/<run>.jsonl
        [--split test|dev|train_minus_dev] [--name RUN]
        [--bootstrap] [--compare results/predictions/oa-mine/<other>.jsonl]
        [--exclude-train-dups] [--n-resamples 1000] [--seed 42]

Prediction JSONL schema: see src/README.md ({id, category, title, pred, parse_failed, latency_s, ...}).

WDC-PAVE (additive): `--dataset wdc-pave|wdc-pave-norm [--split test|dev]` scores against the extraction / normalised gold and
writes results/metrics/wdc_<run>_{accuracy,per_category,per_attribute,per_operation,length_buckets,gold_location}.csv. Views:
ext70 / ext37 (dataset wdc-pave) and norm70 / norm37 (wdc-pave-norm); 37 = the 37 normalisable attributes (~ paper view).
Modes exact (casefold), exact_cs (case-sensitive, primary for the normalised track) and fuzzy; protocols schema and extractgpt
(identical on WDC). Scoring an extraction file with --dataset wdc-pave-norm and no rules is the identity diagnostic.

Writes results/metrics/<run>_{accuracy,per_category,buckets,sensitivity}.csv (run = file stem, plus
"_<split>" when the split is not test) and, with --compare, <run>_vs_<other>_compare.csv.
- Both match modes (exact, fuzzy@90) and both protocols (schema, extractgpt); fuzzy threshold
  sensitivity (80/85/90/95) goes to sensitivity.csv.
- --bootstrap adds a 95% paired-bootstrap CI over products (f1_ci_low/high) to accuracy.csv.
- --compare: paired bootstrap of F1(run) - F1(other) on the same resampled products (implies --bootstrap).
- --exclude-train-dups (test only): adds rows with subset="no_train_dup", i.e. without the 3 test
  products whose title also appears in train (case-insensitive exact). Default rows are subset="all".
- accuracy.csv also carries coverage (n_missing_preds) and, when the JSONL has them, the
  parse-failure rate and the invalid-attribute rate (share of products with >= 1 key outside the schema).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, eval as ev  # noqa: E402

METRICS = ROOT / "results" / "metrics"
PROTOCOLS = ("schema", "extractgpt")
MODES = ("exact", "fuzzy")


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_preds(path: Path) -> dict[str, dict]:
    return {d["id"]: d.get("pred", {}) for d in load_rows(path)}


def gen_stats(rows: list[dict], ids: set[str]) -> dict:
    """Parse-failure / invalid-attribute rates over the evaluated ids (NaN when the field is absent)."""
    rows = [r for r in rows if r["id"] in ids]
    pf = [bool(r["parse_failed"]) for r in rows if "parse_failed" in r]
    inv = [len(r["invalid_keys"]) > 0 for r in rows if "invalid_keys" in r]
    return {
        "parse_fail_rate": sum(pf) / len(pf) if pf else float("nan"),
        "invalid_attr_rate": sum(inv) / len(inv) if inv else float("nan"),
    }


WDC_MODES = ("exact", "exact_cs", "fuzzy")
LENGTH_BUCKET_BERT_EDGE = 512


def qwen_input_tokens(records: list[dict]) -> dict[str, int]:
    """Qwen3 tokens of the model input text (title + description) per record (length-bucket analysis)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ROOT / "models" / "Qwen3-0.6B")
    return {r["id"]: len(tok(r["text"], add_special_tokens=False)["input_ids"]) for r in records}


def evaluate_wdc(preds: dict, dataset: str, split: str = "test", rows: list[dict] | None = None,
                 bootstrap: bool = False, n_resamples: int = ev.N_BOOTSTRAP, seed: int = ev.BOOTSTRAP_SEED
                 ) -> dict[str, pd.DataFrame]:
    records = data.load_partition(split, dataset)
    ops = data.load_norm_meta()["operations"]
    f37 = {k for k, v in ops.items() if v}
    short = "ext" if dataset == "wdc-pave" else "norm"
    views = {f"{short}70": None, f"{short}37": f37}
    ids = {r["id"] for r in records}
    extra = {"dataset": dataset, "split": split, "n_products": len(records), "n_missing_preds": len(ids - set(preds)),
             **gen_stats(rows or [], ids)}
    acc, cat, attr = [], [], []
    for view, flt in views.items():
        for protocol in PROTOCOLS:
            for mode in WDC_MODES:
                s = ev.score(records, preds, mode, protocol, attributes_filter=flt)
                o = s["overall"]
                row = {"view": view, "protocol": protocol, "mode": mode, "precision": o["precision"],
                       "recall": o["recall"], "f1": o["f1"], "macro_category_f1": s["macro_category_f1"],
                       "macro_attr_f1": s["macro_attr_f1"], **{b: o[b] for b in ev.BUCKETS}}
                if bootstrap:
                    b = ev.bootstrap_f1(records, preds, mode=mode, protocol=protocol, n_resamples=n_resamples,
                                        seed=seed, attributes_filter=flt)
                    row |= {"f1_ci_low": b["f1_ci_low"], "f1_ci_high": b["f1_ci_high"]}
                acc.append(row | extra)
                if protocol == "schema":
                    for c, v in s["per_category"].items():
                        cat.append({"view": view, "mode": mode, "category": c,
                                    **{k: v[k] for k in (*ev.BUCKETS, "precision", "recall", "f1")}})
                    if mode == "exact_cs":
                        for a_, v in s["per_attribute"].items():
                            attr.append({"view": view, "attribute": a_,
                                         **{k: v[k] for k in (*ev.BUCKETS, "precision", "recall", "f1")}})
    out = {"accuracy": acc, "per_category": cat, "per_attribute": attr}
    tokens = qwen_input_tokens(records)
    vals = sorted(tokens.values())
    q = [vals[int(len(vals) * f) - 1] for f in (0.25, 0.5, 0.75)]
    edges = sorted(set(q + [LENGTH_BUCKET_BERT_EDGE] if vals[-1] > LENGTH_BUCKET_BERT_EDGE else q))
    lb = []
    for mode in ("exact", "exact_cs"):
        for view, flt in views.items():
            for label, v in ev.length_bucket(records, preds, tokens, edges, mode, attributes_filter=flt).items():
                lb.append({"view": view, "mode": mode, "bucket_qwen_tokens": label,
                           **{k: v[k] for k in ("n_products", "precision", "recall", "f1")}})
    out["length_buckets"] = lb
    out["gold_location"] = [{"mode": m, "location": k, **v} for m in ("exact", "exact_cs")
                            for k, v in ev.gold_location(records, preds, m).items()]
    if dataset == "wdc-pave-norm":
        out["per_operation"] = [{"mode": m, "operation": k, **v} for m in ("exact_cs", "exact")
                                for k, v in ev.per_operation(records, preds, ops, m).items()]
    return {k: pd.DataFrame(v) for k, v in out.items()}


def subsets(records: list[dict], split: str, exclude_train_dups: bool) -> dict[str, list[dict]]:
    out = {"all": records}
    if exclude_train_dups:
        if split != "test":
            raise SystemExit("--exclude-train-dups only applies to --split test")
        dups = data.train_overlap_test_ids()
        out["no_train_dup"] = [r for r in records if r["id"] not in dups]
    return out


def evaluate(
    preds: dict, split: str = "test", rows: list[dict] | None = None, bootstrap: bool = False,
    exclude_train_dups: bool = False, n_resamples: int = ev.N_BOOTSTRAP, seed: int = ev.BOOTSTRAP_SEED,
) -> dict[str, pd.DataFrame]:
    acc, cat, buckets, sens = [], [], [], []
    for subset, records in subsets(data.load_partition(split), split, exclude_train_dups).items():
        ids = {r["id"] for r in records}
        extra = {"n_products": len(records), "n_missing_preds": len(ids - set(preds)), **gen_stats(rows or [], ids)}
        for protocol in PROTOCOLS:
            for mode in MODES:
                s = ev.score(records, preds, mode, protocol)
                o = s["overall"]
                row = {"split": split, "subset": subset, "protocol": protocol, "mode": mode,
                       "precision": o["precision"], "recall": o["recall"], "f1": o["f1"],
                       "macro_category_f1": s["macro_category_f1"], "macro_attr_f1": s["macro_attr_f1"]}
                if bootstrap:
                    b = ev.bootstrap_f1(records, preds, mode=mode, protocol=protocol, n_resamples=n_resamples, seed=seed)
                    row |= {"f1_ci_low": b["f1_ci_low"], "f1_ci_high": b["f1_ci_high"]}
                acc.append(row | extra)
                buckets.append({"split": split, "subset": subset, "protocol": protocol, "mode": mode,
                                **{b: o[b] for b in ev.BUCKETS}})
                for c, v in s["per_category"].items():
                    cat.append({"split": split, "subset": subset, "protocol": protocol, "mode": mode, "category": c,
                                **{k: v[k] for k in (*ev.BUCKETS, "precision", "recall", "f1")}})
        for t in (80, 85, 90, 95):
            s = ev.score(records, preds, "fuzzy", "schema", threshold=t)
            sens.append({"split": split, "subset": subset, "threshold": t, "f1": s["overall"]["f1"]})
    return {k: pd.DataFrame(v) for k, v in
            {"accuracy": acc, "per_category": cat, "buckets": buckets, "sensitivity": sens}.items()}


def compare(
    preds_a: dict, preds_b: dict, split: str = "test", exclude_train_dups: bool = False,
    n_resamples: int = ev.N_BOOTSTRAP, seed: int = ev.BOOTSTRAP_SEED,
) -> pd.DataFrame:
    out = []
    for subset, records in subsets(data.load_partition(split), split, exclude_train_dups).items():
        for protocol in PROTOCOLS:
            for mode in MODES:
                b = ev.bootstrap_f1(records, preds_a, preds_b, mode, protocol, n_resamples, seed)
                out.append({"split": split, "subset": subset, **b})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--split", default="test", help="test (default) | dev | train_minus_dev | raw split")
    ap.add_argument("--name", default=None, help="run name (default: file stem [+ _<split>])")
    ap.add_argument("--bootstrap", action="store_true", help="add 95%% bootstrap CIs for micro-F1")
    ap.add_argument("--compare", type=Path, default=None, help="other prediction JSONL for a paired F1-difference CI")
    ap.add_argument("--exclude-train-dups", action="store_true", help="also score without test titles seen in train")
    ap.add_argument("--n-resamples", type=int, default=ev.N_BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=ev.BOOTSTRAP_SEED)
    ap.add_argument("--out-dir", type=Path, default=METRICS)
    ap.add_argument("--dataset", choices=("oa-mine", "wdc-pave", "wdc-pave-norm"), default="oa-mine")
    a = ap.parse_args()
    if data.is_wdc(a.dataset):
        name = "wdc_" + (a.name or a.predictions.stem + ("" if a.split == "test" else f"_{a.split}"))
        rows = load_rows(a.predictions)
        preds = {d["id"]: d.get("pred", {}) for d in rows}
        tables = evaluate_wdc(preds, a.dataset, a.split, rows, a.bootstrap, a.n_resamples, a.seed)
        a.out_dir.mkdir(parents=True, exist_ok=True)
        for k, df in tables.items():
            df.to_csv(a.out_dir / f"{name}_{k}.csv", index=False)
        acc = tables["accuracy"]
        cols = [c for c in ("view", "protocol", "mode", "precision", "recall", "f1", "f1_ci_low", "f1_ci_high",
                            "n_missing_preds", "parse_fail_rate") if c in acc]
        print(acc[acc["protocol"] == "schema"][cols].round(4).to_string(index=False))
        print(f"wrote {a.out_dir}/{name}_*.csv")
        return

    name = a.name or a.predictions.stem + ("" if a.split == "test" else f"_{a.split}")
    rows = load_rows(a.predictions)
    preds = {d["id"]: d.get("pred", {}) for d in rows}
    tables = evaluate(preds, a.split, rows, a.bootstrap or a.compare is not None, a.exclude_train_dups,
                      a.n_resamples, a.seed)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for k, df in tables.items():
        df.to_csv(a.out_dir / f"{name}_{k}.csv", index=False)
    cols = [c for c in ("subset", "protocol", "mode", "precision", "recall", "f1", "f1_ci_low", "f1_ci_high",
                        "macro_category_f1", "n_missing_preds", "parse_fail_rate") if c in tables["accuracy"]]
    print(tables["accuracy"][cols].round(4).to_string(index=False))
    if a.compare is not None:
        other = a.compare.stem
        cmp = compare(preds, load_preds(a.compare), a.split, a.exclude_train_dups, a.n_resamples, a.seed)
        cmp.insert(0, "run_b", other)
        cmp.insert(0, "run_a", name)
        cmp.to_csv(a.out_dir / f"{name}_vs_{other}_compare.csv", index=False)
        print(cmp[["subset", "protocol", "mode", "f1", "f1_b", "diff", "diff_ci_low", "diff_ci_high", "p_value"]]
              .round(4).to_string(index=False))
    print(f"wrote {a.out_dir}/{name}_*.csv")


if __name__ == "__main__":
    main()
