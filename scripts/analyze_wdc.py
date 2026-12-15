"""WDC-PAVE Phase 4 tables/figure from the evaluate.py CSVs: length buckets (4.2), per-operation (4.4), gold location (4.3), identity (4.1)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "results" / "metrics"
RUNS = [  # label, ext run, norm run, ext prediction file
    ("base zero-shot", "base_zs_ext", "base_zs_norm", "wdc-pave/qwen_base__zs"),
    ("base few-shot", "base_fs_ext", "base_fs_norm", "wdc-pave/qwen_base__fs"),
    ("BERT (+ rules for norm)", "bert_ext", "bert_rules_norm", "wdc-pave/bert"),
    ("LoRA", "lora_ext", "lora_norm", "wdc-pave/qwen_lora"),
    ("PAW", "paw_ext", "paw_norm", "wdc-pave/paw"),
]
# GPT-4 per-operation F1 as published in the WDC-PAVE paper is not reproduced here (not available offline).


def load(run, kind):
    f = M / f"wdc_{run}_{kind}.csv"
    return pd.read_csv(f) if f.exists() else None


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def length_buckets():
    frames = []
    for label, ext, _, _ in RUNS:
        d = load(ext, "length_buckets")
        if d is None:
            continue
        d = d[(d["view"] == "ext70") & (d["mode"] == "exact_cs")]
        frames.append(d.set_index("bucket_qwen_tokens")["f1"].round(3).rename(label))
    n = d.set_index("bucket_qwen_tokens")["n_products"].rename("n_products")
    tab = pd.concat([n] + frames, axis=1).reset_index()

    # median latency per bucket and latency-vs-tokens scatter, from the batch-1 test-run prediction files
    from transformers import AutoTokenizer

    sys_path = str(ROOT)
    import sys

    sys.path.insert(0, sys_path)
    from src import data

    recs = data.load_partition("test", "wdc-pave")
    tok = AutoTokenizer.from_pretrained(ROOT / "models" / "Qwen3-0.6B")
    ntok = {r["id"]: len(tok(r["text"], add_special_tokens=False)["input_ids"]) for r in recs}
    edges = [int(x.strip("<=")) for x in tab["bucket_qwen_tokens"] if str(x).startswith("<=")]
    lat_rows, fig_data = [], {}
    for label, _, _, pf in RUNS:
        f = ROOT / "results" / "predictions" / f"{pf}.jsonl"
        rows = [json.loads(l) for l in open(f)]
        x = np.array([ntok[r["id"]] for r in rows])
        y = np.array([r["latency_s"] for r in rows]) * 1000
        fig_data[label] = (x, y)
        lab = []
        for t in x:
            lab.append(next((f"<={e}" for e in edges if t <= e), f">{edges[-1]}"))
        s = pd.DataFrame({"b": lab, "y": y}).groupby("b")["y"].median().round(0)
        lat_rows.append(s.rename(label))
    lat = pd.concat(lat_rows, axis=1).reindex(tab["bucket_qwen_tokens"]).reset_index()
    out = ("# WDC-PAVE length buckets (ext70, exact_cs F1; buckets = quartiles of Qwen title+description tokens)\n\n" + md(tab)
           + "\n\n## Median latency per product (ms), batch-1 test run (not the official timing pass)\n\n" + md(lat) + "\n")
    (M / "wdc_length_buckets.md").write_text(out)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, (x, y) in fig_data.items():
        ax.scatter(x, y, s=6, alpha=0.4, label=label)
        k = np.polyfit(x, y, 1)
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, np.polyval(k, xs), lw=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("Qwen input tokens (title + description)")
    ax.set_ylabel("latency per product (ms, log)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "wdc_latency_vs_tokens.png", dpi=150)


def per_operation():
    frames = []
    for label, _, norm, _ in RUNS:
        d = load(norm, "per_operation")
        if d is None:
            continue
        d = d[d["mode"] == "exact_cs"].set_index("operation")
        frames.append(d["f1"].round(3).rename(label))
    tab = pd.concat(frames, axis=1).reset_index()
    (M / "wdc_per_operation.md").write_text("# WDC-PAVE per-operation F1 (norm views, exact_cs, direct; BERT = + rules)\n\n" + md(tab) + "\n")


def gold_location():
    frames = []
    for label, ext, _, _ in RUNS:
        d = load(ext, "gold_location")
        if d is None:
            continue
        d = d[d["mode"] == "exact_cs"].set_index("location")
        frames.append(d["recall"].round(3).rename(label))
    tab = pd.concat(frames, axis=1).reset_index()
    (M / "wdc_gold_location.md").write_text("# WDC-PAVE recall by gold location (ext, exact_cs)\n\n" + md(tab) + "\n")


def identity():
    rows = []
    for label, ext, _, _ in RUNS:
        d = load(ext + "_identity", "accuracy")
        if d is None:
            continue
        d = d[(d["mode"] == "exact_cs") & (d["protocol"] == "schema")].set_index("view")
        rows.append({"method": label, "norm70_f1": round(d.loc["norm70", "f1"], 3), "norm37_f1": round(d.loc["norm37", "f1"], 3)})
    (M / "wdc_norm37_identity.md").write_text(
        "# Identity diagnostic: extraction predictions scored against normalised gold, no rules (exact_cs)\n\n" + md(pd.DataFrame(rows)) + "\n")


if __name__ == "__main__":
    per_operation()
    gold_location()
    identity()
    length_buckets()
