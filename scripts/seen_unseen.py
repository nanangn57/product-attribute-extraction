"""Test recall split by whether the gold value was seen in training (train minus dev).

Runs OA-Mine (exact, case-insensitive) and WDC-PAVE extraction + normalised targets (exact_cs, the official mode).

    uv run python scripts/seen_unseen.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_partition  # noqa: E402
from src.eval import classify, is_absent, norm_cs, norm_exact  # noqa: E402

LABELS = ["BERT tagger", "Qwen3-0.6B + LoRA", "PAW", "Base few-shot", "Base zero-shot"]
RUNS = {
    # key: (dataset, match mode, {label: prediction file})
    "oa-mine": ("oa-mine", "exact", dict(zip(LABELS, (
        "oa-mine/bert", "oa-mine/qwen_lora", "oa-mine/paw", "oa-mine/qwen_base_fs", "oa-mine/qwen_base_zs"))))
    ,
    "wdc-pave": ("wdc-pave", "exact_cs", dict(zip(LABELS, (
        "wdc-pave/bert", "wdc-pave/qwen_lora", "wdc-pave/paw", "wdc-pave/qwen_base__fs", "wdc-pave/qwen_base__zs")))),
    "wdc-pave-norm": ("wdc-pave-norm", "exact_cs", dict(zip(LABELS, (
        "wdc-pave-norm/bert__rules", "wdc-pave-norm/qwen_lora", "wdc-pave-norm/paw",
        "wdc-pave-norm/qwen_base__fs", "wdc-pave-norm/qwen_base__zs")))),
    # every method's extraction output passed through the same rule normaliser (scripts/apply_rules.py)
    "wdc-pave-norm-rules": ("wdc-pave-norm", "exact_cs", dict(zip(LABELS, (
        "wdc-pave-norm/bert__rules", "wdc-pave-norm/qwen_lora__rules", "wdc-pave-norm/paw__rules",
        "wdc-pave-norm/qwen_base__fs__rules", "wdc-pave-norm/qwen_base__zs__rules")))),
}
NORM = {"exact": norm_exact, "exact_cs": norm_cs}


def split_recall(run: str, dataset: str, mode: str, files: dict[str, str]) -> list[dict]:
    norm = NORM[mode]
    train = load_partition("train_minus_dev", dataset)
    test = load_partition("test", dataset)
    seen = {(r["category"], a, norm(v)) for r in train for a, vs in r["gold"].items() for v in vs if not is_absent(v)}
    rows = []
    for label, f in files.items():
        preds = {}
        for line in open(ROOT / f"results/predictions/{f}.jsonl"):
            d = json.loads(line)
            preds[d["id"]] = d.get("pred") or {}
        c = defaultdict(lambda: defaultdict(int))
        for r in test:
            p = preds.get(r["id"], {})
            for a, golds in r["gold"].items():
                golds = [g for g in golds if not is_absent(g)]
                if not golds:
                    continue
                group = "seen" if any((r["category"], a, norm(g)) in seen for g in golds) else "unseen"
                c[group][classify(golds, p.get(a), mode)] += 1
        for g in ("seen", "unseen"):
            n = sum(c[g].values())
            rows.append({"run": run, "dataset": dataset, "mode": mode, "method": label, "group": g, "n_gold": n,
                         "correct": c[g]["vc"], "wrong": c[g]["vw"], "missed": c[g]["vn"],
                         "recall": round(c[g]["vc"] / n, 4) if n else 0.0})
    return rows


def bar_panel(ax, rows: list[dict], title: str) -> None:
    rec = {(r["method"], r["group"]): r for r in rows}
    x = range(len(LABELS))
    width = 0.38
    for off, g, color in ((-width / 2, "seen", "#4C72B0"), (width / 2, "unseen", "#DD8452")):
        n = rec[(LABELS[0], g)]["n_gold"]
        bars = ax.bar([i + off for i in x], [rec[(lbl, g)]["recall"] for lbl in LABELS], width,
                      label=f"{g} in training (n={n:,})", color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(list(x), LABELS, fontsize=8)
    ax.set_ylabel("Recall (exact match)")
    ax.set_ylim(0, 1.08)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    res = {k: split_recall(k, *v) for k, v in RUNS.items()}

    write_csv(ROOT / "results/metrics/oa_mine_seen_unseen.csv", res["oa-mine"])
    write_csv(ROOT / "results/metrics/wdc_seen_unseen.csv",
              res["wdc-pave"] + res["wdc-pave-norm"] + res["wdc-pave-norm-rules"])

    fig, ax = plt.subplots(figsize=(8, 4.2))
    bar_panel(ax, res["oa-mine"], "OA-Mine test: recall on gold values seen vs unseen in training")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/oa_mine_seen_unseen.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    bar_panel(axes[0], res["wdc-pave"], "Extraction target")
    bar_panel(axes[1], res["wdc-pave-norm-rules"], "Normalised target, extraction + rules (all methods)")
    fig.suptitle("WDC-PAVE test: recall on gold values seen vs unseen in training (case-sensitive exact match)")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/wdc_seen_unseen.png", dpi=150)

    for rows in res.values():
        for r in rows:
            print(f"{r['run']:20s} {r['method']:18s} {r['group']:7s} n={r['n_gold']:5d} correct={r['correct']:5d} "
                  f"wrong={r['wrong']:4d} missed={r['missed']:4d} recall={r['recall']:.3f}")


if __name__ == "__main__":
    main()
