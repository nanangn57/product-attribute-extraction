"""WDC-PAVE main results table (exact_cs, schema protocol, F1 with 95% bootstrap CI) from results/metrics/wdc_*_accuracy.csv."""
from pathlib import Path

import pandas as pd

M = Path(__file__).resolve().parents[1] / "results" / "metrics"
ROWS = [
    ("Qwen base zero-shot", "base_zs_ext", "base_zs_norm"),
    ("Qwen base few-shot", "base_fs_ext", "base_fs_norm"),
    ("BERT (norm = BERT + rules)", "bert_ext", "bert_rules_norm"),
    ("Qwen LoRA", "lora_ext", "lora_norm"),
    ("PAW", "paw_ext", "paw_norm"),
]


def cell(run, view):
    f = M / f"wdc_{run}_accuracy.csv"
    if not f.exists():
        return "not run"
    d = pd.read_csv(f)
    r = d[(d.view == view) & (d["mode"] == "exact_cs") & (d.protocol == "schema")]
    if r.empty:
        return "n/a"
    r = r.iloc[0]
    return f"{r.f1:.3f} [{r.f1_ci_low:.3f}, {r.f1_ci_high:.3f}]"


def main():
    lines = ["| Method | ext70 | ext37 | norm70 | norm37 |", "|---|---|---|---|---|"]
    for name, ext, norm in ROWS:
        lines.append(f"| {name} | {cell(ext, 'ext70')} | {cell(ext, 'ext37')} | {cell(norm, 'norm70')} | {cell(norm, 'norm37')} |")
    out = "# WDC-PAVE test results (F1, exact_cs, schema protocol, 95% CI)\n\n" + "\n".join(lines) + "\n"
    (M / "wdc_main_results.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
