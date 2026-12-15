"""Phase 8: learning curve for BERT and Qwen-LoRA (Wave 4, run strictly after Phase 7, one job at a time).

Training-set points (dev = frozen data/splits/oa-mine_dev_ids.json, never trained on):
    fewshot : exactly the data/fewshot/oa-mine.json examples (the ones PAW's specs / few-shot control see)
    02      : ExtractGPT train_0.2 minus any record whose title (case-insensitive) is a dev title
    full    : train minus dev = the Wave 3 models (reused, not retrained)
Same hyperparameters as Wave 3, early stopping / selection on dev. Orchestrator rule for tiny sets:
epochs = max(configured epochs, enough epochs for >= 60 optimizer steps); actual steps are logged.

    python scripts/learning_curve.py ids                        # write the id lists + stats
    python scripts/learning_curve.py bert-train --point fewshot|02
    python scripts/learning_curve.py bert-test  --point fewshot|02   # ONE test run -> bert_lc_<point>.jsonl
    python scripts/run_qwen_lora.py train --train-ids results/logs/lc_<point>_train_ids.json \
        --out-dir models/lc/qwen_lora_lc_<point>/peft --log-name qwen_lora_lc_<point>_train.json --min-steps 60
    python scripts/run_qwen_lora.py export --peft-dir models/lc/qwen_lora_lc_<point>/peft \
        --outfile models/lc/qwen_lora_lc_<point>/adapter.gguf
    python scripts/learning_curve.py lora-test --point fewshot|02   # ONE test run -> qwen_lora_lc_<point>.jsonl
    python scripts/evaluate.py results/predictions/oa-mine/<run>.jsonl --bootstrap --exclude-train-dups
    python scripts/learning_curve.py collect                    # learning_curve.csv + figure

Wave 5 exp B (35-label recipe sensitivity, dev-only grid, then ONE test run):
    python scripts/learning_curve.py bert-grid                  # -> results/logs/bert_lc_fewshot_grid.json
    python scripts/learning_curve.py bert-test --point fewshot_tuned
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.helpers import data, timing  # noqa: E402
from src.helpers.gpu_lock import gpu_lock  # noqa: E402

PRED_DIR = ROOT / "results" / "predictions" / "oa-mine"
LOGS = ROOT / "results" / "logs"
METRICS = ROOT / "results" / "metrics"
FIG = ROOT / "reports" / "figures"
LC_MODELS = ROOT / "models" / "lc"
POINTS = ("fewshot", "02")
MIN_STEPS = 60


def ids_path(point: str) -> Path:
    return LOGS / f"lc_{point}_train_ids.json"


def build_ids() -> dict:
    dev_ids = data.load_dev_ids()
    train = data.load_split("train")
    dev_titles = {r["title"].strip().lower() for r in train if r["id"] in dev_ids}
    fs = [ex["id"] for exs in data.load_fewshot().values() for ex in exs]
    t02 = data.load_split("train_0.2")
    keep = [r["id"] for r in t02 if r["title"].strip().lower() not in dev_titles]
    assert not set(fs) & dev_ids
    stats = {"fewshot": {"n": len(fs)},
             "02": {"n_raw": len(t02), "n_removed_dev_title": len(t02) - len(keep), "n": len(keep)}}
    for point, ids in (("fewshot", fs), ("02", keep)):
        ids_path(point).write_text(json.dumps(ids, indent=0) + "\n")
    (LOGS / "lc_train_sets.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))
    return stats


def load_ids(point: str) -> list[dict]:
    ids = json.loads(ids_path(point).read_text())
    by_id = {r["id"]: r for split in ("train", "train_0.2") for r in data.load_split(split)}
    return [by_id[i] for i in ids]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _guard(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists: one test run per model")


# ------------------------------------------------------------------------------------------- BERT
def cmd_bert_train(a) -> None:
    import torch

    from src.methods import bert_tagger as bt

    run = f"bert_lc_{a.point}"
    schema = data.load_schema()
    tr, dv = load_ids(a.point), data.load_partition("dev")
    n_seq = sum(len(schema[r["category"]]) for r in tr)
    base = bt.Config(model_dir=str(ROOT / "models" / "bert-base-uncased"))
    spe = math.ceil(n_seq / base.batch_size)
    min_epochs = math.ceil(MIN_STEPS / spe)
    # >= MIN_STEPS optimizer steps: epoch budget raised, and patience raised so early stopping cannot fire
    # before min_epochs (a stop happens at best_epoch + patience >= 1 + patience). Selection stays on dev.
    cfg = dataclasses.replace(base, epochs=max(base.epochs, min_epochs), patience=max(base.patience, min_epochs - 1))
    device = bt.pick_device()
    ckpt = LC_MODELS / run
    logf = (LOGS / f"{run}_train.log").open("a")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"{run}: {len(tr)} products, {n_seq} sequences, {spe} steps/epoch, epochs budget {cfg.epochs}")
    with gpu_lock(f"{run} train") as lk:
        log(f"gpu lock acquired after {lk.wait_s:.1f}s")
        with timing.PeakRSS() as mem:
            hist = bt.train(tr, dv, schema, cfg, ckpt, device, log)
    hist.pop("best_dev_preds", None)
    hist |= {"config": dataclasses.asdict(cfg), "epochs_configured": base.epochs, "min_steps": MIN_STEPS,
             "optimizer_steps": hist["steps_per_epoch"] * hist["epochs_run"], "n_train_products": len(tr),
             "peak_rss_mb": mem.peak_mb, "lock_wait_s": lk.wait_s, "device": str(device),
             "train_ids": str(ids_path(a.point).relative_to(ROOT))}
    (LOGS / f"{run}_train.json").write_text(json.dumps(hist, indent=2) + "\n")
    log(f"best epoch {hist['best_epoch']}/{hist['epochs_run']} dev exact F1 {hist['best_dev_exact_f1']:.4f}; "
        f"{hist['optimizer_steps']} steps, {hist['train_wall_s']:.0f}s")


def cmd_bert_test(a) -> None:
    import torch

    from scripts import run_bert as RB
    from src.methods import bert_tagger as bt

    run = f"bert_lc_{a.point}"
    out = PRED_DIR / f"{run}.jsonl"
    _guard(out)
    schema = data.load_schema()
    recs = data.load_partition("test")
    warm = data.load_partition("dev")[:10]
    torch.manual_seed(42)
    with gpu_lock(f"{run} test"):
        tagger = bt.Tagger(LC_MODELS / run, torch.device("mps"))
        row, preds, lat = RB._b1_run(tagger, schema, warm, recs, "mps", 0.0)
    _write_jsonl(out, RB.pred_rows(recs, preds, lat))
    (LOGS / f"{run}_test.json").write_text(json.dumps(row, indent=2, default=str) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


GRID_LRS = (5e-5, 1e-4, 2e-4)
GRID_EPOCHS = (30, 60)
GRID_PATIENCE = 10  # Wave 3 patience 2 would stop every config at epoch 3 while dev F1 is still 0


def cmd_bert_grid(_a) -> None:
    """Wave 5 exp B: recipe sensitivity of BERT at the 35-label point. Dev-only grid over lr x max epochs
    (early stopping on dev exact F1, patience GRID_PATIENCE), everything else = Wave 3 Config. The best
    config by dev F1 (ties -> first in grid order) is kept as models/lc/bert_lc_fewshot_tuned; the test run
    is then `bert-test --point fewshot_tuned` (ONE run)."""
    import shutil

    from src.methods import bert_tagger as bt

    schema = data.load_schema()
    tr, dv = load_ids("fewshot"), data.load_partition("dev")
    base = bt.Config(model_dir=str(ROOT / "models" / "bert-base-uncased"))
    device = bt.pick_device()
    grid_dir = LC_MODELS / "bert_lc_fewshot_grid"
    logf = (LOGS / "bert_lc_fewshot_grid.log").open("a")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    results = []
    with gpu_lock("bert_lc_fewshot grid (dev only)") as lk:
        log(f"gpu lock acquired after {lk.wait_s:.1f}s")
        for lr in GRID_LRS:
            for ep in GRID_EPOCHS:
                name = f"lr{lr:g}_ep{ep}"
                cfg = dataclasses.replace(base, lr=lr, epochs=ep, patience=GRID_PATIENCE)
                log(f"--- {name}: {dataclasses.asdict(cfg)}")
                with timing.PeakRSS() as mem:
                    hist = bt.train(tr, dv, schema, cfg, grid_dir / name, device, log)
                hist.pop("best_dev_preds", None)
                best = hist["epochs"][hist["best_epoch"] - 1]
                results.append({"name": name, "lr": lr, "max_epochs": ep, "patience": GRID_PATIENCE,
                                "best_epoch": hist["best_epoch"], "epochs_run": hist["epochs_run"],
                                "optimizer_steps": hist["steps_per_epoch"] * hist["epochs_run"],
                                "best_dev_exact_f1": hist["best_dev_exact_f1"],
                                "best_dev_fuzzy_f1": best["dev_fuzzy_f1"],
                                "best_dev_exact_precision": best["dev_exact_precision"],
                                "best_dev_exact_recall": best["dev_exact_recall"],
                                "train_wall_s": hist["train_wall_s"], "peak_rss_mb": mem.peak_mb,
                                "config": dataclasses.asdict(cfg), "history": hist})
                log(f"{name}: best epoch {hist['best_epoch']}/{hist['epochs_run']} "
                    f"dev exact F1 {hist['best_dev_exact_f1']:.4f}")
    winner = max(results, key=lambda r: r["best_dev_exact_f1"])  # max() keeps the first on ties
    dst = LC_MODELS / "bert_lc_fewshot_tuned"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(grid_dir / winner["name"], dst)
    shutil.rmtree(grid_dir)  # non-selected checkpoints are not needed (dev numbers are logged)
    h = winner["history"]
    (LOGS / "bert_lc_fewshot_tuned_train.json").write_text(json.dumps(
        {**h, "config": winner["config"], "optimizer_steps": winner["optimizer_steps"], "n_train_products": len(tr),
         "selected_from": "results/logs/bert_lc_fewshot_grid.json", "device": str(device),
         "train_ids": str(ids_path("fewshot").relative_to(ROOT))}, indent=2) + "\n")
    (LOGS / "bert_lc_fewshot_grid.json").write_text(json.dumps(
        {"experiment": "Wave 5 B: BERT 35-label recipe sensitivity (dev only)", "date": time.strftime("%Y-%m-%d"),
         "train_ids": str(ids_path("fewshot").relative_to(ROOT)), "n_train_products": len(tr),
         "grid": {"lr": GRID_LRS, "max_epochs": GRID_EPOCHS}, "patience": GRID_PATIENCE,
         "selection": "max dev exact F1 (schema protocol); ties -> first in grid order",
         "fixed": {k: v for k, v in dataclasses.asdict(base).items() if k not in ("lr", "epochs", "patience")},
         "lock_wait_s": lk.wait_s, "selected": winner["name"],
         "results": [{k: v for k, v in r.items() if k not in ("history", "config")} |
                     {"dev_exact_f1_per_epoch": [round(e["dev_exact_f1"], 4) for e in r["history"]["epochs"]]}
                     for r in results]}, indent=2) + "\n")
    log(f"selected {winner['name']} (dev exact F1 {winner['best_dev_exact_f1']:.4f}) -> {dst.relative_to(ROOT)}")


# ------------------------------------------------------------------------------------------- LoRA
def cmd_lora_test(a) -> None:
    from src.methods import qwen_base as QB

    run = f"qwen_lora_lc_{a.point}"
    out = PRED_DIR / f"{run}.jsonl"
    _guard(out)
    adapter = LC_MODELS / run / "adapter.gguf"
    schema = data.load_schema()
    recs = data.load_partition("test")
    with gpu_lock(f"{run} test") as lk, timing.PeakRSS() as mem:
        runner = QB.QwenRunner(lora_path=adapter)
        rows = runner.predict_many(recs, schema, None, variant="zs", progress_every=100)
    QB.write_predictions(rows, out)
    rec = {"run": run, "n": len(rows), "adapter": str(adapter.relative_to(ROOT)), "gpu_lock_wait_s": lk.wait_s,
           "peak_rss_mb": mem.peak_mb, "config": runner.config, "summary": QB.summarize(rows, warmup=10)}
    (LOGS / f"{run}_test.json").write_text(json.dumps(rec, indent=2, default=str) + "\n")
    print(f"wrote {out.relative_to(ROOT)}; parse fails {rec['summary']['n_parse_failed']}")


# ---------------------------------------------------------------------------------------- collect
def _f1(run: str) -> dict:
    import pandas as pd

    df = pd.read_csv(METRICS / f"{run}_accuracy.csv")
    sel = df[(df.split == "test") & (df.subset == "all") & (df.protocol == "extractgpt")]
    ex, fz = (sel[sel["mode"] == m].iloc[0] for m in ("exact", "fuzzy"))
    return {"f1_exact": ex.f1, "f1_exact_ci_low": ex.f1_ci_low, "f1_exact_ci_high": ex.f1_ci_high,
            "f1_fuzzy": fz.f1, "f1_fuzzy_ci_low": fz.f1_ci_low, "f1_fuzzy_ci_high": fz.f1_ci_high}


def cmd_collect(_a) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    n_fs = len(json.loads(ids_path("fewshot").read_text()))
    rows = []
    bert_full = json.loads((LOGS / "bert_train.json").read_text())
    lora_full = json.loads((LOGS / "qwen_lora_train.json").read_text())
    for method in ("bert", "qwen_lora"):
        for point in (*POINTS, "full"):
            run = method if point == "full" else f"{method}_lc_{point}"
            if point == "full" and method == "bert":
                h = bert_full
                tr = {"n_train_products": h["n_train_products"], "epochs_run": h["epochs_run"],
                      "best_epoch": h["best_epoch"], "optimizer_steps": h["steps_per_epoch"] * h["epochs_run"],
                      "train_time_s": h["train_wall_s"]}
            elif point == "full":
                h = lora_full
                tr = {"n_train_products": h["stats"]["n_train"], "epochs_run": h["epochs"],
                      "best_epoch": h["best_epoch"],
                      "optimizer_steps": math.ceil(h["stats"]["n_train"] / 16) * h["epochs"], "train_time_s": h["train_s"]}
            elif method == "bert":
                h = json.loads((LOGS / f"{run}_train.json").read_text())
                tr = {"n_train_products": h["n_train_products"], "epochs_run": h["epochs_run"],
                      "best_epoch": h["best_epoch"], "optimizer_steps": h["optimizer_steps"],
                      "train_time_s": h["train_wall_s"]}
            else:
                h = json.loads((LOGS / f"{run}_train.json").read_text())
                tr = {"n_train_products": h["stats"]["n_train"], "epochs_run": h["epochs"],
                      "best_epoch": h["best_epoch"], "optimizer_steps": h["optimizer_steps"],
                      "train_time_s": h["train_s"]}
            rows.append({"method": method, "point": point, "run": run, **tr, "n_incontext_examples": 0,
                         "reused_wave3_model": point == "full", **_f1(run)})
    if (METRICS / "bert_lc_fewshot_tuned_accuracy.csv").exists():  # Wave 5 exp B (dev-tuned recipe)
        h = json.loads((LOGS / "bert_lc_fewshot_tuned_train.json").read_text())
        rows.append({"method": "bert", "point": "fewshot_tuned", "run": "bert_lc_fewshot_tuned",
                     "n_train_products": h["n_train_products"], "epochs_run": h["epochs_run"],
                     "best_epoch": h["best_epoch"], "optimizer_steps": h["optimizer_steps"],
                     "train_time_s": h["train_wall_s"], "n_incontext_examples": 0, "reused_wave3_model": False,
                     "note": f"dev-tuned recipe (lr {h['config']['lr']:g}, max epochs {h['config']['epochs']}); "
                             "results/logs/bert_lc_fewshot_grid.json", **_f1("bert_lc_fewshot_tuned")})
    for run, n_ctx, note in (("qwen_base_zs", 0, "no training, zero-shot"),
                             ("qwen_base_fs", n_fs, "no training; few-shot examples in context"),
                             ("paw", n_fs, "few-shot examples in specs + hosted compile")):
        rows.append({"method": run, "point": "reference", "run": run, "n_train_products": 0,
                     "n_incontext_examples": n_ctx, "note": note, **_f1(run)})
    df = pd.DataFrame(rows)
    path = METRICS / "learning_curve.csv"
    df.to_csv(path, index=False)
    print(df[["run", "n_train_products", "n_incontext_examples", "optimizer_steps", "f1_exact",
              "f1_exact_ci_low", "f1_exact_ci_high"]].round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = {"bert": "C0", "qwen_lora": "C1"}
    for m in ("bert", "qwen_lora"):
        d = df[(df.method == m) & (df.point != "fewshot_tuned")].sort_values("n_train_products")
        ax.errorbar(d.n_train_products, d.f1_exact, yerr=[d.f1_exact - d.f1_exact_ci_low, d.f1_exact_ci_high - d.f1_exact],
                    fmt="o-", capsize=3, color=colors[m], label=f"{m} (trained)")
    t = df[df.point == "fewshot_tuned"]
    if len(t):
        t = t.iloc[0]
        ax.errorbar([t.n_train_products * 1.08], [t.f1_exact],
                    yerr=[[t.f1_exact - t.f1_exact_ci_low], [t.f1_exact_ci_high - t.f1_exact]],
                    fmt="D", capsize=3, color="C0", mfc="white", label="bert 35 labels, dev-tuned recipe")
    refs = {r.run: r for r in df[df.point == "reference"].itertuples()}
    p = refs["paw"]
    ax.errorbar([n_fs], [p.f1_exact], yerr=[[p.f1_exact - p.f1_exact_ci_low], [p.f1_exact_ci_high - p.f1_exact]],
                fmt="*", ms=13, capsize=3, color="C2", label=f"PAW ({n_fs} few-shot in specs + compile)")
    ax.axhline(p.f1_exact, color="C2", ls="--", lw=1)
    q = refs["qwen_base_fs"]
    ax.errorbar([n_fs], [q.f1_exact], yerr=[[q.f1_exact - q.f1_exact_ci_low], [q.f1_exact_ci_high - q.f1_exact]],
                fmt="s", capsize=3, color="C3", label=f"qwen_base_fs (0 trained, {n_fs} in context)")
    ax.axhline(q.f1_exact, color="C3", ls=":", lw=1)
    z = refs["qwen_base_zs"]
    ax.axhline(z.f1_exact, color="grey", ls="-.", lw=1, label="qwen_base_zs (0 trained, 0 examples)")
    ax.set_xscale("log")
    ax.set_xlabel("labelled training products (log)")
    ax.set_ylabel("micro F1 (exact, ExtractGPT protocol, test; 95% CI)")
    ax.set_title("OA-Mine learning curve (dev split excluded from all training sets)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "learning_curve.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {path.relative_to(ROOT)} and {out.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ids")
    for name in ("bert-train", "bert-test", "lora-test"):
        s = sub.add_parser(name)
        s.add_argument("--point", required=True,
                       choices=(*POINTS, "fewshot_tuned") if name == "bert-test" else POINTS)
    sub.add_parser("bert-grid")
    sub.add_parser("collect")
    a = ap.parse_args()
    {"ids": lambda _: build_ids(), "bert-train": cmd_bert_train, "bert-test": cmd_bert_test,
     "bert-grid": cmd_bert_grid, "lora-test": cmd_lora_test, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
