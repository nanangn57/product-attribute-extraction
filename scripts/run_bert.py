"""BERT BIO tagger runner (plan Phase 4, Track A).

Usage:
    python scripts/run_bert.py spans    # 4.1 span-projection stats + extractive recall ceiling (CPU)
    python scripts/run_bert.py train    # 4.3 fine-tune on train_minus_dev, early stop on dev (GPU lock)
    python scripts/run_bert.py test     # 4.4 the ONE final test run (MPS batch 1, GPU lock) + provisional
                                        #     timing at MPS batch 64 and CPU batch 1 (each its own lock)

WDC-PAVE (additive): add `--dataset wdc-pave` (title + description, 512-token windows with stride 128, physical batch 8 x
accumulation 4, no truncation; `--input title` = title-only path). `train` is run on train_large minus dev with
early stopping on dev; `test` is the single MPS batch-1 run only (the timing pass is scripts/benchmark_official.py).
WDC outputs: models/bert_wdc/, results/logs/wdc_bert_*, results/predictions/wdc-pave/bert.jsonl (+ n_input_tokens,
n_windows), results/metrics/wdc_bert_spans.md. The normalised target is scored on this same file via scripts/apply_rules.py.

Outputs:
    results/metrics/bert_spans_{summary,by_category,by_attribute}.csv
    results/logs/bert_config.json, bert_train.json, bert_train.log, bert_dev_predictions.jsonl, bert_test.json
    models/bert_tagger/                                   (best checkpoint, git-ignored)
    results/predictions/oa-mine/bert.jsonl                (test predictions)
    results/metrics/bert_efficiency.csv                   (timing.EFFICIENCY_COLUMNS + extra columns)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, eval as ev, spans, timing  # noqa: E402
from src.gpu_lock import gpu_lock  # noqa: E402
from src.methods import bert_tagger as bt  # noqa: E402

METHOD = "bert"
METRICS = ROOT / "results" / "metrics"
LOGS = ROOT / "results" / "logs"
PRED_PATH = ROOT / "results" / "predictions" / "oa-mine" / f"{METHOD}.jsonl"
CKPT = ROOT / "models" / "bert_tagger"
EFF_PATH = METRICS / f"{METHOD}_efficiency.csv"
EXTRA_COLS = ["stage", "device", "n_sequences", "train_time_s", "epochs_run", "best_epoch", "model_size_mb",
              "lock_wait_s", "provisional"]
N_WARMUP = 10


class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def pred_rows(records: list[dict], preds: dict, latency: dict | None = None, extra: dict | None = None) -> list[dict]:
    return [{"id": r["id"], "category": r["category"], "title": r["title"], "pred": preds[r["id"]],
             "parse_failed": False, "latency_s": (latency or {}).get(r["id"], float("nan")),
             **((extra or {}).get(r["id"], {}))} for r in records]


WDC = {"on": False, "prefix": "", "dataset": "oa-mine", "input": "title"}


def lg(name: str) -> Path:
    return LOGS / f"{WDC['prefix']}{name}"


def wdc_cfg(a) -> "bt.Config":
    base = dict(model_dir=str(ROOT / "models" / "bert-base-uncased"), seed=a.seed)
    if a.input == "title":
        return bt.Config(**base, max_len=512, grad_ckpt=a.grad_ckpt)
    return bt.Config.wdc(**base, grad_ckpt=a.grad_ckpt)


def dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


# ---------------------------------------------------------------- 4.1
def cmd_spans_wdc(_a) -> None:
    """Projection rate of gold variants onto title / description / text (exact, normalised, fuzzy, none) per pid, and the
    extractive recall ceiling of the multi-occurrence labelling (share of gold attributes with >= 1 labelled span)."""
    from collections import Counter

    recs = data.load_split("train", "wdc-pave") + data.load_split("test", "wdc-pave")
    kinds: dict[str, Counter] = {k: Counter() for k in ("pid0_title", "pid1_desc", "all")}
    ceil = Counter()
    for r in recs:
        for attr, variants in r["gold_pid"].items():
            ceil["attrs"] += 1
            ceil["labelled"] += bool(bt.project_all(list(variants), r["text"], len(r["title"])))
            for v, pids in variants.items():
                sp = spans.project(v, r["text"])
                kinds["all"][sp.kind] += 1
                for p in pids:
                    kinds["pid0_title" if p == 0 else "pid1_desc"][sp.kind] += 1
    rows = [{"scope": k, "n": sum(c.values()), **{kk: c[kk] for kk in spans.KINDS},
             **{f"share_{kk}": round(c[kk] / max(1, sum(c.values())), 4) for kk in spans.KINDS}} for k, c in kinds.items()]
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "wdc_bert_spans.csv", index=False)
    md = ["# WDC-PAVE BERT span projection (train_large + test gold; variants projected onto title+description text)", "",
          df.to_markdown(index=False), "",
          f"Extractive ceiling: {ceil['labelled']}/{ceil['attrs']} gold (offer, attribute) pairs get >= 1 labelled span "
          f"({ceil['labelled'] / ceil['attrs']:.4f})."]
    (METRICS / "wdc_bert_spans.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def cmd_spans(_a) -> None:
    if WDC["on"]:
        return cmd_spans_wdc(_a)
    summary = []
    for part in ("train_minus_dev", "dev", "test"):
        recs = data.load_partition(part)
        st = spans.projection_stats(recs)
        oracle = spans.oracle_preds(recs)
        row = {"partition": part, "n_products": len(recs), **st["overall"][0]}
        for m in ("exact", "fuzzy"):
            o = ev.score(recs, oracle, m)["overall"]
            row[f"ceiling_recall_{m}"] = o["recall"]
            row[f"ceiling_f1_{m}"] = o["f1"]
        summary.append(row)
        if part == "train_minus_dev" or part == "test":
            for key in ("by_category", "by_attribute"):
                df = pd.DataFrame(st[key])
                df.insert(0, "partition", part)
                summary_path = METRICS / f"bert_spans_{key}.csv"
                mode, header = ("w", True) if part == "train_minus_dev" else ("a", False)
                df.to_csv(summary_path, mode=mode, header=header, index=False)
    df = pd.DataFrame(summary)
    df.to_csv(METRICS / "bert_spans_summary.csv", index=False)
    cols = ["partition", "n_values", "exact", "normalised", "fuzzy", "none", "partial_word", "share_projected",
            "ceiling_recall_exact", "ceiling_recall_fuzzy"]
    print(df[cols].round(4).to_string(index=False))


# ---------------------------------------------------------------- 4.3
def cmd_train(a) -> None:
    import torch

    ds = WDC["dataset"]
    cfg = wdc_cfg(a) if WDC["on"] else bt.Config(model_dir=str(ROOT / "models" / "bert-base-uncased"), seed=a.seed)
    if a.epochs:
        cfg.epochs = a.epochs
    log = Logger(lg("bert_train.log"))
    schema = data.load_schema(ds)
    train_recs, dev_recs = data.load_partition("train_minus_dev", ds), data.load_partition("dev", ds)
    if a.max_train:
        train_recs = train_recs[: a.max_train]
    device = bt.pick_device(a.device)
    lg("bert_config.json").write_text(json.dumps(
        {**dataclasses.asdict(cfg), "device": str(device), "torch": torch.__version__,
         "formulation": "SU-OpenTag attribute-as-query, BIO, first-subtoken labels",
         "early_stopping_metric": "dev micro F1 (exact, schema protocol)",
         "n_train_products": len(train_recs), "n_dev_products": len(dev_recs)}, indent=2) + "\n")
    with gpu_lock("bert-train") as lk:
        log(f"gpu lock acquired after {lk.wait_s:.1f}s")
        with timing.PeakRSS() as mem:
            hist = bt.train(train_recs, dev_recs, schema, cfg, CKPT, device, log)
    dev_preds = hist.pop("best_dev_preds")
    hist["config"] = dataclasses.asdict(cfg)
    hist |= {"peak_rss_mb": mem.peak_mb, "lock_wait_s": lk.wait_s, "model_size_mb": dir_size_mb(CKPT),
             "device": str(device), "n_train_products": len(train_recs)}
    lg("bert_train.json").write_text(json.dumps(hist, indent=2) + "\n")
    write_jsonl(lg("bert_dev_predictions.jsonl"), pred_rows(dev_recs, dev_preds))
    if WDC["on"]:  # dev curves for plan step 2.1
        (METRICS / "wdc_dev_bert.json").write_text(json.dumps(
            {"config": dataclasses.asdict(cfg), "best_epoch": hist["best_epoch"], "epochs": hist["epochs"],
             "peak_rss_mb": hist["peak_rss_mb"], "peak_mps_driver_mb": hist["peak_mps_driver_mb"]}, indent=2) + "\n")
    log(f"best epoch {hist['best_epoch']} dev exact F1 {hist['best_dev_exact_f1']:.4f}; "
        f"train {hist['train_wall_s']:.0f}s, peak RSS {mem.peak_mb:.0f} MB, MPS {hist['peak_mps_driver_mb']:.0f} MB")


# ---------------------------------------------------------------- 4.4
def _b1_run(tagger, schema, warm, recs, device_label: str, lk_wait: float) -> tuple[dict, dict, dict]:
    lat: dict[str, float] = {}

    def fn(rec):
        t0 = time.perf_counter()
        p = tagger.predict_product(rec, schema[rec["category"]])
        lat[rec["id"]] = time.perf_counter() - t0
        return rec["id"], p

    row, outs = timing.benchmark(fn, warm + recs, METHOD, f"{device_label}_b1", warmup=N_WARMUP, batch_size=1)
    preds = dict(outs)
    row |= {"stage": "inference", "device": device_label, "lock_wait_s": lk_wait,
            "n_sequences": sum(len(schema[r["category"]]) for r in recs)}
    return row, preds, {r["id"]: lat[r["id"]] for r in recs}


def _batched_run(tagger, schema, warm, recs, device_label: str, bs: int, lk_wait: float) -> tuple[dict, dict]:
    """Batches of `bs` sequences over the flattened (product, attribute) list; each sequence gets
    batch time / batch size, a product's latency is the sum over its schema attributes."""
    with timing.PeakRSS() as mem:
        warm_seqs = bt.build_sequences(warm, schema, tagger.tok, tagger.max_len, with_labels=False)
        for i in range(0, len(warm_seqs), bs):
            bt.predict_batch(tagger.model, warm_seqs[i : i + bs], tagger.device)
        seqs = bt.build_sequences(recs, schema, tagger.tok, tagger.max_len, with_labels=False)
        titles = {r["id"]: r["title"] for r in recs}
        per_prod = {r["id"]: 0.0 for r in recs}
        preds: dict[str, dict] = {r["id"]: {} for r in recs}
        total = 0.0
        for i in range(0, len(seqs), bs):
            chunk = seqs[i : i + bs]
            t0 = time.perf_counter()
            wps = bt.predict_batch(tagger.model, chunk, tagger.device)
            dt = time.perf_counter() - t0
            total += dt
            for s, wp in zip(chunk, wps):
                per_prod[s["id"]] += dt / len(chunk)
                preds[s["id"]][s["attr"]] = bt.seq_value(titles[s["id"]], wp)
    lat_ms = [v * 1000 for v in per_prod.values()]
    thr = len(recs) / total
    row = {"method": METHOD, "variant": f"{device_label}_b{bs}", "n_products": len(recs), "warmup": len(warm),
           "batch_size": bs, "latency_p50_ms": timing.percentile(lat_ms, 0.5),
           "latency_p95_ms": timing.percentile(lat_ms, 0.95), "latency_mean_ms": sum(lat_ms) / len(lat_ms),
           "throughput_per_s": thr, "peak_rss_mb": mem.peak_mb, "mps_allocated_mb": timing.mps_allocated_mb(),
           **timing.extrapolate_1m(thr), "stage": "inference", "device": device_label,
           "n_sequences": len(seqs), "lock_wait_s": lk_wait}
    return row, preds


def cmd_test(a) -> None:
    import torch

    if PRED_PATH.exists() and not a.force:
        raise SystemExit(f"{PRED_PATH} exists: the final test run was already made (one-run rule)")
    ds = WDC["dataset"]
    log = Logger(lg("bert_test.log"))
    schema = data.load_schema(ds)
    recs = data.load_partition("test", ds)
    warm = data.load_partition("dev", ds)[:N_WARMUP]  # warm-up on dev products, so every test product is timed
    hist = json.loads(lg("bert_train.json").read_text())
    if WDC["on"]:
        return cmd_test_wdc(a, log, schema, recs, warm, hist)
    size_mb = dir_size_mb(CKPT)
    torch.manual_seed(42)
    rows, info = [], {"lock_wait_s": {}}

    # (1) the single final test run: MPS, batch 1 (one forward per schema attribute)
    with gpu_lock("bert-test-mps-b1") as lk:
        log(f"[mps b1] lock after {lk.wait_s:.1f}s")
        tagger = bt.Tagger(CKPT, torch.device("mps"))
        row, preds, lat = _b1_run(tagger, schema, warm, recs, "mps", lk.wait_s)
    info["lock_wait_s"]["mps_b1"] = lk.wait_s
    write_jsonl(PRED_PATH, pred_rows(recs, preds, lat))
    log(f"wrote {PRED_PATH} ({len(recs)} products)")
    rows.append(row)

    # (2) provisional MPS batch-64 timing
    with gpu_lock("bert-test-mps-b64") as lk:
        log(f"[mps b64] lock after {lk.wait_s:.1f}s")
        row, p64 = _batched_run(tagger, schema, warm, recs, "mps", 64, lk.wait_s)
    info["lock_wait_s"]["mps_b64"] = lk.wait_s
    rows.append(row)
    info["mps_b64_pred_agreement"] = _agreement(preds, p64)
    del tagger
    torch.mps.empty_cache()

    # (3) CPU latency check, batch 1
    with gpu_lock("bert-test-cpu-b1") as lk:
        log(f"[cpu b1] lock after {lk.wait_s:.1f}s")
        tagger = bt.Tagger(CKPT, torch.device("cpu"))
        row, pcpu, _ = _b1_run(tagger, schema, warm, recs, "cpu", lk.wait_s)
        row["mps_allocated_mb"] = None
    info["lock_wait_s"]["cpu_b1"] = lk.wait_s
    rows.append(row)
    info["cpu_b1_pred_agreement"] = _agreement(preds, pcpu)
    info["torch_threads"] = torch.get_num_threads()

    train_row = {c: None for c in timing.EFFICIENCY_COLUMNS} | {
        "method": METHOD, "variant": "train", "n_products": hist.get("n_train_products", 1306), "warmup": 0,
        "batch_size": 32, "peak_rss_mb": hist["peak_rss_mb"], "mps_allocated_mb": hist["peak_mps_driver_mb"],
        "stage": "train", "device": hist["device"], "n_sequences": hist["n_train_sequences"],
        "train_time_s": hist["train_wall_s"], "epochs_run": hist["epochs_run"], "best_epoch": hist["best_epoch"],
        "lock_wait_s": hist["lock_wait_s"]}
    out = []
    for r in [train_row, *rows]:
        r |= {"model_size_mb": size_mb, "provisional": True}
        r.setdefault("train_time_s", hist["train_wall_s"])
        out.append({c: r.get(c) for c in timing.EFFICIENCY_COLUMNS + EXTRA_COLS})
    df = pd.DataFrame(out)
    df.to_csv(EFF_PATH, index=False)
    (LOGS / "bert_test.json").write_text(json.dumps(info, indent=2) + "\n")
    log(json.dumps(info))
    print(df.round(3).to_string(index=False))


def cmd_test_wdc(a, log, schema, recs, warm, hist) -> None:
    """WDC: the single final test run (MPS, batch 1, windows); timing passes live in benchmark_official.py."""
    import torch

    cfg = bt.Config(**{k: v for k, v in hist["config"].items() if k in bt.Config.__dataclass_fields__})
    torch.manual_seed(42)
    with gpu_lock("wdc-bert-test-mps-b1") as lk:
        log(f"[mps b1] lock after {lk.wait_s:.1f}s")
        tagger = bt.Tagger(CKPT, torch.device("mps"), cfg.max_len, cfg)
        n_win, n_tok = {}, {}
        lat: dict[str, float] = {}
        preds: dict[str, dict] = {}
        with timing.PeakRSS() as mem:
            for r in warm + recs:
                t0 = time.perf_counter()
                p = tagger.predict_product(r, schema[r["category"]])
                dt = time.perf_counter() - t0
                if r in recs:
                    preds[r["id"]], lat[r["id"]], n_win[r["id"]] = p, dt, tagger.last_n_windows
                    n_tok[r["id"]] = len(tagger.tok(r["text"], add_special_tokens=False)["input_ids"])
    extra = {i: {"dataset": WDC["dataset"], "n_input_tokens": n_tok[i], "n_windows": n_win[i],
                 "prompt_version": "bert-v2-wdc"} for i in n_win}
    write_jsonl(PRED_PATH, pred_rows(recs, preds, lat, extra))
    log(f"wrote {PRED_PATH} ({len(recs)} products), peak RSS {mem.peak_mb:.0f} MB")


def _agreement(a: dict, b: dict) -> float:
    pairs = [(a[i][k], b[i].get(k)) for i in a for k in a[i]]
    return sum(x == y for x, y in pairs) / len(pairs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("spans")
    t = sub.add_parser("train")
    t.add_argument("--device", default=None)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--epochs", type=int, default=None)
    t.add_argument("--max-train", type=int, default=None, help="first N train products (smoke runs only)")
    s = sub.add_parser("test")
    s.add_argument("--force", action="store_true", help="overwrite an existing final test run (deviation!)")
    for sp in sub.choices.values():
        sp.add_argument("--dataset", choices=("oa-mine", "wdc-pave"), default="oa-mine")
        sp.add_argument("--input", choices=("title", "title+desc"), default="title+desc")
        sp.add_argument("--grad-ckpt", action="store_true")
        sp.add_argument("--out-ckpt", default=None, help="checkpoint dir override (smoke runs)")
    a = ap.parse_args()
    global PRED_PATH, CKPT
    if a.dataset == "wdc-pave":
        WDC.update(on=True, prefix="wdc_", dataset="wdc-pave", input=a.input)
        PRED_PATH = ROOT / "results" / "predictions" / "wdc-pave" / f"{METHOD}.jsonl"
        CKPT = ROOT / "models" / "bert_wdc"
    if a.out_ckpt:
        CKPT = Path(a.out_ckpt)
    {"spans": cmd_spans, "train": cmd_train, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
