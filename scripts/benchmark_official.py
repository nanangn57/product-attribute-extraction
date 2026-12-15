"""Phase 7: official, SEQUENTIAL efficiency benchmark (plan §4.2 / step 7.1-7.2, Wave 4).

Re-times the frozen Wave 3 models on the OA-Mine test set (491 products) with the Wave 3 settings:
10 warm-up products excluded, batch 1 (BERT also MPS batch 64 and a CPU batch-1 check), the same
llama.cpp / PAW runtime settings, GPU lock held, nothing else running. Each job does `--passes`
timed passes (default 3, plan §4.2) in one process; the official row is the per-metric median and
the range (min/max) is kept.

These runs regenerate outputs for the same frozen models; they are NOT new test evaluations.
Outputs go to results/tmp/phase7/ (git-ignored) and are only used for the determinism check
(share of products whose `pred` is identical to the Wave 3 prediction file).

    python scripts/benchmark_official.py run --job bert_mps_b1|bert_mps_b64|bert_cpu_b1|qwen_base_zs|qwen_base_fs|qwen_lora|paw
    python scripts/benchmark_official.py collect     # results/metrics/<method>_efficiency_official.csv
    python scripts/benchmark_official.py pareto      # reports/figures/pareto.png

WDC-PAVE (additive, Phase 3.7): `--dataset wdc-pave|wdc-pave-norm` (before the subcommand) times the same jobs on the WDC test
set with the v2-wdc contract (BERT: batch-1 jobs with 512-token windows; no b64 job), writes results/logs/wdc_phase7_<ds>_<job>.json
and, with `collect`, results/metrics/wdc_efficiency.md. BERT + rules latency = BERT latency + the normaliser time per product.

Training / setup cost rows are copied from the Wave 3 lock-held logs (BERT, LoRA) and the PAW
compile log; they are labelled `source=wave3_lock_held` / `wave3_hosted_compile`.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, timing  # noqa: E402
from src.gpu_lock import gpu_lock  # noqa: E402

PRED_DIR = ROOT / "results" / "predictions" / "oa-mine"
TMP = ROOT / "results" / "tmp" / "phase7"
LOGS = ROOT / "results" / "logs"
METRICS = ROOT / "results" / "metrics"
FIG = ROOT / "reports" / "figures"
N_WARMUP = 10
DS = {"name": "oa-mine", "input": "title+desc"}


def _wdc() -> bool:
    return data.is_wdc(DS["name"])


def _log_path(job: str) -> Path:
    return LOGS / (f"wdc_phase7_{DS['name']}_{job}.json" if _wdc() else f"phase7_{job}.json")


JOBS = ("bert_mps_b1", "bert_mps_b64", "bert_cpu_b1", "qwen_base_zs", "qwen_base_fs", "qwen_lora", "paw")
# job -> (method file name, Wave 3 prediction file used for the determinism check)
WAVE3 = {"bert_mps_b1": "bert", "bert_mps_b64": "bert", "bert_cpu_b1": "bert", "qwen_base_zs": "qwen_base_zs",
         "qwen_base_fs": "qwen_base_fs", "qwen_lora": "qwen_lora", "paw": "paw"}


def _mb(p: Path) -> float:
    return (sum(x.stat().st_size for x in p.rglob("*") if x.is_file()) if p.is_dir() else p.stat().st_size) / 1e6


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_preds(path: Path) -> dict[str, dict]:
    return {json.loads(line)["id"]: json.loads(line)["pred"] for line in path.read_text().splitlines() if line.strip()}


def determinism(rows: list[dict], wave3: Path) -> dict:
    ref = _read_preds(wave3)
    new = {r["id"]: r["pred"] for r in rows}
    same = sum(new.get(i) == p for i, p in ref.items())
    pairs = [(p[a], new.get(i, {}).get(a)) for i, p in ref.items() for a in p]
    return {"n_products": len(ref), "identical_products": same, "identical_share": same / len(ref),
            "identical_attr_share": sum(x == y for x, y in pairs) / len(pairs)}


# ------------------------------------------------------------------------------------------- jobs
def job_bert(job: str, passes: int) -> list[dict]:
    import torch

    from scripts import run_bert as RB
    from src.methods import bert_tagger as bt

    ds = DS["name"]
    schema = data.load_schema(ds)
    recs = data.load_partition("test", ds)
    warm = data.load_partition("dev", ds)[:N_WARMUP]  # Wave 3 setting: warm-up on dev, every test product timed
    device = "cpu" if job == "bert_cpu_b1" else "mps"
    out = []
    cfg = None
    if _wdc():
        if job.endswith("_b64"):
            raise SystemExit("WDC BERT is timed at batch 1 only (windowed inputs)")
        RB.CKPT = ROOT / "models" / "bert_wdc"
        hist = json.loads((LOGS / "wdc_bert_train.json").read_text())
        cfg = bt.Config(**{k: v for k, v in hist["config"].items() if k in bt.Config.__dataclass_fields__})
    with gpu_lock(f"phase7 {job}") as lk:
        torch.manual_seed(42)
        tagger = bt.Tagger(RB.CKPT, torch.device(device), cfg.max_len if cfg else 64, cfg)
        for k in range(1, passes + 1):
            if job.endswith("_b64"):
                row, preds = RB._batched_run(tagger, schema, warm, recs, device, 64, lk.wait_s)
                lat = {}
            else:
                row, preds, lat = RB._b1_run(tagger, schema, warm, recs, device, lk.wait_s)
            if device == "cpu":
                row["mps_allocated_mb"] = None
            rows = RB.pred_rows(recs, preds, lat)
            _write_jsonl(TMP / f"{job}_pass{k}.jsonl", rows)
            row |= {"pass": k, "torch_threads": torch.get_num_threads()}
            out.append(row)
            print(f"[{job}] pass {k}: p50 {row['latency_p50_ms']:.1f} ms, {row['throughput_per_s']:.2f}/s", flush=True)
    return out


def job_qwen(job: str, passes: int) -> list[dict]:
    from src.methods import qwen_base as QB

    ds = DS["name"]
    schema = data.load_schema(ds)
    recs = data.load_partition("test", ds)
    variant = "fs" if job == "qwen_base_fs" else "zs"
    fewshot = data.load_fewshot(ds) if variant == "fs" else None
    lora = ROOT / "models" / "qwen_lora" / "qwen_lora_adapter.gguf" if job == "qwen_lora" else None
    if lora and _wdc():
        lora = ROOT / "models" / ("qwen_lora_wdc_norm" if ds == "wdc-pave-norm" else "qwen_lora_wdc") / "qwen_lora_adapter.gguf"
    method = "qwen_lora" if lora else "qwen_base"
    out = []
    with gpu_lock(f"phase7 {job}") as lk:
        runner = QB.QwenRunner(lora_path=lora, dataset=ds, input_mode=DS["input"])
        for k in range(1, passes + 1):
            with timing.PeakRSS() as mem:
                rows = runner.predict_many(recs, schema, fewshot, variant=variant, progress_every=100)
            _write_jsonl(TMP / f"{job}_pass{k}.jsonl", rows)
            row = QB.efficiency_row(rows, method, variant, warmup=N_WARMUP, peak_rss_mb=mem.peak_mb)
            row |= {"pass": k, "lock_wait_s": lk.wait_s, "model_load_s": runner.config["load_s"]}
            out.append(row)
            print(f"[{job}] pass {k}: p50 {row['latency_p50_ms']:.1f} ms, {row['throughput_per_s']:.3f}/s", flush=True)
        del runner
    return out


def job_paw(passes: int) -> list[dict]:
    from scripts import run_paw as RP
    from src.methods import paw as M

    M.configure(DS["name"], DS["input"])
    reg = M.load_programs()
    revision = reg["final_revision"]
    programs = M.program_ids(revision)
    recs = data.load_partition("test", DS["name"])
    out = []
    for k in range(1, passes + 1):  # run_programs takes the GPU lock itself (one lock per pass)
        rows, summ = RP.run_programs(recs, programs, f"phase7 paw pass{k}", revision)
        _write_jsonl(TMP / f"paw_pass{k}.jsonl", rows)
        row = {"method": "paw", "variant": f"spec_{revision}", "n_products": summ["n_products"], "warmup": N_WARMUP,
               "batch_size": 1, "latency_p50_ms": summ["latency_p50_ms"], "latency_p95_ms": summ["latency_p95_ms"],
               "latency_mean_ms": summ["latency_mean_ms"], "throughput_per_s": summ["throughput_per_s"],
               "peak_rss_mb": summ["peak_rss_mb"], "mps_allocated_mb": None,
               **timing.extrapolate_1m(summ["throughput_per_s"]),
               "gen_tokens_per_s": summ["gen_tokens_per_s"], "completion_tokens_mean": summ["gen_tokens_mean"],
               "prompt_tokens_mean": summ["input_tokens_mean"], "parse_fail_rate": summ["parse_fail_rate"],
               "program_load_s_mean": summ["program_load_s_mean"],
               "end_to_end_products_per_s": summ["end_to_end_products_per_s"],
               "lock_wait_s": summ["gpu_lock_wait_s"], "pass": k}
        out.append(row)
        print(f"[paw] pass {k}: p50 {row['latency_p50_ms']:.1f} ms, {row['throughput_per_s']:.3f}/s", flush=True)
    return out


def cmd_run(a) -> None:
    t0 = time.time()
    if a.job.startswith("bert"):
        passes = job_bert(a.job, a.passes)
    elif a.job == "paw":
        passes = job_paw(a.passes)
    else:
        passes = job_qwen(a.job, a.passes)
    det = []
    for k in range(1, a.passes + 1):
        rows = [json.loads(x) for x in (TMP / f"{a.job}_pass{k}.jsonl").read_text().splitlines()]
        ref = WAVE3[a.job]
        if _wdc():  # WDC prediction file names: <method>[__<variant>]
            ref = ref.replace("qwen_base_zs", "qwen_base__zs").replace("qwen_base_fs", "qwen_base__fs")
        det.append({"pass": k, **determinism(rows, PRED_DIR / f"{ref}.jsonl")})
    rec = {"job": a.job, "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
           "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "passes": passes, "determinism_vs_wave3": det}
    path = _log_path(a.job)
    path.write_text(json.dumps(rec, indent=2, default=str) + "\n")
    print(json.dumps(det, indent=1))
    print(f"wrote {path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------------------- collect
SIZE_COLS = ["model_size_mb", "base_model_mb", "adapter_mb", "prefix_kv_cache_mb"]


def _official_row(job: str) -> dict:
    rec = json.loads(_log_path(job).read_text())
    ps = rec["passes"]
    med = lambda k: statistics.median(p[k] for p in ps) if all(p.get(k) is not None for p in ps) else None  # noqa: E731
    thr = med("throughput_per_s")
    row = {c: ps[0].get(c) for c in timing.EFFICIENCY_COLUMNS}
    for c in ("latency_p50_ms", "latency_p95_ms", "latency_mean_ms", "throughput_per_s", "mps_allocated_mb"):
        row[c] = med(c)
    row["peak_rss_mb"] = max(p["peak_rss_mb"] for p in ps)
    row |= timing.extrapolate_1m(thr)
    row |= {
        "stage": "inference", "job": job, "n_passes": len(ps),
        "latency_p50_ms_min": min(p["latency_p50_ms"] for p in ps), "latency_p50_ms_max": max(p["latency_p50_ms"] for p in ps),
        "throughput_min": min(p["throughput_per_s"] for p in ps), "throughput_max": max(p["throughput_per_s"] for p in ps),
        "power_w": timing.ASSUMED_POWER_W, "power_source": "assumed (powermetrics needs sudo)",
        "usd_per_kwh": timing.USD_PER_KWH, "hardware_usd_amortised": f"{timing.HARDWARE_USD}/{timing.HARDWARE_YEARS}y",
        "determinism_identical_share": rec["determinism_vs_wave3"][0]["identical_share"],
        "determinism_identical_share_all_passes": min(d["identical_share"] for d in rec["determinism_vs_wave3"]),
        "timed_at": rec["started"], "source": "phase7_sequential", "provisional": False,
    }
    for c in ("gen_tokens_per_s", "prompt_tokens_mean", "completion_tokens_mean", "parse_fail_rate",
              "program_load_s_mean", "end_to_end_products_per_s", "torch_threads", "model_load_s"):
        if ps[0].get(c) is not None:
            row[c] = med(c) if isinstance(ps[0][c], (int, float)) else ps[0][c]
    row["device"] = ("cpu" if "cpu" in job else "mps") if job.startswith("bert") else "metal (llama.cpp)"
    return row


def _sizes(method: str) -> dict:
    base = ROOT / "models" / "Qwen3-0.6B-GGUF" / "qwen3-0.6b-q6_k.gguf"
    if method == "bert":
        return {"model_size_mb": _mb(ROOT / "models" / "bert_tagger")}
    if method.startswith("qwen_base"):
        return {"model_size_mb": _mb(base), "base_model_mb": _mb(base), "adapter_mb": 0.0}
    if method == "qwen_lora":
        ad = _mb(ROOT / "models" / "qwen_lora" / "qwen_lora_adapter.gguf")
        return {"model_size_mb": _mb(base) + ad, "base_model_mb": _mb(base), "adapter_mb": ad}
    from src.methods import paw as M

    rev = M.load_programs()["final_revision"]
    sz = [M.artifact_sizes(p) for p in M.program_ids(rev).values()]
    ad = sum(s["adapter_mb"] for s in sz)
    kv = sum(s["prefix_kv_cache_mb"] or 0 for s in sz)
    return {"model_size_mb": _mb(base) + ad + kv, "base_model_mb": _mb(base), "adapter_mb": ad,
            "prefix_kv_cache_mb": kv, "n_programs": len(sz)}


def _setup_row(method: str) -> dict | None:
    blank = {c: None for c in timing.EFFICIENCY_COLUMNS}
    if method == "bert":
        h = json.loads((LOGS / "bert_train.json").read_text())
        return blank | {"method": "bert", "variant": "train", "n_products": h["n_train_products"], "warmup": 0,
                        "batch_size": 32, "peak_rss_mb": h["peak_rss_mb"], "mps_allocated_mb": h["peak_mps_driver_mb"],
                        "stage": "train", "device": h["device"], "train_time_s": h["train_wall_s"],
                        "epochs_run": h["epochs_run"], "best_epoch": h["best_epoch"], "lock_wait_s": h["lock_wait_s"],
                        "source": "wave3_lock_held (results/logs/bert_train.json)", "provisional": False}
    if method == "qwen_lora":
        h = json.loads((LOGS / "qwen_lora_train.json").read_text())
        return blank | {"method": "qwen_lora", "variant": "train", "n_products": h["stats"]["n_train"], "warmup": 0,
                        "batch_size": h["effective_batch"], "peak_rss_mb": h["peak_rss_mb"],
                        "mps_allocated_mb": h["peak_mps_mb"], "stage": "train", "device": h["device"],
                        "train_time_s": h["train_s"], "epochs_run": h["epochs"], "best_epoch": h["best_epoch"],
                        "lock_wait_s": h["gpu_lock_wait_s"],
                        "source": "wave3_lock_held (results/logs/qwen_lora_train.json)", "provisional": False}
    if method == "paw":
        from src.methods import paw as M

        reg = M.load_programs()
        rev = reg["revisions"][reg["final_revision"]]
        cs = {c: rev[c]["compile_s"] for c in sorted(rev)}
        return blank | {"method": "paw", "variant": "compile", "n_products": None, "stage": "setup_compile",
                        "device": "hosted", "train_time_s": round(sum(cs.values()), 2),
                        "setup_compile_s_mean": round(statistics.fmean(cs.values()), 2),
                        "setup_compile_s_max": max(cs.values()), "setup_compile_s_by_program": json.dumps(cs),
                        "source": "wave3_hosted_compile (data/paw_specs/programs.json); remote compute, unpriced",
                        "provisional": False}
    return None


OFFICIAL = {"bert": ["bert_mps_b1", "bert_mps_b64", "bert_cpu_b1"], "qwen_base_zs": ["qwen_base_zs"],
            "qwen_base_fs": ["qwen_base_fs"], "qwen_lora": ["qwen_lora"], "paw": ["paw"]}


def cmd_collect_wdc() -> None:
    """results/metrics/wdc_efficiency.md from the WDC phase-7 logs (median over passes; 1M extrapolation)."""
    import pandas as pd

    from src import prompts_wdc as PW

    rows = []
    for job in JOBS:
        if not _log_path(job).exists():
            continue
        r = _official_row(job)
        r["n_ctx"] = None if job.startswith("bert") else PW.N_CTX_V2
        rows.append(r)
    cols = ["job", "latency_p50_ms", "latency_p95_ms", "throughput_per_s", "peak_rss_mb", "n_ctx", "hours_per_1M",
            "energy_kwh_per_1M", "cost_usd_per_1M", "determinism_identical_share"]
    df = pd.DataFrame(rows)
    md = [f"# WDC-PAVE efficiency ({DS['name']}, official sequential pass; batch 1, 10 warm-up products excluded)", "",
          df[[c for c in cols if c in df]].round(3).to_markdown(index=False), ""]
    (METRICS / "wdc_efficiency.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def cmd_collect(_a) -> None:
    import pandas as pd

    if _wdc():
        return cmd_collect_wdc()

    summary = []
    for method, jobs in OFFICIAL.items():
        rows = []
        setup = _setup_row(method)
        if setup:
            rows.append(setup)
        for j in jobs:
            r = _official_row(j)
            if method.startswith("qwen_base"):
                r["method"] = method  # file name = run name (qwen_base_zs / qwen_base_fs)
            rows.append(r)
        sizes = _sizes(method)
        rows = [r | sizes for r in rows]
        df = pd.DataFrame(rows)
        front = [c for c in timing.EFFICIENCY_COLUMNS + ["stage", "device", "job", "n_passes", *sizes] if c in df]
        df = df[front + [c for c in df.columns if c not in front]]
        path = METRICS / f"{method}_efficiency_official.csv"
        df.to_csv(path, index=False)
        print(f"wrote {path.relative_to(ROOT)}")
        summary += [r for r in rows if r.get("stage") == "inference"]
    cols = ["method", "variant", "latency_p50_ms", "latency_p95_ms", "throughput_per_s", "peak_rss_mb",
            "model_size_mb", "hours_per_1M", "energy_kwh_per_1M", "cost_usd_per_1M", "determinism_identical_share"]
    print(pd.DataFrame(summary)[cols].round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------- pareto
def f1_exact(run: str) -> tuple[float, float, float]:
    import pandas as pd

    df = pd.read_csv(METRICS / f"{run}_accuracy.csv")
    r = df[(df.split == "test") & (df.subset == "all") & (df.protocol == "extractgpt") & (df["mode"] == "exact")].iloc[0]
    return r.f1, r.f1_ci_low, r.f1_ci_high


def cmd_pareto(_a) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import pandas as pd

    pts = []
    for method in OFFICIAL:
        df = pd.read_csv(METRICS / f"{method}_efficiency_official.csv")
        f1, _lo, _hi = f1_exact(method)
        for _, r in df[df.stage == "inference"].iterrows():
            if method == "bert" and r.variant != "mps_b64":
                continue
            pts.append({"label": method, "f1": f1, "thr": r.throughput_per_s})
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for p in pts:
        ax.plot(p["thr"], p["f1"], "o")
        ax.annotate(p["label"], (p["thr"], p["f1"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    # Pareto-optimal points (no other point is at least as fast AND at least as accurate, one strictly)
    front = [p for p in pts if not any(q is not p and q["thr"] >= p["thr"] and q["f1"] >= p["f1"]
                                       and (q["thr"] != p["thr"] or q["f1"] > p["f1"]) for q in pts)]
    ax.scatter([p["thr"] for p in front], [p["f1"] for p in front], s=180, facecolors="none", edgecolors="k",
               label="Pareto-optimal")
    ax.set_xscale("log")
    ax.margins(x=0.15)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("products per second (log scale)")
    ax.set_ylabel("F1 (exact match, test)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("OA-Mine test (491 products): accuracy against speed (better = up and right)", fontsize=10)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "pareto.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("oa-mine", "wdc-pave", "wdc-pave-norm"), default="oa-mine")
    ap.add_argument("--input", choices=("title", "title+desc"), default="title+desc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--job", required=True, choices=JOBS)
    r.add_argument("--passes", type=int, default=3)
    sub.add_parser("collect")
    sub.add_parser("pareto")
    a = ap.parse_args()
    global PRED_DIR, TMP
    DS.update(name=a.dataset, input=a.input)
    if data.is_wdc(a.dataset):
        PRED_DIR = ROOT / "results" / "predictions" / a.dataset
        TMP = ROOT / "results" / "tmp" / "phase7" / a.dataset
    {"run": cmd_run, "collect": cmd_collect, "pareto": cmd_pareto}[a.cmd](a)


if __name__ == "__main__":
    main()
