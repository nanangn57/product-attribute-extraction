"""Qwen3-0.6B base control (plan steps 3.2-3.3): zero-shot (`zs`) / few-shot (`fs`) on the shared Q6_K GGUF.

Usage:
    python scripts/run_qwen_base.py --variant zs --split dev [--n 20]     # dev (tuning / smoke)
    python scripts/run_qwen_base.py --variant fs --split test             # the ONE final test run
Writes
    dev : results/predictions/oa-mine/qwen_base_<v>_dev[_n<N>].jsonl, results/logs/qwen_base_<v>_dev*.json
    test: results/predictions/oa-mine/qwen_base_<v>.jsonl, results/logs/qwen_base_<v>_test.json,
          and a provisional row in results/metrics/qwen_efficiency.csv.
Test runs are recorded in results/logs/qwen_test_runs.jsonl; a second test run of the same variant
is refused (plan section 2: exactly one test run per variant).
Inference runs inside `gpu_lock` (one lock per job).

WDC-PAVE (additive): --dataset wdc-pave|wdc-pave-norm [--input title|title+desc] uses the v2-wdc / v2-wdc-norm contract
(src/prompts_wdc.py), writes results/predictions/<dataset>/qwen_base__<v>[...].jsonl, logs `wdc_*` under results/logs/ and
results/metrics/wdc_qwen_efficiency.csv; its single-test-run guard keys are prefixed with the dataset.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.gpu_lock import gpu_lock  # noqa: E402
from src.methods import qwen_base as QB  # noqa: E402
from src.timing import PeakRSS  # noqa: E402

PRED_DIR = ROOT / "results" / "predictions" / "oa-mine"
LOG_DIR = ROOT / "results" / "logs"
METRICS = ROOT / "results" / "metrics"
EFF_CSV = METRICS / "qwen_efficiency.csv"
TEST_RUNS = LOG_DIR / "qwen_test_runs.jsonl"


def guard_test(run: str) -> None:
    if TEST_RUNS.exists():
        done = {json.loads(line)["run"] for line in TEST_RUNS.read_text().splitlines() if line.strip()}
        if run in done:
            raise SystemExit(f"{run}: the single test run already happened (see {TEST_RUNS}); refusing to re-run")


def record_test_run(run: str, extra: dict) -> None:
    TEST_RUNS.parent.mkdir(parents=True, exist_ok=True)
    with TEST_RUNS.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"run": run, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}) + "\n")


def append_efficiency(row: dict, path: Path = EFF_CSV) -> None:
    """Upsert one row (key = method, variant) into qwen_efficiency.csv."""
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not df.empty:
        df = df[~((df["method"] == row["method"]) & (df["variant"] == row["variant"]))]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)


def run(variant: str, split: str, n: int | None, lora_path: Path | None = None, method: str = "qwen_base",
        dataset: str = "oa-mine", input_mode: str = "title+desc") -> dict:
    """Shared by run_qwen_base.py and run_qwen_lora.py. Returns the log record."""
    wdc = data.is_wdc(dataset)
    run_name = f"{method}_{variant}" if method == "qwen_base" else method
    if wdc:  # WDC names: <method>[__<variant>] (plan decision 10); title-only diagnostics get an "_title" tag
        run_name = (f"{method}__{variant}" if method == "qwen_base" else method) + ("_title" if input_mode == "title" else "")
    guard_key = f"{dataset}:{run_name}" if wdc else run_name
    if split == "test":
        if n is not None:
            raise SystemExit("--n is only allowed on dev")
        guard_test(guard_key)
    schema = data.load_schema(dataset)
    fewshot = data.load_fewshot(dataset) if variant == "fs" else None
    records = data.load_partition(split, dataset)
    if n is not None:
        records = records[:n]
    suffix = "" if split == "test" else f"_{split}" + (f"_n{n}" if n is not None else "")
    pred_dir = ROOT / "results" / "predictions" / dataset if wdc else PRED_DIR
    log_prefix = "wdc_" if wdc else ""
    pred_path = pred_dir / f"{run_name}{suffix}.jsonl"

    with gpu_lock(f"{run_name} {split}") as lk:
        with PeakRSS() as mem:
            runner = QB.QwenRunner(lora_path=lora_path, dataset=dataset, input_mode=input_mode)
            t0 = time.perf_counter()
            rows = runner.predict_many(records, schema, fewshot, variant=variant)
            wall_s = time.perf_counter() - t0
        mps = None
    summ = QB.summarize(rows, warmup=min(10, len(rows) // 2))
    QB.write_predictions(rows, pred_path)
    rec = {
        "run": run_name, "dataset": dataset, "split": split, "n": len(rows), "variant": variant, "pred_path": str(pred_path.relative_to(ROOT)),
        "gpu_lock_wait_s": round(lk.wait_s, 2), "wall_s": round(wall_s, 2), "peak_rss_mb": round(mem.peak_mb, 1),
        "config": runner.config, "summary": summ,
    }
    log_path = LOG_DIR / f"{log_prefix}{run_name}{suffix if suffix else '_test'}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if split == "test":
        record_test_run(guard_key, {"pred_path": rec["pred_path"], "n": len(rows)})
        extra = {"split": split, "provisional": True, "gpu_lock_wait_s": rec["gpu_lock_wait_s"],
                 "model_load_s": runner.config["load_s"]}
        if lora_path is not None:
            extra["adapter_mb"] = round(Path(lora_path).stat().st_size / 1e6, 2)
        extra["base_gguf_mb"] = round(QB.GGUF.stat().st_size / 1e6, 2)
        append_efficiency(QB.efficiency_row(rows, method, variant, warmup=10, peak_rss_mb=mem.peak_mb,
                                            mps_mb=mps, **extra),
                          METRICS / f"wdc_qwen_efficiency_{dataset}.csv" if wdc else EFF_CSV)
    print(json.dumps({k: v for k, v in rec.items() if k != "config"}, indent=2))
    print(f"wrote {pred_path.relative_to(ROOT)} and {log_path.relative_to(ROOT)}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=("zs", "fs"), required=True)
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--n", type=int, default=None, help="first N products (dev only)")
    ap.add_argument("--dataset", choices=("oa-mine", "wdc-pave", "wdc-pave-norm"), default="oa-mine")
    ap.add_argument("--input", choices=("title", "title+desc"), default="title+desc")
    a = ap.parse_args()
    run(a.variant, a.split, a.n, dataset=a.dataset, input_mode=a.input)


if __name__ == "__main__":
    main()
