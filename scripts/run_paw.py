"""Phase 6 runner: Program-as-Weights (PAW) on OA-Mine (Wave 3, Track C).

Subcommands (hosted compiles run OUTSIDE the GPU lock; every local inference job takes the lock):
    python scripts/run_paw.py specs    --revision r0          # render data/paw_specs/r0/<category>.txt
    python scripts/run_paw.py compile  --revision r0          # hosted compile x10 (+ download), log ids
    python scripts/run_paw.py run      --revision r0 --split dev
    python scripts/run_paw.py finalize --revision r1          # freeze: copy specs to data/paw_specs/<cat>.txt
    python scripts/run_paw.py run      --split test           # ONE final test run with the final programs
    python scripts/run_paw.py base     --variant zeroshot     # control: adapter-free base in PAW runtime (dev)
    python scripts/run_paw.py parity   --n 20                 # PAW base runtime vs llama-cpp + GEN_KWARGS (dev)

WDC-PAVE (additive): `--dataset wdc-pave|wdc-pave-norm` (before the subcommand) selects the v2-wdc / v2-wdc-norm contract:
specs in data/paw_specs/<dataset>/ (render with `specs`), its own programs.json, n_ctx = N_CTX_V2, max_tokens = MAX_TOKENS_V2,
program input "Title: ...\\nDescription: ...", outputs under results/predictions/<dataset>/ and wdc_* logs / metrics.
Compiles are public and consume credits (5 + 5 approved, Phase 3): `compile` is NOT run in the implementation phases.

Outputs: results/predictions/oa-mine/paw*.jsonl, results/metrics/paw_efficiency.csv (test run only),
results/logs/paw_*. Evaluate with scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, prompts as P, timing  # noqa: E402
from src.gpu_lock import gpu_lock  # noqa: E402
from src.methods import paw as M  # noqa: E402

PRED_DIR = ROOT / "results" / "predictions" / "oa-mine"
LOG_DIR = ROOT / "results" / "logs"
METRICS = ROOT / "results" / "metrics"
WARMUP = 10

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------- specs
def log_name(name: str) -> str:
    return f"wdc_{M.DATASET}_{name}" if data.is_wdc(M.DATASET) else name


def cmd_specs(a) -> None:
    for cat, p in M.write_specs(a.revision).items():
        print(f"{cat:20s} {len(p.read_text()):5d} chars -> {p.relative_to(ROOT)}")
        if data.is_wdc(M.DATASET):  # WDC has a single revision: also write the final spec path
            shutil.copyfile(p, M.spec_path(cat))


def check_spec_titles(specs: dict[str, str]) -> None:
    """Specs may only contain few-shot (train) titles: assert no dev or test title appears."""
    banned = [r["title"] for r in data.load_partition("dev", M.DATASET) + data.load_partition("test", M.DATASET)]
    fs = {ex["title"] for exs in data.load_fewshot(M.DATASET).values() for ex in exs}
    for cat, s in specs.items():
        for t in banned:
            if t in s and t not in fs:
                raise SystemExit(f"spec {cat!r} contains a dev/test title: {t!r}")


# ----------------------------------------------------------------------------------------- compile
def cmd_compile(a) -> None:
    specs = M.render_all_specs(a.revision)
    check_spec_titles(specs)
    M.write_specs(a.revision)
    reg = M.load_programs()
    rev = reg["revisions"].setdefault(a.revision, {})
    t_all = time.perf_counter()
    for cat, spec in specs.items():
        if cat in rev and rev[cat].get("program_id") and rev[cat].get("spec_sha256") == M.sha256_text(spec) and not a.force:
            print(f"{cat}: already compiled -> {rev[cat]['program_id']}")
            continue
        print(f"{cat}: compiling ({len(spec)} chars) ...", flush=True)
        rec = M.compile_spec(spec)
        rec["spec_path"] = str(M.spec_path(cat, a.revision).relative_to(ROOT))
        rec["compiled_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        if rec.get("program_id"):
            rec.update(M.prepare(rec["program_id"]))
            print(f"  -> {rec['program_id']} in {rec['compile_s']}s (server_cached={rec['server_cached']}, "
                  f"adapter {rec.get('adapter_mb')} MB)", flush=True)
        else:
            print(f"  FAILED after {rec['attempts']} attempts: {rec['errors'][-1:]}", flush=True)
        rev[cat] = rec
        M.save_programs(reg)  # persist after every program
    print(f"total wall {time.perf_counter() - t_all:.1f}s")
    _write_json(LOG_DIR / f"{log_name('paw_compile')}_{a.revision}.json", rev)
    failed = [c for c in specs if not rev.get(c, {}).get("program_id")]
    if failed:
        raise SystemExit(f"compile failed for {failed} (plan R1)")


def cmd_finalize(a) -> None:
    reg = M.load_programs()
    rev = reg["revisions"].get(a.revision)
    if not rev or len(M.program_ids(a.revision)) != len(data.load_schema(M.DATASET)):
        raise SystemExit(f"revision {a.revision} is not fully compiled")
    for cat in rev:
        shutil.copyfile(M.spec_path(cat, a.revision), M.spec_path(cat))
    reg["final_revision"] = a.revision
    reg["final_programs"] = M.program_ids(a.revision)
    M.save_programs(reg)
    print(f"final revision = {a.revision}; specs copied to {M.SPEC_DIR.relative_to(ROOT)}/<category>.txt")


# -------------------------------------------------------------------------------------- inference
def _stats(rows: list[dict], warmup: int) -> dict:
    lat = [r["latency_s"] * 1000 for r in rows[warmup:]]
    total_s = sum(lat) / 1000
    thr = len(lat) / total_s if total_s > 0 else float("nan")
    gen = [r["gen_tokens"] for r in rows[warmup:] if r.get("gen_tokens") is not None]
    inp = [r["input_tokens"] for r in rows if r.get("input_tokens") is not None]
    return {
        "n_products": len(lat), "latency_p50_ms": timing.percentile(lat, 0.5),
        "latency_p95_ms": timing.percentile(lat, 0.95), "latency_mean_ms": statistics.fmean(lat) if lat else None,
        "throughput_per_s": thr, "gen_tokens_per_s": (sum(gen) / total_s) if gen and total_s else None,
        "gen_tokens_mean": statistics.fmean(gen) if gen else None,
        "input_tokens_mean": statistics.fmean(inp) if inp else None,
        "parse_fail_rate": sum(r["parse_failed"] for r in rows) / len(rows),
        "invalid_attr_rate": sum(bool(r["invalid_keys"]) for r in rows) / len(rows),
        "stage_counts": {s: sum(r["stage"] == s for r in rows) for s in ("strict", "block", "repair", "regex", "failed")},
    }


def run_programs(records: list[dict], programs: dict[str, str], tag: str, variant: str) -> tuple[list[dict], dict]:
    """Route each product to its category's program (one load per category), inside the GPU lock."""
    schema = data.load_schema(M.DATASET)
    records = M.order_by_category(records)
    rows, per_cat = [], {}
    with gpu_lock(tag) as lk:
        t_start = time.perf_counter()
        with timing.PeakRSS() as mem:
            for cat in sorted({r["category"] for r in records}):
                t0 = time.perf_counter()
                fn = M.load_program(programs[cat])
                load_s = time.perf_counter() - t0
                cat_rows = []
                for r in (x for x in records if x["category"] == cat):
                    x = M.program_input(r)
                    if data.is_wdc(M.DATASET):  # never truncate: the program input + generation must fit n_ctx
                        n_in = len(fn._llm.tokenize(x.encode(), add_bos=False, special=True))
                        if n_in + M.MAX_TOKENS + 512 > M.N_CTX:
                            raise SystemExit(f"{r['id']}: {n_in} input tokens do not fit n_ctx {M.N_CTX}")
                    out = M.predict_one(fn, cat, schema[cat], r["title"], input_text=x)
                    cat_rows.append({"id": r["id"], "category": cat, "title": r["title"], **out,
                                     "variant": variant, "program_id": programs[cat], "dataset": M.DATASET})
                fn.close()
                per_cat[cat] = {"program_id": programs[cat], "load_s": round(load_s, 3), "n": len(cat_rows),
                                "first_call_ms": round(cat_rows[0]["latency_s"] * 1000, 1),
                                "parse_fail": sum(x["parse_failed"] for x in cat_rows)}
                print(f"  {cat:20s} load {load_s:5.2f}s  n={len(cat_rows)}  "
                      f"p50 {statistics.median(x['latency_s'] for x in cat_rows) * 1000:6.0f} ms  "
                      f"parse_fail {per_cat[cat]['parse_fail']}", flush=True)
                rows += cat_rows
        wall_s = time.perf_counter() - t_start
    summ = {"tag": tag, "variant": variant, "gpu_lock_wait_s": round(lk.wait_s, 2), "wall_s_in_lock": round(wall_s, 2),
            "peak_rss_mb": round(mem.peak_mb, 1), "end_to_end_products_per_s": len(rows) / wall_s,
            "program_load_s_mean": statistics.fmean(v["load_s"] for v in per_cat.values()),
            "program_load_s_total": sum(v["load_s"] for v in per_cat.values()),
            "per_category": per_cat, **_stats(rows, WARMUP)}
    return rows, summ


def cmd_run(a) -> None:
    reg = M.load_programs()
    revision = a.revision or reg.get("final_revision")
    if a.split == "test":
        if not reg.get("final_revision") or revision != reg["final_revision"]:
            raise SystemExit("test run requires `finalize` first and uses only the final revision")
        out = PRED_DIR / "paw.jsonl"
        if data.is_wdc(M.DATASET):
            out = PRED_DIR / ("paw.jsonl" if a.input == "title+desc" else "paw_title.jsonl")
        if out.exists() and not a.force_overwrite_test:
            raise SystemExit(f"{out} exists: the test set is run exactly once (plan §2)")
        name = "paw"
    else:
        if a.split != "dev":
            raise SystemExit("only --split dev (tuning) or test (final) are allowed")
        name = f"paw_dev_{revision}"
        out = PRED_DIR / f"{name}.jsonl"
    programs = M.program_ids(revision)
    if len(programs) != len(data.load_schema(M.DATASET)):
        raise SystemExit(f"revision {revision} has {len(programs)}/{len(data.load_schema(M.DATASET))} compiled programs")
    records = data.load_partition(a.split, M.DATASET)
    print(f"PAW {revision} on {a.split}: {len(records)} products")
    rows, summ = run_programs(records, programs, f"paw-{a.split}-{revision}", f"{revision}")
    summ |= {"split": a.split, "revision": revision, "base_model": str(M.base_model_path().relative_to(ROOT)),
             "max_tokens": M.MAX_TOKENS, "temperature": M.TEMPERATURE, "n_ctx": M.N_CTX,
             "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _write_jsonl(out, rows)
    _write_json(LOG_DIR / f"{log_name(name)}_run.json", summ)
    print(json.dumps({k: v for k, v in summ.items() if k != "per_category"}, indent=1, default=str))
    if a.split == "test":
        write_efficiency(summ, reg, revision)


def write_efficiency(summ: dict, reg: dict, revision: str) -> None:
    rev = reg["revisions"][revision]
    compile_s = {cat: rev[cat]["compile_s"] for cat in sorted(rev)}
    adapters = [rev[c].get("adapter_mb") or M.artifact_sizes(rev[c]["program_id"])["adapter_mb"] for c in rev]
    prefix = [M.artifact_sizes(rev[c]["program_id"])["prefix_kv_cache_mb"] or 0 for c in rev]
    row = {
        "method": "paw", "variant": f"spec_{revision}", "n_products": summ["n_products"], "warmup": WARMUP,
        "batch_size": 1, "latency_p50_ms": summ["latency_p50_ms"], "latency_p95_ms": summ["latency_p95_ms"],
        "latency_mean_ms": summ["latency_mean_ms"], "throughput_per_s": summ["throughput_per_s"],
        "peak_rss_mb": summ["peak_rss_mb"], "mps_allocated_mb": None,
        **timing.extrapolate_1m(summ["throughput_per_s"]),
        # PAW-specific columns (setup cost = hosted compile, remote compute not priced)
        "setup_compile_s_total": round(sum(compile_s.values()), 2),
        "setup_compile_s_mean": round(statistics.fmean(compile_s.values()), 2),
        "setup_compile_s_max": round(max(compile_s.values()), 2),
        "setup_compile_s_by_program": json.dumps(compile_s),
        "setup_compute": "hosted PAW compiler (4B), remote compute not priced",
        "n_programs": len(rev), "adapter_mb_per_program": round(statistics.fmean(adapters), 2),
        "adapter_mb_total": round(sum(adapters), 1), "prefix_kv_cache_mb_total": round(sum(prefix), 1),
        "base_model_mb": round(M.base_model_path().stat().st_size / 1e6, 1),
        "program_load_s_mean": round(summ["program_load_s_mean"], 3),
        "end_to_end_products_per_s": round(summ["end_to_end_products_per_s"], 3),
        "gen_tokens_per_s": summ["gen_tokens_per_s"], "gen_tokens_mean": summ["gen_tokens_mean"],
        "input_tokens_mean": summ["input_tokens_mean"], "parse_fail_rate": summ["parse_fail_rate"],
        "invalid_attr_rate": summ["invalid_attr_rate"], "gpu_lock_wait_s": summ["gpu_lock_wait_s"],
        "runtime": f"programasweights 0.4.14 / llama-cpp-python 0.3.36 Metal, Q6_K base + LoRA, n_ctx {M.N_CTX}",
        "provisional": "Wave 3 timing; official numbers from Phase 7",
    }
    path = METRICS / (f"wdc_paw_efficiency_{M.DATASET}.csv" if data.is_wdc(M.DATASET) else "paw_efficiency.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print(f"wrote {path.relative_to(ROOT)}")


# --------------------------------------------------------------------------- base-runtime control
def cmd_base(a) -> None:
    """Adapter-free Qwen3-0.6B in PAW's runtime (default ChatML/no-think template) on dev, fed the
    frozen §6 user message (zero-shot or few-shot) -> same prompt as the qwen_base control."""
    schema, fewshot = data.load_schema(), data.load_fewshot()
    records = M.order_by_category(data.load_partition("dev"))
    rows = []
    with gpu_lock(f"paw-base-runtime-{a.variant}") as lk:
        t0 = time.perf_counter()
        fn = M.load_base()
        load_s = time.perf_counter() - t0
        with timing.PeakRSS() as mem:
            for r in records:
                cat = r["category"]
                msg = P.user_message(cat, schema[cat], r["title"], fewshot[cat] if a.variant == "fewshot" else None)
                out = M.predict_one(fn, cat, schema[cat], r["title"], input_text=msg)
                rows.append({"id": r["id"], "category": cat, "title": r["title"], **out, "variant": a.variant})
        fn.close()
    name = f"paw_base_runtime_{a.variant}_dev"
    _write_jsonl(PRED_DIR / f"{name}.jsonl", rows)
    summ = {"variant": a.variant, "gpu_lock_wait_s": round(lk.wait_s, 2), "load_s": round(load_s, 2),
            "peak_rss_mb": round(mem.peak_mb, 1), **_stats(rows, WARMUP)}
    _write_json(LOG_DIR / f"{name}_run.json", summ)
    print(json.dumps(summ, indent=1, default=str))


# ----------------------------------------------------------------------------------- parity check
def cmd_parity(a) -> None:
    """Same prompts through (1) PAW's adapter-free runtime and (2) plain llama-cpp-python with
    P.GEN_KWARGS on the shared GGUF copy; report identical-output rate and token/eos facts."""
    from llama_cpp import Llama

    schema = data.load_schema()
    records = M.order_by_category(data.load_partition("dev"))[:: max(1, 146 // a.n)][: a.n]
    shared = ROOT / "models" / "Qwen3-0.6B-GGUF" / "qwen3-0.6b-q6_k.gguf"
    rec: dict = {"paw_base_path": str(M.base_model_path().relative_to(ROOT)),
                 "paw_base_sha256": M.sha256_file(M.base_model_path()), "shared_path": str(shared.relative_to(ROOT)),
                 "shared_sha256": M.sha256_file(shared), "expected_sha256": M.BASE_SHA256}
    rec["sha256_match"] = rec["paw_base_sha256"] == rec["shared_sha256"] == M.BASE_SHA256
    prompts = [P.user_message(r["category"], schema[r["category"]], r["title"]) for r in records]
    with gpu_lock("paw-parity") as lk:
        fn = M.load_base()
        paw_out = [fn(m, max_tokens=M.MAX_TOKENS, temperature=M.TEMPERATURE) for m in prompts]
        llm0 = fn._llm
        rec["paw_runtime"] = {"n_ctx": llm0.n_ctx(), "n_batch": llm0.n_batch, "token_eos": llm0.token_eos(),
                              "eos_piece": llm0.detokenize([llm0.token_eos()], special=True).decode(),
                              "template": fn._template}
        fn.close()
        llm = Llama(model_path=str(shared), n_ctx=P.N_CTX, n_gpu_layers=-1, seed=42, verbose=False)
        ref_out = [llm(P.chat_prompt(m), **P.GEN_KWARGS)["choices"][0]["text"] for m in prompts]
        rec["llama_cpp_runtime"] = {"n_ctx": llm.n_ctx(), "n_batch": llm.n_batch, "gen_kwargs": {k: v for k, v in P.GEN_KWARGS.items()}}
        rec["template_equal"] = rec["paw_runtime"]["template"].replace("{INPUT_PLACEHOLDER}", "X") == P.chat_prompt("X")
        llm.close()
    same = [p.strip() == r.strip() for p, r in zip(paw_out, ref_out)]
    same_pred = [P.parse_output(p, schema[x["category"]])["pred"] == P.parse_output(r, schema[x["category"]])["pred"]
                 for p, r, x in zip(paw_out, ref_out, records)]
    rec |= {"n": len(records), "identical_raw_after_strip": sum(same), "identical_pred": sum(same_pred),
            "gpu_lock_wait_s": round(lk.wait_s, 2),
            "examples": [{"id": x["id"], "paw": p, "llama_cpp": r} for x, p, r, s in zip(records, paw_out, ref_out, same) if not s][:5]}
    _write_json(LOG_DIR / "paw_parity.json", rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "examples"}, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("oa-mine", "wdc-pave", "wdc-pave-norm"), default="oa-mine")
    ap.add_argument("--input", choices=("title", "title+desc"), default="title+desc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("specs", "compile", "finalize"):
        s = sub.add_parser(name)
        s.add_argument("--revision", required=True, choices=M.REVISIONS)
        if name == "compile":
            s.add_argument("--force", action="store_true", help="recompile even if the spec is unchanged")
    s = sub.add_parser("run")
    s.add_argument("--split", required=True, choices=("dev", "test"))
    s.add_argument("--revision", default=None, choices=M.REVISIONS)
    s.add_argument("--force-overwrite-test", action="store_true", help=argparse.SUPPRESS)
    s = sub.add_parser("base")
    s.add_argument("--variant", choices=("zeroshot", "fewshot"), default="zeroshot")
    s = sub.add_parser("parity")
    s.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    global PRED_DIR
    M.configure(a.dataset, a.input)
    if data.is_wdc(a.dataset):
        PRED_DIR = ROOT / "results" / "predictions" / a.dataset
    {"specs": cmd_specs, "compile": cmd_compile, "finalize": cmd_finalize, "run": cmd_run,
     "base": cmd_base, "parity": cmd_parity}[a.cmd](a)


if __name__ == "__main__":
    main()
