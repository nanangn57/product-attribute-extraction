"""Wave 5, Experiment A: Qwen3-0.6B + LoRA throughput with concurrent decoding (review issue 1).

The official Phase 7 LLM rows are batch 1 (llama-cpp-python, one request at a time). This script times
the SAME frozen model (Q6_K GGUF base + models/qwen_lora/qwen_lora_adapter.gguf) and the SAME frozen v1
prompts / greedy settings (prompts.GEN_KWARGS) through llama.cpp's `llama-server` with `-np N` parallel
slots and continuous batching, sending N requests concurrently.

This is a TIMING pass, NOT a new test evaluation: predictions go to /tmp and are only compared with the
Wave 3 file results/predictions/oa-mine/qwen_lora.jsonl (match rate). Batched greedy decoding can change
outputs slightly (different kernel / reduction order), so the match rate is reported, not assumed.

Protocol per N: start the server (GPU lock held, nothing else running), send the first 10 test products
as warm-up (concurrently, excluded), then time the remaining 481 with N client workers. Throughput =
481 / wall time of the timed phase; latency = per-request client-side time; peak memory = sampled RSS of
the server process. $/1M uses timing.extrapolate_1m (25 W assumed, $0.15/kWh, $599 over 3 years).

    python scripts/benchmark_batched.py --np 1 4 8 16
    -> results/metrics/qwen_lora_efficiency_batched.csv, results/logs/qwen_lora_batched.json,
       /tmp/qwen_lora_batched_np<N>.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.helpers import data, prompts as P, timing  # noqa: E402
from src.helpers.gpu_lock import gpu_lock  # noqa: E402
from src.methods import qwen_base as QB  # noqa: E402

SERVER = ROOT / "models" / "tools" / "llama.cpp" / "build" / "bin" / "llama-server"
ADAPTER = ROOT / "models" / "qwen_lora" / "qwen_lora_adapter.gguf"
WAVE3 = ROOT / "results" / "predictions" / "oa-mine" / "qwen_lora.jsonl"
OUT_CSV = ROOT / "results" / "metrics" / "qwen_lora_efficiency_batched.csv"
OUT_LOG = ROOT / "results" / "logs" / "qwen_lora_batched.json"
N_WARMUP = 10
PORT = 8093


def _post(url: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _wait_ready(base: str, proc: subprocess.Popen, timeout: float = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server not ready")


class ProcRSS:
    """Peak RSS of an external process (sampled)."""

    def __init__(self, pid: int, interval_s: float = 0.05):
        self.p, self.interval_s, self.peak_mb = psutil.Process(pid), interval_s, 0.0
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.is_set():
            try:
                self.peak_mb = max(self.peak_mb, self.p.memory_info().rss / 1e6)
            except psutil.Error:
                break
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def _payload(prompt: str) -> dict:
    g = P.GEN_KWARGS
    return {"prompt": prompt, "n_predict": g["max_tokens"], "temperature": g["temperature"], "top_k": g["top_k"],
            "top_p": g["top_p"], "repeat_penalty": g["repeat_penalty"], "stop": g["stop"], "seed": QB.SEED,
            "cache_prompt": True}


def run_np(n: int, recs: list[dict], schema: dict, log) -> tuple[dict, list[dict]]:
    base = f"http://127.0.0.1:{PORT}"
    cmd = [str(SERVER), "-m", str(QB.GGUF), "--lora", str(ADAPTER), "-ngl", "99", "-c", str(P.N_CTX * n),
           "-np", str(n), "--cont-batching", "--seed", str(QB.SEED), "--host", "127.0.0.1", "--port", str(PORT),
           "--no-webui", "-lv", "1"]
    srv_log = open(f"/tmp/llama_server_np{n}.log", "w")
    proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT)
    try:
        t_load = time.perf_counter()
        _wait_ready(base, proc)
        load_s = time.perf_counter() - t_load
        prompts = [P.build_prompt(r["category"], schema[r["category"]], r["title"]) for r in recs]
        gens: list[dict | None] = [None] * len(recs)

        def one(i: int) -> None:
            t0 = time.perf_counter()
            out = _post(f"{base}/completion", _payload(prompts[i]))
            lat = time.perf_counter() - t0
            stop_type = out.get("stop_type")
            gens[i] = {"raw": out["content"], "latency_s": lat,
                       "finish_reason": "length" if stop_type == "limit" else "stop",
                       "prompt_tokens": out.get("tokens_evaluated"), "completion_tokens": out.get("tokens_predicted")}

        with ProcRSS(proc.pid) as mem:
            with ThreadPoolExecutor(max_workers=n) as ex:
                list(ex.map(one, range(N_WARMUP)))
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n) as ex:
                list(ex.map(one, range(N_WARMUP, len(recs))))
            wall = time.perf_counter() - t0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log.close()
    return _summarise(n, recs, schema, gens, wall, mem.peak_mb, load_s, "server", log)


class PyBatched:
    """Continuous batching with N parallel sequences on llama-cpp-python's low-level API (the SAME vendored
    llama.cpp / ggml build as the Phase 7 batch-1 rows). One llama_context with n_seq_max = N
    (n_ctx = N x prompts.N_CTX, non-unified KV, i.e. N_CTX per sequence) and the GGUF LoRA applied; every
    step decodes one llama_batch holding the new prompts of freshly admitted products plus the last token of
    every running sequence. Greedy = argmax of the logits (= top_k 1 / temperature 0 in GEN_KWARGS); a
    sequence stops at an end-of-generation token (<|im_end|>, <|endoftext|> = GEN_KWARGS stop) or at
    max_tokens (finish_reason "length"). Text = detokenize(completion, prev_tokens=prompt) as in
    llama-cpp-python's completion API."""

    def __init__(self, n: int):
        import ctypes

        import llama_cpp
        from llama_cpp import Llama, _internals

        self.np_, self.lc = n, llama_cpp
        t0 = time.perf_counter()
        # Model, tokenizer and adapter come from a normal Llama object (tiny own context, unused).
        self.llm = Llama(model_path=str(QB.GGUF), lora_path=str(ADAPTER), n_gpu_layers=-1, n_ctx=256,
                         seed=QB.SEED, verbose=False)
        p = llama_cpp.llama_context_default_params()
        ctypes.memmove(ctypes.addressof(p), ctypes.addressof(self.llm.context_params), ctypes.sizeof(p))
        self.n_batch = max(2048, 512 * n)
        p.n_ctx, p.n_seq_max, p.n_batch, p.n_ubatch, p.kv_unified = P.N_CTX * n, n, self.n_batch, 512, False
        self.ctx = _internals.LlamaContext(model=self.llm._model, params=p, verbose=False)
        adapters = (llama_cpp.llama_adapter_lora_p_ctypes * 1)(self.llm._lora_adapter)
        scales = (ctypes.c_float * 1)(1.0)
        if llama_cpp.llama_set_adapters_lora(self.ctx.ctx, adapters, 1, scales):
            raise RuntimeError("failed to set LoRA adapter on the batched context")
        self.batch = _internals.LlamaBatch(n_tokens=self.n_batch, embd=0, n_seq_max=n, verbose=False)
        self.vocab = llama_cpp.llama_model_get_vocab(self.llm._model.model)
        self.n_vocab = llama_cpp.llama_vocab_n_tokens(self.vocab)
        self.max_tokens = P.GEN_KWARGS["max_tokens"]
        self.load_s = time.perf_counter() - t0

    def _add(self, tok: int, pos: int, seq: int, logits: bool) -> int:
        b = self.batch.batch
        j = b.n_tokens
        b.token[j], b.pos[j], b.n_seq_id[j], b.logits[j] = tok, pos, 1, logits
        b.seq_id[j][0] = seq
        b.n_tokens = j + 1
        return j

    def run(self, prompts: list[str]) -> list[dict]:
        import numpy as np

        lc = self.lc
        toks = [self.llm.tokenize(s.encode("utf-8"), add_bos=False, special=True) for s in prompts]
        out: list[dict | None] = [None] * len(prompts)
        slots: list[dict | None] = [None] * self.np_
        nxt = 0
        while nxt < len(prompts) or any(slots):
            self.batch.reset()
            for s in range(self.np_):  # admit new products into free slots
                if slots[s] is None and nxt < len(prompts):
                    self.ctx.kv_cache_seq_rm(s, -1, -1)
                    pt = toks[nxt]
                    if self.batch.batch.n_tokens + len(pt) > self.n_batch:
                        break
                    for i, t in enumerate(pt):
                        j = self._add(t, i, s, i == len(pt) - 1)
                    slots[s] = {"idx": nxt, "pos": len(pt), "gen": [], "t0": time.perf_counter(), "li": j}
                    nxt += 1
            for s, st in enumerate(slots):  # one new token for every running sequence
                if st is not None and st["gen"]:
                    st["li"] = self._add(st["gen"][-1], st["pos"], s, True)
                    st["pos"] += 1
            self.ctx.decode(self.batch)
            for s, st in enumerate(slots):
                if st is None:
                    continue
                logits = np.ctypeslib.as_array(self.ctx.get_logits_ith(st["li"]), shape=(self.n_vocab,))
                tok = int(np.argmax(logits))
                eog = lc.llama_vocab_is_eog(self.vocab, tok)
                if not eog:
                    st["gen"].append(tok)
                if eog or len(st["gen"]) >= self.max_tokens:
                    i = st["idx"]
                    text = self.llm.detokenize(st["gen"], prev_tokens=toks[i]).decode("utf-8", errors="ignore")
                    out[i] = {"raw": text, "latency_s": time.perf_counter() - st["t0"],
                              "finish_reason": "stop" if eog else "length", "prompt_tokens": len(toks[i]),
                              "completion_tokens": len(st["gen"])}
                    slots[s] = None
        return out


def run_pycpp(n: int, recs: list[dict], schema: dict, log) -> tuple[dict, list[dict]]:
    with timing.PeakRSS() as mem:
        eng = PyBatched(n)
        prompts = [P.build_prompt(r["category"], schema[r["category"]], r["title"]) for r in recs]
        gens = eng.run(prompts[:N_WARMUP])
        t0 = time.perf_counter()
        gens += eng.run(prompts[N_WARMUP:])
        wall = time.perf_counter() - t0
    row, rows = _summarise(n, recs, schema, gens, wall, mem.peak_mb, eng.load_s, "pycpp", log)
    del eng
    return row, rows


def _summarise(n, recs, schema, gens, wall, peak_mb, load_s, runtime, log) -> tuple[dict, list[dict]]:
    rows = [QB.make_row(r, schema[r["category"]], g, variant=f"zs_{runtime}_np{n}") for r, g in zip(recs, gens)]
    timed = rows[N_WARMUP:]
    lat = [r["latency_s"] * 1000 for r in timed]
    thr = len(timed) / wall
    s = QB.summarize(rows, warmup=N_WARMUP)
    wave3 = {json.loads(x)["id"]: json.loads(x) for x in WAVE3.read_text().splitlines() if x.strip()}
    pred_match = sum(r["pred"] == wave3[r["id"]]["pred"] for r in rows) / len(rows)
    raw_match = sum(r["raw_output"] == wave3[r["id"]]["raw_output"] for r in rows) / len(rows)
    gen_tokens = sum(r["completion_tokens"] or 0 for r in timed)
    row = {"method": "qwen_lora", "variant": f"zs_{runtime}_np{n}", "n_products": len(timed), "warmup": N_WARMUP,
           "batch_size": n, "latency_p50_ms": timing.percentile(lat, 0.5),
           "latency_p95_ms": timing.percentile(lat, 0.95), "latency_mean_ms": sum(lat) / len(lat),
           "throughput_per_s": thr, "peak_rss_mb": peak_mb, "mps_allocated_mb": None,
           **timing.extrapolate_1m(thr),
           "stage": "inference", "runtime": runtime,
           "device": "metal (llama-cpp-python 0.3.36 low-level batch)" if runtime == "pycpp"
           else "metal (llama-server, llama.cpp HEAD build)", "parallel_slots": n, "wall_s": wall,
           "gen_tokens_per_s": gen_tokens / wall, "parse_fail_rate": s["parse_fail_rate"],
           "pred_match_wave3": pred_match, "raw_match_wave3": raw_match, "model_load_s": load_s,
           "power_w": timing.ASSUMED_POWER_W, "power_source": "assumed (powermetrics needs sudo)",
           "usd_per_kwh": timing.USD_PER_KWH, "hardware_usd_amortised": f"{timing.HARDWARE_USD}/{timing.HARDWARE_YEARS}y",
           "timed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "provisional": False}
    log(f"{runtime} np={n}: {thr:.2f} products/s, p50 {row['latency_p50_ms']:.0f} ms, p95 {row['latency_p95_ms']:.0f} ms, "
        f"peak RSS {peak_mb:.0f} MB, pred match {pred_match:.4f}, raw match {raw_match:.4f}, "
        f"parse fails {s['n_parse_failed']}")
    return row, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--np", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--runtime", choices=("server", "pycpp"), default="server")
    a = ap.parse_args()

    def log(msg: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    if a.runtime == "server" and not SERVER.exists():
        raise SystemExit(f"{SERVER} missing (build llama.cpp under models/tools/llama.cpp)")
    schema = data.load_schema()
    recs = data.load_partition("test")
    out_rows, meta = [], []
    with gpu_lock(f"qwen_lora batched timing (Wave 5 exp A, {a.runtime})") as lk:
        log(f"gpu lock acquired after {lk.wait_s:.1f}s")
        for n in a.np:
            row, rows = (run_np if a.runtime == "server" else run_pycpp)(n, recs, schema, log)
            QB.write_predictions(rows, f"/tmp/qwen_lora_batched_{a.runtime}_np{n}.jsonl")
            out_rows.append(row)
            meta.append({k: row[k] for k in ("variant", "throughput_per_s", "pred_match_wave3", "raw_match_wave3")})
    # merge with rows of the other runtime already in the CSV (one row per runtime x N)
    old = list(csv.DictReader(OUT_CSV.open())) if OUT_CSV.exists() else []
    for r in old:
        r.setdefault("runtime", "server")
        if not r.get("runtime"):
            r["runtime"] = "server"
    keep = [r for r in old if r["runtime"] != a.runtime]
    allrows = keep + out_rows
    fields = list(dict.fromkeys(k for r in [*out_rows, *keep] for k in r))
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(allrows, key=lambda r: (r["runtime"] != "pycpp", int(r["batch_size"]))))
    commit = subprocess.run(["git", "-C", str(SERVER.parents[2]), "log", "-1", "--format=%h"],
                            capture_output=True, text=True).stdout.strip()
    logd = json.loads(OUT_LOG.read_text()) if OUT_LOG.exists() else {}
    if "runs" in logd and "runtimes" not in logd:  # first (server-only) version of this log
        logd = {"runtimes": {"server": {k: v for k, v in logd.items() if k != "experiment"}}}
    logd.setdefault("runtimes", {})
    logd["experiment"] = "Wave 5 A: qwen_lora with concurrent decoding (parallel sequences, continuous batching)"
    logd["runtimes"][a.runtime] = {
        "runtime": ("llama-cpp-python 0.3.36 low-level llama_batch API (same vendored llama.cpp as Phase 7)"
                    if a.runtime == "pycpp" else f"llama-server built from llama.cpp {commit} ({SERVER.relative_to(ROOT)})"),
        "gguf": str(QB.GGUF.relative_to(ROOT)), "adapter": str(ADAPTER.relative_to(ROOT)),
        "gen_kwargs": P.GEN_KWARGS, "prompt_version": P.PROMPT_VERSION, "n_ctx_per_seq": P.N_CTX,
        "warmup": N_WARMUP, "lock_wait_s": lk.wait_s,
        "note": "timing pass only; predictions in /tmp, compared with results/predictions/oa-mine/qwen_lora.jsonl",
        "runs": meta}
    OUT_LOG.write_text(json.dumps(logd, indent=2) + "\n")
    log(f"wrote {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
