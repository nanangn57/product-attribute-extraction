"""Qwen3-0.6B llama.cpp runner (plan steps 3.2-3.3; reused by Phase 5 LoRA and, read-only, by Track C PAW).

Every Qwen-based method runs on the SAME Q6_K GGUF (`GGUF`, plan section 6) through llama-cpp-python
with Metal (`n_gpu_layers=-1`), `n_ctx=prompts.N_CTX` and greedy `prompts.GEN_KWARGS`. The frozen
prompt/parser come from `src/prompts.py`; this module only adds model loading, per-product latency
logging and the prediction-row format of src/README.md.

Stable interface:
    runner = QwenRunner(lora_path=None)                  # load (call inside `with gpu_lock(...)`)
    gen = runner.generate(prompt)                        # {"raw", "latency_s", "prompt_tokens", ...}
    row = runner.predict(record, attrs, examples=None)   # one prediction row (README JSONL schema)
    rows = runner.predict_many(records, schema, fewshot=None, variant="zeroshot")
    write_predictions(rows, path); summarize(rows) -> {"parse_fail_rate", latency stats, ...}
    efficiency_row(rows, method, variant, warmup=10, peak_rss_mb=...) -> timing.EFFICIENCY_COLUMNS row

Note: llama-cpp-python keeps the KV cache of the previous call and reuses the longest common token
prefix, so consecutive prompts that share a prefix (same category instructions / few-shot block)
prefill faster. Greedy outputs are unaffected; this is the runtime's default behaviour.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Iterable

from src import data
from src import prompts as P
from src import prompts_wdc as PW
from src import timing

ROOT = Path(__file__).resolve().parents[2]
GGUF = ROOT / "models" / "Qwen3-0.6B-GGUF" / "qwen3-0.6b-q6_k.gguf"
SEED = 42


class QwenRunner:
    """llama.cpp (Metal) Qwen3-0.6B Q6_K with an optional GGUF LoRA adapter (`lora_path`)."""

    def __init__(
        self,
        model_path: str | Path = GGUF,
        lora_path: str | Path | None = None,
        lora_scale: float = 1.0,
        n_ctx: int | None = None,
        n_gpu_layers: int = -1,
        seed: int = SEED,
        gen_kwargs: dict | None = None,
        verbose: bool = False,
        dataset: str = "oa-mine",
        input_mode: str = "title+desc",
    ):
        from llama_cpp import Llama  # imported lazily so CPU-only helpers/tests don't need Metal

        # WDC-PAVE uses the v2-wdc contract (src/prompts_wdc.py): larger n_ctx / max_tokens, title + description.
        self.dataset, self.input_mode = dataset, input_mode
        self.wdc = data.is_wdc(dataset)
        self.norm = dataset == "wdc-pave-norm"
        self.prompt_version = PW.prompt_version(self.norm) if self.wdc else P.PROMPT_VERSION
        n_ctx = n_ctx or (PW.N_CTX_V2 if self.wdc else P.N_CTX)
        self.n_ctx = n_ctx
        self.model_path = Path(model_path)
        self.lora_path = Path(lora_path) if lora_path else None
        self.gen_kwargs = dict((PW.GEN_KWARGS_V2 if self.wdc else P.GEN_KWARGS) if gen_kwargs is None else gen_kwargs)
        t0 = time.perf_counter()
        self.llm = Llama(
            model_path=str(self.model_path),
            lora_path=str(self.lora_path) if self.lora_path else None,
            lora_scale=lora_scale,
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            seed=seed,
            verbose=verbose,
        )
        self.load_s = time.perf_counter() - t0
        self.config = {
            "gguf": _rel(self.model_path), "lora_path": _rel(self.lora_path) if self.lora_path else None,
            "lora_scale": lora_scale, "n_ctx": n_ctx, "n_gpu_layers": n_gpu_layers, "seed": seed,
            "gen_kwargs": self.gen_kwargs, "prompt_version": self.prompt_version, "load_s": round(self.load_s, 3),
            "dataset": dataset, "input_mode": input_mode,
        }

    def n_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))

    def generate(self, prompt: str) -> dict:
        t0 = time.perf_counter()
        out = self.llm(prompt, **self.gen_kwargs)
        lat = time.perf_counter() - t0
        ch = out["choices"][0]
        return {
            "raw": ch["text"], "latency_s": lat, "finish_reason": ch.get("finish_reason"),
            "prompt_tokens": out["usage"]["prompt_tokens"], "completion_tokens": out["usage"]["completion_tokens"],
        }

    def predict(self, record: dict, attrs: list[str], examples: list[dict] | None = None, variant: str = "") -> dict:
        if not self.wdc:
            prompt = P.build_prompt(record["category"], attrs, record["title"], examples or None)
            return make_row(record, attrs, self.generate(prompt), variant)
        with_desc = self.input_mode != "title"
        prompt = PW.build_prompt(record["category"], attrs, record["title"],
                                 record["description"] if with_desc else None, examples or None, norm=self.norm)
        n_prompt = self.n_tokens(prompt)
        PW.check_fits(n_prompt, self.n_ctx, self.gen_kwargs["max_tokens"])  # never truncate: abort on overflow
        extra = {"dataset": self.dataset, "input_mode": self.input_mode, "n_prompt_tokens": n_prompt,
                 "n_input_tokens": self.n_tokens(data.record_text(record, self.input_mode))}
        return make_row(record, attrs, self.generate(prompt), variant, self.prompt_version, extra)

    def predict_many(
        self,
        records: Iterable[dict],
        schema: dict[str, list[str]],
        fewshot: dict[str, list[dict]] | None = None,
        variant: str = "",
        progress_every: int = 50,
        log=print,
    ) -> list[dict]:
        records = list(records)
        rows = []
        for i, r in enumerate(records, 1):
            ex = fewshot[r["category"]] if fewshot else None
            rows.append(self.predict(r, schema[r["category"]], ex, variant))
            if log and progress_every and (i % progress_every == 0 or i == len(records)):
                s = summarize(rows)
                log(f"[{variant}] {i}/{len(records)} parse_fail={s['n_parse_failed']} "
                    f"p50={s['latency_p50_ms']:.0f}ms")
        return rows


def make_row(record: dict, attrs: list[str], gen: dict, variant: str = "", prompt_version: str | None = None,
             extra: dict | None = None) -> dict:
    """Prediction row in the src/README.md JSONL schema (+ token counts / finish reason)."""
    parsed = P.parse_output(gen["raw"], attrs)
    return {**(extra or {}),
        "id": record["id"], "category": record["category"], "title": record["title"],
        "pred": parsed["pred"], "parse_failed": parsed["parse_failed"], "latency_s": round(gen["latency_s"], 5),
        "raw_output": gen["raw"], "stage": parsed["stage"], "invalid_keys": parsed["invalid_keys"],
        "prompt_version": prompt_version or P.PROMPT_VERSION, "variant": variant,
        "prompt_tokens": gen.get("prompt_tokens"), "completion_tokens": gen.get("completion_tokens"),
        "finish_reason": gen.get("finish_reason"),
    }


def write_predictions(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def summarize(rows: list[dict], warmup: int = 0) -> dict:
    """Parse/latency/token summary (latency stats exclude the first `warmup` rows)."""
    lat = [r["latency_s"] * 1000 for r in rows[warmup:]] or [float("nan")]
    n = len(rows)
    ctoks = [r["completion_tokens"] or 0 for r in rows]
    ptoks = [r["prompt_tokens"] or 0 for r in rows]
    gen_s = sum(r["latency_s"] for r in rows)
    return {
        "n": n,
        "n_parse_failed": sum(r["parse_failed"] for r in rows),
        "parse_fail_rate": sum(r["parse_failed"] for r in rows) / n if n else float("nan"),
        "invalid_attr_rate": sum(bool(r["invalid_keys"]) for r in rows) / n if n else float("nan"),
        "stages": {s: sum(r["stage"] == s for r in rows) for s in ("strict", "block", "repair", "regex", "failed")},
        "n_truncated": sum(r.get("finish_reason") == "length" for r in rows),
        "n_think": sum("<think>" in (r.get("raw_output") or "") for r in rows),
        "latency_p50_ms": timing.percentile(lat, 0.5), "latency_p95_ms": timing.percentile(lat, 0.95),
        "latency_mean_ms": statistics.fmean(lat),
        "prompt_tokens_mean": statistics.fmean(ptoks) if ptoks else float("nan"),
        "completion_tokens_mean": statistics.fmean(ctoks) if ctoks else float("nan"),
        "gen_tokens_per_s": sum(ctoks) / gen_s if gen_s > 0 else float("nan"),
    }


def efficiency_row(
    rows: list[dict], method: str, variant: str, warmup: int = 10, peak_rss_mb: float | None = None,
    mps_mb: float | None = None, **extra,
) -> dict:
    """timing.EFFICIENCY_COLUMNS row from per-product latencies (first `warmup` products excluded),
    plus any `extra` columns (parse-failure rate, tokens/s, adapter size, ...). PROVISIONAL in Wave 3."""
    timed = rows[warmup:]
    lat = [r["latency_s"] * 1000 for r in timed]
    total_s = sum(lat) / 1000
    thr = len(timed) / total_s if total_s > 0 else float("nan")
    s = summarize(rows, warmup)
    row = {
        "method": method, "variant": variant, "n_products": len(timed), "warmup": warmup, "batch_size": 1,
        "latency_p50_ms": s["latency_p50_ms"], "latency_p95_ms": s["latency_p95_ms"],
        "latency_mean_ms": s["latency_mean_ms"], "throughput_per_s": thr,
        "peak_rss_mb": peak_rss_mb, "mps_allocated_mb": mps_mb, **timing.extrapolate_1m(thr),
    }
    row |= {"parse_fail_rate": s["parse_fail_rate"], "invalid_attr_rate": s["invalid_attr_rate"],
            "prompt_tokens_mean": s["prompt_tokens_mean"], "completion_tokens_mean": s["completion_tokens_mean"],
            "gen_tokens_per_s": s["gen_tokens_per_s"]}
    return row | extra


def _rel(p: Path | None) -> str | None:
    if p is None:
        return None
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)
