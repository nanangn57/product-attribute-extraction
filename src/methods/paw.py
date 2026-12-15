"""Program-as-Weights (PAW, arXiv:2607.02512) on OA-Mine (plan Phase 6, Wave 3 Track C).

One natural-language spec per category -> hosted compile (4B compiler `paw-4b-qwen3-0.6b`) -> a LoRA
adapter + pseudo-program for the frozen Qwen3-0.6B interpreter -> local llama.cpp inference on the
shared Q6_K GGUF (`models/paw_cache/base_models/qwen3-0.6b-q6_k.gguf`, sha256 9a16ed5c...3c).

Framing: PAW = few-shot (the 3-5 `data/fewshot/oa-mine.json` examples inside each spec) + a one-time
hosted compile; it is not zero-data. Specs contain ONLY the category name, its schema attribute list,
the shared output-format instructions (§6, wording from `src/prompts.py`) and the few-shot examples
(user decision 2026-11-08: public programs approved).

Outputs follow the shared contract: the raw program output is parsed with the frozen
`prompts.parse_output` (which applies `normalize_pred`).

The `programasweights` / `llama_cpp` imports are lazy so that spec rendering (and its tests) work
offline without loading native libraries.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Callable

from src import data, prompts as P
from src import prompts_wdc as PW

ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = ROOT / "data" / "paw_specs"
PROGRAMS_JSON = SPEC_DIR / "programs.json"
CACHE_DIR = ROOT / "models" / "paw_cache"
INTERPRETER = "Qwen/Qwen3-0.6B"
COMPILER = "paw-4b-qwen3-0.6b"  # SDK default (mapper_lora), the method described in the paper
BASE_SHA256 = "9a16ed5cacba959e63b62e2b6840c3eca2b51c3c3e51d31367ef8e4aafeae33c"
MAX_TOKENS = P.GEN_KWARGS["max_tokens"]  # 320, same as the base/LoRA runs
TEMPERATURE = P.GEN_KWARGS["temperature"]  # 0.0 -> llama.cpp greedy sampler
N_CTX = P.N_CTX  # 2048 (= PAW runtime default)
DATASET = "oa-mine"
PROMPT_VERSION = P.PROMPT_VERSION
INPUT_MODE = "title+desc"


def configure(dataset: str, input_mode: str = "title+desc") -> None:
    """Switch this module to a WDC-PAVE contract (v2-wdc[-norm]): specs under data/paw_specs/<dataset>/, own
    programs.json, n_ctx / max_tokens from src/prompts_wdc.py, program input = "Title: ...\\nDescription: ..."."""
    global SPEC_DIR, PROGRAMS_JSON, N_CTX, MAX_TOKENS, DATASET, PROMPT_VERSION, INPUT_MODE
    DATASET, INPUT_MODE = dataset, input_mode
    if data.is_wdc(dataset):
        SPEC_DIR = ROOT / "data" / "paw_specs" / dataset
        PROGRAMS_JSON = SPEC_DIR / "programs.json"
        N_CTX, MAX_TOKENS = PW.N_CTX_V2, PW.MAX_TOKENS_V2
        PROMPT_VERSION = PW.prompt_version(dataset == "wdc-pave-norm")


def program_input(record: dict) -> str:
    """Text fed to the compiled program: the title (OA-Mine) or the v2 Title/Description block (WDC)."""
    if not data.is_wdc(DATASET):
        return record["title"]
    if INPUT_MODE == "title":
        return f"Title: {record['title']}"
    return f"Title: {record['title']}\nDescription: {record['description']}"


# ------------------------------------------------------------------------------------- environment
def setup_env() -> None:
    """Point the SDK cache at models/paw_cache and trust the macOS keychain (corporate CA).
    Must run before `import programasweights`."""
    os.environ.setdefault("PAW_CACHE_DIR", str(CACHE_DIR))
    import truststore

    truststore.inject_into_ssl()


def _paw():
    setup_env()
    import programasweights as paw

    return paw


# ------------------------------------------------------------------------------------------ specs
def slug(category: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", category.lower()).strip("_")


# Spec revisions (dev-tuned, at most 2 revisions after r0). Each entry is (header, example format).
# r0: the frozen §6 instruction verbatim (src/prompts.INSTRUCTION) + "Input/Output" examples.
SPEC_INPUT_LINE = {
    "r0": "Input: one product title.",
}
REVISIONS = ("r0",)


def render_spec(category: str, attributes: list[str], examples: list[dict], revision: str = "r0") -> str:
    """Natural-language PAW spec for one category. Contains only the category, its attribute list,
    the shared output-format instruction and the few-shot examples (title -> canonical JSON)."""
    if revision not in REVISIONS:
        raise ValueError(f"unknown spec revision {revision!r}; known: {REVISIONS}")
    attrs = list(attributes)
    head = P.INSTRUCTION.format(category=category, attributes=json.dumps(attrs, ensure_ascii=False))
    lines = [head, "", SPEC_INPUT_LINE[revision], "", "Examples:"]
    for ex in examples:
        lines += ["", f"Input: {ex['title']}", f"Output: {P.format_json(ex['output'], attrs)}"]
    return "\n".join(lines) + "\n"


WDC_INPUT_LINE = 'Input: one product title and description, written as "Title: ...\\nDescription: ...".'


def render_spec_wdc(category: str, attributes: list[str], examples: list[dict], norm: bool = False) -> str:
    """WDC spec: the v2-wdc (or v2-wdc-norm) instruction + title/description examples (train offers only)."""
    attrs = list(attributes)
    a = json.dumps(attrs, ensure_ascii=False)
    head = (PW.NORM_INSTRUCTION.format(category=category, attributes=a, rules=PW.norm_rules(category, attrs))
            if norm else PW.INSTRUCTION.format(category=category, attributes=a))
    lines = [head, "", WDC_INPUT_LINE, "", "Examples:"]
    for ex in examples:
        lines += ["", f"Input: Title: {ex['title']}\nDescription: {ex['description']}",
                  f"Output: {P.format_json(ex['output'], attrs)}"]
    return "\n".join(lines) + "\n"


def render_all_specs(revision: str = "r0") -> dict[str, str]:
    schema, fewshot = data.load_schema(DATASET), data.load_fewshot(DATASET)
    if data.is_wdc(DATASET):
        return {cat: render_spec_wdc(cat, schema[cat], fewshot[cat], DATASET == "wdc-pave-norm") for cat in schema}
    return {cat: render_spec(cat, schema[cat], fewshot[cat], revision) for cat in schema}


def spec_path(category: str, revision: str | None = None) -> Path:
    """Final specs: data/paw_specs/<category>.txt; per-revision history: data/paw_specs/<rev>/<category>.txt."""
    return (SPEC_DIR / revision if revision else SPEC_DIR) / f"{slug(category)}.txt"


def write_specs(revision: str) -> dict[str, Path]:
    out = {}
    for cat, spec in render_all_specs(revision).items():
        p = spec_path(cat, revision)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(spec, encoding="utf-8")
        out[cat] = p
    return out


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------- programs.json
def load_programs() -> dict:
    if PROGRAMS_JSON.exists():
        return json.loads(PROGRAMS_JSON.read_text(encoding="utf-8"))
    return {"compiler": COMPILER, "interpreter": INTERPRETER, "public": True, "final_revision": None, "revisions": {}}


def save_programs(reg: dict) -> None:
    PROGRAMS_JSON.parent.mkdir(parents=True, exist_ok=True)
    PROGRAMS_JSON.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def program_ids(revision: str) -> dict[str, str]:
    rev = load_programs()["revisions"].get(revision, {})
    return {cat: e["program_id"] for cat, e in rev.items() if e.get("program_id")}


# ---------------------------------------------------------------------------------------- compile
def compile_spec(spec: str, retries: int = 6, base_delay_s: float = 10.0, log: Callable = print) -> dict:
    """Hosted compile (public, default compiler) with exponential backoff. Returns a record with the
    program id, wall-clock compile latency (successful attempt), attempts, server timings and whether
    the server reported the spec as already compiled (precheck)."""
    paw = _paw()
    rec: dict = {"spec_sha256": sha256_text(spec), "attempts": 0, "errors": []}
    try:
        pre = paw.precheck_compile(spec, compiler=COMPILER)
        rec["precheck"] = dict(pre)
    except Exception as e:  # noqa: BLE001 - precheck is informational only
        rec["precheck_error"] = f"{type(e).__name__}: {e}"
    for attempt in range(retries):
        rec["attempts"] = attempt + 1
        t0 = time.perf_counter()
        try:
            prog = paw.compile(spec, compiler=COMPILER, public=True)
        except Exception as e:  # noqa: BLE001 - retry any transport / API error (plan R1)
            dt = time.perf_counter() - t0
            rec["errors"].append(f"{type(e).__name__}: {e} ({dt:.1f}s)")
            delay = base_delay_s * 2**attempt * (1 + 0.1 * random.random())
            log(f"  compile attempt {attempt + 1} failed: {type(e).__name__}: {e}; retry in {delay:.0f}s")
            time.sleep(delay)
            continue
        rec["compile_s"] = round(time.perf_counter() - t0, 3)
        if prog.status != "ready" or not prog.id:
            rec["errors"].append(f"status={prog.status} error={prog.error}")
            delay = base_delay_s * 2**attempt
            log(f"  compile attempt {attempt + 1} returned status={prog.status}; retry in {delay:.0f}s")
            time.sleep(delay)
            continue
        rec.update(
            program_id=prog.id, status=prog.status, compiler_snapshot=prog.compiler_snapshot,
            compiler_kind=prog.compiler_kind, runtime_id=prog.runtime_id, timings=prog.timings,
            server_cached=bool(rec.get("precheck", {}).get("cached")),
        )
        return rec
    rec["status"] = "failed"
    return rec


def prepare(program_id: str) -> dict:
    """Download + validate the program bundle (network, no GPU). Returns artifact sizes in MB."""
    paw = _paw()
    t0 = time.perf_counter()
    paw.prepare_program(program_id)
    return {"download_s": round(time.perf_counter() - t0, 2), **artifact_sizes(program_id)}


def program_dir(program_id: str) -> Path:
    return CACHE_DIR / "programs" / program_id


def artifact_sizes(program_id: str) -> dict:
    d = program_dir(program_id)

    def mb(name: str) -> float | None:
        p = d / name
        return round(p.stat().st_size / 1e6, 2) if p.exists() else None

    return {"adapter_mb": mb("adapter.gguf"), "prefix_kv_cache_mb": mb("prefix_kv_cache.bin"),
            "prompt_template_bytes": (d / "prompt_template.txt").stat().st_size if (d / "prompt_template.txt").exists() else None}


def base_model_path() -> Path:
    return CACHE_DIR / "base_models" / "qwen3-0.6b-q6_k.gguf"


# -------------------------------------------------------------------------------------- inference
def load_program(program_id: str, offline: bool = True):
    """Local PawFunction (llama.cpp, Metal, n_ctx=N_CTX). Run inside the GPU lock."""
    paw = _paw()
    return paw.function(program_id, n_ctx=N_CTX, n_gpu_layers=-1, offline=offline)


def load_base(offline: bool = True):
    """Adapter-free interpreter in PAW's runtime with its default template
    (<|im_start|>user\\n{INPUT}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n)."""
    paw = _paw()
    return paw.function(None, interpreter=INTERPRETER, n_ctx=N_CTX, n_gpu_layers=-1, offline=offline)


def _token_counts(fn, input_text: str) -> tuple[int | None, int | None]:
    """(input tokens evaluated for this call, generated tokens), from the llama.cpp state (best effort)."""
    try:
        llm = fn._llm
        if getattr(fn, "_mode", "compiled") == "base":
            n_in = len(llm.tokenize(fn._template.replace("{INPUT_PLACEHOLDER}", input_text, 1).encode(), add_bos=False, special=True))
            return n_in, int(llm.n_tokens) - n_in
        n_in = len(llm.tokenize((input_text + fn._suffix_text).encode(), add_bos=False, special=True))
        return n_in, int(llm.n_tokens) - fn._n_prefix - n_in
    except Exception:  # noqa: BLE001
        return None, None


def predict_one(fn, category: str, attributes: list[str], title: str, input_text: str | None = None) -> dict:
    """Run one product through `fn` (program input = the title, or `input_text` for the base control),
    parse with the frozen parser. Returns the output-contract fields (without id/category/title)."""
    x = title if input_text is None else input_text
    t0 = time.perf_counter()
    raw = fn(x, max_tokens=MAX_TOKENS, temperature=TEMPERATURE)
    dt = time.perf_counter() - t0
    n_in, n_gen = _token_counts(fn, x)
    res = P.parse_output(raw, attributes)
    return {"pred": res["pred"], "parse_failed": res["parse_failed"], "latency_s": dt, "raw_output": raw,
            "stage": res["stage"], "invalid_keys": res["invalid_keys"], "prompt_version": PROMPT_VERSION,
            "input_tokens": n_in, "gen_tokens": n_gen}


def order_by_category(records: list[dict]) -> list[dict]:
    """Group products by category (one program load per category), keeping id order inside a group."""
    cats = sorted({r["category"] for r in records})
    return [r for c in cats for r in records if r["category"] == c]
