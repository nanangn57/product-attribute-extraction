"""Shared prompt template + robust JSON parser for the Qwen-based methods (plan step 3.1, section 6).

FROZEN after Wave 2: base zero/few-shot (method 4), LoRA SFT + inference (method 2) and the PAW
output contract (method 3) all use exactly this file. Any change must bump `PROMPT_VERSION`, and
every prediction file records the version it was produced with.

Contract
    Input : category, the ordered schema attribute list of that category, the product title.
    Output: ONE JSON object with every schema attribute as a key (schema order) and value = the
            value as written in the title, or "n/a" when the title does not mention it.

Prompt (Qwen3 ChatML, thinking disabled by an empty <think></think> block, which is what the
official chat template emits for enable_thinking=False):
    <|im_start|>user\n{instruction [+ examples] + title}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n

Parser chain (`parse_output`), first success wins, recorded as `stage`:
    "strict" -> json.loads of the whole (stripped) text
    "block"  -> the first balanced {...} block (handles ```json fences and prose around the JSON)
    "repair" -> light repair: smart quotes, trailing commas, Python-style single quotes / None,
                truncated output (drop the incomplete last pair and close the object)
    "regex"  -> "attr": "value" pairs (double or single quotes) or `attr: value` lines for schema attrs
    "failed" -> every attribute "n/a", parse_failed=True
Normalisation (`normalize_pred`): known keys kept (exact, then case-insensitive name match), unknown
keys dropped and counted (`invalid_keys`), missing keys filled with "n/a", values coerced to
stripped strings (None/""/"null"/"none" -> "n/a", lists -> first non-empty element).
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any

PROMPT_VERSION = "v1-2026-11-08"
NA = "n/a"

# Qwen3 ChatML pieces.
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
NO_THINK = "<think>\n\n</think>\n\n"
STOP = [IM_END, "<|endoftext|>"]

# Shared decoding settings (plan section 6): greedy; the longest gold JSON in OA-Mine train/test is
# 154 Qwen3 tokens (one-line format_json, Q6_K GGUF tokenizer, scripts/smoke_prompt.py), so
# max_tokens = 320 (~2x). n_ctx 2048 = PAW's runtime setting; longest few-shot prompt ~0.9k tokens.
GEN_KWARGS = {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "repeat_penalty": 1.0, "max_tokens": 320, "stop": STOP}
N_CTX = 2048

INSTRUCTION = (
    "Extract attribute values from an e-commerce product title.\n"
    "Category: {category}\n"
    "Attributes (in order): {attributes}\n"
    "Return exactly one JSON object whose keys are all of the attributes above, in the same order. "
    "Each value is the attribute value as written in the title. If the title does not mention an "
    "attribute, its value must be exactly \"n/a\" (not \"unknown\", not a guess). Output only the JSON object."
)
EXAMPLES_HEADER = "\n\nExamples:"
EXAMPLE = "\nTitle: {title}\nJSON: {json}"
QUERY = "\n\nTitle: {title}\nJSON:"


# ------------------------------------------------------------------------------------------ prompts
def format_json(output: dict[str, str], attributes: list[str]) -> str:
    """Canonical one-line JSON for an attribute dict in schema order (few-shot examples, SFT targets)."""
    return json.dumps({a: output.get(a, NA) or NA for a in attributes}, ensure_ascii=False)


def user_message(category: str, attributes: list[str], title: str, examples: list[dict] | None = None) -> str:
    """Zero-shot (examples=None/[]) or few-shot user message. `examples`: [{"title", "output": {attr: value}}]
    as stored in data/fewshot/oa-mine.json."""
    msg = INSTRUCTION.format(category=category, attributes=json.dumps(list(attributes), ensure_ascii=False))
    if examples:
        msg += EXAMPLES_HEADER + "".join(
            EXAMPLE.format(title=ex["title"], json=format_json(ex["output"], attributes)) for ex in examples
        )
    return msg + QUERY.format(title=title)


def chat_prompt(user: str, system: str | None = None) -> str:
    """Qwen3 ChatML prompt with thinking disabled, ready for raw completion (llama-cpp `llm(prompt)`)."""
    sys_turn = f"{IM_START}system\n{system}{IM_END}\n" if system else ""
    return f"{sys_turn}{IM_START}user\n{user}{IM_END}\n{IM_START}assistant\n{NO_THINK}"


def build_prompt(
    category: str, attributes: list[str], title: str, examples: list[dict] | None = None
) -> str:
    """Full prompt string for one product (zero-shot if `examples` is empty)."""
    return chat_prompt(user_message(category, attributes, title, examples))


def sft_target(output: dict[str, str], attributes: list[str]) -> str:
    """Assistant completion used as the LoRA SFT target (loss on these tokens only)."""
    return format_json(output, attributes) + IM_END


# ------------------------------------------------------------------------------------------- parser
_THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.S)
_FENCE_RE = re.compile(r"```(?:json|JSON)?")
_ABSENT = {"", "n/a", "none", "null"}  # same set as src/eval.py ABSENT_STRINGS
_SMART = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_DQ_PAIR_RE = re.compile(r'"((?:[^"\\\n]|\\.)+)"\s*:\s*(?:"((?:[^"\\\n]|\\.)*)"|(null|None|n/a))')
_SQ_PAIR_RE = re.compile(r"'([^'\n]+)'\s*:\s*(?:'([^'\n]*)'|(null|None|n/a))")


def _strip_noise(text: str) -> str:
    return _FENCE_RE.sub("", _THINK_RE.sub("", text)).strip()


def _first_block(text: str) -> tuple[str | None, bool]:
    """(block, closed): the first {...} block, scanning braces outside double-quoted strings.
    If the object never closes (truncated output) returns the tail from '{' with closed=False."""
    start = text.find("{")
    if start < 0:
        return None, False
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1], True
    return text[start:], False


def _loads_dict(s: str) -> dict | None:
    try:
        obj = json.loads(s, strict=False)
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _literal_dict(s: str) -> dict | None:
    """Python-literal dict (single quotes, None/True) via ast.literal_eval (safe, no code execution)."""
    try:
        obj = ast.literal_eval(s)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


def _repair(block: str) -> dict | None:
    s = _TRAILING_COMMA_RE.sub(r"\1", block.translate(_SMART))
    candidates = [s]
    # single-quote delimiters -> double quotes (apostrophes inside words are left alone)
    dq = re.sub(r"(?<=[{,:\[])\s*'", ' "', s)
    dq = re.sub(r"'\s*(?=[:,}\]])", '" ', dq)
    candidates.append(dq)
    for c in list(candidates):
        body = c.rstrip()
        if not body.endswith("}"):  # truncated: close it, else drop the incomplete last pair, else close the string
            candidates.append(body + "}")
            last_pair_end = max(body.rfind('",'), body.rfind("',"))
            if last_pair_end > 0:
                candidates.append(body[: last_pair_end + 1] + "}")
            if body.rfind(",") > 0:
                candidates.append(body[: body.rfind(",")] + "}")
            candidates.append(body + '"}')
    for c in candidates:
        c = _TRAILING_COMMA_RE.sub(r"\1", c)
        obj = _loads_dict(c) or _literal_dict(c)
        if obj is not None:
            return obj
    return None


def _regex_pairs(text: str, attributes: list[str]) -> dict | None:
    out: dict[str, Any] = {}
    for rx in (_DQ_PAIR_RE, _SQ_PAIR_RE):
        for m in rx.finditer(text):
            key = m.group(1)
            if key not in out:
                out[key] = m.group(2) if m.group(2) is not None else NA
    lookup = {a.casefold(): a for a in attributes}
    if not any(k.casefold() in lookup for k in out):
        out = {}  # fall back to "Attr: value" lines restricted to schema attributes
        for line in text.splitlines():
            m = re.match(r"^\s*[-*]?\s*\**([^:*]+?)\**\s*:\s*(.+?)\s*,?\s*$", line)
            if m and m.group(1).strip().casefold() in lookup:
                out.setdefault(lookup[m.group(1).strip().casefold()], m.group(2).strip().strip("\"'"))
    return out if any(k.casefold() in lookup for k in out) else None


def _to_value(v: Any) -> str:
    if isinstance(v, (list, tuple)):
        v = next((x for x in v if x is not None and str(x).strip()), None)
    if v is None:
        return NA
    if isinstance(v, bool):
        return str(v).lower()
    s = (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else str(v)).strip()
    return NA if s.lower() in _ABSENT else s


def normalize_pred(obj: dict, attributes: list[str]) -> tuple[dict[str, str], list[str]]:
    """(pred with exactly `attributes` as keys in schema order, invalid_keys). Unknown keys are dropped,
    missing ones become "n/a". Keys match exactly first, then case/whitespace-insensitively. A single
    wrapper object like {"attributes": {...}} is unwrapped."""
    if len(obj) == 1 and not set(obj) & set(attributes):
        (inner,) = obj.values()
        if isinstance(inner, dict):
            obj = inner
    lookup = {" ".join(a.split()).casefold(): a for a in attributes}
    pred: dict[str, str] = {k: _to_value(v) for k, v in obj.items() if k in attributes}  # exact keys win
    invalid: list[str] = []
    for k, v in obj.items():
        if k in attributes:
            continue
        key = lookup.get(" ".join(str(k).split()).casefold())
        if key is None:
            invalid.append(str(k))
        else:
            pred.setdefault(key, _to_value(v))
    return {a: pred.get(a, NA) for a in attributes}, invalid


def parse_output(text: str, attributes: list[str]) -> dict:
    """Parse a raw model completion into {"pred": {attr: value|"n/a"} (all attributes, schema order),
    "parse_failed": bool, "stage": strict|block|repair|regex|failed, "invalid_keys": [...]}."""
    attributes = list(attributes)
    obj, stage = _loads_dict(text.strip()), "strict"
    if obj is None:
        clean = _strip_noise(text)
        block, closed = _first_block(clean)
        if block is not None and closed:
            obj, stage = _loads_dict(block), "block"
        if obj is None and block is not None:
            obj, stage = _repair(block), "repair"
        if obj is None:
            obj, stage = _regex_pairs(clean, attributes), "regex"
    if obj is None:
        return {"pred": {a: NA for a in attributes}, "parse_failed": True, "stage": "failed", "invalid_keys": []}
    pred, invalid = normalize_pred(obj, attributes)
    return {"pred": pred, "parse_failed": False, "stage": stage, "invalid_keys": invalid}
