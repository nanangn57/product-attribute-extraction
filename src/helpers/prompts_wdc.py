"""Prompt contract `v2-wdc` for WDC-PAVE (title + description).

`src/helpers/prompts.py` (v1) stays frozen; this module only adds the description block, a normalisation variant
(`v2-wdc-norm`) and the context budget. The parser / ChatML helpers are re-used from v1.

Contract
    Input : category, ordered schema attributes, product title and description.
    Output: ONE JSON object with every schema attribute as a key (schema order); the value as written in the
            text (extraction) or its normalised form (norm variant), or "n/a".

No truncation anywhere: `check_fits` raises `PromptOverflow` if prompt + MAX_TOKENS_V2 exceeds N_CTX_V2.
`N_CTX_V2` / `MAX_TOKENS_V2` / `MAX_LEN_V2` are frozen from the measurements in results/metrics/wdc_data_stats.md
(scripts/data_stats.py --dataset wdc-pave).
"""
from __future__ import annotations

import json

from src.helpers import data
from src.helpers.prompts import (  # noqa: F401  (re-exported: the parser and ChatML helpers are shared with v1)
    GEN_KWARGS, NA, STOP, chat_prompt, format_json, normalize_pred, parse_output, sft_target,
)

PROMPT_VERSION = "v2-wdc-2026-11-09"
NORM_PROMPT_VERSION = "v2-wdc-norm-2026-11-09"

# Frozen from Step 0.4 (results/metrics/wdc_data_stats.md, Qwen3 tokenizer, train_large + test): longest prompt 1,769
# (norm few-shot) + MAX_TOKENS_V2 + 64 = 2,217 > 2,048, so 3,072. Longest gold JSON = 214 tokens -> x1.5 -> 384.
N_CTX_V2 = 3072
MAX_TOKENS_V2 = 384
MAX_LEN_V2 = 960  # LoRA: longest train example (zero-shot prompt + target; norm = 928), rounded up to a multiple of 64
GEN_KWARGS_V2 = {**GEN_KWARGS, "max_tokens": MAX_TOKENS_V2}
N_CTX_GRID = (2048, 3072, 4096, 6144, 8192)

INSTRUCTION = (
    "Extract attribute values from an e-commerce product title and description.\n"
    "Category: {category}\n"
    "Attributes (in order): {attributes}\n"
    "Return exactly one JSON object whose keys are all of the attributes above, in the same order. "
    "Each value is the attribute value as written in the title or description. If neither mentions an "
    "attribute, its value must be exactly \"n/a\" (not \"unknown\", not a guess). Output only the JSON object."
)
NORM_INSTRUCTION = (
    "Extract attribute values from an e-commerce product title and description and normalise them.\n"
    "Category: {category}\n"
    "Attributes (in order): {attributes}\n"
    "Return exactly one JSON object whose keys are all of the attributes above, in the same order. "
    "Each value is the attribute value found in the title or description, rewritten in the normalised form "
    "described below; attributes without a rule keep the value as written. If neither mentions an "
    "attribute, its value must be exactly \"n/a\" (not \"unknown\", not a guess). Output only the JSON object."
    "\nNormalisation rules:\n{rules}"
)
EXAMPLES_HEADER = "\n\nExamples:"
EXAMPLE = "\nTitle: {title}\nDescription: {description}\nJSON: {json}"
QUERY = "\n\nTitle: {title}\nDescription: {description}\nJSON:"
EXAMPLE_TITLE_ONLY = "\nTitle: {title}\nJSON: {json}"
QUERY_TITLE_ONLY = "\n\nTitle: {title}\nJSON:"

# Own-words rules per attribute (from the dataset documentation's description of the four operations).
_UNIT_RULES = {
    "Width": "centimetres, one decimal, number only (e.g. 39 inches -> 99.1)",
    "Length": "centimetres, one decimal, number only",
    "Depth": "centimetres, one decimal, number only",
    "Height": "centimetres, one decimal, number only",
    "Paper Weight": "kilograms, two decimals, number only",
    "Size/Weight": "whole grams, number only (e.g. 11 oz -> 312)",
    "Rotational Speed": "whole number of rpm (e.g. 10K -> 10000)",
}
_STR_RULES = {
    "Part Number": "keep only letters and digits",
    "Manufacturer Stock Number": "keep only letters and digits",
    "Model Number": "keep only letters and digits",
    "Ports": "the number only",
    "Processor Core": "the number only",
    "Pack Quantity": "a single number",
    "Retail UPC": "the manufacturer code, i.e. digits 2 to 6 of the UPC",
    "Brand": "UPPERCASE",
}
_NAME_RULES = {
    "Manufacturer": "the full company name (e.g. HP -> Hewlett-Packard)",
    "Generation": "the full form (e.g. G5 -> Generation 5)",
    "Capacity": "number plus the unit written out (e.g. 160GB -> 160 Gigabytes)",
    "Cache": "number plus the unit written out (e.g. 8MB -> 8 Megabytes)",
}


def norm_rules(category: str, attributes: list[str]) -> str:
    """One rule line per normalised attribute of the category (operation + closed class list)."""
    meta = data.load_norm_meta()
    lines = []
    for a in attributes:
        op = meta["operations"].get(f"{category}/{a}")
        if op == "unit_conversion":
            lines.append(f"- {a}: {_UNIT_RULES[a]}")
        elif op == "string_wrangling":
            lines.append(f"- {a}: {_STR_RULES[a]}")
        elif op == "name_expansion":
            lines.append(f"- {a}: {_NAME_RULES[a]}")
        elif op == "generalisation":
            classes = meta["classes"].get(f"{category}/{a}", [])
            lines.append(f"- {a}: one of {json.dumps(classes, ensure_ascii=False)}")
    return "\n".join(lines)


def user_message(
    category: str, attributes: list[str], title: str, description: str | None, examples: list[dict] | None = None,
    norm: bool = False,
) -> str:
    """Zero-/few-shot user message. `description=None` gives the title-only block (diagnostics)."""
    attrs = json.dumps(list(attributes), ensure_ascii=False)
    if norm:
        msg = NORM_INSTRUCTION.format(category=category, attributes=attrs, rules=norm_rules(category, attributes))
    else:
        msg = INSTRUCTION.format(category=category, attributes=attrs)
    with_desc = description is not None
    ex_t, q_t = (EXAMPLE, QUERY) if with_desc else (EXAMPLE_TITLE_ONLY, QUERY_TITLE_ONLY)
    if examples:
        msg += EXAMPLES_HEADER + "".join(
            ex_t.format(title=ex["title"], description=ex.get("description", ""), json=format_json(ex["output"], attributes))
            for ex in examples
        )
    return msg + q_t.format(title=title, description=description or "")


def build_prompt(
    category: str, attributes: list[str], title: str, description: str | None,
    examples: list[dict] | None = None, norm: bool = False,
) -> str:
    """Full ChatML prompt (thinking disabled) for one offer."""
    return chat_prompt(user_message(category, attributes, title, description, examples, norm))


def prompt_version(norm: bool = False) -> str:
    return NORM_PROMPT_VERSION if norm else PROMPT_VERSION


class PromptOverflow(RuntimeError):
    """A prompt plus the generation budget does not fit the context window (never truncated)."""


def check_fits(prompt_tokens: int, n_ctx: int = N_CTX_V2, max_tokens: int = MAX_TOKENS_V2) -> None:
    if prompt_tokens + max_tokens > n_ctx:
        raise PromptOverflow(f"{prompt_tokens} prompt + {max_tokens} generation tokens > n_ctx {n_ctx}")


def smallest_n_ctx(max_prompt_tokens: int, max_tokens: int = MAX_TOKENS_V2, margin: int = 64) -> int:
    need = max_prompt_tokens + max_tokens + margin
    for n in N_CTX_GRID:
        if n >= need:
            return n
    raise PromptOverflow(f"needs {need} tokens > largest n_ctx {N_CTX_GRID[-1]}")
