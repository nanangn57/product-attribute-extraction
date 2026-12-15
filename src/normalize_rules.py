"""Rule-based normaliser for WDC-PAVE (WDC plan decision 12, step 1.11): the deterministic second stage of
BERT + rules, also applied to the extraction output of every other method.

    normalize(category, attribute, value) -> (value_out, how)
    how in {"rule", "lookup_exact", "lookup_ci", "lookup_fuzzy", "fallback", "passthrough"}

Operations (data/schemas/wdc-pave-norm.json "operations"):
    unit_conversion   generic parsers (cm 1 decimal, kg, whole grams, rpm)   -> "rule" / "fallback"
    string_wrangling  generic rewriting (alphanumerics, first integer, UPC digits 2-6, UPPERCASE) -> "rule" / "fallback"
    name_expansion    unit-abbreviation regex (Capacity, Cache), else lookup                      -> "rule" / "lookup_*" / "fallback"
    generalisation    lookup (+ optional fuzzy nearest key), else unchanged                       -> "lookup_*" / "fallback"
Attributes outside the 37 normalised ones pass through unchanged ("passthrough"); "n/a" stays "n/a".

Lookups (data/normalizer/wdc-pave_lookup.json, scripts/build_normalizer.py) are built ONLY from train_large minus dev.
The authors' normalisation code (wbsg-uni-mannheim/wdc-pave, pieutils/normalization.py, blob
70bf248574fb1510b9c134da34b68ecb0d1befcd, no LICENSE file) is NOT copied: the generic logic below is re-implemented
from the documented rules; the authors' value dictionaries and special cases (written over all splits, test
included) are never used. The authors' generic functions only serve as a test oracle (tests/test_normalize_rules.py).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz, process

from src import data

NORMALIZER_VERSION = "wdc-rules-2026-11-09"
LOOKUP_PATH = data.DATA_DIR / "normalizer" / "wdc-pave_lookup.json"
NA = "n/a"

# Tunable on dev only (scripts/tune_normalizer.py); the frozen values are recorded in results/metrics/wdc_normalizer_dev.md.
CONFIG = {
    "paper_weight_decimals": 1,   # documentation says 2; the authors' code and train gold use 1 (dev-checked)
    "fuzzy": True,
    "fuzzy_threshold": 80,
    "lookup_before_rule_for_name_expansion": False,
}

LB_TO_KG, OZ_TO_G, LB_TO_G = 0.453, 28.3495, 453.592  # lb->kg as in the dataset's published example (20 lb -> 9.06)
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "single": 1, "dual": 2, "pair": 2, "trio": 3, "triple": 3, "quad": 4, "dozen": 12,
}
_NUM = r"(?:\d+[ -]\d+/\d+|\d+/\d+|\d*\.\d+|\d+)"
_UNIT_STORAGE = {"t": "Terabytes", "tb": "Terabytes", "g": "Gigabytes", "gb": "Gigabytes", "m": "Megabytes",
                 "mb": "Megabytes", "k": "Kilobytes", "kb": "Kilobytes", "w": "Watts"}


def _to_float(tok: str) -> float:
    tok = tok.strip()
    m = re.fullmatch(r"(\d+)[ -](\d+)/(\d+)", tok)
    if m:
        return int(m[1]) + int(m[2]) / int(m[3])
    m = re.fullmatch(r"(\d+)/(\d+)", tok)
    if m:
        return int(m[1]) / int(m[2])
    return float(tok)


def _clean(s: str) -> str:
    return (s.replace("\u201d", '"').replace("\u2033", '"').replace("\u2019", "'").replace("\u2032", "'")
            .replace("\u2013", "-").replace("\u00a0", " ").strip())


def _pairs(s: str, unit_re: str) -> list[tuple[float, str]]:
    return [(_to_float(m[1]), m[2].lower()) for m in re.finditer(rf"({_NUM})[\s-]*({unit_re})(?![a-z])", s, re.I)]


# ---------------------------------------------------------------- unit conversion
_LEN_UNITS = r"cm|mm|yards?|yds?|yd|feet|foot|ft\.?|inch(?:es)?|in\.?|m(?![a-z])|\"|'"
_TO_IN = {"cm": 1 / 2.54, "mm": 0.1 / 2.54, "m": 100 / 2.54, "yd": 36.0, "yds": 36.0, "yard": 36.0, "yards": 36.0,
          "ft": 12.0, "ft.": 12.0, "feet": 12.0, "foot": 12.0, "'": 12.0}


def _upper_bound(s: str) -> str:
    parts = re.split(r"\s+to\s+|\s+-\s+", s, maxsplit=1)
    return parts[-1] if len(parts) == 2 and re.search(r"\d", parts[0]) and re.search(r"\d", parts[1]) else s


def to_cm(value: str) -> str | None:
    """Length -> cm, 1 decimal, no unit. Handles ", in, fractions (17-7/8"), ft + in, yd, mm, cm, m, ranges
    (upper bound); a bare number is read as inches (as in the gold)."""
    s = _upper_bound(_clean(value))
    pairs = _pairs(s, _LEN_UNITS)
    if pairs:
        inches = sum(n * (_TO_IN.get(u, 1.0)) for n, u in pairs)
    else:
        m = re.match(rf"\s*({_NUM})", s)
        if not m:
            return None
        inches = _to_float(m[1])
    return f"{round(inches * 2.54, 1)}"


def to_kg(value: str, decimals: int | None = None) -> str | None:
    decimals = CONFIG["paper_weight_decimals"] if decimals is None else decimals
    s = _upper_bound(_clean(value))
    pairs = _pairs(s, r"kg|lbs?|pounds?|oz|ounces?|g/m2|gsm|g")
    if not pairs:
        m = re.search(rf"\b(lbs?|pounds?)\.?\s*({_NUM})", s, re.I)  # "Lbs. 20"
        pairs = [(_to_float(m[2]), "lb")] if m else []
    if not pairs:
        return None
    kg = 0.0
    for n, u in pairs:
        kg += n * (1.0 if u == "kg" else LB_TO_KG if u.startswith(("lb", "pound")) else OZ_TO_G / 1000 if u.startswith(("oz", "ounce")) else 0.001)
    return f"{round(kg, decimals)}"


def to_grams(value: str) -> str | None:
    s = _clean(value)
    pairs = _pairs(s, r"kg|lbs?|pounds?|oz|ounces?|grams?|g")
    if not pairs:
        return None
    g = 0.0
    for n, u in pairs:
        g += n * (1000.0 if u == "kg" else LB_TO_G if u.startswith(("lb", "pound")) else OZ_TO_G if u.startswith(("oz", "ounce")) else 1.0)
    return str(int(round(g)))


def to_rpm(value: str) -> str | None:
    s = _clean(value).replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*k\b", s, re.I)
    if m:
        return str(int(round(float(m[1]) * 1000)))
    m = re.search(r"\d+(?:\.\d+)?", s)
    return str(int(round(float(m[0])))) if m else None


# ---------------------------------------------------------------- string wrangling
def alnum(value: str) -> str | None:
    out = re.sub(r"[^A-Za-z0-9]", "", value)
    return out or None


def first_int(value: str) -> str | None:
    s = _clean(value).replace(",", "")
    m = re.search(r"\d+", s)
    if m:
        return str(int(m[0]))
    for w in re.findall(r"[a-z]+", s.lower()):
        if w in NUMBER_WORDS:
            return str(NUMBER_WORDS[w])
    return None


def upc_manufacturer_code(value: str) -> str | None:
    digits = re.sub(r"\D", "", value)
    return digits[1:6] if len(digits) >= 6 else None


def upper(value: str) -> str | None:
    return value.upper()


# ---------------------------------------------------------------- name expansion (generic unit regex)
def expand_storage(value: str) -> str | None:
    """`160GB` -> `160 Gigabytes`, `35/70-GB` -> `35/70 Gigabytes`, `8MB-2x4MB` -> `8 Megabytes`, `1M` -> `1 Megabytes`."""
    m = re.match(r"\s*([\d./]+?)\s*-?\s*(tb|gb|mb|kb|t|g|m|k|w)\b", _clean(value), re.I)
    return f"{m[1]} {_UNIT_STORAGE[m[2].lower()]}" if m else None


RULES = {
    "Width": to_cm, "Length": to_cm, "Depth": to_cm, "Height": to_cm,
    "Paper Weight": to_kg, "Size/Weight": to_grams, "Rotational Speed": to_rpm,
    "Part Number": alnum, "Manufacturer Stock Number": alnum, "Model Number": alnum,
    "Ports": first_int, "Processor Core": first_int, "Pack Quantity": first_int,
    "Retail UPC": upc_manufacturer_code, "Brand": upper,
    "Capacity": expand_storage, "Cache": expand_storage,
}


# ---------------------------------------------------------------- lookups
def _key(s: str) -> str:
    return " ".join(s.casefold().split())


@lru_cache(maxsize=1)
def load_lookup(path: str | None = None) -> dict:
    p = Path(path) if path else LOOKUP_PATH
    if not p.exists():
        return {"tables": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def _lookup(table: dict, value: str, fuzzy: bool, threshold: int) -> tuple[str, str] | None:
    exact = table.get("exact", {})
    if value in exact:
        return exact[value], "lookup_exact"
    ci = table.get("ci", {})
    k = _key(value)
    if k in ci:
        return ci[k], "lookup_ci"
    if fuzzy and ci:
        hit = process.extractOne(k, list(ci), scorer=fuzz.ratio, score_cutoff=threshold)
        if hit:
            return ci[hit[0]], "lookup_fuzzy"
    return None


def normalize(category: str, attribute: str, value, lookup: dict | None = None, config: dict | None = None
              ) -> tuple[str, str]:
    """(normalised value, how). One value in, one value out."""
    cfg = CONFIG if config is None else {**CONFIG, **config}
    if value is None or str(value).strip().lower() in ("", NA, "none", "null"):
        return NA, "passthrough"
    value = str(value).strip()
    key = f"{category}/{attribute}"
    op = data.load_norm_meta()["operations"].get(key)
    if op is None:
        return value, "passthrough"
    lk = (load_lookup() if lookup is None else lookup).get("tables", {}).get(key)
    if op == "name_expansion" and cfg["lookup_before_rule_for_name_expansion"] and lk:
        hit = _lookup(lk, value, False, 100)
        if hit:
            return hit
    if op != "generalisation":
        rule = RULES.get(attribute)
        if rule is not None:
            try:
                out = rule(value, cfg["paper_weight_decimals"]) if rule is to_kg else rule(value)
            except (ValueError, ZeroDivisionError):
                out = None
            if out is not None:
                return out, "rule"
    if op in ("name_expansion", "generalisation") and lk:
        hit = _lookup(lk, value, cfg["fuzzy"] and op == "generalisation", cfg["fuzzy_threshold"])
        if hit:
            return hit
    return value, "fallback"
