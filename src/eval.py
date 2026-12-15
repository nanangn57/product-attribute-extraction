"""Scoring in the ExtractGPT convention (plan step 2.1; research/01 section 4).

Bucket per (offer, schema attribute):
    gold absent / pred absent   -> nn (ignored)
    gold absent / pred value    -> nv (hallucinated)
    gold value  / pred absent   -> vn (missed)
    gold value  / pred matches any gold value -> vc (correct)
    gold value  / pred differs  -> vw (wrong)
P = vc/(vc+vw+nv), R = vc/(vc+vw+vn), F1 = harmonic mean. Micro over pooled counts.

Match modes: "exact" = casefold + strip + collapsed whitespace equality;
             "exact_cs" = the same but CASE-SENSITIVE (what the WDC-PAVE official evaluator does; the primary
                          mode of the normalised track, where upper-casing a brand is part of the answer);
             "fuzzy" = NFKC/lowercase/punctuation-stripped text with rapidfuzz ratio >= threshold.

Protocols:
    "schema"     (default, plan section 4.1): every attribute of the category schema is scored, so
                 hallucinations on absent attributes count as nv.
    "extractgpt" (compat): only attributes present in the gold dict are scored, as in
                 ExtractGPT pieutils/evaluation.py (`unique_attribute not in target: continue`).
                 nv and nn are then always 0 on OA-Mine because absent attributes are missing keys.

Differences to ExtractGPT's code (pinned commit 3f96461): its exact match is case-sensitive and does
not strip predictions; it also treats the string "None" as absent (we do too); its "macro" averages
over (attribute, category) pairs, ours reports macro over categories plus that attribute-level macro
(`macro_attr_f1`); it has no fuzzy mode.

Uncertainty: `bootstrap_f1` gives a percentile 95% CI for micro-F1 by resampling products (1,000
resamples, seed 42) and, given a second prediction set, the paired CI of the F1 difference.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Iterable

import numpy as np
from rapidfuzz import fuzz

BUCKETS = ("vc", "vw", "vn", "nv", "nn")
FUZZY_THRESHOLD = 90
ABSENT_STRINGS = {"", "n/a", "none", "null"}


def is_absent(value) -> bool:
    return value is None or str(value).strip().lower() in ABSENT_STRINGS


def norm_exact(s: str) -> str:
    return " ".join(str(s).casefold().split())


def norm_cs(s: str) -> str:
    return " ".join(str(s).split())


def norm_fuzzy(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def values_match(pred: str, golds: Iterable[str], mode: str = "exact", threshold: int = FUZZY_THRESHOLD) -> bool:
    if mode == "exact":
        p = norm_exact(pred)
        return any(p == norm_exact(g) for g in golds)
    if mode == "exact_cs":
        p = norm_cs(pred)
        return any(p == norm_cs(g) for g in golds)
    if mode == "fuzzy":
        p = norm_fuzzy(pred)
        return any(p == (g := norm_fuzzy(x)) or fuzz.ratio(p, g) >= threshold for x in golds)
    raise ValueError(f"unknown match mode {mode!r}")


def classify(golds: list[str], pred, mode: str = "exact", threshold: int = FUZZY_THRESHOLD) -> str:
    golds = [g for g in golds if not is_absent(g)]
    if not golds:
        return "nn" if is_absent(pred) else "nv"
    if is_absent(pred):
        return "vn"
    return "vc" if values_match(str(pred), golds, mode, threshold) else "vw"


def prf(c: dict) -> tuple[float, float, float]:
    vc, vw, vn, nv = c.get("vc", 0), c.get("vw", 0), c.get("vn", 0), c.get("nv", 0)
    p = vc / (vc + vw + nv) if vc + vw + nv else 0.0
    r = vc / (vc + vw + vn) if vc + vw + vn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _empty() -> dict:
    return {b: 0 for b in BUCKETS}


def keep_attr(rec: dict, attr: str, attributes_filter) -> bool:
    """`attributes_filter`: None (all) or a collection of "<category>/<attribute>" keys (e.g. the 37 normalised
    WDC attributes for the ext37 / norm37 views)."""
    return attributes_filter is None or f"{rec['category']}/{attr}" in attributes_filter


def _skip(rec: dict, attr: str, golds, protocol: str, attributes_filter) -> bool:
    if not keep_attr(rec, attr, attributes_filter):
        return True
    # extractgpt: attributes missing from the gold are not scored; WDC writes absent attributes as explicit
    # "n/a" keys (absent_explicit), so there every attribute is scored (extractgpt == schema)
    return protocol == "extractgpt" and not golds and not rec.get("absent_explicit")


def score(
    records: list[dict],
    preds: dict[str, dict],
    mode: str = "exact",
    protocol: str = "schema",
    threshold: int = FUZZY_THRESHOLD,
    attributes_filter=None,
) -> dict:
    """records: normalised data records; preds: {record id: {attr: value}} (missing ids / attrs = absent).

    Returns {"overall": {...}, "per_category": {cat: {...}}, "per_attribute": {"cat/attr": {...}},
             "macro_category_f1", "macro_attr_f1", "mode", "protocol"} where each entry holds the
    bucket counts plus precision / recall / f1.
    """
    if protocol not in ("schema", "extractgpt"):
        raise ValueError(f"unknown protocol {protocol!r}")
    total = _empty()
    cats: dict[str, dict] = defaultdict(_empty)
    attrs: dict[str, dict] = defaultdict(_empty)
    for rec in records:
        pred = preds.get(rec["id"], {}) or {}
        for attr, golds in rec["gold"].items():
            if _skip(rec, attr, golds, protocol, attributes_filter):
                continue
            b = classify(golds, pred.get(attr), mode, threshold)
            for d in (total, cats[rec["category"]], attrs[f"{rec['category']}/{attr}"]):
                d[b] += 1

    def finish(c: dict) -> dict:
        p, r, f = prf(c)
        return {**c, "precision": p, "recall": r, "f1": f}

    per_cat = {k: finish(v) for k, v in sorted(cats.items())}
    per_attr = {k: finish(v) for k, v in sorted(attrs.items()) if v["vc"] + v["vw"] + v["vn"] + v["nv"] > 0}
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
    return {
        "mode": mode,
        "protocol": protocol,
        "overall": finish(total),
        "per_category": per_cat,
        "per_attribute": per_attr,
        "macro_category_f1": mean([v["f1"] for v in per_cat.values()]),
        "macro_attr_f1": mean([v["f1"] for v in per_attr.values()]),
    }


def gold_as_preds(records: list[dict]) -> dict[str, dict]:
    """Oracle predictions: the first gold value of each attribute, "n/a" when absent."""
    return {r["id"]: {a: (v[0] if v else "n/a") for a, v in r["gold"].items()} for r in records}


# ---------------------------------------------------------------- paired bootstrap over products (Wave 2)
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42
_COUNT_KEYS = ("vc", "vw", "vn", "nv")


def record_counts(
    records: list[dict], preds: dict[str, dict], mode: str = "exact", protocol: str = "schema",
    threshold: int = FUZZY_THRESHOLD, attributes_filter=None,
):
    """(n_records, 4) int array of vc, vw, vn, nv per product (same bucketing as `score`)."""
    out = np.zeros((len(records), len(_COUNT_KEYS)), dtype=np.int64)
    for i, rec in enumerate(records):
        pred = preds.get(rec["id"], {}) or {}
        for attr, golds in rec["gold"].items():
            if _skip(rec, attr, golds, protocol, attributes_filter):
                continue
            b = classify(golds, pred.get(attr), mode, threshold)
            if b != "nn":
                out[i, _COUNT_KEYS.index(b)] += 1
    return out


def _f1_rows(c):
    """Micro F1 for each row of a (..., 4) array of pooled vc, vw, vn, nv counts (0 where undefined)."""
    vc, vw, vn, nv = (c[..., k].astype(float) for k in range(4))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(vc + vw + nv > 0, vc / (vc + vw + nv), 0.0)
        r = np.where(vc + vw + vn > 0, vc / (vc + vw + vn), 0.0)
        return np.where(p + r > 0, 2 * p * r / (p + r), 0.0)


def bootstrap_f1(
    records: list[dict],
    preds: dict[str, dict],
    preds_b: dict[str, dict] | None = None,
    mode: str = "exact",
    protocol: str = "schema",
    n_resamples: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
    threshold: int = FUZZY_THRESHOLD,
    attributes_filter=None,
) -> dict:
    """Percentile bootstrap CI for micro-F1, resampling *products* with replacement.

    With `preds_b`, the same resampled product sets score both systems (paired bootstrap) and the
    result also holds the CI of diff = F1(preds) - F1(preds_b) and a two-sided bootstrap p-value
    (2 * min(share of diffs <= 0, share >= 0), capped at 1).
    """
    ca = record_counts(records, preds, mode, protocol, threshold, attributes_filter)
    idx = np.random.default_rng(seed).integers(0, len(records), size=(n_resamples, len(records)))
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    fa = _f1_rows(ca[idx].sum(axis=1))
    out = {
        "mode": mode, "protocol": protocol, "n_products": len(records), "n_resamples": n_resamples,
        "seed": seed, "f1": float(_f1_rows(ca.sum(axis=0))),
        "f1_ci_low": float(np.percentile(fa, lo_q)), "f1_ci_high": float(np.percentile(fa, hi_q)),
    }
    if preds_b is not None:
        cb = record_counts(records, preds_b, mode, protocol, threshold, attributes_filter)
        fb = _f1_rows(cb[idx].sum(axis=1))
        d = fa - fb
        out.update({
            "f1_b": float(_f1_rows(cb.sum(axis=0))),
            "f1_b_ci_low": float(np.percentile(fb, lo_q)), "f1_b_ci_high": float(np.percentile(fb, hi_q)),
            "diff": out["f1"] - float(_f1_rows(cb.sum(axis=0))),
            "diff_ci_low": float(np.percentile(d, lo_q)), "diff_ci_high": float(np.percentile(d, hi_q)),
            "p_value": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))),
        })
    return out


# ---------------------------------------------------------------- WDC breakdowns (plan 1.6)
def _finish(c: dict) -> dict:
    p, r, f = prf(c)
    return {**c, "precision": p, "recall": r, "f1": f}


def per_operation(
    records: list[dict], preds: dict[str, dict], operations: dict[str, str | None], mode: str = "exact_cs",
    protocol: str = "schema",
) -> dict[str, dict]:
    """Bucket counts + P/R/F1 per normalisation operation. `operations` = {"<category>/<attribute>": op | None}
    (data/schemas/wdc-pave-norm.json "operations"); attributes without an operation are left out."""
    out: dict[str, dict] = defaultdict(_empty)
    for rec in records:
        pred = preds.get(rec["id"], {}) or {}
        for attr, golds in rec["gold"].items():
            op = operations.get(f"{rec['category']}/{attr}")
            if op is None or _skip(rec, attr, golds, protocol, None):
                continue
            out[op][classify(golds, pred.get(attr), mode)] += 1
    return {k: _finish(v) for k, v in sorted(out.items())}


def length_bucket(
    records: list[dict], preds: dict[str, dict], n_tokens: dict[str, int], edges: list[int], mode: str = "exact",
    protocol: str = "schema", extra_edge_label: str | None = None, attributes_filter=None,
) -> dict[str, dict]:
    """Scores per input-length bucket. `n_tokens` = {record id: input tokens}; bucket i = (edges[i-1], edges[i]]
    with edges ascending; a last open bucket collects tokens > edges[-1]. Keys look like "<=213" / ">213"."""
    labels = [f"<={e}" for e in edges] + [f">{edges[-1]}"]
    groups: dict[str, list[dict]] = {l: [] for l in labels}
    for rec in records:
        n = n_tokens[rec["id"]]
        i = next((k for k, e in enumerate(edges) if n <= e), len(edges))
        groups[labels[i]].append(rec)
    return {
        l: {"n_products": len(rs), **score(rs, preds, mode, protocol, attributes_filter=attributes_filter)["overall"]}
        for l, rs in groups.items() if rs
    }


def gold_location(
    records: list[dict], preds: dict[str, dict], mode: str = "exact", protocol: str = "schema"
) -> dict[str, dict]:
    """Breakdown of gold-valued (offer, attribute) pairs by where the gold occurs (WDC `gold_pid`):
    "title_only" (every variant pid == [0]), "description_only" (no variant has pid 0), "both" (otherwise).
    Reports counts and recall = vc / (vc + vw + vn)."""
    out: dict[str, dict] = defaultdict(_empty)
    for rec in records:
        pred = preds.get(rec["id"], {}) or {}
        for attr, variants in rec.get("gold_pid", {}).items():
            pid_sets = [set(p) for p in variants.values()]
            has0 = any(0 in p for p in pid_sets)
            has1 = any(1 in p for p in pid_sets)
            loc = "both" if has0 and has1 else "title_only" if has0 else "description_only"
            out[loc][classify(rec["gold"].get(attr, []), pred.get(attr), mode)] += 1
    res = {}
    for k, v in sorted(out.items()):
        n = v["vc"] + v["vw"] + v["vn"]
        res[k] = {**v, "n_gold": n, "recall": v["vc"] / n if n else 0.0}
    return res
