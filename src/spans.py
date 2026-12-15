"""Span projection of gold attribute values onto product titles (plan step 4.1, Track A).

Each gold value is located in the title in this order:
  1. "exact"      case-insensitive exact substring (word-boundary occurrences preferred)
  2. "normalised" match after normalisation (NFKC + casefold, punctuation -> space, whitespace
                  collapsed); a second pass also drops all spaces ("16oz" == "16 oz")
  3. "fuzzy"      token-level fuzzy match: rapidfuzz `partial_ratio` >= 90 on the normalised
                  strings; the aligned region is snapped to whole title words
  otherwise       "none" (unprojectable; kept in the test gold, sets the extractive recall ceiling)

Words follow BERT's basic pre-tokenisation (whitespace + every punctuation char is its own word), so
a projected character span maps onto a contiguous run of title words. The tagger labels whole words,
so `snap_text` (the title substring covering those words) is what an extractive tagger can output.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

from rapidfuzz import fuzz

FUZZY_THRESHOLD = 90
KINDS = ("exact", "normalised", "fuzzy", "none")
_WORD_RE = re.compile(r"[^\W_]+|[^\w\s]|_")


def words(title: str) -> list[tuple[str, int, int]]:
    """BERT-basic-style words with character offsets: alnum runs, single punctuation chars."""
    return [(m.group(), m.start(), m.end()) for m in _WORD_RE.finditer(title)]


def _is_alnum(c: str) -> bool:
    return c.isalnum()


def _norm_with_map(s: str, drop_spaces: bool = False) -> tuple[str, list[int]]:
    """Normalised string + map from each normalised char to its original char index."""
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(s):
        for c in unicodedata.normalize("NFKC", ch).casefold():
            if not _is_alnum(c):
                if drop_spaces or not out or out[-1] == " ":
                    continue
                c = " "
            out.append(c)
            idx.append(i)
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def normalise(s: str, drop_spaces: bool = False) -> str:
    return _norm_with_map(s, drop_spaces)[0]


def _occurrences(hay: str, needle: str) -> list[int]:
    out, i = [], hay.find(needle)
    while i >= 0:
        out.append(i)
        i = hay.find(needle, i + 1)
    return out


def _bounded(hay: str, start: int, end: int) -> bool:
    return (start == 0 or not _is_alnum(hay[start - 1])) and (end == len(hay) or not _is_alnum(hay[end]))


def _best_occurrence(hay: str, needle: str) -> int | None:
    occ = _occurrences(hay, needle)
    if not occ:
        return None
    for o in occ:
        if _bounded(hay, o, o + len(needle)):
            return o
    return occ[0]


@dataclass
class Span:
    kind: str                     # exact | normalised | fuzzy | none
    start: int = -1               # char span in the title (matched region)
    end: int = -1
    word_start: int = -1          # inclusive / exclusive word indices covering [start, end)
    word_end: int = -1
    snap_text: str = ""           # title[first word start : last word end] (what the tagger can emit)
    score: float = 0.0

    @property
    def found(self) -> bool:
        return self.kind != "none"


def _snap(title: str, start: int, end: int, kind: str, score: float) -> Span:
    ws = words(title)
    idx = [k for k, (_, s, e) in enumerate(ws) if s < end and e > start]
    if not idx:
        return Span("none")
    w0, w1 = idx[0], idx[-1] + 1
    return Span(kind, start, end, w0, w1, title[ws[w0][1] : ws[w1 - 1][2]], score)


def project(value: str, title: str, threshold: int = FUZZY_THRESHOLD) -> Span:
    """Locate one gold value in the title (see module docstring for the cascade)."""
    value = value.strip()
    if not value:
        return Span("none")
    # 1. case-insensitive exact
    tl, vl = title.casefold(), value.casefold()
    if len(tl) == len(title):  # casefold kept offsets aligned
        o = _best_occurrence(tl, vl)
        if o is not None:
            return _snap(title, o, o + len(vl), "exact", 100.0)
    # 2. normalised (punctuation/whitespace), then with spaces removed
    for drop in (False, True):
        tn, tmap = _norm_with_map(title, drop)
        vn = normalise(value, drop)
        if vn and tn:
            o = _best_occurrence(tn, vn)
            if o is not None:
                return _snap(title, tmap[o], tmap[o + len(vn) - 1] + 1, "normalised", 100.0)
    # 3. token-level fuzzy (partial_ratio on normalised strings, snapped to words)
    tn, tmap = _norm_with_map(title)
    vn = normalise(value)
    if vn and tn:
        al = fuzz.partial_ratio_alignment(vn, tn, score_cutoff=threshold)
        if al is not None and al.score >= threshold and al.dest_end > al.dest_start:
            return _snap(title, tmap[al.dest_start], tmap[al.dest_end - 1] + 1, "fuzzy", al.score)
    return Span("none")


def project_record(rec: dict, threshold: int = FUZZY_THRESHOLD) -> dict[str, Span | None]:
    """attr -> Span of the first projectable gold value (None when the gold is n/a).
    OA-Mine has no multi-value golds; for safety the first value with the best kind wins."""
    out: dict[str, Span | None] = {}
    for attr, golds in rec["gold"].items():
        if not golds:
            out[attr] = None
            continue
        spans = [project(g, rec["title"], threshold) for g in golds]
        out[attr] = min(spans, key=lambda s: KINDS.index(s.kind))
    return out


def oracle_preds(records: list[dict], threshold: int = FUZZY_THRESHOLD) -> dict[str, dict[str, str]]:
    """Best possible extractive (word-level) predictions: the snapped projected span, else n/a."""
    preds = {}
    for rec in records:
        sp = project_record(rec, threshold)
        preds[rec["id"]] = {a: (s.snap_text if s is not None and s.found else "n/a") for a, s in sp.items()}
    return preds


def projection_stats(records: list[dict], threshold: int = FUZZY_THRESHOLD) -> dict[str, list[dict]]:
    """Per-category and per-attribute shares of projected / fuzzily projected / unprojectable values.

    Returns {"by_category": rows, "by_attribute": rows, "overall": [row]} where each row has counts
    n_values, exact, normalised, fuzzy, none, partial_word (span cuts through a word, so the
    word-level tagger cannot emit the exact gold) and the corresponding shares.
    """
    cat_c: dict[str, Counter] = defaultdict(Counter)
    attr_c: dict[tuple[str, str], Counter] = defaultdict(Counter)
    tot: Counter = Counter()
    for rec in records:
        for attr, sp in project_record(rec, threshold).items():
            if sp is None:
                continue
            c = Counter({"n_values": 1, sp.kind: 1})
            if sp.found and normalise(sp.snap_text) != normalise(rec["title"][sp.start : sp.end]):
                c["partial_word"] += 1
            for d in (cat_c[rec["category"]], attr_c[(rec["category"], attr)], tot):
                d.update(c)

    def row(c: Counter, **key) -> dict:
        n = c["n_values"]
        r = {**key, "n_values": n, **{k: c[k] for k in KINDS}, "partial_word": c["partial_word"]}
        for k in (*KINDS, "partial_word"):
            r[f"share_{k}"] = c[k] / n if n else 0.0
        r["share_projected"] = (n - c["none"]) / n if n else 0.0
        return r

    return {
        "overall": [row(tot)],
        "by_category": [row(c, category=k) for k, c in sorted(cat_c.items())],
        "by_attribute": [row(c, category=k[0], attribute=k[1]) for k, c in sorted(attr_c.items())],
    }
