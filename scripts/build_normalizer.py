"""Build data/normalizer/wdc-pave_lookup.json for src/helpers/normalize_rules.py.

Usage: python scripts/build_normalizer.py

Lookups (raw -> normalised) exist only for the name_expansion and generalisation attributes. They are built from
train_large MINUS the frozen dev split; dev and test ids never contribute (asserted). For every (offer, attribute)
the raw variants (extraction gold, `wdc-pave`) are aligned with the normalised values (`wdc-pave-norm`):
  one normalised value        -> every raw variant maps to it;
  several normalised values   -> align by casefold equality, then by the generic rule output, then initials (HP ->
                                 Hewlett-Packard), then a leftover 1x1 pair,
                                 then string similarity >= 80; otherwise the raw variant is skipped (ambiguous).
Keys are stored exactly (`exact`) and casefolded/whitespace-collapsed (`ci`); conflicts: majority vote, ties by first seen.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.helpers import data  # noqa: E402
from src.helpers import normalize_rules as NR  # noqa: E402


def _initials(name: str) -> str:
    return "".join(w[0] for w in re.split(r"[\s\-/]+", name.casefold()) if w)


def align(raws: list[str], norms: list[str], attribute: str) -> tuple[dict[str, str], int]:
    """raw -> normalised pairs for one (offer, attribute); second item = number of skipped (ambiguous) raws."""
    if len(norms) == 1:
        return {r: norms[0] for r in raws}, 0
    out: dict[str, str] = {}
    rule = NR.RULES.get(attribute)
    free_r, free_n = list(raws), list(norms)
    for r in list(free_r):
        match = next((n for n in free_n if NR._key(n) == NR._key(r)), None)
        if match is None and rule is not None:
            try:
                ro = rule(r)
            except (ValueError, ZeroDivisionError):
                ro = None
            match = next((n for n in free_n if ro is not None and n == ro), None)
        if match is None:  # acronym: HP -> Hewlett-Packard, HPE -> Hewlett-Packard Enterprise
            match = next((n for n in free_n if len(r) <= 5 and NR._key(r).replace(" ", "") == _initials(n)), None)
        if match is not None:
            out[r] = match
            free_r.remove(r)
            free_n.remove(match)
    if len(free_r) == 1 and len(free_n) == 1:
        out[free_r[0]] = free_n[0]
        free_r = []
    for r in list(free_r):
        best = max(free_n, key=lambda n: fuzz.ratio(NR._key(r), NR._key(n)), default=None)
        if best is not None and fuzz.ratio(NR._key(r), NR._key(best)) >= 80:
            out[r] = best
            free_r.remove(r)
    return out, len(free_r)


def main() -> None:
    dev = data.load_dev_ids("wdc-pave")
    ops = data.load_norm_meta()["operations"]
    ext = {r["id"]: r for r in data.load_split("train", "wdc-pave")}
    norm = {r["id"]: r for r in data.load_split("train", "wdc-pave-norm")}
    test_ids = {r["id"] for r in data.load_split("test", "wdc-pave")}
    votes: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    first: dict[tuple, int] = {}
    stats: dict[str, Counter] = defaultdict(Counter)
    contributing: set[str] = set()
    order = 0
    for rid in sorted(ext):
        if rid in dev:
            continue
        e, n = ext[rid], norm[rid]
        for attr in e["gold"]:
            key = f"{e['category']}/{attr}"
            if ops.get(key) not in ("name_expansion", "generalisation"):
                continue
            raws, norms = e["gold"][attr], n["gold"][attr]
            if not raws or not norms:
                continue
            pairs, ambiguous = align(raws, norms, attr)
            st = stats[key]
            st["offers"] += 1
            st["raw_values"] += len(raws)
            st["ambiguous_skipped"] += ambiguous
            st["aligned"] += len(pairs)
            if len(norms) > 1:
                st["multi_norm_offers"] += 1
            for r, nv in pairs.items():
                votes[key][r][nv] += 1
                first.setdefault((key, r, nv), order)
                order += 1
            if pairs:
                contributing.add(rid)
    assert not contributing & dev, "dev id contributed to the lookup"
    assert not contributing & test_ids, "test id contributed to the lookup"
    assert all(i.startswith("wdc-pave/train/") for i in contributing)

    tables: dict[str, dict] = {}
    for key, per_raw in votes.items():
        exact, ci_votes = {}, defaultdict(Counter)
        for raw, ctr in per_raw.items():
            exact[raw] = max(ctr, key=lambda nv: (ctr[nv], -first[(key, raw, nv)]))
            for nv, c in ctr.items():
                ci_votes[NR._key(raw)][nv] += c
        ci = {k: max(c, key=lambda nv: (c[nv], -min(first[(key, r, nv)] for r in per_raw if NR._key(r) == k and nv in per_raw[r])))
              for k, c in ci_votes.items()}
        conflicts = sum(1 for k, c in ci_votes.items() if len(c) > 1)
        stats[key]["distinct_raw_keys"] = len(exact)
        stats[key]["distinct_norm_values"] = len({v for v in exact.values()})
        stats[key]["conflicting_ci_keys"] = conflicts
        tables[key] = {"exact": dict(sorted(exact.items())), "ci": dict(sorted(ci.items()))}
    payload = {
        "normalizer_version": NR.NORMALIZER_VERSION,
        "source": "train_large minus dev (wdc-pave extraction gold aligned with wdc-pave-norm gold)",
        "n_contributing_offers": len(contributing),
        "dev_or_test_ids_contributing": 0,
        "stats": {k: dict(v) for k, v in sorted(stats.items())},
        "tables": tables,
    }
    path = NR.LOOKUP_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}: {len(tables)} tables, {sum(len(t['exact']) for t in tables.values())} exact keys, "
          f"{len(contributing)} contributing offers")
    for k, v in sorted(stats.items()):
        print(k, dict(v))


if __name__ == "__main__":
    main()
