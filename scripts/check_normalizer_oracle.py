"""WDC plan 1.11(c): our generic normaliser functions vs the authors' generic functions (test oracle only).

Usage: python scripts/check_normalizer_oracle.py
The authors' code (models/tools/wdc-pave, git-ignored clone at the pinned commit, blob 70bf2485...) is parsed with `ast` and
ONLY the generic functions are executed in an isolated namespace; their dictionaries / special cases are never used for
predictions. A disagreement is excused when the raw value hits one of the authors' special_cases / hard-coded branches
(value appears as a string literal in the function source). Writes results/metrics/wdc_normalizer_oracle.md.
"""
from __future__ import annotations

import ast
import fractions
import hashlib
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src import normalize_rules as NR  # noqa: E402

CLONE = ROOT / "models" / "tools" / "wdc-pave"
SRC = CLONE / "pieutils" / "normalization.py"
BLOB = "70bf248574fb1510b9c134da34b68ecb0d1befcd"
GENERIC = ("convert_to_cm", "convert_to_kg", "convert_to_grams", "convert_rotational_speed_to_numeric",
           "retail_upc_to_manufacturer_code", "extract_digit_from_pack_quantity", "delete_marks")
# attribute -> (authors' function, ours)
PAIRS = {
    "Width": ("convert_to_cm", NR.to_cm), "Length": ("convert_to_cm", NR.to_cm), "Depth": ("convert_to_cm", NR.to_cm),
    "Height": ("convert_to_cm", NR.to_cm), "Paper Weight": ("convert_to_kg", NR.to_kg),
    "Size/Weight": ("convert_to_grams", NR.to_grams),
    "Rotational Speed": ("convert_rotational_speed_to_numeric", NR.to_rpm),
    "Retail UPC": ("retail_upc_to_manufacturer_code", NR.upc_manufacturer_code),
    "Pack Quantity": ("extract_digit_from_pack_quantity", NR.first_int),
    "Part Number": ("delete_marks", NR.alnum), "Manufacturer Stock Number": ("delete_marks", NR.alnum),
    "Model Number": ("delete_marks", NR.alnum),
}


def load_oracle() -> dict:
    """Generic authors' functions compiled in an isolated namespace (None if the clone is missing / not pinned)."""
    if not SRC.exists():
        return {}
    blob = subprocess.run(["git", "hash-object", str(SRC)], capture_output=True, text=True, check=True).stdout.strip()
    if blob != BLOB:
        raise SystemExit(f"authors' normalization.py blob {blob} != pinned {BLOB}")
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    ns: dict = {"re": re, "fractions": fractions}
    srcs = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in GENERIC:
            srcs[node.name] = ast.get_source_segment(SRC.read_text(encoding="utf-8"), node)
            exec(compile(ast.Module([node], []), str(SRC), "exec"), ns)  # noqa: S102 - generic pure functions only
    ns["__sources__"] = srcs
    return ns


def _as_str(x) -> str | None:
    if isinstance(x, list):
        x = x[0] if x else None
    return None if x is None else str(x)


def compare() -> tuple[list[dict], dict]:
    ns = load_oracle()
    if not ns:
        raise SystemExit("authors' clone missing: models/tools/wdc-pave")
    rows, dis = [], defaultdict(list)
    stat: dict[str, Counter] = defaultdict(Counter)
    for rec in data.load_split("train", "wdc-pave"):
        for attr, vals in rec["gold"].items():
            if attr not in PAIRS:
                continue
            fname, ours = PAIRS[attr]
            for v in vals:
                try:
                    theirs = _as_str(ns[fname](v))
                except Exception:  # noqa: BLE001
                    theirs = None
                try:
                    mine = ours(v)
                except Exception:  # noqa: BLE001
                    mine = None
                key = f"{rec['category']}/{attr}"
                stat[key]["n"] += 1
                if theirs == mine:
                    stat[key]["agree"] += 1
                else:
                    excused = f'"{v}"' in ns["__sources__"][fname] or f"'{v}'" in ns["__sources__"][fname]
                    stat[key]["special_case" if excused else "disagree"] += 1
                    if not excused and len(dis[key]) < 4:
                        dis[key].append((v, theirs, mine))
    for k, c in sorted(stat.items()):
        rows.append({"attribute": k, "values": c["n"], "agree": c["agree"], "special_case_excused": c["special_case"],
                     "disagree": c["disagree"], "agreement": f"{c['agree'] / c['n']:.3f}"})
    return rows, dis


def main() -> None:
    rows, dis = compare()
    tot = sum(r["values"] for r in rows)
    agree = sum(r["agree"] + r["special_case_excused"] for r in rows)
    sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
    md = ["# Normaliser vs authors' generic functions (oracle check; train_large raw values)", "",
          f"Authors' `pieutils/normalization.py` blob `{BLOB}` (sha256 {sha[:12]}...); only generic functions executed.", "",
          "| attribute | values | agree | special-case excused | disagree | agreement |", "|---|---|---|---|---|---|"]
    md += [f"| {r['attribute']} | {r['values']} | {r['agree']} | {r['special_case_excused']} | {r['disagree']} | {r['agreement']} |"
           for r in rows]
    md += ["", f"Overall agreement incl. excused special cases: {agree}/{tot} = {agree / tot:.4f}", "",
           "Disagreements (value, authors, ours), up to 4 per attribute:", ""]
    for k, ex in dis.items():
        md.append(f"- **{k}**: " + "; ".join(f"`{v}` -> authors `{t}` / ours `{m}`" for v, t, m in ex))
    out = ROOT / "results" / "metrics" / "wdc_normalizer_oracle.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
