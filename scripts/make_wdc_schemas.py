"""WDC plan step 1.2: write data/schemas/wdc-pave.json and data/schemas/wdc-pave-norm.json.

Usage: python scripts/make_wdc_schemas.py [--classes]

Attribute order per category = project page Table 3 (https://webdatacommons.org/structureddata/wdc-pave/, read
2026-11-09). The operation of each of the 37 normalised attributes comes from the project page Table 4 (plus
Interface, seen in the data); the 37 are cross-checked against the keys of wdc_normalized (norm37).
`--classes` (run after scripts/make_dev_split.py --dataset wdc-pave) adds, for every generalisation attribute,
the closed class list = distinct normalised gold values of train_large MINUS dev (never dev / test).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402

NAME, GEN, UNIT, STR = "name_expansion", "generalisation", "unit_conversion", "string_wrangling"
OPERATIONS_LIST = (NAME, GEN, UNIT, STR)

TABLE3 = {
    "Computers And Accessories": [
        "Manufacturer", "Generation", "Part Number", "Capacity", "Product Type", "Interface", "Cache", "Ports",
        "Processor Core", "Processor Type", "Processor Quantity", "Bus Speed", "Thermal Design Power",
        "Clock Speed", "Rotational Speed"],
    "Home And Garden": [
        "Manufacturer", "Product Type", "Width", "Length", "Depth", "Gauge", "Material", "Stainless Steel Series",
        "Cooling", "Splash", "Shape", "Height", "Color", "Retail UPC", "Manufacturer Stock Number", "Heat",
        "Shelves", "Base", "Voltage", "Capacity"],
    "Office Products": [
        "Product Type", "Brand", "Color(s)", "Retail UPC", "Manufacturer Stock Number", "Pack Quantity", "Material",
        "Width", "Height", "Mounting", "Length", "Binding", "Closure", "Depth", "Paper Weight",
        "Sheet Perforation", "Capacity", "Page Yield"],
    "Grocery And Gourmet Food": [
        "Brand", "Product Type", "Packing Type", "Flavor", "Size/Weight", "Pack Quantity",
        "Manufacturer Stock Number", "Retail UPC"],
    "Jewelry": [
        "Product Type", "Gender", "Stones Type", "Stone Shape", "Stones Setting", "Metal Type",
        "Stones Total Weight", "Brand", "Model Number"],
}

OPERATIONS = {
    "Computers And Accessories": {
        "Manufacturer": NAME, "Generation": NAME, "Capacity": NAME, "Cache": NAME,
        "Product Type": GEN, "Interface": GEN, "Processor Type": GEN,
        "Rotational Speed": UNIT,
        "Part Number": STR, "Ports": STR, "Processor Core": STR},
    "Home And Garden": {
        "Product Type": GEN, "Color": GEN,
        "Width": UNIT, "Length": UNIT, "Depth": UNIT, "Height": UNIT,
        "Retail UPC": STR, "Manufacturer Stock Number": STR},
    "Office Products": {
        "Product Type": GEN, "Color(s)": GEN,
        "Width": UNIT, "Height": UNIT, "Length": UNIT, "Depth": UNIT, "Paper Weight": UNIT,
        "Retail UPC": STR, "Manufacturer Stock Number": STR, "Pack Quantity": STR},
    "Grocery And Gourmet Food": {
        "Product Type": GEN, "Size/Weight": UNIT,
        "Brand": STR, "Pack Quantity": STR, "Retail UPC": STR},
    "Jewelry": {"Product Type": GEN, "Brand": STR, "Model Number": STR},
}


def operation_map() -> dict[str, str | None]:
    return {f"{c}/{a}": OPERATIONS[c].get(a) for c in TABLE3 for a in TABLE3[c]}


def check_against_norm37() -> None:
    keys: dict[str, set[str]] = {c: set() for c in TABLE3}
    for sp in ("train", "train_large", "test"):
        for r in data.load_wdc_raw("norm37", sp):
            keys[r["category"]] |= set(r["target_scores"])
    for c in TABLE3:
        if keys[c] != set(OPERATIONS[c]):
            raise SystemExit(f"{c}: norm37 keys differ from the operation table: {keys[c] ^ set(OPERATIONS[c])}")
    assert sum(len(v) for v in OPERATIONS.values()) == 37


def _write(dataset: str, classes: dict | None) -> Path:
    payload: dict = {dataset: TABLE3}
    if dataset == "wdc-pave-norm":
        payload["operations"] = operation_map()
        if classes is not None:
            payload["classes"] = classes
    path = data.DATA_DIR / "schemas" / f"{dataset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", action="store_true", help="add closed class lists (needs the dev split)")
    args = ap.parse_args()
    check_against_norm37()
    classes = None
    if args.classes:
        dev = data.load_dev_ids("wdc-pave-norm")
        ops = operation_map()
        found: dict[str, set[str]] = {k: set() for k, op in ops.items() if op == GEN}
        for rec in data.load_split("train", "wdc-pave-norm"):
            if rec["id"] in dev:
                continue
            for attr, vals in rec["gold"].items():
                key = f"{rec['category']}/{attr}"
                if key in found:
                    found[key].update(vals)
        classes = {k: sorted(v) for k, v in found.items()}
    for ds in ("wdc-pave", "wdc-pave-norm"):
        data._load_schema_cached.cache_clear()
        print("wrote", _write(ds, classes).relative_to(ROOT))
    if classes is not None:
        print({k: len(v) for k, v in classes.items()})


if __name__ == "__main__":
    main()
