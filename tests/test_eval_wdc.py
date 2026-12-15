import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.helpers import eval as ev  # noqa: E402


def official_bucket(target: list[str], pred):
    """Re-implementation of wdc-pave pieutils/evaluation.py (calculate_evaluation_metrics_multiple_attributes)."""
    tv = [v.strip() if v not in ["n/a", None] else None for v in target]
    pred = pred if pred not in ("n/a", "None") else None
    if tv[0] is None and pred is None:
        return "nn"
    if tv[0] is None:
        return "nv"
    if pred is None:
        return "vn"
    return "vc" if pred in tv else "vw"


CASES = [  # (gold values as in the files, prediction)
    (["n/a"], "n/a"), (["n/a"], "Black"), (["Black"], "n/a"), (["Black"], "Black"), (["Black"], "black"),
    (["Black"], "Blue"), (["Black", "Dark"], "Dark"), (["Black", "Dark"], "Grey"), (["n/a"], "None"),
    (["HP"], "None"), (["HP"], "HP"), (["Hewlett-Packard"], "HP"), ([" 8 MB "], "8 MB"), (["BRAND"], "Brand"),
    (["BRAND"], "BRAND"), (["x"], "x"), (["a b"], "a b"), (["10"], "10"), (["10.0"], "10"), (["n/a"], "n/a"),
]


def test_exact_cs_matches_official_buckets_on_20_cases():
    assert len(CASES) == 20
    for gold, pred in CASES:
        g = [] if gold == ["n/a"] else [v.strip() for v in gold]
        assert ev.classify(g, pred, "exact_cs") == official_bucket(gold, pred), (gold, pred)


def test_exact_cs_is_case_sensitive_exact_is_not():
    assert ev.values_match("TAZO", ["Tazo"], "exact") and not ev.values_match("TAZO", ["Tazo"], "exact_cs")
    assert ev.values_match("  a   b ", ["a b"], "exact_cs")


def _rec(i, cat, gold, **kw):
    return {"id": i, "category": cat, "gold": gold, **kw}


def test_attribute_filter_and_extractgpt_equals_schema_on_wdc():
    recs = [_rec("a", "C", {"X": ["1"], "Y": []}, absent_explicit=True), _rec("b", "C", {"X": [], "Y": ["2"]}, absent_explicit=True)]
    preds = {"a": {"X": "1", "Y": "hallucinated"}, "b": {"X": "n/a", "Y": "2"}}
    full = ev.score(recs, preds, "exact_cs")["overall"]
    assert (full["vc"], full["nv"], full["nn"]) == (2, 1, 1)
    assert ev.score(recs, preds, "exact_cs", "extractgpt")["overall"] == full  # absent attributes are explicit on WDC
    only_x = ev.score(recs, preds, "exact_cs", attributes_filter={"C/X"})["overall"]
    assert (only_x["vc"], only_x["nv"], only_x["nn"]) == (1, 0, 1)
    b = ev.bootstrap_f1(recs, preds, mode="exact_cs", n_resamples=50, attributes_filter={"C/X"})
    assert b["f1"] == only_x["f1"]
    # OA-Mine records (no absent_explicit) keep the old extractgpt behaviour
    oa = [_rec("a", "C", {"X": ["1"], "Y": []})]
    assert ev.score(oa, {"a": {"X": "1", "Y": "z"}}, "exact", "extractgpt")["overall"]["nv"] == 0


def test_per_operation_length_bucket_gold_location():
    recs = [
        _rec("a", "C", {"W": ["10"], "B": ["x"], "T": ["t"]}, gold_pid={"W": {"10": [0]}, "B": {"x": [1]}, "T": {"t": [0], "tt": [1]}}),
        _rec("b", "C", {"W": ["20"], "B": [], "T": []}, gold_pid={"W": {"20": [1]}}),
    ]
    preds = {"a": {"W": "10", "B": "no", "T": "t"}, "b": {"W": "99", "B": "n/a", "T": "n/a"}}
    ops = {"C/W": "unit_conversion", "C/B": "string_wrangling", "C/T": None}
    po = ev.per_operation(recs, preds, ops)
    assert set(po) == {"unit_conversion", "string_wrangling"} and po["unit_conversion"]["vc"] == 1 and po["unit_conversion"]["vw"] == 1
    lb = ev.length_bucket(recs, preds, {"a": 100, "b": 600}, [512])
    assert set(lb) == {"<=512", ">512"} and lb["<=512"]["n_products"] == 1 and lb[">512"]["vw"] == 1
    gl = ev.gold_location(recs, preds)
    assert gl["title_only"]["vc"] == 1 and gl["description_only"]["vw"] == 2 and gl["both"]["recall"] == 1.0
    assert json.dumps(gl)  # plain data
