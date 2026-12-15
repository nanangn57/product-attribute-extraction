import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.helpers import data, eval as ev, timing  # noqa: E402


def rec(i, cat, gold):
    return {"id": f"r{i}", "category": cat, "gold": gold}


def test_classify_buckets():
    assert ev.classify([], "n/a") == "nn"
    assert ev.classify([], None) == "nn"
    assert ev.classify([], "red") == "nv"
    assert ev.classify(["red"], "n/a") == "vn"
    assert ev.classify(["red"], "None") == "vn"
    assert ev.classify(["red", "crimson"], "Crimson") == "vc"
    assert ev.classify(["red"], "blue") == "vw"


def test_exact_vs_fuzzy():
    assert not ev.values_match("Slip-On Loafer", ["slip on loafer"], "exact")
    assert ev.values_match("Slip-On Loafer", ["slip on loafer"], "fuzzy")
    assert ev.values_match("  RED  ", ["red"], "exact")
    assert not ev.values_match("blue", ["red"], "fuzzy")


def test_micro_counts_and_prf():
    recs = [
        rec(1, "A", {"x": ["a"], "y": ["b"], "z": []}),
        rec(2, "B", {"x": ["c"], "y": [], "z": []}),
    ]
    preds = {"r1": {"x": "a", "y": "wrong", "z": "hallucinated"}, "r2": {"x": "n/a"}}
    s = ev.score(recs, preds)
    o = s["overall"]
    assert (o["vc"], o["vw"], o["vn"], o["nv"], o["nn"]) == (1, 1, 1, 1, 2)
    assert o["precision"] == pytest.approx(1 / 3)
    assert o["recall"] == pytest.approx(1 / 3)
    assert s["per_category"]["A"]["vc"] == 1 and s["per_category"]["B"]["vn"] == 1
    s2 = ev.score(recs, preds, protocol="extractgpt")
    assert s2["overall"]["nv"] == 0 and s2["overall"]["nn"] == 0


def test_all_na_has_zero_precision_and_recall():
    recs = [rec(1, "A", {"x": ["a"]})]
    o = ev.score(recs, {})["overall"]
    assert o["precision"] == 0.0 and o["recall"] == 0.0 and o["f1"] == 0.0 and o["vn"] == 1


def test_gold_values_are_stripped_by_loader():
    assert data.raw_gold({"target_scores": {"a": {" x ": 1}, "b": {"n/a": 1}}}) == {"a": ["x"]}


@pytest.fixture(scope="module")
def test_records():
    return data.load_split("test")


def test_real_test_counts(test_records):
    assert len(test_records) == 491
    assert data.gold_pairs(test_records) == 2451
    assert len({r["category"] for r in test_records}) == 10
    assert sum(len(a) for a in data.load_schema().values()) == 115


@pytest.mark.parametrize("mode", ["exact", "fuzzy"])
@pytest.mark.parametrize("protocol", ["schema", "extractgpt"])
def test_oracle_is_perfect_on_real_test(test_records, mode, protocol):
    s = ev.score(test_records, ev.gold_as_preds(test_records), mode, protocol)
    assert s["overall"]["f1"] == 1.0
    assert s["overall"]["vc"] == 2451 and s["overall"]["vw"] == s["overall"]["nv"] == s["overall"]["vn"] == 0
    assert s["macro_category_f1"] == 1.0


def test_all_na_and_random_substring_on_real_test(test_records):
    s = ev.score(test_records, {})
    assert s["overall"]["recall"] == 0.0 and s["overall"]["vn"] == 2451
    rng = random.Random(0)
    preds = {}
    for r in test_records:
        words = r["title"].split()
        preds[r["id"]] = {a: " ".join(words[(k := rng.randrange(len(words))) : k + 1]) for a in r["gold"]}
    assert ev.score(test_records, preds)["overall"]["f1"] < 0.3


def test_timing_dummy_function():
    calls = []

    def fn(x):
        calls.append(x)
        return x * 2

    row, outs = timing.benchmark(fn, range(30), method="dummy", warmup=10)
    assert len(calls) == 30 and row["n_products"] == 20 and len(outs) == 20
    assert set(timing.EFFICIENCY_COLUMNS) <= set(row)
    assert row["latency_p50_ms"] <= row["latency_p95_ms"]
    assert row["peak_rss_mb"] > 0 and row["hours_per_1M"] > 0
    row_b, _ = timing.benchmark(lambda xs: xs, range(40), warmup=8, batch_size=8)
    assert row_b["n_products"] == 32


# ---------------------------------------------------------------- bootstrap CIs (Wave 2)
def _degrade(records, every=3):
    """Oracle predictions with every `every`-th product set to all-n/a."""
    preds = ev.gold_as_preds(records)
    for r in records[::every]:
        preds[r["id"]] = {}
    return preds


def test_bootstrap_oracle_ci_is_degenerate(test_records):
    for mode in ("exact", "fuzzy"):
        b = ev.bootstrap_f1(test_records, ev.gold_as_preds(test_records), mode=mode, n_resamples=200)
        assert b["f1"] == b["f1_ci_low"] == b["f1_ci_high"] == 1.0 and b["n_products"] == 491


def test_bootstrap_ci_brackets_point_estimate_and_is_seeded(test_records):
    preds = _degrade(test_records)
    b = ev.bootstrap_f1(test_records, preds)
    assert b["n_resamples"] == 1000 and b["seed"] == 42
    assert b["f1"] == pytest.approx(ev.score(test_records, preds)["overall"]["f1"])
    assert b["f1_ci_low"] < b["f1"] < b["f1_ci_high"] and b["f1_ci_high"] - b["f1_ci_low"] < 0.2
    assert ev.bootstrap_f1(test_records, preds) == b  # deterministic with seed 42


def test_paired_bootstrap_difference(test_records):
    oracle, worse = ev.gold_as_preds(test_records), _degrade(test_records)
    same = ev.bootstrap_f1(test_records, worse, worse, n_resamples=200)
    assert same["diff"] == same["diff_ci_low"] == same["diff_ci_high"] == 0.0 and same["p_value"] == 1.0
    d = ev.bootstrap_f1(test_records, oracle, worse, mode="fuzzy", protocol="extractgpt", n_resamples=500)
    assert d["diff"] == pytest.approx(1.0 - d["f1_b"]) and 0 < d["diff_ci_low"] <= d["diff"] <= d["diff_ci_high"]
    assert d["p_value"] < 0.01
    r = ev.bootstrap_f1(test_records, worse, oracle, n_resamples=500)
    assert r["diff_ci_high"] < 0


def test_record_counts_match_score(test_records):
    preds = _degrade(test_records, every=2)
    for protocol in ("schema", "extractgpt"):
        c = ev.record_counts(test_records, preds, "fuzzy", protocol).sum(axis=0)
        o = ev.score(test_records, preds, "fuzzy", protocol)["overall"]
        assert tuple(c) == (o["vc"], o["vw"], o["vn"], o["nv"])
