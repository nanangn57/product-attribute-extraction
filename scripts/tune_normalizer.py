"""WDC plan step 2.3: tune the rule normaliser on DEV only and write results/metrics/wdc_normalizer_dev.md.

Usage: python scripts/tune_normalizer.py [--bert-dev results/logs/wdc_bert_dev_predictions.jsonl]
Inputs: data/normalizer/wdc-pave_lookup.json (train_large minus dev), dev gold raw values (wdc-pave) vs normalised gold
(wdc-pave-norm) and, when present, BERT's dev extraction predictions (end-to-end). Test data is never read.
The grid covers the decision-12 switches: paper-weight decimals, fuzzy on/off + threshold, lookup-before-rule for name
expansion. Selection = highest dev rule accuracy (gold raw values), ties -> BERT end-to-end dev F1, then the simpler setting
(fuzzy off, higher threshold, rule first). The chosen values must then be copied into src/normalize_rules.CONFIG.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, eval as ev  # noqa: E402
from src import normalize_rules as NR  # noqa: E402

GRID = {
    "paper_weight_decimals": (1, 2),
    "fuzzy": (False, True),
    "fuzzy_threshold": (80, 85, 90, 95),
    "lookup_before_rule_for_name_expansion": (False, True),
}


def configs():
    for dec, fz, th, lb in itertools.product(*GRID.values()):
        if not fz and th != 90:  # threshold is irrelevant without fuzzy
            continue
        yield {"paper_weight_decimals": dec, "fuzzy": fz, "fuzzy_threshold": th, "lookup_before_rule_for_name_expansion": lb}


def gold_pairs(part: str):
    """(record, attr, raw values, normalised gold values, operation) for every normalised attribute with a gold value."""
    ops = data.load_norm_meta()["operations"]
    ext = data.load_partition(part, "wdc-pave")
    norm = {r["id"]: r for r in data.load_partition(part, "wdc-pave-norm")}
    out = []
    for e in ext:
        for a, raws in e["gold"].items():
            key = f"{e['category']}/{a}"
            if ops.get(key) and raws and norm[e["id"]]["gold"][a]:
                out.append((e, a, raws, norm[e["id"]]["gold"][a], ops[key]))
    return out


def eval_gold(pairs, cfg: dict) -> dict:
    st: dict[str, Counter] = defaultdict(Counter)
    errs: dict[str, list] = defaultdict(list)
    for e, a, raws, golds, op in pairs:
        key = f"{e['category']}/{a}"
        for k, r in enumerate(raws):
            out, how = NR.normalize(e["category"], a, r, config=cfg)
            ok = out in golds
            covered = how in ("rule", "lookup_exact", "lookup_ci", "lookup_fuzzy")
            for scope in (op, key):
                c = st[scope]
                c["values"] += 1
                c["covered"] += covered
                c["correct"] += ok
                c["covered_correct"] += covered and ok
                if k == 0:  # pair level: the first raw value (what a one-value extractor outputs)
                    c["pairs"] += 1
                    c["pair_correct"] += ok
            if not ok:
                if not covered:
                    kind = "no_hit"
                elif how.startswith("lookup"):
                    kind = "wrong_class"
                elif op == "unit_conversion":
                    kind = "wrong_number_or_rounding"
                else:
                    kind = "format_mismatch"
                st[op][f"err_{kind}"] += 1
                if len(errs[f"{op}/{kind}"]) < 3:
                    errs[f"{op}/{kind}"].append((key, r, out, golds, how))
    return {"stats": st, "errors": errs}


def totals(res: dict) -> dict:
    ops = {k: v for k, v in res["stats"].items() if "/" not in k}
    n = sum(v["values"] for v in ops.values())
    return {"values": n, "accuracy": sum(v["correct"] for v in ops.values()) / max(1, n),
            "coverage": sum(v["covered"] for v in ops.values()) / max(1, n)}


def bert_end_to_end(bert_path: Path, cfg: dict | None) -> dict | None:
    if not bert_path.exists():
        return None
    rows = [json.loads(l) for l in bert_path.read_text().splitlines() if l.strip()]
    recs = data.load_partition("dev", "wdc-pave-norm")
    ops = data.load_norm_meta()["operations"]
    f37 = {k for k, v in ops.items() if v}
    preds = {}
    for r in rows:
        preds[r["id"]] = r["pred"] if cfg is None else {
            a: NR.normalize(r["category"], a, v, config=cfg)[0] for a, v in r["pred"].items()}
    out = {}
    for view, flt in (("norm70", None), ("norm37", f37)):
        out[view] = ev.score(recs, preds, "exact_cs", attributes_filter=flt)["overall"]["f1"]
    out["per_operation"] = {k: v["f1"] for k, v in ev.per_operation(recs, preds, ops, "exact_cs").items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bert-dev", type=Path, default=ROOT / "results" / "logs" / "wdc_bert_dev_predictions.jsonl")
    a = ap.parse_args()
    dev, train = gold_pairs("dev"), gold_pairs("train_minus_dev")
    lookup_meta = json.loads(NR.LOOKUP_PATH.read_text())
    assert lookup_meta["dev_or_test_ids_contributing"] == 0
    paper_weight_train = [p for p in train if p[1] == "Paper Weight"]
    rows = []
    for cfg in configs():
        res = eval_gold(dev, cfg)
        t = totals(res)
        tr = totals(eval_gold(paper_weight_train, cfg))
        e2e = bert_end_to_end(a.bert_dev, cfg)
        rows.append({"cfg": cfg, **t, "paper_weight_train_acc": tr["accuracy"],
                     "bert_norm37_f1": e2e["norm37"] if e2e else None})
    best = max(rows, key=lambda r: (round(r["accuracy"], 6), r["bert_norm37_f1"] or 0, not r["cfg"]["fuzzy"],
                                    r["cfg"]["fuzzy_threshold"], not r["cfg"]["lookup_before_rule_for_name_expansion"]))
    cfg = best["cfg"]
    res = eval_gold(dev, cfg)
    base = bert_end_to_end(a.bert_dev, None)
    e2e = bert_end_to_end(a.bert_dev, cfg)
    pw = {c["cfg"]["paper_weight_decimals"]: round(c["paper_weight_train_acc"], 3) for c in rows
          if not c["cfg"]["fuzzy"] and not c["cfg"]["lookup_before_rule_for_name_expansion"]}

    md = ["# WDC-PAVE rule normaliser: dev report (plan 2.3)", "",
          f"Normaliser `{NR.NORMALIZER_VERSION}`; lookups from train_large minus dev "
          f"({lookup_meta['n_contributing_offers']} contributing offers, 0 dev/test ids). Dev: {len(dev)} (offer, attribute) pairs "
          f"with a normalised gold value, {totals(res)['values']} raw gold values. No test data is touched.", "",
          "## Chosen switches (frozen in `src/normalize_rules.CONFIG`)", "", "```json", json.dumps(cfg, indent=1), "```", "",
          f"Dev rule accuracy {best['accuracy']:.4f}, coverage {best['coverage']:.4f}"
          + (f"; BERT end-to-end dev norm37 exact_cs F1 {best['bert_norm37_f1']:.4f}" if best["bert_norm37_f1"] is not None else "")
          + f". Paper-weight accuracy on train_minus_dev gold by decimals (format check): {pw}.", "",
          "## Coverage and accuracy per operation (dev gold raw values -> normalised gold, exact_cs)", "",
          "| operation | raw values | coverage (rule/lookup vs fallback) | rule accuracy | accuracy on covered | "
          "first-value pair accuracy | no hit | wrong class | wrong number/rounding | format mismatch |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for op in ("name_expansion", "generalisation", "unit_conversion", "string_wrangling"):
        c = res["stats"][op]
        n = max(1, c["values"])
        md.append(f"| {op} | {c['values']} | {c['covered'] / n:.3f} | {c['correct'] / n:.3f} | "
                  f"{c['covered_correct'] / max(1, c['covered']):.3f} | {c['pair_correct'] / max(1, c['pairs']):.3f} | "
                  f"{c['err_no_hit']} | {c['err_wrong_class']} | {c['err_wrong_number_or_rounding']} | {c['err_format_mismatch']} |")
    md += ["", "## Per attribute", "", "| attribute | raw values | coverage | rule accuracy |", "|---|---|---|---|"]
    for k, c in sorted((k, v) for k, v in res["stats"].items() if "/" in k):
        md.append(f"| {k} | {c['values']} | {c['covered'] / c['values']:.3f} | {c['correct'] / c['values']:.3f} |")
    md += ["", "## Error examples (value -> output, gold, how), 3 per operation and error kind", ""]
    for k, ex in sorted(res["errors"].items()):
        md.append(f"- **{k}**: " + "; ".join(f"`{key}` `{r}` -> `{o}` (gold {g}, {h})" for key, r, o, g, h in ex))
    if e2e:
        md += ["", "## End-to-end on BERT dev extraction predictions (exact_cs F1)", "",
               "| view | identity (no rules) | with rules |", "|---|---|---|",
               f"| norm70 | {base['norm70']:.4f} | {e2e['norm70']:.4f} |", f"| norm37 | {base['norm37']:.4f} | {e2e['norm37']:.4f} |", "",
               "| operation | identity F1 | with-rules F1 |", "|---|---|---|"]
        md += [f"| {k} | {base['per_operation'][k]:.4f} | {v:.4f} |" for k, v in e2e["per_operation"].items()]
    md += ["", "## Grid (dev)", "",
           "| paper_weight_decimals | fuzzy | threshold | lookup first (name exp.) | rule accuracy | coverage | BERT norm37 F1 |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["cfg"]
        md.append(f"| {c['paper_weight_decimals']} | {c['fuzzy']} | {c['fuzzy_threshold']} | "
                  f"{c['lookup_before_rule_for_name_expansion']} | {r['accuracy']:.4f} | {r['coverage']:.4f} | "
                  f"{'' if r['bert_norm37_f1'] is None else round(r['bert_norm37_f1'], 4)} |")
    out = ROOT / "results" / "metrics" / "wdc_normalizer_dev.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:30]))
    print("wrote", out.relative_to(ROOT), "chosen", cfg)


if __name__ == "__main__":
    main()
