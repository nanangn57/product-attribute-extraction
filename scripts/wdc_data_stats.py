"""WDC-PAVE steps 0.2-0.5: integrity checks, gold-in-text audit, token-length profile, normalisation profile.

Usage: python scripts/wdc_data_stats.py      (also reachable as `python scripts/data_stats.py --dataset wdc-pave`)
Writes results/metrics/wdc_data_stats.{md,json}. Data description only: nothing here tunes on test.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, prompts_wdc as PW, spans  # noqa: E402
from src.methods import bert_tagger as BT  # noqa: E402

OUT = ROOT / "results" / "metrics"
BERT_DIR, QWEN_DIR = ROOT / "models" / "bert-base-uncased", ROOT / "models" / "Qwen3-0.6B"
SPLITS_RAW = ("train", "train_large", "test")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(math.ceil(q * len(xs))) - 1)] if xs else float("nan")


def dist(xs) -> dict:
    return {"n": len(xs), "p50": pct(xs, 0.5), "p95": pct(xs, 0.95), "max": max(xs) if xs else None}


def table(rows: list[dict]) -> str:
    if not rows:
        return "(none)"
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r[c]).replace("|", "\\|") for c in cols) + " |")
    return "\n".join(out)


def keysets(rec: dict) -> dict[str, set[str]]:
    return {a: set(v) for a, v in rec["target_scores"].items()}


def values_of(rec: dict, attr: str) -> set[str]:
    return {k.strip() for k in rec["target_scores"].get(attr, {}) if k.strip().lower() != "n/a"}


# ------------------------------------------------------------------------------------------- 0.2
def integrity() -> tuple[list[dict], dict]:
    raw = {(f, s): data.load_wdc_raw(f, s) for f in ("ext", "norm", "norm37") for s in SPLITS_RAW}
    rows, facts = [], {}
    for s in SPLITS_RAW:
        ids = {f: [r["id"] for r in raw[f, s]] for f in ("ext", "norm", "norm37")}
        rows.append({
            "split": s, "ext": len(ids["ext"]), "norm": len(ids["norm"]), "norm37": len(ids["norm37"]),
            "ids_unique": len(set(ids["ext"])) == len(ids["ext"]),
            "id_sets_equal(ext,norm,norm37)": set(ids["ext"]) == set(ids["norm"]) == set(ids["norm37"]),
            "same_order": ids["ext"] == ids["norm"] == ids["norm37"],
        })
    ext_ids = {s: {r["id"] for r in raw["ext", s]} for s in SPLITS_RAW}
    cl = {s: {r["cluster_id"] for r in raw["ext", s]} for s in SPLITS_RAW}
    facts["train_subset_of_train_large"] = ext_ids["train"] <= ext_ids["train_large"]
    facts["train_large_cap_test"] = len(ext_ids["train_large"] & ext_ids["test"])
    facts["train_cap_test"] = len(ext_ids["train"] & ext_ids["test"])
    facts["shared_cluster_ids_train_large_test"] = len(cl["train_large"] & cl["test"])
    facts["shared_cluster_ids_train_test"] = len(cl["train"] & cl["test"])
    facts["distinct_cluster_ids"] = {s: len(cl[s]) for s in SPLITS_RAW}
    # value agreement: norm(70) vs norm37 on the 37 attrs; norm(70) vs ext on the other 33; key subset checks
    mism37, mism33, subset_bad, key37_bad = [], [], 0, 0
    n37 = n33 = 0
    for s in SPLITS_RAW:
        by = {f: {r["id"]: r for r in raw[f, s]} for f in ("ext", "norm", "norm37")}
        for i, rn in by["norm"].items():
            re_, r37 = by["ext"][i], by["norm37"][i]
            if not set(r37["target_scores"]) <= set(rn["target_scores"]):
                key37_bad += 1
            if set(rn["target_scores"]) != set(re_["target_scores"]):
                subset_bad += 1
            for a in rn["target_scores"]:
                if a in r37["target_scores"]:
                    n37 += 1
                    if values_of(rn, a) != values_of(r37, a):
                        mism37.append((s, i, a, sorted(values_of(rn, a)), sorted(values_of(r37, a))))
                else:
                    n33 += 1
                    if values_of(rn, a) != values_of(re_, a):
                        mism33.append((s, i, a, sorted(values_of(rn, a)), sorted(values_of(re_, a))))
    facts |= {"norm_vs_norm37_pairs": n37, "norm_vs_norm37_mismatches": len(mism37), "norm_vs_ext_nonnormalised_pairs": n33,
              "norm_vs_ext_nonnormalised_mismatches": len(mism33), "records_norm_keys_ne_ext_keys": subset_bad,
              "records_norm37_keys_not_subset_of_norm": key37_bad,
              "mismatch_examples_norm37": mism37[:8], "mismatch_examples_nonnormalised": mism33[:8]}
    # attribute counts / n/a / variants (train_large + test, ext)
    allrec = raw["ext", "train_large"] + raw["ext", "test"]
    cats = defaultdict(set)
    for r in allrec:
        cats[r["category"]] |= set(r["target_scores"])
    n37k = defaultdict(set)
    for r in raw["norm37", "train_large"] + raw["norm37", "test"]:
        n37k[r["category"]] |= set(r["target_scores"])
    facts["attributes_per_category"] = {c: {"all": len(cats[c]), "normalised": len(n37k[c])} for c in sorted(cats)}
    facts["attributes_total"] = {"all": sum(len(v) for v in cats.values()), "normalised": sum(len(v) for v in n37k.values())}
    tot = na = 0
    variants = Counter()
    for r in allrec:
        for a, v in r["target_scores"].items():
            tot += 1
            if set(v) == {"n/a"}:
                na += 1
            else:
                variants[len(v)] += 1
    facts["na_share_attribute_slots"] = na / tot
    facts["variants_per_value_attribute"] = dict(sorted(variants.items()))
    return rows, facts


# ------------------------------------------------------------------------------------------- 0.3
def gold_in_text() -> list[dict]:
    recs = data.load_split("train", "wdc-pave") + data.load_split("test", "wdc-pave")
    c = Counter()
    for r in recs:
        for attr, variants in r["gold_pid"].items():
            title_reach = any(0 in p for p in variants.values())
            desc_only = (not title_reach) and any(1 in p for p in variants.values())
            c["attrs"] += 1
            c["title_reachable"] += title_reach
            c["desc_only"] += desc_only
            for v, pids in variants.items():
                c["variants"] += 1
                hit_t, hit_d = v in r["title"], v in r["description"]
                ci_t, ci_d = v.casefold() in r["title"].casefold(), v.casefold() in r["description"].casefold()
                for p in pids or [None]:
                    key = {0: "pid0_title", 1: "pid1_desc"}.get(p, "pid_none")
                    c[f"{key}_n"] += 1
                    c[f"{key}_verbatim"] += hit_t if p == 0 else hit_d if p == 1 else (hit_t or hit_d)
                    c[f"{key}_casefold"] += ci_t if p == 0 else ci_d if p == 1 else (ci_t or ci_d)
                c["any_verbatim"] += hit_t or hit_d
                c["any_casefold"] += ci_t or ci_d
    f = lambda a, b: f"{c[a] / c[b]:.4f}" if c[b] else "n/a"  # noqa: E731
    return [
        {"measure": "gold (offer, attribute) pairs / variants", "value": f"{c['attrs']} / {c['variants']}"},
        {"measure": "variant verbatim in title (pid 0)", "value": f"{f('pid0_title_verbatim', 'pid0_title_n')} (casefold {f('pid0_title_casefold', 'pid0_title_n')}, n={c['pid0_title_n']})"},
        {"measure": "variant verbatim in description (pid 1)", "value": f"{f('pid1_desc_verbatim', 'pid1_desc_n')} (casefold {f('pid1_desc_casefold', 'pid1_desc_n')}, n={c['pid1_desc_n']})"},
        {"measure": "variant verbatim in title or description (any)", "value": f"{f('any_verbatim', 'variants')} (casefold {f('any_casefold', 'variants')})"},
        {"measure": "title-reachable attributes (some variant has pid 0)", "value": f"{f('title_reachable', 'attrs')} ({c['title_reachable']})"},
        {"measure": "description-only attributes", "value": f"{f('desc_only', 'attrs')} ({c['desc_only']})"},
    ]


# ------------------------------------------------------------------------------------------- 0.4
def token_profile() -> tuple[list[dict], dict]:
    from transformers import AutoTokenizer

    qtok = AutoTokenizer.from_pretrained(QWEN_DIR)
    btok = AutoTokenizer.from_pretrained(BERT_DIR)
    schema = data.load_schema("wdc-pave")
    fewshot = {ds: data.load_fewshot(ds) for ds in ("wdc-pave", "wdc-pave-norm")}
    recs = {ds: data.load_split("train", ds) + data.load_split("test", ds) for ds in ("wdc-pave", "wdc-pave-norm")}
    qn = lambda s: len(qtok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
    ext = recs["wdc-pave"]
    n_tok = {"title": [], "description": [], "text": []}
    q_tok = {"title": [], "description": [], "text": []}
    for r in ext:
        for k, s in (("title", r["title"]), ("description", r["description"]), ("text", r["text"])):
            q_tok[k].append(qn(s))
            n_tok[k].append(len(btok(s, add_special_tokens=False)["input_ids"]))
    rows = []
    for k in ("title", "description", "text"):
        rows.append({"input": k, "tokenizer": "Qwen3-0.6B", **dist(q_tok[k])})
        rows.append({"input": k, "tokenizer": "bert-base-uncased", **dist(n_tok[k])})
    # BERT sequence incl. attribute query, one per (offer, attribute), as built by the v2 encoder
    seq_len, offers_over, seqs_over = [], set(), 0
    n_seq = 0
    for r in ext:
        mw = BT.model_words(r)[0]
        for attr in schema[r["category"]]:
            enc = btok(BT.query_text(attr), mw, is_split_into_words=True, truncation=False)
            n = len(enc["input_ids"])
            seq_len.append(n)
            n_seq += 1
            if n > 512:
                seqs_over += 1
                offers_over.add(r["id"])
    facts = {
        "bert_seq_len": dist(seq_len), "bert_sequences": n_seq, "bert_sequences_gt512": seqs_over,
        "bert_offers_gt512": len(offers_over), "offers": len(ext),
        "qwen_inputs_gt2048": sum(n > 2048 for n in q_tok["text"]),
        "qwen_text_gt512": sum(n > 512 for n in q_tok["text"]),
        "bert_text_gt512": sum(n > 512 for n in n_tok["text"]),
    }
    # full prompts
    prompt_rows, max_prompt = [], 0
    for ds in ("wdc-pave", "wdc-pave-norm"):
        norm = ds == "wdc-pave-norm"
        for variant in ("zeroshot", "fewshot"):
            per_cat: dict[str, int] = defaultdict(int)
            for r in recs[ds]:
                ex = fewshot[ds][r["category"]] if variant == "fewshot" else None
                p = PW.build_prompt(r["category"], schema[r["category"]], r["title"], r["description"], ex, norm)
                per_cat[r["category"]] = max(per_cat[r["category"]], qn(p))
            max_prompt = max(max_prompt, *per_cat.values())
            prompt_rows.append({"contract": "v2-wdc-norm" if norm else "v2-wdc", "variant": variant,
                                **{c.split()[0]: v for c, v in sorted(per_cat.items())}, "max": max(per_cat.values())})
    # gold JSON lengths and LoRA example lengths
    gold_max, ex_len = {}, {}
    for ds in ("wdc-pave", "wdc-pave-norm"):
        norm = ds == "wdc-pave-norm"
        gm, em = 0, 0
        for r in recs[ds]:
            attrs = schema[r["category"]]
            tgt = PW.sft_target({a: (v[0] if v else "n/a") for a, v in r["gold"].items()}, attrs)
            tn = qn(tgt)
            gm = max(gm, tn)
            if r["split"] == "train":
                em = max(em, qn(PW.build_prompt(r["category"], attrs, r["title"], r["description"], None, norm)) + tn)
        gold_max[ds], ex_len[ds] = gm, em
    max_tokens = max(320, -(-int(math.ceil(1.5 * max(gold_max.values()))) // 64) * 64)
    max_len = -(-max(ex_len.values()) // 64) * 64
    n_ctx = PW.smallest_n_ctx(max_prompt, max_tokens)
    facts |= {"max_prompt_tokens": max_prompt, "max_gold_json_tokens": gold_max, "max_lora_example_tokens": ex_len,
              "N_CTX_V2": n_ctx, "MAX_TOKENS_V2": max_tokens, "MAX_LEN_V2": max_len,
              "constants_in_prompts_wdc": {"N_CTX_V2": PW.N_CTX_V2, "MAX_TOKENS_V2": PW.MAX_TOKENS_V2, "MAX_LEN_V2": PW.MAX_LEN_V2}}
    facts["frozen_matches"] = (n_ctx, max_tokens, max_len) == (PW.N_CTX_V2, PW.MAX_TOKENS_V2, PW.MAX_LEN_V2)
    return rows + [{"input": "BERT seq incl. query+marker", "tokenizer": "bert-base-uncased", **dist(seq_len)}], \
        {"facts": facts, "prompt_rows": prompt_rows}


# ------------------------------------------------------------------------------------------- 0.5
def norm_profile() -> list[dict]:
    schema = data.load_norm_meta()["operations"]
    ext = {r["id"]: r for r in data.load_split("test", "wdc-pave")}
    norm = data.load_split("test", "wdc-pave-norm")
    train_norm = {r["id"]: r for r in data.load_split("train", "wdc-pave-norm")}
    train_ext = {r["id"]: r for r in data.load_split("train", "wdc-pave")}
    stat: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list] = defaultdict(list)
    for r in norm:
        e = ext[r["id"]]
        for a, nv in r["gold"].items():
            key = f"{r['category']}/{a}"
            if schema.get(key) is None or not nv:
                continue
            c = stat[key]
            c["pairs"] += 1
            c["substring_cs"] += any(v in r["text"] for v in nv)
            c["substring_cf"] += any(v.casefold() in r["text"].casefold() for v in nv)
            c["identity"] += bool(set(nv) & set(e["gold"][a]))
    for i, r in train_norm.items():
        for a, nv in r["gold"].items():
            key = f"{r['category']}/{a}"
            if schema.get(key) and nv and len(examples[key]) < 2:
                examples[key].append(f"{train_ext[i]['gold'][a][:2]} -> {nv[:2]}")
    rows = []
    for key, op in schema.items():
        if op is None:
            continue
        c = stat[key]
        n = c["pairs"] or 1
        rows.append({"operation": op, "attribute": key, "test_pairs": c["pairs"],
                     "verbatim_substring_cs": f"{c['substring_cs'] / n:.2f}", "casefold": f"{c['substring_cf'] / n:.2f}",
                     "identity(raw==norm, cs)": f"{c['identity'] / n:.2f}", "examples(train)": "; ".join(examples[key])})
    rows.sort(key=lambda r: (r["operation"], r["attribute"]))
    by_op: dict[str, Counter] = defaultdict(Counter)
    for key, op in schema.items():
        if op:
            c = stat[key]
            by_op[op].update({"pairs": c["pairs"], "identity": c["identity"], "substring_cs": c["substring_cs"]})
    for op, c in sorted(by_op.items()):
        rows.append({"operation": op, "attribute": "ALL", "test_pairs": c["pairs"],
                     "verbatim_substring_cs": f"{c['substring_cs'] / c['pairs']:.2f}", "casefold": "",
                     "identity(raw==norm, cs)": f"{c['identity'] / c['pairs']:.2f}", "examples(train)": ""})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    int_rows, facts = integrity()
    audit = gold_in_text()
    tok_rows, tok = token_profile()
    nprof = norm_profile()
    src = json.loads((data.WDC_RAW_DIR / "SOURCE.json").read_text())
    md = ["# WDC-PAVE data stats (plan steps 0.2-0.5)", "",
          f"Source: `{src['repo']}` commit `{src['commit']}` (no LICENSE file; raw files are git-ignored).", "",
          "## 0.2 Integrity", "", table(int_rows), "",
          "```json", json.dumps(facts, indent=1, ensure_ascii=False), "```", "",
          "## 0.3 Gold-in-text audit (train_large + test, extraction gold)", "", table(audit), "",
          "## 0.4 Token-length profile (no truncation anywhere)", "",
          "Offers = train_large (1,066) + test (354). `text` = title + newline + description. BERT sequence = "
          "`[CLS] attribute [SEP] title | description [SEP]` per (offer, schema attribute).", "", table(tok_rows), "",
          "```json", json.dumps(tok["facts"], indent=1), "```", "",
          "Full-prompt lengths (Qwen3 tokens, max over train_large + test offers, per category):", "",
          table(tok["prompt_rows"]), "",
          "## 0.5 Normalisation profile (test pairs; examples from train)", "", table(nprof), ""]
    (OUT / "wdc_data_stats.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "wdc_data_stats.json").write_text(json.dumps(
        {"integrity": facts, "token_profile": tok["facts"], "dist": tok_rows}, indent=1, ensure_ascii=False, default=str) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
