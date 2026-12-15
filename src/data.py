"""Data loading for the ExtractGPT OA-Mine subset (plan steps 1.1-1.4).

Raw format (verified 2026-11-08 on the pinned commit, see results/metrics/data_stats.md):
    {"input": "<title>", "category": "<category>", "target_scores": {"<attr>": {"<value>": 1}}}

Findings that shape this module:
- Absent attributes are encoded by a *missing key*; the literal "n/a" never occurs in OA-Mine.
  We still map a literal "n/a" to "absent" so the loader is safe for other ExtractGPT subsets.
- Every gold attribute has exactly one value in OA-Mine, but the inner dict can hold several
  acceptable values, so gold values are kept as a list (any match counts).
- 19 gold values (train 10, train_0.2 3, test 6) carry leading/trailing whitespace; we strip
  them (ExtractGPT's evaluation also strips gold values).

Normalised record:
    {"id", "dataset", "split", "category", "title", "gold": {attr: [values] | []}}
where `gold` holds *every* attribute in the category schema ([] = absent / "n/a").
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATASET = "oa-mine"
RAW_DIR = DATA_DIR / "raw" / DATASET
SCHEMA_PATH = DATA_DIR / "schemas" / f"{DATASET}.json"
FEWSHOT_PATH = DATA_DIR / "fewshot" / f"{DATASET}.json"
SPLITS = ("train", "train_0.2", "test")
NA = "n/a"

# ---------------------------------------------------------------- WDC-PAVE registry (WDC plan step 1.1)
# "wdc-pave" = extraction target (data/raw/wdc-pave/ext), "wdc-pave-norm" = normalised target (.../norm).
# Both share offers, ids, the dev split and the few-shot ids. Raw file "train_large" is the training pool,
# so the logical split "train" maps to it; "train_small" is the paper's 211-offer train (integrity checks only).
WDC_DATASETS = {"wdc-pave": "ext", "wdc-pave-norm": "norm"}
WDC_RAW_DIR = DATA_DIR / "raw" / "wdc-pave"
WDC_SPLIT_FILES = {"train": "train_large", "train_small": "train", "test": "test"}
WDC_SPLITS = tuple(WDC_SPLIT_FILES)
WDC_ID_PREFIX = "wdc-pave"  # record ids are shared by both targets


def is_wdc(dataset: str) -> bool:
    return dataset in WDC_DATASETS


def base_dataset(dataset: str) -> str:
    """Dataset whose dev split / ids are shared (both WDC targets use wdc-pave's)."""
    return WDC_ID_PREFIX if is_wdc(dataset) else dataset


def splits_of(dataset: str) -> tuple[str, ...]:
    return WDC_SPLITS if is_wdc(dataset) else SPLITS


# ExtractGPT main as of 2024-05-24 (pinned; Apache-2.0).
EXTRACTGPT_COMMIT = "3f96461b28bd3f0c8ac7c479d595969a9b77d0ab"


def load_raw(split: str, dataset: str = DATASET) -> list[dict]:
    """Return the raw JSONL records of one split, unmodified."""
    if is_wdc(dataset):
        path = WDC_RAW_DIR / WDC_DATASETS[dataset] / f"{WDC_SPLIT_FILES[split]}.jsonl"
    else:
        path = DATA_DIR / "raw" / dataset / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/download_data.py` first")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def raw_gold(rec: dict) -> dict[str, list[str]]:
    """Gold values of a raw record: attr -> stripped values; "n/a"/empty values are dropped,
    so absent attributes (missing key or "n/a") both end up missing / empty."""
    out: dict[str, list[str]] = {}
    for attr, values in rec["target_scores"].items():
        vals = [v.strip() for v in values if v.strip() and v.strip().lower() != NA]
        if vals:
            out[attr] = vals
    return out


def build_schema(dataset: str = DATASET, splits: tuple[str, ...] = ("train", "test")) -> dict[str, list[str]]:
    """category -> ordered attribute list (union over `splits`).

    ExtractGPT ships no explicit schema / attribute-description file; it derives the attribute
    list from the records (`known_attributes`). Order: descending train frequency, ties by
    first appearance, so prompts are deterministic.
    """
    freq: dict[str, Counter] = defaultdict(Counter)
    first_seen: dict[str, dict[str, int]] = defaultdict(dict)
    pos = 0
    for split in splits:
        for rec in load_raw(split, dataset):
            cat = rec["category"]
            for attr in rec["target_scores"]:
                freq[cat][attr] += int(split == "train")  # registers test-only attrs with count 0
                first_seen[cat].setdefault(attr, pos)
                pos += 1
    return {
        cat: sorted(freq[cat], key=lambda a: (-freq[cat][a], first_seen[cat][a]))
        for cat in sorted(freq)
    }


def write_schema(dataset: str = DATASET) -> Path:
    schema = build_schema(dataset)
    path = DATA_DIR / "schemas" / f"{dataset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({dataset: schema}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


@lru_cache(maxsize=None)
def _load_schema_cached(dataset: str) -> dict[str, tuple[str, ...]]:
    path = DATA_DIR / "schemas" / f"{dataset}.json"
    schema = json.loads(path.read_text(encoding="utf-8"))[dataset] if path.exists() else build_schema(dataset)
    return {cat: tuple(attrs) for cat, attrs in schema.items()}


def load_schema(dataset: str = DATASET) -> dict[str, list[str]]:
    """schema[category] -> [attrs] (reads data/schemas/<dataset>.json, else derives it)."""
    return {cat: list(attrs) for cat, attrs in _load_schema_cached(dataset).items()}


def load_wdc_raw(folder: str, split_file: str) -> list[dict]:
    """Unmodified records of data/raw/wdc-pave/<folder>/<split_file>.jsonl (folder: ext | norm | norm37)."""
    path = WDC_RAW_DIR / folder / f"{split_file}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/download_data.py --dataset wdc-pave` first")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_pid_of(rec: dict) -> dict[str, dict[str, list[int]]]:
    """WDC: attr -> {value: pid list} (0 = value occurs in the title, 1 = in the description)."""
    out: dict[str, dict[str, list[int]]] = {}
    for attr, values in rec["target_scores"].items():
        vals = {v.strip(): list(meta.get("pid", [])) for v, meta in values.items()
                if v.strip() and v.strip().lower() != NA and isinstance(meta, dict)}
        if vals:
            out[attr] = vals
    return out


def _load_wdc_split(split: str, dataset: str) -> list[dict]:
    schema = load_schema(dataset)
    out = []
    for rec in sorted(load_raw(split, dataset), key=lambda r: r["id"]):
        cat = rec["category"]
        g = raw_gold(rec)
        unknown = set(g) - set(schema[cat])
        if unknown:
            raise ValueError(f"{split}#{rec['id']}: attributes {unknown} not in schema for {cat!r}")
        title = (rec["input_title"] or "").strip()
        desc = (rec["input_description"] or "").strip()
        out.append(
            {
                "id": f"{WDC_ID_PREFIX}/{split}/{rec['id']}",
                "dataset": dataset,
                "split": split,
                "category": cat,
                "title": title,
                "description": desc,
                "text": title + "\n" + desc,
                "cluster_id": str(rec["cluster_id"]),
                "url": rec.get("url"),
                "gold": {attr: g.get(attr, []) for attr in schema[cat]},
                "gold_pid": gold_pid_of(rec),
                "absent_explicit": True,  # absent attributes are explicit "n/a" keys (extractgpt protocol == schema)
            }
        )
    return out


@lru_cache(maxsize=1)
def load_norm_meta() -> dict:
    """WDC normalised schema extras: {"operations": {"cat/attr": op | None}, "classes": {"cat/attr": [labels]}}."""
    payload = json.loads((DATA_DIR / "schemas" / "wdc-pave-norm.json").read_text(encoding="utf-8"))
    return {"operations": payload.get("operations", {}), "classes": payload.get("classes", {})}


def record_text(rec: dict, input_mode: str = "title+desc") -> str:
    """Model input text of a record: title only, or (WDC) title + description. OA-Mine has no description."""
    return rec["title"] if input_mode == "title" or "text" not in rec else rec["text"]


def load_split(split: str, dataset: str = DATASET) -> list[dict]:
    """Normalised records of one split. `id` = "<dataset>/<split>/<line index>" (WDC: "wdc-pave/<split>/<offer id>",
    sorted by offer id, plus description / text / cluster_id / url / gold_pid)."""
    if is_wdc(dataset):
        return _load_wdc_split(split, dataset)
    schema = load_schema(dataset)
    out = []
    for i, rec in enumerate(load_raw(split, dataset)):
        cat = rec["category"]
        g = raw_gold(rec)
        unknown = set(g) - set(schema[cat])
        if unknown:
            raise ValueError(f"{split}#{i}: attributes {unknown} not in schema for {cat!r}")
        out.append(
            {
                "id": f"{dataset}/{split}/{i:04d}",
                "dataset": dataset,
                "split": split,
                "category": cat,
                "title": rec["input"],
                "gold": {attr: g.get(attr, []) for attr in schema[cat]},
            }
        )
    return out


def gold_pairs(records: list[dict]) -> int:
    """Number of (offer, attribute) pairs with a non-n/a gold value."""
    return sum(1 for r in records for v in r["gold"].values() if v)


# ---------------------------------------------------------------- few-shot selection (1.4)
def select_fewshot(
    records: list[dict], schema: dict[str, list[str]], k_min: int = 3, k_max: int = 5, seed: int = 42
) -> dict[str, list[dict]]:
    """Per category, greedily pick k_min..k_max train records that maximise attribute coverage.

    Deterministic: candidates are shuffled with `seed`, then at each step the record covering
    the most still-uncovered attributes wins (ties: more gold attributes, then shuffle order).
    Stops after k_max, or once all attributes are covered and k_min is reached.
    """
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    out: dict[str, list[dict]] = {}
    for cat in sorted(by_cat):
        cands = sorted(by_cat[cat], key=lambda r: r["id"])
        rng.shuffle(cands)
        uncovered = set(schema[cat])
        chosen: list[dict] = []
        while len(chosen) < k_max and cands:
            if not uncovered and len(chosen) >= k_min:
                break
            best = max(
                range(len(cands)),
                key=lambda j: (
                    len(uncovered & {a for a, v in cands[j]["gold"].items() if v}),
                    sum(1 for v in cands[j]["gold"].values() if v),
                    -j,
                ),
            )
            r = cands.pop(best)
            chosen.append(r)
            uncovered -= {a for a, v in r["gold"].items() if v}
        out[cat] = chosen
    return out


def load_fewshot(dataset: str = DATASET) -> dict[str, list[dict]]:
    """category -> list of {id, title, output:{attr: value | "n/a"}} (data/fewshot/<dataset>.json)."""
    path = DATA_DIR / "fewshot" / f"{dataset}.json"
    return json.loads(path.read_text(encoding="utf-8"))["categories"]


# ---------------------------------------------------------------- dev split + partitions (Wave 2)
SPLITS_DIR = DATA_DIR / "splits"
DEV_FRAC = 0.1
DEV_SEED = 42
PARTITIONS = ("train_minus_dev", "dev", "test")


def _title_key(title: str) -> str:
    """Case-insensitive exact title key (same rule as the data_stats overlap check)."""
    return title.strip().lower()


def make_dev_ids(
    records: list[dict], exclude_ids: set[str] = frozenset(), frac: float = DEV_FRAC, seed: int = DEV_SEED
) -> list[str]:
    """Stratified dev sample: per category, round(frac * n_category) records drawn (seeded shuffle of
    id-sorted candidates). Candidates exclude `exclude_ids` (the few-shot examples) and any record
    whose title occurs more than once in `records`, so no dev title also sits in train-minus-dev."""
    rng = random.Random(seed)
    title_count = Counter(_title_key(r["title"]) for r in records)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    dev: list[str] = []
    for cat in sorted(by_cat):
        cands = sorted(
            (r["id"] for r in by_cat[cat] if r["id"] not in exclude_ids and title_count[_title_key(r["title"])] == 1)
        )
        rng.shuffle(cands)
        dev += cands[: round(frac * len(by_cat[cat]))]
    return sorted(dev)


def make_dev_ids_grouped(
    records: list[dict], frac: float = DEV_FRAC, seed: int = DEV_SEED
) -> list[str]:
    """WDC dev: per category, whole groups (same cluster_id or same case-folded title) are drawn from a seeded
    shuffle until round(frac * n_category) records are reached, so no cluster/title sits on both sides."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    dev: list[str] = []
    for cat in sorted(by_cat):
        recs = sorted(by_cat[cat], key=lambda r: r["id"])
        parent = {r["id"]: r["id"] for r in recs}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        first: dict[tuple, str] = {}
        for r in recs:
            for key in (("c", r["cluster_id"]), ("t", _title_key(r["title"]))):
                if key in first:
                    parent[find(r["id"])] = find(first[key])
                else:
                    first[key] = r["id"]
        groups: dict[str, list[str]] = defaultdict(list)
        for r in recs:
            groups[find(r["id"])].append(r["id"])
        order = sorted(groups)
        rng.shuffle(order)
        target, got = round(frac * len(recs)), 0
        for g in order:
            if got >= target:
                break
            if got + len(groups[g]) > target + 1:  # do not overshoot by more than one record
                continue
            dev += groups[g]
            got += len(groups[g])
    return sorted(dev)


def dev_split_path(dataset: str = DATASET) -> Path:
    return SPLITS_DIR / f"{base_dataset(dataset)}_dev_ids.json"


def load_dev_ids(dataset: str = DATASET) -> set[str]:
    path = dev_split_path(dataset)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/make_dev_split.py` first")
    return set(json.loads(path.read_text(encoding="utf-8"))["ids"])


def load_partition(name: str, dataset: str = DATASET) -> list[dict]:
    """Experiment partitions: "train_minus_dev" (train for BERT/LoRA), "dev" (early stopping /
    smoke checks, 10% of train), "test". Any raw split name (`SPLITS`) is passed to `load_split`.
    Records keep their original ids ("<dataset>/train/<idx>" for both train partitions)."""
    if name in splits_of(dataset):
        return load_split(name, dataset)
    if name not in PARTITIONS:
        raise ValueError(f"unknown partition {name!r}; expected one of {PARTITIONS + splits_of(dataset)}")
    dev = load_dev_ids(dataset)
    train = load_split("train", dataset)
    return [r for r in train if (r["id"] in dev) == (name == "dev")]


def train_overlap_test_ids(dataset: str = DATASET) -> set[str]:
    """Test record ids whose title also appears in train (case-insensitive exact; 3 on OA-Mine).
    Used by `scripts/evaluate.py --exclude-train-dups` for the duplicate sensitivity check."""
    train_titles = {_title_key(r["title"]) for r in load_split("train", dataset)}
    return {r["id"] for r in load_split("test", dataset) if _title_key(r["title"]) in train_titles}
