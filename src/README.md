# `src/`: shared library code

| Module | Purpose |
|---|---|
| `data.py` | OA-Mine loader, schema, few-shot, **partitions** (`load_partition("train_minus_dev" \| "dev" \| "test")`), `train_overlap_test_ids()` |
| `prompts.py` | **Frozen** prompt template (zero/few-shot), Qwen3 ChatML builder (thinking off), `GEN_KWARGS`, `N_CTX`, robust parser `parse_output`, `PROMPT_VERSION` |
| `eval.py` | ExtractGPT buckets, exact/fuzzy, micro/macro, per-category, `bootstrap_f1` (paired bootstrap CIs) |
| `timing.py` | warm-up-excluded latency p50/p95, throughput, peak memory, 1M extrapolation (`EFFICIENCY_COLUMNS`) |
| `gpu_lock.py` | `with gpu_lock("<method> <variant>") as lk:` exclusive fcntl lock on `results/.gpu.lock`; `lk.wait_s` |
| `methods/` | one module per method (BERT tagger, Qwen3 base, Qwen3 + LoRA, PAW) |

## Splits
- `train_minus_dev` (1,306) is used for BERT / LoRA training. `dev` (146 = 10% of train, seed 42, stratified by category) is for early stopping and smoke checks. `test` (491) is used only for final runs.
- The dev ids are in `data/splits/oa-mine_dev_ids.json` (regenerate with `python scripts/make_dev_split.py`). Dev never contains a few-shot example or a duplicated train title.
- Record ids keep their raw-split form (`oa-mine/train/0042`, `oa-mine/test/0007`).

## Shared prompt contract (methods 2–4)
```python
from src.helpers import data, prompts as P
schema, fewshot = data.load_schema(), data.load_fewshot()
prompt = P.build_prompt(cat, schema[cat], title)                 # zero-shot (base zero-shot, LoRA)
prompt = P.build_prompt(cat, schema[cat], title, fewshot[cat])   # few-shot (base few-shot)
out = llm(prompt, **P.GEN_KWARGS)                                # llama-cpp, n_ctx=P.N_CTX, n_gpu_layers=-1, seed=42
res = P.parse_output(out["choices"][0]["text"], schema[cat])     # {"pred", "parse_failed", "stage", "invalid_keys"}
```
- The LoRA SFT target is `P.sft_target(gold_first_values, schema[cat])`, i.e. one-line JSON followed by `<|im_end|>`.
- If the prompt or parser changes, bump `P.PROMPT_VERSION`.

## Per-method output convention
| What | Path |
|---|---|
| Predictions | `results/predictions/oa-mine/<method>[_<variant>].jsonl` (e.g. `qwen_base_zeroshot.jsonl`, `bert_tagger.jsonl`) |
| Metrics | `results/metrics/<method>[_<variant>]_{accuracy,per_category,buckets,sensitivity}.csv` (from `scripts/evaluate.py`) |
| Efficiency | `results/metrics/<method>[_<variant>]_efficiency.csv` (rows in `timing.EFFICIENCY_COLUMNS` format, written by the method) |
| Logs | `results/logs/<method>_*` (training logs, run configs, smoke outputs) |

Run names must not contain `_vs_`.

### Prediction JSONL schema (one line per product, every product of the evaluated split)
| Field | Type | Required | Meaning |
|---|---|---|---|
| `id` | str | yes | record id from `src.helpers.data` (e.g. `oa-mine/test/0007`) |
| `category` | str | yes | product category |
| `title` | str | yes | product title |
| `pred` | dict[str, str] | yes | **every** schema attribute of the category → extracted value or `"n/a"` (use `parse_output(...)["pred"]` for generative methods) |
| `parse_failed` | bool | yes | `true` if the parser fell through to all-n/a (always `false` for BERT) |
| `latency_s` | float | yes | wall-clock seconds for this product (batch=1; for batched runs, batch time / batch size) |
| `raw_output` | str | generative | raw model completion |
| `stage` | str | generative | parser stage: `strict`, `block`, `repair`, `regex` or `failed` |
| `invalid_keys` | list[str] | generative | keys the model emitted that are outside the schema (dropped from `pred`) |
| `prompt_version` | str | generative | `prompts.PROMPT_VERSION` |
| `variant` | str | optional | e.g. `zeroshot`, `fewshot` |

Evaluate with:
```bash
python scripts/evaluate.py results/predictions/oa-mine/<run>.jsonl --bootstrap --exclude-train-dups \
    [--compare results/predictions/oa-mine/<other>.jsonl] [--split dev]
```
- `--bootstrap` adds a 95% CI (1,000 product resamples, seed 42).
- `--compare` adds the paired-bootstrap CI and p-value of F1(run) − F1(other).
- `--exclude-train-dups` adds `subset=no_train_dup` rows, which leave out the 3 test titles that also occur in train.

## WDC-PAVE extension (additive; OA-Mine behaviour above is unchanged)
Datasets `wdc-pave` (extraction, 70 attributes) and `wdc-pave-norm` (normalised; 37 normalised + 33 raw attributes) share offers, ids (`wdc-pave/<split>/<offer id>`), the dev split (`data/splits/wdc-pave_dev_ids.json`, grouped by cluster, seed 42) and the few-shot ids. Logical splits: `train` = `train_large` (1,066), `train_small` = the paper's 211 (integrity checks only), `test` (354). WDC records add `description`, `text` (title + newline + description), `cluster_id`, `gold_pid` and `absent_explicit` (so `extractgpt` == `schema` protocol).

| Module | Purpose |
|---|---|
| `prompts_wdc.py` | `v2-wdc` / `v2-wdc-norm` contract (title + description block), frozen `N_CTX_V2` = 3,072, `MAX_TOKENS_V2` = 384, `MAX_LEN_V2` = 960 (LoRA), `check_fits` (aborts instead of truncating); parser re-used from `prompts.py` (v1 stays byte-identical) |
| `normalize_rules.py` | rule normaliser `normalize(category, attribute, value) -> (value, how)`; lookups only from train_large minus dev (`data/normalizer/wdc-pave_lookup.json`) |
| `methods/bert_tagger.py` | `Config.wdc()`: 512-token windows (stride 128), word-probability merging, multi-occurrence labels; OA-Mine path is the default |

Prediction files: `results/predictions/<dataset>/<method>[__<variant>].jsonl` (+ `dataset`, `n_input_tokens`, `n_prompt_tokens`, `n_windows`, `prompt_version`); metrics: `results/metrics/wdc_*`. `python scripts/evaluate.py <file> --dataset wdc-pave|wdc-pave-norm` writes the ext70/ext37/norm70/norm37 views (modes `exact`, `exact_cs`, `fuzzy`).
