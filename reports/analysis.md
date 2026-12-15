# Analysis: Does BERT Struggle with Attribute Values Not Seen in Training?

## 1. Motivation

The main report found that a fine-tuned BERT tagger matches or beats a LoRA-tuned Qwen3-0.6B on both datasets. This contradicts a common argument in the literature: ExtractGPT states that BERT-based extraction methods "require large amounts of task-specific training data and struggle with unseen attribute values" [1]. If that is true, BERT's strong overall score could simply mean that most test values were already seen during training. This analysis tests that explanation by splitting the test values of both datasets into those seen and not seen in training.

## 2. Method

Each gold attribute value in a test set is labelled as seen if the same combination of category, attribute and value occurs in the training data used by the fine-tuned models, and as unseen otherwise. The training data is the training split without the development split: 1,306 products for OA-Mine and 959 products for WDC-PAVE. Values are compared in the same way as in the main metric of each dataset: ignoring case and extra whitespace for OA-Mine, and case-sensitively for WDC-PAVE, following its official evaluator. For WDC-PAVE, the analysis is run separately for the extraction target and the normalised target, because a normalised value (for example "Hewlett-Packard") can be seen in training even when its raw form in the text (for example "HP") is not.

For each group we report recall, the share of gold values that the method predicted exactly. Precision cannot be split in this way, because a hallucinated prediction (a value predicted where the gold label is "n/a") has no gold value that could be classified as seen or unseen. The analysis re-scores the predictions saved from the main experiment, so no model was re-run. For every method and target, the seen and unseen counts add up exactly to the numbers of correct predictions in the main evaluation.

## 3. Results on OA-Mine

Of the 2,451 OA-Mine test values, 1,405 (57%) were seen in training and 1,046 (43%) were unseen.

Table 1. Recall on the OA-Mine test set by whether the gold value was seen in training.

| Method | Recall, seen (n = 1,405) | Recall, unseen (n = 1,046) | Drop from seen to unseen |
|---|---|---|---|
| BERT tagger | 0.890 | 0.631 | 0.259 |
| Qwen3-0.6B with LoRA | 0.856 | 0.627 | 0.229 |
| PAW | 0.706 | 0.548 | 0.158 |
| Qwen3-0.6B base, few-shot | 0.607 | 0.472 | 0.135 |
| Qwen3-0.6B base, zero-shot | 0.468 | 0.390 | 0.078 |

![Recall on seen and unseen values, OA-Mine](figures/oa_mine_seen_unseen.png)

Table 2. Outcome counts for the unseen OA-Mine values (n = 1,046).

| Method | Correct | Wrong value | Missed |
|---|---|---|---|
| BERT tagger | 660 | 270 | 116 |
| Qwen3-0.6B with LoRA | 656 | 271 | 119 |
| PAW | 573 | 368 | 105 |
| Qwen3-0.6B base, few-shot | 494 | 415 | 137 |
| Qwen3-0.6B base, zero-shot | 408 | 596 | 42 |

All methods find unseen values harder than seen ones, and the two fine-tuned models lose the most (0.26 for BERT and 0.23 for LoRA), which shows that both rely partly on memorising values from the training data. The methods without gradient training lose less because they never saw the training values in the first place, but their recall on seen values is also much lower. On unseen values BERT and LoRA are practically tied (0.631 and 0.627), and the only gap between them appears on the seen values, where BERT is better (0.890 against 0.856). On OA-Mine, BERT's overall lead therefore comes from fitting known values more precisely, and the LLM shows no advantage on new values.

## 4. Results on WDC-PAVE

On the extraction target, 1,413 of the 2,309 test values (61%) were seen in training and 896 (39%) were unseen. On the normalised target the share of seen values is higher, 1,640 (71%) against 669 (29%) unseen, because normalisation maps different spellings of the same value to one form.

Table 3. Recall on the WDC-PAVE test set by whether the gold value was seen in training (case-sensitive exact match). For the normalised target, the same rule-based normaliser is applied to the extraction output of every method.

| Method | Extraction, seen (n = 1,413) | Extraction, unseen (n = 896) | Normalised with rules, seen (n = 1,640) | Normalised with rules, unseen (n = 669) |
|---|---|---|---|---|
| BERT tagger | 0.918 | 0.746 | 0.857 | 0.821 |
| Qwen3-0.6B with LoRA | 0.909 | 0.798 | 0.831 | 0.846 |
| PAW | 0.713 | 0.676 | 0.683 | 0.724 |
| Qwen3-0.6B base, few-shot | 0.645 | 0.600 | 0.624 | 0.668 |
| Qwen3-0.6B base, zero-shot | 0.506 | 0.460 | 0.544 | 0.510 |

![Recall on seen and unseen values, WDC-PAVE](figures/wdc_seen_unseen.png)

Table 4. Outcome counts for the unseen WDC-PAVE values.

| Method | Extraction: correct | Extraction: wrong | Extraction: missed | Normalised with rules: correct | Normalised with rules: wrong | Normalised with rules: missed |
|---|---|---|---|---|---|---|
| BERT tagger | 668 | 169 | 59 | 549 | 70 | 50 |
| Qwen3-0.6B with LoRA | 715 | 124 | 57 | 566 | 57 | 46 |
| PAW | 606 | 181 | 109 | 484 | 88 | 97 |
| Qwen3-0.6B base, few-shot | 538 | 235 | 123 | 447 | 118 | 104 |
| Qwen3-0.6B base, zero-shot | 412 | 300 | 184 | 341 | 151 | 177 |

On the extraction target, WDC-PAVE behaves differently from OA-Mine. Both fine-tuned models are almost equal on seen values (0.918 for BERT and 0.909 for LoRA), but on unseen values LoRA is clearly better (0.798 against 0.746), with 47 more correct values and 45 fewer wrong ones. This is the pattern predicted by [1]: the tagger loses more on new values than the LLM. It also explains why LoRA has the higher overall extraction F1 on WDC-PAVE, whereas BERT is ahead on OA-Mine. The non-trained methods again lose little between the two groups (0.04 to 0.05).

Comparing the two targets shows how the rule-based normaliser changes the picture. From extraction to normalised with rules, recall on seen values falls for the fine-tuned models (BERT from 0.918 to 0.857, LoRA from 0.909 to 0.831), whereas recall on unseen values rises (BERT from 0.746 to 0.821, LoRA from 0.798 to 0.846). The gap between seen and unseen values therefore almost disappears: it shrinks from 0.172 to 0.036 for BERT and from 0.111 to slightly below zero for LoRA, and PAW and the few-shot model even reach a higher recall on unseen than on seen values. Two effects explain this. First, the groups are composed differently. Normalisation merges spelling variants, so many values that were unseen in extraction become seen, and the values that remain unseen are mainly codes and measurements (53% belong to string-wrangling attributes such as part numbers and UPC codes, 14% to unit-conversion attributes such as dimensions, and none to generalisation attributes). These values are easy to locate in the text, and the rules convert them exactly whether or not they occurred in training. Second, the seen group now contains the generalisation values (32% of the group), which the rules can map only if the extracted span matches an entry in their lookup tables, and this lowers recall on seen values. The ranking of the fine-tuned models is not changed by normalisation: the LoRA model stays ahead on unseen values (0.846 against 0.821, compared with 0.798 against 0.746 for extraction), while BERT stays ahead on seen values (0.857 against 0.831), most likely because the lookup tables are keyed on training spans that BERT copies character for character.

## 5. Discussion

The two datasets give different answers to the question in the title. On OA-Mine, where every value is a short span copied from the title, BERT does not struggle with unseen values more than the LLM does: both lose about a quarter of their recall, and they end up equal. On WDC-PAVE, where values are found in longer titles and descriptions written by 59 different shops, the LLM generalises better: it gains 5 points of recall on unseen extraction values and, when both models use the same normalisation rules, 2.5 points on unseen normalised values. A plausible reason is that unseen values in longer and more varied text are harder to locate by surface patterns alone, so the general language knowledge of the LLM helps more. The hypothesis that LLMs handle unseen values better is therefore partly supported, but the advantage is modest for a 0.6B model and depends on the dataset.

The comparison between the extraction and the normalised target shows that, for normalised values, much of the generalisation is carried by the rules rather than by the extraction model: whichever model locates a code or a measurement, the rules convert it exactly. Since the LLM is better at mapping values to broader classes and the rules are better at unit conversion (Table 8 of the main report), the most promising design combines both: a model that locates the values, deterministic rules for conversions and formatting, and an LLM for normalisation that requires semantic knowledge. This is in line with the hybrid tagging and generation approach in the literature [2].

## 6. Limitations

A value counts as unseen only if the exact string was absent from the training data, so close variants (for example "Red" and "Dark Red") count as unseen. The analysis measures recall only, since precision cannot be split by gold value, and it was run once without confidence intervals; differences of a few points between methods, especially in the smaller unseen groups, should be read with caution. The rule normaliser encodes human knowledge of the WDC-PAVE target formats and uses lookup tables built from its training data, so its benefits may not transfer to datasets with different normalisation conventions.

## 7. Reproducibility

The "extraction with rules" predictions are created with `uv run python scripts/apply_rules.py results/predictions/wdc-pave/<method>.jsonl` and scored with `uv run python scripts/evaluate.py results/predictions/wdc-pave-norm/<method>__rules.jsonl --dataset wdc-pave-norm`. The analysis is implemented in `scripts/seen_unseen.py` and is run from the repository root with `uv run python scripts/seen_unseen.py`. It writes the counts to `results/metrics/oa_mine_seen_unseen.csv` and `results/metrics/wdc_seen_unseen.csv`, and the charts to `reports/figures/oa_mine_seen_unseen.png` and `reports/figures/wdc_seen_unseen.png`.

## References

[1] A. Brinkmann, R. Shraga, C. Bizer. ExtractGPT: Exploring the Potential of Large Language Models for Product Attribute Value Extraction. arXiv:2310.12537.

[2] Hybrid generative-tagging decoding for efficient product attribute-value extraction. EMNLP 2026 Industry Track, arXiv:2610.21329.
