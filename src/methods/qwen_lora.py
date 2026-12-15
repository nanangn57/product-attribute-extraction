"""Qwen3-0.6B + LoRA SFT (plan Phase 5, steps 5.1-5.3): data building, PEFT training on MPS, GGUF export.

SFT examples use the frozen zero-shot prompt (`prompts.build_prompt`) and target `prompts.sft_target`;
the loss covers the assistant tokens only (prompt labels = -100). Inference uses `qwen_base.QwenRunner`
with the exported GGUF adapter on top of the shared Q6_K base.
"""
from __future__ import annotations

import random
from pathlib import Path

from src import data
from src import prompts as P
from src import prompts_wdc as PW

ROOT = Path(__file__).resolve().parents[2]
HF_MODEL = ROOT / "models" / "Qwen3-0.6B"
ADAPTER_DIR = ROOT / "models" / "qwen_lora"
ADAPTER_DIR_WDC = {"wdc-pave": ROOT / "models" / "qwen_lora_wdc", "wdc-pave-norm": ROOT / "models" / "qwen_lora_wdc_norm"}
LLAMA_CPP = ROOT / "models" / "tools" / "llama.cpp"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05}
SEED = 42


def first_values(record: dict) -> dict[str, str]:
    """First gold value per attribute (n/a when empty), the SFT target convention."""
    return {a: (v[0] if v else P.NA) for a, v in record["gold"].items()}


def build_example(tok, record: dict, schema: dict[str, list[str]], max_len: int = 512) -> dict:
    attrs = schema[record["category"]]
    prompt = P.build_prompt(record["category"], attrs, record["title"])
    target = P.sft_target(first_values(record), attrs)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target, add_special_tokens=False)["input_ids"]
    ids = (p_ids + t_ids)[:max_len]
    labels = ([-100] * len(p_ids) + t_ids)[:max_len]
    return {"input_ids": ids, "labels": labels, "n_prompt": len(p_ids), "n_target": len(t_ids)}


def build_example_v2(tok, record: dict, schema: dict[str, list[str]], dataset: str = "wdc-pave",
                     max_len: int = PW.MAX_LEN_V2, input_mode: str = "title+desc") -> dict:
    """WDC (v2-wdc / v2-wdc-norm) SFT example. NO truncation: the example must fit `max_len`, else AssertionError."""
    attrs = schema[record["category"]]
    desc = record["description"] if input_mode != "title" else None
    prompt = PW.build_prompt(record["category"], attrs, record["title"], desc, None, norm=dataset == "wdc-pave-norm")
    target = P.sft_target(first_values(record), attrs)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target, add_special_tokens=False)["input_ids"]
    n = len(p_ids) + len(t_ids)
    assert n <= max_len, f"{record['id']}: example of {n} tokens exceeds max_len {max_len} (truncation is not allowed)"
    return {"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids, "n_prompt": len(p_ids),
            "n_target": len(t_ids)}


def collate(batch: list[dict], pad_id: int):
    import torch

    m = max(len(b["input_ids"]) for b in batch)
    m = -(-m // 64) * 64  # few distinct shapes keep the MPS graph cache small
    ids = torch.full((len(batch), m), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), m), -100, dtype=torch.long)
    att = torch.zeros((len(batch), m), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        lab[i, :n] = torch.tensor(b["labels"])
        att[i, :n] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def shuffled(n: int, epoch: int, seed: int = SEED) -> list[int]:
    idx = list(range(n))
    random.Random(seed * 1000 + epoch).shuffle(idx)
    return idx
