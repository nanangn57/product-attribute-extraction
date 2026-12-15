"""BERT BIO tagger, SU-OpenTag style with the attribute as query (plan Phase 4, Track A).

Input   : [CLS] attribute [SEP] title [SEP]   (one sequence per (product, schema attribute))
Labels  : B / I / O over title words (src.spans.words = BERT basic pre-tokenisation); only the first
          word-piece of each word carries a label, the rest (and the query) get -100. n/a -> all O.
WDC v2 path (cfg.mode == "title+desc", WDC plan 1.7): second segment = title words, a boundary word "|", description
          words; max_len 512 with stride-128 sliding windows (query repeated in every window), labels on all
          occurrences of all gold variants, word probabilities merged across windows (window where the word is
          farthest from an edge), spans never cross the title/description boundary. Nothing is truncated.
Decoding: per word argmax; contiguous spans = a B (or an orphan I) followed by I's; the span with the
          highest mean tag probability wins, mapped back to the original title substring
          (first word start .. last word end); no span -> "n/a".
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src import spans

LABELS = ("O", "B", "I")
O, B, I = 0, 1, 2
NA = "n/a"
IGNORE = -100


@dataclass
class Config:
    model_dir: str = "models/bert-base-uncased"
    lr: float = 3e-5
    batch_size: int = 32
    max_len: int = 64
    epochs: int = 5
    patience: int = 2               # early stopping on dev micro-F1 (exact, schema protocol)
    warmup_frac: float = 0.1        # linear warm-up then linear decay (standard BERT fine-tuning)
    weight_decay: float = 0.01
    seed: int = 42
    eval_batch_size: int = 64
    mode: str = "title"             # "title" (OA-Mine v1 path) | "title+desc" (WDC windows)
    stride: int = 0                 # window overlap in tokens (title+desc only)
    grad_accum: int = 1             # micro-batch = batch_size, optimizer batch = batch_size * grad_accum
    grad_ckpt: bool = False

    @classmethod
    def wdc(cls, **kw) -> "Config":
        """WDC defaults: 512-token windows (stride 128), physical batch 8 x 4 accumulation = 32 (as OA-Mine)."""
        base = dict(mode="title+desc", max_len=512, stride=128, batch_size=8, grad_accum=4, eval_batch_size=16)
        return cls(**{**base, **kw})


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def query_text(attr: str) -> list[str]:
    return attr.split()


# ---------------------------------------------------------------- dataset building (4.2)
def word_labels(rec: dict, attr: str) -> list[int]:
    """BIO label per title word for one attribute (all O when n/a or unprojectable)."""
    n = len(spans.words(rec["title"]))
    labels = [O] * n
    golds = rec["gold"].get(attr) or []
    if not golds:
        return labels
    sp = spans.project_record({"title": rec["title"], "gold": {attr: golds}})[attr]
    if sp is None or not sp.found:
        return labels
    labels[sp.word_start] = B
    for k in range(sp.word_start + 1, sp.word_end):
        labels[k] = I
    return labels


def encode(tokenizer, attr: str, title: str, labels: list[int] | None = None, max_len: int = 64) -> dict:
    """Tokenise one (attribute, title) pair. Returns input tensors as lists plus
    `first_tok[k]` = position of word k's first word-piece (-1 if truncated)."""
    ws = [w for w, _, _ in spans.words(title)]
    enc = tokenizer(query_text(attr), ws, is_split_into_words=True, truncation="only_second", max_length=max_len)
    word_ids, seq_ids = enc.word_ids(), enc.sequence_ids()
    first_tok = [-1] * len(ws)
    tok_labels = [IGNORE] * len(enc["input_ids"])
    prev = None
    for t, (wid, sid) in enumerate(zip(word_ids, seq_ids)):
        if sid == 1 and wid is not None and wid != prev:
            first_tok[wid] = t
            if labels is not None:
                tok_labels[t] = labels[wid]
        prev = wid if sid == 1 else None
    out = {"input_ids": enc["input_ids"], "token_type_ids": enc["token_type_ids"],
           "attention_mask": enc["attention_mask"], "first_tok": first_tok}
    if labels is not None:
        out["labels"] = tok_labels
    return out


def build_sequences(records: list[dict], schema: dict[str, list[str]], tokenizer, max_len: int = 64,
                    with_labels: bool = True) -> list[dict]:
    """One encoded sequence per (product, schema attribute), in product order then schema order."""
    seqs = []
    for rec in records:
        for attr in schema[rec["category"]]:
            lab = word_labels(rec, attr) if with_labels else None
            e = encode(tokenizer, attr, rec["title"], lab, max_len)
            e |= {"id": rec["id"], "attr": attr}
            seqs.append(e)
    return seqs


def collate(batch: list[dict], device: torch.device | None = None, pad_id: int = 0) -> dict:
    L = max(len(b["input_ids"]) for b in batch)
    def pad(key, val):
        return torch.tensor([b[key] + [val] * (L - len(b[key])) for b in batch], dtype=torch.long)
    out = {"input_ids": pad("input_ids", pad_id), "token_type_ids": pad("token_type_ids", 0),
           "attention_mask": pad("attention_mask", 0)}
    if "labels" in batch[0]:
        out["labels"] = pad("labels", IGNORE)
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    return out


# ---------------------------------------------------------------- WDC title + description windows
BOUNDARY = "|"


def text_words(rec: dict) -> tuple[list[tuple[str, int, int]], int]:
    """Words of rec["text"] (title + "\\n" + description) and the number of title words."""
    ws = spans.words(rec["text"])
    n_title = sum(1 for _, st, _ in ws if st < len(rec["title"]))
    return ws, n_title


def model_words(rec: dict) -> tuple[list[str], list[int]]:
    """Words fed to BERT: title words, the boundary marker, description words; plus, per model word, its index
    into `text_words` (-1 for the marker)."""
    ws, nt = text_words(rec)
    words = [w for w, _, _ in ws[:nt]] + [BOUNDARY] + [w for w, _, _ in ws[nt:]]
    return words, list(range(nt)) + [-1] + list(range(nt, len(ws)))


def project_all(values: list[str], text: str, title_len: int) -> list[tuple[int, int, str]]:
    """Char spans of ALL occurrences of ALL gold variants (longest variant first, no overlaps, never across the
    title/description boundary). A variant without a verbatim occurrence falls back to `spans.project`
    (normalised / fuzzy). Returns [(start, end, kind)]."""
    found: list[tuple[int, int, str]] = []
    tl = text.casefold()
    aligned = len(tl) == len(text)
    taken = lambda s, e: any(s < e2 and e > s2 for s2, e2, _ in found)  # noqa: E731
    crosses = lambda s, e: s < title_len < e  # noqa: E731
    for v in sorted({x.strip() for x in values if x.strip()}, key=len, reverse=True):
        occ = spans._occurrences(tl, v.casefold()) if aligned else []
        if occ:
            bounded = [o for o in occ if spans._bounded(tl, o, o + len(v))]
            for o in bounded or occ[:1]:
                if not taken(o, o + len(v)) and not crosses(o, o + len(v)):
                    found.append((o, o + len(v), "exact"))
            continue
        sp = spans.project(v, text)
        if sp.found and not taken(sp.start, sp.end) and not crosses(sp.start, sp.end):
            found.append((sp.start, sp.end, sp.kind))
    return sorted(found)


def word_labels_v2(rec: dict, attr: str) -> list[int]:
    """BIO labels per `text_words` word (all O when n/a or unprojectable)."""
    ws, _ = text_words(rec)
    labels = [O] * len(ws)
    for st, en, _ in project_all(rec["gold"].get(attr) or [], rec["text"], len(rec["title"])):
        idx = [k for k, (_, a, b) in enumerate(ws) if a < en and b > st]
        if idx and all(labels[k] == O for k in idx):
            labels[idx[0]] = B
            for k in idx[1:]:
                labels[k] = I
    return labels


def encode_windows(tokenizer, attr: str, words: list[str], labels: list[int] | None = None, max_len: int = 512,
                   stride: int = 128) -> list[dict]:
    """Sliding-window encodings of one (attribute, words) pair. Per window: tensors as lists, `first_tok[k]` =
    position of word k's first word-piece (-1 if not in this window), `word_dist[k]` = distance of that token to
    the nearer window edge (text region only), and token `labels` when `labels` (per word, -1/-100 ignored)."""
    enc = tokenizer(query_text(attr), words, is_split_into_words=True, truncation="only_second",
                    max_length=max_len, stride=stride, return_overflowing_tokens=True,
                    return_offsets_mapping=True)
    out = []
    for w in range(len(enc["input_ids"])):
        word_ids, seq_ids, offs = enc.word_ids(w), enc.sequence_ids(w), enc["offset_mapping"][w]
        text_pos = [t for t, sid in enumerate(seq_ids) if sid == 1]
        t0, t1 = text_pos[0], text_pos[-1]
        first_tok = [-1] * len(words)
        word_dist = [-1] * len(words)
        tok_labels = [IGNORE] * len(enc["input_ids"][w])
        for t in text_pos:
            wid = word_ids[t]
            if wid is not None and offs[t][0] == 0:  # first word-piece of the word (continuations start > 0)
                first_tok[wid] = t
                word_dist[wid] = min(t - t0, t1 - t)
                if labels is not None and labels[wid] >= 0:
                    tok_labels[t] = labels[wid]
        e = {"input_ids": enc["input_ids"][w], "token_type_ids": enc["token_type_ids"][w],
             "attention_mask": enc["attention_mask"][w], "first_tok": first_tok, "word_dist": word_dist}
        if labels is not None:
            e["labels"] = tok_labels
        out.append(e)
    return out


def build_windows(records: list[dict], schema: dict[str, list[str]], tokenizer, cfg: Config,
                  with_labels: bool = True) -> list[dict]:
    """One or more window sequences per (product, schema attribute), in product then schema order."""
    seqs = []
    for rec in records:
        words, widx = model_words(rec)
        for attr in schema[rec["category"]]:
            lab = None
            if with_labels:
                tl = word_labels_v2(rec, attr)
                lab = [tl[k] if k >= 0 else IGNORE for k in widx]
            for k, e in enumerate(encode_windows(tokenizer, attr, words, lab, cfg.max_len, cfg.stride)):
                seqs.append(e | {"id": rec["id"], "attr": attr, "window": k})
    return seqs


def merge_window_probs(n_words: int, parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
    """Merge per-window word probabilities. parts: [(word_idx [k], probs [k, 3], edge_dist [k])]. Each word takes
    the window where it is farthest from an edge (ties: mean). Raises if a word was seen in no window."""
    best = np.full(n_words, -1, dtype=np.int64)
    acc = np.zeros((n_words, 3))
    cnt = np.zeros(n_words)
    for widx, probs, dist in parts:
        for w, p, d in zip(widx, probs, dist):
            if d > best[w]:
                best[w], acc[w], cnt[w] = d, p, 1
            elif d == best[w]:
                acc[w] += p
                cnt[w] += 1
    if (cnt == 0).any():
        raise AssertionError(f"{int((cnt == 0).sum())} words are covered by no window (nothing may be truncated)")
    return acc / cnt[:, None]


@torch.no_grad()
def predict_windows(model, windows: list[dict], device: torch.device) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    inp = collate(windows, device)
    inp.pop("labels", None)
    probs = torch.softmax(model(**inp).logits.float(), -1).cpu().numpy()
    out = []
    for p, w in zip(probs, windows):
        idx = np.array([k for k, t in enumerate(w["first_tok"]) if t >= 0], dtype=np.int64)
        toks = np.array([w["first_tok"][k] for k in idx], dtype=np.int64)
        out.append((idx, p[toks], np.array([w["word_dist"][k] for k in idx])))
    return out


def decode_text(rec: dict, merged: np.ndarray) -> str:
    """Best span over the title part and the description part separately (never across the boundary)."""
    ws, nt = text_words(rec)
    best = None
    for lo, hi, shift in ((0, nt, 0), (nt + 1, len(merged), 1)):
        sp = decode_spans(merged[lo:hi])
        if sp is not None and (best is None or sp[2] > best[2]):
            best = (sp[0] + lo - shift, sp[1] + lo - shift, sp[2])
    return NA if best is None else rec["text"][ws[best[0]][1] : ws[best[1] - 1][2]]


def predict_records_v2(model, records: list[dict], schema: dict, tokenizer, device, cfg: Config) -> dict:
    """Windowed prediction -> {id: {attr: value | "n/a"}}; sequences are length-sorted for dynamic padding.
    `predict_records_v2.last_stats` keeps the window counts of the last call."""
    model.eval()
    seqs = build_windows(records, schema, tokenizer, cfg, with_labels=False)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]["input_ids"]))
    parts: dict[tuple[str, str], list] = {}
    for i in range(0, len(order), cfg.eval_batch_size):
        chunk = [seqs[j] for j in order[i : i + cfg.eval_batch_size]]
        for s, part in zip(chunk, predict_windows(model, chunk, device)):
            parts.setdefault((s["id"], s["attr"]), []).append(part)
    by_id = {r["id"]: r for r in records}
    preds: dict[str, dict[str, str]] = {r["id"]: {} for r in records}
    for (rid, attr), ps in parts.items():
        rec = by_id[rid]
        n_words = len(model_words(rec)[0])
        preds[rid][attr] = decode_text(rec, merge_window_probs(n_words, ps))
    predict_records_v2.last_stats = {"n_sequences": len(parts), "n_windows": len(seqs),
                                     "max_windows_per_sequence": max((len(p) for p in parts.values()), default=0)}
    return preds


# ---------------------------------------------------------------- decoding (4.4)
def decode_spans(word_probs: np.ndarray) -> tuple[int, int, float] | None:
    """word_probs: [n_words, 3] (O, B, I). Returns (w0, w1_exclusive, confidence) of the most
    confident contiguous B/I span, or None when every word is tagged O."""
    if len(word_probs) == 0:
        return None
    tags = word_probs.argmax(-1)
    conf = word_probs.max(-1)
    best, cur = None, None
    for k, t in enumerate(list(tags) + [O]):
        if cur is not None and t != I:
            s, e = cur
            c = float(conf[s:e].mean())
            if best is None or c > best[2]:
                best = (s, e, c)
            cur = None
        if t == B or (t == I and cur is None):
            cur = (k, k + 1)
        elif t == I:
            cur = (cur[0], k + 1)
    return best


def span_text(title: str, w0: int, w1: int) -> str:
    ws = spans.words(title)
    return title[ws[w0][1] : ws[w1 - 1][2]]


@torch.no_grad()
def predict_batch(model, seqs: list[dict], device: torch.device) -> list[np.ndarray]:
    """Forward one batch; returns per-sequence word-level probabilities [n_words, 3]."""
    inp = collate(seqs, device)
    inp.pop("labels", None)
    probs = torch.softmax(model(**inp).logits.float(), -1).cpu().numpy()
    out = []
    for p, s in zip(probs, seqs):
        idx = [t for t in s["first_tok"] if t >= 0]
        out.append(p[idx])
    return out


def seq_value(title: str, word_probs: np.ndarray) -> str:
    sp = decode_spans(word_probs)
    return NA if sp is None else span_text(title, sp[0], sp[1])


def predict_records(model, records: list[dict], schema: dict, tokenizer, device, batch_size: int = 64,
                    max_len: int = 64) -> dict[str, dict[str, str]]:
    """Batched prediction -> {id: {attr: value | "n/a"}} for every schema attribute."""
    if isinstance(max_len, Config):
        return predict_records_v2(model, records, schema, tokenizer, device, max_len)
    model.eval()
    seqs = build_sequences(records, schema, tokenizer, max_len, with_labels=False)
    titles = {r["id"]: r["title"] for r in records}
    preds: dict[str, dict[str, str]] = {r["id"]: {} for r in records}
    for i in range(0, len(seqs), batch_size):
        chunk = seqs[i : i + batch_size]
        for s, wp in zip(chunk, predict_batch(model, chunk, device)):
            preds[s["id"]][s["attr"]] = seq_value(titles[s["id"]], wp)
    return preds


class Tagger:
    """Loaded checkpoint + per-product prediction (batch 1 = one forward per schema attribute)."""

    def __init__(self, ckpt_dir: str | Path, device: torch.device, max_len: int = 64, cfg: Config | None = None):
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
        self.model = AutoModelForTokenClassification.from_pretrained(str(ckpt_dir)).to(device).eval()
        self.device, self.max_len, self.cfg = device, max_len, cfg
        self.last_n_windows = 1

    def predict_product(self, rec: dict, attrs: list[str]) -> dict[str, str]:
        if self.cfg is not None and self.cfg.mode == "title+desc":  # windowed title + description (WDC)
            words, _ = model_words(rec)
            nw, pred = 0, {}
            for attr in attrs:
                wins = encode_windows(self.tok, attr, words, None, self.cfg.max_len, self.cfg.stride)
                nw += len(wins)
                parts = [predict_windows(self.model, [w], self.device)[0] for w in wins]
                pred[attr] = decode_text(rec, merge_window_probs(len(words), parts))
            self.last_n_windows = nw
            return pred
        pred = {}
        for attr in attrs:
            e = encode(self.tok, attr, rec["title"], None, self.max_len)
            pred[attr] = seq_value(rec["title"], predict_batch(self.model, [e], self.device)[0])
        return pred


def _split(xs: list, n: int) -> list[list]:
    return [xs[i : i + n] for i in range(0, len(xs), n)]


# ---------------------------------------------------------------- training (4.3)
def train(train_records: list[dict], dev_records: list[dict], schema: dict, cfg: Config, out_dir: Path,
          device: torch.device, log=print) -> dict:
    """Fine-tune with early stopping on dev micro-F1 (exact, schema protocol); best epoch saved to
    out_dir. Returns a history dict (per-epoch loss / dev scores, wall time, peak MPS memory)."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    from src import eval as ev

    set_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(
        cfg.model_dir, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)},
    ).to(device)
    if cfg.grad_ckpt:
        model.gradient_checkpointing_enable()
    v2 = cfg.mode == "title+desc"
    seqs = build_windows(train_records, schema, tok, cfg) if v2 else build_sequences(train_records, schema, tok, cfg.max_len)
    n_pos = sum(any(l == B for l in s["labels"]) for s in seqs)
    lens = sorted(len(s["input_ids"]) for s in seqs)
    log(f"train sequences: {len(seqs)} ({n_pos} with a span); dev products: {len(dev_records)}; "
        f"token length p50/max {lens[len(lens) // 2]}/{lens[-1]}")
    n_batches = math.ceil(len(seqs) / cfg.batch_size)
    steps_per_epoch = math.ceil(n_batches / cfg.grad_accum)
    total = steps_per_epoch * cfg.epochs
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_frac * total), total)
    rng = random.Random(cfg.seed)
    hist = {"epochs": [], "n_train_sequences": len(seqs), "n_positive_sequences": n_pos,
            "steps_per_epoch": steps_per_epoch}
    best_f1, best_epoch, bad = -1.0, 0, 0
    peak_mps = 0.0
    t_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = list(range(len(seqs)))
        rng.shuffle(order)
        batches = [order[i : i + cfg.batch_size] for i in range(0, len(order), cfg.batch_size)]
        if v2:  # length-bucketed batches: sort inside 50-batch chunks, then shuffle the batches
            chunk = cfg.batch_size * 50
            batches = [b for i in range(0, len(order), chunk)
                       for b in _split(sorted(order[i : i + chunk], key=lambda j: len(seqs[j]["input_ids"])), cfg.batch_size)]
            rng.shuffle(batches)
        t0, tot_loss = time.perf_counter(), 0.0
        for step in range(steps_per_epoch):
            group = batches[step * cfg.grad_accum : (step + 1) * cfg.grad_accum]
            n_seq = sum(len(b) for b in group)
            step_loss = 0.0
            for b in group:
                loss = model(**collate([seqs[j] for j in b], device)).loss
                (loss * len(b) / n_seq).backward() if cfg.grad_accum > 1 else loss.backward()
                step_loss += loss.item() * len(b) / n_seq
                if device.type == "mps":
                    peak_mps = max(peak_mps, torch.mps.driver_allocated_memory() / 1e6)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            tot_loss += step_loss
            if v2 and device.type == "mps":
                torch.mps.empty_cache()
            if device.type == "mps" and step % 20 == 0:
                peak_mps = max(peak_mps, torch.mps.driver_allocated_memory() / 1e6)
            if step % 100 == 0:
                log(f"epoch {epoch} step {step}/{steps_per_epoch} loss {step_loss:.4f}")
        train_s = time.perf_counter() - t0
        preds = predict_records(model, dev_records, schema, tok, device, cfg.eval_batch_size,
                                cfg if v2 else cfg.max_len)
        sc = {m: ev.score(dev_records, preds, m)["overall"] for m in ("exact", "fuzzy")}
        row = {"epoch": epoch, "train_loss": tot_loss / steps_per_epoch, "epoch_train_s": train_s,
               **{f"dev_{m}_{k}": sc[m][k] for m in sc for k in ("precision", "recall", "f1")}}
        hist["epochs"].append(row)
        log(json.dumps(row))
        if row["dev_exact_f1"] > best_f1:
            best_f1, best_epoch, bad = row["dev_exact_f1"], epoch, 0
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            hist["best_dev_preds"] = preds
        else:
            bad += 1
            if bad >= cfg.patience:
                log(f"early stop after epoch {epoch} (best epoch {best_epoch})")
                break
    if device.type == "mps":
        peak_mps = max(peak_mps, torch.mps.driver_allocated_memory() / 1e6)
    hist |= {"best_epoch": best_epoch, "best_dev_exact_f1": best_f1, "epochs_run": len(hist["epochs"]),
             "train_wall_s": time.perf_counter() - t_start, "peak_mps_driver_mb": peak_mps}
    return hist
