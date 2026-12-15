"""Qwen3-0.6B + LoRA.

    python scripts/run_qwen_lora.py train                      # 5.1-5.2: PEFT LoRA on MPS, inside the GPU lock
    python scripts/run_qwen_lora.py export                     # 5.3: adapter -> GGUF (convert_lora_to_gguf.py)
    python scripts/run_qwen_lora.py parity [--n 20]            # GGUF vs HF+PEFT outputs on dev products
    python scripts/run_qwen_lora.py predict --split dev|test   # 5.4 (test: exactly ONE run, guarded)

WDC-PAVE flags (additive): train/export/predict --dataset wdc-pave|wdc-pave-norm [--input title|title+desc]
    train: no truncation (max_len = prompts_wdc.MAX_LEN_V2, asserted), defaults batch 2 x accum 8 = 16 + gradient checkpointing.

Phase 8 (learning curve) flags, all optional and additive (defaults = the Wave 3 run):
    train  --train-ids ids.json --out-dir models/lc/<run>/peft --log-name <run>_train.json --min-steps 60
    export --peft-dir models/lc/<run>/peft --outfile models/lc/<run>/adapter.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.helpers import data  # noqa: E402
from src.helpers import prompts as P  # noqa: E402
from src.helpers import prompts_wdc as PW  # noqa: E402
from src.helpers.gpu_lock import gpu_lock  # noqa: E402
from src.methods import qwen_lora as QL  # noqa: E402
from src.helpers.timing import PeakRSS  # noqa: E402

LOG_DIR = ROOT / "results" / "logs"
GGUF_ADAPTER = QL.ADAPTER_DIR / "qwen_lora_adapter.gguf"
PEFT_DIR = QL.ADAPTER_DIR / "peft"


def _train_records(ids_path: str | None, dataset: str = "oa-mine") -> list[dict]:
    """Training records: train_minus_dev (default) or the ids listed in a JSON file (Phase 8)."""
    if not ids_path:
        return data.load_partition("train_minus_dev", dataset)
    ids = json.loads(Path(ids_path).read_text())
    by_id = {r["id"]: r for split in ("train", "train_0.2") for r in data.load_split(split)}
    dev = data.load_dev_ids()
    if set(ids) & dev:
        raise SystemExit("training ids overlap the frozen dev split")
    return [by_id[i] for i in ids]


def train(args) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(QL.SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    tok = AutoTokenizer.from_pretrained(QL.HF_MODEL)
    ds = args.dataset
    wdc = data.is_wdc(ds)
    schema = data.load_schema(ds)
    peft_dir = Path(args.out_dir) if args.out_dir else (QL.ADAPTER_DIR_WDC[ds] / "peft" if wdc else PEFT_DIR)
    if wdc:
        args.max_len = args.max_len or PW.MAX_LEN_V2
        if args.log_name == "qwen_lora_train.json":
            args.log_name = "wdc_qwen_lora_train" + ("_norm" if ds == "wdc-pave-norm" else "") + ".json"
        build = lambda r: QL.build_example_v2(tok, r, schema, ds, args.max_len, args.input)  # noqa: E731
    else:
        args.max_len = args.max_len or 512
        build = lambda r: QL.build_example(tok, r, schema, args.max_len)  # noqa: E731
    train_recs = _train_records(args.train_ids, ds)
    tr = [build(r) for r in train_recs]
    dv = [build(r) for r in data.load_partition("dev", ds)]
    lens = sorted(len(e["input_ids"]) for e in tr)
    stats = {"n_train": len(tr), "n_dev": len(dv), "len_mean": sum(lens) / len(lens), "len_p95": lens[int(.95 * len(lens))],
             "len_max": lens[-1], "max_len": args.max_len, "n_truncated": 0 if wdc else sum(len(e["input_ids"]) >= args.max_len for e in tr),
             "dataset": ds, "dev_len_max": max(len(e["input_ids"]) for e in dv)}
    print("data", stats, flush=True)

    eff = args.effective_batch
    steps_per_epoch = (len(tr) + eff - 1) // eff
    epochs = max(args.epochs, -(-args.min_steps // steps_per_epoch))  # Phase 8: >= min_steps optimizer steps
    with gpu_lock(f"qwen_lora train {args.log_name}") as lk, PeakRSS() as mem:
        model = AutoModelForCausalLM.from_pretrained(QL.HF_MODEL, torch_dtype=dtype).to(device)
        if args.grad_ckpt:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        cfg = LoraConfig(target_modules=QL.TARGET_MODULES, task_type="CAUSAL_LM", **QL.LORA)
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        accum = args.batch_size and eff // args.batch_size
        total = steps_per_epoch * epochs
        warm = max(1, int(0.03 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
        peak = 0.0

        def mps_mb():
            return torch.mps.driver_allocated_memory() / 2**20 if device == "mps" else 0.0

        inner = model.base_model.model  # Qwen3ForCausalLM under the PEFT wrapper

        def loss_fn(b, reduction="mean"):
            # lm_head only on assistant positions: avoids materialising full-vocab logits for prompt tokens
            h = inner.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
            lab = b["labels"][:, 1:]
            sel = lab != -100
            logits = inner.lm_head(h[:, :-1][sel]).float()
            return torch.nn.functional.cross_entropy(logits, lab[sel], reduction=reduction), int(sel.sum())

        @torch.no_grad()
        def dev_loss() -> float:
            model.eval()
            tot = n = 0
            for i in range(0, len(dv), 8):
                b = {k: v.to(device) for k, v in QL.collate(dv[i:i + 8], tok.pad_token_id).items()}
                l, c = loss_fn(b, "sum")
                tot += l.item()
                n += c
            model.train()
            return tot / n

        curve, best = [], (float("inf"), -1)
        t0 = time.perf_counter()
        step = 0
        model.train()
        curve.append({"step": 0, "epoch": 0.0, "dev_loss": dev_loss()})
        print(curve[-1], flush=True)
        for ep in range(epochs):
            order = QL.shuffled(len(tr), ep)
            run_loss, run_n = 0.0, 0
            for s in range(steps_per_epoch):
                chunk = order[s * eff:(s + 1) * eff]
                for j in range(0, len(chunk), args.batch_size):
                    mb = [tr[i] for i in chunk[j:j + args.batch_size]]
                    b = {k: v.to(device) for k, v in QL.collate(mb, tok.pad_token_id).items()}
                    loss, _ = loss_fn(b)
                    (loss * len(mb) / len(chunk)).backward()
                    run_loss += loss.item() * len(mb)
                    run_n += len(mb)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if device == "mps":
                    torch.mps.empty_cache()
                step += 1
                peak = max(peak, mps_mb())
                if step % 10 == 0:
                    print(f"step {step}/{total} ep {step / steps_per_epoch:.2f} "
                          f"train_loss {run_loss / run_n:.4f} lr {sched.get_last_lr()[0]:.2e}", flush=True)
                    curve.append({"step": step, "epoch": step / steps_per_epoch, "train_loss": run_loss / run_n})
                    run_loss, run_n = 0.0, 0
                if step % 40 == 0 or s == steps_per_epoch - 1:
                    dl = dev_loss()
                    curve.append({"step": step, "epoch": step / steps_per_epoch, "dev_loss": dl})
                    print(f"  dev_loss {dl:.4f} (step {step})", flush=True)
                    if s == steps_per_epoch - 1:
                        model.save_pretrained(peft_dir / f"epoch{ep + 1}")
                        if dl < best[0]:
                            best = (dl, ep + 1)
        train_s = time.perf_counter() - t0
        model.save_pretrained(peft_dir / "last")
    best_dir = peft_dir / f"epoch{best[1]}"
    import shutil
    if peft_dir.joinpath("final").exists():
        shutil.rmtree(peft_dir / "final")
    shutil.copytree(best_dir, peft_dir / "final")
    log = {"stats": stats, "dtype": str(dtype), "device": device, "grad_ckpt": args.grad_ckpt, "lr": args.lr,
           "epochs": epochs, "epochs_configured": args.epochs, "min_steps": args.min_steps, "optimizer_steps": step,
           "steps_per_epoch": steps_per_epoch, "train_ids": args.train_ids, "out_dir": str(peft_dir), "batch": args.batch_size, "accum": accum, "effective_batch": eff, "seed": QL.SEED,
           "lora": QL.LORA, "targets": QL.TARGET_MODULES, "train_s": round(train_s, 1), "peak_mps_mb": round(peak, 1),
           "peak_rss_mb": round(mem.peak_mb, 1), "gpu_lock_wait_s": round(lk.wait_s, 2),
           "best_epoch": best[1], "best_dev_loss": best[0], "curve": curve}
    (LOG_DIR / args.log_name).write_text(json.dumps(log, indent=2) + "\n")
    print("done", {k: v for k, v in log.items() if k != "curve"}, flush=True)


def wdc_adapter_paths(dataset: str) -> tuple[Path, Path]:
    d = QL.ADAPTER_DIR_WDC[dataset]
    return d / "peft", d / "qwen_lora_adapter.gguf"


def export(args) -> None:
    """Preferred route: convert_lora_to_gguf.py -> GGUF adapter applied to the shared Q6_K base."""
    env = dict(os.environ, PYTHONPATH=str(QL.LLAMA_CPP / "gguf-py"))
    wdc_peft, wdc_gguf = wdc_adapter_paths(args.dataset) if data.is_wdc(args.dataset) else (PEFT_DIR, GGUF_ADAPTER)
    outfile = Path(args.outfile) if args.outfile else wdc_gguf
    peft_dir = Path(args.peft_dir) if args.peft_dir else wdc_peft
    cmd = [sys.executable, str(QL.LLAMA_CPP / "convert_lora_to_gguf.py"), "--base", str(QL.HF_MODEL),
           "--outtype", "f16", "--outfile", str(outfile), str(peft_dir / "final")]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, env=env)
    print(f"adapter {outfile} {outfile.stat().st_size / 1e6:.2f} MB")


def parity(args) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.methods import qwen_base as QB

    schema = data.load_schema()
    recs = data.load_partition("dev")[:args.n]
    tok = AutoTokenizer.from_pretrained(QL.HF_MODEL)
    with gpu_lock("qwen_lora parity"):
        runner = QB.QwenRunner(lora_path=GGUF_ADAPTER)
        g_rows = [runner.predict(r, schema[r["category"]], None, "zs") for r in recs]
        del runner
        model = AutoModelForCausalLM.from_pretrained(QL.HF_MODEL, torch_dtype=torch.float32).to("mps")
        model = PeftModel.from_pretrained(model, PEFT_DIR / "final").eval()
        h_preds = []
        for r in recs:
            prompt = P.build_prompt(r["category"], schema[r["category"]], r["title"])
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("mps")
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=P.GEN_KWARGS["max_tokens"], do_sample=False,
                                     eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
            text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            h_preds.append((text, P.parse_output(text, schema[r["category"]])["pred"]))
    same = sum(g["pred"] == h[1] for g, h in zip(g_rows, h_preds))
    same_raw = sum(g["raw_output"].strip() == h[0].strip() for g, h in zip(g_rows, h_preds))
    diffs = [{"id": g["id"], "gguf": g["pred"], "hf": h[1]} for g, h in zip(g_rows, h_preds) if g["pred"] != h[1]]
    res = {"route": "convert_lora_to_gguf.py (f16 adapter) on shared Q6_K base", "n": len(recs),
           "identical_pred": same, "identical_pred_rate": same / len(recs), "identical_raw": same_raw, "diffs": diffs[:10]}
    (LOG_DIR / "qwen_lora_parity.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=2, ensure_ascii=False))


def predict(args) -> None:
    from scripts.run_qwen_base import run
    gguf = wdc_adapter_paths(args.dataset)[1] if data.is_wdc(args.dataset) else GGUF_ADAPTER
    run("zs", args.split, args.n, lora_path=gguf, method="qwen_lora", dataset=args.dataset, input_mode=args.input)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--dataset", choices=("oa-mine", "wdc-pave", "wdc-pave-norm"), default="oa-mine")
        sp.add_argument("--input", choices=("title", "title+desc"), default="title+desc")

    t = sub.add_parser("train")
    common(t)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--max-len", type=int, default=None, help="default 512 (oa-mine) / prompts_wdc.MAX_LEN_V2 (WDC)")
    t.add_argument("--effective-batch", type=int, default=16)
    t.add_argument("--bf16", action="store_true")
    t.add_argument("--grad-ckpt", action="store_true")
    t.add_argument("--train-ids", default=None, help="JSON list of train/train_0.2 record ids (default: train_minus_dev)")
    t.add_argument("--out-dir", default=None, help=f"PEFT output dir (default {PEFT_DIR})")
    t.add_argument("--log-name", default="qwen_lora_train.json", help="log file name under results/logs/")
    t.add_argument("--min-steps", type=int, default=0, help="raise epochs until >= this many optimizer steps")
    t.set_defaults(f=train)
    e = sub.add_parser("export")
    common(e)
    e.add_argument("--peft-dir", default=None)
    e.add_argument("--outfile", default=None)
    e.set_defaults(f=export)
    p = sub.add_parser("parity")
    p.add_argument("--n", type=int, default=20)
    p.set_defaults(f=parity)
    q = sub.add_parser("predict")
    common(q)
    q.add_argument("--split", choices=("dev", "test"), required=True)
    q.add_argument("--n", type=int, default=None)
    q.set_defaults(f=predict)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
