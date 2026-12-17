"""LoRA fine-tune of Qwen2.5-1.5B-Instruct on Spider train (7,000 questions) with TRL.

    python scripts/train_lora.py --run sathi

The prompt is exactly the zero-shot prompt used for the baseline (system message, schema,
question), and the loss is computed only on the SQL answer. Settings are fixed in advance
(no tuning on Spider dev): LoRA rank 16 on every linear layer, 2 epochs, lr 2e-4 cosine.
The final checkpoint is the one evaluated; Spider dev is never seen during training.

Runs on one AMD RX 7900 XTX (24 GB) under ROCm on Windows, in bf16. 4-bit QLoRA was the
original plan, but bitsandbytes hung on this GPU, and a 1.5B model fits in bf16 anyway.
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
# Plain PyTorch kernels: no optional kernels downloaded from the Hub at run time.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import sys
import types

import torch

try:
    import torch.distributed.tensor  # noqa: F401
except ModuleNotFoundError:
    # The ROCm PyTorch build for Windows ships without torch.distributed's C++ part, but
    # TRL imports DTensor at module level (only to detect FSDP2 sharding, which a single
    # GPU never uses). Give it a stand-in class so the import succeeds.
    stub = types.ModuleType("torch.distributed.tensor")
    stub.DTensor = type("DTensor", (), {})
    sys.modules["torch.distributed.tensor"] = stub

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from sql_sathi import prompts
from sql_sathi.paths import CHECKPOINTS, RESULTS, SPIDER

BASE = "Qwen/Qwen2.5-1.5B-Instruct"


class RocmSync(TrainerCallback):
    """On ROCm for Windows the loss went NaN unless the device is synchronised between
    backward and the optimizer step (found while training LeafLens)."""

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if torch.version.hip:
            torch.cuda.synchronize()


def build_dataset() -> Dataset:
    train = json.load(open(SPIDER / "train_spider.json", encoding="utf-8"))
    rows = []
    for ex in train:
        msgs = prompts.messages(ex["db_id"], ex["question"])
        rows.append({
            "prompt": msgs,
            "completion": [{"role": "assistant", "content": " ".join(ex["query"].split())}],
        })
    return Dataset.from_list(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="sathi")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    ds = build_dataset()
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa")
    out_dir = CHECKPOINTS / args.run
    cfg = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=26,  # about 3% of the 876 steps in 2 epochs
        weight_decay=0.0,
        bf16=True,
        gradient_checkpointing=True,
        max_length=args.max_length,
        completion_only_loss=True,
        logging_steps=20,
        save_strategy="epoch",
        save_total_limit=3,
        report_to="none",
        seed=0,
        dataloader_num_workers=0,
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                         peft_config=lora, callbacks=[RocmSync()])
    n_trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in trainer.model.parameters())
    print(f"trainable {n_trainable:,} of {n_total:,} parameters", flush=True)
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    trainer.save_model(str(out_dir / "final"))
    log = {
        "run": args.run, "base": BASE, "train_examples": len(ds), "epochs": args.epochs,
        "lr": args.lr, "effective_batch": args.batch * args.accum, "max_length": args.max_length,
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": "all-linear"},
        "trainable_params": n_trainable, "total_params": n_total,
        "minutes": round(minutes, 1), "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        "history": trainer.state.log_history,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"train_{args.run}.json").write_text(json.dumps(log, indent=2))
    print(f"done in {minutes:.1f} min, peak {log['peak_gpu_gb']} GB", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
