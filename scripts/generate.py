"""Generate SQL for Spider dev with a base model (zero- or few-shot) or a LoRA adapter.

    python scripts/generate.py --name base_0shot --shots 0
    python scripts/generate.py --name base_3shot --shots 3
    python scripts/generate.py --name sathi --adapter checkpoints/sathi/final

Writes results/preds_<name>.jsonl: one line per dev question with the raw reply and the
extracted SQL. Greedy decoding, so results are reproducible.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
# Plain PyTorch kernels: no optional kernels downloaded from the Hub at run time.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sql_sathi import prompts
from sql_sathi.paths import RESULTS, SPIDER

BASE = "Qwen/Qwen2.5-1.5B-Instruct"


def few_shots(k: int, seed: int = 0) -> list[dict]:
    """k training examples from k different databases, picked once with a fixed seed.
    Short schemas only, so the prompt stays a reasonable length."""
    if k == 0:
        return []
    train = json.load(open(SPIDER / "train_spider.json", encoding="utf-8"))
    rng = random.Random(seed)
    rng.shuffle(train)
    out, seen = [], set()
    for ex in train:
        if ex["db_id"] in seen or len(prompts.schema(ex["db_id"])) > 1200:
            continue
        if "JOIN" not in ex["query"].upper() and len(out) == 0:
            continue  # make sure at least one shot shows a join
        out.append(ex)
        seen.add(ex["db_id"])
        if len(out) == k:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=256)
    args = ap.parse_args()

    data = json.load(open(SPIDER / f"{args.split}.json", encoding="utf-8"))
    if args.limit:
        data = data[: args.limit]
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).cuda().eval()
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()

    shots = few_shots(args.shots)
    texts = [
        tok.apply_chat_template(prompts.messages(ex["db_id"], ex["question"], shots),
                                tokenize=False, add_generation_prompt=True)
        for ex in data
    ]
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # similar lengths per batch
    replies: dict[int, str] = {}
    t0 = time.time()
    for b in range(0, len(order), args.batch):
        idx = order[b : b + args.batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for i, seq in zip(idx, out[:, enc["input_ids"].shape[1]:]):
            replies[i] = tok.decode(seq, skip_special_tokens=True)
        print(f"{b + len(idx)}/{len(order)} {time.time() - t0:.0f}s", flush=True)

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"preds_{args.name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for i, ex in enumerate(data):
            f.write(json.dumps({
                "i": i, "db_id": ex["db_id"], "question": ex["question"], "gold": ex["query"],
                "reply": replies[i], "pred": prompts.extract_sql(replies[i]),
            }, ensure_ascii=False) + "\n")
    meta = {"name": args.name, "model": BASE, "adapter": args.adapter, "shots": args.shots,
            "shot_ids": [s["question"] for s in shots], "n": len(data),
            "seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(0)}
    (RESULTS / f"preds_{args.name}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {path} in {meta['seconds']}s", flush=True)
    os._exit(0)  # ROCm on Windows can hang at interpreter exit


if __name__ == "__main__":
    main()
