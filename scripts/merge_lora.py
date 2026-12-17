"""Merge the LoRA adapter into Qwen2.5-1.5B-Instruct and save a plain Hugging Face model.

    python scripts/merge_lora.py            # -> checkpoints/sathi/merged

The merged folder is what llama.cpp's convert_hf_to_gguf.py reads (see scripts/make_gguf.ps1).
Merging on the CPU in fp32 then saving bf16 avoids any rounding from merging in half precision.
"""

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from sql_sathi.paths import CHECKPOINTS

BASE = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    out = CHECKPOINTS / "sathi" / "merged"
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, str(CHECKPOINTS / "sathi" / "final")).merge_and_unload()
    model = model.to(torch.bfloat16)
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE).save_pretrained(out)
    print(f"merged model written to {out}", flush=True)


if __name__ == "__main__":
    main()
