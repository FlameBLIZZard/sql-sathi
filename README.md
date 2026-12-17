# SQL-Sathi

[![ci](https://github.com/FlameBLIZZard/sql-sathi/actions/workflows/ci.yml/badge.svg)](https://github.com/FlameBLIZZard/sql-sathi/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small open LLM (Qwen2.5-1.5B-Instruct) fine-tuned with LoRA to turn English questions into SQL.
It is scored by **execution accuracy**: each predicted query runs on the real Spider SQLite
database and its result is compared with the result of the gold query.

**Model (LoRA adapter):** https://huggingface.co/AdityaBhoite/sql-sathi-qwen2.5-1.5b-lora

## Result

Spider dev: 1,034 questions over 20 databases that never appear in training.

| Model | Execution accuracy |
|---|---|
| Qwen2.5-1.5B-Instruct, zero-shot | 52.0% (538) |
| Qwen2.5-1.5B-Instruct, 3-shot | 47.6% (492) |
| **SQL-Sathi (LoRA, 2 epochs)** | **68.6% (709)** |

![Execution accuracy by difficulty, base vs fine-tuned](results/accuracy_by_difficulty.png)

| Difficulty (Spider rules) | Questions | Base, zero-shot | SQL-Sathi |
|---|---|---|---|
| easy | 246 | 66.7% | 86.6% |
| medium | 444 | 55.6% | 71.2% |
| hard | 185 | 43.8% | 58.9% |
| extra hard | 159 | 28.9% | 44.6% |

Fine-tuning fixed 227 questions the base model got wrong and broke 56 it had right.
The checkpoint to report (the final one, after 2 epochs) was fixed before scoring;
no other checkpoint was scored on dev.

### GGUF builds (llama.cpp / Ollama)

The adapter merged into the base model (`scripts/merge_lora.py`), converted with llama.cpp b13418 and quantized,
then rescored on the same 1,034 questions with llama-server, zero-shot and greedy (`scripts/score_ggufs.sh`):

| Build | Size | Execution accuracy |
|---|---|---|
| PyTorch bf16 (reference) | 3.1 GB | 68.6% (709) |
| GGUF bf16 (no quantization) | 3.1 GB | 67.7% (700) |
| GGUF Q8_0 | 1.65 GB | 68.0% (703) |
| GGUF Q4_K_M | 0.99 GB | 67.0% (693) |

Q4_K_M keeps 98.6% of Q8_0's accuracy at 60% of its size. The GGUF files are on
[Hugging Face](https://huggingface.co/AdityaBhoite/sql-sathi-qwen2.5-1.5b-lora).

### Where the errors are

Each wrong answer is put in one category by comparing the structure of the predicted and gold
queries (parsed with sqlglot), in the order below: the first difference found wins.

| Error type | Base, zero-shot | SQL-Sathi |
|---|---|---|
| invalid SQL (does not run) | 15 | 3 |
| schema: wrong tables or columns | 235 | 144 |
| nesting: subquery / set operation missing or extra | 87 | 26 |
| joins: wrong number of joins | 75 | 47 |
| aggregation: COUNT/SUM/GROUP BY/HAVING differ | 26 | 21 |
| conditions: WHERE differs | 22 | 32 |
| select: returned columns differ | 20 | 16 |
| other: same structure, different values or order | 16 | 36 |

Choosing the right tables and columns is still the main failure (144 of 325 errors), typically a
join through the wrong table. Nesting errors fell the most (87 to 26). Conditions and "other"
rose: as more queries get the structure right, the remaining errors move to details such as
`!= 3` instead of `<= 3`, or a value spelled differently from the database.

## How it works

1. **Prompt.** A system instruction, the database schema as its `CREATE TABLE` statements read
   from the SQLite file, and the question. The model answers with one SQL query.
2. **Training data.** Spider's 7,000 training questions (140 databases, none shared with dev), each paired with its
   gold query, whitespace normalised. The loss is computed only on the SQL, not the prompt.
3. **LoRA.** Rank 16, alpha 32, dropout 0.05 on all linear layers: 18.5M trainable parameters
   (1.2% of 1.56B). 2 epochs, effective batch 16, learning rate 2e-4 with cosine decay, bf16,
   gradient checkpointing. 96 minutes on one AMD RX 7900 XTX, peak 9.4 GB.
4. **Generation.** Greedy decoding, up to 256 new tokens, adapter merged into the base model.
5. **Scoring.** Both queries run read-only with a 10 s timeout. Results are compared as multisets
   of rows (order matters only when the gold query has `ORDER BY`), allowing a different column
   order and rounding floats to 4 places. Gold against gold scores 1,034 / 1,034.

## Notes and things that went differently from the plan

- **LoRA, not QLoRA.** The plan was 4-bit QLoRA with bitsandbytes. On ROCm under Windows its
  first GPU call hangs, and a 1.5B model fits comfortably in 24 GB in bf16, so plain LoRA was used.
- **3-shot hurt the base model** (52.0% to 47.6%). The extra errors are mostly wrong tables or
  columns (235 to 263) and wrong joins (75 to 94): the examples come from other databases, and
  they seem to pull the model away from the schema it was given.
- **ROCm on Windows workarounds** (all in the scripts): this PyTorch build has no
  `torch.distributed`, which TRL imports, so a stand-in is registered for the one class it needs;
  `USE_HUB_KERNELS=NO` stops transformers from trying to download a kernel; a
  `torch.cuda.synchronize()` before each optimizer step avoids NaN losses.
- The difficulty counts (246 / 444 / 185 / 159) come from my own implementation of Spider's
  rules and are close to the official ones (248 / 446 / 174 / 166).

## Reproduce

```bash
pip install -e ".[train,dev]"          # PyTorch with ROCm or CUDA installed separately
python scripts/check_gold.py           # harness check: gold vs gold = 100%
python scripts/generate.py --name base_0shot
python scripts/generate.py --name base_3shot --shots 3
python scripts/train_lora.py --run sathi
python scripts/generate.py --name sathi --adapter checkpoints/sathi/final
python scripts/eval_exec.py sathi      # writes results/eval_sathi.json
pytest -q                              # 20 tests: scoring rules, timeout, read-only, hardness, error types
```

Spider goes in `data/raw/spider_data/` (from the HAL-9001/spider-databases dataset on Hugging Face).
All predictions, per-question scores and training logs are in `results/`.

## License

Code: MIT. Spider: CC BY-SA 4.0. Base model: Apache 2.0.
