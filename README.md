# SQL-Sathi

[![ci](https://github.com/FlameBLIZZard/sql-sathi/actions/workflows/ci.yml/badge.svg)](https://github.com/FlameBLIZZard/sql-sathi/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small open LLM (Qwen2.5-1.5B-Instruct) fine-tuned with LoRA for text-to-SQL on Spider,
scored by **execution accuracy**: the predicted SQL is run on the real Spider SQLite
database and its result compared with the gold query's result.

> **Status:** evaluation harness and base-model baselines done; LoRA fine-tune in progress.

## Baselines (Spider dev, 1,034 questions, 20 databases never seen in training)

| Model | Execution accuracy |
|---|---|
| Qwen2.5-1.5B-Instruct, zero-shot | 52.0% |
| Qwen2.5-1.5B-Instruct, 3-shot | 47.6% |

Full results, with the fine-tuned model, error analysis and how to reproduce them, follow
once training finishes.

## License

Code: MIT. Spider: CC BY-SA 4.0.
