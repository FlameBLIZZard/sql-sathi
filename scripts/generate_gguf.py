"""Generate SQL for Spider dev with a GGUF build of SQL-Sathi served by llama.cpp's llama-server.

    llama-server -m models/sql-sathi-1.5b-Q4_K_M.gguf --jinja -ngl 99 -np 8 -c 32768 --port 8090
    python scripts/generate_gguf.py --name gguf_q4_k_m --port 8090
    python scripts/eval_exec.py gguf_q4_k_m

Same prompt (system + CREATE TABLE schema + question, zero-shot) and greedy decoding as
scripts/generate.py, so the scores are comparable with the PyTorch result. Writes
results/preds_<name>.jsonl and results/preds_<name>.meta.json.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from sql_sathi import prompts
from sql_sathi.paths import RESULTS, SPIDER


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=256)
    args = ap.parse_args()

    data = json.load(open(SPIDER / f"{args.split}.json", encoding="utf-8"))
    if args.limit:
        data = data[: args.limit]
    url = f"http://127.0.0.1:{args.port}"
    props = httpx.get(f"{url}/props", timeout=30).json()
    client = httpx.Client(timeout=600)

    def run(ex: dict) -> tuple[str, int]:
        r = client.post(f"{url}/v1/chat/completions", json={
            "messages": prompts.messages(ex["db_id"], ex["question"]),
            "temperature": 0, "top_k": 1, "max_tokens": args.max_new, "seed": 0,
        })
        r.raise_for_status()
        j = r.json()
        return j["choices"][0]["message"]["content"], j["usage"]["completion_tokens"]

    t0 = time.time()
    replies, tokens = [], 0
    with ThreadPoolExecutor(args.workers) as pool:
        for i, (reply, n) in enumerate(pool.map(run, data), 1):
            replies.append(reply)
            tokens += n
            if i % 100 == 0 or i == len(data):
                print(f"{i}/{len(data)} {time.time() - t0:.0f}s", flush=True)
    secs = time.time() - t0

    path = RESULTS / f"preds_{args.name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for i, (ex, reply) in enumerate(zip(data, replies)):
            f.write(json.dumps({
                "i": i, "db_id": ex["db_id"], "question": ex["question"], "gold": ex["query"],
                "reply": reply, "pred": prompts.extract_sql(reply),
            }, ensure_ascii=False) + "\n")
    meta = {"name": args.name, "model_path": props.get("model_path"), "runtime": "llama.cpp llama-server",
            "build": props.get("build_info"), "shots": 0, "n": len(data), "seconds": round(secs, 1),
            "completion_tokens": tokens, "parallel_requests": args.workers}
    (RESULTS / f"preds_{args.name}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {path} in {meta['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
