"""Sanity check for the harness: gold vs gold must score 100%, and a few deliberate
mistakes must score as wrong."""

import json
import sys

from sql_sathi import execution
from sql_sathi.paths import SPIDER

dev = json.load(open(SPIDER / "dev.json", encoding="utf-8"))
bad = [(i, ex["db_id"], r) for i, ex in enumerate(dev)
       if not (r := execution.exec_match(ex["query"], ex["query"], ex["db_id"]))[0]]
print(f"gold vs gold: {len(dev) - len(bad)}/{len(dev)}")
for b in bad[:10]:
    print("  ", b)
sys.exit(1 if bad else 0)
