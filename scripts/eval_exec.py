"""Score predictions by execution accuracy on Spider dev.

    python scripts/eval_exec.py base_0shot base_3shot sathi

Writes results/eval_<name>.json (overall, by Spider difficulty, by error type) and
results/scored_<name>.jsonl (each question with correct/reason/category).
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

from sql_sathi import errors, execution
from sql_sathi.hardness import hardness
from sql_sathi.paths import RESULTS


def score(name: str) -> dict:
    rows = [json.loads(l) for l in open(RESULTS / f"preds_{name}.jsonl", encoding="utf-8")]
    by_level = defaultdict(lambda: [0, 0])
    cats = Counter()
    reasons = Counter()
    out = []
    for r in rows:
        ok, reason = execution.exec_match(r["pred"], r["gold"], r["db_id"])
        level = hardness(r["gold"])
        by_level[level][0] += ok
        by_level[level][1] += 1
        cat = None if ok else errors.categorize(r["pred"], r["gold"], reason)
        if cat:
            cats[cat] += 1
        reasons[reason.split(":")[0]] += 1
        out.append({**r, "correct": ok, "reason": reason, "hardness": level, "category": cat})
    n = len(rows)
    correct = sum(o["correct"] for o in out)
    res = {
        "name": name,
        "n": n,
        "exec_acc": round(correct / n, 4),
        "correct": correct,
        "by_hardness": {k: {"n": v[1], "acc": round(v[0] / v[1], 4)}
                        for k, v in sorted(by_level.items(), key=lambda kv: errors.LEVELS.index(kv[0]))},
        "error_categories": dict(cats.most_common()),
        "outcomes": dict(reasons.most_common()),
    }
    (RESULTS / f"eval_{name}.json").write_text(json.dumps(res, indent=2))
    with open(RESULTS / f"scored_{name}.jsonl", "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    return res


def main() -> int:
    for name in sys.argv[1:]:
        r = score(name)
        lv = "  ".join(f"{k} {v['acc']:.1%}" for k, v in r["by_hardness"].items())
        print(f"{name}: {r['exec_acc']:.1%} ({r['correct']}/{r['n']})  |  {lv}")
        print(f"   errors: {r['error_categories']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
