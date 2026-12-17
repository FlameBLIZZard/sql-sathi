"""Execution accuracy: run predicted and gold SQL on the Spider SQLite database and
compare what comes back.

Rules, close to Spider's official execution metric:
- rows are compared as multisets (order ignored) unless the gold query has ORDER BY,
  in which case order must match too;
- columns may come back in a different order (SELECT a, b vs SELECT b, a): every
  column permutation of the prediction is tried;
- floats are rounded to 4 decimals so 2.5 and 2.50000001 match;
- a query that errors or runs longer than the timeout counts as wrong.
"""

from __future__ import annotations

import itertools
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass

from sql_sathi.paths import db_path

TIMEOUT_S = 10.0
MAX_ROWS = 100_000


@dataclass
class ExecResult:
    ok: bool
    rows: list[tuple] | None = None
    error: str | None = None


def run(sql: str, db_id: str, timeout: float = TIMEOUT_S) -> ExecResult:
    uri = f"file:{db_path(db_id).as_posix()}?mode=ro"
    try:
        con = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as e:
        return ExecResult(False, error=f"connect: {e}")
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        if len(rows) > MAX_ROWS:
            return ExecResult(False, error="too many rows")
        return ExecResult(True, rows=[tuple(r) for r in rows])
    except sqlite3.OperationalError as e:
        msg = "timeout" if "interrupted" in str(e) else str(e)
        return ExecResult(False, error=msg)
    except (sqlite3.Error, ValueError, OverflowError) as e:
        return ExecResult(False, error=str(e))
    finally:
        con.close()


def _norm(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, bytes):
        return v.hex()
    return v


def _key(v):
    # sortable key across mixed types
    return (str(type(v)), str(v))


def same_result(pred: list[tuple], gold: list[tuple], ordered: bool) -> bool:
    if len(pred) != len(gold):
        return False
    if not gold:
        return True
    ncol = len(gold[0])
    if any(len(r) != ncol for r in pred):
        return False
    gold_n = [tuple(_norm(v) for v in r) for r in gold]
    pred_n = [tuple(_norm(v) for v in r) for r in pred]
    perms = itertools.permutations(range(ncol)) if ncol <= 6 else [tuple(range(ncol))]
    gold_c = None if ordered else Counter(gold_n)
    for perm in perms:
        cand = [tuple(r[i] for i in perm) for r in pred_n]
        if ordered:
            if cand == gold_n:
                return True
        elif Counter(cand) == gold_c:
            return True
    return False


_ORDER_BY = re.compile(r"\border\s+by\b", re.I)


def exec_match(pred_sql: str, gold_sql: str, db_id: str, gold: ExecResult | None = None) -> tuple[bool, str]:
    """Returns (correct, reason). reason is 'ok', 'pred_error: ...', 'mismatch' or 'gold_error'."""
    gold = gold or run(gold_sql, db_id)
    if not gold.ok:
        return False, f"gold_error: {gold.error}"
    pred = run(pred_sql, db_id)
    if not pred.ok:
        return False, f"pred_error: {pred.error}"
    ordered = bool(_ORDER_BY.search(gold_sql))
    return (True, "ok") if same_result(pred.rows, gold.rows, ordered) else (False, "mismatch")
