"""Prompt building. The schema goes into the prompt as the database's own CREATE TABLE
statements, so the model sees table names, column names, types and foreign keys."""

from __future__ import annotations

import re
import sqlite3
from functools import lru_cache

from sql_sathi.paths import db_path

SYSTEM = (
    "You are an expert SQL assistant. Given a SQLite database schema and a question, "
    "write one SQLite query that answers the question. Reply with the SQL only."
)


@lru_cache(maxsize=None)
def schema(db_id: str) -> str:
    con = sqlite3.connect(f"file:{db_path(db_id).as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
    finally:
        con.close()
    out = []
    for (sql,) in rows:
        sql = re.sub(r"[ \t]+", " ", sql.strip())
        sql = re.sub(r"\n\s*\n+", "\n", sql)
        out.append(sql.rstrip(";") + ";")
    return "\n".join(out)


def user_message(db_id: str, question: str) -> str:
    return f"Database schema:\n{schema(db_id)}\n\nQuestion: {question}"


def messages(db_id: str, question: str, shots: list[dict] | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for s in shots or []:
        msgs.append({"role": "user", "content": user_message(s["db_id"], s["question"])})
        msgs.append({"role": "assistant", "content": s["query"]})
    msgs.append({"role": "user", "content": user_message(db_id, question)})
    return msgs


_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    """Pull the SQL out of a model reply (handles code fences and trailing chatter)."""
    m = _FENCE.search(text)
    sql = m.group(1) if m else text
    sql = sql.strip()
    # keep only the first statement
    if ";" in sql:
        sql = sql.split(";")[0]
    return " ".join(sql.split())
