"""Small structural summary of a SQL query, via sqlglot (SQLite dialect)."""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp


@dataclass
class Shape:
    parsed: bool
    tables: set[str] = field(default_factory=set)
    n_table_refs: int = 0
    n_subqueries: int = 0
    set_ops: int = 0
    aggs: list[str] = field(default_factory=list)
    group_by: int = 0
    having: bool = False
    where: bool = False
    n_where_conds: int = 0
    where_or: bool = False
    like: bool = False
    order_by: bool = False
    limit: bool = False
    n_select: int = 0
    select_cols: set[str] = field(default_factory=set)
    literals: set[str] = field(default_factory=set)


def _conds(e: exp.Expression | None) -> int:
    if e is None:
        return 0
    if isinstance(e, (exp.And, exp.Or)):
        return _conds(e.left) + _conds(e.right)
    if isinstance(e, exp.Paren):
        return _conds(e.this)
    return 1


def shape(sql: str) -> Shape:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return Shape(parsed=False)
    if tree is None:
        return Shape(parsed=False)
    s = Shape(parsed=True)
    s.set_ops = len(list(tree.find_all(exp.Union, exp.Intersect, exp.Except)))
    selects = list(tree.find_all(exp.Select))
    s.n_subqueries = max(0, len(selects) - 1 - s.set_ops)
    top = tree if isinstance(tree, exp.Select) else (selects[0] if selects else None)
    s.tables = {t.name.lower() for t in tree.find_all(exp.Table)}
    s.aggs = sorted(type(a).__name__.lower() for a in tree.find_all(exp.AggFunc))
    s.literals = {str(l.this).lower() for l in tree.find_all(exp.Literal)}
    if top is not None:
        frm = top.args.get("from_") or top.args.get("from")
        s.n_table_refs = (1 if frm else 0) + len(top.args.get("joins") or [])
        g = top.args.get("group")
        s.group_by = len(g.expressions) if g else 0
        s.having = top.args.get("having") is not None
        w = top.args.get("where")
        s.where = w is not None
        s.n_where_conds = _conds(w.this) if w else 0
        s.where_or = bool(w and list(w.find_all(exp.Or)))
        s.like = bool(w and list(w.find_all(exp.Like)))
        s.order_by = top.args.get("order") is not None
        s.limit = top.args.get("limit") is not None
        s.n_select = len(top.expressions)
        s.select_cols = {c.name.lower() for e in top.expressions for c in e.find_all(exp.Column)}
    return s
