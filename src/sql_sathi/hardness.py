"""Spider's difficulty levels (easy / medium / hard / extra), following the counting
rules of Spider's official evaluation script, computed from a sqlglot parse."""

from sql_sathi.sqlparse_util import shape


def hardness(sql: str) -> str:
    s = shape(sql)
    if not s.parsed:
        return "extra"
    comp1 = (int(s.where) + int(s.group_by > 0) + int(s.order_by) + int(s.limit)
             + max(0, s.n_table_refs - 1) + int(s.where_or) + int(s.like))
    comp2 = s.n_subqueries + s.set_ops
    others = (int(len(s.aggs) > 1) + int(s.n_select > 1) + int(s.n_where_conds > 1)
              + int(s.group_by > 1))
    if comp1 <= 1 and others == 0 and comp2 == 0:
        return "easy"
    if (others <= 2 and comp1 <= 1 and comp2 == 0) or (comp1 <= 2 and others < 2 and comp2 == 0):
        return "medium"
    if ((others > 2 and comp1 <= 2 and comp2 == 0) or (2 < comp1 <= 3 and others <= 2 and comp2 == 0)
            or (comp1 <= 1 and others == 0 and comp2 <= 1)):
        return "hard"
    return "extra"
