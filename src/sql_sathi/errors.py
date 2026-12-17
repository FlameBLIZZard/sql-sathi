"""Sort wrong predictions into error types by comparing the parsed predicted query with
the gold one. The first rule that applies wins, in this order:

1. schema    - the query fails with "no such table/column": it named something that is not there
2. invalid   - any other failure (syntax error, timeout)
3. nesting   - gold uses a subquery or UNION/INTERSECT/EXCEPT and the prediction does not, or the reverse
4. joins     - a different set of tables or number of joins
5. aggregation - different aggregate functions, GROUP BY or HAVING
6. conditions  - different WHERE conditions or literal values
7. select    - different selected columns
8. ordering  - different ORDER BY or LIMIT
9. other     - parses alike but the results still differ
"""

from sql_sathi.sqlparse_util import shape

LEVELS = ["easy", "medium", "hard", "extra"]
CATEGORIES = ["schema", "invalid", "nesting", "joins", "aggregation", "conditions", "select", "ordering", "other"]


def categorize(pred: str, gold: str, reason: str) -> str:
    if reason.startswith("pred_error"):
        r = reason.lower()
        return "schema" if ("no such column" in r or "no such table" in r or "ambiguous" in r) else "invalid"
    p, g = shape(pred), shape(gold)
    if not p.parsed:
        return "invalid"
    if (p.n_subqueries + p.set_ops > 0) != (g.n_subqueries + g.set_ops > 0) or p.set_ops != g.set_ops:
        return "nesting"
    if p.tables != g.tables or p.n_table_refs != g.n_table_refs:
        return "joins"
    if p.aggs != g.aggs or (p.group_by > 0) != (g.group_by > 0) or p.having != g.having:
        return "aggregation"
    if p.n_where_conds != g.n_where_conds or p.literals != g.literals:
        return "conditions"
    if p.select_cols != g.select_cols or p.n_select != g.n_select:
        return "select"
    if p.order_by != g.order_by or p.limit != g.limit:
        return "ordering"
    return "other"
