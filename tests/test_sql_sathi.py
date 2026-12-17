import sqlite3

import pytest

from sql_sathi import errors, execution, prompts
from sql_sathi.hardness import hardness


@pytest.fixture
def tiny_db(tmp_path, monkeypatch):
    db = tmp_path / "shop" / "shop.sqlite"
    db.parent.mkdir()
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer(id), amount REAL);
        INSERT INTO customer VALUES (1,'Asha','Pune'),(2,'Ravi','Mumbai'),(3,'Meera','Pune');
        INSERT INTO orders VALUES (1,1,10.0),(2,1,5.5),(3,2,7.25);
        """
    )
    con.close()
    monkeypatch.setattr(execution, "db_path", lambda db_id: tmp_path / db_id / f"{db_id}.sqlite")
    monkeypatch.setattr(prompts, "db_path", lambda db_id: tmp_path / db_id / f"{db_id}.sqlite")
    prompts.schema.cache_clear()
    return "shop"


def test_same_query_matches(tiny_db):
    assert execution.exec_match("SELECT name FROM customer", "SELECT name FROM customer", tiny_db) == (True, "ok")


def test_row_order_ignored_without_order_by(tiny_db):
    ok, _ = execution.exec_match("SELECT name FROM customer ORDER BY name DESC", "SELECT name FROM customer", tiny_db)
    assert ok


def test_row_order_matters_with_order_by(tiny_db):
    ok, reason = execution.exec_match(
        "SELECT name FROM customer ORDER BY name DESC", "SELECT name FROM customer ORDER BY name", tiny_db
    )
    assert not ok and reason == "mismatch"


def test_column_order_ignored(tiny_db):
    ok, _ = execution.exec_match("SELECT city, name FROM customer", "SELECT name, city FROM customer", tiny_db)
    assert ok


def test_duplicates_count(tiny_db):
    ok, _ = execution.exec_match("SELECT DISTINCT city FROM customer", "SELECT city FROM customer", tiny_db)
    assert not ok


def test_float_rounding(tiny_db):
    ok, _ = execution.exec_match("SELECT 7.25000000001", "SELECT amount FROM orders WHERE id = 3", tiny_db)
    assert ok


def test_errors_and_writes_are_wrong(tiny_db):
    ok, reason = execution.exec_match("SELECT nme FROM customer", "SELECT name FROM customer", tiny_db)
    assert not ok and reason.startswith("pred_error") and "no such column" in reason
    ok, reason = execution.exec_match("DELETE FROM customer", "SELECT name FROM customer", tiny_db)
    assert not ok  # database is opened read-only


def test_timeout(tiny_db):
    slow = ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) "
            "SELECT count(*) FROM n")
    res = execution.run(slow, tiny_db, timeout=0.5)
    assert not res.ok and res.error == "timeout"


def test_schema_prompt_and_sql_extraction(tiny_db):
    s = prompts.schema(tiny_db)
    assert "CREATE TABLE customer" in s and "REFERENCES customer(id)" in s
    assert prompts.extract_sql("```sql\nSELECT  *\nFROM customer;\n```\nThis lists all.") == "SELECT * FROM customer"
    assert prompts.extract_sql("SELECT 1; SELECT 2") == "SELECT 1"


@pytest.mark.parametrize(
    "sql,level",
    [
        ("SELECT count(*) FROM singer", "easy"),
        ("SELECT name, country, age FROM singer ORDER BY age DESC", "medium"),
        ("SELECT T2.name FROM a AS T1 JOIN b AS T2 ON T1.id = T2.id WHERE T1.x = 1 ORDER BY T2.y", "hard"),
        ("SELECT name FROM s WHERE id NOT IN (SELECT sid FROM c) AND age > 3 GROUP BY name ORDER BY count(*)", "extra"),
    ],
)
def test_hardness(sql, level):
    assert hardness(sql) == level


@pytest.mark.parametrize(
    "pred,gold,reason,cat",
    [
        ("SELECT nme FROM t", "SELECT name FROM t", "pred_error: no such column: nme", "schema"),
        ("SELECT name FROM t WHERE id IN (SELECT x FROM u)", "SELECT name FROM t", "mismatch", "nesting"),
        ("SELECT t.name FROM t", "SELECT t.name FROM t JOIN u ON t.id = u.id", "mismatch", "joins"),
        ("SELECT count(name) FROM t", "SELECT max(name) FROM t", "mismatch", "aggregation"),
        ("SELECT name FROM t WHERE a = 1", "SELECT name FROM t WHERE a = 2", "mismatch", "conditions"),
        ("SELECT id FROM t", "SELECT name FROM t", "mismatch", "select"),
        ("SELECT name FROM t ORDER BY a", "SELECT name FROM t", "mismatch", "ordering"),
    ],
)
def test_error_categories(pred, gold, reason, cat):
    assert errors.categorize(pred, gold, reason) == cat
