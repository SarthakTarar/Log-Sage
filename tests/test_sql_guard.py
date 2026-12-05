import pytest

from agent.sql_guard import UnsafeSQLError, scope_sql, validate_sql


@pytest.mark.parametrize("sql", [
    "DELETE FROM log_events",
    "UPDATE log_events SET level = 'X'",
    "INSERT INTO log_events (event_id) VALUES ('x')",
    "DROP TABLE log_events",
    "SELECT 1; DROP TABLE log_events",
    "SELECT * INTO copy FROM log_events",
    "SELECT * FROM pg_user",
    "SELECT * FROM investigations",
    "SELECT * FROM public.log_events",
    "SELECT pg_sleep(10)",
    "SELECT * FROM log_events FOR UPDATE",
    "WITH x AS (DELETE FROM log_events RETURNING *) SELECT * FROM x",
    "COPY log_events TO '/tmp/x'",
    "",
    "not sql at all ((",
])
def test_rejects_non_select(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


def test_allows_selects_and_ctes():
    assert validate_sql("SELECT level, count(*) FROM log_events GROUP BY level;").startswith("SELECT")
    validate_sql("WITH e AS (SELECT * FROM log_events WHERE level = 'ERROR') SELECT component FROM e")


def test_repairs_double_quoted_strings():
    out = validate_sql('SELECT component FROM log_events WHERE level IN ("ERROR", "FATAL")')
    assert "IN ('ERROR', 'FATAL')" in out
    kept = validate_sql('SELECT "component", count(*) AS n FROM log_events GROUP BY "component" ORDER BY "n"')
    assert '"component"' in kept and "'n'" not in kept


def test_scope_wraps_with_log_set_cte_limit_and_escapes_percent():
    sql = scope_sql("SELECT event_id FROM log_events WHERE message LIKE '%fail%'", max_rows=7)
    assert sql.startswith("WITH log_events AS (SELECT * FROM public.log_events WHERE log_set = %(log_set)s)")
    assert sql.endswith("LIMIT 7")
    assert "'%%fail%%'" in sql
