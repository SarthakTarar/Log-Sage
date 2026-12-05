"""Validation and scoping for the agent's read-only SQL tool.

Three layers of defence, so one mistake can't let the LLM change data:
  1. This validator (sqlglot AST): exactly one SELECT statement, only the `log_events` table, no
     schema-qualified names, no SELECT ... INTO, no dangerous functions.
  2. Scoping: the query is wrapped so `log_events` is a CTE filtered to the current log set, and an
     outer LIMIT caps the rows returned.
  3. The database: it runs as `logsage_reader` (SELECT-only grant, read-only transactions, 5 s timeout).
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

ALLOWED_TABLES = {"log_events"}
LOG_EVENTS_COLUMNS = {"event_id", "log_set", "line_no", "ts", "level", "component", "host", "message",
                      "template_id", "template", "raw"}
DENIED_FUNCTION_PREFIXES = ("pg_", "lo_", "dblink", "set_config", "current_setting", "query_to_xml",
                            "xpath", "copy", "txid_", "nextval", "setval")
MAX_ROWS = 100


class UnsafeSQLError(ValueError):
    pass


def validate_sql(sql: str) -> str:
    sql = (sql or "").strip().rstrip(";").strip()
    if not sql:
        raise UnsafeSQLError("Empty query.")
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQLError(f"Could not parse SQL: {str(e).splitlines()[0]}") from e
    if len(statements) != 1:
        raise UnsafeSQLError("Only a single SELECT statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, exp.Select | exp.Union | exp.Intersect | exp.Except):
        raise UnsafeSQLError(f"Only SELECT queries are allowed (got {tree.key.upper()}).")

    forbidden = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command,
                 exp.Into, exp.Merge, exp.TruncateTable, exp.Grant)
    for node in tree.walk():
        if isinstance(node, forbidden):
            raise UnsafeSQLError(f"{node.key.upper()} is not allowed in read-only queries.")
        if isinstance(node, exp.Lock):
            raise UnsafeSQLError("Locking clauses (FOR UPDATE/SHARE) are not allowed.")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if table.args.get("db") or table.args.get("catalog"):
            raise UnsafeSQLError("Schema-qualified table names are not allowed; query `log_events`.")
        if name not in ALLOWED_TABLES and name not in cte_names:
            raise UnsafeSQLError(f"Table `{table.name}` is not allowed. Only `log_events` can be queried.")

    for fn in tree.find_all(exp.Func):
        fname = (fn.sql_name() if not isinstance(fn, exp.Anonymous) else fn.name).lower()
        if fname.startswith(DENIED_FUNCTION_PREFIXES):
            raise UnsafeSQLError(f"Function `{fname}` is not allowed.")
    return repair_sql(tree)


def repair_sql(tree: exp.Expression) -> str:
    """Fix the most common LLM SQL mistake: "ERROR" (a quoted identifier in PostgreSQL) meant as the
    string 'ERROR'. A double-quoted name that isn't a real column, alias or table becomes a string literal."""
    known = set(LOG_EVENTS_COLUMNS)
    known |= {a.alias.lower() for a in tree.find_all(exp.Alias) if a.alias}
    known |= {t.alias_or_name.lower() for t in tree.find_all(exp.Table)}
    known |= {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}

    def fix(node: exp.Expression) -> exp.Expression:
        if (isinstance(node, exp.Column) and not node.table and isinstance(node.this, exp.Identifier)
                and node.this.quoted and node.name.lower() not in known):
            return exp.Literal.string(node.name)
        return node

    return tree.transform(fix).sql(dialect="postgres")


def scope_sql(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Wrap a validated query: `log_events` becomes a CTE limited to one log set, rows are capped.

    The returned SQL has one named parameter, %(log_set)s.
    """
    inner = validate_sql(sql).replace("%", "%%")  # literal % (LIKE '%x%') must not clash with %(log_set)s
    return (
        "WITH log_events AS (SELECT * FROM public.log_events WHERE log_set = %(log_set)s) "
        f"SELECT * FROM ({inner}) AS q LIMIT {int(max_rows)}"
    )
