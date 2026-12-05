-- Runs once when the PostgreSQL container is first created.
-- Tables themselves are created by the app on startup (app/db.py: SCHEMA), so this file only
-- sets up the extension and the read-only role the agent's SQL tool uses.

CREATE EXTENSION IF NOT EXISTS vector;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'logsage_reader') THEN
        CREATE ROLE logsage_reader LOGIN PASSWORD 'logsage_reader';
    END IF;
END
$$;

GRANT CONNECT ON DATABASE logsage TO logsage_reader;
GRANT USAGE ON SCHEMA public TO logsage_reader;
-- The reader may only SELECT from log_events. app/db.py re-applies this grant after it creates the table.
ALTER ROLE logsage_reader SET statement_timeout = '5s';
ALTER ROLE logsage_reader SET default_transaction_read_only = on;
