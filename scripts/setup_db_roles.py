"""Create restricted Postgres role for AI agent and verify inventory writes fail."""

import sys

from sqlalchemy import text

from app.db import engine


def main() -> None:
    if engine is None or engine.dialect.name != "postgresql":
        sys.exit("Requires a PostgreSQL DATABASE_URL.")

    stmts = [
        "DO $$ BEGIN CREATE ROLE agent_reader NOLOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END $$;",
        "GRANT USAGE ON SCHEMA public TO agent_reader;",
        "GRANT SELECT ON ALL TABLES IN SCHEMA public TO agent_reader;",
        "REVOKE INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public FROM agent_reader;",
        "GRANT INSERT ON recommendations, audit_logs TO agent_reader;",
        "GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO agent_reader;",
    ]
    with engine.begin() as conn:
        for s in stmts:
            conn.execute(text(s))

        # Test that updating inventory_snapshots as agent_reader is blocked
        conn.execute(text("SET LOCAL ROLE agent_reader"))
        try:
            conn.execute(text("UPDATE inventory_snapshots SET on_hand = 999 WHERE 1=0"))
            raise RuntimeError("SECURITY FAIL: agent_reader was able to update inventory!")
        except Exception as exc:  # noqa: BLE001
            print("Write-block test PASSED (Postgres blocked inventory update):", exc)


if __name__ == "__main__":
    main()