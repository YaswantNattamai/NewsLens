"""Create the configured local database if absent, then initialize app tables."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
from storage.db import DATABASE_URL, init_schema


def main():
    params = conninfo_to_dict(DATABASE_URL)
    database = params.get("dbname", "newslens")
    params["dbname"] = "postgres"
    params["connect_timeout"] = 5
    with psycopg.connect(**params, autocommit=True) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (database,)
        ).fetchone()
        if not exists:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
            print(f"Created database: {database}")
        else:
            print(f"Database already exists: {database}")
    init_schema()
    print("Application schema ready.")


if __name__ == "__main__":
    main()
