"""Open the project database in DuckDB's browser UI, to look around and run SQL.

How it works, in plain words:
1. Open an empty in-memory database and attach data/fpl.duckdb READ-ONLY,
   so nothing you do in the UI can change or break the real data.
2. Start DuckDB's UI (it opens http://localhost:4213 in your browser).
   The first start downloads the UI extension once. Your data stays on
   this laptop; only the page itself is loaded from DuckDB's website.
3. Keep running until you press Enter (or Ctrl+C) in the terminal.

While the UI is open, the loaders can't write to the database: DuckDB lets
one program write, or several read, but not both at once. Close the UI
before running `fpl_copilot.current_season` or `fpl_copilot.history`.

Run from the project folder:  uv run python -m fpl_copilot.db_ui
"""

from __future__ import annotations

import duckdb

from fpl_copilot.config import settings


def main() -> None:
    """Start the UI on the project database and wait until the user stops it."""
    con = duckdb.connect()  # in-memory: the UI keeps its own notebooks here
    con.execute(f"ATTACH '{settings.db_path.as_posix()}' AS fpl (READ_ONLY)")
    con.execute("USE fpl")
    con.execute("CALL start_ui()")
    print("DuckDB UI at http://localhost:4213 (database: fpl, read-only)")
    try:
        input("Press Enter here to stop... ")
    except KeyboardInterrupt:
        pass
    finally:
        con.close()


if __name__ == "__main__":
    main()
