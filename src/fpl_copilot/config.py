"""Project settings in one place: paths, IDs and (later) secrets.

How it works, in plain words:
1. Find the project root (the folder that contains pyproject.toml).
2. Read a `.env` file there, if it exists, into environment variables.
   Variables already set in the real environment are NOT overwritten.
3. Build a frozen `Settings` object from those variables, with defaults.

Every other module imports `settings` from here, so changing the team ID
or the database location never means hunting through the code.
Based on ai_engineering_skill/software-engineering/templates/config.py.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """Return the nearest parent folder that contains `pyproject.toml`.

    Args:
        start: Path to start searching from. Defaults to this file.

    Returns:
        The project root, or the starting folder if none is found.
    """
    here = (start or Path(__file__)).resolve()
    for folder in [here, *here.parents]:
        if (folder / "pyproject.toml").exists():
            return folder
    return here if here.is_dir() else here.parent


def load_dotenv(path: Path) -> None:
    """Copy `KEY=value` lines from a .env file into `os.environ`.

    Blank lines and `#` comments are skipped, surrounding quotes removed,
    and variables that already exist in the environment win over the file.
    """
    if not path.exists():
        return
    # "utf-8-sig" drops the invisible BOM marker that Windows tools (Notepad,
    # PowerShell 5.1) put at the start of UTF-8 files; otherwise the first
    # key would silently be read as "﻿KEY" and never match.
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


ROOT = find_project_root()
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)  # frozen = can't be changed by accident while the app runs
class Settings:
    """Non-secret settings. Each can be overridden by an environment variable."""

    root: Path
    db_path: Path  # the single DuckDB file holding all data
    team_id: int  # your FPL team ("entry") ID
    api_base_url: str  # FPL API address; every endpoint is relative to this
    request_timeout_s: int  # give up on an API call after this many seconds


settings = Settings(
    root=ROOT,
    db_path=ROOT / os.getenv("FPL_DB_PATH", "data/fpl.duckdb"),
    team_id=int(os.getenv("FPL_TEAM_ID", "417642")),
    api_base_url="https://fantasy.premierleague.com/api/",
    request_timeout_s=20,
)


def require_secret(name: str) -> str:
    """Return the secret `name` from the environment, or stop with a clear message.

    Not used in Phase 0; the chat tab (Phase 6) will call
    `require_secret("ANTHROPIC_API_KEY")`.

    Raises:
        RuntimeError: If the variable is missing or empty.
    """
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set. Add it to {ROOT / '.env'} (see .env.example).")
    return value
