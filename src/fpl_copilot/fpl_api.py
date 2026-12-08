"""Small client for the public FPL API (no login needed).

Every network call in the project goes through `get_json`, so timeouts,
error handling and the polite pause between calls live in one place.
Endpoint reference: ati_fpl_analysis/FPL-endpoints.csv.
"""

from __future__ import annotations

import time
from typing import Any

import requests

from fpl_copilot.config import settings

# A session reuses the same connection for several calls (faster, and kinder
# to the server). The User-Agent says who is calling, without personal details.
_session = requests.Session()
_session.headers["User-Agent"] = "fpl-copilot (personal, non-commercial project)"

# Seconds to wait between calls. Phase 0 makes only 3 calls, but Phase 1 will
# loop over ~700 players, and hammering a free API gets you blocked.
POLITE_PAUSE_S = 0.5


def get_json(path: str) -> Any:
    """Download one FPL endpoint and return the parsed JSON.

    Args:
        path: Endpoint relative to the API root, e.g. "bootstrap-static/"
            or "entry/417642/event/12/picks/". Keep the trailing slash; the
            API redirects without it.

    Returns:
        The decoded JSON: usually a dict, a list for `fixtures/`.

    Raises:
        requests.HTTPError: If the API answers with an error (e.g. 404 for
            picks of a gameweek whose deadline hasn't passed yet).
    """
    url = settings.api_base_url + path
    response = _session.get(url, timeout=settings.request_timeout_s)
    response.raise_for_status()  # turn 4xx/5xx answers into a Python error
    time.sleep(POLITE_PAUSE_S)
    return response.json()


def get_text(url: str, encoding: str = "utf-8") -> str:
    """Download any file by full URL and return it as text.

    Used for the historical CSV files on GitHub (see history.py). Same
    session, timeout and polite pause as `get_json`.

    Args:
        url: Full address, e.g. "https://raw.githubusercontent.com/...csv".
        encoding: How to turn the downloaded bytes into text. The vaastav
            CSVs need "latin-1" (some player names have accents).

    Raises:
        requests.HTTPError: If the server answers with an error (e.g. 404).
    """
    response = _session.get(url, timeout=settings.request_timeout_s)
    response.raise_for_status()
    time.sleep(POLITE_PAUSE_S)
    return response.content.decode(encoding)
