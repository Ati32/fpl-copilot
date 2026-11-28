"""FPL Copilot: a personal Fantasy Premier League assistant.

Modules:
    config   - settings (team ID, database path, API address) in one place
    fpl_api  - small, polite client for the public FPL API
    ingest   - downloads API data and saves it into the DuckDB file
    queries  - read-only SQL used by the Streamlit app
"""
