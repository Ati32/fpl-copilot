"""FPL Copilot: Streamlit app (Phase 0: "My squad" page).

This file is only about what you see on screen. Data loading lives in
src/fpl_copilot/ingest.py and the SQL in src/fpl_copilot/queries.py.

Nothing runs in the background: the API is only called when you press
"Update data" in the sidebar. Start the app with:
    uv run streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from fpl_copilot import queries
from fpl_copilot.config import settings
from fpl_copilot.ingest import run_ingest

st.set_page_config(page_title="FPL Copilot", page_icon="⚽", layout="wide")

# --- Sidebar: the on-demand refresh --------------------------------------
with st.sidebar:
    st.header("Data")
    if st.button("Update data", type="primary", help="Download the latest data from the FPL API"):
        with st.spinner("Downloading from the FPL API..."):
            summary = run_ingest()
        st.success(
            f"Loaded gameweek {summary.gameweek}: {summary.players} players, "
            f"{summary.fixtures} fixtures, {summary.picks} picks."
        )
    if queries.database_ready():
        st.caption(f"Last refresh (UTC): {queries.last_refresh()}")
    st.caption(f"Team ID: {settings.team_id}")

# --- Main page ------------------------------------------------------------
st.title("My squad")

if not queries.database_ready():
    st.info("No data yet. Press **Update data** in the sidebar to download it.")
    st.stop()  # nothing else to show until the first refresh

gameweek = queries.latest_gameweek()
summary = queries.load_gameweek_summary(gameweek)
squad = queries.load_squad(gameweek)

# Headline numbers for the gameweek.
cols = st.columns(5)
cols[0].metric("Gameweek", gameweek)
cols[1].metric("GW points", int(summary.get("points", 0)))
cols[2].metric("Total points", int(summary.get("total_points", 0)))
cols[3].metric("Bank", f"£{summary.get('bank_m', 0):.1f}m")
cols[4].metric("Team value", f"£{summary.get('value_m', 0):.1f}m")
if summary.get("overall_rank"):
    st.caption(f"Overall rank: {int(summary['overall_rank']):,}")
if summary.get("active_chip") and not pd.isna(summary["active_chip"]):
    st.caption(f"Chip played: {summary['active_chip']}")


def add_armband(row: pd.Series) -> str:
    """Show (C) for the captain and (VC) for the vice-captain next to the name."""
    if row["is_captain"]:
        return f"{row['player']} (C)"
    if row["is_vice_captain"]:
        return f"{row['player']} (VC)"
    return row["player"]


squad["player"] = squad.apply(add_armband, axis=1)
display_cols = ["player", "pos", "team", "price_m", "season_pts", "form", "owned_pct", "news"]
column_labels = {
    "price_m": st.column_config.NumberColumn("Price", format="£%.1fm"),
    "season_pts": "Season pts",
    "owned_pct": st.column_config.NumberColumn("Owned", format="%.1f%%"),
}

st.subheader("Starting XI")
st.dataframe(
    squad[squad["slot"] <= 11][display_cols],
    hide_index=True,
    column_config=column_labels,
    width="stretch",  # fill the page width
)
st.subheader("Bench")
st.dataframe(
    squad[squad["slot"] > 11][display_cols],
    hide_index=True,
    column_config=column_labels,
    width="stretch",  # fill the page width
)
