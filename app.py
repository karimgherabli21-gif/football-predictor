import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="wide")
st.title("⚽ Match Analytics & Predictions")

pred_file = DATA / "predictions.json"
if not pred_file.exists():
    st.warning("No predictions yet. Run the daily workflow first.")
    st.stop()

data = json.loads(pred_file.read_text())
comps = data.get("competitions", {})
if not comps:
    st.warning("No competition data yet.")
    st.stop()

st.caption(f"Last updated: {data['updated']}")

ALL = "All leagues"
choice = st.selectbox("League", [ALL] + [f"{v['name']} ({k})" for k, v in comps.items()])
selected = None if choice == ALL else choice.split("(")[-1].rstrip(")")

# Metrics (only for a single league)
if selected:
    bt = comps[selected].get("backtest", {})
    if bt.get("matches"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Backtest matches", bt["matches"])
        c2.metric("Accuracy (1X2)", f"{bt['accuracy']:.0%}")
        c3.metric("Brier score", bt["brier_score"], help="Lower is better. ~0.667 = random guessing")

# Upcoming matches
rows = []
for code, c in comps.items():
    if selected and code != selected:
        continue
    for p in c["predictions"]:
        rows.append({"league": c["name"], **p})

st.subheader("Upcoming matches")
if not rows:
    st.info("No upcoming matches in the next days.")
else:
    preds = pd.DataFrame(rows).sort_values("date")
    preds["date"] = pd.to_datetime(preds["date"]).dt.strftime("%a %d %b %H:%M")
    for col in ("home_win", "draw", "away_win", "over_2_5"):
        preds[col] = (preds[col] * 100).round(0).astype(int).astype(str) + "%"
    cols = ["date", "league", "home", "away", "home_win", "draw", "away_win",
            "exp_home_goals", "exp_away_goals", "likely_score", "over_2_5"]
    st.dataframe(
        preds[cols].rename(columns={
            "date": "Date (UTC)", "league": "League", "home": "Home", "away": "Away",
            "home_win": "Home %", "draw": "Draw %", "away_win": "Away %",
            "exp_home_goals": "xG Home", "exp_away_goals": "xG Away",
            "likely_score": "Likely score", "over_2_5": "Over 2.5",
        }),
        hide_index=True, use_container_width=True,
    )

# Recent results
matches_file = DATA / "matches.csv"
if matches_file.exists():
    m = pd.read_csv(matches_file)
    m = m[m["status"] == "FINISHED"]
    if selected:
        m = m[m["competition"] == selected]
    m = m.sort_values("date", ascending=False)
    st.subheader("Recent results")
    st.dataframe(
        m[["date", "competition", "home", "home_goals", "away_goals", "away"]].head(30),
        hide_index=True, use_container_width=True,
    )

st.caption("Predictions are probabilities, not guarantees. Champions League predictions are less reliable: teams come from different leagues and play few matches against each other.")
