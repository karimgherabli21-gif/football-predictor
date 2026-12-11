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
st.caption(f"Last updated: {data['updated']}")

bt = data.get("backtest", {})
if bt.get("matches"):
    c1, c2, c3 = st.columns(3)
    c1.metric("Backtest matches", bt["matches"])
    c2.metric("Accuracy (1X2)", f"{bt['accuracy']:.0%}")
    c3.metric("Brier score", bt["brier_score"], help="Lower is better. ~0.667 = random guessing")

st.subheader("Upcoming matches")
preds = pd.DataFrame(data["predictions"])
if preds.empty:
    st.info("No upcoming matches in the next days.")
else:
    preds["date"] = pd.to_datetime(preds["date"]).dt.strftime("%a %d %b %H:%M")
    for col in ("home_win", "draw", "away_win", "over_2_5"):
        preds[col] = (preds[col] * 100).round(0).astype(int).astype(str) + "%"
    st.dataframe(
        preds.rename(columns={
            "date": "Date (UTC)", "home": "Home", "away": "Away",
            "home_win": "Home %", "draw": "Draw %", "away_win": "Away %",
            "exp_home_goals": "xG Home", "exp_away_goals": "xG Away",
            "likely_score": "Likely score", "over_2_5": "Over 2.5",
        }),
        hide_index=True, use_container_width=True,
    )

matches_file = DATA / "matches.csv"
if matches_file.exists():
    m = pd.read_csv(matches_file)
    m = m[m["status"] == "FINISHED"].sort_values("date", ascending=False)
    st.subheader("Recent results")
    st.dataframe(m[["date", "home", "home_goals", "away_goals", "away"]].head(20), hide_index=True, use_container_width=True)

st.caption("Predictions are probabilities, not guarantees.")
