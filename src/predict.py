"""Generate predictions per competition + a walk-forward backtest."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from config import COMPETITIONS
from model import PoissonModel

DATA = Path(__file__).resolve().parent.parent / "data"
DAYS_AHEAD = 7
BACKTEST_N = 60
MIN_TRAIN = 50


def outcome(h, a):
    return "home_win" if h > a else "away_win" if h < a else "draw"


def backtest(finished: pd.DataFrame, n: int = BACKTEST_N):
    correct, brier, total = 0, 0.0, 0
    for _, m in finished.tail(n).iterrows():
        train = finished[finished["date"] < m["date"]]
        if len(train) < MIN_TRAIN:
            continue
        p = PoissonModel().fit(train).predict(m["home"], m["away"])
        if p is None:
            continue
        probs = {k: p[k] for k in ("home_win", "draw", "away_win")}
        actual = outcome(m["home_goals"], m["away_goals"])
        correct += max(probs, key=probs.get) == actual
        brier += sum((probs[k] - (k == actual)) ** 2 for k in probs)
        total += 1
    if not total:
        return {"matches": 0}
    return {
        "matches": total,
        "accuracy": round(correct / total, 3),
        "brier_score": round(brier / total, 3),  # lower is better; ~0.667 = random
    }


def main():
    df = pd.read_csv(DATA / "matches.csv")
    df = df.dropna(subset=["competition"])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    now = datetime.now(timezone.utc)

    result = {"updated": now.isoformat(), "competitions": {}}
    for code, name in COMPETITIONS.items():
        sub = df[df["competition"] == code]
        finished = (
            sub[sub["status"] == "FINISHED"]
            .dropna(subset=["home_goals", "away_goals"])
            .sort_values("date")
        )
        if len(finished) < 20:
            print(f"{code}: not enough finished matches ({len(finished)}), skipped")
            continue

        model = PoissonModel().fit(finished)
        upcoming = sub[
            sub["status"].isin(["SCHEDULED", "TIMED"])
            & (sub["date"] >= now - timedelta(hours=3))
            & (sub["date"] <= now + timedelta(days=DAYS_AHEAD))
        ].sort_values("date")

        preds = []
        for _, m in upcoming.iterrows():
            p = model.predict(m["home"], m["away"])
            if p:
                preds.append({"date": m["date"].isoformat(), "home": m["home"], "away": m["away"], **p})

        bt = backtest(finished)
        result["competitions"][code] = {"name": name, "backtest": bt, "predictions": preds}
        print(f"{code}: {len(preds)} predictions | backtest {bt}")

    (DATA / "predictions.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
