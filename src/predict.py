"""Generate predictions for upcoming matches + a walk-forward backtest."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from model import PoissonModel

DATA = Path(__file__).resolve().parent.parent / "data"
DAYS_AHEAD = 7
BACKTEST_N = 60


def outcome(h, a):
    return "home_win" if h > a else "away_win" if h < a else "draw"


def backtest(finished: pd.DataFrame, n: int = BACKTEST_N):
    test = finished.tail(n)
    correct, brier, total = 0, 0.0, 0
    for _, m in test.iterrows():
        train = finished[finished["date"] < m["date"]]
        if len(train) < 50:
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
    df["date"] = pd.to_datetime(df["date"], utc=True)
    finished = df[df["status"] == "FINISHED"].dropna(subset=["home_goals", "away_goals"])
    finished = finished.sort_values("date")

    model = PoissonModel().fit(finished)

    now = datetime.now(timezone.utc)
    upcoming = df[
        df["status"].isin(["SCHEDULED", "TIMED"])
        & (df["date"] >= now - timedelta(hours=3))
        & (df["date"] <= now + timedelta(days=DAYS_AHEAD))
    ].sort_values("date")

    preds = []
    for _, m in upcoming.iterrows():
        p = model.predict(m["home"], m["away"])
        if p:
            preds.append({"date": m["date"].isoformat(), "home": m["home"], "away": m["away"], **p})

    out = {
        "updated": now.isoformat(),
        "backtest": backtest(finished),
        "predictions": preds,
    }
    (DATA / "predictions.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"{len(preds)} predictions | backtest: {out['backtest']}")


if __name__ == "__main__":
    main()
