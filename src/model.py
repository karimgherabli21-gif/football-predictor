"""Simple Poisson model with attack/defence strengths and time decay."""
import math

import numpy as np
import pandas as pd

MAX_GOALS = 10


class PoissonModel:
    def __init__(self, half_life_days: float = 120, prior_matches: float = 4):
        self.half_life = half_life_days
        self.prior = prior_matches

    def fit(self, df: pd.DataFrame, as_of=None):
        df = df.dropna(subset=["home_goals", "away_goals"]).copy()
        df["date"] = pd.to_datetime(df["date"], utc=True)
        as_of = pd.Timestamp(as_of, tz="UTC") if as_of is not None else df["date"].max()
        age = (as_of - df["date"]).dt.total_seconds() / 86400
        df["w"] = 0.5 ** (age / self.half_life)

        self.avg_home = np.average(df["home_goals"], weights=df["w"])
        self.avg_away = np.average(df["away_goals"], weights=df["w"])

        teams = pd.unique(df[["home", "away"]].values.ravel())
        self.att, self.dfn = {}, {}
        for t in teams:
            h = df[df["home"] == t]
            a = df[df["away"] == t]
            # goals scored / conceded relative to league average, shrunk toward 1
            scored = (h["home_goals"] * h["w"]).sum() / self.avg_home + (
                a["away_goals"] * a["w"]
            ).sum() / self.avg_away
            conceded = (h["away_goals"] * h["w"]).sum() / self.avg_away + (
                a["home_goals"] * a["w"]
            ).sum() / self.avg_home
            n = h["w"].sum() + a["w"].sum()
            self.att[t] = (scored + self.prior) / (n + self.prior)
            self.dfn[t] = (conceded + self.prior) / (n + self.prior)
        return self

    def expected_goals(self, home: str, away: str):
        if home not in self.att or away not in self.att:
            return None
        lam = self.avg_home * self.att[home] * self.dfn[away]
        mu = self.avg_away * self.att[away] * self.dfn[home]
        return lam, mu

    def predict(self, home: str, away: str):
        eg = self.expected_goals(home, away)
        if eg is None:
            return None
        lam, mu = eg
        ph = [math.exp(-lam) * lam**k / math.factorial(k) for k in range(MAX_GOALS + 1)]
        pa = [math.exp(-mu) * mu**k / math.factorial(k) for k in range(MAX_GOALS + 1)]
        grid = np.outer(ph, pa)
        grid /= grid.sum()
        p_home = float(np.tril(grid, -1).sum())
        p_draw = float(np.trace(grid))
        p_away = float(np.triu(grid, 1).sum())
        i, j = np.unravel_index(grid.argmax(), grid.shape)
        return {
            "home_win": round(p_home, 3),
            "draw": round(p_draw, 3),
            "away_win": round(p_away, 3),
            "exp_home_goals": round(float(lam), 2),
            "exp_away_goals": round(float(mu), 2),
            "likely_score": f"{i}-{j}",
            "over_2_5": round(float(1 - sum(grid[a, b] for a in range(MAX_GOALS + 1) for b in range(MAX_GOALS + 1) if a + b <= 2)), 3),
        }
