"""Poisson football model with goal-market probabilities."""
import math
import numpy as np
import pandas as pd

MAX_GOALS = 12


class PoissonModel:
    def __init__(self, half_life_days: float = 120, prior_matches: float = 4):
        self.half_life = half_life_days
        self.prior = prior_matches

    def fit(self, df: pd.DataFrame, as_of=None):
        df = df.dropna(subset=["home_goals", "away_goals"]).copy()
        if df.empty:
            raise ValueError("Not enough completed matches to fit the model.")

        df["date"] = pd.to_datetime(df["date"], utc=True)
        as_of = pd.Timestamp(as_of) if as_of is not None else df["date"].max()
        if as_of.tzinfo is None:
            as_of = as_of.tz_localize("UTC")
        else:
            as_of = as_of.tz_convert("UTC")

        age = (as_of - df["date"]).dt.total_seconds() / 86400
        age = age.clip(lower=0)
        df["w"] = 0.5 ** (age / self.half_life)

        self.avg_home = float(np.average(df["home_goals"], weights=df["w"]))
        self.avg_away = float(np.average(df["away_goals"], weights=df["w"]))
        teams = pd.unique(df[["home", "away"]].values.ravel())
        self.att, self.dfn = {}, {}

        for team in teams:
            h = df[df["home"] == team]
            a = df[df["away"] == team]
            scored = (
                (h["home_goals"] * h["w"]).sum() / max(self.avg_home, 1e-9)
                + (a["away_goals"] * a["w"]).sum() / max(self.avg_away, 1e-9)
            )
            conceded = (
                (h["away_goals"] * h["w"]).sum() / max(self.avg_away, 1e-9)
                + (a["home_goals"] * a["w"]).sum() / max(self.avg_home, 1e-9)
            )
            n = h["w"].sum() + a["w"].sum()
            self.att[team] = float((scored + self.prior) / (n + self.prior))
            self.dfn[team] = float((conceded + self.prior) / (n + self.prior))
        return self

    def expected_goals(self, home: str, away: str):
        if home not in self.att or away not in self.att:
            return None
        home_xg = self.avg_home * self.att[home] * self.dfn[away]
        away_xg = self.avg_away * self.att[away] * self.dfn[home]
        return float(home_xg), float(away_xg)

    @staticmethod
    def _poisson(lam):
        return np.array([
            math.exp(-lam) * lam**k / math.factorial(k)
            for k in range(MAX_GOALS + 1)
        ], dtype=float)

    def predict(self, home: str, away: str):
        expected = self.expected_goals(home, away)
        if expected is None:
            return None

        home_xg, away_xg = expected
        home_probs = self._poisson(home_xg)
        away_probs = self._poisson(away_xg)
        grid = np.outer(home_probs, away_probs)
        grid /= grid.sum()

        p_home = float(np.tril(grid, -1).sum())
        p_draw = float(np.trace(grid))
        p_away = float(np.triu(grid, 1).sum())

        total_probs = {}
        for line in (0.5, 1.5, 2.5, 3.5):
            under = sum(
                grid[i, j]
                for i in range(MAX_GOALS + 1)
                for j in range(MAX_GOALS + 1)
                if i + j < line
            )
            total_probs[f"under_{str(line).replace('.', '_')}"] = round(float(under), 4)
            total_probs[f"over_{str(line).replace('.', '_')}"] = round(float(1 - under), 4)

        home_clean_sheet = 1 - away_scores_1plus
        away_clean_sheet = 1 - home_scores_1plus

        best_score = np.unravel_index(np.argmax(grid), grid.shape)

        result = {
            "home_win": round(p_home, 4),
            "draw": round(p_draw, 4),
            "away_win": round(p_away, 4),
            "exp_home_goals": round(home_xg, 2),
            "exp_away_goals": round(away_xg, 2),
            "likely_score": f"{best_score[0]}-{best_score[1]}",
            "btts_yes": round(btts_yes, 4),
            "btts_no": round(1 - btts_yes, 4),
            "home_scores_1plus": round(home_scores_1plus, 4),
            "away_scores_1plus": round(away_scores_1plus, 4),
            "home_clean_sheet": round(home_clean_sheet, 4),
            "away_clean_sheet": round(away_clean_sheet, 4),
        }

        result.update(total_probs)
        result["over_2_5"] = total_probs["over_2_5"]

        return result

        home_scores = grid.sum(axis=1)
        away_scores = grid.sum(axis=0)
        btts_yes = float(grid[1:, 1:].sum())
        home_scores_1plus = float(1 - home_scores[0])
        away_scores_1plus = float(1 - away_scores[0])
