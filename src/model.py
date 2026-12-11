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

        home_scores = grid.sum(axis=1)
        away_scores = grid.sum(axis=0)
        btts_yes = float(grid[1:, 1:].sum())
        home_scores_1plus = float(1 - home_scores[0])
        away_scores_1plus = float(1 - away_scores[0])

        i, j = np.unravel_index(grid.argmax(), grid.shape)
        result = {
            "home_win": round(p_home, 4),
            "draw": round(p_draw, 4),
            "away_win": round(p_away, 4),
            "exp_home_goals": round(home_xg, 2),
            "exp_away_goals": round(away_xg, 2),
            "likely_score": f"{i}-{j}",
            "over_2_5": round(total_probs["over_2_5"], 4),
            "btts_yes": round(btts_yes, 4),
            "btts_no": round(1 - btts_yes, 4),
            "home_scores_1plus": round(home_scores_1plus, 4),
            "away_scores_1plus": round(away_scores_1plus, 4),
            "home_clean_sheet": round(float(1 - away_scores_1plus), 4),
            "away_clean_sheet": round(float(1 - home_scores_1plus), 4),
        }
        result.update(total_probs)
        return result
