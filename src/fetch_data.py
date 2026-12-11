"""Fetch matches from football-data.org and save them to data/matches.csv."""
import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

API_KEY = os.environ.get("API_KEY")
COMPETITION = os.environ.get("COMPETITION", "PL")  # PL, PD, SA, BL1, FL1, CL ...
BASE = "https://api.football-data.org/v4"
OUT = Path(__file__).resolve().parent.parent / "data" / "matches.csv"


def current_season_start() -> int:
    today = date.today()
    return today.year if today.month >= 8 else today.year - 1


def fetch_season(season: int) -> list[dict]:
    r = requests.get(
        f"{BASE}/competitions/{COMPETITION}/matches",
        headers={"X-Auth-Token": API_KEY},
        params={"season": season},
        timeout=30,
    )
    r.raise_for_status()
    rows = []
    for m in r.json().get("matches", []):
        ft = m["score"]["fullTime"]
        rows.append(
            {
                "id": m["id"],
                "date": m["utcDate"],
                "status": m["status"],
                "home": m["homeTeam"]["name"],
                "away": m["awayTeam"]["name"],
                "home_goals": ft["home"],
                "away_goals": ft["away"],
                "season": season,
            }
        )
    return rows


def main():
    if not API_KEY:
        sys.exit("Missing API_KEY environment variable")
    start = current_season_start()
    rows = []
    for season in (start - 1, start):  # previous + current season
        try:
            rows += fetch_season(season)
        except requests.HTTPError as e:
            print(f"Season {season} skipped: {e}")
        time.sleep(7)  # free tier: 10 requests / minute
    if not rows:
        sys.exit("No data fetched")
    df = pd.DataFrame(rows).drop_duplicates("id").sort_values("date")
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} matches to {OUT}")


if __name__ == "__main__":
    main()
