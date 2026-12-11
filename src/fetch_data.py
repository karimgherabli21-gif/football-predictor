"""Fetch matches for all configured competitions into data/matches.csv."""
import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from config import CALENDAR_YEAR_SEASONS, COMPETITIONS

API_KEY = os.environ.get("API_KEY")
BASE = "https://api.football-data.org/v4"
OUT = Path(__file__).resolve().parent.parent / "data" / "matches.csv"
PAUSE = 7  # free tier: 10 requests / minute


def season_start(code: str) -> int:
    today = date.today()
    if code in CALENDAR_YEAR_SEASONS:
        return today.year
    return today.year if today.month >= 8 else today.year - 1


def get(code: str, season: int):
    url = f"{BASE}/competitions/{code}/matches"
    for attempt in range(2):
        r = requests.get(url, headers={"X-Auth-Token": API_KEY}, params={"season": season}, timeout=30)
        if r.status_code == 429 and attempt == 0:
            print("Rate limited, waiting 65s...")
            time.sleep(65)
            continue
        r.raise_for_status()
        return r.json().get("matches", [])
    return []


def fetch_season(code: str, season: int) -> list[dict]:
    rows = []
    for m in get(code, season):
        ft = m["score"]["fullTime"]
        rows.append(
            {
                "id": m["id"],
                "competition": code,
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

    rows = []
    for code in COMPETITIONS:
        start = season_start(code)
        for season in (start - 1, start):
            try:
                got = fetch_season(code, season)
                rows += got
                print(f"{code} {season}: {len(got)} matches")
            except requests.RequestException as e:
                print(f"{code} {season} skipped: {e}")
            time.sleep(PAUSE)

    if not rows:
        sys.exit("No data fetched")

    new = pd.DataFrame(rows)
    # Keep old data for competitions that failed this time
    if OUT.exists():
        old = pd.read_csv(OUT)
        if "competition" in old.columns:
            new = pd.concat([old, new])
    df = new.drop_duplicates("id", keep="last").sort_values("date")
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} matches to {OUT}")


if __name__ == "__main__":
    main()
