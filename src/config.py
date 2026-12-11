"""Competitions available on the football-data.org free plan."""
import os

ALL_COMPETITIONS = {
    "PL": "Premier League",
    "PD": "La Liga",
    "SA": "Serie A",
    "BL1": "Bundesliga",
    "FL1": "Ligue 1",
    "CL": "Champions League",
    "ELC": "Championship",
    "PPL": "Primeira Liga",
    "DED": "Eredivisie",
    "BSA": "Brasileirão Série A",
}

# Leagues whose season is the calendar year (not Aug-May)
CALENDAR_YEAR_SEASONS = {"BSA"}

# Optional override, e.g. COMPETITIONS="PL,PD,SA"
_env = os.environ.get("COMPETITIONS", "").strip()
if _env:
    codes = [c.strip().upper() for c in _env.split(",") if c.strip()]
    COMPETITIONS = {c: ALL_COMPETITIONS.get(c, c) for c in codes}
else:
    COMPETITIONS = dict(ALL_COMPETITIONS)
