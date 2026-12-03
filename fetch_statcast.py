"""
Download one regular season of league-wide Statcast pitch data from Baseball Savant
(via pybaseball) in weekly chunks. Chunks already on disk are skipped, so the script
can be re-run to resume.

Run:  python fetch_statcast.py 2025
Writes data/statcast_<year>/<start-date>.parquet
"""

import os
import sys
from datetime import date, timedelta

import pandas as pd
from pybaseball import statcast

def season_window(year):
    """A window wide enough for any regular season; non-regular-season games are filtered out."""
    return date(year, 3, 10), date(year, 10, 6)


def main(year):
    start, end = season_window(year)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f"statcast_{year}")
    os.makedirs(out_dir, exist_ok=True)
    day = start
    while day <= end:
        stop = min(day + timedelta(days=6), end)
        path = os.path.join(out_dir, f"{day.isoformat()}.parquet")
        if not os.path.exists(path):
            df = statcast(start_dt=day.isoformat(), end_dt=stop.isoformat(), verbose=False)
            df = df[df["game_type"] == "R"]
            df.to_parquet(path, index=False)
            print(f"{day} to {stop}: {len(df):,} pitches", flush=True)
        day = stop + timedelta(days=1)
    print("done", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2025)
