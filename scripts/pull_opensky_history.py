#!/usr/bin/env python3
"""Pull OpenSky's archived state vectors for the Detroit-Windsor box.

The live API (pull_opensky_live.py) only serves the last hour, one poll at
a time. OpenSky's historical database has everything, and pyopensky fetches
from it in Python: each call sends one query and returns a DataFrame. This
script pulls one hour of the box per query and stores it in the same
columns and types as the live feed, so every later stage reads either
source. To run the pipeline on the archive rather than the live feed:

    .venv/bin/python scripts/extract_trajectories.py --in data/archive

followed by the other stages as usual.

One file per UTC hour: data/archive/dtw_hist_<YYYYMMDD>_<HH>.parquet. An
hour's file is written only once that hour has been fetched completely, in
one step, and hours whose file exists are skipped (--force fetches them
again). An interrupted pull therefore resumes where it stopped, and a file
never holds half an hour.

Access and credentials, needed only when pulling (not for --dry-run):
  * Historical data needs approval: My OpenSky -> Request Data Access.
  * pyopensky reads its credentials when it is imported, from
    ~/.config/pyopensky/settings.conf ([default] username = ... and
    password = ...; the library writes a template there the first time it
    runs) or from the environment variables OPENSKY_USERNAME and
    OPENSKY_PASSWORD. With neither it opens a browser to log in.
  * It also keeps every query result under ~/.cache/opensky for 90 days, so
    fetching an hour again, say with another --min-interval, costs no query.

Usage:
    .venv/bin/python scripts/pull_opensky_history.py --start 2025-09-01 --stop 2025-09-02 --dry-run
    .venv/bin/python scripts/pull_opensky_history.py --start 2025-09-01 --stop 2025-10-01
"""
import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# Same box as pull_opensky_live.py, in the same order.
DTW_BOUNDS = (41.2, -84.6, 43.2, -82.1)  # (lamin, lomin, lamax, lomax)

# Columns of the archive's state_vectors_data4 that the pipeline uses. Not
# taken: serials (one receiver list per vector), alert and hour.
ARCHIVE_COLUMNS = (
    "time", "icao24", "lat", "lon", "velocity", "heading", "vertrate", "callsign",
    "onground", "spi", "squawk", "baroaltitude", "geoaltitude", "lastposupdate", "lastcontact",
)

# The archive repeats an aircraft's last state for up to 300 s after it
# leaves coverage: keep a vector only if a signal arrived this recently.
STALE_S = 15

# The live feed's columns, in pull_opensky_live.py's order, with the types
# its files carry. pyopensky hands back the state vector's time as a
# datetime and the other two timestamps as numbers of seconds.
ARCHIVE_TO_LIVE = {"time": "fetch_time", "lastposupdate": "time_position",
                   "lastcontact": "last_contact", "baroaltitude": "baro_altitude"}
EPOCH_COLUMNS = ("fetch_time", "time_position", "last_contact")
LIVE_DTYPES = {
    "icao24": "string", "callsign": "string", "origin_country": "string",
    "time_position": "Int64", "last_contact": "Int64",
    "lon": "float64", "lat": "float64", "baro_altitude": "float64",
    "onground": "boolean", "velocity": "float64", "heading": "float64", "vertrate": "float64",
    "sensors": object, "geoaltitude": "float64", "squawk": "string", "spi": "boolean",
    "position_source": "Int64", "category": "Int64", "fetch_time": "Int64",
}

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.normpath(os.path.join(HERE, "..", "data", "archive"))


def windows(start: str, stop: str) -> list:
    """Whole hours of UTC time from start (inclusive) to stop (exclusive).

    A date alone means midnight. Hours are the unit because one query per
    hour is how OpenSky asks to be queried: each then reads one partition.
    """
    def parse(text):
        return datetime.strptime(text, "%Y-%m-%d %H:%M" if " " in text else "%Y-%m-%d") \
            .replace(tzinfo=timezone.utc)

    first, last = parse(start), parse(stop)
    if last <= first:
        raise ValueError("--stop must be later than --start")
    if first.minute or first.second or last.minute or last.second:
        raise ValueError("--start and --stop must fall on whole hours (UTC), e.g. "
                         "'2025-09-01' or '2025-09-01 06:00'")
    hours = int((last - first).total_seconds()) // 3600
    return [(first + timedelta(hours=i), first + timedelta(hours=i + 1)) for i in range(hours)]


def to_epoch(times: pd.Series) -> pd.Series:
    """Whole seconds since the Unix epoch, missing values kept missing."""
    if not pd.api.types.is_numeric_dtype(times):
        # A datetime, in whatever unit pandas is using at the time
        times = (times - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1s")
    return np.floor(times.astype("float64")).astype("Int64")


def to_live_schema(raw: pd.DataFrame) -> pd.DataFrame:
    """Put a query result into the live feed's columns and types."""
    missing = set(ARCHIVE_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"the archive's result lacks the column(s) {sorted(missing)}")
    out = raw.rename(columns=ARCHIVE_TO_LIVE)
    for col, dtype in LIVE_DTYPES.items():
        if col not in out.columns:                # nothing in the archive corresponds to it
            out[col] = pd.Series(pd.NA, index=out.index, dtype=dtype)
        elif col in EPOCH_COLUMNS:
            out[col] = to_epoch(out[col])
        else:
            out[col] = out[col].astype(dtype)
    out["callsign"] = out["callsign"].str.strip()
    return out[list(LIVE_DTYPES)]


def thin(df: pd.DataFrame, min_interval: float) -> pd.DataFrame:
    """At most one state vector per aircraft every min_interval seconds.

    The archive can hold several vectors a second for one aircraft. The
    default keeps one every 30 s, the spacing the pipeline was built on (it
    is also what the live collector polls at). Going through each aircraft's
    vectors in time order, a vector is kept when it comes at least
    min_interval after the last one kept. 0 keeps everything.
    """
    if min_interval <= 0 or df.empty:
        return df
    df = df.sort_values(["icao24", "fetch_time"], kind="stable")
    times = df["fetch_time"].astype("float64").to_numpy()
    keep = np.zeros(len(df), dtype=bool)
    for rows in df.groupby("icao24").indices.values():
        pos = 0
        while pos < len(rows):                   # keep this vector, then jump to the first one due
            keep[rows[pos]] = True
            pos = np.searchsorted(times[rows], times[rows[pos]] + min_interval)
    return df[keep]


def no_vectors() -> pd.DataFrame:
    """A file's worth of columns and no rows: an hour with nothing in the box."""
    return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in LIVE_DTYPES.items()})


def fetch_hour(trino, start: datetime, stop: datetime) -> pd.DataFrame:
    """One hour of the box from the archive, in the live feed's schema."""
    from pyopensky.schema import StateVectorsData4
    lamin, lomin, lamax, lomax = DTW_BOUNDS
    raw = trino.history(
        int(start.timestamp()), int(stop.timestamp()),      # epoch seconds: no timezone to misread
        StateVectorsData4.time - StateVectorsData4.lastcontact <= STALE_S,
        bounds=(lomin, lamin, lomax, lamax),                # pyopensky wants west, south, east, north
        selected_columns=ARCHIVE_COLUMNS,
        compress=True,                                       # smaller cache files
    )
    if raw is None:                                          # pyopensky's way of saying "no rows"
        return no_vectors()
    return to_live_schema(raw)


def hour_path(out_dir: str, start: datetime) -> str:
    return os.path.join(out_dir, f"dtw_hist_{start:%Y%m%d_%H}.parquet")


def pull(trino, plan, min_interval: float) -> int:
    """Fetch every hour of the plan that is not done. Returns how many.

    plan: (start, stop, path, done) per hour, from make_plan(). The first
    hour that fails stops the pull: hours finished before it are kept, and
    re-running the same command carries on from there.
    """
    fetched = 0
    for start, stop, path, done in plan:
        if done:
            continue
        try:
            vectors = fetch_hour(trino, start, stop)
        except Exception as e:                               # whatever the library raises: say where it stopped
            sys.exit(f"stopped at {start:%Y-%m-%d %H:%M}Z after {fetched} hour(s): "
                     f"{type(e).__name__}: {e}\nRe-run the same command to continue; "
                     "hours already fetched are kept.")
        kept = thin(vectors, min_interval)
        tmp = path + ".tmp"
        kept.to_parquet(tmp, index=False, engine="pyarrow")
        os.replace(tmp, path)                                # the hour's file appears whole, or not at all
        fetched += 1
        note = f", {len(kept):,} kept" if min_interval > 0 else ""
        print(f"{start:%Y-%m-%d %H:%M}Z  {len(vectors):,} vectors{note}  -> {os.path.basename(path)}",
              flush=True)
    return fetched


def make_plan(hours, out_dir: str, force: bool) -> list:
    """(start, stop, path, done) per hour; done hours are skipped."""
    plan = []
    for start, stop in hours:
        path = hour_path(out_dir, start)
        plan.append((start, stop, path, os.path.exists(path) and not force))
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="UTC date or date and hour, e.g. 2025-09-01 or '2025-09-01 06:00'")
    ap.add_argument("--stop", required=True, help="UTC date or date and hour, exclusive; a date alone means midnight")
    ap.add_argument("--min-interval", type=float, default=30.0,
                    help="keep at most one state vector per aircraft every N seconds (default %(default)s, "
                         "the spacing the pipeline was built on; 0 keeps every vector)")
    ap.add_argument("--out", default=OUT_DIR, help="directory for the hourly files")
    ap.add_argument("--force", action="store_true", help="fetch hours whose file already exists, replacing it")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would be fetched; fetch nothing, write nothing, do not even load pyopensky")
    args = ap.parse_args()

    try:
        hours = windows(args.start, args.stop)
    except ValueError as e:
        sys.exit(str(e))
    plan = make_plan(hours, args.out, args.force)
    done = sum(p[3] for p in plan)
    print(f"{len(hours)} hour(s) of UTC time, {hours[0][0]:%Y-%m-%d %H:%M}Z to {hours[-1][1]:%Y-%m-%d %H:%M}Z, "
          f"one query each")
    print(f"box: latitude {DTW_BOUNDS[0]} to {DTW_BOUNDS[2]}, longitude {DTW_BOUNDS[1]} to {DTW_BOUNDS[3]}")
    print(f"files: {args.out}/dtw_hist_<date>_<hour>.parquet")
    if args.dry_run:
        print(f"dry run: nothing is fetched. {done} of {len(hours)} hour(s) already have a file.")
        return
    if done == len(hours):
        print(f"nothing to pull: all {done} hour(s) already have a file (--force fetches them again).")
        return

    # Imported here, not at the top: importing pyopensky reads its settings
    # and creates its configuration and cache folders.
    from pyopensky.trino import Trino
    os.makedirs(args.out, exist_ok=True)
    print(f"{done} hour(s) already have a file and are skipped; fetching {len(hours) - done}.")
    pull(Trino(), plan, args.min_interval)


if __name__ == "__main__":
    main()
