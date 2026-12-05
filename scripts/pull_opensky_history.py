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

What is asked for: by default the whole box (DTW_BOUNDS) at every altitude.
--bounds narrows the box and --max-altitude-m keeps only the vectors at or
below an altitude, say the last miles of each approach and the first of
each departure, at a fraction of the rows. Both are part of the query, so
an hour is still one query, the cache holds nothing for them until they
have been run once, and an hour counts as done when its file exists
whatever query wrote it: a pull with other bounds or another cap needs its
own --out directory (--force would replace the default's files with them).
--min-interval is not part of the query; it thins what came back.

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
    .venv/bin/python scripts/pull_opensky_history.py --start 2025-09-01 --stop 2025-10-01 \
        --bounds 42.0458,-83.5784,42.3792,-83.1284 --max-altitude-m 900 --min-interval 0 --out data/final_phase
"""
import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# Same box as pull_opensky_live.py, in the same order.
DTW_BOUNDS = (41.2, -84.6, 43.2, -82.1)  # (lamin, lomin, lamax, lomax)
DTW_BOUNDS_TEXT = ",".join(str(v) for v in DTW_BOUNDS)   # the same box, as --bounds writes it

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


def parse_bounds(text: str) -> tuple:
    """The box --bounds gives, 'lamin,lomin,lamax,lomax', as (lamin, lomin, lamax, lomax)."""
    try:
        lamin, lomin, lamax, lomax = (float(v) for v in text.split(","))
    except ValueError:                                     # fewer, more, or not numbers
        raise ValueError(f"--bounds wants four numbers, south,west,north,east edges in degrees; {text!r} is not") \
            from None
    if not (-90 <= lamin < lamax <= 90 and -180 <= lomin < lomax <= 180):
        raise ValueError("--bounds needs -90 <= lamin < lamax <= 90 and -180 <= lomin < lomax <= 180")
    return (lamin, lomin, lamax, lomax)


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


def fetch_hour(trino, start: datetime, stop: datetime, bounds: tuple = DTW_BOUNDS, max_alt_m: float = None) -> pd.DataFrame:
    """One hour of the box from the archive, in the live feed's schema.

    bounds: (lamin, lomin, lamax, lomax). With max_alt_m, only the vectors at
    or below that many metres: by barometric or geometric altitude, whichever
    is reported, and those reported on the ground, which carry no altitude.
    """
    from pyopensky.schema import StateVectorsData4
    from sqlalchemy import or_                                 # only a query needs it; a Python without pyopensky may lack it too
    lamin, lomin, lamax, lomax = bounds
    conditions = [StateVectorsData4.time - StateVectorsData4.lastcontact <= STALE_S]
    if max_alt_m is not None:
        conditions.append(or_(StateVectorsData4.baroaltitude <= max_alt_m, StateVectorsData4.geoaltitude <= max_alt_m,
                              StateVectorsData4.onground))
    raw = trino.history(
        int(start.timestamp()), int(stop.timestamp()),      # epoch seconds: no timezone to misread
        *conditions,                                         # pyopensky joins them all with AND
        bounds=(lomin, lamin, lomax, lamax),                # pyopensky wants west, south, east, north
        selected_columns=ARCHIVE_COLUMNS,
        compress=True,                                       # smaller cache files
    )
    if raw is None:                                          # pyopensky's way of saying "no rows"
        return no_vectors()
    return to_live_schema(raw)


def make_trino():
    """A pyopensky Trino whose progress bar cannot trip over the finishing download.

    pyopensky's Trino.process_result fetches rows on a worker thread while the
    main thread polls res.cursor.stats for the progress bar. When the worker
    drains the result, SQLAlchemy closes it and sets res.cursor to None, and
    pyopensky's `if res.cursor is not None: ... res.cursor.stats[...]` can see
    the None between its check and its use: "AttributeError: 'NoneType' object
    has no attribute 'stats'", at random, on a query that was fine. This keeps
    the same behaviour but reads the cursor once per look and treats a vanished
    cursor as "done".
    """
    import time
    from multiprocessing.pool import ThreadPool
    from pyopensky.trino import Trino
    from tqdm import tqdm

    class SafeTrino(Trino):
        def process_result(self, res, batch_size: int = 50_000):
            pool = ThreadPool(processes=1)
            try:
                async_result = pool.apply_async(res.fetchmany, (batch_size,))
                percentage = 0

                def progress(bar):
                    nonlocal percentage
                    cursor = res.cursor                      # one read: it can turn None at any moment
                    stats = getattr(cursor, "stats", None) if cursor is not None else None
                    if stats:
                        bar.set_description(stats["state"])
                        new = stats["progressPercentage"]
                        bar.update(new - percentage)
                        percentage = new

                with tqdm(unit="%", unit_scale=True) as bar:
                    while not async_result.ready():
                        progress(bar)
                        time.sleep(0.1)
                    progress(bar)
                sequence_rows = async_result.get()           # re-raises a failed fetch
            finally:
                pool.close()

            with tqdm(unit="lines", unit_scale=True, desc="DOWNLOAD") as download_bar:
                download_bar.update(len(sequence_rows))
                yield pd.DataFrame.from_records(sequence_rows, columns=res.keys())
                while len(sequence_rows) == batch_size:
                    sequence_rows = res.fetchmany(batch_size)
                    download_bar.update(len(sequence_rows))
                    yield pd.DataFrame.from_records(sequence_rows, columns=res.keys())

    return SafeTrino()


def hour_path(out_dir: str, start: datetime) -> str:
    return os.path.join(out_dir, f"dtw_hist_{start:%Y%m%d_%H}.parquet")


def pull(trino, plan, min_interval: float, bounds: tuple = DTW_BOUNDS, max_alt_m: float = None) -> int:
    """Fetch every hour of the plan that is not done. Returns how many.

    plan: (start, stop, path, done) per hour, from make_plan(). The first
    hour that fails stops the pull: hours finished before it are kept, and
    re-running the same command carries on from there. bounds and max_alt_m
    go to fetch_hour().
    """
    fetched = 0
    for start, stop, path, done in plan:
        if done:
            continue
        try:
            vectors = fetch_hour(trino, start, stop, bounds, max_alt_m)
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
    ap.add_argument("--bounds", default=DTW_BOUNDS_TEXT,
                    help="the box to fetch, its south,west,north,east edges in degrees: lamin,lomin,lamax,lomax "
                         "(default %(default)s, the Detroit-Windsor box)")
    ap.add_argument("--max-altitude-m", type=float, default=None,
                    help="keep only the vectors at or below this many metres, by barometric or geometric altitude, "
                         "and those reported on the ground (default: every altitude)")
    ap.add_argument("--out", default=OUT_DIR, help="directory for the hourly files")
    ap.add_argument("--force", action="store_true", help="fetch hours whose file already exists, replacing it")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would be fetched; fetch nothing, write nothing, do not even load pyopensky")
    args = ap.parse_args()

    try:
        hours = windows(args.start, args.stop)
        bounds = parse_bounds(args.bounds)
    except ValueError as e:
        sys.exit(str(e))
    if args.max_altitude_m is not None and args.max_altitude_m < 0:
        sys.exit("--max-altitude-m must not be negative")
    plan = make_plan(hours, args.out, args.force)
    done = sum(p[3] for p in plan)
    print(f"{len(hours)} hour(s) of UTC time, {hours[0][0]:%Y-%m-%d %H:%M}Z to {hours[-1][1]:%Y-%m-%d %H:%M}Z, "
          f"one query each")
    print(f"box: latitude {bounds[0]} to {bounds[2]}, longitude {bounds[1]} to {bounds[3]}")
    if args.max_altitude_m is not None:
        print(f"altitude: at or below {args.max_altitude_m:g} m, or on the ground")
    print(f"files: {args.out}/dtw_hist_<date>_<hour>.parquet")
    if args.dry_run:
        print(f"dry run: nothing is fetched. {done} of {len(hours)} hour(s) already have a file.")
        return
    if done == len(hours):
        print(f"nothing to pull: all {done} hour(s) already have a file (--force fetches them again).")
        return

    # Imported here, not at the top: importing pyopensky reads its settings
    # and creates its configuration and cache folders.
    trino = make_trino()
    os.makedirs(args.out, exist_ok=True)
    print(f"{done} hour(s) already have a file and are skipped; fetching {len(hours) - done}.")
    pull(trino, plan, args.min_interval, bounds, args.max_altitude_m)


if __name__ == "__main__":
    main()
