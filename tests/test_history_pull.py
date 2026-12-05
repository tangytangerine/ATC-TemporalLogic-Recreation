#!/usr/bin/env python3
"""Offline tests for scripts/pull_opensky_history.py. Nothing here contacts OpenSky.

A stand-in archive hands the script the rows OpenSky's would, in the
archive's own columns, and the tests check what the script makes of them:

  hours      which hours it plans to fetch, and which ranges it refuses
  bounds     the box --bounds gives, and the boxes it refuses
  schema     its files match the live feed's: columns, order, types, values
  thinning   one vector per aircraft every N seconds, whatever the spacing
  resuming   finished hours are skipped; a failed pull stops cleanly and the
             next run carries on; the extractor can read the files
  query      the SQL pyopensky builds for the script, from the library's own
             code with the network cut out
  footprint  what --bounds and --max-altitude-m put into that SQL
  dry run    --dry-run writes nothing and does not even load the library

Usage: .venv/bin/python tests/test_history_pull.py
(the "query" and "footprint" tests need pyopensky and are skipped without it)
"""
import atexit
import contextlib
import glob
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "scripts")))
import extract_trajectories as et  # noqa: E402
import pull_opensky_history as hp  # noqa: E402

# pyopensky reads its settings, writes its configuration file and tidies its
# cache when it is imported. Keep all that away from the real ones: point it
# at a scratch folder, removed when the tests end.
SCRATCH = tempfile.mkdtemp(prefix="opensky-test-")
atexit.register(lambda: shutil.rmtree(SCRATCH, ignore_errors=True))
os.environ["XDG_CONFIG_HOME"] = os.path.join(SCRATCH, "config")
os.environ["XDG_CACHE_HOME"] = os.path.join(SCRATCH, "cache")
logging.disable(logging.CRITICAL)
try:
    from pyopensky.trino import Trino
except ImportError:
    Trino = None

UTC = timezone.utc
# The live feed's file, column for column, as pull_opensky_live.py writes it.
LIVE_FILE = [
    ("icao24", "string"), ("callsign", "string"), ("origin_country", "string"),
    ("time_position", "int64"), ("last_contact", "int64"), ("lon", "double"), ("lat", "double"),
    ("baro_altitude", "double"), ("onground", "bool"), ("velocity", "double"), ("heading", "double"),
    ("vertrate", "double"), ("sensors", "null"), ("geoaltitude", "double"), ("squawk", "string"),
    ("spi", "bool"), ("position_source", "int64"), ("category", "int64"), ("fetch_time", "int64"),
]


class FakeArchive:
    """Stands where pyopensky's Trino object sits.

    Serves its aircraft with one vector per second, in the archive's own
    columns. fail_at and empty_at name an hour (epoch seconds) to raise on
    and to answer with no rows.
    """

    def __init__(self, aircraft=3):
        self.aircraft = aircraft
        self.calls, self.fail_at, self.empty_at = [], None, None
        self.bounds = []                                      # the box of every query, as the library receives it

    def history(self, start, stop, *args, bounds=None, selected_columns=(), compress=False):
        self.calls.append(start)
        self.bounds.append(bounds)
        hour = lambda when: None if when is None else int(when.timestamp())   # as the script names an hour
        if start == hour(self.fail_at):
            raise RuntimeError("QUERY_QUEUE_FULL")
        if start == hour(self.empty_at):
            return None                                  # the library's answer when nothing matches
        seconds = np.arange(start, stop)                 # the hour, and no more: for a whole hour the
        times = np.tile(seconds, self.aircraft)         # library's inclusive stop is cancelled by its partition filter
        return pd.DataFrame({
            "time": pd.Series(np.tile(pd.to_datetime(seconds, unit="s", utc=True), self.aircraft)),
            "icao24": np.repeat([f"{i:06x}" for i in range(self.aircraft)], len(seconds)),
            "lat": 42.0 + (times - start) * 1e-4, "lon": -83.0, "velocity": 200.0, "heading": 209.0,
            "vertrate": 0.0, "callsign": "DAL1   ", "onground": False, "spi": False, "squawk": "1234",
            "baroaltitude": 9000.0, "geoaltitude": 9200.0,
            "lastposupdate": times + 0.4, "lastcontact": times + 0.6,
        })[list(selected_columns)]


def quiet():
    """Swallow the script's progress lines."""
    return contextlib.redirect_stdout(io.StringIO())


def test_hours():
    day = hp.windows("2025-09-01", "2025-09-02")
    one = hp.windows("2025-09-01 06:00", "2025-09-01 07:00")
    over_month_end = hp.windows("2025-10-31 23:00", "2025-11-01 00:00")
    at = lambda day_, hour: datetime(2025, day_[0], day_[1], hour, tzinfo=UTC)
    ok = (len(day) == 24 and day[0] == (at((9, 1), 0), at((9, 1), 1)) and day[5] == (at((9, 1), 5), at((9, 1), 6))
          and day[23] == (at((9, 1), 23), at((9, 2), 0))
          and one == [(at((9, 1), 6), at((9, 1), 7))]
          and over_month_end == [(datetime(2025, 10, 31, 23, tzinfo=UTC), datetime(2025, 11, 1, 0, tzinfo=UTC))])
    refused = []
    for start, stop in (("2025-09-01 06:30", "2025-09-01 07:00"), ("2025-09-01", "2025-09-01 06:30"),
                        ("2025-09-02", "2025-09-01"), ("2025-09-01", "2025-09-01")):
        try:
            hp.windows(start, stop)
            refused.append(False)
        except ValueError:
            refused.append(True)
    return ok and all(refused), (f"a day gives 24 hours, one hour and a month end are right; "
                                 f"4 misshapen ranges refused: {all(refused)}")


def test_bounds():
    box = "42.0458,-83.5784,42.3792,-83.1284"
    parsed = hp.parse_bounds(box) == (42.0458, -83.5784, 42.3792, -83.1284)
    spaced = hp.parse_bounds("41.2, -84.6, 43.2, -82.1") == hp.DTW_BOUNDS      # as the flag's default spells it
    default = hp.parse_bounds(hp.DTW_BOUNDS_TEXT) == hp.DTW_BOUNDS
    refused = []
    for text in ("41.2,-84.6,43.2", "41.2,-84.6,43.2,-82.1,0", "41.2,west,43.2,-82.1",   # not four numbers
                 "43.2,-84.6,41.2,-82.1", "41.2,-82.1,43.2,-84.6",                      # an edge on the wrong side
                 "41.2,-184.6,43.2,-82.1", "91,-84.6,93,-82.1"):                        # off the globe
        try:
            hp.parse_bounds(text)
            refused.append(False)
        except ValueError:
            refused.append(True)
    ok = parsed and spaced and default and all(refused)
    return ok, (f"four numbers, south,west,north,east, come back in the script's order: {parsed}; "
                f"spaces after the commas are allowed: {spaced}; the default text is the Detroit-Windsor box: {default}; "
                f"7 misshapen boxes refused: {all(refused)}")


def test_schema():
    raw = FakeArchive(aircraft=2).history(1756684800, 1756684803, selected_columns=hp.ARCHIVE_COLUMNS)
    out = hp.to_live_schema(raw)
    path = os.path.join(tempfile.mkdtemp(), "hour.parquet")
    out.to_parquet(path, index=False, engine="pyarrow")
    as_live_file = [(f.name, str(f.type)) for f in pq.read_schema(path)] == LIVE_FILE
    row = out.iloc[0]
    values = (out.fetch_time.tolist() == [1756684800, 1756684801, 1756684802] * 2
              and row.time_position == 1756684800 and row.last_contact == 1756684800      # fractions dropped
              and row.callsign == "DAL1" and row.baro_altitude == 9000.0 and row.heading == 209.0
              and row.icao24 == "000000" and row.lon == -83.0)
    absent = all(out[col].isna().all() for col in ("origin_country", "sensors", "position_source", "category"))
    # the state vector's time comes back as a datetime, in more than one storage type
    stamps = ["2025-09-01 12:00:30", "2025-09-01 12:00:35"]
    as_datetime = pd.Series(pd.to_datetime(stamps, utc=True))
    forms = {
        "datetime, nanoseconds": as_datetime,
        "datetime, microseconds": as_datetime.astype("timestamp[us, UTC][pyarrow]"),
        "pyarrow datetime, nanoseconds": as_datetime.astype("timestamp[ns, UTC][pyarrow]"),
        "whole seconds": pd.Series([1756728030, 1756728035]),
        "fractional seconds": pd.Series([1756728030.9, 1756728035.2]),
        "pyarrow numbers": pd.Series([1756728030.0, 1756728035.0], dtype="double[pyarrow]"),
    }
    wrong = [name for name, s in forms.items() if hp.to_epoch(s).tolist() != [1756728030, 1756728035]]
    with_a_gap = hp.to_epoch(as_datetime.reindex([0, 1, 2]))       # a third vector with no time
    missing = with_a_gap.tolist()[:2] == [1756728030, 1756728035] and pd.isna(with_a_gap.iloc[2])
    ok = as_live_file and values and absent and not wrong and missing
    return ok, (f"as a file it has the live feed's 19 columns in order with the same types: {as_live_file}; "
                f"values land in the right columns: {values}; the 4 columns the archive lacks stay empty: {absent}; "
                f"time converted correctly from 6 storage types: {not wrong}{'' if not wrong else ' (' + ', '.join(wrong) + ')'}; "
                f"a missing time stays missing: {missing}")


def test_thinning():
    clock = np.arange(121)                                        # one vector a second for two minutes
    dense = pd.DataFrame({"icao24": np.repeat(["a", "b"], len(clock)), "fetch_time": np.tile(clock, 2)})
    kept = hp.thin(dense, 10).groupby("icao24").fetch_time.apply(list)
    per_aircraft = kept.tolist() == [list(range(0, 121, 10))] * 2  # 13 each: 0, 10, ..., 120
    shuffled = dense.sample(frac=1, random_state=1)
    order_blind = hp.thin(shuffled, 30).fetch_time.tolist() == hp.thin(dense, 30).fetch_time.tolist()
    sparse = pd.DataFrame({"icao24": ["c"] * 3, "fetch_time": [0, 45, 90]})
    gaps = pd.DataFrame({"icao24": ["d"] * 6, "fetch_time": [0, 5, 10, 300, 305, 310]})
    keeps_sparse = hp.thin(sparse, 10).fetch_time.tolist() == [0, 45, 90]
    restarts_after_a_gap = hp.thin(gaps, 10).fetch_time.tolist() == [0, 10, 300, 310]
    everything = len(hp.thin(dense, 0)) == len(dense)
    ok = per_aircraft and order_blind and keeps_sparse and restarts_after_a_gap and everything
    return ok, (f"one vector per second -> one every 10 s, 13 per aircraft: {per_aircraft}; "
                f"row order makes no difference: {order_blind}; sparse aircraft keep every vector: {keeps_sparse}; "
                f"the clock restarts after a gap in coverage: {restarts_after_a_gap}; 0 keeps all: {everything}")


def test_resuming():
    if Trino is None:
        return None, "pyopensky is not installed in this Python, and a pull builds its query with it " \
                     "(run the tests with .venv/bin/python)"
    out, archive = tempfile.mkdtemp(), FakeArchive()
    hours = hp.windows("2025-09-01", "2025-09-01 04:00")
    asked = [int(h[0].timestamp()) for h in hours]           # how the script names an hour
    names = [f"dtw_hist_20250901_{h:02d}.parquet" for h in range(4)]
    files = lambda: sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, "*.parquet")))
    contents = lambda: [open(os.path.join(out, n), "rb").read() for n in files()]
    no_leftovers = lambda: not glob.glob(os.path.join(out, "*.tmp"))
    plan = lambda force=False: hp.make_plan(hours, out, force)

    def run(force=False):
        with quiet():
            return hp.pull(archive, plan(force), 10)

    def stops_in_hour_2(force):
        """A pull the network lets down in hour 2: did it stop there, saying so?"""
        archive.fail_at = hours[1][0]
        try:
            run(force)
            return False
        except SystemExit as e:
            return "2025-09-01 01:00Z after 1 hour(s)" in str(e.code) and "QUERY_QUEUE_FULL" in str(e.code)
        finally:
            archive.fail_at = None

    stopped_cleanly = stops_in_hour_2(False) and files() == names[:1] and no_leftovers()
    archive.empty_at = hours[2][0]                                 # an hour with nothing in the box
    run()
    carried_on = archive.calls == asked[:2] + asked[1:]
    all_four, nothing_left = files() == names, run() == 0
    empty = pq.read_table(os.path.join(out, names[2])).num_rows == 0 and \
        [(f.name, str(f.type)) for f in pq.read_schema(os.path.join(out, names[2]))] == LIVE_FILE
    before = contents()
    old_files_kept = stops_in_hour_2(True) and files() == names and contents() == before and no_leftovers()
    reads = len(et.load(sorted(glob.glob(os.path.join(out, "*.parquet"))))) == 3 * 360 * 3   # 3 aircraft, every 10 s
    shutil.rmtree(out)
    ok = all([stopped_cleanly, carried_on, all_four, nothing_left, empty, old_files_kept, reads])
    return ok, (f"a first pull cut off in hour 2 keeps hour 1 and no half file: {stopped_cleanly}; "
                f"the next run fetches hours 2 to 4 only: {carried_on}; 4 files: {all_four}; "
                f"then nothing is left to pull: {nothing_left}; an empty hour gives an empty file with the "
                f"right columns: {empty}; a re-pull that fails changes no file: {old_files_kept}; "
                f"the extractor reads the files: {reads}")


def build(hour, **what):
    """What fetch_hour() asks the library for one hour: the library's real
    code, up to the network. (the SQL, the values bound in it, what was
    handed to the library, the frame the script makes of the answer)"""
    captured, real = {}, Trino.query
    Trino.query = lambda self, stmt, cached=True, compress=False: \
        captured.update(stmt=stmt, cached=cached, compress=compress) or pd.DataFrame()
    try:
        out = hp.fetch_hour(Trino(), *hour, **what)
    finally:
        Trino.query = real
    compiled = captured["stmt"].compile()
    return str(compiled), compiled.params, captured, out


def test_query():
    if Trino is None:
        return None, "pyopensky is not installed in this Python, so the query could not be checked " \
                     "(run the tests with .venv/bin/python)"
    hour = hp.windows("2025-09-01 12:00", "2025-09-01 13:00")[0]
    sql, params, captured, out = build(hour)
    bound = lambda pattern: params[re.search(pattern, sql).group(1)]   # what is bound where the pattern matches
    epoch = lambda value: int(pd.Timestamp(value).timestamp())
    t0, t1 = int(hour[0].timestamp()), int(hour[1].timestamp())
    checks = {
        "the box, as west, south, east, north": (bound(r"lon >= :(\w+)"), bound(r"lon <= :(\w+)"),
                                                 bound(r"lat >= :(\w+)"), bound(r"lat <= :(\w+)")) == (-84.6, -82.1, 41.2, 43.2),
        "only vectors with a signal in the last 15 s": bound(r"lastcontact <= :(\w+)") == 15,
        "one hour of time": (epoch(bound(r"time >= :(\w+)")), epoch(bound(r"time <= :(\w+)"))) == (t0, t1),
        "one partition of the database": (epoch(bound(r"hour >= :(\w+)")), epoch(bound(r"hour < :(\w+)"))) == (t0, t1),
        "the 15 columns wanted, no more": re.findall(r"state_vectors_data4\.(\w+)", sql.split("FROM")[0]) == list(hp.ARCHIVE_COLUMNS),
        "results cached, and compressed": captured["cached"] and captured["compress"],
        "no rows gives an empty frame in the live feed's columns": out is not None and len(out) == 0
        and list(out.columns) == list(hp.LIVE_DTYPES),
    }
    wrong = [name for name, good in checks.items() if not good]
    return not wrong, (f"all {len(checks)} checks on the query pass" if not wrong else f"failed: {wrong}")


def test_footprint():
    if Trino is None:
        return None, "pyopensky is not installed in this Python, so the query could not be checked " \
                     "(run the tests with .venv/bin/python)"
    hour = hp.windows("2025-09-01 12:00", "2025-09-01 13:00")[0]
    sql, params, _, _ = build(hour, bounds=(42.0, -83.6, 42.4, -83.1), max_alt_m=900)
    plain = build(hour)[0]
    out, archive = tempfile.mkdtemp(), FakeArchive()
    with quiet():
        hp.pull(archive, hp.make_plan([hour], out, False), 0, (42.0, -83.6, 42.4, -83.1), 900)
    shutil.rmtree(out)
    bound = lambda pattern: params[re.search(pattern, sql).group(1)]
    either = re.search(r"\(state_vectors_data4\.baroaltitude <= :(\w+) OR state_vectors_data4\.geoaltitude <= :(\w+) "
                       r"OR state_vectors_data4\.onground\)", sql)
    checks = {
        "the box, as west, south, east, north": (bound(r"lon >= :(\w+)"), bound(r"lon <= :(\w+)"),
                                                 bound(r"lat >= :(\w+)"), bound(r"lat <= :(\w+)")) == (-83.6, -83.1, 42.0, 42.4),
        "the library is handed the same box, as west, south, east, north": archive.bounds == [(-83.6, 42.0, -83.1, 42.4)],
        "at or below the cap by either altitude, or on the ground, as one alternative":
            either is not None and (params[either.group(1)], params[either.group(2)]) == (900, 900),
        "the staleness filter and the columns are kept": bound(r"lastcontact <= :(\w+)") == 15
        and re.findall(r"state_vectors_data4\.(\w+)", sql.split("FROM")[0]) == list(hp.ARCHIVE_COLUMNS),
        "without a cap the query filters on no altitude": not any(c in plain[plain.index("WHERE"):]
                                                                  for c in ("baroaltitude", "geoaltitude", "onground")),
    }
    wrong = [name for name, good in checks.items() if not good]
    return not wrong, (f"all {len(checks)} checks on --bounds and --max-altitude-m pass" if not wrong else f"failed: {wrong}")


def test_dry_run():
    root = tempfile.mkdtemp()
    out = os.path.join(root, "archive")
    env = dict(os.environ, XDG_CONFIG_HOME=os.path.join(root, "config"), XDG_CACHE_HOME=os.path.join(root, "cache"),
               PYTHONDONTWRITEBYTECODE="1")
    script = os.path.join(HERE, "..", "scripts", "pull_opensky_history.py")
    run = lambda *more: subprocess.run([sys.executable, script, *more], capture_output=True, text=True, env=env)
    plan = run("--dry-run", "--start", "2025-09-01", "--stop", "2025-09-02", "--out", out)
    bad = run("--dry-run", "--start", "2025-09-01 06:30", "--stop", "2025-09-01 07:00", "--out", out)
    shown = "24 hour(s) of UTC time" in plan.stdout and "nothing is fetched" in plan.stdout and plan.returncode == 0 \
        and "box: latitude 41.2 to 43.2, longitude -84.6 to -82.1" in plan.stdout
    refused = bad.returncode != 0 and "whole hours" in bad.stderr
    day = ("--dry-run", "--start", "2025-09-01", "--stop", "2025-09-02", "--out", out)
    small = run(*day, "--bounds", "42.0458,-83.5784,42.3792,-83.1284", "--max-altitude-m", "900")
    flipped = run(*day, "--bounds", "43.2,-84.6,41.2,-82.1")            # the north edge given as the south
    below_sea = run(*day, "--max-altitude-m", "-5")
    footprint = (small.returncode == 0
                 and "box: latitude 42.0458 to 42.3792, longitude -83.5784 to -83.1284" in small.stdout
                 and "altitude: at or below 900 m, or on the ground" in small.stdout)
    refuses_box = flipped.returncode != 0 and "--bounds" in flipped.stderr
    refuses_cap = below_sea.returncode != 0 and "--max-altitude-m must not be negative" in below_sea.stderr
    left_nothing = not os.path.exists(out) and not os.path.exists(os.path.join(root, "config")) \
        and not os.path.exists(os.path.join(root, "cache"))
    shutil.rmtree(root)
    ok = shown and refused and left_nothing and footprint and refuses_box and refuses_cap
    return ok, (f"shows 24 hours, the Detroit-Windsor box and that it fetches nothing: {shown}; refuses a half hour: {refused}; "
                f"creates no output folder and never loads the library: {left_nothing}; "
                f"shows a smaller box and a cap: {footprint}; refuses a box with its edges crossed: {refuses_box}; "
                f"refuses a negative cap: {refuses_cap}")


def test_progress_race():
    if Trino is None:
        return None, "pyopensky is not installed in this Python (run the tests with .venv/bin/python)"

    class Result:
        """A query result whose cursor vanishes between two looks, as SQLAlchemy's does when a download ends."""
        def __init__(self):
            self.looks = 0
        @property
        def cursor(self):
            self.looks += 1
            stats = {"state": "RUNNING", "progressPercentage": 50.0}
            return type("Cursor", (), {"stats": stats})() if self.looks % 2 else None
        def fetchmany(self, n):
            return [(1, "a"), (2, "b")]
        def keys(self):
            return ["x", "y"]

    def drain(trino_class):
        with quiet():
            frames = list(trino_class.process_result(object.__new__(trino_class), Result()))
        return sum(len(f) for f in frames)

    try:
        drain(Trino)
        library_races = False
    except AttributeError:
        library_races = True                                 # the bug this guards against; if pyopensky fixes it, fine
    safe = hp.make_trino().__class__
    try:
        rows = drain(safe)
    except AttributeError as e:
        return False, f"progress polling still trips over a vanished cursor: {e}"
    return rows == 2, f"rows survive a cursor that vanishes mid-poll (installed pyopensky {'races' if library_races else 'does not race'} here)"


def main():
    tests = [test_hours, test_bounds, test_schema, test_thinning, test_resuming, test_query, test_footprint, test_dry_run,
             test_progress_race]
    skipped = failures = 0
    for t in tests:
        ok, detail = t()
        if ok is None:
            skipped += 1
            print(f"SKIP  {t.__name__[5:]:10s} {detail}")
        else:
            failures += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {t.__name__[5:]:10s} {detail}")
    print(f"{len(tests) - failures - skipped} of {len(tests) - skipped} passed"
          + (f", {skipped} skipped" if skipped else ""))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
