#!/usr/bin/env python3
"""Offline regression tests for scripts/pull_opensky_live.py (no network).

Drives the collector's main() with a fake API client and a fake clock, so
each scenario replays in milliseconds:

  hour boundary   a poll issued just after the hour rolls over is still
                  stamped 21:59:58 by the server; it must join the 21:00
                  file, not replace it. Replacing it overwrote four hours
                  of collected data (22:00 Nov 19; 04:00, 19:00, 21:00
                  Nov 20 2026).
  killed process  snapshots already fetched must be on disk
  restart         a second run in the same hour adds to the first run's file
  duplicate       the same snapshot fetched twice is stored once

Usage:
    python tests/test_collector.py                 # the project's collector
    python tests/test_collector.py path/to/other.py  # e.g. the version before the fix
"""
import contextlib
import importlib.util
import io
import os
import signal
import sys
import tempfile
from datetime import datetime, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.normpath(os.path.join(HERE, "..", "scripts", "pull_opensky_live.py"))


def load_collector(path=SCRIPT):
    spec = importlib.util.spec_from_file_location("pull_opensky_live", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def utc(iso: str) -> float:
    return datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp()


class Clock:
    def __init__(self, start: float):
        self.t = start


class FakeTime:                       # stands in for the time module
    def __init__(self, clock):
        self.clock = clock

    def time(self):
        return self.clock.t

    def sleep(self, seconds):
        self.clock.t += seconds


class FakeDatetime:                   # stands in for the datetime class
    def __init__(self, clock):
        self.clock = clock

    def now(self, tz):
        return datetime.fromtimestamp(self.clock.t, tz)


class FakeClient:
    """One snapshot per call, with three aircraft, stamped like the API does."""

    def __init__(self, clock, stamp, crash_on):
        self.clock, self.stamp, self.crash_on, self.calls = clock, stamp, crash_on, 0

    def states(self, extended=True):
        self.calls += 1
        if self.calls == self.crash_on:
            raise RuntimeError("killed")   # anything but a RequestException
        return pd.DataFrame({"icao24": ["a1b2c3", "d4e5f6", "0a7b8c"],
                             "callsign": ["DAL1", "UAL2", "EDV3"],
                             "lat": [42.1, 42.2, 42.3], "lon": [-83.3, -83.4, -83.5],
                             "fetch_time": self.stamp(self.clock.t)})


def snapshot(stamp):
    return FakeClient(Clock(0), lambda _: stamp, None).states()


def run(mod, out_dir, start, interval, minutes, stamp=None, crash_on=None):
    """Run the collector against the fake clock; returns an error text or None."""
    clock = Clock(utc(start))
    mod.time, mod.datetime = FakeTime(clock), FakeDatetime(clock)
    mod.Client = lambda cid, csec: FakeClient(clock, stamp or (lambda local: local - 1), crash_on)
    sys.argv = ["pull_opensky_live.py", "--interval", str(interval),
                "--minutes", str(minutes), "--out-dir", out_dir]
    os.environ.update(OPENSKY_CLIENT_ID="id", OPENSKY_CLIENT_SECRET="secret")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    except RuntimeError as e:
        return str(e)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    return None


def read(out_dir, day_hour):
    path = os.path.join(out_dir, f"dtw_live_{day_hour}.parquet")
    return pd.read_parquet(path) if os.path.exists(path) else None


def test_hour_boundary(mod):
    with tempfile.TemporaryDirectory() as d:
        # what the collector had built up during the 21:00 hour
        pd.concat([snapshot(utc("2026-11-19 21:59:00")), snapshot(utc("2026-11-19 21:59:15"))]
                  ).to_parquet(os.path.join(d, "dtw_live_20261119_21.parquet"), index=False)
        # polls at 21:59:45, 22:00:00, 22:00:15, 22:00:30 local time; the one
        # issued at 22:00:00 left two seconds earlier and is stamped 21:59:58
        run(mod, d, "2026-11-19 21:59:45", interval=15, minutes=1.0,
            stamp=lambda local: local - (2 if local % 3600 == 0 else 1))
        h21, h22 = read(d, "20261119_21"), read(d, "20261119_22")
        n21 = h21.fetch_time.nunique() if h21 is not None else 0
        n22 = h22.fetch_time.nunique() if h22 is not None else 0
        ok = n21 == 4 and n22 == 2
        return ok, f"21:00 file holds {n21} of 4 snapshots, 22:00 file {n22} of 2"


def test_killed_process(mod):
    with tempfile.TemporaryDirectory() as d:
        err = run(mod, d, "2026-11-19 22:10:05", interval=15, minutes=5, crash_on=3)
        h22 = read(d, "20261119_22")
        n = h22.fetch_time.nunique() if h22 is not None else 0
        return err == "killed" and n == 2, f"after a kill on poll 3, {n} of 2 fetched snapshots are on disk"


def test_restart_same_hour(mod):
    with tempfile.TemporaryDirectory() as d:
        run(mod, d, "2026-11-19 22:10:05", interval=15, minutes=0.5)
        run(mod, d, "2026-11-19 22:20:00", interval=15, minutes=0.5)   # stamps 22:19:59, 22:20:14
        h22 = read(d, "20261119_22")
        n = h22.fetch_time.nunique() if h22 is not None else 0
        dup = int(h22.duplicated(["icao24", "fetch_time"]).sum()) if h22 is not None else 0
        return n == 4 and dup == 0, f"second run in the hour: {n} of 4 snapshots in the file, {dup} duplicate rows"


def test_duplicate_snapshot(mod):
    with tempfile.TemporaryDirectory() as d:
        run(mod, d, "2026-11-19 22:30:05", interval=15, minutes=0.5,
            stamp=lambda local: utc("2026-11-19 22:30:04"))
        h22 = read(d, "20261119_22")
        n = len(h22) if h22 is not None else 0
        return n == 3, f"same snapshot fetched twice -> {n} rows stored (expected 3)"


def main():
    # optional argument: another copy of the collector to test against
    mod = load_collector(os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else SCRIPT)
    tests = [test_hour_boundary, test_killed_process, test_restart_same_hour,
             test_duplicate_snapshot]
    failures = 0
    for t in tests:
        ok, detail = t(mod)
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {t.__name__[5:]:20s} {detail}")
    print(f"{len(tests) - failures} of {len(tests)} passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
