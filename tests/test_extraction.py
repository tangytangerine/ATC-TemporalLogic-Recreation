#!/usr/bin/env python3
"""Ground-truth tests for the altitude cleaning in extract_trajectories.py.

A few pressure-altitude reports per thousand are garbage. The extractor has
to blank exactly those and nothing legitimate, so each case below is a
sequence of reports with a known answer. Reports are about 30 s apart, as
collected, unless the case is about the spacing.

Usage: python tests/test_extraction.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "..", "scripts")))
import extract_trajectories as et  # noqa: E402

S30 = [0, 30, 60, 90, 120]
NAN = np.nan
CASES = {                                   # name: (time, pressure altitude, GNSS height, reports to blank)
    "steady": (S30, [2000, 1900, 1800, 1700, 1600], [1900, 1800, 1700, 1600, 1500], []),
    "spike_with_gnss": (S30, [2000, 1900, 48000, 1700, 1600], [1900, 1800, 750, 1600, 1500], [2]),
    "spike_at_end": ([0, 30, 60, 74], [1400, 1050, 650, 28426], [1300, 950, 550, NAN], [3]),
    "good_after_garbage": ([0, 34, 68, 102], [4600, 4175, 14025, 4150], [4500, 4075, NAN, NAN], [2]),
    "coverage_gap": ([0, 400], [500, 8000], [400, 7900], []),              # 7,500 m in 400 s: a real climb
    "climb_30_mps": (S30[:3], [300, 1200, 2100], [200, NAN, NAN], []),      # no GNSS height to compare
    "two_flights": ([0, 4000], [200, 300], [100, 200], []),                # one aircraft, hours apart
    "garbage_then_ground": ([0, 30, 60, 400], [925, 650, 2347, 200], [NAN] * 4, [2]),
    "small_spike_at_end": ([0, 30, 60, 70], [365, 274, 183, 625], [NAN, NAN, NAN, 213], [3]),   # 44 m/s on final
    "small_spike": ([0, 30, 60, 90], [1607, 2050, 1524, 1219], [1691, 1639, 1608, 1300], [1]),
    "gnss_is_wrong": (S30[:4], [9754] * 4, [9830, 9830, 10180, 9830], []),   # pressure altitude is level and fine
    "altimeter_setting": (S30[:4], [5000, 5000, 5300, 5300], [5100] * 4, []),  # the offset steps once, then stays
}


def main():
    wrong = {}
    for name, (t, baro, geo, blank) in CASES.items():
        df = pd.DataFrame({"icao24": name, "t": np.asarray(t, float),
                           "baro_altitude": np.asarray(baro, float), "geoaltitude": np.asarray(geo, float)})
        kept = [i for i, a in enumerate(et.clean_altitude(df).baro_altitude) if np.isfinite(a)]
        want = [i for i in range(len(t)) if i not in blank]
        if kept != want:
            wrong[name] = (want, kept)
    ok = not wrong
    print(f"{'PASS' if ok else 'FAIL'}  altitude cleaning   {len(CASES)} sequences of reports, each with a known answer"
          + ("" if ok else f"; wrong (indices that should survive, indices that did): {wrong}"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
