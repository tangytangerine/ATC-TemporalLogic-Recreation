#!/usr/bin/env python3
"""Ground-truth tests for the core of scripts/cluster_trajectories.py.

Builds synthetic flights whose pattern membership is known in advance and
checks that the pipeline recovers it. The fixtures include the awkward
cases met in real data: departure tracks that begin 1-3 nm past the runway
end, arrival tracks that stop short of the threshold, rollout fixes that
must be dropped, an arrival route that starts beyond the threshold, a track
too short to judge, and one-off paths that must come out as noise.

Usage: python tests/test_clustering.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "..", "scripts")))
import cluster_trajectories as ct  # noqa: E402

END = (0.0, 0.0, 0.0)            # runway end at the origin, true heading north
GRID = np.arange(0.0, 30.25, 0.5)
STEP, OVERLAP, MIN_SAMPLES = 0.5, 20.0, 5
FINAL = (0.0, -0.35)             # where an arrival track ends: 0.35 nm short of the threshold
rng = np.random.default_rng(7)   # fixed seed: the test is reproducible


def fixes(vertices):
    """Polyline in flight order -> fixes every ~2.5 nm with 0.08 nm lateral jitter."""
    v = np.asarray(vertices, float)
    out = [v[0]]
    for a, b in zip(v[:-1], v[1:]):
        for k in range(1, max(1, int(np.hypot(*(b - a)) // 2.5)) + 1):
            out.append(a + (b - a) * k / max(1, int(np.hypot(*(b - a)) // 2.5)))
    out = np.array(out)
    d = np.gradient(out, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    out = out + n * rng.normal(0, 0.08, (len(out), 1))
    return pd.DataFrame(dict(x_nm=out[:, 0], y_nm=out[:, 1],
                             t=1e6 + 30.0 * np.arange(len(out))))


def with_rollout(df):
    """Two fixes past the threshold, as a real arrival leg may have."""
    return pd.concat([df, pd.DataFrame(dict(x_nm=[0.0, 0.05], y_nm=[0.9, 1.7],
                                            t=[df.t.iloc[-1] + 30, df.t.iloc[-1] + 60]))])


def run(op, groups, eps):
    """groups: name -> list of flights. Returns [(name, cluster, role, path), ...]."""
    rows = [(name, f) for name, flights in groups.items() for f in flights]
    paths = [ct.anchored_path(f, END, op) for _, f in rows]
    P = np.array([ct.resample(*p, GRID)[0] for p in paths])
    D, usable = ct.dissimilarity(P, STEP, OVERLAP)
    assert np.allclose(D, D.T), "dissimilarity matrix is not symmetric"
    cluster, role, _ = ct.cluster_flights(D, usable, eps, MIN_SAMPLES)
    return [(name, int(c), r, p) for (name, _), c, r, p in zip(rows, cluster, role, paths)]


def test_departures():
    res = run("departure", {
        "straight": [fixes([(0, 1.5), (0, 45)]) for _ in range(8)],
        "straight 22nm": [fixes([(0, 1.5), (0, 23.5)])],     # just long enough to be judged
        "right 45": [fixes([(0, 1.5), (0, 8), (26.2, 34.2)]) for _ in range(7)],
        "left 90": [fixes([(0, 1.5), (0, 8), (-37, 8)]) for _ in range(6)],
        "s-turn": [fixes([(0, 1.5), (4, 8), (-4, 16), (4, 24), (0, 32)])],
        "short": [fixes([(0, 1.5), (0, 10.5)])],
    }, eps=0.5)
    got = {}
    for name, c, r, p in res:
        got.setdefault(name, []).append((c, r, float(p[0].min())))
    label = {n: {c for c, _, _ in v} for n, v in got.items()}
    ok = (len(label["straight"]) == len(label["right 45"]) == len(label["left 90"]) == 1
          and len(label["straight"] | label["right 45"] | label["left 90"]) == 3
          and sorted(label["straight"] | label["right 45"] | label["left 90"]) == [1, 2, 3]
          and label["straight 22nm"] == label["straight"]
          and got["s-turn"][0][:2] == (-1, "noise")
          and got["short"][0][:2] == (-1, "short")
          and 1.0 < got["straight"][0][2] < 2.0)
    return ok, (f"3 patterns {sorted(label['straight'] | label['right 45'] | label['left 90'])}, "
                f"22-nm flight joins only its own pattern, s-turn -> {got['s-turn'][0][1]}, "
                f"9-nm flight -> {got['short'][0][1]}")


def test_arrivals():
    res = run("arrival", {
        "straight-in": [fixes([(0, -45), FINAL]) for _ in range(5)]
                       + [with_rollout(fixes([(0, -45), FINAL])) for _ in range(3)],
        "dogleg": [fixes([(18, -32), (0, -12), FINAL]) for _ in range(7)],
        "via north side": [fixes([(15, 30), (-14, 8), (-14, -18), (-7, -28), (0, -22), FINAL])
                          for _ in range(6)],
        "outlier": [fixes([(-20, -40), (20, -20), FINAL])],
    }, eps=0.75)
    got = {}
    for name, c, r, p in res:
        got.setdefault(name, []).append((c, r, float(p[0].min()), float(p[0].max())))
    label = {n: {c for c, _, _, _ in v} for n, v in got.items()}
    main3 = label["straight-in"] | label["dogleg"] | label["via north side"]
    gaps = [lo for _, _, lo, _ in got["straight-in"]]
    ok = (all(len(label[n]) == 1 for n in ("straight-in", "dogleg", "via north side"))
          and sorted(main3) == [1, 2, 3]
          and label["outlier"] == {-1}
          and 0.15 < min(gaps) and max(gaps) < 0.6
          and min(hi for _, _, _, hi in got["via north side"]) > 29)
    return ok, (f"3 patterns {sorted(main3)}, outlier -> noise, tracks with rollout fixes end "
                f"{min(gaps):.2f}-{max(gaps):.2f} nm short of the threshold, route via the north "
                f"side keeps its early legs (reaches {min(hi for _, _, _, hi in got['via north side']):.0f} nm out)")


def test_fans():
    """The cap on a pattern's direction span: wide fans are cut, narrow ones are not."""
    r = np.random.default_rng(11)
    groups = [  # (label, bearings) for every flight of a synthetic runway group
        (1, 300 + 80 * r.random(900)),                 # a filled 80-degree fan through north
        (2, 40 + 20 * r.random(200)),                  # a 20-degree fan: within the cap
        (3, np.r_[100 + 10 * r.random(100), 180 + 10 * r.random(100)]),   # two beams 80 degrees apart
        (4, 350 + 20 * r.random(150)),                 # a fan across north (350 to 10)
        (5, 360 * r.random(400)),                      # all round: no mean direction
        (6, 200 + 50 * r.random(300)),                 # 50 degrees: over the cap, though no flight is 30 off the mean
        (-1, 360 * r.random(50)),                      # noise
    ]
    cluster = np.concatenate([np.full(len(b), c) for c, b in groups])
    bearing = np.concatenate([b for _, b in groups])
    new = ct.split_wide(cluster, bearing, 30.0)
    sizes = np.bincount(new[new >= 0])[1:]
    spreads = [ct.bearing_stats(bearing[new == c])[1] for c in range(1, len(sizes) + 1)]
    origins = [len(set(cluster[new == c])) for c in range(1, len(sizes) + 1)]
    n_narrow = len(set(new[cluster == 2]))
    ok = (np.array_equal(new[cluster < 0], cluster[cluster < 0])           # noise stays noise
          and (new[cluster > 0]).all()                                     # nobody is dropped
          and max(spreads) <= 30.0 + 1e-9                                  # every fan within the cap
          and max(origins) == 1                                            # patterns never merge
          and sorted(sizes.tolist(), reverse=True) == sizes.tolist()       # numbered by size
          and list(range(1, len(sizes) + 1)) == sorted(set(new) - {-1})
          and n_narrow == 1                                                # the narrow fan is left alone
          and len(set(new[cluster == 3])) == 2                             # the two beams part at the gap
          and len(set(new[cluster == 4])) == 1                             # across north is still one fan
          and len(set(new[cluster == 6])) == 2                             # 50 degrees -> two fans
          and np.array_equal(ct.split_wide(cluster, bearing, 0.0), cluster))
    return ok, (f"{len(sizes)} patterns from 6, widest fan {max(spreads):.1f} deg, 80-degree fan -> "
                f"{len(set(new[cluster == 1]))} fans, 50-degree fan -> {len(set(new[cluster == 6]))}, "
                f"two beams -> {len(set(new[cluster == 3]))}, "
                f"fan across north kept whole: {len(set(new[cluster == 4])) == 1}, limit 0 changes nothing")


def main():
    tests = [test_departures, test_arrivals, test_fans]
    failures = 0
    for t in tests:
        ok, detail = t()
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {t.__name__[5:]:12s} {detail}")
    print(f"{len(tests) - failures} of {len(tests)} passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
