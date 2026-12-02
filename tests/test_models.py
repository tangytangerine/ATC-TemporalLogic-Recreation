#!/usr/bin/env python3
"""Ground-truth tests for the core of scripts/learn_models.py.

Checks each step of the base learner against an answer known in advance:

  structure   a knee in the centroid is found where it is
  optimiser   the band returned is the true minimum of Eq. (3): its cost is
              what the paper's formula gives for it, no feasible change of
              the band lowers it, and the gap eps comes out zero
  detection   flights known to be off are flagged and the others are not,
              for a scalar feature and for the horizontal corridor
  scoring     a model reproduces, flight by flight, the robustness it was
              learned with
  occurrences anomalies counted as the paper's tables count them: separate
              excursions outside the band, on series worked out by hand

For a band of constant width the optimiser leaves out about floor(alpha N L)
flights at the top and as many at the bottom (N flights, piece of length L
nm), so alpha N L = 3.5 on 40 flights over 29.5 nm has one right answer:
the three highest and the three lowest flights.

Usage: python tests/test_models.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "..", "scripts")))
import learn_models as lm  # noqa: E402

U = np.arange(0.5, 30.01, 0.5)
LEN = U[-1] - U[0]
DU = 0.5
rng = np.random.default_rng(1)


def breakpoints(Y):
    return [float(U[min(j, len(U) - 1)]) for j in lm.piecewise(U, Y)[1:-1]]


def flagged(model):
    return sorted(int(i) for i, a in enumerate(model["anomalous"]) if a)


def cost(D, w_up, w_lo, eps, alpha):
    """Eq. (3) for a band, with every slack as small as the constraints allow."""
    r, _ = lm.robustness(D, w_up, w_lo)
    return ((w_up + w_lo) * DU).sum() - eps + np.maximum(0.0, eps / 2 - r).sum() / (alpha * len(D))


def test_structure():
    got = {
        "a straight line": breakpoints((50 * U + 10)[:, None]),
        "a knee at 12 nm": breakpoints(np.where(U < 12, 50 * U, 600 + 10 * (U - 12))[:, None]),
        "knees at 8 and 22 nm": breakpoints(np.where(U < 8, 40 * U, np.where(U < 22, 320 + 5 * (U - 8),
                                                                          390 + 60 * (U - 22)))[:, None]),
    }
    ok = got["a straight line"] == [] and got["a knee at 12 nm"] == [12.0] \
        and got["knees at 8 and 22 nm"] == [8.0, 22.0]
    noise = [rng.normal(0, 1, (len(U), 1)) for _ in range(20)]                    # no structure to find
    noise += [np.c_[rng.normal(0, 1, len(U)), 50 * U] for _ in range(20)]         # one exact line, one noisy
    spurious = sum(len(lm.piecewise(U, y)) > 2 for y in noise)
    return ok and spurious == 0, ("; ".join(f"{k} -> {v or 'no breakpoint'}" for k, v in got.items())
                                  + f"; spurious knees on 40 noise-only centroids: {spurious}")


def test_detection():
    S = 200 * U + 500 + rng.normal(0, 30, (40, len(U)))      # a straight centroid: one piece
    high, low = [3, 17, 31], [5, 12, 38]                     # six flights 300 m off for the whole window
    S[high] += 300.0
    S[low] -= 300.0
    want = sorted(high + low)
    got = {t: flagged(lm.fit_model(U, S, 3.5 / (40 * LEN), taper=t)) for t in (False, True)}
    ok = all(v == want for v in got.values())
    return ok, (f"expected {want}; constant width -> {got[False]}, wedge -> {got[True]}")


def test_horizontal():
    X = rng.normal(0, 0.05, (30, len(U)))                    # a straight track north, flown with a little scatter
    late = np.ix_([2, 9], U >= 15)                           # four aircraft drift 0.5 nm off from 15 nm on
    X[late] += 0.5
    X[np.ix_([20, 25], U >= 15)] -= 0.5
    Y = np.tile(U, (30, 1))
    px, py = lm.nanmean(X), lm.nanmean(Y)
    pieces = lm.piecewise(U, np.c_[px, py])
    m = lm.fit_model(U, lm.cross_track(X, Y, px, py, pieces), 2.5 / (30 * LEN), pieces)
    got = flagged(m)
    return got == [2, 9, 20, 25] and len(pieces) == 2, f"expected [2, 9, 20, 25] (alpha N L = 2.5 -> two each side), got {got}"


def test_optimiser():
    S = 1000 * (1 - np.exp(-U / 8)) + rng.normal(0, 30, (40, len(U)))
    S[[3, 17, 31]] += np.where((U >= 10) & (U <= 15), 400.0, 0.0)   # three local bumps
    D, alpha, out = S - lm.nanmean(S), 0.002, {}
    for taper in (False, True):
        m = lm.fit_model(U, S, alpha, taper=taper)
        w_up, w_lo, eps = np.asarray(m["w_up"]), np.asarray(m["w_lo"]), m["eps"]
        same = abs(cost(D, w_up, w_lo, eps, alpha) - m["cost"]) <= 1e-9 * abs(m["cost"])
        edges = [int(np.argmin(np.abs(U - p))) for p in m["pieces"]]
        best = np.inf
        for _ in range(400):                                 # other bands the model is allowed to have
            a, b = w_up.copy(), w_lo.copy()
            for i0, i1 in zip(edges[:-1], edges[1:]):
                for arr in (a, b):
                    if rng.random() < 0.5:
                        if taper:
                            v = np.maximum(arr[[i0, i1 - 1]] + rng.normal(0, 6, 2), 0)
                            arr[i0:i1] = np.linspace(v[0], v[1], i1 - i0)
                        else:
                            arr[i0:i1] = max(arr[i0] + rng.normal(0, 6), 0)
            best = min(best, cost(D, a, b, eps, alpha))
        out[taper] = same and best >= m["cost"] - 1e-9 * abs(m["cost"]) and eps == 0.0
    return all(out.values()), (f"cost matches Eq. (3), 800 feasible alternative bands never cheaper, eps = 0: "
                               f"constant width {out[False]}, wedge {out[True]}")


def test_scoring():
    S = 1000 * (1 - np.exp(-U / 8)) + rng.normal(0, 30, (40, len(U)))
    S[3] += np.where((U >= 10) & (U <= 15), 400.0, 0.0)
    m = lm.fit_model(U, S, 0.002)
    same = all(abs(lm.score(m, U, s)[0] - r) < 1e-9 for s, r in zip(S, m["r"]))
    return same, f"score() reproduces all {len(S)} training robustness values: {same}"


def test_occurrences():
    """Anomaly occurrences, as the paper's tables count them: separate excursions outside the band."""
    w = np.ones(7)                                           # a band of +-1 around the centroid
    cases = {                                                # deviation series -> occurrences, by hand
        "inside": ([0, 0.5, -0.5, 1, -1, 0, 0], 0),          # on the bound is not outside
        "out once": ([0, 2, 3, 2, 0, 0, 0], 1),
        "out twice": ([0, 2, 0, 0, 2, 2, 0], 2),
        "above, then straight below": ([0, 2, -2, 0, 0, 0, 0], 2),
        "a gap in the data inside an excursion": ([0, 2, np.nan, 2, 0, 0, 0], 1),
        "both ends": ([-3, 0, 0, 0, 0, 0, 1.5], 2),
        "within TOL of the bound": ([0, 1 + 1e-9, 0, 0, 0, 0, 0], 0),
    }
    got = {k: int(lm.excursions(np.array(v, float), w, w)[0]) for k, (v, _) in cases.items()}
    by_hand = all(got[k] == n for k, (_, n) in cases.items())
    # on a learned model: a flight has occurrences exactly when it is anomalous, and scoring it again
    # through occurrences() gives the same count
    S = 1000 * (1 - np.exp(-U / 8)) + rng.normal(0, 30, (40, len(U)))
    S[5] += np.where(((U >= 5) & (U <= 8)) | ((U >= 20) & (U <= 23)), 300.0, 0.0)   # out twice
    m = lm.fit_model(U, S, 0.002)
    occ = np.asarray(m["occurrences"])
    same_flags = np.array_equal(occ > 0, np.asarray(m["anomalous"]))
    rescored = all(lm.occurrences(m, U, s) == o for s, o in zip(S, occ))
    ok = by_hand and same_flags and rescored and occ[5] == 2
    return ok, (f"{sum(got[k] == n for k, (_, n) in cases.items())} of {len(cases)} hand-worked series right; "
                f"occurrences > 0 exactly for anomalous flights: {same_flags}; occurrences() reproduces "
                f"training counts: {rescored}; a flight out twice counts {occ[5]}")


def test_refit_pieces():
    """Refitting a model on its own flights with its stored breakpoints, as a
    parameter update does, gives back the same band. A climb then a level-off,
    with a spread that grows with distance, so a band leaking from the last
    piece into the first would show."""
    S = np.minimum(300 * U, 3000) + rng.normal(0, 1, (300, 1)) * (30 + 40 * U)
    m = lm.fit_model(U, S, 0.0002)
    m2 = lm.fit_model(U, S, 0.0002, lm.piece_indices(m))
    same = np.allclose(m["w_up"], m2["w_up"]) and np.allclose(m["w_lo"], m2["w_lo"])
    return same and len(m["pieces"]) > 2, (f"{len(m['pieces']) - 1} pieces; band at u = {U[0]}: "
                                           f"+{m['w_up'][0]:.0f} m, after refitting +{m2['w_up'][0]:.0f} m")


def test_features():
    """A flight climbing 100 m per nm at a steady 100 m/s: h-dot = 100 x 100 / 1852 = 5.40 m/s."""
    paths = pd.DataFrame({"flight_id": "d", "u_nm": U, "x_nm": 0.0, "y_nm": U, "t": 30.0 * np.arange(len(U))})
    fixes = {"d": pd.DataFrame({"t": 30.0 * np.arange(len(U)), "op": "departure",
                                "alt_m": 500 + 100 * U, "spd_mps": 100.0})}
    d = lm.feature_table(paths, fixes)
    fixes["a"] = fixes["d"].assign(op="arrival")              # same profile flown the other way, to the threshold
    paths_a = paths.assign(flight_id="a", t=paths.t[::-1])
    a = lm.feature_table(paths_a, fixes).set_index("flight_id").loc["a"]
    inner = slice(lm.SPER_WINDOW, len(U) - lm.SPER_WINDOW)
    ok = (np.allclose(d.SPER[inner], 100 * 100 / 1852) and np.allclose(a.SPER[inner], -100 * 100 / 1852)
          and np.allclose(d.STE, 500 + 100 * U + 100 ** 2 / (2 * lm.G))
          and a.u_nm.is_monotonic_increasing)
    return ok, (f"SPER of a 100 m/nm climb at 100 m/s: departure {d.SPER[inner].mean():.2f}, arrival "
                f"{a.SPER[inner].mean():.2f} m/s (expected +5.40 and -5.40); STE consistent: {ok}")


def main():
    tests = [test_structure, test_optimiser, test_detection, test_horizontal, test_scoring, test_occurrences, test_refit_pieces,
             test_features]
    failures = 0
    for t in tests:
        ok, detail = t()
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {t.__name__[5:]:12s} {detail}")
    print(f"{len(tests) - failures} of {len(tests)} passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
