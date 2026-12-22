#!/usr/bin/env python3
"""Ground-truth tests for the core of scripts/learn_models.py.

Checks each step of the base learner against an answer known in advance:

  structure   a knee in the centroid is found where it is
  optimiser   the band returned is the true minimum of Eq. (3): its cost is
              what the paper's formula gives for it, no feasible change of
              the band lowers it, and the gap eps comes out zero, for every
              band type (constant, wedge, continuous piecewise linear)
  continuous  continuous piecewise-linear bands: linear between the
              breakpoints and continuous across them, the exact envelope of
              flights whose spread grows linearly, the same optimum as the
              program with every grid point kept (no hull reduction), and a
              cost between the wedge's and a single strip's
  detection   flights known to be off are flagged and the others are not,
              for a scalar feature and for the horizontal corridor
  centre      offsets added to the piecewise-linear fit of the centroid:
              equal to the centroid when the centroid is piecewise linear,
              otherwise the least-squares continuous fit, linear between the
              breakpoints; the horizontal reference path straight on every
              piece; robustness reproduced from the stored model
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
    got = {b: flagged(lm.fit_model(U, S, 3.5 / (40 * LEN), bands=b)) for b in lm.BANDS}
    ok = all(v == want for v in got.values())
    return ok, f"expected {want}; " + ", ".join(f"{b} -> {v}" for b, v in got.items())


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
    for kind in lm.BANDS:
        m = lm.fit_model(U, S, alpha, bands=kind)
        w_up, w_lo, eps = np.asarray(m["w_up"]), np.asarray(m["w_lo"]), m["eps"]
        same = abs(cost(D, w_up, w_lo, eps, alpha) - m["cost"]) <= 1e-9 * abs(m["cost"])
        edges = lm.piece_indices(m)                         # the last edge is one past the end
        best = np.inf
        for _ in range(400):                                 # other bands the model is allowed to have
            a, b = w_up.copy(), w_lo.copy()
            if kind == "continuous":                         # move the offsets at the breakpoints
                kn = np.asarray(m["knots"])
                for arr in (a, b):
                    v = np.interp(kn, U, arr)
                    move = rng.random(len(kn)) < 0.5
                    v = np.maximum(v + move * rng.normal(0, 6, len(kn)), 0)
                    arr[:] = np.interp(U, kn, v)
            else:
                for i0, i1 in zip(edges[:-1], edges[1:]):
                    for arr in (a, b):
                        if rng.random() < 0.5:
                            if kind == "wedge":
                                v = np.maximum(arr[[i0, i1 - 1]] + rng.normal(0, 6, 2), 0)
                                arr[i0:i1] = np.linspace(v[0], v[1], i1 - i0)
                            else:
                                arr[i0:i1] = max(arr[i0] + rng.normal(0, 6), 0)
            best = min(best, cost(D, a, b, eps, alpha))
        out[kind] = same and best >= m["cost"] - 1e-9 * abs(m["cost"]) and eps == 0.0
    return all(out.values()), ("cost matches Eq. (3), 400 feasible alternative bands each never cheaper, eps = 0: "
                               + ", ".join(f"{k} {v}" for k, v in out.items()))


def full_program(D, u, pieces, alpha):
    """Eq. (3) with continuous piecewise-linear bands, every grid point of every flight a row:
    written out independently of fit_bounds (no hull reduction), for comparison."""
    from scipy.optimize import linprog
    N, M = D.shape
    kn = np.r_[u[pieces[:-1]], u[-1]]
    K1 = len(kn)
    H = np.array([np.interp(u, kn, np.eye(K1)[j]) for j in range(K1)]).T     # hat functions, (M, K+1)
    du = u[1] - u[0]
    nv = 2 * K1 + 1 + N
    c = np.r_[du * H.sum(0), du * H.sum(0), -1.0, np.full(N, 1 / (alpha * N))]
    A, b = [], []
    for i in range(N):
        for j in range(M):
            if not np.isfinite(D[i, j]):
                continue
            row = np.zeros(nv); row[:K1] = -H[j]; row[2 * K1] = 0.5; row[2 * K1 + 1 + i] = -1
            A.append(row); b.append(-D[i, j])
            row = np.zeros(nv); row[K1:2 * K1] = -H[j]; row[2 * K1] = 0.5; row[2 * K1 + 1 + i] = -1
            A.append(row); b.append(D[i, j])
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=[(0, None)] * nv, method="highs")
    return res.fun


def test_continuous():
    # 1. flights whose spread grows linearly: the band is exactly their envelope
    z = np.r_[1.0, -1.0, rng.uniform(-1, 1, 38)]
    S = 100 + 20 * U + np.outer(z, 10 + 4 * U)          # one straight centroid, spread 10 + 4u
    S -= S.mean(0) - (100 + 20 * U)                     # centroid exactly 100 + 20u
    m = lm.fit_model(U, S, 1e-6, bands="continuous")    # alpha this small: every flight inside
    D = S - lm.nanmean(S)
    env_up, env_lo = D.max(0), -D.min(0)
    exact = np.allclose(m["w_up"], env_up, atol=1e-6) and np.allclose(m["w_lo"], env_lo, atol=1e-6)
    strip = lm.fit_model(U, S, 1e-6, bands="constant")
    # 2. on a bent profile with local bumps: piecewise linear with kinks only at the breakpoints,
    #    continuous across them, non-negative, and the same optimum as the full program
    S2 = 1000 * (1 - np.exp(-U / 8)) + rng.normal(0, 30, (30, len(U)))
    S2[[3, 17]] += np.where((U >= 10) & (U <= 15), 400.0, 0.0)
    alpha = 0.002
    m2 = lm.fit_model(U, S2, alpha, bands="continuous")
    kn = np.asarray(m2["knots"])
    lin = all(np.allclose(np.interp(U, kn, np.interp(kn, U, np.asarray(m2[w]))), m2[w], atol=1e-8)
              for w in ("w_up", "w_lo"))
    nonneg = min(min(m2["w_up"]), min(m2["w_lo"])) >= 0
    full = full_program(S2 - lm.nanmean(S2), U, np.asarray(lm.piece_indices(m2)), alpha)
    same_opt = abs(full - m2["cost"]) <= 1e-7 * abs(full)
    # 3. its cost lies between the wedge's (a larger family) and one strip's (a smaller one)
    w = lm.fit_model(U, S2, alpha, lm.piece_indices(m2), bands="wedge")["cost"]
    one = lm.fit_model(U, S2, alpha, [0, len(U)], bands="constant")["cost"]
    ordered = w <= m2["cost"] + 1e-9 and m2["cost"] <= one + 1e-9
    ok = exact and lin and nonneg and same_opt and ordered and len(kn) == len(m2["pieces"])
    return ok, (f"linear spread: band = envelope {exact} (tightness {m['tightness']:.0f} vs strip "
                f"{strip['tightness']:.0f}); {len(kn) - 1} pieces, linear between and continuous at the "
                f"breakpoints {lin}, non-negative {nonneg}; cost {m2['cost']:.2f} = full program {full:.2f}: "
                f"{same_opt}; wedge {w:.2f} <= continuous <= one strip {one:.2f}: {ordered}")


def test_center():
    # 1. a centroid that is already piecewise linear: the fit is the centroid, the model the same
    base = np.where(U < 12, 50 * U, 600 + 10 * (U - 12))
    S = base + rng.normal(0, 20, (60, 1)) * np.ones(len(U))       # each flight a constant offset
    S -= S.mean(0) - base                                         # centroid exactly the knee
    a = lm.fit_model(U, S, 0.002, bands="continuous")
    b = lm.fit_model(U, S, 0.002, bands="continuous", center="piecewise")
    # (the optimal band need not be unique here, so compare the optimum and the verdicts)
    same = (np.allclose(a["center"], b["center"]) and abs(a["cost"] - b["cost"]) <= 1e-9 * abs(a["cost"])
            and a["anomalous"] == b["anomalous"])
    # 2. a curved centroid: the reference is its continuous least-squares fit at the breakpoints
    S2 = 1000 * (1 - np.exp(-U / 8)) + rng.normal(0, 30, (40, len(U)))
    m = lm.fit_model(U, S2, 0.002, bands="continuous", center="piecewise")
    c, cen = np.asarray(m["center"]), np.asarray(m["centroid"])
    kn = np.asarray(m["knots"])
    linear = np.allclose(np.interp(U, kn, np.interp(kn, U, c)), c, atol=1e-9)
    B, _ = lm.band_basis(U, np.asarray(lm.piece_indices(m)), "continuous")
    orthogonal = np.abs(B.T @ (cen - c)).max() < 1e-6 * np.abs(cen).max()      # normal equations
    rescored = all(abs(lm.score(m, U, x)[0] - r) < 1e-9 for x, r in zip(S2, m["r"]))
    # 3. the horizontal reference: straight on every piece, band centred on it
    n = 30
    Y = np.tile(U, (n, 1))
    X = 0.02 * (U - 15) ** 2 / 15 + rng.normal(0, 0.05, (n, len(U)))       # a gentle curve
    rows = [pd.DataFrame({"flight_id": f"f{i:02d}", "u_nm": U, "x_nm": X[i], "y_nm": Y[i],
                          "altitude": 300 * U, "speed": 100 + U, "STE": 300 * U, "SPER": 5.0}) for i in range(n)]
    ms = lm.pattern_models("T", pd.concat(rows, ignore_index=True), U, 0.002, bands="continuous", center="piecewise")
    h = ms["horizontal"]
    px, py = np.asarray(h["path"]["x"]), np.asarray(h["path"]["y"])
    idx = lm.piece_indices(h)
    straight = all(abs(np.cross(np.c_[px[a + 1:b] - px[a], py[a + 1:b] - py[a]],
                                [px[b - 1] - px[a], py[b - 1] - py[a]])).max() < 1e-9
                   for a, b in zip(idx[:-1], idx[1:]) if b - a > 2)
    lat = lm.cross_track(X, Y, px, py, idx)
    hor_rescored = all(abs(lm.score(h, U, x)[0] - r) < 1e-9 for x, r in zip(lat, h["r"]))
    ok = same and linear and orthogonal and rescored and straight and np.allclose(h["center"], 0) and hor_rescored
    return ok, (f"piecewise-linear centroid unchanged {same}; curved centroid: fit linear between the "
                f"{len(kn) - 1} pieces {linear}, least squares {orthogonal}, robustness reproduced {rescored}; "
                f"horizontal path straight on each piece {straight}, centred {np.allclose(h['center'], 0)}, "
                f"robustness reproduced {hor_rescored}")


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
    same = {}
    for kind in lm.BANDS:
        m = lm.fit_model(U, S, 0.0002, bands=kind)
        m2 = lm.fit_model(U, S, 0.0002, lm.piece_indices(m), bands=kind)
        same[kind] = np.allclose(m["w_up"], m2["w_up"]) and np.allclose(m["w_lo"], m2["w_lo"])
    return all(same.values()) and len(m["pieces"]) > 2, (
        f"{len(m['pieces']) - 1} pieces; same band after refitting with the stored breakpoints: "
        + ", ".join(f"{k} {v}" for k, v in same.items()))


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
    tests = [test_structure, test_optimiser, test_continuous, test_center, test_detection, test_horizontal, test_scoring, test_occurrences, test_refit_pieces,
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
