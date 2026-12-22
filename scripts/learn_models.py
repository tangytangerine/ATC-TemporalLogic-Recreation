#!/usr/bin/env python3
"""Learn one anomaly-detection model per pattern and feature: the paper's
base learning algorithm (Sec. 2.2), which builds the initial model library.

For each pattern (from cluster_trajectories.py) and each of the five
features (horizontal, altitude, speed, STE, SPER) the paper does three
things, and so does this script:

  structure   Where does the centroid (the mean flight of the pattern)
              change slope? Found by piecewise regression: the best
              piecewise-linear fit of the centroid gives the breakpoints.
  parameters  The model is an upper and a lower bound around the centroid,
              offsets above and below it that are linear in u between the
              breakpoints and continuous across them (the paper's Fig. 5),
              chosen to minimise the paper's Eq. (3):

                  f = tightness - eps + (1 / alpha N) * sum_i mu_i

              tightness  cumulative distance between the bounds and the
                         centroid along the path
              eps        the gap between normal and anomalous flights, to
                         be maximised, hence -eps. The PDF text drops the
                         minus sign; Jones et al. (2014), whose one-class
                         SVM objective Eq. (3) adapts, write "- eps".
                         With this tightness the optimum eps is 0: see
                         fit_bounds
              mu_i       hinge loss, positive when flight i comes within
                         eps/2 of a bound or crosses it
              alpha      tightness-versus-slack trade-off
              Everything is linear in the unknowns, so this is a linear
              program and the optimum is exact.
  robustness  r_i = signed distance of flight i from its bound where the
              flight is closest to it. Negative means anomalous; anomalous
              flights' r is rescaled to [0, 1] (their r-hat).

The shape of the offsets is set by --bands:

  continuous  (default) each offset is piecewise linear and continuous: its
              parameters are its values at the breakpoints and at the end
              of the domain, interpolated linearly in between. The band
              widens and narrows with the flights, as in the paper's
              example regions (Fig. 5), and never jumps
  wedge       linear on each piece, but free to jump at a breakpoint
  constant    a strip of constant width on each piece (the earlier default)

The offsets are added to the centroid itself by default: the piecewise fit
only places the breakpoints. With --center piecewise they are added instead
to the continuous piecewise-linear least-squares fit of the centroid, knots
at the breakpoints (each moved by at most a grid point or two to where that
fit is best), so the centre and both bounds are piecewise linear; for the
horizontal feature the reference path is the piecewise-linear fit of the
centroid path. On KDTW-ARR-03R-P5 this changes the flights flagged by at
most a few per alpha (scripts/learn_models.py --center).

Each is linear in its parameters, so Eq. (3) stays a linear program (see
band_basis and fit_bounds). The three are nested in what they can fit:
wedge > continuous > one strip for the whole domain, so a wedge is never
looser than a continuous band, which is never looser than one strip. On
KDTW-ARR-03R-P5 (404 flights) the continuous band is 4-16% narrower than
the constant one, feature by feature, and the wedge 1-7% narrower again.
Narrower bands leave more new flights outside: learning from 300 of its
flights and scoring the rest, 3.4% of held-out flights are flagged per
feature with continuous bands, 2.7% with constant and 4.4% with wedges
(scripts/compare_bands.py). The held-out table below is for the constant
and wedge bands, as measured by scripts/evaluate_models.py before
continuous bands existed.

The paper gives no value for alpha. With constant-width bands the
optimiser leaves out, on each side of each piece, the flights beyond the
point where including the next one costs more than leaving it, so the
share of flights it flags is almost the same for every feature and grows
with alpha. On three months of KDTW traffic (100 to 5,000 flights per
pattern) the share flagged in the sample the models were learned from is
0.9, 3.0, 8.0, 19 and 65 per 1000 flights at alpha 0.00005, 0.0001,
0.0002, 0.0004 and 0.0012. The paper's tables average 6.7 per 1000 per
feature (3.3 for STE to 15.8 for horizontal anomalies of arrivals), so
the default is 0.0002. Their spread across features would need a
different alpha per feature, which the paper does not describe. The
earlier default, 0.0012, was chosen on two days of data with 20-60
flights per pattern, where it flagged 7 per 1000: with so few flights a
band encloses nearly all of them, and the same alpha on the archive flags
65 per 1000.

Known limit: a model is only as good as its sample. Scoring held-out
flights (learn on some flights of a pattern, score the rest; run it with
scripts/evaluate_models.py) gives this share of new flights flagged, at
the default alpha, by the number of flights learned from:

    flights learned from       20      50     100     200     400     800
    constant-width bands    25-33%  10-13%  5.5-7.4% 3.1-3.6% 1.8-2.1% 1.5-1.6%
    wedge-shaped bands      34-48%  15-22%    8-13%  4.8-6.7% 2.6-3.3% 1.7-2.1%

The share falls roughly as N^-1. Hence a pattern needs MIN_FLIGHTS (100)
flights before a model is learned from it; at that size 6-7% of new
flights are flagged, at 400 about 2%. Flags are candidates for a
subject-matter expert, not findings. For the paper's 6.7 per 1000
in-sample, about 15-20 per 1000 new flights would be flagged at this
alpha.

Altitude and ground speed are the aircraft's own reports at the resampled
path points; STE and SPER are synthesised from them. Nothing is divided by
the recorded time: in the live feed about a quarter of the flights carry
stretched timestamps (the archive is free of it), while position, altitude
and the reported speeds agree with each other.

Inputs : data/clusters/paths_resampled.parquet, flights_clusters.csv
         data/trajs/flights.parquet
Outputs: data/models/model_library.json    the models, one per pattern and
                                            feature, with their parameters
         data/models/flight_scores.csv     robustness of every flight
                                            against every model
         data/models/anomaly_summary.csv   anomalies per 1000 flights,
                                            as in the paper's Tables 1-2
         data/models/figures/<pattern>.png what each model looks like

Usage:
    python scripts/learn_models.py
    python scripts/learn_models.py --bands constant --alpha 0.002 --no-plot
    python scripts/learn_models.py --pattern KDTW-ARR-03R-P5 --out data/models_one
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

FEATURES = ["horizontal", "altitude", "speed", "STE", "SPER"]
UNITS = {"horizontal": "nm", "altitude": "m", "speed": "m/s", "STE": "m", "SPER": "m/s"}
G = 9.81
SPER_WINDOW = 4        # grid points either side for the altitude slope (2 nm on the 0.5-nm grid)
ALPHA = 0.0002         # Eq. (3) trade-off; see --alpha
MIN_FLIGHTS = 100      # flights a pattern needs before a model is learned; see the note at the top
MIN_COVER = 0.5        # share of them that must have data at a path point
MAX_PIECES = 3          # most pieces a model may have (was 5)
MIN_PIECE_NM = 4.0
PENALTY = 3.0          # BIC penalty per piece, times this. Plain BIC (1.0) puts a knee into
                       # 17-31% of purely noisy one-coordinate centroids, because it does not
                       # pay for the search over breakpoints; 3.0 brings that to 0% while real
                       # patterns keep 4.2 pieces on average (4.8 at 1.0)
TOL = 1e-6            # a robustness below -TOL (feature units) makes a flight anomalous

HERE = os.path.dirname(os.path.abspath(__file__))
CLUSTERS = os.path.normpath(os.path.join(HERE, "..", "data", "clusters"))
TRAJ = os.path.normpath(os.path.join(HERE, "..", "data", "trajs"))
OUT_DEFAULT = os.path.normpath(os.path.join(HERE, "..", "data", "models"))


class Fixes:
    """flight_id -> that flight's fixes, as feature_table() asks for them.

    The fixes are looked up by position rather than by holding a table per
    flight: with three months of data there are 80,000 of them.
    """

    def __init__(self, flights: pd.DataFrame):
        self.flights = flights
        self.where = flights.groupby("flight_id", sort=False).indices

    def __getitem__(self, fid):
        return self.flights.iloc[self.where[fid]]


def feature_table(paths: pd.DataFrame, fixes) -> pd.DataFrame:
    """Altitude, speed, STE and SPER of each flight at its resampled points.

    fixes: flight_id -> that flight's fixes. Altitude and speed are the
    aircraft's own reports, interpolated between fixes in the order they were
    received (for arrivals time runs backwards along u; np.interp only needs
    the fixes to be in time order).

    SPER (h-dot) is synthesised from them, as the paper does with its derived
    features: (altitude change per nautical mile) x ground speed, taken over
    a window of SPER_WINDOW grid points either side. It is not obtained by
    dividing by the recorded time, which is stretched for part of this feed.
    Per flight its mean matches the vertical rate the aircraft reports
    (correlation 0.99), and it is less jumpy.
    """
    out = []
    for fid, p in paths.groupby("flight_id", sort=False):
        g = fixes[fid].sort_values("t")
        order = np.argsort(p["u_nm"].to_numpy(), kind="stable")
        q = p.iloc[order]
        t, gt = q["t"].to_numpy(), g["t"].to_numpy()
        alt = np.interp(t, gt, g["alt_m"].to_numpy())
        spd = np.interp(t, gt, g["spd_mps"].to_numpy())
        uu = q["u_nm"].to_numpy()
        i = np.arange(len(q))
        lo, hi = np.maximum(i - SPER_WINDOW, 0), np.minimum(i + SPER_WINDOW, len(q) - 1)
        sper = np.full(len(q), np.nan)
        ok = hi > lo
        sper[ok] = (alt[hi[ok]] - alt[lo[ok]]) / (uu[hi[ok]] - uu[lo[ok]]) * spd[ok] / 1852.0
        if g["op"].iloc[0] == "arrival":
            sper = -sper                    # for arrivals u counts down: du/dt = -ground speed
        out.append(pd.DataFrame({
            "flight_id": fid, "u_nm": uu,
            "x_nm": q["x_nm"].to_numpy(), "y_nm": q["y_nm"].to_numpy(),
            "altitude": alt, "speed": spd,
            "STE": alt + spd ** 2 / (2 * G),   # specific total energy
            "SPER": sper}).iloc[np.argsort(order, kind="stable")])
    return pd.concat(out, ignore_index=True)


def to_matrix(t: pd.DataFrame, grid: np.ndarray, col: str) -> np.ndarray:
    """(flights x grid) matrix of one column, NaN where a flight has no point."""
    w = t.pivot(index="flight_id", columns="u_nm", values=col)
    w.columns = np.round(w.columns.astype(float), 3)
    return w.reindex(columns=np.round(grid, 3)).to_numpy(float)


def longest_run(ok) -> tuple:
    """[start, end) of the longest run of True."""
    best, start = (0, 0), None
    for j, v in enumerate(np.append(np.asarray(ok, bool), False)):
        if v and start is None:
            start = j
        elif not v and start is not None:
            if j - start > best[1] - best[0]:
                best = (start, j)
            start = None
    return best


def domain(S: np.ndarray, min_count: int) -> slice:
    """Longest stretch of the grid where at least min_count flights have data."""
    j0, j1 = longest_run(np.isfinite(S).sum(0) >= min_count)
    return slice(j0, j1)


def nanmean(S: np.ndarray) -> np.ndarray:
    """Column means that are NaN (not a warning) where nobody has data."""
    count = np.isfinite(S).sum(0)
    out = np.full(S.shape[1], np.nan)
    ok = count > 0
    out[ok] = np.nansum(S[:, ok], 0) / count[ok]
    return out


def fit_errors(u: np.ndarray, Y: np.ndarray, max_pieces=MAX_PIECES,
               min_nm=MIN_PIECE_NM):
    """Squared error of the best piecewise-linear fit of Y(u) with k pieces,
    for k = 1..max_pieces, and the back-pointers of that best split.

    Y: (M, d). Dynamic programming tries every placement of the breakpoints,
    each piece being at least min_nm long. Returns (err, back): err[k] is
    the error with k pieces (inf when k pieces do not fit) and back[k, j]
    the index where the last piece of the best k-piece fit of [0, j) starts.
    """
    M, dim = Y.shape
    min_len = max(3, int(math.ceil(min_nm / (u[1] - u[0]))))
    cs = lambda a: np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
    cu, cuu = cs(u), cs(u * u)
    cy, cyy, cuy = cs(Y), cs(Y * Y), cs(Y * u[:, None])
    a, b = np.arange(M), np.arange(1, M + 1)
    n = (b - a[:, None]).astype(float)                 # n[a, i] = points in [a, i+1)
    su, suu = cu[b] - cu[a, None], cuu[b] - cuu[a, None]
    sy, syy = cy[b] - cy[a, None], cyy[b] - cyy[a, None]
    suy = cuy[b] - cuy[a, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        sse = (syy - sy ** 2 / n[..., None]
               - (suy - su[..., None] * sy / n[..., None]) ** 2
               / (suu - su ** 2 / n)[..., None]).sum(-1)
    sse[n < min_len] = np.inf                          # sse[a, i] fits [a, i+1)
    sse = np.column_stack([np.full(M, np.inf), sse])   # column index = end of the piece

    cost = np.full((max_pieces + 1, M + 1), np.inf)
    back = np.zeros((max_pieces + 1, M + 1), int)
    cost[0, 0] = 0.0
    for k in range(1, max_pieces + 1):
        for j in range(k * min_len, M + 1):
            lo = (k - 1) * min_len
            cand = cost[k - 1, lo:j - min_len + 1] + sse[lo:j - min_len + 1, j]
            back[k, j] = lo + int(np.argmin(cand))
            cost[k, j] = cand[back[k, j] - lo]
    return cost[:, M].copy(), back


def piecewise(u: np.ndarray, Y: np.ndarray, max_pieces=MAX_PIECES,
              min_nm=MIN_PIECE_NM):
    """Grid indices where the best piecewise-linear fit of Y(u) changes line.

    The number of pieces is the one with the lowest BIC. The paper only says
    "piecewise regression". Returns [0, ..., M]: the last index is one past
    the end.
    """
    M, dim = Y.shape
    err, back = fit_errors(u, Y, max_pieces, min_nm)
    n_obs, floor = M * dim, 1e-12 * max(float((Y * Y).sum()), 1e-300)
    k_best, bic_best = 1, np.inf
    for k in range(1, max_pieces + 1):
        if not np.isfinite(err[k]):
            break
        bic = n_obs * math.log(max(err[k], floor) / n_obs) + PENALTY * 2 * dim * k * math.log(n_obs)
        if bic < bic_best:
            k_best, bic_best = k, bic
    pieces, j = [M], M
    for k in range(k_best, 0, -1):
        j = back[k, j]
        pieces.append(j)
    return pieces[::-1]


def cross_track(X, Y, px, py, pieces):
    """Signed lateral offset of each flight from the centroid path at equal u.

    px, py: the centroid path on the same grid; pieces: its breakpoints. The
    offset is measured perpendicular to the straight line of the piece the
    point falls in, positive to the left of the direction of flight.
    """
    M = X.shape[1]
    dev = np.full(X.shape, np.nan)
    for a, b in zip(pieces[:-1], pieces[1:]):
        end = min(b, M) - 1 if b >= M else b      # pieces meet at their shared corner
        ex, ey = px[end] - px[a], py[end] - py[a]
        nx, ny = -ey / math.hypot(ex, ey), ex / math.hypot(ex, ey)
        dev[:, a:b] = (X[:, a:b] - px[a:b]) * nx + (Y[:, a:b] - py[a:b]) * ny
    return dev


def _hull(d, y, upper):
    """Indices of the points of (d, y) on the upper, or the lower, convex hull.

    d ascending. A bound that is linear in d can touch a flight only at
    these points: for any other, the straight line through two of these lies
    beyond it.
    """
    keep = []
    for j in range(len(d)):
        while len(keep) >= 2:
            a, b = keep[-2], keep[-1]
            cross = (d[b] - d[a]) * (y[j] - y[a]) - (y[b] - y[a]) * (d[j] - d[a])
            if (cross >= 0) if upper else (cross <= 0):
                keep.pop()
            else:
                break
        keep.append(j)
    return keep


BANDS = ("constant", "wedge", "continuous")


def band_kind(bands=None, taper=False) -> str:
    """The band type: `bands` if given, else the old flag (taper=True: wedge)."""
    kind = bands or ("wedge" if taper else "constant")
    if kind not in BANDS:
        raise ValueError(f"unknown band type {kind!r}; one of {BANDS}")
    return kind


def band_basis(u, pieces, bands):
    """(B, knots): the offsets of a band at the grid points are w = B @ theta.

    pieces: breakpoints as grid indices [0, ..., M]. One column of B per
    parameter of one side of the band:

      constant    one offset per piece, the band a strip on each piece (K
                  columns)
      wedge       per piece an offset at its start and a slope, so the band
                  widens or narrows linearly within a piece and may jump at a
                  breakpoint (2K columns)
      continuous  the offset at each breakpoint and at the end of the domain,
                  interpolated linearly in between: piecewise linear and
                  continuous (K + 1 columns, hat functions)

    knots: the u of each parameter for "continuous" (else None). B has at
    most two non-zeros per row, so the program stays sparse.
    """
    M = len(u)
    pieces = np.asarray(pieces)
    K = len(pieces) - 1
    seg = np.zeros(M, int)
    for k in range(K):
        seg[pieces[k]:pieces[k + 1]] = k
    rows = np.arange(M)
    if bands == "constant":
        B = sparse.csr_matrix((np.ones(M), (rows, seg)), shape=(M, K))
        return B, None
    if bands == "wedge":
        d = u - u[pieces[seg]]
        B = sparse.csr_matrix((np.r_[np.ones(M), d], (np.r_[rows, rows], np.r_[2 * seg, 2 * seg + 1])),
                              shape=(M, 2 * K))
        return B, None
    # continuous: knots at the start of every piece and at the last grid point
    knots = np.r_[u[pieces[:-1]], u[M - 1]]
    t = (u - knots[seg]) / np.maximum(knots[seg + 1] - knots[seg], 1e-12)
    B = sparse.csr_matrix((np.r_[1 - t, t], (np.r_[rows, rows], np.r_[seg, seg + 1])), shape=(M, K + 1))
    return B, knots


def fit_bounds(D, u, pieces, alpha, taper=False, bands=None, full=False):
    """Bounds that minimise Eq. (3), as offsets above (w_up) and below (w_lo)
    the centroid at each grid point.

    D: (N, M) distance of each flight from the centroid, NaN where the flight
    has no data. Each side of the band is w = B theta (band_basis): constant
    on each piece (the default), a wedge on each piece, or continuous and
    piecewise linear over the whole domain (bands="continuous"); taper=True
    is the old name for bands="wedge". Flight i has slack
    xi_i >= eps/2 - margin_i. Eq. (3) and all constraints are linear in
    (theta_up, theta_lo, eps, xi), so it is a linear program.

    The program has one row per flight and piece, not per grid point: a
    bound of constant width is pushed out only by a flight's largest and
    smallest deviation on the piece, a bound that is linear on the piece
    (wedge, continuous) only by the points on the convex hull of its
    deviations. Every other row is implied by these, so the feasible set is
    the same, and a pattern of any size stays tractable. The offsets must
    be >= 0 at both ends of each piece, hence everywhere, a bound being
    linear on a piece.

    The gap eps comes out 0 whenever the domain is longer than 1 nm, which
    it always is here. Widening every bound by delta / 2 and raising eps by
    delta leaves every slack as it was, and costs delta x (path length) in
    tightness against the delta that -eps gains. With a tightness that is
    linear in the bounds, as the paper's is, eps is therefore 0, or
    undetermined at exactly 1 nm. This holds for every band type.

    Returns (w_up, w_lo, eps), and with full=True also a dict of the band's
    parameters (theta per side, knots).
    """
    kind = band_kind(bands, taper)
    N, M = D.shape
    pieces = np.asarray(pieces)
    K = len(pieces) - 1
    seg = np.zeros(M, int)
    for k in range(K):
        seg[pieces[k]:pieces[k + 1]] = k
    B, knots = band_basis(u, pieces, kind)
    nt = B.shape[1]
    du = float(np.mean(np.diff(u)))          # path length each grid point stands for
    e = 2 * nt                               # index of eps; the N slacks follow
    nvar = e + 1 + N
    c = np.zeros(nvar)
    tight = du * np.asarray(B.sum(0)).ravel()     # tightness: sum of both offsets over the path
    c[:nt], c[nt:2 * nt] = tight, tight
    c[e] = -1.0                              # - eps: the gap is maximised
    c[e + 1:] = 1.0 / (alpha * N)

    I, J = np.nonzero(np.isfinite(D))        # I ascending: a flight's entries are contiguous
    k, d, v = seg[J], u[J] - u[pieces[seg[J]]], D[I, J]
    if kind == "constant":
        key = I * K + k                      # flight and piece
        order = np.lexsort((v, key))         # by flight and piece, then by deviation
        first = np.r_[True, key[order][1:] != key[order][:-1]]
        last = np.r_[first[1:], True]
        rl, ru = order[first], order[last]   # the smallest, the largest deviation
    else:
        up, lo = np.zeros(len(I), bool), np.zeros(len(I), bool)
        key = I * K + k
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])   # J ascending within a flight
        ends = np.r_[starts[1:], len(key)]
        for a, b in zip(starts, ends):
            r = np.arange(a, b)
            if len(r) <= 2:
                up[r] = lo[r] = True
                continue
            up[r[_hull(d[r], v[r], True)]] = True
            lo[r[_hull(d[r], v[r], False)]] = True
        ru, rl = np.flatnonzero(up), np.flatnonzero(lo)

    def touch(rows, side):
        """-w(u_j) - xi_i + eps/2 <= -v (side 0, upper bound) or v (side 1, lower)."""
        n = len(rows)
        Bj = B[J[rows]]
        left = sparse.hstack([-Bj if side == 0 else sparse.csr_matrix((n, nt)),
                              -Bj if side == 1 else sparse.csr_matrix((n, nt))])
        rest = sparse.coo_matrix((np.r_[0.5 * np.ones(n), -np.ones(n)],
                                  (np.r_[np.arange(n), np.arange(n)], np.r_[np.zeros(n, int), 1 + I[rows]])),
                                 shape=(n, 1 + N))
        return sparse.hstack([left, rest])

    # offsets >= 0 at both ends of every piece
    ends_idx = np.unique(np.r_[pieces[:-1], np.minimum(pieces[1:], M) - 1])
    Be = B[ends_idx]
    zero = sparse.csr_matrix((len(ends_idx), nt))
    nonneg = sparse.vstack([sparse.hstack([-Be, zero]), sparse.hstack([zero, -Be])])
    nonneg = sparse.hstack([nonneg, sparse.csr_matrix((nonneg.shape[0], 1 + N))])
    A = sparse.vstack([touch(ru, 0), touch(rl, 1), nonneg]).tocsc()
    b = np.r_[-v[ru], v[rl], np.zeros(nonneg.shape[0])]
    bounds = [(None, None)] * (2 * nt) + [(0, None)] * (N + 1)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"Eq. (3) has no solution here (linprog: {res.message})")
    th_up, th_lo = res.x[:nt], res.x[nt:2 * nt]
    w_up, w_lo = B @ th_up, B @ th_lo
    w_up, w_lo = np.maximum(w_up, 0.0), np.maximum(w_lo, 0.0)     # solver round-off below zero
    if full:
        return w_up, w_lo, float(res.x[e]), dict(bands=kind, theta_up=th_up.tolist(), theta_lo=th_lo.tolist(),
                                                  knots=None if knots is None else knots.tolist())
    return w_up, w_lo, float(res.x[e])


def robustness(D, w_up, w_lo):
    """r_i: signed distance of each flight from its bound where the flight
    is closest to it (negative = outside), and the index of that point."""
    with np.errstate(invalid="ignore"):
        margin = np.minimum(w_up - D, D + w_lo)       # NaN where the flight has no data
    has = np.isfinite(margin).any(1)
    r = np.full(D.shape[0], np.nan)
    at = np.full(D.shape[0], -1)
    r[has], at[has] = np.nanmin(margin[has], 1), np.nanargmin(margin[has], 1)
    return r, at


def excursions(D, w_up, w_lo):
    """Anomaly occurrences of each flight: how many separate times it leaves its bounds.

    The paper's Tables 1-3 count occurrences, "not in each flight ... multiple
    times in a single feature": a flight that leaves the band, comes back and
    leaves again counts twice, and so does one that crosses straight from
    above the band to below it. A point is outside where its margin is below
    -TOL, as for `anomalous`, so a flight has an occurrence exactly when it
    is anomalous. Points where the flight has no data are skipped, not taken
    as a return inside. D: (N, M) as in robustness(); returns (N,) ints.
    """
    D = np.atleast_2d(D)
    with np.errstate(invalid="ignore"):
        side = np.where(D - w_up > TOL, 1, 0) - np.where(D + w_lo < -TOL, 1, 0)   # +1 above, -1 below
    out = np.zeros(len(D), int)
    for i in range(len(D)):
        s = side[i][np.isfinite(D[i])]
        out[i] = int(np.count_nonzero((s != 0) & (s != np.r_[0, s[:-1]])))
    return out


CENTERS = ("centroid", "piecewise")


def piecewise_fit(u, Y, pieces):
    """Continuous piecewise-linear least-squares fit of Y(u) (M,) or (M, d), with knots at the
    start of every piece and at the end of the domain (the knots of a continuous band).
    NaN rows are left out of the fit; the fit is defined at every u."""
    Y = np.asarray(Y, float)
    one = Y.ndim == 1
    Y = Y[:, None] if one else Y
    B, _ = band_basis(u, pieces, "continuous")
    B = B.toarray()
    out = np.empty_like(Y)
    for c in range(Y.shape[1]):
        ok = np.isfinite(Y[:, c])
        theta, *_ = np.linalg.lstsq(B[ok], Y[ok, c], rcond=None)
        out[:, c] = B @ theta
    return out[:, 0] if one else out


def refine_knots(u, Y, pieces, min_nm=MIN_PIECE_NM):
    """Breakpoints for a continuous piecewise-linear fit of Y(u).

    piecewise() fits a separate line to each piece, so for a continuous
    centroid the point at a knee lies on both lines and either piece may take
    it: the breakpoint can land one grid point after the knee. A continuous
    fit puts its knot at the first point of a piece, and so would miss the
    knee by a grid step. Each inner breakpoint is therefore moved by at most
    one grid point either way, to where the continuous fit's squared error is
    smallest, keeping every piece at least min_nm long (two passes)."""
    Y = np.asarray(Y, float)
    Y = Y[:, None] if Y.ndim == 1 else Y
    pieces = list(pieces)
    min_len = max(3, int(math.ceil(min_nm / (u[1] - u[0]))))

    def sse(pc):
        return float(np.nansum((piecewise_fit(u, Y, np.asarray(pc)) - Y) ** 2))
    for _ in range(2):
        for j in range(1, len(pieces) - 1):
            best, best_e = pieces[j], sse(pieces)
            for cand in (pieces[j] - 1, pieces[j] + 1):
                if cand - pieces[j - 1] >= min_len and pieces[j + 1] - cand >= min_len:
                    e = sse(pieces[:j] + [cand] + pieces[j + 1:])
                    if e < best_e - 1e-12 * max(best_e, 1.0):
                        best, best_e = cand, e
            pieces[j] = best
    return pieces


def fit_model(u, S, alpha, pieces=None, taper=False, sample=0, bands=None, center=None):
    """One pattern, one feature -> a model (plain dict, JSON-ready).

    u: (M,) path distances the pattern is defined on; S: (N, M) the feature
    there, NaN where a flight has no data. `pieces` (indices into u) are
    passed in for the horizontal feature, where they come from the centroid
    path; otherwise they are found from the centroid of S. With `sample`
    the bounds are learned from that many randomly chosen flights of the
    pattern (0: from all of them); every flight is scored against them.
    `bands`: the band type (see fit_bounds; default constant, taper=True: wedge).

    `center`: what the offsets are added to. "centroid" (default): the
    centroid itself, the pointwise mean of the flights; the piecewise fit only
    places the breakpoints. "piecewise": the continuous piecewise-linear
    least-squares fit of the centroid with knots at the breakpoints, so that
    centre and bounds are all piecewise linear. An array: that reference.
    """
    centroid = nanmean(S)
    if pieces is None:
        pieces = piecewise(u, centroid[:, None])
        if isinstance(center, str) and center == "piecewise":
            pieces = refine_knots(u, centroid, pieces)
    if center is None or (isinstance(center, str) and center == "centroid"):
        ref, kind = centroid, "centroid"
    elif isinstance(center, str) and center == "piecewise":
        ref, kind = piecewise_fit(u, centroid, np.asarray(pieces)), "piecewise"
    else:
        ref, kind = np.asarray(center, float), "given"
    center = ref
    D = S - center
    N = S.shape[0]
    fit = D
    if sample and sample < N:
        fit = D[np.sort(np.random.default_rng(0).choice(N, sample, replace=False))]
    w_up, w_lo, eps, band = fit_bounds(fit, u, pieces, alpha, taper, bands, full=True)
    r, at = robustness(D, w_up, w_lo)
    occurrences = excursions(D, w_up, w_lo)
    N = S.shape[0]
    du = float(np.mean(np.diff(u)))
    tight = float(((w_up + w_lo) * du).sum())
    hinge = float(np.nansum(np.maximum(0.0, eps / 2 - r)))   # a flight without data on the domain adds nothing
    anomalous = r < -TOL                    # -TOL: not floating-point noise on the envelope
    r_hat = np.zeros(N)
    if anomalous.any():
        r_hat[anomalous] = r[anomalous] / r.min()   # most anomalous flight -> 1
    return dict(u=u.tolist(), center=center.tolist(), w_up=w_up.tolist(), w_lo=w_lo.tolist(),
                pieces=[float(u[min(j, len(u) - 1)]) for j in pieces], eps=eps, alpha=alpha,
                n_flights=int(N), tightness=tight, hinge=hinge,
                cost=tight - eps + hinge / (alpha * N),
                r=r.tolist(), at=[int(a) for a in at], anomalous=anomalous.tolist(),
                occurrences=occurrences.tolist(), r_hat=r_hat.tolist(),
                bands=band["bands"], knots=band["knots"], center_kind=kind, centroid=centroid.tolist())


def piece_indices(model) -> list:
    """A model's breakpoints as grid indices into model["u"], as fit_model takes them.

    The model stores each breakpoint as the u where its piece starts, and the
    end of the last piece as the last u, but fit_model and cross_track take
    the last index as one past the end. Rounding that last u gives the index
    of the last point instead, which leaves that point outside every piece:
    fit_bounds then counts it in the first piece.
    """
    u = np.asarray(model["u"])
    step = float(np.mean(np.diff(u))) if len(u) > 1 else 1.0
    idx = [int(round((p - u[0]) / step)) for p in model["pieces"][:-1]]
    return idx + [len(u)]


def pattern_models(pid, t: pd.DataFrame, grid, alpha, taper=False, sample=0, bands=None, center=None):
    """The five models of one pattern, learned from its flights' series.

    t: the pattern's rows of feature_table(), which hold each flight's
    position and features at its resampled path points. Returns
    {feature: model}; every model carries the pattern id, the flight ids
    and a sentence describing it.

    center="piecewise": every reference is piecewise linear. For the profile
    features the offsets are added to the piecewise-linear fit of the
    centroid. For the horizontal feature the centroid path is replaced by its
    piecewise-linear fit (x and y each fitted against u, knots at the
    breakpoints): lateral offsets are measured from that path, which is
    straight on every piece, and the band is centred on it (offset 0).
    """
    piecewise_center = center == "piecewise"
    X, Y = to_matrix(t, grid, "x_nm"), to_matrix(t, grid, "y_nm")
    need = max(3, math.ceil(MIN_COVER * len(t.flight_id.unique())))
    where = domain(X, need)                       # where the pattern is defined
    px, py = nanmean(X[:, where]), nanmean(Y[:, where])
    pieces = piecewise(grid[where], np.c_[px, py])
    rx, ry = px, py                               # the reference path
    if piecewise_center:
        pieces = refine_knots(grid[where], np.c_[px, py], pieces)
        rx, ry = piecewise_fit(grid[where], np.c_[px, py], np.asarray(pieces)).T
    lateral = np.full(X.shape, np.nan)
    lateral[:, where] = cross_track(X[:, where], Y[:, where], rx, ry, pieces)
    models = {}
    for f in FEATURES:
        if f == "horizontal":
            m = fit_model(grid[where], lateral[:, where], alpha, pieces, taper=taper, sample=sample, bands=bands,
                          center=np.zeros(len(px)) if piecewise_center else None)
            if piecewise_center:
                m["center_kind"] = "piecewise"
            m["path"] = dict(u=grid[where].tolist(), x=rx.tolist(), y=ry.tolist())
            m["path_centroid"] = dict(x=px.tolist(), y=py.tolist())
        else:
            S = to_matrix(t, grid, f)
            w = domain(S, need)
            m = fit_model(grid[w], S[:, w], alpha, taper=taper, sample=sample, bands=bands, center=center)
        m.update(pattern_id=pid, feature=f, unit=UNITS[f],
                 flight_ids=[str(x) for x in t.flight_id.unique()])
        m["statement"] = describe(m, f)
        models[f] = m
    return models


def _band(model, u, s):
    """One flight's series against a model's band, at the flight's points on the model's
    domain: (u, deviation from the centroid, upper offset, lower offset)."""
    mu = np.asarray(model["u"])
    ok = np.isfinite(s) & (u >= mu[0]) & (u <= mu[-1])
    uu = u[ok]
    return (uu, s[ok] - np.interp(uu, mu, model["center"]),
            np.interp(uu, mu, model["w_up"]), np.interp(uu, mu, model["w_lo"]))


def score(model, u, s):
    """Robustness of one flight's series against a model (for held-out flights).

    Returns (r, the u where the flight is closest to its bound).
    """
    uu, dev, up, lo = _band(model, u, s)
    if not len(uu):
        return np.nan, np.nan
    margin = np.minimum(up - dev, dev + lo)
    j = int(np.argmin(margin))
    return float(margin[j]), float(uu[j])


def occurrences(model, u, s) -> int:
    """Anomaly occurrences of one flight's series against a model: see excursions()."""
    uu, dev, up, lo = _band(model, u, s)
    return int(excursions(dev, up, lo)[0]) if len(uu) else 0


def describe(model, feature):
    """The model in words, as a subject-matter expert could read it."""
    u, c, up, lo = (np.asarray(model[k]) for k in ("u", "center", "w_up", "w_lo"))
    unit = UNITS[feature]
    parts = []
    bounds = model["pieces"]
    for j, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        k = np.flatnonzero((u >= a - 1e-9) & (u <= b + 1e-9))
        mean = "" if feature == "horizontal" else f"mean {c[k][0]:.0f} to {c[k][-1]:.0f} {unit}; "
        # the band of this piece at its two ends: linear on the piece, so its value at b is
        # extrapolated from the piece's own last two points (the next piece may start elsewhere)
        own = k[u[k] < b - 1e-9] if j < len(bounds) - 2 else k
        end = []
        for w in (lo, up):
            if len(own) >= 2 and u[own[-1]] < b - 1e-9:
                slope = (w[own[-1]] - w[own[-2]]) / (u[own[-1]] - u[own[-2]])
                end.append(w[own[-1]] + slope * (b - u[own[-1]]))
            else:
                end.append(w[own[-1]])
        parts.append(f"{a:.1f}-{b:.1f} nm: {mean}-{lo[own[0]]:.3g}/+{up[own[0]]:.3g} {unit} at {a:.1f} nm,"
                     f" -{end[0]:.3g}/+{end[1]:.3g} at {b:.1f} nm")
    return "; ".join(parts)


def runs(u, v):
    """The finite stretches of one flight's series, as segments to draw."""
    ok = np.isfinite(v)
    out, start = [], None
    for j, f in enumerate(np.r_[ok, False]):
        if f and start is None:
            start = j
        elif not f and start is not None:
            out.append(np.column_stack([u[start:j], v[start:j]]))
            start = None
    return out


def plot_pattern(pid, tab, models, out_path):
    """One figure per pattern: the horizontal corridor and the four profiles.

    The flights are drawn as one line collection per colour: thousands of
    separate line objects take minutes, and drawn over each other at full
    opacity they would be solid ink. The flights are translucent instead
    (more so the more there are); flagged ones are drawn on top.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    ids = models["altitude"]["flight_ids"]
    flagged = {f: {i for i, a in enumerate(models[f]["anomalous"]) if a} for f in FEATURES}
    by_flight = {fid: g.sort_values("u_nm") for fid, g in tab.groupby("flight_id")}
    n = len(ids)
    alpha = max(0.08, min(0.8, 120.0 / n))           # full opacity up to 150 flights
    hit_alpha = 0.9 if n <= 150 else 0.5             # flagged ones on top, but not a cage over the rest
    fig, axes = plt.subplots(2, 3, figsize=(19, 11))

    m, path = models["horizontal"], models["horizontal"]["path"]
    px, py, mu = np.asarray(path["x"]), np.asarray(path["y"]), np.asarray(m["u"])
    ax = axes[0, 0]
    for hit in (False, True):
        segs = [by_flight[fid][["x_nm", "y_nm"]].to_numpy() for i, fid in enumerate(ids)
                if (i in flagged["horizontal"]) == hit]
        if segs:
            ax.add_collection(LineCollection(segs, colors="crimson" if hit else "0.65",
                                             linewidths=0.8, alpha=hit_alpha if hit else alpha))
    ax.update_datalim(tab[["x_nm", "y_nm"]].to_numpy(float))
    ax.plot(px, py, color="tab:blue", lw=2, label="centroid")
    left, right, nx, ny = np.asarray(m["w_up"]), np.asarray(m["w_lo"]), np.zeros(len(mu)), np.zeros(len(mu))
    for a, b in zip(m["pieces"][:-1], m["pieces"][1:]):     # corridor, piece by piece
        k = np.flatnonzero((mu >= a - 1e-9) & (mu <= b + 1e-9))
        i0, i1 = int(np.argmin(np.abs(mu - a))), min(int(np.argmin(np.abs(mu - b))), len(mu) - 1)
        ex, ey = px[i1] - px[i0], py[i1] - py[i0]
        nx[k], ny[k] = -ey / math.hypot(ex, ey), ex / math.hypot(ex, ey)
    ax.fill(np.r_[px + left * nx, (px - right * nx)[::-1]],
            np.r_[py + left * ny, (py - right * ny)[::-1]], color="tab:blue", alpha=0.15)
    ax.plot(px + left * nx, py + left * ny, color="tab:blue", lw=1, ls="--", label="bounds")
    ax.plot(px - right * nx, py - right * ny, color="tab:blue", lw=1, ls="--")
    ax.set_aspect("equal")
    ax.set_xlabel("x nm (east)")
    ax.set_ylabel("y nm (north)")
    ax.set_title("horizontal: flights outside the corridor in red", fontsize=10)

    for ax, f in zip(axes.flat[1:5], FEATURES[1:]):
        m = models[f]
        u, c, up, lo = (np.asarray(m[k]) for k in ("u", "center", "w_up", "w_lo"))
        for hit in (False, True):
            segs = [seg for i, fid in enumerate(ids) if (i in flagged[f]) == hit
                    for seg in runs(by_flight[fid]["u_nm"].to_numpy(), by_flight[fid][f].to_numpy())]
            if segs:
                ax.add_collection(LineCollection(segs, colors="crimson" if hit else "0.65",
                                                 linewidths=0.7, alpha=hit_alpha if hit else alpha))
        pts = tab[["u_nm", f]].to_numpy(float)
        ax.update_datalim(pts[np.isfinite(pts[:, 1])])
        ax.plot(u, c, color="tab:blue", lw=2, label="centroid")
        ax.plot(u, c + up, color="tab:blue", lw=1, ls="--", label="bounds")
        ax.plot(u, c - lo, color="tab:blue", lw=1, ls="--")
        for p in m["pieces"]:
            ax.axvline(p, color="tab:blue", lw=0.6, ls=":")
        ax.set_title(f"{f} ({UNITS[f]}): flights outside the bounds in red", fontsize=10)
        ax.set_xlabel("path distance from the runway end u (nm)")
        ax.grid(alpha=0.2)
    axes.flat[1].set_ylabel(UNITS[FEATURES[1]])
    axes.flat[1].legend(fontsize=8)

    axes.flat[5].axis("off")
    axes.flat[5].text(0.0, 1.0, "\n".join(
        f"{f:10s} {len(models[f]['pieces']) - 1} piece(s)   {len(flagged[f])} of "
        f"{models[f]['n_flights']} flights anomalous" for f in FEATURES),
        va="top", fontsize=12, family="monospace")
    fig.suptitle(f"{pid}: anomaly-detection models (alpha = {models['altitude']['alpha']})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=ALPHA,
                    help="Eq. (3) trade-off between tight bounds and leaving flights outside them. "
                         "With thousands of flights per pattern the share of flights it flags is "
                         "almost the same for every feature and proportional to alpha: 3, 8 and 19 per "
                         "1000 at 0.0001, 0.0002 and 0.0004. The paper gives no value; the default "
                         "matches the average of the paper's tables (default %(default)s)")
    ap.add_argument("--bands", choices=BANDS, default="continuous",
                    help="shape of the upper and lower offsets from the centroid: continuous (piecewise "
                         "linear, continuous at the breakpoints, as in the paper's Fig. 5), wedge (linear "
                         "on each piece, free to jump at a breakpoint) or constant (a strip on each piece) "
                         "(default %(default)s)")
    ap.add_argument("--wedges", action="store_true", help="old name for --bands wedge")
    ap.add_argument("--center", choices=CENTERS, default="centroid",
                    help="what the offsets are added to: the centroid (pointwise mean of the flights) or its "
                         "continuous piecewise-linear fit with knots at the breakpoints (default %(default)s)")
    ap.add_argument("--min-flights", type=int, default=MIN_FLIGHTS,
                    help="flights a pattern needs before a model is learned (default %(default)s): "
                         "models learned from 100 flights flag 6-7%% of new flights when "
                         "cross-validated, those from 400 about 2%% (see the note at the top)")
    ap.add_argument("--fit-sample", type=int, default=0,
                    help="learn the bounds from at most this many randomly chosen flights of a "
                         "pattern; all of its flights are still scored (default %(default)s: all). "
                         "Only needed for very large patterns with sloped bands")
    ap.add_argument("--clusters", default=CLUSTERS, help="directory of the clustering stage")
    ap.add_argument("--traj", default=TRAJ, help="directory of the trajectory stage")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--no-plot", action="store_true", help="skip the figures")
    ap.add_argument("--pattern", action="append", help="learn only this pattern (repeatable)")
    args = ap.parse_args()
    bands = "wedge" if args.wedges else args.bands

    paths = pd.read_parquet(os.path.join(args.clusters, "paths_resampled.parquet"))
    fc = pd.read_csv(os.path.join(args.clusters, "flights_clusters.csv"))
    n_with_runway = len(fc)
    fc = fc[fc.cluster >= 0].sort_values("flight_id")
    if args.pattern:
        fc = fc[fc.pattern_id.isin(args.pattern)]
        paths = paths[paths.flight_id.isin(fc.flight_id)]
    flights = pd.read_parquet(os.path.join(args.traj, "flights.parquet"),
                              columns=["flight_id", "t", "alt_m", "spd_mps", "op"])
    tab = feature_table(paths, Fixes(flights[flights.flight_id.isin(paths.flight_id.unique())]))
    pos = tab.groupby("flight_id", sort=False).indices     # where a flight's rows are
    step = float(np.median(np.diff(np.sort(paths.u_nm.unique()))))
    grid = np.arange(0.0, paths.u_nm.max() + step / 2, step)

    library, rows = [], []
    for pid, grp in fc.groupby("pattern_id"):
        if len(grp) < args.min_flights:
            continue
        t = tab.iloc[np.concatenate([pos[f] for f in grp.flight_id])]
        models = pattern_models(pid, t, grid, args.alpha, sample=args.fit_sample, bands=bands, center=args.center)
        u = models["horizontal"]["path"]["u"]
        n = len(models["horizontal"]["flight_ids"])
        print(f"\n{pid}: {n} flights, defined over u {u[0]:.1f}-{u[-1]:.1f} nm")
        for f in FEATURES:
            m = models[f]
            library.append(m)
            for i, fid in enumerate(m["flight_ids"]):
                rows.append(dict(flight_id=fid, pattern_id=pid, feature=f, unit=UNITS[f],
                                 robustness=m["r"][i], anomalous=bool(m["anomalous"][i]),
                                 occurrences=int(m["occurrences"][i]), anomalousness=m["r_hat"][i],
                                 tightest_at_u_nm=m["u"][m["at"][i]] if m["at"][i] >= 0 else np.nan))
            print(f"  {f:10s} {len(m['pieces']) - 1} piece(s), {sum(m['anomalous'])} of {n} anomalous: "
                  f"{m['statement']}")
    if not library:
        sys.exit(f"no pattern has {args.min_flights} or more flights to learn from")

    os.makedirs(args.out, exist_ok=True)
    json.dump(library, open(os.path.join(args.out, "model_library.json"), "w"), indent=1)
    scores = pd.DataFrame(rows)
    scores.to_csv(os.path.join(args.out, "flight_scores.csv"), index=False)
    # the paper's Tables 1-2: anomalies per 1000 flights, by airport, operation, feature. The
    # paper counts occurrences (a flight can count several times in one feature); the share of
    # flights flagged is kept beside them
    meta = fc.set_index("flight_id")[["airport", "op"]]
    summ = []
    for (apt, op), g in scores.join(meta, on="flight_id").groupby(["airport", "op"]):
        for f in FEATURES:
            s = g[g.feature == f]
            if len(s):
                summ.append(dict(airport=apt, operation=op, feature=f, n_flights=len(s),
                                 n_anomalies=int(s.occurrences.sum()),
                                 per_1000=round(1000 * s.occurrences.sum() / len(s), 1),
                                 n_flights_flagged=int(s.anomalous.sum()),
                                 flagged_per_1000=round(1000 * s.anomalous.mean(), 1)))
    summary = pd.DataFrame(summ)
    summary.to_csv(os.path.join(args.out, "anomaly_summary.csv"), index=False)
    print("\nanomalies per 1000 flights (flights in patterns; occurrences, as the paper's tables count them):")
    print(summary.pivot(index="feature", columns=["airport", "operation"], values="per_1000").to_string())
    print("\nflights flagged per 1000 (each flight once per feature):")
    print(summary.pivot(index="feature", columns=["airport", "operation"], values="flagged_per_1000").to_string())
    print(f"\nmodels: {len(library)}; flights scored: {scores.flight_id.nunique()} of "
          f"{n_with_runway} with a runway ({100 * scores.flight_id.nunique() / n_with_runway:.0f}%), "
          f"in {len(set(scores.pattern_id))} patterns; anomalies: {int(scores.occurrences.sum())} occurrences "
          f"in {int(scores.anomalous.sum())} flagged flight-features")
    sizes = fc.groupby("pattern_id").size()
    small = sizes[sizes < args.min_flights]
    if len(small):
        print(f"no model for {len(small)} patterns under {args.min_flights} flights "
              f"({int(small.sum())} flights): models learned from a few dozen flights flag a large "
              "share of new flights (see the note at the top of this script)")
    print(f"wrote {args.out}/model_library.json, flight_scores.csv, anomaly_summary.csv")
    if not args.no_plot:
        figs = os.path.join(args.out, "figures")
        os.makedirs(figs, exist_ok=True)
        n_fig = 0
        for pid, grp in fc.groupby("pattern_id"):
            if len(grp) < args.min_flights:
                continue
            models = {m["feature"]: m for m in library if m["pattern_id"] == pid}
            tab_p = tab.iloc[np.concatenate([pos[f] for f in grp.flight_id])]
            plot_pattern(pid, tab_p, models, os.path.join(figs, f"{pid}.png"))
            n_fig += 1
        print(f"wrote {n_fig} figures to {figs}")


if __name__ == "__main__":
    main()
