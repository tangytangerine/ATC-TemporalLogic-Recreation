#!/usr/bin/env python3
"""Group flights into horizontal patterns: the paper's clustering stage.

Paper (Sec. 2.2): "...clustering using ... DBSCAN ... along the horizontal
dimension (i.e., using latitude and longitude) to identify the patterns".
Each pattern later gets its own anomaly-detection models, so a model is
never diluted by flights that legitimately fly somewhere else.

Clustering runs per (airport, operation, runway): the runway is a known
operational parameter and the paper's model library is organised by it.

How two flights are compared
  Each flight's horizontal path is parameterised by u = path distance from
  the runway end (nm): outward from the departure end for departures,
  inward to the landing threshold for arrivals (u is then the distance to
  touchdown). Distance-to-airport rings are not used, because arrival
  routes here fly away from the airport again (downwind, up-legs), so one
  ring is crossed twice.
  Over the window [0, WINDOW_NM] the dissimilarity of two flights is their
  mean lateral deviation: averaged over the resampled points of one path,
  the distance to the nearest point of the other, and vice versa (the
  larger of the two). Comparing shapes rather than point against point
  makes the measure indifferent to speed and to where a turn was issued,
  which for vectored arrivals varies by miles.
  Two flights whose paths overlap for less than two thirds of the window
  are never neighbours. Every arrival shares its final, so a short common
  window would make unrelated routes look alike and chain them together.

  Departures fly published procedures and their patterns hold to a few
  tenths of a nm; arrivals are vectored, so where they turn onto final
  varies by a mile or more. One eps cannot serve both, hence EPS per
  operation, calibrated on three months of KDTW traffic: for departures,
  eps 0.45 chains different exits into one pattern (the eastbound and the
  north-west-bound 22L departures become a single pattern) and 0.35 merges
  procedures that differ in where they turn; 0.2 keeps one pattern per
  procedure, with 5-13% noise. The earlier values (0.5 and 0.75) were
  calibrated on two days of data, 30 flights per runway, where only a
  loose eps formed any pattern at all.

A cap on the direction span
  DBSCAN joins whatever is connected, and at a busy airport the arrival
  tracks fill a fan from one side of the runway to the other: at every eps
  from 0.15 to 0.75 the largest arrival pattern spans 70-160 degrees of
  entry direction, a corridor over half the sky wide. So after DBSCAN a
  pattern whose flights leave the window (enter it, for arrivals) more
  than MAX_SPREAD_DEG apart is cut, at the widest gap, into fans of at
  most that width. The paper's example arrival model (its Fig. 5) is
  bounded by two straight lines about 30 degrees apart. Departure
  patterns rarely reach the cap.

Inputs : data/trajs/flights.parquet, flights_runways.csv (earlier stages)
         data/ref/runways.csv (runway geometry, cached by assign_runways)
Outputs: data/clusters/flights_clusters.csv     one row per flight: pattern,
                                                  role, deviations, bearings
         data/clusters/patterns_summary.csv     one row per pattern
         data/clusters/paths_resampled.parquet  the pattern's time series:
                                                  x, y, t at each u, per flight
         data/clusters/<airport>_<operation>.png  what the clustering saw

Roles: core   has >= min_samples flights within eps; carries the pattern
       border within eps of a core flight
       noise  no pattern: rare horizontal behaviour, or too few like it
       short  too little path inside the window: cannot be judged

Time: the distances are the whole of it, about 11 minutes for three
      months of traffic on 32 cores; DBSCAN itself takes seconds.

Usage:
    python scripts/cluster_trajectories.py
    python scripts/cluster_trajectories.py --eps-arrival 0.4 --no-plot
    python scripts/cluster_trajectories.py --max-spread 0   # DBSCAN's patterns as they are
    python scripts/cluster_trajectories.py --window 50      # finer arrival patterns
"""
import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

AIRPORTS = {  # ICAO: (lat, lon); must match extract_trajectories.py
    "KDTW": (42.2125, -83.3534),
    "KYIP": (42.2379, -83.5329),
    "KDET": (42.4092, -83.0108),
    "CYQG": (42.2758, -82.9557),
    "KTOL": (41.5869, -83.8074),
}
WINDOW_NM = 30.0       # path distance from the runway end a pattern covers
STEP_NM = 0.5          # resampling step along u
EPS = {"departure": 0.2, "arrival": 0.3}   # mean lateral deviation (nm) to be neighbours; see the header
MIN_SAMPLES = 5        # flights (incl. itself) within eps needed to seed a pattern
MAX_SPREAD_DEG = 30.0  # widest fan of directions a pattern may span; see the header
NOT_COMPARABLE = 999.0  # sentinel: larger than any eps, finite for sklearn
BLOCK = 128            # flights per block of the distance computation: bounds memory, and with
                       # 32 processes at once keeps the blocks inside the cores' caches
MIN_PARALLEL = 400     # below this many flights, a process pool costs more than it saves
FAR = 1e6              # where a grid point is moved when it is not to be matched
_WORK = {}             # the group's arrays, in each process of the pool

HERE = os.path.dirname(os.path.abspath(__file__))
TRAJ = os.path.normpath(os.path.join(HERE, "..", "data", "trajs"))
OUT_DEFAULT = os.path.normpath(os.path.join(HERE, "..", "data", "clusters"))
REF = os.path.normpath(os.path.join(HERE, "..", "data", "ref", "runways.csv"))


def load_runway_ends(ref: str) -> dict:
    """(airport, ident) -> (x_nm, y_nm, true_heading) of each open runway end."""
    rw = pd.read_csv(ref)
    rw = rw[rw.airport_ident.isin(AIRPORTS) & ~rw.closed.astype(bool)]
    ends = {}
    for _, r in rw.iterrows():
        alat, alon = AIRPORTS[r.airport_ident]
        for s in ("le", "he"):
            ends[(r.airport_ident, r[f"{s}_ident"])] = (
                (r[f"{s}_longitude_deg"] - alon) * 60.0 * np.cos(np.radians(alat)),
                (r[f"{s}_latitude_deg"] - alat) * 60.0,
                float(r[f"{s}_heading_degT"]))
    return ends


def anchored_path(g: pd.DataFrame, end, op: str):
    """One flight's fixes -> (u, x, y, t), ordered by u ascending.

    u is path distance from the runway end in nm. A departure's first fix
    is 1-3 nm past the departure end, so the origin is extrapolated back
    along the runway axis. For an arrival u is the distance to touchdown,
    counted down to the landing threshold: tracks normally end 0.2-0.6 nm
    short of it, and anything past the last fix on final (rollout, taxi)
    is dropped.
    """
    g = g.sort_values("t")
    x, y, t = (g[c].to_numpy(float) for c in ("x_nm", "y_nm", "t"))
    ex, ey, hdg = end
    ux, uy = math.sin(math.radians(hdg)), math.cos(math.radians(hdg))
    dx, dy = x - ex, y - ey
    along = dx * ux + dy * uy            # position projected on the runway axis
    if op == "arrival":
        short = np.where(along < 0)[0]   # last fix still short of the threshold
        n = short[-1] + 1 if len(short) else len(along)
        x, y, t, along = x[:n], y[:n], t[:n], along[:n]
    sig = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    s_end = sig[-1] - along[-1] if op == "arrival" else sig[0] - along[0]
    u = s_end - sig if op == "arrival" else sig - s_end
    o = np.argsort(u, kind="stable")
    return u[o], x[o], y[o], t[o]


def resample(u, x, y, t, grid):
    """(positions (K, 2), times (K)) where the path crosses each grid u.

    NaN where the flight has no path: before its first fix or after its
    last. These NaNs are what the overlap logic in dissimilarity() reads.
    """
    kw = dict(left=np.nan, right=np.nan)
    pos = np.column_stack([np.interp(grid, u, a, **kw) for a in (x, y)])
    return pos, np.interp(grid, u, t, **kw)


def _row(i, Q, valid, stretches, sid, step, min_overlap):
    """Row i of the dissimilarity matrix: flight i against every flight after it.

    Q: P with missing points replaced by a far-away one; stretches: the
    distinct patterns of missing grid points a flight can have; sid: which
    one each flight has. For each other flight, only the grid points that
    both paths have are compared: every point of one with the nearest point
    of the other, averaged, in both directions.
    """
    m = len(Q) - i - 1
    K = Q.shape[1]
    shared = valid[i + 1:] & valid[i]         # grid points that flight i and the other both have
    npts = np.maximum(shared.sum(1), 1)
    from_i, from_j = np.zeros(m), np.zeros(m)
    sids = sid[i + 1:]
    for s in range(len(stretches)):
        rows = np.flatnonzero(sids == s)      # the other flights that have this stretch of path
        if not len(rows):
            continue
        both = valid[i] & stretches[s]        # contiguous: a path covers every grid point from its first to its last
        idx = np.flatnonzero(both)
        if not len(idx):
            continue
        a, b = idx[0], idx[-1] + 1
        for c in range(0, len(rows), BLOCK):
            sel = rows[c:c + BLOCK]
            dist = cdist(Q[i + 1 + sel, a:b].reshape(-1, 2), Q[i, a:b]).reshape(len(sel), b - a, b - a)
            # summed over the whole grid, with zeros where a grid point is not
            # shared, as that is how the mean over the shared points is defined
            ti, tj = np.zeros((len(sel), K)), np.zeros((len(sel), K))
            ti[:, a:b] = dist.min(axis=1)     # of i's grid points
            tj[:, a:b] = dist.min(axis=2)     # of the other's
            from_i[sel] = ti.sum(1)
            from_j[sel] = tj.sum(1)
    row = np.full(m, NOT_COMPARABLE)
    ok = (shared.sum(1) - 1) * step >= min_overlap
    row[ok] = np.maximum(from_i, from_j)[ok] / npts[ok]
    return row


def _start_worker(Q, valid, stretches, sid, step, min_overlap):
    """Process-pool initialiser: the group's arrays, once per process."""
    _WORK.update(Q=Q, valid=valid, stretches=stretches, sid=sid, step=step, min_overlap=min_overlap)


def _row_worker(i):
    w = _WORK
    return _row(i, w["Q"], w["valid"], w["stretches"], w["sid"], w["step"], w["min_overlap"])


def _stretches(valid: np.ndarray):
    """The distinct patterns of missing grid points among the flights, and which each has."""
    n, K = len(valid), valid.shape[1]
    first = valid.argmax(1)                   # first and last grid point a flight has
    last = K - 1 - valid[:, ::-1].argmax(1)
    holes = (valid.sum(1) != last - first + 1) & valid.any(1)
    if holes.any():
        raise RuntimeError(f"{int(holes.sum())} flight(s) have a hole in their path on the grid; "
                           "_row() assumes a flight covers every grid point from its first to its last")
    return np.unique(valid, axis=0, return_inverse=True)


def dissimilarity(P: np.ndarray, step: float, min_overlap: float):
    """Pairwise mean lateral deviation (nm) between resampled paths.

    P: (n, K, 2) positions on the shared u grid, NaN where a flight has no
    path. Returns (D, usable) with D symmetric and NOT_COMPARABLE where the
    two flights overlap for less than min_overlap, and usable[i] True when
    flight i has at least min_overlap of path to be judged at all.

    Each row is one flight against all the others, so the rows are handed
    out to processes: much of the arithmetic holds the interpreter lock, and
    threads managed 2.3 of this machine's 32 cores; processes run at about
    8 times the speed of one, to the same numbers.
    """
    n = len(P)
    valid = np.isfinite(P[:, :, 0])
    usable = (valid.sum(1) - 1) * step >= min_overlap
    stretches, sid = _stretches(valid)
    D = np.full((n, n), NOT_COMPARABLE)
    np.fill_diagonal(D, 0.0)
    Q = np.nan_to_num(P, nan=FAR)              # a point a flight does not have: far from everything
    if n >= MIN_PARALLEL:
        workers = min(os.cpu_count() or 1, n)
        with ProcessPoolExecutor(workers, initializer=_start_worker,
                                 initargs=(Q, valid, stretches, sid, step, min_overlap)) as pool:
            chunk = max(1, (n - 1) // (workers * 16))
            rows = pool.map(_row_worker, range(n - 1), chunksize=chunk)
    else:
        rows = (_row(i, Q, valid, stretches, sid, step, min_overlap) for i in range(n - 1))
    for i, row in enumerate(rows):
        D[i, i + 1:] = row
        D[i + 1:, i] = row
    return D, usable


def deviation(P: np.ndarray, ref: np.ndarray, step: float = STEP_NM, min_overlap: float = None):
    """Mean lateral deviation (nm) of each path in P from each path in ref.

    (len(P), len(ref)), NOT_COMPARABLE where two paths share too little of
    the window: the same measure as inside dissimilarity(), between two sets
    of flights. For asking which pattern of a library a new flight is like.
    """
    K = P.shape[1]
    if min_overlap is None:
        min_overlap = 2.0 * (K - 1) * step / 3.0
    ref = np.asarray(ref, float)
    both = np.concatenate([ref, np.asarray(P, float)])
    valid = np.isfinite(both[:, :, 0])
    stretches, sid = _stretches(valid)
    Q = np.nan_to_num(both, nan=FAR)
    k = len(ref)
    return np.array([_row(i, Q, valid, stretches, sid, step, min_overlap)[k - i - 1:]
                     for i in range(k)]).T


def cluster_group(P: np.ndarray, op: str, eps: float = None, min_samples: int = None,
                  max_spread: float = MAX_SPREAD_DEG, step: float = STEP_NM, min_overlap: float = None):
    """One runway group's patterns: DBSCAN on its resampled paths, then the cap.

    Returns (D, usable, n_dbscan, role, n_within, bearing, cluster): the
    dissimilarity matrix and usability from dissimilarity(); how many
    patterns DBSCAN found before the direction cap; each flight's role and
    number of neighbours within eps; the direction each flight leaves the
    window by (NaN where it cannot be judged); and the final labels, 1..k by
    size, -1 for noise.
    """
    n = len(P)
    if min_overlap is None:
        min_overlap = 2.0 * (P.shape[1] - 1) * step / 3.0
    D, usable = dissimilarity(P, step, min_overlap)
    cluster, role, n_within = cluster_flights(D, usable, EPS[op] if eps is None else eps,
                                              MIN_SAMPLES if min_samples is None else min_samples)
    valid = np.isfinite(P[:, :, 0])
    bearing = np.array([math.degrees(math.atan2(P[k, v][-1, 0], P[k, v][-1, 1])) % 360.0
                        if (v := valid[k]).any() else np.nan for k in range(n)])
    bearing[~usable] = np.nan
    n_dbscan = max(int(cluster.max()), 0)     # patterns before the direction cap
    return D, usable, n_dbscan, role, n_within, bearing, split_wide(cluster, bearing, max_spread)


def relabel(labels: np.ndarray) -> np.ndarray:
    """Number clusters 1..k by decreasing size; noise stays -1."""
    sizes = np.bincount(labels[labels >= 0])
    if not len(sizes):
        return np.full(len(labels), -1)
    rank = np.empty(len(sizes), int)
    rank[np.argsort(-sizes, kind="stable")] = np.arange(1, len(sizes) + 1)
    return np.where(labels >= 0, rank[np.clip(labels, 0, None)], -1)


def cluster_flights(D, usable, eps, min_samples):
    """DBSCAN on the dissimilarity matrix of the usable flights.

    Returns (cluster, role, n_within): cluster is 1..k by decreasing size,
    -1 for noise; role is core / border / noise / short; n_within is how
    many other flights lie within eps (0 for short).
    """
    n = len(D)
    cluster = np.full(n, -1)
    role = np.full(n, "short", dtype=object)
    n_within = np.zeros(n, int)
    idx = np.where(usable)[0]
    if len(idx) < min_samples:       # too few flights for any pattern
        role[idx] = "noise"
        return cluster, role, n_within
    sub = D if len(idx) == n else D[np.ix_(idx, idx)]   # no copy when every flight is usable
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit(sub)
    cluster[idx] = relabel(db.labels_)
    core = np.zeros(len(idx), bool)
    core[db.core_sample_indices_] = True
    role[idx] = "border"
    role[idx[core]] = "core"
    role[idx[cluster[idx] < 0]] = "noise"
    n_within[idx] = (sub <= eps).sum(1) - 1
    return cluster, role, n_within


def bearing_stats(deg: np.ndarray):
    """(circular mean, span) in degrees: the span is the full width of the
    fan, from the bearing furthest anticlockwise of the mean to the one
    furthest clockwise. It is what MAX_SPREAD_DEG caps. (It used to be the
    largest deviation from the mean, half the width of a symmetric fan, so
    patterns up to twice the cap passed it uncut.)"""
    if not len(deg):
        return np.nan, np.nan
    z = np.exp(np.radians(deg) * 1j).mean()
    if abs(z) < 0.1:                 # bearings spread all round: no mean
        return np.nan, np.nan
    mean = math.degrees(math.atan2(z.imag, z.real)) % 360.0
    rel = (deg - mean + 180.0) % 360.0 - 180.0
    return mean, float(rel.max() - rel.min())


def _fans(b: np.ndarray, limit: float) -> list:
    """Slices (start, end) of ascending bearings b, each spanning at most limit."""
    out, stack = [], [(0, len(b))]
    while stack:
        a, z = stack.pop()
        if z - a < 2 or b[z - 1] - b[a] <= limit:
            out.append((a, z))
            continue
        gaps = np.diff(b[a:z])
        both = [i + 1 for i in range(len(gaps))       # cuts leaving neither side too wide
                if b[a + i] - b[a] <= limit and b[z - 1] - b[a + i + 1] <= limit]
        if both:                                       # the widest such gap
            cut = a + max(both, key=lambda i: gaps[i - 1])
        else:                                          # wider than twice the limit: a full slice off one end
            cut = a + max(int(np.searchsorted(b[a:z], b[a] + limit, side="right")), 1)
        stack += [(cut, z), (a, cut)]
    return sorted(out)


def split_wide(cluster: np.ndarray, bearing: np.ndarray, limit: float):
    """Cut every pattern whose directions span more than limit degrees.

    DBSCAN joins whatever is connected: at an airport as busy as DTW the
    arrival tracks fill a fan from one side of the runway to the other, and
    at every eps the largest pattern spans 70-160 degrees, a corridor over
    half the sky wide. A pattern is cut by the direction its flights leave
    the window (enter it, for arrivals), each time at the widest gap, into
    fans of at most limit degrees. Returns the new labels, numbered 1..k by
    decreasing size. limit <= 0 leaves the clusters as they are.
    """
    if limit <= 0:
        return cluster
    out = cluster.copy()
    nxt = int(out.max()) + 1
    for c in range(1, int(out.max()) + 1):
        m = np.flatnonzero(out == c)
        if len(m) < 2:
            continue
        mean, span = bearing_stats(bearing[m])
        if np.isfinite(span) and span <= limit:
            continue
        if not np.isfinite(mean):                  # no mean: measure from one of the flights
            mean = float(bearing[m[0]])
        rel = (bearing[m] - mean + 180.0) % 360.0 - 180.0
        order = np.argsort(rel, kind="stable")
        for a, b in _fans(rel[order], limit)[1:]:
            out[m[order[a:b]]] = nxt
            nxt += 1
    return relabel(out)


def plot_airport_op(apt, op, panels, window, out_path):
    """One figure per airport and operation; a subplot per runway.

    The paths are drawn as one line collection per pattern: thousands of
    separate line objects would take minutes to render, and drawn on top
    of each other at full opacity they would be solid ink. Each path is
    translucent instead, so a corridor gets darker where more flights use it.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    ncol = 2 if len(panels) in (2, 4) else min(len(panels), 3)
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.5 * ncol, 7.5 * nrow + 0.4),
                             squeeze=False)
    colors = plt.get_cmap("tab10").colors + plt.get_cmap("Set3").colors
    for ax, p in zip(axes.flat, panels):
        n = len(p["P"])
        alpha = max(0.06, min(0.8, 120.0 / n))       # full opacity up to 150 flights
        segments = {}                                # colour key -> list of paths
        for k in range(n):
            if p["role"][k] == "short":              # too little path to judge
                key = "short"
                ok = np.ones(len(p["paths"][k][1]), bool)
                path = p["paths"][k]
            else:
                c = p["cluster"][k]
                key = -1 if c < 0 else (c - 1) % len(colors)
                ok = np.isfinite(p["P"][k, :, 0])
                path = p["P"][k]
            if ok.any():
                segments.setdefault(key, []).append(
                    np.column_stack([path[1][ok], path[2][ok]]) if key == "short"
                    else np.column_stack([path[ok, 0], path[ok, 1]]))
        for key, segs in segments.items():
            if key == "short":
                style = dict(colors="0.75", linewidths=0.8, linestyles=":", alpha=0.8)
            else:
                style = dict(colors="0.55" if key == -1 else colors[key],
                             linewidths=0.9, alpha=alpha)
            ax.add_collection(LineCollection(segs, **style))
        ex, ey, hdg = p["end"]
        ax.plot([ex - 2.0 * math.sin(math.radians(hdg)), ex],
                [ey - 2.0 * math.cos(math.radians(hdg)), ey],
                color="k", lw=4, solid_capstyle="butt")
        for r in (10, 20, 30):
            ax.add_patch(plt.Circle((0, 0), r, fill=False, color="0.6",
                                    lw=0.5, ls="--"))
        ax.set_xlim(-34, 34)
        ax.set_ylim(-34, 34)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
        ax.set_xlabel("x nm (east)")
        ax.set_ylabel("y nm (north)")
        sizes = np.bincount(p["cluster"][p["cluster"] >= 0])[1:]
        n_short = int((p["role"] == "short").sum())
        ax.set_title(
            f"{apt} {op} {p['rwy']}: " + "  ".join(f"P{c} {n}" for c, n in enumerate(sizes[:5], 1))
            + ("  ..." if len(sizes) > 5 else "")
            + f"\nnoise {(p['cluster'] < 0).sum() - n_short}  short {n_short}", fontsize=10)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(f"{apt} {op}: horizontal patterns within {window:.0f} nm of the runway end "
                 "(gray = noise, dotted = too short to judge)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97 - 0.3 / fig.get_figheight()))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps-departure", type=float, default=EPS["departure"],
                    help="mean lateral deviation (nm) for departures (default %(default)s)")
    ap.add_argument("--eps-arrival", type=float, default=EPS["arrival"],
                    help="mean lateral deviation (nm) for arrivals (default %(default)s)")
    ap.add_argument("--min-samples", type=int, default=MIN_SAMPLES,
                    help="flights within eps needed to seed a pattern (default %(default)s)")
    ap.add_argument("--max-spread", type=float, default=MAX_SPREAD_DEG,
                    help="cut a pattern whose flights leave (or, for arrivals, enter) the window more "
                         "than this many degrees apart into fans of at most that width "
                         "(default %(default)s; 0 keeps DBSCAN's patterns as they are)")
    ap.add_argument("--window", type=float, default=WINDOW_NM,
                    help="path distance from the runway end a pattern covers, nm")
    ap.add_argument("--min-overlap", type=float, default=None,
                    help="common window needed to compare two flights, nm "
                         "(default: two thirds of the window)")
    ap.add_argument("--step", type=float, default=STEP_NM, help="resampling step, nm")
    ap.add_argument("--traj", default=TRAJ, help="directory of the trajectory stage")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--no-plot", action="store_true", help="skip the figures")
    args = ap.parse_args()
    eps = {"departure": args.eps_departure, "arrival": args.eps_arrival}
    min_overlap = args.min_overlap if args.min_overlap is not None else 2.0 * args.window / 3.0
    if not 0.0 < min_overlap < args.window:
        sys.exit("--min-overlap must be positive and smaller than --window: a flight "
                 "that fills the whole window has that much path at most")

    if not os.path.exists(REF):
        sys.exit(f"{REF} missing: run scripts/assign_runways.py first "
                 "(it caches the runway database)")
    ends = load_runway_ends(REF)
    asg = pd.read_csv(os.path.join(args.traj, "flights_runways.csv"))
    asg = asg[asg.op.isin(eps) & asg.runway.notna()]
    flights = pd.read_parquet(os.path.join(args.traj, "flights.parquet"),
                              columns=["flight_id", "t", "x_nm", "y_nm"])
    flights = flights[flights.flight_id.isin(asg.flight_id)]
    # row positions per flight, not one DataFrame per flight: with three
    # months of data there are 90,000 of them
    where = flights.groupby("flight_id", sort=False).indices
    grid = np.arange(0.0, args.window + args.step / 2, args.step)
    print(f"{len(asg)} departures/arrivals with a runway, window {args.window:.0f} nm "
          f"(overlap >= {min_overlap:.0f} nm), eps {eps}, min_samples {args.min_samples}")

    flight_rows, pattern_rows, samples, panels = [], [], [], {}
    for (apt, op, rwy), grp in asg.groupby(["airport", "op", "runway"]):
        if (apt, rwy) not in ends:
            print(f"skipping {apt} {op} {rwy}: runway end not in {REF}")
            continue
        end = ends[(apt, rwy)]
        grp = grp.sort_values("flight_id")
        paths = [anchored_path(flights.iloc[where[s.flight_id]], end, op)
                 for s in grp.itertuples()]
        pos_time = [resample(*p, grid) for p in paths]
        P = np.array([pt[0] for pt in pos_time])
        T = np.array([pt[1] for pt in pos_time])
        D, usable, n_dbscan, role, n_within, bearing, cluster = cluster_group(
            P, op, eps[op], args.min_samples, args.max_spread, args.step, min_overlap)
        n = len(grp)
        valid = np.isfinite(P[:, :, 0])
        pid = f"{apt}-{'DEP' if op == 'departure' else 'ARR'}-{rwy}"

        # medoid = most typical flight of a pattern (smallest mean deviation
        # to the others); each member's deviation from it gauges the fit
        medoid, dev = {}, {}
        for c in sorted(set(cluster) - {-1}):
            m = np.where(cluster == c)[0]
            sub = D[np.ix_(m, m)]
            reach = sub < NOT_COMPARABLE
            sub[~reach] = 0.0                  # in place: a copy of the block is all that is spared
            medoid[c] = m[int(np.argmin(sub.sum(1) / np.maximum(reach.sum(1), 1)))]
            dev[c] = D[m, medoid[c]]
            del sub

        # internal validity of the split; needs every pair comparable
        sil, k = np.nan, int(cluster.max())
        in_pattern = cluster >= 0
        if k >= 2 and in_pattern.sum() > k:
            sub = D[np.ix_(in_pattern, in_pattern)]
            if (sub < NOT_COMPARABLE).all():
                sil = silhouette_score(sub, cluster[in_pattern], metric="precomputed")

        for k_, s in enumerate(grp.itertuples()):
            v = valid[k_]
            c = cluster[k_]
            others = np.delete(D[k_], k_)
            others = others[others < NOT_COMPARABLE]
            to_medoid = D[k_, medoid[c]] if c > 0 else NOT_COMPARABLE
            uu = paths[k_][0]                 # ascending; arrivals fly it backwards
            u_first, u_last = (uu[-1], uu[0]) if op == "arrival" else (uu[0], uu[-1])
            flight_rows.append(dict(
                flight_id=s.flight_id, callsign=s.callsign, airport=apt, op=op,
                runway=rwy, pattern_id="" if c < 0 else f"{pid}-P{c}", cluster=c,
                role=role[k_], u_first_nm=round(float(u_first), 1),
                u_last_nm=round(float(u_last), 1),
                usable_nm=round(float((v.sum() - 1) * args.step), 1),
                n_within_eps=int(n_within[k_]),
                nn_dev_nm=round(float(others.min()), 2) if len(others) else np.nan,
                pattern_dev_nm=round(float(to_medoid), 2) if to_medoid < NOT_COMPARABLE else np.nan,
                window_end_bearing_deg=round(float(bearing[k_]), 1)
                if np.isfinite(bearing[k_]) else np.nan))
        if usable.any():
            ui = np.flatnonzero(usable)               # one table per runway, not per flight
            keep = valid[ui]
            samples.append(pd.DataFrame(dict(
                flight_id=np.repeat(grp.flight_id.to_numpy()[ui], keep.sum(1)),
                u_nm=np.broadcast_to(grid, keep.shape)[keep],
                x_nm=P[ui][keep, 0], y_nm=P[ui][keep, 1], t=T[ui][keep])))

        sizes = np.bincount(cluster[cluster >= 0])[1:]   # label 0 is unused: patterns are 1..k
        n_short = int((role == "short").sum())
        print(f"\n{apt} {op} {rwy}: {n} flights, {n - n_short} usable | {len(sizes)} patterns "
              f"{sizes[:12].tolist()}{' ...' if len(sizes) > 12 else ''} | noise {(cluster < 0).sum() - n_short} | short {n_short}"
              + (f" | fans cut from {n_dbscan} DBSCAN patterns" if len(sizes) > n_dbscan else "")
              + (f" | silhouette {sil:.2f}" if not np.isnan(sil) else ""))
        for c in sorted(medoid):
            m = np.where(cluster == c)[0]
            mean, spread = bearing_stats(bearing[m])
            dv = dev[c][dev[c] < NOT_COMPARABLE]
            pattern_rows.append(dict(
                pattern_id=f"{pid}-P{c}", airport=apt, op=op, runway=rwy, cluster=c,
                n_flights=len(m), n_core=int((role[m] == "core").sum()),
                medoid_flight_id=grp.flight_id.iloc[medoid[c]],
                dev_median_nm=round(float(np.median(dv)), 2),
                dev_max_nm=round(float(dv.max()), 2),
                window_end_bearing_deg=round(mean, 1) if np.isfinite(mean) else np.nan,
                bearing_spread_deg=round(spread, 1) if np.isfinite(spread) else np.nan))
            print(f"    {pid}-P{c}: {len(m):5d} flights ({int((role[m] == 'core').sum())} core), "
                  f"deviation from medoid median {np.median(dv):.2f} / max {dv.max():.2f} nm, "
                  f"window end toward {mean:.0f} deg (spread {spread:.0f} deg)")
        if not args.no_plot and usable.sum() >= args.min_samples:
            panels.setdefault((apt, op), []).append(
                dict(rwy=rwy, P=P, cluster=cluster, role=role, paths=paths, end=end))

    if not flight_rows:
        sys.exit("no flights to cluster")
    os.makedirs(args.out, exist_ok=True)
    fq = pd.DataFrame(flight_rows)
    pq = pd.DataFrame(pattern_rows)
    fq.to_csv(os.path.join(args.out, "flights_clusters.csv"), index=False)
    pq.to_csv(os.path.join(args.out, "patterns_summary.csv"), index=False)
    written = ["flights_clusters.csv", "patterns_summary.csv"]
    if samples:
        pd.concat(samples, ignore_index=True).to_parquet(
            os.path.join(args.out, "paths_resampled.parquet"), index=False)
        written.append("paths_resampled.parquet")
    print(f"\nroles: {fq.role.value_counts().to_dict()}")
    print(f"patterns: {len(pq)}; flights in a pattern: {(fq.cluster >= 0).sum()} of {len(fq)}")
    print(f"wrote {args.out}/{{{', '.join(written)}}}")
    if not args.no_plot:
        for (apt, op), ps in panels.items():
            out = os.path.join(args.out, f"{apt}_{op}.png")
            plot_airport_op(apt, op, ps, args.window, out)
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
