#!/usr/bin/env python3
"""Event-triggered incremental learning: the paper's Sec. 2.3.

The base learning (learn_models.py) learns a model library from a batch of
surveillance data. Then operations change: another runway opens, and with
it other departure procedures, approaches, climbs. The paper keeps the
library current in two steps, and this script replays the archive in time
order doing the same.

  when to update    Operational event triggers. The paper's trigger is the
                    operations dataset (ASPM): every change in the operating
                    runway configuration, together with the time of day, at
                    any airport of the metroplex whose procedures interact.
                    There is no ASPM for Detroit, so the configuration comes
                    from the traffic itself: assign_runways.py records,
                    every 15 minutes, which runways carried it. That record
                    is noisy (in a quiet quarter hour a single flight decides
                    whether a second runway shows), so a runway counts as in
                    use while it carries at least SHARE of the last two hours
                    of movements, and a change is an event once it has held
                    for an hour. In the archive KDTW changes configuration 4.3
                    times a day, the segments between changes lasting a
                    median of 3.2 hours. Time of day is not used: it matters
                    in the paper through the New York SOPs, and nothing
                    equivalent is at hand for Detroit. An airport whose
                    runway never changes is never triggered.

  how to update     For every model, P is its Eq. (3) cost on the flights it
                    was learned from and Q the same cost on the flights
                    recorded since. Their relative change |P - Q| / P is the
                    dissimilarity measure, and by it each model gets one of
                    three update types:

                      |P - Q| / P <  0.25   parameter update: bounds fitted
                                            again, breakpoints kept
                            0.25 ... 0.75   structure update: breakpoints found
                                            again on the new centroid, then bounds
                                   > 0.75   new pattern update: every model of
                                            the set learned again

                    After each update each threshold becomes the average of
                    itself and (0.25 or 0.75) x Q / P, so that they start at
                    0.25 and 0.75 and then follow the cost on new flights.

The library holds a model set per pattern AND runway configuration, learned
only from the flights of that configuration, as in the paper's LaGuardia
example, where one model describes the 'Flushing' period and another the
'Whitestone' period. An update likewise draws on one configuration's flights
only. (A first version of this script pooled them: a model fitted on the
procedures of two configurations fitted neither, and in weeks when an
uncommon landing configuration dominated, arrivals were flagged several
times as often as usual.)

The paper says each update type is performed "similar to each corresponding
part in the base learning algorithm" and refers to its authors' earlier work
for the details, which is not at hand. So, stated plainly, this is what
happens here beyond the rules above:

  * the incremental dataset of a model set is the flights of its
    configuration recorded since the set was last fitted. A set is updated
    only at a trigger, and only once that holds at least
    --min-update-flights flights (the paper states no minimum; the note at
    the top of learn_models.py shows why one is needed). A configuration's
    first hundred flights of a pattern become its first model set.
  * a new flight joins the pattern whose centroid path is nearest, provided
    the mean lateral deviation is within ASSIGN_SLACK pattern radii. A
    flight that joins none waits, with the others of its runway group, to
    form a pattern of its own: at each trigger their cluster is tried, and
    every cluster with at least --min-flights flights becomes a pattern.
    That is the new pattern update for a runway that only came into use
    after the base period; it takes as much evidence as the base learning,
    so the main patterns of a newly used runway appear after a few days.
    After --pending-triggers triggers without joining one, a flight is
    noise, as in the base learning.
  * alpha is the same for every model, as in the paper. A model set
    learned from about a hundred flights cannot locate a tail of a tenth
    of a percent: with alpha 0.0002 its bounds enclose every flight it was
    learned from, and one wayward flight widens them (--alpha-scaling
    raises alpha instead, tight bounds at the price of flagging about 1 in
    N flights).
  * a flight is scored when its segment ends, by the model set of its
    configuration if the library has one (on arrival; an operating system
    could do no better), and again whenever a set is fitted from flights
    that include it. The last scoring is what the paper's tables count,
    models there being judged by the flights they were learned from.

  --trigger daily updates the library every midnight and never looks at the
  operations data, so it knows no configurations: that is the paper's
  baseline, TempAD-OU. --trigger none never updates at all.

Inputs : data/trajs/flights.parquet, flights_runways.csv, airport_config.csv
         (earlier stages) and data/ref/runways.csv
Outputs: data/incremental/flight_scores.csv    every flight with a runway:
                                                  configuration, pattern, role,
                                                  robustness per feature, on
                                                  arrival and last
         data/incremental/events.csv           the triggers and the segment each ends
         data/incremental/updates.csv          per model set and trigger: P, Q,
                                                  dissimilarity, update type
         data/incremental/anomaly_summary.csv  anomalies per 1000 flights,
                                                  as in the paper's Tables 1-3
         data/incremental/library_final.json   the library at the end
         data/incremental/figures/*.png        models before and after the
                                                  first structure updates

Usage:
    python scripts/incremental_learn.py                       # events; about 5 min
    python scripts/incremental_learn.py --trigger daily --out data/incremental/daily
    python scripts/incremental_learn.py --airport KDTW --base-days 14
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cluster_trajectories as ct  # noqa: E402
import learn_models as lm          # noqa: E402

THRESHOLDS = (0.25, 0.75)  # dissimilarity below the first: parameter update; above the second: new pattern
WINDOW_BINS = 8            # a runway is in use while it carries >= SHARE of the last 2 h of movements
SHARE = 0.2
MIN_OPS = 16               # ...and at least this many movements were counted in that time
CONFIRM_BINS = 4           # a change is an event once it has held this long (1 h)
DAILY_UTC_HOUR = 4         # midnight local time (UTC-4): the baseline's nightly update
ASSIGN_SLACK = 1.25        # a flight joins the nearest pattern within this many pattern radii
PIECE_NM = 7.0             # a typical piece of a model, for fitting_alpha()
LEVELS = ("parameter", "structure", "new")
TAG = {"departure": "DEP", "arrival": "ARR"}
SCORE_COLS = ["flight_id", "airport", "op", "runway", "gate_time", "configuration", "pattern_id", "role",
              "feature", "on_arrival", "model_version", "model_flights", "model_fitted_at", "robustness",
              "anomalous",
              "anomalousness", "tightest_at_u_nm", "scored_at"]

HERE = os.path.dirname(os.path.abspath(__file__))
TRAJ = os.path.normpath(os.path.join(HERE, "..", "data", "trajs"))
OUT_DEFAULT = os.path.normpath(os.path.join(HERE, "..", "data", "incremental"))
REF = os.path.normpath(os.path.join(HERE, "..", "data", "ref", "runways.csv"))


# ---------------------------------------------------------------- triggers

def _counts(s: str) -> list:
    """"21R:12|22L:3" -> [("21R", 12), ("22L", 3)]"""
    return [(p.split(":")[0], int(p.split(":")[1])) for p in str(s).split("|") if ":" in p]


def in_use(config: pd.DataFrame, airport: str, window: int = WINDOW_BINS, share: float = SHARE,
           min_ops: int = MIN_OPS):
    """Per quarter hour and operation: which runways are in use.

    Judged over a rolling window of `window` quarter hours of movements, so
    that a quiet quarter hour does not read as a runway closing. Returns
    (bin start times, {operation: (bins x runways) of booleans}, {operation: runway names}).
    """
    k = config[config.airport == airport].copy()
    k["t"] = pd.to_datetime(k.bin_utc)
    bins = pd.date_range(k.t.min(), k.t.max(), freq="15min")      # every quarter hour, quiet ones too
    k = k.set_index("t").reindex(bins)
    use, names = {}, {}
    for op in ("departure", "arrival"):
        rws = sorted({a for s in k[f"{op}_runways"].dropna() for a, _ in _counts(s)})
        M = np.zeros((len(bins), len(rws)))
        for i, s in enumerate(k[f"{op}_runways"]):
            if isinstance(s, str):
                for a, n in _counts(s):
                    M[i, rws.index(a)] = n
        roll = pd.DataFrame(M).rolling(window, min_periods=1).sum().to_numpy()
        tot = roll.sum(1)
        use[op] = (roll >= share * tot[:, None]) & (tot[:, None] >= min_ops) & (roll > 0)
        names[op] = rws
    return bins, use, names


def configuration_events(config: pd.DataFrame, airport: str, window: int = WINDOW_BINS,
                         share: float = SHARE, min_ops: int = MIN_OPS, confirm: int = CONFIRM_BINS) -> list:
    """(time, before, after) of every confirmed configuration change, over the whole record.

    A configuration is (departure runways, arrival runways), tuples of names.
    Quarter hours with too little traffic to tell leave it standing. The
    first entry only sets the configuration in force; its `before` is None.
    """
    bins, use, names = in_use(config, airport, window, share, min_ops)
    current = candidate = None
    run = 0
    out = []
    for i in range(len(bins)):
        d = tuple(np.array(names["departure"])[use["departure"][i]])
        a = tuple(np.array(names["arrival"])[use["arrival"][i]])
        if not d or not a:
            continue
        state = (d, a)
        if current is None:
            current = state
            out.append((bins[i], None, state))
            continue
        if state == current:
            candidate, run = None, 0
            continue
        run = run + 1 if state == candidate else 1
        candidate = state
        if run >= confirm:
            out.append((bins[i] - (confirm - 1) * pd.Timedelta("15min"), current, state))
            current, candidate, run = state, None, 0
    return out




# ---------------------------------------------------------------- the library

class ModelSet:
    """A pattern's five models as learned from its flights under one runway configuration."""

    def __init__(self, models, P, grid, step, op, fitted_at):
        self.models, self.grid, self.fitted_at, self.version = models, grid, fitted_at, 1
        self.thresholds = {f: list(THRESHOLDS) for f in lm.FEATURES}
        for m in models.values():
            m["r_min"] = float(np.nanmin(m["r"]))
        h = models["horizontal"]
        u = np.asarray(h["u"])
        self.w = np.round(u / step).astype(int)                  # the pattern's stretch of the grid
        self.px, self.py = np.asarray(h["path"]["x"]), np.asarray(h["path"]["y"])
        self.pieces = [int(round((p - u[0]) / step)) for p in h["pieces"]]
        self.center = np.full((len(grid), 2), np.nan)
        self.center[self.w, 0], self.center[self.w, 1] = self.px, self.py
        self.domain = {f: np.round(np.asarray(m["u"]) / step).astype(int) for f, m in models.items()}
        dev = ct.deviation(P, self.center[None])                 # how far its flights lie from its centroid path
        dev = dev[np.isfinite(dev)]
        self.radius = max(float(ct.EPS[op]), float(dev.max()) if dev.size else 0.0)
        self.n_learned = int(models["horizontal"]["n_flights"])     # flights it was learned from

    def series(self, tab, P):
        """{feature: (flights x grid points)} of the features on each model's domain, flights in sorted order."""
        X, Y = lm.to_matrix(tab, self.grid, "x_nm"), lm.to_matrix(tab, self.grid, "y_nm")
        out = {"horizontal": lm.cross_track(X[:, self.w], Y[:, self.w], self.px, self.py, self.pieces)}
        for f in lm.FEATURES[1:]:
            out[f] = lm.to_matrix(tab, self.grid, f)[:, self.domain[f]]
        return out


class Pattern:
    """One pattern of a runway group.

    Under every runway configuration it has been learned from there is a
    ModelSet; flights of a configuration wait, apart from the others, for
    the next update of that set. As in the paper's LaGuardia example, the
    library holds one model for the 'Flushing' period and another for the
    'Whitestone' period, rather than one averaged over both.
    """

    def __init__(self, pid, airport, op, runway):
        self.id, self.airport, self.op, self.runway = pid, airport, op, runway
        self.sets = {}            # configuration -> ModelSet
        self.buffer = {}          # configuration -> (feature-table rows, resampled paths) since that set's last fit

    def latest(self):
        """The most recently fitted model set: what a configuration without one falls back to."""
        return max(self.sets.values(), key=lambda s: s.fitted_at)

    def set_for(self, cfg):
        """The model set to judge flights of configuration `cfg` with: their own, else the latest."""
        return self.sets.get(cfg) or (self.latest() if self.sets else None)

    def absorb(self, cfg, tab, P):
        """Flights recorded under one configuration wait for that configuration's next update.

        Kept in sorted flight-id order, the order series() gives their rows in.
        """
        if self.buffer.get(cfg) is None:
            self.buffer[cfg] = (tab, P)
            return
        old_tab, old_P = self.buffer[cfg]
        order = np.argsort(np.r_[old_tab.flight_id.unique(), tab.flight_id.unique()], kind="stable")
        merged = pd.concat([old_tab, tab], ignore_index=True).sort_values("flight_id", kind="stable")
        self.buffer[cfg] = (merged, np.concatenate([old_P, P])[order])

    def take_buffer(self, cfg):
        return self.buffer.pop(cfg, (None, None))


def rows_of(tab: pd.DataFrame, ids) -> pd.DataFrame:
    """The feature-table rows of the given flights, flights in the order of `ids`."""
    pos = tab.groupby("flight_id", sort=False).indices
    return tab.iloc[np.concatenate([pos[f] for f in ids])]


def split_by(cfg):
    """{configuration: positions} of the flights with configurations `cfg` (one each, in row order)."""
    out = {}
    for i, c in enumerate(np.asarray(cfg).astype(object)):
        out.setdefault(c, []).append(i)
    return {c: np.array(v) for c, v in out.items()}


def fitting_alpha(alpha, n, scaling=True):
    """alpha for a model learned from n flights.

    A model leaves flights outside its bounds only once it was learned
    from more than about 1 / (alpha x PIECE_NM) of them: with alpha 0.0002
    that is 700. Below it the bounds enclose every flight, and one
    wayward flight widens them. The base library's patterns have thousands
    of flights, a model set learned from one configuration a hundred-odd.
    With `scaling` alpha is raised in proportion for those, N x alpha x
    PIECE_NM staying at 1: the bounds then stay tight, but about 1 in N
    flights is left outside. Off by default, since it flags 35-55 per 1000
    flights where the paper's tables have 3-18 and the unscaled alpha 4-11.
    """
    return alpha * max(1.0, 1.0 / (alpha * PIECE_NM) / max(n, 1)) if scaling else alpha


def cost_of(model, S) -> float:
    """The model's Eq. (3) cost on a set of flights: f = tightness + eps + hinge / (alpha N)."""
    mu = np.asarray(model["u"])
    r = np.array([lm.score(model, mu, s)[0] for s in S])
    hinge = float(np.nansum(np.maximum(0.0, model["eps"] / 2.0 - r)))
    return model["tightness"] + model["eps"] + hinge / (model["alpha"] * len(S))


def assign(P, op, patterns, sets):
    """Index in `patterns` of the pattern each flight joins, -1 for none: the nearest centroid path
    (sets[i] being the model set patterns[i] is judged by) within ASSIGN_SLACK of that set's radius."""
    if not patterns or not len(P):
        return np.full(len(P), -1)
    dev = ct.deviation(P, np.array([s.center for s in sets]))
    limit = np.array([max(ct.EPS[op], ASSIGN_SLACK * s.radius) for s in sets])
    dev = np.where(np.isfinite(dev) & (dev <= limit), dev, np.inf)
    best = dev.argmin(1)
    return np.where(np.isfinite(dev[np.arange(len(P)), best]), best, -1)


def update_type(d: float, t1: float, t2: float) -> str:
    return LEVELS[0] if d < t1 else LEVELS[1] if d < t2 else LEVELS[2]


# ---------------------------------------------------------------- the archive

class Flights:
    """The archive's flights with a runway: their fixes and times, ready to be replayed."""

    def __init__(self, traj, airports):
        self.rw = pd.read_csv(os.path.join(traj, "flights_runways.csv"))
        self.rw = self.rw[self.rw.airport.isin(airports) & self.rw.runway.notna()]
        flights = pd.read_parquet(os.path.join(traj, "flights.parquet"),
                                  columns=["flight_id", "t", "x_nm", "y_nm", "alt_m", "spd_mps", "op"])
        self.fixes = lm.Fixes(flights[flights.flight_id.isin(self.rw.flight_id)])
        self.gate = self.rw.set_index("flight_id").gate_time      # flight_id -> gate time (epoch seconds)
        self.ends = ct.load_runway_ends(REF)
        self.grid = np.arange(0.0, ct.WINDOW_NM + ct.STEP_NM / 2, ct.STEP_NM)
        self.min_overlap = 2.0 * (len(self.grid) - 1) * ct.STEP_NM / 3.0

    def airport_flights(self, airport) -> pd.DataFrame:
        """The airport's runway rows whose runway has geometry, in time order."""
        k = self.rw[self.rw.airport == airport].sort_values("gate_time")
        return k[[(airport, r) in self.ends for r in k.runway]]

    def paths(self, rows):
        """(feature table, resampled paths (n, K, 2), usable) of runway rows, in the rows' order."""
        out, P = [], []
        for s in rows.itertuples():
            u, x, y, t = ct.anchored_path(self.fixes[s.flight_id], self.ends[(s.airport, s.runway)], s.op)
            pos, tt = ct.resample(u, x, y, t, self.grid)
            P.append(pos)
            ok = np.isfinite(pos[:, 0])
            out.append(pd.DataFrame(dict(flight_id=s.flight_id, u_nm=self.grid[ok], x_nm=pos[ok, 0],
                                         y_nm=pos[ok, 1], t=tt[ok])))
        empty = pd.DataFrame(columns=["flight_id", "u_nm", "x_nm", "y_nm", "t"] + lm.FEATURES[1:] + ["STE"])
        if not out:
            return empty, np.zeros((0, len(self.grid), 2)), np.zeros(0, bool)
        P = np.array(P)
        usable = (np.isfinite(P[:, :, 0]).sum(1) - 1) * ct.STEP_NM >= self.min_overlap
        # altitude, speed, STE and SPER at the path points
        tab = pd.concat(out, ignore_index=True)
        return lm.feature_table(tab, self.fixes), P, usable


def score_rows(pat, ms, cfg, tab, P, on_arrival, when, gate):
    """{flight_id: [one row per feature]}: robustness against one model set.

    on_arrival: the flight is scored by models not learned from it, as an
    operating system would score it. Rows are kept per flight so that a
    later scoring replaces them.
    """
    S = ms.series(tab, P)
    ids = list(tab.flight_id.unique())
    out = {fid: [] for fid in ids}
    for f in lm.FEATURES:
        m = ms.models[f]
        mu = np.asarray(m["u"])
        for i, s in enumerate(S[f]):
            r, u_at = lm.score(m, mu, s)
            bad = bool(r < -lm.TOL)
            # r-hat: 1 for a flight worse than any the model was learned from
            r_hat = min(r / min(m["r_min"], -lm.TOL), 1.0) if bad else 0.0
            out[ids[i]].append(dict(
                flight_id=ids[i], airport=pat.airport, op=pat.op, runway=pat.runway,
                gate_time=int(gate[ids[i]]), configuration=cfg, pattern_id=pat.id, role="pattern",
                feature=f, on_arrival=on_arrival, model_version=ms.version, model_flights=ms.n_learned,
                model_fitted_at=ms.fitted_at, robustness=r, anomalous=bad,
                anomalousness=r_hat, tightest_at_u_nm=u_at, scored_at=when))
    return out


def blank_row(fid, airport, op, runway, gate, cfg, reason):
    """The one row a flight gets that no model scores, and why."""
    return dict(flight_id=fid, airport=airport, op=op, runway=runway, gate_time=int(gate[fid]),
                configuration=cfg, pattern_id="", role=reason, feature="", on_arrival=True,
                model_version=0, model_flights=0, model_fitted_at=0, robustness=np.nan, anomalous=False,
                anomalousness=0.0, tightest_at_u_nm=np.nan, scored_at=0)


# ---------------------------------------------------------------- figures

def plot_update(out_path, pid, before, after, cfg, tab, P, feature):
    """One model set before and after an update, over the flights that caused it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    ids = list(tab.flight_id.unique())
    by = {fid: g.sort_values("u_nm") for fid, g in tab.groupby("flight_id")}
    alpha = max(0.08, min(0.8, 120.0 / len(ids)))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    ax = axes[0]
    segs = [by[f][["x_nm", "y_nm"]].to_numpy() for f in ids]
    ax.add_collection(LineCollection(segs, colors="0.6", linewidths=0.8, alpha=alpha))
    for ms, style in ((before, dict(color="0.3", ls="--", label="before")),
                      (after, dict(color="tab:blue", ls="-", label="after"))):
        m = ms.models["horizontal"]
        px, py, mu = ms.px, ms.py, np.asarray(m["u"])
        left, right = np.asarray(m["w_up"]), np.asarray(m["w_lo"])
        nx, ny = np.zeros(len(mu)), np.zeros(len(mu))
        for a, b in zip(m["pieces"][:-1], m["pieces"][1:]):
            k = np.flatnonzero((mu >= a - 1e-9) & (mu <= b + 1e-9))
            i0, i1 = int(np.argmin(np.abs(mu - a))), min(int(np.argmin(np.abs(mu - b))), len(mu) - 1)
            ex, ey = px[i1] - px[i0], py[i1] - py[i0]
            nx[k], ny[k] = -ey / math.hypot(ex, ey), ex / math.hypot(ex, ey)
        ax.plot(px, py, lw=1.5, **style)
        ax.plot(np.r_[px + left * nx, (px - right * nx)[::-1]], np.r_[py + left * ny, (py - right * ny)[::-1]],
                lw=0.9, **style)
    ax.update_datalim(np.vstack(segs))
    ax.set_aspect("equal")
    ax.set_xlabel("x nm (east)")
    ax.set_ylabel("y nm (north)")
    ax.set_title("horizontal: corridor before and after the update")
    ax.legend(fontsize=8)

    ax = axes[1]
    uu = np.asarray(after.models[feature]["u"])
    segs = [g for s in after.series(tab, P)[feature] for g in lm.runs(uu, s)]
    ax.add_collection(LineCollection(segs, colors="0.6", linewidths=0.7, alpha=alpha))
    for ms, style in ((before, dict(color="0.3", ls="--")), (after, dict(color="tab:blue", ls="-"))):
        m = ms.models[feature]
        u, c, up, lo = (np.asarray(m[k]) for k in ("u", "center", "w_up", "w_lo"))
        ax.plot(u, c, lw=1.5, **style)
        ax.plot(u, c + up, lw=0.9, **style)
        ax.plot(u, c - lo, lw=0.9, **style)
    ax.update_datalim(np.vstack(segs))
    ax.set_title(f"{feature}: bounds before (dashed) and after (solid)")
    ax.set_xlabel("path distance from the runway end u (nm)")
    ax.set_ylabel(lm.UNITS[feature])
    when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(after.fitted_at))
    fig.suptitle(f"{pid}, {cfg or 'any configuration'}: {len(ids)} flights recorded before the update at {when}",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- learning patterns from flights

def add_patterns(name, airport, op, runway, tab, P, cluster, cfg, flights, args, fitted_at,
                 scores, patterns, groups):
    """Learn a Pattern for every cluster with at least --min-flights flights.

    Within a pattern the flights of each runway configuration (cfg, one
    entry per flight) are learned on their own: a configuration needs
    --min-flights flights of its own for its model set, and the others wait
    in the pattern for a later update. Flights that get a model set are
    scored with it. name(c) gives the id of cluster c. Returns
    {flight_id: pattern id} for the flights that joined one.
    """
    joined = {}
    ids = tab.flight_id.unique()
    for c in sorted(set(cluster) - {-1}):
        m = np.flatnonzero(cluster == c)
        if len(m) < args.min_flights:
            continue
        pid = name(c)
        pat = Pattern(pid, airport, op, runway)
        patterns[pid] = pat
        groups.setdefault((airport, op, runway), []).append(pid)
        for k, mm in split_by(cfg[m]).items():
            tab_k, P_k = rows_of(tab, ids[m[mm]]), P[m[mm]]
            joined.update({fid: pid for fid in ids[m[mm]]})
            if len(mm) < args.min_flights:
                pat.absorb(k, tab_k, P_k)
                for fid in ids[m[mm]]:
                    scores[fid] = [blank_row(fid, airport, op, runway, flights.gate, k,
                                             "too few flights of its configuration for a model yet")]
                continue
            alpha = fitting_alpha(args.alpha, len(mm), args.alpha_scaling)
            ms = ModelSet(lm.pattern_models(pid, tab_k, flights.grid, alpha), P_k, flights.grid,
                          ct.STEP_NM, op, fitted_at)
            pat.sets[k] = ms
            scores.update(score_rows(pat, ms, k, tab_k, P_k, False, fitted_at, flights.gate))
    return joined


def base_library(airport, rows, cfg_at, flights, args, start, scores, patterns, groups):
    """The base learning on the batch before `start`: every runway group's patterns, with a model
    set per configuration, and the batch's flights scored or set aside with the reason."""
    for (op, runway), g in rows.groupby(["op", "runway"]):
        cfg = np.array([cfg_at(f) for f in g.flight_id], dtype=object)
        if (airport, runway) not in flights.ends:
            for i, s in enumerate(g.itertuples()):
                scores[s.flight_id] = [blank_row(s.flight_id, airport, op, runway, flights.gate, cfg[i],
                                                 "no runway geometry")]
            continue
        tab, P, _ = flights.paths(g)
        if not len(P):
            continue
        _, _, _, role, _, _, cluster = ct.cluster_group(P, op, min_overlap=flights.min_overlap)
        joined = add_patterns(lambda c: f"{airport}-{TAG[op]}-{runway}-P{c}", airport, op, runway,
                              tab, P, cluster, cfg, flights, args, start, scores, patterns, groups)
        for i, s in enumerate(g.itertuples()):
            if s.flight_id in joined:
                continue
            why = ("short" if role[i] == "short" else "noise") if cluster[i] < 0 else "pattern under --min-flights"
            scores[s.flight_id] = [blank_row(s.flight_id, airport, op, runway, flights.gate, cfg[i], why)]


# ---------------------------------------------------------------- the updates

def dissimilarity_of(pat, ms, cfg, tab, P, updates, when, fixed):
    """Per feature: the dissimilarity |P - Q| / P on the waiting flights, and so the update type.

    Logs one row per feature. Unless `fixed`, each threshold then becomes
    the average of itself and its initial share of Q / P. Returns
    ({feature: update type}, {feature: dissimilarity}).
    """
    S = ms.series(tab, P)
    types, d = {}, {}
    n = int(tab.flight_id.nunique())
    for f in lm.FEATURES:
        m = ms.models[f]
        Q = cost_of(m, S[f])
        d[f] = abs(m["cost"] - Q) / m["cost"]
        t1, t2 = ms.thresholds[f]
        types[f] = update_type(d[f], t1, t2)
        updates.append(dict(time=when, pattern_id=pat.id, configuration=cfg, model_version=ms.version,
                            feature=f, n_flights=n, P=m["cost"], Q=Q, dissimilarity=d[f], t1=t1, t2=t2,
                            update=types[f], action=""))
        if not fixed:
            ratio = Q / m["cost"]
            ms.thresholds[f] = [(t1 + THRESHOLDS[0] * ratio) / 2, (t2 + THRESHOLDS[1] * ratio) / 2]
    return types, d


def refit(pat, ms, tab, P, types, grid, alpha):
    """Parameter and structure updates of one model set: fitted again from the flights waiting for it.

    A parameter update keeps a model's breakpoints and fits its bounds
    again; a structure update finds the breakpoints again on the new
    centroid first, as learn_models.pattern_models does. Returns the new models.
    """
    ids = [str(x) for x in tab.flight_id.unique()]
    fresh = lm.pattern_models(pat.id, tab, grid, alpha) if "structure" in types.values() else {}
    X, Y = lm.to_matrix(tab, grid, "x_nm"), lm.to_matrix(tab, grid, "y_nm")
    models = {}
    for f in lm.FEATURES:
        if types[f] == "structure":
            models[f] = fresh[f]
            continue
        old = ms.models[f]
        mu = np.asarray(old["u"])
        w = ms.domain[f]
        if f == "horizontal":
            px, py = lm.nanmean(X[:, w]), lm.nanmean(Y[:, w])
            lat = lm.cross_track(X[:, w], Y[:, w], px, py, ms.pieces)
            m = lm.fit_model(mu, lat, alpha, ms.pieces)
            m["path"] = dict(u=mu.tolist(), x=px.tolist(), y=py.tolist())
        else:
            pieces = [int(round((p - mu[0]) / ct.STEP_NM)) for p in old["pieces"]]
            m = lm.fit_model(mu, lm.to_matrix(tab, grid, f)[:, w], alpha, pieces)
        m.update(pattern_id=pat.id, feature=f, unit=lm.UNITS[f], flight_ids=ids)
        m["statement"] = lm.describe(m, f)
        models[f] = m
    return models


# ---------------------------------------------------------------- the replay

def replay(airport, flights, args, trig, scores, updates, events, figures):
    """Base learning on the batch before the replay starts, then segment by segment.

    trig holds the start, the stop, the trigger times in between, the
    configuration in force over each segment (trig["cfg"]) and of every
    flight of the batch (trig["cfg_at"]). A segment runs from one trigger
    to the next, under one configuration. In it every flight joins the
    nearest pattern of its runway group and waits, under its
    configuration, for the next update of that configuration's model set;
    at the end trigger every set with enough waiting flights is evaluated
    and updated, a configuration's first waiting flights become its model
    set, and the segment's flights that joined no pattern may form one.
    Returns (patterns, groups): the library at the end.
    """
    all_rows = flights.airport_flights(airport)
    start, times, stop = trig["start"], trig["times"], trig["stop"]
    patterns, groups = {}, {}
    pending = {}                        # runway group -> flights waiting to form a pattern of their own
    base_library(airport, all_rows[all_rows.gate_time < start], trig["cfg_at"], flights, args, start,
                 scores, patterns, groups)
    cuts = [start] + list(times) + [stop]
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        cfg = trig["cfg"][i]                      # in force over [a, b); None when configurations are not used
        rows = all_rows[(all_rows.gate_time >= a) & (all_rows.gate_time < b)]
        tab, P, usable = flights.paths(rows)
        fid = rows.flight_id.to_numpy()
        n = len(rows)
        # 1. every flight joins the nearest pattern of its runway group
        pid_of = {}
        for (op, runway), idx in rows.groupby(["op", "runway"]).indices.items():
            cands = [patterns[p] for p in groups.get((airport, op, runway), [])]
            cands = [p for p in cands if p.sets]
            which = assign(P[idx], op, cands, [p.set_for(cfg) for p in cands])
            pid_of.update({fid[j]: cands[c].id for j, c in zip(idx, which) if c >= 0})
        # 2. ... and waits there, under its configuration, for that set's next update
        for pid in sorted(set(pid_of.values())):
            m = np.flatnonzero(np.array([pid_of.get(f) == pid for f in fid]))
            patterns[pid].absorb(cfg, rows_of(tab, fid[m]), P[m])
        # 3. the trigger that ends this segment
        done = set()
        if i < len(times):
            when, counts = b, dict(parameter=0, structure=0, new=0, first=0)
            # 3a. model sets with enough waiting flights: a first set, or the dissimilarity and its update
            for pid in list(patterns):
                pat = patterns.get(pid)
                if pat is None:
                    continue
                for k in list(pat.buffer):
                    tab_b, P_b = pat.buffer[k]
                    n_b = int(tab_b.flight_id.nunique())
                    if n_b < args.min_update_flights:
                        continue
                    pat.take_buffer(k)
                    old = pat.sets.get(k)
                    before, show, level, types, d = None, None, None, {}, {}
                    if old is None:                       # the configuration's first model set for this pattern
                        alpha = fitting_alpha(args.alpha, n_b, args.alpha_scaling)
                        models = lm.pattern_models(pid, tab_b, flights.grid, alpha)
                        action = "first model set for this configuration"
                        counts["first"] += 1
                        updates.append(dict(time=when, pattern_id=pid, configuration=k, model_version=1,
                                            feature="all", n_flights=n_b, P=np.nan,
                                            Q=np.nan, dissimilarity=np.nan, t1=np.nan, t2=np.nan, update="new",
                                            action=action))
                    else:
                        before = SimpleNamespace(models=copy.deepcopy(old.models), px=old.px.copy(),
                                                 py=old.py.copy())
                        types, d = dissimilarity_of(pat, old, k, tab_b, P_b, updates, when, args.fixed_thresholds)
                        level = max(types.values(), key=LEVELS.index)
                        if level == "new":               # cannot represent the flights: every model learned again
                            types = {f: "structure" for f in types}
                            action = "new pattern: every model learned again"
                        elif level == "structure":
                            action = "breakpoints found again, then bounds"
                            moved = [x for x in lm.FEATURES if types[x] == "structure"]
                            show = max(moved, key=lambda x: d[x])       # the feature that moved most, a profile if there is one
                        else:
                            action = "bounds fitted again"
                        alpha = fitting_alpha(args.alpha, n_b, args.alpha_scaling)
                        models = refit(pat, old, tab_b, P_b, types, flights.grid, alpha)
                        counts[level] += 1
                        for row in updates[-len(lm.FEATURES):]:
                            row["action"] = action
                    ms = ModelSet(models, P_b, flights.grid, ct.STEP_NM, pat.op, when)
                    if old is not None:
                        ms.thresholds, ms.version = old.thresholds, old.version + 1
                    pat.sets[k] = ms
                    scores.update(score_rows(pat, ms, k, tab_b, P_b, False, when, flights.gate))
                    done.update(tab_b.flight_id.unique())
                    if show is not None and len(figures) < args.plot:
                        figures.append((pid, before, ms, k, tab_b, P_b, show))
            # 3b. flights that joined no pattern wait, runway group by runway group, to form one of their own
            free = [j for j in range(n) if usable[j] and fid[j] not in pid_of and fid[j] not in done]
            for (op, runway), idx in rows.iloc[free].groupby(["op", "runway"]).indices.items():
                idx = np.array(free)[idx]
                pool = pending.setdefault((airport, op, runway), dict(
                    tab=tab.iloc[:0], P=np.zeros((0, P.shape[1], 2)), cfg=np.zeros(0, dtype=object),
                    tries=np.zeros(0, int), tried_at=0))
                pool["tab"] = pd.concat([pool["tab"], rows_of(tab, fid[idx])], ignore_index=True)
                pool["P"] = np.concatenate([pool["P"], P[idx]])
                pool["cfg"] = np.r_[pool["cfg"], np.full(len(idx), cfg, dtype=object)]
                pool["tries"] = np.r_[pool["tries"], np.zeros(len(idx), int)]
            for key, pool in list(pending.items()):
                op, runway = key[1], key[2]
                joined = {}
                grew = pool["tried_at"] + max(1, args.min_flights // 2)
                if len(pool["P"]) >= args.min_flights and len(pool["P"]) >= grew:
                    pool["tried_at"] = len(pool["P"])   # tried again only once as many new flights have gathered
                    cluster = ct.cluster_group(pool["P"], op, min_overlap=flights.min_overlap)[-1]
                    joined = add_patterns(lambda c: f"{airport}-{TAG[op]}-{runway}-N{i}.{c}", airport, op,
                                          runway, pool["tab"], pool["P"], cluster, pool["cfg"], flights, args,
                                          when, scores, patterns, groups)
                if joined:
                    pid_of.update(joined)
                    done.update(joined)
                    counts["new"] += len(set(joined.values()))
                    updates.append(dict(time=when, pattern_id="|".join(sorted(set(joined.values()))),
                                        configuration="|".join(sorted({str(c) for c in pool["cfg"]})),
                                        model_version=1, feature="all", n_flights=len(joined), P=np.nan, Q=np.nan,
                                        dissimilarity=np.nan, t1=np.nan, t2=np.nan, update="new",
                                        action="new pattern(s) from flights that joined none"))
                ids_p = pool["tab"].flight_id.unique()
                stay = np.array([f not in joined for f in ids_p]) & (pool["tries"] + 1 < args.pending_triggers)
                if stay.any():
                    pending[key] = dict(tab=rows_of(pool["tab"], ids_p[stay]), P=pool["P"][stay],
                                        cfg=pool["cfg"][stay], tries=pool["tries"][stay] + 1,
                                        tried_at=int(stay.sum()))
                else:
                    del pending[key]                  # the rest have waited long enough: they are noise
        # 4. the rest of the segment: scored on arrival if its configuration has a model set, else left waiting
        for pid in sorted(set(pid_of.values())):
            pat = patterns[pid]
            ms = pat.sets.get(cfg)
            m = [j for j in range(n) if pid_of.get(fid[j]) == pid and fid[j] not in done]
            if not m:
                continue
            if ms is not None:
                scores.update(score_rows(pat, ms, cfg, rows_of(tab, fid[m]), P[m], True, b, flights.gate))
            else:
                for j in m:
                    scores[fid[j]] = [blank_row(fid[j], airport, pat.op, pat.runway, flights.gate, cfg,
                                                "waiting for a model of its configuration")]
        for j in range(n):
            if fid[j] not in scores:
                why = "short" if not usable[j] else "noise"
                scores[fid[j]] = [blank_row(fid[j], airport, rows.op.iloc[j], rows.runway.iloc[j],
                                            flights.gate, cfg, why)]
        if i < len(times):
            info = trig["info"][i]
            events.append(dict(airport=airport, time=when,
                               time_utc=pd.Timestamp(when, unit="s").strftime("%Y-%m-%d %H:%M"),
                               kind=trig["kinds"][i],
                               depart_before=info.get("depart_before", ""), depart_after=info.get("depart_after", ""),
                               land_before=info.get("land_before", ""), land_after=info.get("land_after", ""),
                               configuration=cfg,
                               segment_start=pd.Timestamp(a, unit="s").strftime("%Y-%m-%d %H:%M"),
                               hours=round((b - a) / 3600.0, 2), flights=n, joined_a_pattern=len(pid_of),
                               parameter_updates=counts["parameter"], structure_updates=counts["structure"],
                               new_pattern_updates=counts["new"], first_model_sets=counts["first"]))
            if (i + 1) % 50 == 0:
                print(f"  {airport}: trigger {i + 1} of {len(times)}, "
                      f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime(b))} UTC", flush=True)
    return patterns, groups


# ---------------------------------------------------------------- the command

def find_triggers(config, airport, args, start, stop) -> dict:
    """The replay's triggers between start and stop: their times, kinds and what changed.

    With --trigger events it also returns the record of runway
    configurations, to date each flight with the one in force when it flew.
    """
    if args.trigger == "events":
        record = configuration_events(config, airport, args.window, args.share, args.min_ops, args.confirm)

        def label(state):
            return f"{'|'.join(state[0])} / {'|'.join(state[1])}"          # departure runways / arrival runways

        timeline = None if not record else (
            np.array([int(t.timestamp()) for t, _, _ in record]), [label(after) for _, _, after in record])
        ev = [(int(t.timestamp()), before, after) for t, before, after in record
              if before is not None and start < int(t.timestamp()) < stop]
        return dict(times=[t for t, _, _ in ev], kinds=["configuration"] * len(ev),
                    info=[dict(depart_before="|".join(b[0]), depart_after="|".join(a[0]),
                               land_before="|".join(b[1]), land_after="|".join(a[1])) for _, b, a in ev],
                    timeline=timeline)
    if args.trigger == "daily":
        first = pd.Timestamp(start, unit="s").ceil("D") + pd.Timedelta(hours=args.daily_utc_hour)
        ts = [int(t.timestamp()) for t in pd.date_range(first, pd.Timestamp(stop, unit="s"), freq="D")]
        ts = [t for t in ts if start < t < stop]
        return dict(times=ts, kinds=["daily"] * len(ts), info=[{}] * len(ts), timeline=None)
    return dict(times=[], kinds=[], info=[], timeline=None)


def in_force(timeline, times) -> list:
    """The configuration in force at each of `times` (None where configurations are not used)."""
    if timeline is None:
        return [None] * len(times)
    changes, labels = timeline
    return [labels[max(int(np.searchsorted(changes, t, side="right")) - 1, 0)] for t in times]


def write_outputs(args, start, scores, updates, events, figures, library):
    """Everything the replay produced, and the tables to compare with the paper's."""
    os.makedirs(args.out, exist_ok=True)
    sc = pd.DataFrame([r for rs in scores.values() for r in rs], columns=SCORE_COLS)
    sc["gate_time_utc"] = pd.to_datetime(sc.gate_time, unit="s").dt.strftime("%Y-%m-%d %H:%M")
    sc["period"] = np.where(sc.gate_time < start, "base", "incremental")
    sc.sort_values(["gate_time", "flight_id", "feature"], inplace=True)
    sc.to_csv(os.path.join(args.out, "flight_scores.csv"), index=False)

    cols = ["time", "time_utc", "pattern_id", "configuration", "model_version", "feature", "n_flights",
            "P", "Q", "dissimilarity", "t1", "t2", "update", "action"]
    up = pd.DataFrame(updates, columns=cols if not updates else None)
    if len(up):
        up["time_utc"] = pd.to_datetime(up.time, unit="s").dt.strftime("%Y-%m-%d %H:%M")
    up.to_csv(os.path.join(args.out, "updates.csv"), index=False)
    ev = pd.DataFrame(events)
    if not len(ev):
        ev = pd.DataFrame(columns=["airport", "time", "time_utc", "kind"])
    ev.to_csv(os.path.join(args.out, "events.csv"), index=False)

    # the paper's Tables 1-3: anomalies per 1000 flights, by operation and feature
    scored = sc[sc.role == "pattern"]
    summ = []
    for (apt, op, period), g in scored.groupby(["airport", "op", "period"]):
        for f in lm.FEATURES:
            s = g[g.feature == f]
            if len(s):
                arrived = s.anomalous & s.on_arrival
                summ.append(dict(airport=apt, operation=op, period=period, feature=f, n_flights=len(s),
                                 n_anomalies=int(s.anomalous.sum()), per_1000=round(1000 * s.anomalous.mean(), 1),
                                 n_on_arrival=int(s.on_arrival.sum()), n_anomalies_on_arrival=int(arrived.sum()),
                                 per_1000_on_arrival=round(1000 * arrived.sum() / max(int(s.on_arrival.sum()), 1), 1)))
    summary = pd.DataFrame(summ, columns=["airport", "operation", "period", "feature", "n_flights",
                                          "n_anomalies", "per_1000", "n_on_arrival",
                                          "n_anomalies_on_arrival", "per_1000_on_arrival"])
    summary.to_csv(os.path.join(args.out, "anomaly_summary.csv"), index=False)

    lib = [dict(pattern_id=p.id, airport=p.airport, op=p.op, runway=p.runway, configuration=k, version=ms.version,
                radius_nm=round(ms.radius, 3), fitted_at=ms.fitted_at, thresholds=ms.thresholds, models=ms.models)
           for p in library.values() for k, ms in p.sets.items()]
    json.dump(lib, open(os.path.join(args.out, "library_final.json"), "w"), indent=1)
    figs = os.path.join(args.out, "figures")
    for pid, before, ms, k, tab, P, f in figures:
        os.makedirs(figs, exist_ok=True)
        plot_update(os.path.join(figs, f"{pid}_v{ms.version}_{f}.png"), pid, before, ms, k, tab, P, f)

    inc = sc[sc.period == "incremental"]
    print("\nflights replayed after the base period, by what became of them:")
    for apt, g in inc.groupby("airport"):
        one = g.drop_duplicates("flight_id")            # flights without a model have a single row
        print(f"  {apt}: {len(one)} flights | " + " | ".join(f"{k} {v}" for k, v in one.role.value_counts().items()))
    if len(up):
        per_model = up[up.feature != "all"]
        print(f"\nmodel sets evaluated at a trigger: {len(per_model) // len(lm.FEATURES)}; by update type: "
              + ", ".join(f"{k} {v // len(lm.FEATURES)}" for k, v in per_model["update"].value_counts().items()))
        print("actions: " + "; ".join(f"{k} {v}" for k, v in up.action.value_counts().items()))
    if len(ev):
        print(f"\ntriggers: {len(ev)}; segment length in hours: median {ev.hours.median():.1f}, "
              f"shortest {ev.hours.min():.2f}, longest {ev.hours.max():.1f}")
    print("\nanomalies per 1000 flights, flights replayed after the base period, at their last scoring "
          "(models learned from the flights they judge, as the paper's tables do):")
    s = summary[summary.period == "incremental"]
    if len(s):
        print(s.pivot(index="feature", columns=["airport", "operation"], values="per_1000").to_string())
        print("\non arrival (scored by models not learned from them), per 1000 flights scored on arrival:")
        print(s.pivot(index="feature", columns=["airport", "operation"], values="per_1000_on_arrival").to_string())
    else:
        print("  none: no flight was scored after the base period")
    print(f"\nwrote {args.out}/flight_scores.csv, events.csv, updates.csv, anomaly_summary.csv, library_final.json"
          + (f", figures/ ({len(figures)})" if figures else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--airport", action="append",
                    help="ICAO code, repeatable (default: every airport of the project)")
    ap.add_argument("--base-days", type=float, default=30.0,
                    help="days of traffic, from the archive's first flight, that the base library is learned from "
                         "(default %(default)s)")
    ap.add_argument("--trigger", choices=["events", "daily", "none"], default="events",
                    help="what updates the library: confirmed runway-configuration changes; every midnight, the "
                         "paper's baseline TempAD-OU, which knows no configurations; or nothing (default %(default)s)")
    ap.add_argument("--alpha", type=float, default=lm.ALPHA,
                    help="Eq. (3) trade-off for every model (default %(default)s, as learn_models.py)")
    ap.add_argument("--min-flights", type=int, default=lm.MIN_FLIGHTS,
                    help="flights needed for a pattern, and for a model set of one configuration (default %(default)s)")
    ap.add_argument("--min-update-flights", type=int,
                    help="flights of one configuration recorded since a model set's last update before it is "
                         "updated at all (default: --min-flights)")
    ap.add_argument("--pending-triggers", type=int, default=30,
                    help="triggers a flight that joined no pattern waits to form one of its own before it "
                         "counts as noise (default %(default)s)")
    ap.add_argument("--alpha-scaling", action="store_true",
                    help="raise alpha for model sets learned from few flights, so that they leave flights outside "
                         "their bounds as the base library's do; the bounds then stay tight where a wayward flight "
                         "would otherwise widen them, but about 1 in N flights is flagged, N being the flights "
                         "learned from: 35-55 per 1000 against 4-11 on KDTW (see the note at the top of this script)")
    ap.add_argument("--fixed-thresholds", action="store_true",
                    help="keep the thresholds at 0.25 and 0.75 instead of moving them with Q / P")
    ap.add_argument("--window", type=int, default=WINDOW_BINS,
                    help="quarter hours of traffic over which a runway's use is judged (default %(default)s)")
    ap.add_argument("--share", type=float, default=SHARE,
                    help="share of that traffic a runway must carry to count as in use (default %(default)s)")
    ap.add_argument("--min-ops", type=int, default=MIN_OPS,
                    help="movements needed in that time to judge at all (default %(default)s)")
    ap.add_argument("--confirm", type=int, default=CONFIRM_BINS,
                    help="quarter hours a change must hold to be an event (default %(default)s)")
    ap.add_argument("--daily-utc-hour", type=int, default=DAILY_UTC_HOUR,
                    help="UTC hour of the daily update (default %(default)s: midnight local time)")
    ap.add_argument("--traj", default=TRAJ, help="directory of the trajectory stage")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--plot", type=int, default=6,
                    help="figures to draw of structure updates, in order of occurrence (default %(default)s; 0: none)")
    args = ap.parse_args()
    if args.min_update_flights is None:
        args.min_update_flights = args.min_flights

    config = pd.read_csv(os.path.join(args.traj, "airport_config.csv"))
    airports = args.airport or sorted(config.airport.unique())
    flights = Flights(args.traj, airports)
    first, last = int(flights.rw.gate_time.min()), int(flights.rw.gate_time.max()) + 1
    start = first + int(args.base_days * 86400)
    if not first < start < last:
        sys.exit(f"--base-days must leave flights to replay: the archive spans {(last - first) / 86400:.1f} days")

    scores, updates, events, figures, library = {}, [], [], [], {}
    started = time.time()
    print(f"trigger: {args.trigger}; base library from the first {args.base_days:g} days, then "
          f"{(last - start) / 86400:.1f} days replayed; alpha {args.alpha}; a model set is updated once "
          f"{args.min_update_flights} flights of its configuration are waiting", flush=True)
    for airport in airports:
        rows = flights.rw[flights.rw.airport == airport]
        if rows.empty:
            continue
        stop = min(last, int(rows.gate_time.max()) + 1)
        trig = find_triggers(config, airport, args, start, stop)
        trig.update(start=start, stop=stop)
        trig["cfg"] = in_force(trig["timeline"], [start] + trig["times"])
        trig["cfg_at"] = dict(zip(rows.flight_id, in_force(trig["timeline"], rows.gate_time.to_numpy()))).get
        print(f"{airport}: {int((rows.gate_time < start).sum())} flights in the batch, "
              f"{int((rows.gate_time >= start).sum())} to replay, {len(trig['times'])} triggers"
              + (f", {len(set(trig['cfg']))} configurations over the replay" if trig["timeline"] else ""),
              flush=True)
        patterns, _ = replay(airport, flights, args, trig, scores, updates, events, figures)
        library.update(patterns)
        print(f"{airport}: {len(patterns)} patterns in the library at the end ({time.time() - started:.0f} s)",
              flush=True)
    write_outputs(args, start, scores, updates, events, figures, library)
    print(f"done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
