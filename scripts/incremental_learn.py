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
                    for an hour. The trigger fires then, at the end of the
                    quarter hour that confirms it, not when it began: ASPM
                    reports a configuration as it happens, while this record
                    knows a change only after the fact, and the replay acts
                    on nothing it could not have known at the time. Flights
                    flown since the change began are scored on arrival under
                    the configuration known while they flew, and learned
                    from under the one they flew under, which the trigger
                    has just made known. In the archive KDTW changes configuration 4.3
                    times a day, the segments between changes lasting a
                    median of 3.2 hours. Time of day is not used: it matters
                    in the paper through the New York SOPs, and nothing
                    equivalent is at hand for Detroit. An airport whose
                    runway never changes is never triggered.

  how to update     For every model, P is its Eq. (3) cost on the flights it
                    was learned from and Q the same cost on the flights
                    recorded since, its tightness measured against their
                    own centroid as Eq. (3) defines it. Their relative change
                    |P - Q| / P is the dissimilarity measure, and by it each
                    model gets one of three update types:

                      |P - Q| / P < t1        parameter update: bounds fitted
                                              again, breakpoints kept
                                t1 ... t2     structure update: breakpoints found
                                              again on the new centroid, then bounds
                                     > t2     new pattern update: the flights do
                                              not belong to this pattern

                    t1 and t2 start at the paper's 0.25 and 0.75. They suit
                    this data as long as an update's flights are the
                    pattern's own, which is what admission (see assign())
                    sees to. Q counts every flight outside the bounds times
                    1 / (alpha N'), so with alpha 0.0002 and the hundred-odd
                    flights of an update, a few flights that do not belong
                    outweigh the tightness. On the base period, batches of a
                    pattern's own members had a median dissimilarity of 0.05,
                    and 5% of them were above 0.75.
                    --calibrate-thresholds starts t1 and t2 from the base
                    period instead (see calibrate()).

                    Parameter and structure updates refit on the set's memory
                    of past flights together with the new ones, so the model
                    keeps what it learned before, as the paper asks: "the
                    models before the update [are] a representative summary
                    of the past dataset". The memory is a random sample, at
                    most --memory flights, of the flights the set was last
                    fitted on. Old flights therefore fade a little at each
                    update rather than being dropped at once. A memory without
                    a cap would amount to the batch relearning the paper sets
                    out to avoid.

                    A new pattern update leaves the existing model set as it
                    is: the flights go to the pool of flights that joined no
                    pattern, where they are clustered and, with enough like
                    them, become a new pattern beside the old one. Only the
                    horizontal model can call for a new pattern, patterns
                    being horizontal; a profile model (altitude, speed, STE,
                    SPER) that is that far off gets a structure update.

                    After each evaluation each threshold becomes the average
                    of itself and its starting value x Q / P, Q / P relative
                    to its median in the calibration (1 for the paper's
                    thresholds): this is the paper's moving average "using
                    the value of Q". Traffic as ordinary as the
                    calibration's leaves the thresholds where they started.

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
    the mean lateral deviation is within ASSIGN_SLACK pattern radii and the
    flight is within the clustering's eps of at least one flight the
    pattern was learned from, under any configuration. That is DBSCAN's rule for joining
    a cluster, so an update's flights are the pattern's own, as in the base
    learning. One cost: a flight that strays far off its corridor joins
    nothing and is not scored, just as DBSCAN's noise is not in the base
    learning. A flight that joins none waits, with the others of its runway group, to
    form a pattern of its own: at each trigger their cluster is tried, and
    every cluster with at least --min-flights flights becomes a pattern.
    The flights a new pattern update sends away wait in the same pool.
    That is also how a runway that only came into use after the base
    period gets its patterns; it takes as much evidence as the base
    learning, so the main patterns of a newly used runway appear after a
    few days.
    After --pending-triggers triggers without joining one, a flight is
    noise, as in the base learning.
  * alpha is the same for every model, as in the paper. A model set
    learned from about a hundred flights cannot locate a tail of a tenth
    of a percent: with alpha 0.0002 its bounds enclose every flight it was
    learned from, and one wayward flight widens them (--alpha-scaling
    raises alpha instead, tight bounds at the price of flagging about 1 in
    N flights).
  * a flight is scored on arrival by the model set of the configuration
    known while it flew, if the library has one, as the library stood
    before the trigger that ends its segment (the models do not change
    within a segment, so this is the set an operating system would have
    used), and again by the set fitted at the trigger that ends its wait.
    Flights recalled from memory for a later fit are not scored again. The
    last scoring is what the paper's tables count, models there being
    judged by the flights they were learned from.
  * anomalies are counted as the paper's tables count them: occurrences,
    each separate excursion of a flight outside a model's bounds counting
    once (see learn_models.excursions()). The share of flights flagged is
    reported beside them.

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
         data/incremental/calibration.csv      the starting thresholds per
                                                  operation and feature
         data/incremental/library_final.json   the library at the end
         data/incremental/figures/*.png        models before and after the
                                                  first structure updates

Usage:
    python scripts/incremental_learn.py                       # events; 10-15 min on 32 cores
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

THRESHOLDS = (0.25, 0.75)  # the paper's: dissimilarity below the first: parameter update; above the second: new pattern
CALIB_QUANTILES = (0.5, 0.99)  # calibrated thresholds: these quantiles of the dissimilarity of ordinary traffic
CALIB_FIT_SHARE = 0.7      # calibration fits on a base model set's earliest 70% of flights, scores the rest
CALIB_MIN = 20             # dissimilarities needed to calibrate an operation and feature; else the paper's
WINDOW_BINS = 8            # a runway is in use while it carries >= SHARE of the last 2 h of movements
SHARE = 0.2
MIN_OPS = 16               # ...and at least this many movements were counted in that time
CONFIRM_BINS = 4           # a change is an event once it has held this long (1 h)
DAILY_UTC_HOUR = 4         # midnight local time (UTC-4): the baseline's nightly update
ASSIGN_SLACK = 1.25        # a flight joins the nearest pattern within this many pattern radii ...
ADMIT_MEMBERS = 1000       # ... and within eps of one of (a sample of up to this many of) its flights; see assign()
MEMORY = 1000              # past flights a model set keeps to refit on with the new ones; see --memory
RNG = np.random.default_rng(0)  # which flights the memory keeps: fixed seed, so a replay is reproducible
PIECE_NM = 7.0             # a typical piece of a model, for fitting_alpha()
LEVELS = ("parameter", "structure", "new")
TAG = {"departure": "DEP", "arrival": "ARR"}
SCORE_COLS = ["flight_id", "airport", "op", "runway", "gate_time", "configuration", "pattern_id", "role",
              "feature", "on_arrival", "model_version", "model_flights", "model_fitted_at", "robustness",
              "anomalous", "occurrences",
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
    """(began, known, before, after) of every confirmed configuration change, over the whole record.

    A configuration is (departure runways, arrival runways), tuples of names.
    Quarter hours with too little traffic to tell leave it standing. `began`
    is the start of the first quarter hour that showed the new configuration;
    `known` is the end of the quarter hour that confirmed it, `confirm`
    quarter hours later: the first moment the traffic record holds the
    change, and so when a system watching it could act on it. The first
    entry only sets the configuration in force; its `before` is None, and it
    is known at the end of its quarter hour.
    """
    bins, use, names = in_use(config, airport, window, share, min_ops)
    q = pd.Timedelta("15min")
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
            out.append((bins[i], bins[i] + q, None, state))
            continue
        if state == current:
            candidate, run = None, 0
            continue
        run = run + 1 if state == candidate else 1
        candidate = state
        if run >= confirm:
            out.append((bins[i] - (confirm - 1) * q, bins[i] + q, current, state))
            current, candidate, run = state, None, 0
    return out




# ---------------------------------------------------------------- the library

class ModelSet:
    """A pattern's five models as learned from its flights under one runway configuration."""

    def __init__(self, models, P, grid, step, op, fitted_at):
        self.models, self.grid, self.fitted_at, self.version = models, grid, fitted_at, 1
        self.start = {f: (THRESHOLDS[0], THRESHOLDS[1], 1.0) for f in lm.FEATURES}   # see begin()
        self.thresholds = {f: list(THRESHOLDS) for f in lm.FEATURES}
        for m in models.values():
            m["r_min"] = float(np.nanmin(m["r"]))
        h = models["horizontal"]
        u = np.asarray(h["u"])
        self.w = np.round(u / step).astype(int)                  # the pattern's stretch of the grid
        self.px, self.py = np.asarray(h["path"]["x"]), np.asarray(h["path"]["y"])
        self.pieces = lm.piece_indices(h)
        self.center = np.full((len(grid), 2), np.nan)
        self.center[self.w, 0], self.center[self.w, 1] = self.px, self.py
        self.domain = {f: np.round(np.asarray(m["u"]) / step).astype(int) for f, m in models.items()}
        dev = ct.deviation(P, self.center[None])                 # how far its flights lie from its centroid path
        dev = dev[np.isfinite(dev)]
        self.radius = max(float(ct.EPS[op]), float(dev.max()) if dev.size else 0.0)
        self.n_learned = int(models["horizontal"]["n_flights"])     # flights it was learned from
        self.memory = None        # (feature-table rows, paths) of past flights to refit on; see remember()
        keep = np.sort(RNG.choice(len(P), ADMIT_MEMBERS, replace=False)) if len(P) > ADMIT_MEMBERS else slice(None)
        self.members = np.asarray(P)[keep]                       # paths a new flight must be near to join; see assign()

    def begin(self, start):
        """Start the thresholds from calibrated values, {feature: (t1, t2, typical Q / P)};
        None keeps the paper's 0.25 and 0.75 (with a typical Q / P of 1)."""
        if start:
            self.start = dict(start)
            self.thresholds = {f: [s[0], s[1]] for f, s in self.start.items()}
        return self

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

    def admission(self, cfg, cap=ADMIT_MEMBERS, rng=RNG):
        """What assign() judges a flight of configuration `cfg` by: the centroid path and radius of
        set_for(cfg), and the flights of every configuration's model set, at most `cap` of them.
        A pattern is horizontal and the clustering formed it from all configurations' flights,
        so one configuration's few hundred would turn away flights DBSCAN would have kept."""
        s = self.set_for(cfg)
        members = np.concatenate([m.members for m in self.sets.values()])
        if len(members) > cap:
            members = members[np.sort(rng.choice(len(members), cap, replace=False))]
        return SimpleNamespace(center=s.center, radius=s.radius, members=members)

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


def merge_flights(*sets):
    """Several (feature-table rows, paths) sets as one, flights in sorted id order, the
    order series() gives their rows in. None or empty sets are skipped."""
    sets = [s for s in sets if s is not None and len(s[1])]
    if len(sets) == 1:
        return sets[0]
    ids = np.concatenate([s[0].flight_id.unique() for s in sets])
    order = np.argsort(ids, kind="stable")
    tab = pd.concat([s[0] for s in sets], ignore_index=True)
    return rows_of(tab, ids[order]), np.concatenate([s[1] for s in sets])[order]


def remember(tab, P, cap, rng=RNG):
    """A model set's memory: a random sample of at most `cap` of the flights it was just fitted
    on, kept in their order. None when cap is 0: the set then forgets its flights."""
    if cap <= 0:
        return None
    n = len(P)
    if n <= cap:
        return tab, P
    keep = np.sort(rng.choice(n, cap, replace=False))
    return rows_of(tab, tab.flight_id.unique()[keep]), P[keep]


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
    """The model's Eq. (3) cost on a set of flights: f = tightness - eps + hinge / (alpha N).

    S: (flights x the model's grid points). The tightness is, as Eq. (3) defines it, the
    cumulative absolute distance between the bounds and the centroid of these flights. While
    their centroid lies between the bounds that is the band's width, as for the flights the model
    was learned from; where it strays outside, twice the excursion is added. Where none of the
    flights has data the band's width counts.
    """
    mu = np.asarray(model["u"])
    S = np.asarray(S, float).reshape(-1, len(mu))
    r = np.array([lm.score(model, mu, s)[0] for s in S])
    hinge = float(np.nansum(np.maximum(0.0, model["eps"] / 2.0 - r)))
    up, lo = np.asarray(model["w_up"]), np.asarray(model["w_lo"])
    c = lm.nanmean(S - np.asarray(model["center"]))             # their centroid, as an offset from the model's
    dist = np.where(np.isfinite(c), np.abs(up - c) + np.abs(c + lo), up + lo)
    du = float(np.mean(np.diff(mu))) if len(mu) > 1 else 1.0
    return float((dist * du).sum()) - model["eps"] + hinge / (model["alpha"] * len(S))


def assign(P, op, patterns, sets):
    """Index in `patterns` of the pattern each flight joins, -1 for none.

    sets[i] is what patterns[i] is judged by (Pattern.admission(): centroid
    path, radius, members). A flight joins the pattern with the nearest
    centroid path among those it is admitted to. It is admitted to one
    when two things hold:
      * its path lies within ASSIGN_SLACK of the radius of the centroid
        path, a quick first filter; and
      * it lies within the clustering's eps of at least one flight the
        pattern was learned from, under any configuration (members). This
        is DBSCAN's rule for joining a cluster, applied to new flights, with
        any member standing in for a core flight. Without it a flight joins
        whatever centroid it is near, including flights the clustering would
        have called noise or given to a sibling pattern. A few of them in an
        update's batch make its dissimilarity |P - Q| / P call for a new
        pattern.
    On the base period of the archive (later flights against patterns
    fitted on the earlier ones), the rule admits 95% of a pattern's members
    to it and 2% of the flights that belong to no pattern. Batches of the
    flights it admits have a median dissimilarity of 0.05, as batches of
    members do; with the centroid filter alone, 12% of the admitted flights
    were not members and the median was 1.6.
    A set without members (as in a test) is judged by the centroid alone.
    """
    if not patterns or not len(P):
        return np.full(len(P), -1)
    dev = ct.deviation(P, np.array([s.center for s in sets]))
    limit = np.array([max(ct.EPS[op], ASSIGN_SLACK * s.radius) for s in sets])
    dev = np.where(np.isfinite(dev) & (dev <= limit), dev, np.inf)
    for k, s in enumerate(sets):
        cand = np.flatnonzero(np.isfinite(dev[:, k]))
        members = getattr(s, "members", None)
        if not len(cand) or members is None or not len(members):
            continue
        # (members, candidates); the small set goes second, deviation() loops over it
        nearest = ct.deviation(members, P[cand]).min(0)
        dev[cand[nearest > ct.EPS[op]], k] = np.inf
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
                occurrences=lm.occurrences(m, mu, s), anomalousness=r_hat, tightest_at_u_nm=u_at,
                scored_at=when))
    return out


def blank_row(fid, airport, op, runway, gate, cfg, reason):
    """The one row a flight gets that no model scores, and why."""
    return dict(flight_id=fid, airport=airport, op=op, runway=runway, gate_time=int(gate[fid]),
                configuration=cfg, pattern_id="", role=reason, feature="", on_arrival=True,
                model_version=0, model_flights=0, model_fitted_at=0, robustness=np.nan, anomalous=False,
                occurrences=0, anomalousness=0.0, tightest_at_u_nm=np.nan, scored_at=0)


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
                 scores, patterns, groups, collect=None):
    """Learn a Pattern for every cluster with at least --min-flights flights.

    Within a pattern the flights of each runway configuration (cfg, one
    entry per flight) are learned on their own: a configuration needs
    --min-flights flights of its own for its model set, and the others wait
    in the pattern for a later update. Flights that get a model set are
    scored with it, and the set's thresholds start from args.start, the
    calibration of its operation. name(c) gives the id of cluster c. With
    `collect`, every model set's (operation, pattern id, flights' rows,
    paths) is appended to it, for calibrate(). Returns {flight_id: pattern
    id} for the flights that joined one.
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
                          ct.STEP_NM, op, fitted_at).begin(args.start.get(op))
            ms.memory = remember(tab_k, P_k, args.memory)
            pat.sets[k] = ms
            if collect is not None:
                collect.append((op, pid, tab_k, P_k))
            scores.update(score_rows(pat, ms, k, tab_k, P_k, False, fitted_at, flights.gate))
    return joined


def base_library(airport, rows, cfg_at, flights, args, start, scores, patterns, groups, collect=None):
    """The base learning on the batch before `start`: every runway group's patterns, with a model
    set per configuration, and the batch's flights scored or set aside with the reason. With
    `collect`, every model set's flights are appended to it, as add_patterns() does."""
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
                              tab, P, cluster, cfg, flights, args, start, scores, patterns, groups, collect)
        for i, s in enumerate(g.itertuples()):
            if s.flight_id in joined:
                continue
            why = ("short" if role[i] == "short" else "noise") if cluster[i] < 0 else "pattern under --min-flights"
            scores[s.flight_id] = [blank_row(s.flight_id, airport, op, runway, flights.gate, cfg[i], why)]


# ---------------------------------------------------------------- the updates

def to_pool(pending, key, tab, P, cfg):
    """Flights that belong to no pattern join their runway group's pool, where they wait to form
    one of their own. tab: their feature-table rows, P: their paths, cfg: one configuration each."""
    pool = pending.setdefault(key, dict(tab=tab.iloc[:0], P=np.zeros((0,) + P.shape[1:]),
                                        cfg=np.zeros(0, dtype=object), tries=np.zeros(0, int), tried_at=0))
    pool["tab"] = pd.concat([pool["tab"], tab], ignore_index=True)
    pool["P"] = np.concatenate([pool["P"], P])
    pool["cfg"] = np.r_[pool["cfg"], np.asarray(cfg, dtype=object)]
    pool["tries"] = np.r_[pool["tries"], np.zeros(len(P), int)]


def calibrate(base_sets, args, grid, quantiles=CALIB_QUANTILES):
    """Starting thresholds per operation and feature, from ordinary traffic of the base period.

    Used only with --calibrate-thresholds; by default the thresholds start at
    the paper's 0.25 and 0.75, which suit batches of a pattern's own flights.
    This measures the scale of the dissimilarity |P - Q| / P on the base
    period instead. Each base model set is fitted again on its earliest
    CALIB_FIT_SHARE of flights (flight ids begin with the time, so id order
    is time order), and the rest are cut, in time order, into batches of
    --min-update-flights flights, the size of a real update. Each batch's
    dissimilarity against the refitted set is ordinary traffic by
    construction: the flights belong to the pattern and fly under its
    configuration. Threshold 1 is the `quantiles[0]` quantile of these per
    operation and feature, threshold 2 the `quantiles[1]` quantile, so that
    ordinary traffic splits evenly between parameter and structure updates
    and calls for a new pattern about 1% of the time. With fewer than
    CALIB_MIN batches the paper's values are kept.

    base_sets: (operation, pattern id, feature-table rows, paths) of every
    model set of the base library. Returns ({operation: {feature: (t1, t2,
    median Q / P)}}, one row per operation and feature for calibration.csv).
    """
    b = args.min_update_flights
    seen = {}                                   # (op, feature) -> [(dissimilarity, Q / P)]
    for op, pid, tab, P in base_sets:
        ids = tab.flight_id.unique()
        order = np.argsort(ids, kind="stable")
        n_fit = max(args.min_flights, int(CALIB_FIT_SHARE * len(ids)))
        k = (len(ids) - n_fit) // b
        if k < 1:
            continue
        fit = order[:n_fit]
        alpha = fitting_alpha(args.alpha, n_fit, args.alpha_scaling)
        ms = ModelSet(lm.pattern_models(pid, rows_of(tab, ids[fit]), grid, alpha), P[fit], grid,
                      ct.STEP_NM, op, 0)
        for j in range(k):
            sel = order[n_fit + j * b:n_fit + (j + 1) * b]
            S = ms.series(rows_of(tab, ids[sel]), P[sel])
            for f in lm.FEATURES:
                m = ms.models[f]
                Q = cost_of(m, S[f])
                seen.setdefault((op, f), []).append((abs(m["cost"] - Q) / m["cost"], Q / m["cost"]))
    start, rows = {}, []
    for op in ("departure", "arrival"):
        for f in lm.FEATURES:
            v = np.array(seen.get((op, f), [])).reshape(-1, 2)
            if len(v) >= CALIB_MIN:
                t1, t2 = (float(np.quantile(v[:, 0], q)) for q in quantiles)
                start.setdefault(op, {})[f] = (t1, max(t2, t1), float(np.median(v[:, 1])))
                source = "calibrated"
            else:
                start.setdefault(op, {})[f] = (THRESHOLDS[0], THRESHOLDS[1], 1.0)
                source = "paper (too few batches)"
            t1, t2, typical = start[op][f]
            rows.append(dict(operation=op, feature=f, batches=len(v), t1=t1, t2=t2, typical_Q_over_P=typical,
                             median_dissimilarity=float(np.median(v[:, 0])) if len(v) else np.nan,
                             source=source))
    return start, rows


def dissimilarity_of(pat, ms, cfg, tab, P, updates, when, fixed):
    """Per feature: the dissimilarity |P - Q| / P on the waiting flights, and so the update type.

    Only the horizontal model can call for a new pattern, patterns being
    horizontal: a profile model past the second threshold gets a structure
    update. Logs one row per feature. Unless `fixed`, each threshold then
    becomes the average of itself and its starting value times Q / P, Q / P
    taken relative to its typical value in the calibration (1 for the
    paper's thresholds), whatever the update type: traffic as ordinary as
    the calibration's leaves the thresholds where they started, and traffic
    that runs hotter raises them. Returns ({feature: update type},
    {feature: dissimilarity}).
    """
    S = ms.series(tab, P)
    types, d, ratio = {}, {}, {}
    n = int(tab.flight_id.nunique())
    for f in lm.FEATURES:
        m = ms.models[f]
        Q = cost_of(m, S[f])
        d[f] = abs(m["cost"] - Q) / m["cost"]
        ratio[f] = Q / m["cost"]
        t1, t2 = ms.thresholds[f]
        types[f] = update_type(d[f], t1, t2)
        if f != "horizontal" and types[f] == LEVELS[2]:
            types[f] = LEVELS[1]
        updates.append(dict(time=when, pattern_id=pat.id, configuration=cfg, model_version=ms.version,
                            feature=f, n_flights=n, P=m["cost"], Q=Q, dissimilarity=d[f], t1=t1, t2=t2,
                            update=types[f], action=""))
    if not fixed:
        for f in lm.FEATURES:
            t1, t2 = ms.thresholds[f]
            s1, s2, typical = ms.start[f]
            r = ratio[f] / typical            # 1 for traffic as ordinary as the calibration's
            ms.thresholds[f] = [(t1 + s1 * r) / 2, (t2 + s2 * r) / 2]
    return types, d


def refit(pat, ms, tab, P, types, grid, alpha):
    """Parameter and structure updates of one model set: fitted again from the flights given, in
    the replay its memory of past flights together with those waiting for it.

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
            m = lm.fit_model(mu, lm.to_matrix(tab, grid, f)[:, w], alpha, lm.piece_indices(old))
        m.update(pattern_id=pat.id, feature=f, unit=lm.UNITS[f], flight_ids=ids)
        m["statement"] = lm.describe(m, f)
        models[f] = m
    return models


# ---------------------------------------------------------------- the replay

def replay(airport, flights, args, trig, scores, updates, events, figures):
    """Base learning on the batch before the replay starts, then segment by segment.

    trig holds the start, the stop, the trigger times in between, the
    configuration known to be in force over each segment (trig["cfg"]) and
    the configuration every flight flew under (trig["cfg_at"]). A segment
    runs from one trigger to the next. Every flight of it joins the nearest
    pattern of its runway group and is scored on arrival, both under the
    segment's configuration, the one known while it flew. It then waits,
    under the configuration it flew under, for the next update of that
    configuration's model set. The two differ only for the flights between
    a change's beginning and the trigger that confirms it, and by then the
    change is known: a change confirmed at the end of this segment began no
    earlier than the start of it. At the end trigger every set with enough
    waiting flights is evaluated and updated, a configuration's first
    waiting flights become its model set, and the segment's flights that
    joined no pattern may form one. Returns (patterns, groups): the library
    at the end.
    """
    all_rows = flights.airport_flights(airport)
    start, times, stop = trig["start"], trig["times"], trig["stop"]
    patterns, groups = {}, {}
    pending = {}                        # runway group -> flights waiting to form a pattern of their own
    args.start, base_sets = {}, []      # the base library first, with the paper's thresholds ...
    base_library(airport, all_rows[all_rows.gate_time < start], trig["cfg_at"], flights, args, start,
                 scores, patterns, groups, base_sets)
    if args.calibrate_thresholds:       # ... then, if asked, every model set starts from thresholds calibrated on it
        args.start, rows = calibrate(base_sets, args, flights.grid, tuple(args.calibration_quantiles))
        args.calibration_rows += [dict(airport=airport, **r) for r in rows]
        for pat in patterns.values():
            for ms in pat.sets.values():
                ms.begin(args.start.get(pat.op))
        print(f"{airport}: thresholds calibrated on the base period (quantiles "
              f"{args.calibration_quantiles[0]:g} and {args.calibration_quantiles[1]:g} of ordinary traffic's "
              f"dissimilarity):\n" + "\n".join(f"  {r['operation']:9s} {r['feature']:10s} {r['t1']:7.2f} {r['t2']:7.2f}"
                                               f"   from {r['batches']} batches ({r['source']})" for r in rows),
              flush=True)
    del base_sets
    cuts = [start] + list(times) + [stop]
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        cfg = trig["cfg"][i]                      # known over [a, b); None when configurations are not used
        rows = all_rows[(all_rows.gate_time >= a) & (all_rows.gate_time < b)]
        tab, P, usable = flights.paths(rows)
        fid = rows.flight_id.to_numpy()
        flew = np.array([trig["cfg_at"](f) for f in fid], dtype=object)   # what each flew under: known at b
        n = len(rows)
        # 1. every flight joins the nearest pattern of its runway group
        pid_of = {}
        for (op, runway), idx in rows.groupby(["op", "runway"]).indices.items():
            cands = [patterns[p] for p in groups.get((airport, op, runway), [])]
            cands = [p for p in cands if p.sets]
            which = assign(P[idx], op, cands, [p.admission(cfg) for p in cands])
            pid_of.update({fid[j]: cands[c].id for j, c in zip(idx, which) if c >= 0})
        # 2. ... is scored on arrival by the model set of the configuration known while it flew, if the
        # library has one (before this trigger's updates: they draw on flights after it) ...
        for pid in sorted(set(pid_of.values())):
            pat = patterns[pid]
            ms = pat.sets.get(cfg)
            mine = np.flatnonzero([pid_of.get(f) == pid for f in fid])
            for k, mm in split_by(flew[mine]).items():
                m = mine[mm]
                if ms is not None:
                    scores.update(score_rows(pat, ms, k, rows_of(tab, fid[m]), P[m], True, b, flights.gate))
                else:                 # flown before its change was known, the one then known may have none
                    why = ("waiting for a model of its configuration" if k == cfg
                           else "no model for the configuration known in flight")
                    for j in m:
                        scores[fid[j]] = [blank_row(fid[j], airport, pat.op, pat.runway, flights.gate, k, why)]
                # 3. ... and waits, under the configuration it flew under, for that set's next update
                pat.absorb(k, rows_of(tab, fid[m]), P[m])
        # 4. the trigger that ends this segment
        done = set()
        if i < len(times):
            when, counts = b, dict(parameter=0, structure=0, new=0, first=0)
            # 4a. model sets with enough waiting flights: a first set, or the dissimilarity and its update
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
                        counts[level] += 1
                        if level == "new":               # not this pattern's flights: the set stays as it is,
                            for row in updates[-len(lm.FEATURES):]:      # and they try to form a pattern of their own
                                row["action"] = "new pattern: flights sent to form one of their own; this set kept"
                            to_pool(pending, (airport, pat.op, pat.runway), tab_b, P_b,
                                    np.full(n_b, k, dtype=object))
                            for f_id in tab_b.flight_id.unique():
                                scores[f_id] = [blank_row(f_id, airport, pat.op, pat.runway, flights.gate, k,
                                                          "waiting to form a new pattern")]
                            done.update(tab_b.flight_id.unique())
                            continue
                        if level == "structure":
                            action = "breakpoints found again, then bounds"
                            moved = [x for x in lm.FEATURES if types[x] == "structure"]
                            show = max(moved, key=lambda x: d[x])       # the feature that moved most, a profile if there is one
                        else:
                            action = "bounds fitted again"
                        tab_f, P_f = merge_flights(old.memory, (tab_b, P_b))   # what it knew, and the new flights
                        alpha = fitting_alpha(args.alpha, len(P_f), args.alpha_scaling)
                        models = refit(pat, old, tab_f, P_f, types, flights.grid, alpha)
                        for row in updates[-len(lm.FEATURES):]:
                            row["action"] = action
                    tab_f, P_f = (tab_b, P_b) if old is None else (tab_f, P_f)
                    ms = ModelSet(models, P_f, flights.grid, ct.STEP_NM, pat.op, when).begin(args.start.get(pat.op))
                    ms.memory = remember(tab_f, P_f, args.memory)
                    if old is not None:
                        ms.start, ms.thresholds, ms.version = old.start, old.thresholds, old.version + 1
                    pat.sets[k] = ms
                    scores.update(score_rows(pat, ms, k, tab_b, P_b, False, when, flights.gate))
                    done.update(tab_b.flight_id.unique())
                    if show is not None and len(figures) < args.plot:
                        figures.append((pid, before, ms, k, tab_b, P_b, show))
            # 4b. flights that joined no pattern wait, runway group by runway group, to form one of their own
            free = [j for j in range(n) if usable[j] and fid[j] not in pid_of and fid[j] not in done]
            for (op, runway), idx in rows.iloc[free].groupby(["op", "runway"]).indices.items():
                idx = np.array(free)[idx]
                to_pool(pending, (airport, op, runway), rows_of(tab, fid[idx]), P[idx], flew[idx])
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
        for j in range(n):
            if fid[j] not in scores:
                why = "short" if not usable[j] else "noise"
                scores[fid[j]] = [blank_row(fid[j], airport, rows.op.iloc[j], rows.runway.iloc[j],
                                            flights.gate, flew[j], why)]
        if i < len(times):
            info = trig["info"][i]
            began = info.get("began")
            events.append(dict(airport=airport, time=when,
                               time_utc=pd.Timestamp(when, unit="s").strftime("%Y-%m-%d %H:%M"),
                               change_began_utc=(pd.Timestamp(began, unit="s").strftime("%Y-%m-%d %H:%M")
                                                 if began is not None else ""),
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

    A trigger fires when its change is known (see configuration_events()),
    not when the change began: the replay acts only on what the traffic
    record held at the time. With --trigger events it also returns two
    records of runway configurations: `timeline`, by when each began, to
    label every flight with the configuration it flew under (a label a
    flight gets only once its change is known, at the trigger that ends its
    segment), and `known`, by when each was known, for the configuration a
    flight is judged under while it flies.
    """
    if args.trigger == "events":
        record = configuration_events(config, airport, args.window, args.share, args.min_ops, args.confirm)

        def label(state):
            return f"{'|'.join(state[0])} / {'|'.join(state[1])}"          # departure runways / arrival runways

        labels = [label(after) for _, _, _, after in record]
        timeline = None if not record else (np.array([int(b.timestamp()) for b, _, _, _ in record]), labels)
        known = None if not record else (np.array([int(k.timestamp()) for _, k, _, _ in record]), labels)
        ev = [(int(k.timestamp()), int(b.timestamp()), before, after) for b, k, before, after in record
              if before is not None and start < int(k.timestamp()) < stop]
        return dict(times=[k for k, _, _, _ in ev], kinds=["configuration"] * len(ev),
                    info=[dict(began=bg, depart_before="|".join(b[0]), depart_after="|".join(a[0]),
                               land_before="|".join(b[1]), land_after="|".join(a[1])) for _, bg, b, a in ev],
                    timeline=timeline, known=known)
    if args.trigger == "daily":
        first = pd.Timestamp(start, unit="s").ceil("D") + pd.Timedelta(hours=args.daily_utc_hour)
        ts = [int(t.timestamp()) for t in pd.date_range(first, pd.Timestamp(stop, unit="s"), freq="D")]
        ts = [t for t in ts if start < t < stop]
        return dict(times=ts, kinds=["daily"] * len(ts), info=[{}] * len(ts), timeline=None, known=None)
    return dict(times=[], kinds=[], info=[], timeline=None, known=None)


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
    if args.calibration_rows:
        pd.DataFrame(args.calibration_rows).to_csv(os.path.join(args.out, "calibration.csv"), index=False)
    ev = pd.DataFrame(events)
    if not len(ev):
        ev = pd.DataFrame(columns=["airport", "time", "time_utc", "kind"])
    ev.to_csv(os.path.join(args.out, "events.csv"), index=False)

    # the paper's Tables 1-3: anomalies per 1000 flights, by operation and feature. Anomalies are
    # occurrences, as the paper counts them (a flight can count several times in one feature); the
    # share of flights flagged is kept beside them
    scored = sc[sc.role == "pattern"]
    summ = []
    for (apt, op, period), g in scored.groupby(["airport", "op", "period"]):
        for f in lm.FEATURES:
            s = g[g.feature == f]
            if len(s):
                n_arr = int(s.on_arrival.sum())
                occ_arr = int(s.occurrences[s.on_arrival].sum())
                summ.append(dict(airport=apt, operation=op, period=period, feature=f, n_flights=len(s),
                                 n_anomalies=int(s.occurrences.sum()),
                                 per_1000=round(1000 * s.occurrences.sum() / len(s), 1),
                                 n_flights_flagged=int(s.anomalous.sum()),
                                 flagged_per_1000=round(1000 * s.anomalous.mean(), 1),
                                 n_on_arrival=n_arr, n_anomalies_on_arrival=occ_arr,
                                 per_1000_on_arrival=round(1000 * occ_arr / max(n_arr, 1), 1)))
    summary = pd.DataFrame(summ, columns=["airport", "operation", "period", "feature", "n_flights",
                                          "n_anomalies", "per_1000", "n_flights_flagged", "flagged_per_1000",
                                          "n_on_arrival", "n_anomalies_on_arrival", "per_1000_on_arrival"])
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
        per_set = up[up.feature == "horizontal"]           # one row per model set evaluated
        print(f"\nmodel sets evaluated at a trigger: {len(per_set)}; by what was done: "
              + ", ".join(f"{k} {v}" for k, v in per_set["action"].value_counts().items()))
        print("actions: " + "; ".join(f"{k} {v}" for k, v in up.action.value_counts().items()))
    if len(ev):
        print(f"\ntriggers: {len(ev)}; segment length in hours: median {ev.hours.median():.1f}, "
              f"shortest {ev.hours.min():.2f}, longest {ev.hours.max():.1f}")
    print("\nanomalies (occurrences, as the paper counts them) per 1000 flights, flights replayed after the "
          "base period, at their last scoring (models learned from the flights they judge, as the paper's "
          "tables do):")
    s = summary[summary.period == "incremental"]
    if len(s):
        print(s.pivot(index="feature", columns=["airport", "operation"], values="per_1000").to_string())
        print("\nflights flagged per 1000 (each flight once per feature), at their last scoring:")
        print(s.pivot(index="feature", columns=["airport", "operation"], values="flagged_per_1000").to_string())
        print("\non arrival (scored by models not learned from them), occurrences per 1000 flights scored on "
              "arrival:")
        print(s.pivot(index="feature", columns=["airport", "operation"], values="per_1000_on_arrival").to_string())
    else:
        print("  none: no flight was scored after the base period")
    print(f"\nwrote {args.out}/flight_scores.csv, events.csv, updates.csv, anomaly_summary.csv, library_final.json"
          + (", calibration.csv" if args.calibration_rows else "")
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
    ap.add_argument("--memory", type=int, default=MEMORY,
                    help="past flights a model set keeps, a random sample of those it was last fitted on, to refit "
                         "on together with the new ones at a parameter or structure update, so that it keeps what "
                         "it learned (default %(default)s; 0: refit on the new flights alone, forgetting the past)")
    ap.add_argument("--pending-triggers", type=int, default=30,
                    help="triggers a flight that joined no pattern waits to form one of its own before it "
                         "counts as noise (default %(default)s)")
    ap.add_argument("--alpha-scaling", action="store_true",
                    help="raise alpha for model sets learned from few flights, so that they leave flights outside "
                         "their bounds as the base library's do; the bounds then stay tight where a wayward flight "
                         "would otherwise widen them, but about 1 in N flights is flagged, N being the flights "
                         "learned from: 35-55 per 1000 against 4-11 on KDTW (see the note at the top of this script)")
    ap.add_argument("--fixed-thresholds", action="store_true",
                    help="keep the thresholds where they start instead of moving them with Q / P")
    ap.add_argument("--calibrate-thresholds", action="store_true",
                    help="start the thresholds from quantiles of ordinary traffic's dissimilarity in the base period "
                         "instead of the paper's 0.25 and 0.75 (see calibrate(); a base period of a month gives only "
                         "a few dozen batches, and too few keep the paper's values)")
    ap.add_argument("--calibration-quantiles", type=float, nargs=2, default=list(CALIB_QUANTILES),
                    metavar=("Q1", "Q2"),
                    help="quantiles of ordinary traffic's dissimilarity that become thresholds 1 and 2 "
                         "(default %(default)s: half of ordinary updates are structure updates, 1%% call for a new "
                         "pattern)")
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
    q1, q2 = args.calibration_quantiles
    if not 0.0 <= q1 < q2 <= 1.0:
        sys.exit("--calibration-quantiles must be two quantiles, the first below the second")
    args.calibration_rows = []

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
        trig["cfg"] = in_force(trig["known"], [start] + trig["times"])     # known while each segment is flown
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
