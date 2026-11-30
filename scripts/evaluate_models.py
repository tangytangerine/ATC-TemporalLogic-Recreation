#!/usr/bin/env python3
"""Cross-validate the anomaly models: how often is a NEW flight flagged?

learn_models.py learns a band from the flights of a pattern and reports
the flights outside it. That says nothing about the next flight to arrive.
This script measures it. For every pattern with at least MIN_FLIGHTS
flights it repeatedly learns from a subset of the flights and scores the
rest, and reports the share of held-out flights flagged, by feature and by
the number of flights the model was learned from.

Training sizes are fixed steps, then 90% of each pattern (at least 8 flights
held out; for wedges, slow to fit beyond a few hundred flights, 90% counts
only up to WEDGE_MAX). With the default alpha, the smallest that means
anything, the band is the tightest one containing every flight it was
learned from, so the numbers are the best case: any larger alpha rejects
more new flights.

The table in the header of learn_models.py comes from this script.

Usage:
    python scripts/evaluate_models.py                 # about 13 min on the archive
    python scripts/evaluate_models.py --alpha 0.0012
    python scripts/evaluate_models.py --min-flights 300   # only the big patterns
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import learn_models as lm  # noqa: E402

TRAIN_SIZES = (20, 50, 100, 200, 400, 800)   # flights learned from; then 90% of each pattern
HELD_OUT = 0.1                               # share of a pattern held out at the last size
MIN_HELD = 8                                 # ...but at least this many flights
WEDGE_MAX = 800                              # ...and wedge-shaped bands go no further than this
MIN_FLIGHTS = 40                             # a pattern needs this many to be split at all
SPLITS = 5                                   # random splits per pattern and training size
SEED = 23


def training_sizes(n: int) -> list:
    """[n_train, n_held] per size: the fixed steps that fit, then 90% of the pattern."""
    out = [(s, n - s) for s in TRAIN_SIZES if s <= n - MIN_HELD]
    held = max(MIN_HELD, int(round(HELD_OUT * n)))
    return out if out and out[-1] == (n - held, held) else out + [(n - held, held)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1e-4,
                    help="alpha for the models (default %(default)s, the loosest useful value)")
    ap.add_argument("--splits", type=int, default=SPLITS, help="random splits per pattern and size")
    ap.add_argument("--min-flights", type=int, default=MIN_FLIGHTS,
                    help="smallest pattern to include (default %(default)s)")
    ap.add_argument("--clusters", default=lm.CLUSTERS)
    ap.add_argument("--traj", default=lm.TRAJ)
    args = ap.parse_args()

    paths = pd.read_parquet(os.path.join(args.clusters, "paths_resampled.parquet"))
    fc = pd.read_csv(os.path.join(args.clusters, "flights_clusters.csv"))
    fc = fc[fc.cluster >= 0].sort_values("flight_id")
    flights = pd.read_parquet(os.path.join(args.traj, "flights.parquet"),
                              columns=["flight_id", "t", "alt_m", "spd_mps", "op"])
    tab = lm.feature_table(paths, lm.Fixes(flights[flights.flight_id.isin(paths.flight_id.unique())]))
    pos = tab.groupby("flight_id", sort=False).indices     # where a flight's rows are
    step = float(np.median(np.diff(np.sort(paths.u_nm.unique()))))
    grid = np.arange(0.0, paths.u_nm.max() + step / 2, step)
    rng = np.random.default_rng(SEED)

    rows, started = [], time.time()
    for pid, grp in fc.groupby("pattern_id"):
        n = len(grp)
        if n < args.min_flights:
            continue
        # every flight's series as a matrix, built once; a split then just picks rows
        t = tab.iloc[np.concatenate([pos[f] for f in grp.flight_id])]
        X, Y = lm.to_matrix(t, grid, "x_nm"), lm.to_matrix(t, grid, "y_nm")
        scalars = {f: lm.to_matrix(t, grid, f) for f in lm.FEATURES[1:]}
        for n_tr, n_held in training_sizes(n):
            for _ in range(args.splits):
                pick = rng.permutation(n)
                tr, te = np.sort(pick[:n_tr]), np.sort(pick[n_tr:])
                X_tr, Y_tr, X_te, Y_te = X[tr], Y[tr], X[te], Y[te]
                need = max(3, math.ceil(lm.MIN_COVER * n_tr))
                where = lm.domain(X_tr, need)
                px, py = lm.nanmean(X_tr[:, where]), lm.nanmean(Y_tr[:, where])
                pieces = lm.piecewise(grid[where], np.c_[px, py])
                lat_tr = lm.cross_track(X_tr[:, where], Y_tr[:, where], px, py, pieces)
                lat_te = lm.cross_track(X_te[:, where], Y_te[:, where], px, py, pieces)
                last = n_tr not in TRAIN_SIZES
                for wedges in (False, True):
                    if wedges and n_tr > WEDGE_MAX:
                        continue
                    models = [("horizontal",
                               lm.fit_model(grid[where], lat_tr, args.alpha, pieces, wedges), grid[where], lat_te)]
                    for f, S in scalars.items():
                        w = lm.domain(S[tr], need)
                        models.append((f, lm.fit_model(grid[w], S[tr][:, w], args.alpha, taper=wedges),
                                       grid[w], S[te][:, w]))
                    for f, m, uu, held_out in models:
                        flagged = sum(lm.score(m, uu, s)[0] < -lm.TOL for s in held_out)
                        rows.append(dict(pid=pid, feature=f, n_train=n_tr, last=last, wedges=wedges,
                                         flagged=flagged, n=len(held_out)))
    if not rows:
        sys.exit(f"no pattern has {args.min_flights} flights; lower --min-flights")

    r = pd.DataFrame(rows)
    print(f"{args.splits} random splits per pattern and size, alpha {args.alpha}, "
          f"{r.pid.nunique()} patterns with {args.min_flights}+ flights (median "
          f"{int(fc.groupby('pattern_id').size()[lambda s: s >= args.min_flights].median())} flights), "
          f"{time.time() - started:.0f} s")
    r["size"] = [f"{n}" if not last else "90%" for n, last in zip(r.n_train, r["last"])]
    order = [f"{s}" for s in TRAIN_SIZES if f"{s}" in set(r["size"])] + ["90%"]
    g = r.groupby(["wedges", "feature", "size"]).agg(flagged=("flagged", "sum"), n=("n", "sum")).reset_index()
    g["pct"] = 100 * g.flagged / g.n
    for wedges in (False, True):
        print(f"\n{'wedge-shaped bands (--wedges)' if wedges else 'constant-width bands (default)'}: "
              "held-out flights flagged, %, by flights learned from")
        print("  feature      " + "".join(f"{s:>7s}" for s in order))
        for f in lm.FEATURES:
            s = g[(g.wedges == wedges) & (g.feature == f)].set_index("size")
            print(f"  {f:10s}   " + "".join(f"{s.pct[x]:>7.1f}" if x in s.index else f"{'':>7}" for x in order))
    c = r[~r.wedges].groupby("size").agg(patterns=("pid", "nunique"), scored=("n", "sum"))
    print("  patterns     " + "".join(f"{int(c.patterns.get(x, 0)):>7d}" for x in order))
    print("  flights scored" + "".join(f"{c.scored.get(x, 0) / 1000:>6.0f}k" for x in order))


if __name__ == "__main__":
    main()
