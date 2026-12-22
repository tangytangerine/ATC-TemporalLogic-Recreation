#!/usr/bin/env python3
"""Compare the band shapes of learn_models.py on one pattern: constant offsets,
wedges (linear on each piece, free to jump at a breakpoint) and continuous
piecewise-linear offsets.

Everything is learned from the existing clustering stage (no extraction,
runway assignment or clustering is redone). For the pattern it reports:

  in-sample   per feature and band type: pieces, mean band width
              (tightness / domain length), Eq. (3) cost, flights flagged,
              anomaly occurrences, the largest jump of a bound at a
              breakpoint, and the fit time
  held-out    random splits: learn on n_train flights, score the rest, and
              report the share of held-out flights flagged per feature and
              in any feature. Within a split every band type uses the same
              centroid and the same breakpoints, so only the band shape
              differs
  figures     <out>/bands_<pattern>.png: the five features against u, with
              the three bands on the same flights; <out>/heldout_<pattern>.png:
              held-out flags by training size; and learn_models.plot_pattern's
              figure for the continuous models

Usage:
    python scripts/compare_bands.py                              # KDTW-ARR-03R-P5
    python scripts/compare_bands.py --pattern KDTW-DEP-22L-P5 --splits 10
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

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data", "rerun"))
COLORS = {"continuous": "#257de0", "wedge": "#f47230", "constant": "#00b894"}   # categorical slots 1-3
ORDER = ("continuous", "wedge", "constant")
TRAIN_SIZES = (50, 100, 200, 300)


def load(pid, data):
    fc = pd.read_csv(os.path.join(data, "clusters", "flights_clusters.csv"))
    ids = fc[fc.pattern_id == pid].flight_id
    if not len(ids):
        sys.exit(f"no pattern {pid} in {data}/clusters")
    paths = pd.read_parquet(os.path.join(data, "clusters", "paths_resampled.parquet"))
    paths = paths[paths.flight_id.isin(ids)]
    fl = pd.read_parquet(os.path.join(data, "trajs", "flights.parquet"),
                         columns=["flight_id", "t", "alt_m", "spd_mps", "op"])
    tab = lm.feature_table(paths, lm.Fixes(fl[fl.flight_id.isin(ids)]))
    step = float(np.median(np.diff(np.sort(paths.u_nm.unique()))))
    grid = np.arange(0.0, paths.u_nm.max() + step / 2, step)
    return tab, grid


def max_jump(model):
    """Largest jump of either bound where one piece ends and the next begins (its own line
    extrapolated to the breakpoint against the next piece's value there)."""
    u, out = np.asarray(model["u"]), 0.0
    idx = lm.piece_indices(model)
    for b in idx[1:-1]:
        for w in (np.asarray(model["w_up"]), np.asarray(model["w_lo"])):
            if b >= 2:
                left = w[b - 1] + (w[b - 1] - w[b - 2]) / (u[b - 1] - u[b - 2]) * (u[b] - u[b - 1])
                out = max(out, abs(left - w[b]))
    return out


def series(tab, grid):
    """The matrices learn_models works on: positions and the four profile features."""
    X, Y = lm.to_matrix(tab, grid, "x_nm"), lm.to_matrix(tab, grid, "y_nm")
    return X, Y, {f: lm.to_matrix(tab, grid, f) for f in lm.FEATURES[1:]}


def split_models(X, Y, scal, grid, tr, alpha):
    """Per band type, the five models learned from flights tr, sharing centroid and breakpoints,
    and the held-out series to score: {kind: [(feature, model, u, S_heldout)]} for the rest."""
    n = len(X)
    te = np.setdiff1d(np.arange(n), tr)
    need = max(3, math.ceil(lm.MIN_COVER * len(tr)))
    where = lm.domain(X[tr], need)
    px, py = lm.nanmean(X[tr][:, where]), lm.nanmean(Y[tr][:, where])
    pieces = lm.piecewise(grid[where], np.c_[px, py])
    lat = lm.cross_track(X[:, where], Y[:, where], px, py, pieces)
    prof = {}
    for f, S in scal.items():
        w = lm.domain(S[tr], need)
        prof[f] = (w, lm.piecewise(grid[w], lm.nanmean(S[tr][:, w])[:, None]))
    out = {}
    for kind in ORDER:
        ms = [("horizontal", lm.fit_model(grid[where], lat[tr], alpha, pieces, bands=kind), grid[where], lat[te])]
        for f, S in scal.items():
            w, pc = prof[f]
            ms.append((f, lm.fit_model(grid[w], S[tr][:, w], alpha, pc, bands=kind), grid[w], S[te][:, w]))
        out[kind] = ms
    return out


def plot_bands(pid, tab, models, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    ids = models["continuous"]["altitude"]["flight_ids"]
    by = {fid: g.sort_values("u_nm") for fid, g in tab.groupby("flight_id")}
    # the horizontal feature against u: each flight's lateral offset, as the model saw it
    lat = {}
    m = models["continuous"]["horizontal"]
    X, Y = lm.to_matrix(tab, np.asarray(m["u"]), "x_nm"), lm.to_matrix(tab, np.asarray(m["u"]), "y_nm")
    px, py = np.asarray(m["path"]["x"]), np.asarray(m["path"]["y"])
    L = lm.cross_track(X, Y, px, py, lm.piece_indices(m))
    order = sorted(tab.flight_id.unique())
    for i, fid in enumerate(order):
        lat[fid] = L[i]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
    for ax, f in zip(axes.flat, lm.FEATURES):
        mc = models["continuous"][f]
        u = np.asarray(mc["u"])
        c = np.asarray(mc["center"])
        segs = []
        for fid in ids:
            if f == "horizontal":
                v = lat[fid]
                segs += lm.runs(u, v)
            else:
                segs += lm.runs(by[fid]["u_nm"].to_numpy(), by[fid][f].to_numpy())
        ax.add_collection(LineCollection(segs, colors="0.72", linewidths=0.6, alpha=0.35))
        ax.plot(u, c, color="0.25", lw=1.2, label="centroid")
        for kind in ORDER[::-1]:
            mm = models[kind][f]
            up, lo = np.asarray(mm["w_up"]), np.asarray(mm["w_lo"])
            lw = 2.0
            ax.plot(u, c + up, color=COLORS[kind], lw=lw, label=f"{kind} offsets")
            ax.plot(u, c - lo, color=COLORS[kind], lw=lw)
        for p in mc["pieces"][1:-1]:
            ax.axvline(p, color="0.5", lw=0.6, ls=":")
        ax.autoscale_view()
        unit = lm.UNITS[f]
        ax.set_title(f"{'lateral offset' if f == 'horizontal' else f} ({unit})", fontsize=11)
        ax.set_xlabel("path distance from the runway end u (nm)")
        ax.grid(alpha=0.15)
        ax.invert_xaxis()                        # an arrival flies toward u = 0
    axes.flat[0].legend(fontsize=9, loc="upper right")
    ax = axes.flat[5]
    ax.axis("off")
    rows = []
    for f in lm.FEATURES:
        rows.append(f"{f:10s}" + "".join(f"{models[k][f]['tightness'] / (models[k][f]['u'][-1] - models[k][f]['u'][0]):>12.3g}"
                                         for k in ORDER))
    ax.text(0.0, 1.0, "mean band width (feature units)\n" + f"{'':10s}" + "".join(f"{k:>12s}" for k in ORDER)
            + "\n" + "\n".join(rows) + "\n\ndotted lines: breakpoints\ngrey: the pattern's flights",
            va="top", family="monospace", fontsize=11)
    fig.suptitle(f"{pid}: bands of the three offset shapes, learned from all "
                 f"{len(ids)} flights (alpha = {models['continuous']['altitude']['alpha']})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_heldout(pid, g, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sizes = sorted(g.n_train.unique())
    for ax, (col, title) in zip(axes, (("any_pct", "held-out flights flagged in any feature (%)"),
                                       ("mean_feature_pct", "held-out flights flagged, mean over features (%)"))):
        for kind in ORDER:
            s = g[g.bands == kind].set_index("n_train").reindex(sizes)
            ax.plot(sizes, s[col], color=COLORS[kind], lw=2, marker="o", ms=8, label=kind)
            ax.fill_between(sizes, s[col + "_lo"], s[col + "_hi"], color=COLORS[kind], alpha=0.12, lw=0)
            ax.annotate(kind, (sizes[-1], s[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color="0.15")
        ax.set_xlabel("flights learned from")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(sizes)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=9)
    fig.suptitle(f"{pid}: new flights outside the band, by band shape (bands: 95% interval over splits)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="KDTW-ARR-03R-P5")
    ap.add_argument("--alpha", type=float, default=lm.ALPHA)
    ap.add_argument("--splits", type=int, default=20, help="random splits per training size")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=os.path.join(DATA, "models_bands"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tab, grid = load(args.pattern, args.data)
    n = tab.flight_id.nunique()
    print(f"{args.pattern}: {n} flights, alpha {args.alpha}")

    # in-sample: every flight
    models, rows = {}, []
    for kind in ORDER:
        t0 = time.perf_counter()
        models[kind] = lm.pattern_models(args.pattern, tab, grid, args.alpha, bands=kind)
        dt = time.perf_counter() - t0
        for f in lm.FEATURES:
            m = models[kind][f]
            span = m["u"][-1] - m["u"][0]
            rows.append(dict(feature=f, bands=kind, pieces=len(m["pieces"]) - 1,
                             mean_width=m["tightness"] / span, cost=m["cost"], eps=m["eps"],
                             flagged=int(sum(m["anomalous"])), occurrences=int(sum(m["occurrences"])),
                             max_jump=max_jump(m), fit_s=dt))
    ins = pd.DataFrame(rows)
    ref = ins[ins.bands == "constant"].set_index("feature")
    ins["width_vs_constant"] = ins.mean_width / ins.feature.map(ref.mean_width)
    ins["cost_vs_constant"] = ins.cost / ins.feature.map(ref.cost)
    ins.to_csv(os.path.join(args.out, f"insample_{args.pattern}.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\nin-sample (all flights):")
    print(ins.drop(columns=["fit_s", "eps"]).round(3).to_string(index=False))
    print("fit time for the five models: " + ", ".join(
        f"{k} {ins[ins.bands == k].fit_s.iloc[0]:.2f} s" for k in ORDER) + f"; eps max {ins.eps.max()}")
    for kind in ORDER:
        print(f"\n{kind}:")
        for f in lm.FEATURES:
            print(f"  {f:10s} {models[kind][f]['statement']}")

    # held-out: random splits
    X, Y, scal = series(tab, grid)
    rng = np.random.default_rng(7)
    rec = []
    sizes = [s for s in TRAIN_SIZES if s <= n - 50]
    for n_tr in sizes:
        for sp in range(args.splits):
            tr = np.sort(rng.choice(n, n_tr, replace=False))
            for kind, ms in split_models(X, Y, scal, grid, tr, args.alpha).items():
                flags = np.zeros((len(lm.FEATURES), n - n_tr), bool)
                for fi, (f, m, uu, held) in enumerate(ms):
                    flags[fi] = [lm.score(m, uu, s)[0] < -lm.TOL for s in held]
                rec.append(dict(n_train=n_tr, split=sp, bands=kind, n_held=n - n_tr,
                                any_pct=100 * flags.any(0).mean(), mean_feature_pct=100 * flags.mean(),
                                **{f"{f}_pct": 100 * flags[i].mean() for i, f in enumerate(lm.FEATURES)}))
    r = pd.DataFrame(rec)
    r.to_csv(os.path.join(args.out, f"heldout_splits_{args.pattern}.csv"), index=False)
    cols = ["any_pct", "mean_feature_pct"] + [f"{f}_pct" for f in lm.FEATURES]
    g = r.groupby(["n_train", "bands"])[cols].mean().reset_index()
    for c in ("any_pct", "mean_feature_pct"):
        q = r.groupby(["n_train", "bands"])[c].quantile([0.025, 0.975]).unstack()
        g = g.merge(q.rename(columns={0.025: c + "_lo", 0.975: c + "_hi"}).reset_index(), on=["n_train", "bands"])
    # paired comparison: continuous minus constant in the same split
    w = r.pivot_table(index=["n_train", "split"], columns="bands", values="any_pct")
    diff = (w["continuous"] - w["constant"]).groupby("n_train").agg(["mean", lambda s: (s > 0).mean()])
    diff.columns = ["continuous_minus_constant_any_pct", "share_of_splits_continuous_higher"]
    g.to_csv(os.path.join(args.out, f"heldout_{args.pattern}.csv"), index=False)
    print(f"\nheld-out flights flagged, % ({args.splits} random splits per size, same breakpoints for every band type):")
    print(g[["n_train", "bands"] + cols].round(2).to_string(index=False))
    print("\npaired, per split (any feature):")
    print(diff.round(3).to_string())

    plot_bands(args.pattern, tab, models, os.path.join(args.out, f"bands_{args.pattern}.png"))
    plot_heldout(args.pattern, g, os.path.join(args.out, f"heldout_{args.pattern}.png"))
    lm.plot_pattern(args.pattern, tab, models["continuous"], os.path.join(args.out, f"{args.pattern}_continuous.png"))
    print(f"\nwrote {args.out}: insample_, heldout_ tables and bands_, heldout_, _continuous figures")


if __name__ == "__main__":
    main()
