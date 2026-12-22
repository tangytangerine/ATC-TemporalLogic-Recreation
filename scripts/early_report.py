#!/usr/bin/env python3
"""Extra figures and tables for an early_detection.py run, and a comparison with
an earlier run (another band model on the same flights).

Run `early_detection.py --analyze TEST --val VAL` first for the standard tables;
this adds, in TEST/report/:

  tables/   by_operation, early_at_fixed_fa, alarms_departures, lead_time,
            per_feature_by_operation, first_feature, by_airport, by_pattern,
            real_time_frame, band_models and label_agreement (with
            --old/--ablation), previous_vs_new_by_feature (with --old), cases
  figures/  one PNG per question

Departures and arrivals are kept apart: only a departure's real-time position 
equals the base method's. "At a matched false-alarm rate" means the threshold 
is the smallest at which at most that share of the evaluated month's normal 
flights ever alarms: a comparison between predictors, not an operating point. 
Operating points use thresholds from the validation fold.

Usage:
  python scripts/early_report.py --test data/rerun/early_continuous/test \\
      --val data/rerun/early_continuous/val_p4 \\
      --old data/rerun/early/test --ablation data/rerun/early_continuous/test_constant3 \\
      --daily data/rerun/early_continuous/test/report/tables/daily_offset.csv
"""
import argparse
import json
import multiprocessing
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cluster_trajectories as ct    # noqa: E402
import early_analysis as ea          # noqa: E402
import early_detection as ed         # noqa: E402
import learn_models as lm            # noqa: E402

FEATURES = lm.FEATURES
BLUE, ORANGE, GREEN, GREY, INK = "#257de0", "#f47230", "#00b894", "#8a8f98", "#30343b"
METHODS = {"closed loop": "P_any", "stateless": "Pstateless_any", "open loop": "Prw_any",
           "dead reckoning 1.5 nm": "dr3_score", "dead reckoning 3 nm": "dr6_score",
           "dead reckoning 6 nm": "dr12_score"}
SHOWN = {"closed loop": (BLUE, "-"), "dead reckoning 1.5 nm": (ORANGE, "-"), "stateless": (GREEN, "-")}
OPS = ("departure", "arrival")
B = 200
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.18,
                     "axes.edgecolor": "#9aa0a8", "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "font.size": 10, "axes.titlesize": 11, "legend.frameon": False})


def fa_threshold(score_max_normal, target):
    """Smallest threshold at which at most `target` of the normal flights alarm (inf if none)."""
    v = np.sort(np.asarray(score_max_normal, float))
    v = np.where(np.isfinite(v), v, -np.inf)
    cand = np.unique(v[np.isfinite(v)])
    share = 1 - np.searchsorted(v, cand, side="left") / len(v)
    ok = cand[share <= target]
    if len(ok):
        return float(ok[0])
    return float(np.nextafter(cand[-1], np.inf)) if len(cand) else np.inf


def flight_scores(D, F, col):
    """Per flight with decisions: highest score, highest before the first excursion."""
    pre = D[D.t_viol_any.isna() | (D.tau < D.t_viol_any)]
    out = F[F.n_decisions > 0].set_index("flight_id")[["op", "airport", "pattern_id", "label_any", "t_viol_any"]].copy()
    out["max"] = D.groupby("flight_id")[col].max()
    out["pre_max"] = pre.groupby("flight_id")[col].max()
    return out


_BOOT = {}


def _boot_part(job):
    seed, b = job
    rng, ys, cs, edge, n = np.random.default_rng(seed), _BOOT["ys"], _BOOT["cs"], _BOOT["edge"], _BOOT["n"]
    vals = []
    for _ in range(b):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[cs].astype(float)
        p, q = np.add.reduceat(w * ys, edge), np.add.reduceat(w * (1 - ys), edge)
        vals.append((p * (np.cumsum(q) - q / 2)).sum() / (p.sum() * q.sum()))
    return vals


def boot_auc(y, s, flights, rng, b=B):
    """95% bootstrap interval over flights of the AUROC, from per-flight sorted ranks."""
    codes, _ = pd.factorize(flights)
    order = np.argsort(s, kind="stable")
    ys, ss, cs = y[order].astype(float), s[order], codes[order]
    edge = np.flatnonzero(np.r_[True, np.diff(ss) > 0])            # groups of tied scores
    _BOOT.update(ys=ys, cs=cs, edge=edge, n=codes.max() + 1)
    k = 4
    jobs = [(int(rng.integers(2 ** 31)), b // k) for _ in range(k)]
    with ProcessPoolExecutor(k, mp_context=multiprocessing.get_context("fork")) as ex:
        vals = np.concatenate(list(ex.map(_boot_part, jobs)))
    return np.percentile(vals, [2.5, 97.5])


def safe_auc(y, s):
    y = np.asarray(y, bool)
    return roc_auc_score(y, s) if y.any() and not y.all() else np.nan


def with_recalibration(D, Dv):
    m = ea.fit_recalibration(Dv, "P_any")
    D["P_cal"], Dv["P_cal"] = ea.apply_recalibration(D, "P_any", m), ea.apply_recalibration(Dv, "P_any", m)


# ------------------------------------------------------------------------------- tables

def by_operation(D, Dv, rng, methods):
    rows = []
    for op in OPS:
        R = D[(D.op == op) & (D.react_any == 0)]
        Rv = Dv[(Dv.op == op) & (Dv.react_any == 0)]
        y = R.label_any.to_numpy(float)
        clim = np.mean((Rv.label_any.mean() - y) ** 2)
        clim_own = np.mean((y.mean() - y) ** 2)
        for name, col in methods.items():
            if col not in R or R[col].isna().all():
                continue
            s = R[col].to_numpy(float)
            lo, hi = boot_auc(y > 0, s, R.flight_id.to_numpy(), rng)
            r = dict(op=op, method=name, instants=len(R), rate=y.mean(), AUROC=roc_auc_score(y, s), AUROC_lo=lo,
                     AUROC_hi=hi, AP=average_precision_score(y, s))
            if col.startswith("P"):
                b = np.mean((s - y) ** 2)
                r.update(Brier=b, BSS=1 - b / clim_own, BSS_vs_validation_rate=1 - b / clim, mean_P=s.mean())
            rows.append(r)
    return pd.DataFrame(rows)


def early_at_fixed_fa(D, F, methods, rng, targets=(0.02, 0.05, 0.10), op="departure"):
    rows = []
    for name, col in methods.items():
        if col not in D or D[col].isna().all():
            continue
        T = flight_scores(D, F, col)
        T = T[T.op == op]
        pos = T.label_any.astype(bool)
        neg, pre = T["max"][~pos].to_numpy(float), T.pre_max[pos].fillna(-np.inf).to_numpy(float)
        r = dict(method=name)
        for t in targets:
            r[f"early_at_{t:g}"] = float((pre >= fa_threshold(neg, t)).mean())
            bs = [(rng.choice(pre, len(pre)) >= fa_threshold(rng.choice(neg, len(neg)), t)).mean() for _ in range(B)]
            r[f"lo_{t:g}"], r[f"hi_{t:g}"] = np.percentile(bs, [2.5, 97.5])
        rows.append(r)
    return pd.DataFrame(rows)


def alarm_table(D, F, Dv, Fv, methods, rng, op="departure"):
    """Operating points of one operation, thresholds for 5% false alarms on validation."""
    d, f = D[D.op == op], F[F.op == op]
    dv, fv = Dv[Dv.op == op], Fv[Fv.op == op]
    rows, Ts = [], {}
    for name, col in methods.items():
        if col not in dv or dv[col].isna().all() or d[col].isna().all():
            continue
        th = fa_threshold(flight_scores(dv, fv, col).query("label_any == False")["max"], 0.05)
        s, T = ea.alarms(d, f, col, th, rng)
        rows.append(dict(method=name, threshold="5% false alarms on validation", **s))
        Ts[name] = T
    s, _ = ea.alarms(d, f, "react_any", 0.5, rng)
    rows.append(dict(method="reactive (base method online)", threshold="fixed", **s))
    return pd.DataFrame(rows), Ts


def per_feature(D):
    rows = []
    for op in OPS:
        for f in FEATURES:
            g = D[(D.op == op) & ~D[f"react_{f}"].astype(bool)]
            y, p = g[f"label_{f}"].to_numpy(bool), g[f"P_{f}"].to_numpy(float)
            rows.append(dict(op=op, feature=f, instants=len(g), rate=y.mean(), mean_P=p.mean(), AUROC=safe_auc(y, p),
                             AP=average_precision_score(y, p) if y.any() else np.nan))
    return pd.DataFrame(rows)


def first_feature(F):
    """Which feature leaves its band first, among anomalous flights."""
    A = F[(F.n_decisions > 0) & F.label_any.astype(bool)].copy()
    T = A[[f"t_viol_{f}" for f in FEATURES]].to_numpy(float)
    A["first"] = np.array(FEATURES)[np.argmin(np.where(np.isfinite(T), T, np.inf), 1)]
    return (A.groupby(["op", "first"]).size().unstack(fill_value=0).reindex(columns=FEATURES, fill_value=0))


def by_group(D, F, key):
    """Per airport and operation, or per pattern: flights, anomalies, AUROC, early share at the
    operation-wide threshold for 5% false alarms (departures only)."""
    dep = flight_scores(D, F, "P_any").query("op == 'departure'")
    th = fa_threshold(dep["max"][~dep.label_any.astype(bool)], 0.05)
    keys = ["op", key]
    G = F[F.n_decisions > 0]
    R = D[D.react_any == 0].merge(F[["flight_id", "airport"]], on="flight_id")
    out = G.groupby(keys).agg(flights=("label_any", "size"), anomalous=("label_any", "sum"),
                              share=("label_any", "mean")).reset_index()
    out["AUROC"] = [safe_auc(g.label_any, g.P_any) if len(g) else np.nan
                    for g in (R[(R.op == o) & (R[key] == k)] for o, k in zip(out.op, out[key]))]
    d = dep.assign(early=dep.pre_max.fillna(-1) >= th, alarm=dep["max"] >= th)
    pos = d[d.label_any.astype(bool)].groupby(key).early.mean()
    neg = d[~d.label_any.astype(bool)].groupby(key).alarm.mean()
    isdep = out.op == "departure"
    out["early_share_at_5pct_FA"] = out[key].map(pos).where(isdep)
    out["false_alarm_share"] = out[key].map(neg).where(isdep)
    return out.sort_values(["op", "anomalous"], ascending=[False, False]), th


def frame_error(D, F):
    """Arrivals: how often the real-time frame reports an exit that the whole flight does not have."""
    last = D.sort_values("tau").groupby("flight_id").tail(1).set_index("flight_id")
    rows = []
    for op in OPS:
        d = D[D.op == op]
        any_flag = d.groupby("flight_id").react_any.max() > 0
        lab = d.groupby("flight_id").label_any.first().astype(bool)
        n = ~lab
        rows.append(dict(op=op, normal_flights=int(n.sum()), flagged_at_some_report=float(any_flag[n].mean()),
                         flagged_at_last_report=float((last.react_any[n[n].index] > 0).mean()),
                         anomalous_flights=int(lab.sum()), anomalous_flagged=float(any_flag[lab].mean())))
    return pd.DataFrame(rows)


def run_summary(d, D, F, rng):
    """One row per operation: what is compared between band models."""
    lib = json.load(open(os.path.join(d, "library_train.json")))
    rows = []
    fa = early_at_fixed_fa(D, F, {"closed loop": "P_any"}, rng).iloc[0]
    for op in OPS:
        f = F[(F.op == op) & (F.n_decisions > 0)]
        R = D[(D.op == op) & (D.react_any == 0)]
        y, p = R.label_any.to_numpy(float), R.P_any.to_numpy(float)
        lo, hi = boot_auc(y > 0, p, R.flight_id.to_numpy(), rng)
        r = dict(op=op, flights=len(f), anomalous=int(f.label_any.sum()), share=f.label_any.mean(),
                 AUROC=roc_auc_score(y, p), AUROC_lo=lo, AUROC_hi=hi, rate=y.mean(), AP=average_precision_score(y, p),
                 mean_P=p.mean(), BSS=1 - np.mean((p - y) ** 2) / np.mean((y - y.mean()) ** 2))
        if op == "departure":
            r.update({k: fa[k] for k in fa.index if k != "method"})
        rows.append(r)
    return rows, lib


# ------------------------------------------------------------------------------- figures

NOTE = ""


def save(fig, d, name):
    if NOTE:
        fig.text(0.01, -0.03, NOTE, fontsize=8.5, color="#5b626c", ha="left", va="top")
    fig.savefig(os.path.join(d, name), dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_early_vs_fa(D, F, d):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for name, (c, ls) in SHOWN.items():
        T = flight_scores(D, F, METHODS[name]).query("op == 'departure'")
        pos = T.label_any.astype(bool)
        neg, pre = T["max"][~pos], T.pre_max[pos].fillna(-np.inf).to_numpy()
        xs = np.r_[np.linspace(0, 0.02, 9), np.linspace(0.025, 0.3, 56)]
        ys = [100 * (pre >= fa_threshold(neg, x)).mean() for x in xs]
        ax.plot(100 * xs, ys, color=c, ls=ls, lw=2, label=name)
        ax.annotate(name, (100 * xs[-1], ys[-1]), xytext=(6, -3), textcoords="offset points", fontsize=9)
    ax.axhline(0, color=GREY, lw=1.5)
    ax.annotate("reactive (base method online): never early", (30, 0), xytext=(-4, 5), textcoords="offset points",
                fontsize=9, ha="right")
    ax.axvline(5, color=GREY, lw=0.8, ls=":")
    ax.set(xlim=(0, 30), ylim=(-2, 100), xlabel="normal departures that ever raise an alarm (%)",
           ylabel="anomalous departures warned before leaving (%)")
    ax.set_title("Departures: early warnings against false alarms", loc="left")
    save(fig, d, "early_vs_false_alarm_departures.png")


def fig_lead(Ts, F, d):
    xs = np.arange(0, 301, 5)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    rows = []
    for name, (c, ls) in SHOWN.items():
        if name not in Ts:
            continue
        T = Ts[name]
        pos = T[T.label_any.astype(bool)]
        lead = pos.lead_s.fillna(-np.inf).to_numpy()
        ys = np.array([100 * ((lead > 0) & (lead >= x)).mean() for x in xs])
        fa = 100 * T.alarm[~T.label_any.astype(bool)].mean()
        ax.plot(xs, ys, color=c, ls=ls, lw=2, label=f"{name} ({fa:.1f}% false alarms)")
        rows += [dict(method=name, lead_at_least_s=int(x), share=y / 100) for x, y in zip(xs, ys) if x % 30 == 0]
    ax.set(xlim=(0, 300), ylim=(0, None), xlabel="warning time before the first excursion, at least (s)",
           ylabel="anomalous departures (%)")
    ax.set_title("Departures: how far ahead the warning comes\n(thresholds set for 5% false alarms on validation)", loc="left")
    ax.legend(fontsize=9)
    save(fig, d, "lead_time_departures.png")
    return pd.DataFrame(rows)


def fig_reliability(D, d):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    for ax, op in zip(axes, OPS):
        R = D[(D.op == op) & (D.react_any == 0)]
        y = R.label_any.to_numpy(float)
        for col, lab, c, mk in (("P_any", "raw", BLUE, "o"), ("P_cal", "recalibrated", ORANGE, "s")):
            if col not in R:
                continue
            p = R[col].to_numpy(float)
            k = np.clip((p * 10).astype(int), 0, 9)
            n = np.bincount(k, minlength=10)
            ok = n >= 100
            mp, my = np.bincount(k, p, 10)[ok] / n[ok], np.bincount(k, y, 10)[ok] / n[ok]
            ax.plot(mp, my, color=c, marker=mk, ms=7, lw=2, label=lab, mec="white")
        ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
        ax.annotate("perfect", (0.8, 0.8), xytext=(-8, 8), textcoords="offset points", fontsize=8.5, rotation=40, ha="center")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="predicted probability of leaving", title=f"{op}s (observed rate {100 * y.mean():.1f}%)")
    axes[0].set_ylabel("share that did leave")
    axes[0].legend(loc="upper left")
    fig.suptitle("Calibration: predicted against observed (bins of 100+ reports)", x=0.07, ha="left")
    fig.tight_layout()
    save(fig, d, "reliability_by_operation.png")


def fig_remaining(D, d):
    bins = [0, 5, 10, 15, 20, 30]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    rows = []
    for ax, op in zip(axes, OPS):
        R = D[(D.op == op) & (D.react_any == 0)]
        b = pd.cut(R.remaining_nm, bins, include_lowest=True, labels=[f"{a}–{z}" for a, z in zip(bins, bins[1:])])
        for name, (c, ls) in SHOWN.items():
            col = METHODS[name]
            v = [safe_auc(g.label_any, g[col]) for _, g in R.groupby(b, observed=False)]
            ax.plot(range(len(v)), v, color=c, lw=2, marker="o", ms=7, mec="white", label=name)
            rows += [dict(op=op, method=name, remaining_nm=k, AUROC=x) for k, x in zip(b.cat.categories, v)]
        ax.axhline(0.5, color=GREY, lw=1, ls="--")
        ax.set_xticks(range(5), b.cat.categories)
        ax.invert_xaxis()
        ax.set(xlabel="path remaining (nm); the flight moves right", title=f"{op}s")
    axes[0].set_ylabel("AUROC (0.5 = chance)")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Discrimination as the flight progresses", x=0.07, ha="left")
    fig.tight_layout()
    save(fig, d, "auroc_by_remaining_operation.png")
    return pd.DataFrame(rows)


def fig_ramp(D, d):
    """Probability in the minutes before the first excursion."""
    A = D[(D.op == "departure") & D.label_any.astype(bool) & (D.tau < D.t_viol_any)].copy()
    A["before"] = A.t_viol_any - A.tau
    N = D[(D.op == "departure") & ~D.label_any.astype(bool)].P_any
    edges = np.arange(0, 301, 30)
    A["bin"] = pd.cut(A.before, edges, labels=edges[:-1] + 15)
    q = A.groupby("bin", observed=True).P_any.quantile([0.25, 0.5, 0.75]).unstack()
    n = A.groupby("bin", observed=True).size()
    x = -q.index.astype(float).to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.fill_between(x, q[0.25], q[0.75], color=BLUE, alpha=0.18, lw=0, label="middle half of anomalous departures")
    ax.plot(x, q[0.5], color=BLUE, lw=2, marker="o", ms=7, mec="white", label="median, anomalous departures")
    ax.axhline(N.median(), color=GREY, lw=2, ls="--", label="median, normal departures (all reports)")
    ax.set(xlim=(-300, 0), ylim=(0, 1), xlabel="time to the first excursion (s)", ylabel="predicted probability of leaving")
    ax.set_title("Departures: the probability rises before the excursion", loc="left")
    ax.legend(loc="upper left", fontsize=9)
    save(fig, d, "probability_before_excursion.png")
    return pd.DataFrame(dict(seconds_before=-x, reports=n.to_numpy(), q25=q[0.25].to_numpy(), median=q[0.5].to_numpy(),
                             q75=q[0.75].to_numpy(), normal_median=N.median()))


def fig_features(pf, first, d):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    y = np.arange(len(FEATURES))[::-1]
    for ax, col, title in ((axes[0], "AUROC", "Discrimination (AUROC)"),):
        for op, c, dy in (("departure", BLUE, 0.12), ("arrival", ORANGE, -0.12)):
            v = pf[pf.op == op].set_index("feature")[col].reindex(FEATURES)
            ax.plot(v, y + dy, "o", ms=9, color=c, label=op + "s", mec="white")
        ax.axvline(0.5, color=GREY, lw=1, ls="--")
        ax.set(xlim=(0.45, 1), title=title)
        ax.legend(loc="lower right", bbox_to_anchor=(1, -0.32), ncol=2, fontsize=9)
    ax = axes[1]
    for op, c, dy in (("departure", BLUE, 0.12), ("arrival", ORANGE, -0.12)):
        g = pf[pf.op == op].set_index("feature").reindex(FEATURES)
        for yy, r, p in zip(y + dy, 100 * g.rate, 100 * g.mean_P):
            ax.plot([r, p], [yy, yy], color=c, lw=1.5, alpha=0.6)
        ax.plot(100 * g.rate, y + dy, "o", ms=8, color=c, mec=c)
        ax.plot(100 * g.mean_P, y + dy, "o", ms=8, mfc="white", mec=c, mew=1.8)
    ax.set(title="Observed rate (filled) and mean predicted (open)", xlabel="% of reports", xlim=(0, None))
    ax = axes[2]
    w = 0.34
    for op, c, dy in (("departure", BLUE, w / 2 + 0.02), ("arrival", ORANGE, -w / 2 - 0.02)):
        v = 100 * first.loc[op] / first.loc[op].sum()
        ax.barh(y + dy, v[FEATURES], height=w, color=c)
    ax.set(title="Feature that leaves its band first", xlabel="% of anomalous flights")
    names = ["lateral offset", "altitude", "speed", "STE", "SPER"]
    for a in axes:
        a.set_yticks(y, names)
        a.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, d, "per_feature.png")


def fig_patterns(P, d):
    P = P[(P.anomalous >= 10) & (P.flights - P.anomalous >= 10) & P.AUROC.notna()]
    fig, ax = plt.subplots(figsize=(8, 5))
    for op, c in (("departure", BLUE), ("arrival", ORANGE)):
        g = P[P.op == op]
        ax.scatter(g.anomalous, g.AUROC, s=60, color=c, edgecolor="white", lw=1, label=f"{op} patterns ({len(g)})", alpha=0.9)
    for _, r in P[P.pattern_id == "KDTW-ARR-03R-P5"].iterrows():
        ax.annotate("KDTW-ARR-03R-P5", (r.anomalous, r.AUROC), xytext=(25, 48), textcoords="offset points", fontsize=9,
                    ha="left", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.axhline(0.5, color=GREY, lw=1, ls="--")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ticks = [t for t in (10, 20, 30, 50, 100, 200, 500) if t <= 1.2 * P.anomalous.max()]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set(xlabel="anomalous flights evaluated (log scale)", ylabel="AUROC (0.5 = chance)")
    ax.set_title("Discrimination by pattern (10+ anomalous flights)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    save(fig, d, "auroc_by_pattern.png")


def fig_models(M, d):
    """Band models side by side: anomalous share, AUROC, early share."""
    names = list(dict.fromkeys(M.model))
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(14, 1.6 + 0.65 * len(names)), sharey=True)
    for op, c, dy in (("departure", BLUE, 0.13), ("arrival", ORANGE, -0.13)):
        g = M[M.op == op].set_index("model").reindex(names)
        axes[0].plot(100 * g.share, y + dy, "o", ms=9, color=c, mec="white", label=op + "s")
        axes[1].hlines(y + dy, g.AUROC_lo, g.AUROC_hi, color=c, lw=2)
        axes[1].plot(g.AUROC, y + dy, "o", ms=9, color=c, mec="white")
    g = M[M.op == "departure"].set_index("model").reindex(names)
    axes[2].hlines(y, 100 * g["lo_0.05"], 100 * g["hi_0.05"], color=BLUE, lw=2)
    axes[2].plot(100 * g["early_at_0.05"], y, "o", ms=9, color=BLUE, mec="white")
    axes[0].set(title="Flights judged anomalous (%)", xlim=(0, None))
    axes[1].set(title="AUROC, 95% interval")
    axes[1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    axes[2].set(title="Departures warned early at 5% false alarms (%)", xlim=(0, None))
    axes[0].set_yticks(y, names)
    axes[0].set_ylim(-0.5, len(names) - 0.5)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
    for a in axes:
        a.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, d, "band_models.png")


def fig_feature_change(D, D2, d):
    """AUROC and mean predicted probability per feature, previous bands against new ones."""
    rows = []
    for which, X in (("previous", D2), ("new", D)):
        for op in OPS:
            R = X[(X.op == op) & (X.react_any == 0)]
            rows.append(dict(bands=which, op=op, feature="any", AUROC=safe_auc(R.label_any, R.P_any),
                             rate=R.label_any.mean(), mean_P=R.P_any.mean()))
        rows += [dict(bands=which, op=r.op, feature=r.feature, AUROC=r.AUROC, rate=r.rate, mean_P=r.mean_P)
                 for r in per_feature(X).itertuples()]
    T = pd.DataFrame(rows)
    keys, names = ["any"] + FEATURES, ["any feature", "lateral offset", "altitude", "speed", "STE", "SPER"]
    y = np.arange(len(keys))[::-1]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), sharey=True, sharex="col")
    for i, op in enumerate(OPS):
        for ax, col, k in ((axes[i, 0], "AUROC", 1), (axes[i, 1], "mean_P", 100)):
            a, b = (k * T[(T.bands == w) & (T.op == op)].set_index("feature")[col].reindex(keys).to_numpy()
                    for w in ("previous", "new"))
            ax.hlines(y, a, b, color=GREY, lw=1.5)
            ax.plot(a, y, "o", ms=9, color=ORANGE, mec="white", label="previous: constant, up to 5 pieces")
            ax.plot(b, y, "o", ms=9, color=BLUE, mec="white", label="new: continuous about the piecewise fit, up to 3")
            if col == "mean_P":
                o = 100 * T[(T.bands == "new") & (T.op == op)].set_index("feature").rate.reindex(keys).to_numpy()
                ax.plot(o, y, "|", ms=16, mew=2, color=INK, label="observed rate, new bands")
            ax.grid(axis="y", visible=False)
        axes[i, 0].set_yticks(y, names)
        axes[i, 0].set_title(f"{op}s: AUROC (0.5 = chance)", loc="left")
        axes[i, 1].set_title(f"{op}s: mean predicted probability (%)", loc="left")
    h, l = axes[1, 1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=9)
    save(fig, d, "previous_vs_new_by_feature.png")
    return T


def fig_case(D, F, lib, pid, theta, out, name, data, days=None):
    """One pattern: an anomalous flight warned before it leaves (or the median one), its bands and P."""
    ms = {m["feature"]: m for m in lib if m["pattern_id"] == pid}
    A = F[(F.pattern_id == pid) & F.label_any.astype(bool) & (F.n_decisions > 0)].set_index("flight_id")
    if days is not None:
        A = A[A.index.str[:8].isin(days)]
    if A.empty:
        return None
    d = D[D.flight_id.isin(A.index)]
    pre = d[d.tau < d.t_viol_any]
    # an arrival whose real-time position is off can look outside before it is: not a warning
    wrong = pre.flight_id[pre.react_any > 0].unique()
    pre = pre[~pre.flight_id.isin(wrong)]
    first = pre[pre.P_any >= theta].groupby("flight_id").tau.min()
    lead = (A.t_viol_any - first).dropna().sort_values()
    fid = lead.index[len(lead) // 2] if len(lead) else A.index[len(A) // 2]
    row = A.loc[fid]
    feat = min(FEATURES, key=lambda f: row[f"t_viol_{f}"] if np.isfinite(row[f"t_viol_{f}"]) else np.inf)
    tab = pd.read_parquet(data)
    ids = F.flight_id[F.pattern_id == pid]
    tab = tab[tab.flight_id.isin(ids)]
    spec = ed.Spec(ms, np.arange(0, 30.25, 0.5), row.op, None)

    def series(g):
        if feat != "horizontal":
            return g.u_nm.to_numpy(), g[feat].to_numpy()
        X, Y = np.full(61, np.nan), np.full(61, np.nan)
        i = spec.index(g.u_nm.to_numpy())
        X[i], Y[i] = g.x_nm.to_numpy(), g.y_nm.to_numpy()
        return spec.u, ed.lateral(spec, X, Y)[0]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 4.8))
    groups = dict(list(tab.groupby("flight_id")))
    for k in sorted(groups)[:: max(1, len(groups) // 150)]:
        a0.plot(*series(groups[k].sort_values("u_nm")), color="0.8", lw=0.6, zorder=1)
    i = FEATURES.index(feat)
    a0.fill_between(spec.u, spec.lo[i], spec.up[i], color=BLUE, alpha=0.12, lw=0, zorder=2)
    a0.plot(spec.u, spec.lo[i], color=BLUE, lw=2, zorder=3)
    a0.plot(spec.u, spec.up[i], color=BLUE, lw=2, label="learned band", zorder=3)
    a0.plot(*series(groups[fid].sort_values("u_nm")), color=ORANGE, lw=2.4, label="the flight", zorder=4)
    a0.axvline(row.u_viol_any, color=INK, lw=1, ls=":")
    lo, hi = np.nanmin(spec.lo[i]), np.nanmax(spec.up[i])
    v = series(groups[fid])[1]
    a0.set_ylim(min(lo, np.nanmin(v)) - 0.12 * (hi - lo), max(hi, np.nanmax(v)) + 0.12 * (hi - lo))
    if row.op == "arrival":
        a0.invert_xaxis()
    label = {"horizontal": "lateral offset"}.get(feat, feat)
    a0.set(xlabel="path distance from the runway end (nm)", ylabel=f"{label} ({lm.UNITS[feat]})",
           title=f"{label}: band and flight (dotted: first excursion)")
    a0.legend(loc="best", fontsize=9)
    g = d[d.flight_id == fid].sort_values("tau")
    a1.plot(g.tau - row.t_viol_any, g.P_any, color=ORANGE, lw=2, marker="o", ms=7, mec="white")
    a1.axhline(theta, color=GREY, lw=1.2, ls="--")
    a1.annotate(f"alarm threshold {theta:.2f}", (g.tau.min() - row.t_viol_any, theta), xytext=(0, 5), textcoords="offset points", fontsize=9)
    a1.axvline(0, color=INK, lw=1, ls=":")
    a1.set(ylim=(-0.03, 1.05), xlabel="time relative to the first excursion (s)", ylabel="predicted probability of leaving",
           title=f"warned {lead[fid]:.0f} s ahead" if fid in lead.index else "not warned before leaving")
    fig.suptitle(f"{pid}: flight {fid}", x=0.07, ha="left")
    fig.tight_layout()
    save(fig, out, name)
    return dict(pattern=pid, flight=fid, feature=feat, lead_s=float(lead.get(fid, np.nan)),
                warned=len(lead), position_error_exits=len(wrong), anomalous=len(A))


# ------------------------------------------------------------------------------- driver

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--old", help="an earlier run on the same flights (constant bands, centroid, at most 5 pieces)")
    ap.add_argument("--ablation", help="constant bands about the centroid at the new piece limit")
    ap.add_argument("--features", default=os.path.join(ed.DATA, "early", "feature_table.parquet"))
    ap.add_argument("--out", help="default TEST/report")
    ap.add_argument("--daily", help="daily_offset.csv of pressure_check.py: take the example flights only from days "
                                    "whose pressure lies in the training range")
    ap.add_argument("--note", default="", help="line printed under every figure, e.g. which flights it shows")
    a = ap.parse_args()
    global NOTE
    NOTE = a.note
    same = os.path.realpath(a.test) == os.path.realpath(a.val)   # one fold: no recalibration fitted on what it scores
    warnings.filterwarnings("ignore")
    out = a.out or os.path.join(a.test, "report")
    figs, tabs = os.path.join(out, "figures"), os.path.join(out, "tables")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(tabs, exist_ok=True)
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 230, "display.max_columns", 40, "display.precision", 3)

    def put(name, t, index=False):
        t.to_csv(os.path.join(tabs, name + ".csv"), index=index)
        print(f"\n== {name}\n" + t.to_string(index=index), flush=True)

    D, F = ea.load(a.test)
    Dv, Fv = ea.load(a.val)
    if not same:
        with_recalibration(D, Dv)
    meth = dict(METHODS)
    withcal = {"closed loop": "P_any", "closed loop, recalibrated": "P_cal",
               **{k: v for k, v in METHODS.items() if k != "closed loop"}}
    put("by_operation", by_operation(D, Dv, rng, withcal))
    put("early_at_fixed_fa", early_at_fixed_fa(D, F, meth, rng))
    al, Ts = alarm_table(D, F, Dv, Fv, withcal, rng)
    put("alarms_departures", al)
    pf, first = per_feature(D), first_feature(F)
    put("per_feature_by_operation", pf)
    put("first_feature", first, index=True)
    put("by_airport", by_group(D, F, "airport")[0])
    P, _ = by_group(D, F, "pattern_id")
    P.to_csv(os.path.join(tabs, "by_pattern.csv"), index=False)
    put("real_time_frame", frame_error(D, F))
    put("probability_before_excursion", fig_ramp(D, figs))
    put("lead_time", fig_lead(Ts, F, figs).pivot(index="lead_at_least_s", columns="method", values="share"), index=True)
    put("auroc_by_remaining", fig_remaining(D, figs).pivot(index=["op", "method"], columns="remaining_nm", values="AUROC")[["20–30", "15–20", "10–15", "5–10", "0–5"]], index=True)
    fig_early_vs_fa(D, F, figs)
    fig_reliability(D, figs)
    fig_features(pf, first, figs)
    fig_patterns(P, figs)

    rows, lib = run_summary(a.test, D, F, rng)
    M = [dict(model="continuous about piecewise fit, ≤3 pieces", **r) for r in rows]
    agree = []
    for d, name in ((a.ablation, "constant about centroid, ≤3 pieces"), (a.old, "constant about centroid, ≤5 pieces (previous)")):
        if not d:
            continue
        D2, F2 = ea.load(d)
        M += [dict(model=name, **r) for r in run_summary(d, D2, F2, rng)[0]]
        J = F[["flight_id", "op", "label_any"]].merge(F2[["flight_id", "label_any"]], on="flight_id", suffixes=("", "_2"))
        for op, g in J.groupby("op"):
            x, z = g.label_any.astype(bool), g.label_any_2.astype(bool)
            agree.append(dict(compared_with=name, op=op, flights=len(g), both=int((x & z).sum()),
                              only_continuous=int((x & ~z).sum()), only_other=int((~x & z).sum()), neither=int((~x & ~z).sum())))
    if a.old:
        put("previous_vs_new_by_feature", fig_feature_change(D, ea.load(a.old)[0], figs))
    if agree:
        M = pd.DataFrame(M)
        put("band_models", M)
        put("label_agreement", pd.DataFrame(agree))
        fig_models(M, figs)

    th = float(al[al.method == "closed loop"].theta.iloc[0])
    days = None
    if a.daily:
        o = pd.read_csv(a.daily, parse_dates=["day"])
        days = set(o.day[o.as_in_training].dt.strftime("%Y%m%d"))
    dep = P[P.op == "departure"].sort_values("anomalous", ascending=False)
    cases = [fig_case(D, F, lib, dep.pattern_id.iloc[0], th, figs, "case_departure.png", a.features, days)]
    cases.append(fig_case(D, F, lib, "KDTW-ARR-03R-P5", th, figs, "case_KDTW-ARR-03R-P5.png", a.features, days))
    put("cases", pd.DataFrame([c for c in cases if c]))
    put("KDTW-ARR-03R-P5", P[P.pattern_id == "KDTW-ARR-03R-P5"])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
