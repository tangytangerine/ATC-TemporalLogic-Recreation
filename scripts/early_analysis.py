"""Evaluation of an early_detection.py run: discrimination, calibration, alarms and
lead times, with thresholds chosen on a separate validation run.

Called by `early_detection.py --analyze TEST_DIR --val VAL_DIR`. Writes
TEST_DIR/summary.json, TEST_DIR/tables/*.csv, TEST_DIR/figures/*.png and prints
the tables.

Definitions:
  instant-level   every (flight, report) at which the observed prefix has not yet
                  left any band; positive if the whole flight is anomalous
                  (it will leave, or has left where no report has shown it yet)
  flight-level    first alarm tau* = first report with score >= theta;
                  detected = anomalous flight with an alarm; early = alarm before
                  the physical first excursion; false alarm = normal flight with
                  an alarm; lead = time of first excursion - tau*
  CIs             95% bootstrap over flights
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

FEATURES = ["horizontal", "altitude", "speed", "STE", "SPER"]
PROB = {"closed loop (proposed)": "P_any", "closed loop, bootstrap innovations": "Pboot_any",
        "open loop (random walk)": "Prw_any", "stateless": "Pstateless_any"}
SCORES = dict(PROB, **{"dead reckoning 1.5 nm": "dr3_score", "dead reckoning 3 nm": "dr6_score",
                       "dead reckoning 6 nm": "dr12_score", "reactive (base method online)": "react_any"})
B = 200
FA_TARGET = 0.05
CAL = {"closed loop (proposed), recalibrated": "P_any", "open loop (random walk), recalibrated": "Prw_any",
       "stateless, recalibrated": "Pstateless_any"}


def _design(D, col):
    p = np.clip(D[col].to_numpy(float), 0.002, 0.998)
    return np.column_stack([np.log(p / (1 - p)), D.remaining_nm.to_numpy() / 30.0,
                            (D.op == "arrival").to_numpy(float)])


def fit_recalibration(Dv, col):
    """Logistic recalibration P_cal = sigma(a + b logit P + c remaining/30 + d arrival), fitted on
    the validation instants not yet shown to have left a band."""
    from sklearn.linear_model import LogisticRegression
    R = Dv[(Dv.react_any == 0) & Dv[col].notna()]
    return LogisticRegression(C=1e6, max_iter=1000).fit(_design(R, col), R.label_any.astype(int))


def apply_recalibration(D, col, model):
    out = np.full(len(D), np.nan)
    ok = D[col].notna().to_numpy()
    out[ok] = model.predict_proba(_design(D[ok], col))[:, 1]
    out[(D.react_any > 0).to_numpy()] = 1.0          # already left: certain
    return out


def variants(dirs):
    """Validation metrics of model variants (instants not yet left; closed-loop P only)."""
    rows = []
    for name, d in dirs.items():
        if not os.path.exists(os.path.join(d, "decisions.parquet")):
            continue
        D, F = load(d)
        R = D[D.react_any == 0]
        y = R.label_any.to_numpy(float)
        p = R.P_any.to_numpy(float)
        rows.append(dict(variant=name, instants=len(R), base_rate=y.mean(), AUROC=roc_auc_score(y, p),
                         AP=average_precision_score(y, p), Brier=np.mean((p - y) ** 2),
                         BSS=1 - np.mean((p - y) ** 2) / np.mean((y.mean() - y) ** 2), mean_P=p.mean()))
    return pd.DataFrame(rows)


def load(d):
    D = pd.read_parquet(os.path.join(d, "decisions.parquet"))
    F = pd.read_csv(os.path.join(d, "flights.csv"))
    D = D.merge(F[["flight_id", "label_any", "t_viol_any"] + [f"label_{f}" for f in FEATURES]],
                on="flight_id", how="left")
    D["react_any"] = D.react_any.astype(float)
    return D, F


def boot_index(groups, rng):
    """Row indices of a bootstrap sample of flights. groups: list of row-index arrays."""
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[i] for i in pick])


def ci(fn, n_rows_groups, rng, b=B):
    vals = []
    for _ in range(b):
        try:
            vals.append(fn(boot_index(n_rows_groups, rng)))
        except ValueError:
            pass
    return np.percentile(vals, [2.5, 97.5])


def discrimination(D, rng):
    R = D[D.react_any == 0].reset_index(drop=True)
    y = R.label_any.to_numpy(bool)
    groups = list(R.groupby("flight_id").indices.values())
    rows = []
    for name, col in SCORES.items():
        if col == "react_any" or R[col].isna().all():
            continue
        s = R[col].to_numpy(float)
        ok = np.isfinite(s)
        auc = roc_auc_score(y[ok], s[ok])
        ap = average_precision_score(y[ok], s[ok])
        lo, hi = ci(lambda ix: roc_auc_score(y[ix][ok[ix]], s[ix][ok[ix]]), groups, rng)
        alo, ahi = ci(lambda ix: average_precision_score(y[ix][ok[ix]], s[ix][ok[ix]]), groups, rng, 100)
        rows.append(dict(method=name, AUROC=auc, AUROC_lo=lo, AUROC_hi=hi, AP=ap, AP_lo=alo, AP_hi=ahi))
    base = y.mean()
    return pd.DataFrame(rows), R, base


def by_remaining(R):
    bins = [0, 5, 10, 15, 20, 30]
    R = R.assign(rem=pd.cut(R.remaining_nm, bins, include_lowest=True))
    out = []
    for b, g in R.groupby("rem", observed=True):
        y = g.label_any.to_numpy(bool)
        row = dict(remaining_nm=str(b), instants=len(g), positive_share=y.mean())
        for name, col in SCORES.items():
            if col == "react_any" or g[col].isna().all() or y.all() or not y.any():
                continue
            row[name] = roc_auc_score(y, g[col])
        out.append(row)
    return pd.DataFrame(out)


def calibration(R, base_val):
    y = R.label_any.to_numpy(float)
    rows, curves = [], {}
    clim = np.mean((base_val - y) ** 2)
    for name, col in PROB.items():
        if R[col].isna().all():
            continue
        p = R[col].to_numpy(float)
        brier = np.mean((p - y) ** 2)
        edges = np.linspace(0, 1, 11)
        k = np.clip(np.digitize(p, edges) - 1, 0, 9)
        cnt = np.bincount(k, minlength=10)
        mp = np.bincount(k, p, 10) / np.maximum(cnt, 1)
        my = np.bincount(k, y, 10) / np.maximum(cnt, 1)
        ece = np.sum(cnt / len(p) * np.abs(mp - my))
        rows.append(dict(method=name, Brier=brier, Brier_climatology=clim, BSS=1 - brier / clim, ECE=ece,
                         mean_P=p.mean(), observed_rate=y.mean()))
        curves[name] = (mp, my, cnt)
    return pd.DataFrame(rows), curves


def per_flight(D, F, col):
    """Per flight: max score, max score strictly before the first excursion, first report time."""
    g = D.groupby("flight_id")
    out = pd.DataFrame({"max": g[col].max(), "first_tau": g.tau.min()})
    pre = D[(D.tau < D.t_viol_any) | D.t_viol_any.isna()].groupby("flight_id")[col].max()
    out["pre_max"] = pre
    return F.set_index("flight_id").join(out, how="inner")


def threshold_for(Dv, Fv, col, target=FA_TARGET):
    pf = per_flight(Dv, Fv, col)
    neg = pf[~pf.label_any.astype(bool)]["max"].dropna().to_numpy()
    if not len(neg):
        return np.nan
    cand = np.unique(neg)
    fa = np.array([(neg >= c).mean() for c in cand])
    ok = cand[fa <= target]
    if len(ok):
        return float(ok.min())
    return float(np.nextafter(cand.max(), np.inf))


def alarms(D, F, col, theta, rng):
    first = D[D[col] >= theta].groupby("flight_id").tau.min().rename("tau_alarm")
    react = D[D.react_any > 0].groupby("flight_id").tau.min().rename("tau_react")
    first_dec = D.groupby("flight_id").tau.min().rename("tau_first")
    T = F[F.n_decisions > 0].set_index("flight_id").join([first, react, first_dec])
    pos = T.label_any.astype(bool)
    T["alarm"] = T.tau_alarm.notna()
    T["early"] = pos & T.alarm & (T.tau_alarm < T.t_viol_any)
    T["lead_s"] = np.where(pos & T.alarm, T.t_viol_any - T.tau_alarm, np.nan)
    T["gain_vs_reactive_s"] = np.where(pos & T.alarm & T.tau_react.notna(), T.tau_react - T.tau_alarm, np.nan)
    P, N = T[pos], T[~pos]

    def stats(Pi, Ni):
        lead = Pi.lead_s[Pi.early]
        return dict(detection_rate=Pi.alarm.mean(), early_rate=Pi.early.mean(), false_alarm_rate=Ni.alarm.mean(),
                    median_lead_s=float(lead.median()) if len(lead) else np.nan,
                    share_lead_ge_60s=float((Pi.lead_s >= 60).mean()),
                    share_lead_ge_120s=float((Pi.lead_s >= 120).mean()),
                    median_gain_vs_reactive_s=float(Pi.gain_vs_reactive_s.median()))
    s = stats(P, N)
    pidx, nidx = np.arange(len(P)), np.arange(len(N))
    boots = []
    for _ in range(B):
        boots.append(stats(P.iloc[rng.choice(pidx, len(pidx))], N.iloc[rng.choice(nidx, len(nidx))]))
    bt = pd.DataFrame(boots)
    for k in ("early_rate", "false_alarm_rate", "median_lead_s"):
        s[f"{k}_lo"], s[f"{k}_hi"] = np.nanpercentile(bt[k], [2.5, 97.5])
    s.update(theta=theta, positives=int(len(P)), negatives=int(len(N)),
             positives_violating_before_first_report=int((P.t_viol_any <= P.tau_first).sum()))
    return s, T


def analyze(test_dir, val_dir, variant_dirs=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    figs, tabs = os.path.join(test_dir, "figures"), os.path.join(test_dir, "tables")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(tabs, exist_ok=True)
    D, F = load(test_dir)
    Dv, Fv = load(val_dir)
    summary = {}
    for name, col in CAL.items():                      # recalibration fitted on validation only
        if col in Dv and Dv[col].notna().any():
            mdl = fit_recalibration(Dv, col)
            D[col + "_cal"] = apply_recalibration(D, col, mdl)
            Dv[col + "_cal"] = apply_recalibration(Dv, col, mdl)
            PROB[name] = col + "_cal"
            SCORES[name] = col + "_cal"
            summary.setdefault("recalibration", {})[name] = dict(
                coef=mdl.coef_[0].tolist(), intercept=float(mdl.intercept_[0]),
                terms=["logit P", "remaining nm / 30", "arrival"])
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.precision", 3)

    nd = F[F.n_decisions > 0]
    summary["data"] = dict(flights=len(F), flights_with_decisions=len(nd), decisions=len(D),
                           anomalous_share=float(nd.label_any.mean()),
                           anomalous_share_by_feature={f: float(nd[f"label_{f}"].mean()) for f in FEATURES},
                           decisions_per_flight_median=float(nd.n_decisions.median()),
                           report_interval_s_median=float(D.sort_values(["flight_id", "tau"]).groupby("flight_id").tau.diff().median()))
    print("data:", json.dumps(summary["data"], indent=1))
    if variant_dirs:
        var_t = variants(variant_dirs)
        var_t.to_csv(os.path.join(tabs, "variants_val.csv"), index=False)
        print("\nmodel variants on the validation fold (selection rule: highest AUROC):")
        print(var_t.to_string(index=False))
        summary["variants_val"] = var_t.to_dict("records")

    # innovations chosen on validation by Brier score
    Rv = Dv[Dv.react_any == 0]
    base_val = float(Rv.label_any.mean())
    bv = {c: float(np.mean((Rv[c] - Rv.label_any) ** 2)) for c in ("P_any", "Pboot_any")}
    summary["innovations_val_brier"] = bv
    primary = min(bv, key=bv.get)
    summary["primary"] = primary
    print("validation Brier, Gaussian vs bootstrap innovations:", bv, "-> primary:", primary)

    disc, R, base = discrimination(D, rng)
    disc.to_csv(os.path.join(tabs, "discrimination.csv"), index=False)
    print(f"\ninstant-level discrimination (instants not yet shown to have left; base rate {base:.3f}):")
    print(disc.to_string(index=False))
    summary["instant_base_rate"] = float(base)

    rem = by_remaining(R)
    rem.to_csv(os.path.join(tabs, "auroc_by_remaining.csv"), index=False)
    print("\nAUROC by path remaining (nm):")
    print(rem.to_string(index=False))

    cal, curves = calibration(R, base_val)
    cal.to_csv(os.path.join(tabs, "calibration.csv"), index=False)
    print("\ncalibration (climatology = validation base rate):")
    print(cal.to_string(index=False))

    feat = []
    for f in FEATURES:
        g = D[~D[f"react_{f}"].astype(bool)]
        y = g[f"label_{f}"].astype(bool)
        feat.append(dict(feature=f, instants=len(g), positive_share=y.mean(), AUROC=roc_auc_score(y, g[f"P_{f}"]),
                         AP=average_precision_score(y, g[f"P_{f}"]),
                         Brier=float(np.mean((g[f"P_{f}"] - y) ** 2)), mean_P=g[f"P_{f}"].mean()))
    feat = pd.DataFrame(feat)
    feat.to_csv(os.path.join(tabs, "per_feature.csv"), index=False)
    print("\nper feature (closed loop):")
    print(feat.to_string(index=False))

    # alarm rule variant: two consecutive reports at or above theta (debouncing)
    alarm_scores = dict(SCORES)
    for name, col in list(SCORES.items()):
        if col == "react_any" or D[col].isna().all():
            continue
        for DD in (D, Dv):
            if col in DD:
                DD.sort_values(["flight_id", "tau"], inplace=True)
                DD[col + "_p2"] = DD.groupby("flight_id")[col].transform(lambda x: x.rolling(2).min())
        alarm_scores[name + ", 2 consecutive reports"] = col + "_p2"
    al, Ts = [], {}
    for name, col in alarm_scores.items():
        if D[col].isna().all():
            continue
        thetas = {"theta 5% FA (val)": threshold_for(Dv, Fv, col)}
        if col in PROB.values() or col.replace("_p2", "") in PROB.values():
            thetas["theta 0.5"] = 0.5
        if col == "react_any":
            thetas = {"fixed": 0.5}
        for tname, th in thetas.items():
            s, T = alarms(D, F, col, th, rng)
            al.append(dict(method=name, threshold=tname, **s))
            Ts[(name, tname)] = T
    al = pd.DataFrame(al)
    al.to_csv(os.path.join(tabs, "alarms.csv"), index=False)
    print("\nflight-level alarms:")
    print(al[["method", "threshold", "theta", "detection_rate", "early_rate", "early_rate_lo", "early_rate_hi",
              "false_alarm_rate", "false_alarm_rate_lo", "false_alarm_rate_hi", "median_lead_s",
              "median_lead_s_lo", "median_lead_s_hi", "share_lead_ge_60s", "share_lead_ge_120s",
              "median_gain_vs_reactive_s"]].to_string(index=False))

    # last decision: does the real-time frame reproduce the offline verdict?
    last = D.sort_values("tau").groupby("flight_id").tail(1)
    cons = []
    for op, g in last.groupby("op"):
        y, r = g.label_any.astype(bool), g.react_any.astype(bool)
        cons.append(dict(op=op, flights=len(g), anomalous=int(y.sum()), reactive_flags_at_last_report=int(r.sum()),
                         flagged_and_anomalous=int((y & r).sum()), flagged_not_anomalous=int((~y & r).sum())))
    cons = pd.DataFrame(cons)
    cons.to_csv(os.path.join(tabs, "frame_consistency.csv"), index=False)
    print("\nreal-time frame vs offline verdict at the last report:")
    print(cons.to_string(index=False))

    dyn = json.load(open(os.path.join(test_dir, "dynamics.json")))
    drows = []
    for d in dyn:
        A = np.array(d["closed_loop"]["A"])
        A1, A2 = A[:, :3], A[:, 3:6]
        r = dict(pattern_id=d["pattern_id"], op=d["op"], n_train=d["n_train"], rho=d["closed_loop"]["spectral_radius"],
                 lat_to_vert=float(np.abs(A1[1:, 0] + A2[1:, 0]).max()),
                 vert_to_lat=float(np.abs(A1[0, 1:] + A2[0, 1:]).max()),
                 h_V_coupling=float(max(abs(A1[1, 2] + A2[1, 2]), abs(A1[2, 1] + A2[2, 1]))))
        for c in ("lateral", "altitude", "speed"):
            r[f"{c}_zeta"] = d["physical"][c]["zeta"]
            r[f"{c}_wavelength_nm"] = d["physical"][c]["wavelength_nm"]
        for c, name in enumerate(("lateral", "altitude", "speed")):
            r[f"{name}_rmse"] = d["eval_one_step_rmse"][c]
            r[f"{name}_lag1"] = d["eval_resid_lag1_autocorr"][c]
            r[f"{name}_kurtosis"] = d["eval_resid_kurtosis"][c]
        drows.append(r)
    dyn_t = pd.DataFrame(drows)
    dyn_t.to_csv(os.path.join(tabs, "dynamics.csv"), index=False)
    print("\naircraft model across patterns (median [10%, 90%]):")
    q = dyn_t.drop(columns=["pattern_id", "op"]).quantile([0.1, 0.5, 0.9]).T
    print(q.to_string())
    summary["dynamics_quantiles"] = q.to_dict()

    # ---------------------------------------------------------------- figures
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, (mp, my, cnt) in curves.items():
        k = cnt > 50
        ax.plot(mp[k], my[k], "o-", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("predicted P(leave)")
    ax.set_ylabel("observed share that leave")
    ax.set_title("reliability (instants not yet left)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "reliability.png"), dpi=120)
    plt.close(fig)

    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(5.5, 5))
    y = R.label_any.astype(bool)
    for name, col in SCORES.items():
        if col == "react_any" or R[col].isna().all():
            continue
        fpr, tpr, _ = roc_curve(y, R[col])
        ax.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, R[col]):.3f})", lw=1.3)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("false positive rate (instants)")
    ax.set_ylabel("true positive rate")
    ax.set_title("will the flight leave its band?")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "roc_instants.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    curve_rows = []
    for name, col in SCORES.items():
        if D[col].isna().all():
            continue
        pf = per_flight(D, F, col)
        pos = pf.label_any.astype(bool)
        th = np.unique(np.r_[pf["max"].dropna(), pf["pre_max"].dropna()])
        th = th[np.linspace(0, len(th) - 1, min(len(th), 400)).astype(int)]
        fa = np.array([(pf["max"][~pos] >= t).mean() for t in th])
        er = np.array([(pf["pre_max"][pos] >= t).mean() for t in th])
        ax.plot(fa, er, label=name, lw=1.3, marker="o" if col == "react_any" else None)
        for a, b_ in zip(fa, er):
            curve_rows.append(dict(method=name, false_alarm_rate=a, early_rate=b_))
    pd.DataFrame(curve_rows).to_csv(os.path.join(tabs, "early_vs_false_alarm.csv"), index=False)
    ax.axvline(FA_TARGET, color="0.5", ls=":")
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("false alarm rate (normal flights with an alarm)")
    ax.set_ylabel("anomalous flights warned before they leave")
    ax.set_title("early detection vs false alarms (per flight)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "early_vs_false_alarm.png"), dpi=120)
    plt.close(fig)

    key = (list(PROB)[0 if primary == "P_any" else 1], "theta 5% FA (val)")
    T = Ts[key]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    lead = T.lead_s[T.label_any.astype(bool) & T.alarm]
    ax.hist(lead.clip(-300, 900), bins=48, color="tab:blue")
    ax.axvline(0, color="crimson")
    ax.set_xlabel("lead time: first excursion minus first alarm (s, clipped to [-300, 900])")
    ax.set_ylabel("anomalous flights")
    ax.set_title(f"{key[0]}, {key[1]}")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "lead_time.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name in SCORES:
        if name in rem.columns:
            ax.plot(range(len(rem)), rem[name], marker="o", label=name)
    ax.set_xticks(range(len(rem)))
    ax.set_xticklabels(rem.remaining_nm)
    ax.set_xlabel("path remaining to the end of the pattern (nm)")
    ax.set_ylabel("AUROC")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "auroc_by_remaining.png"), dpi=120)
    plt.close(fig)

    # example timelines: anomalous flights with the longest leads, and two normal ones
    th = T.attrs.get("theta", None)
    pos_e = T[T.early].sort_values("lead_s", ascending=False)
    ex_ids = list(pos_e.index[[0, len(pos_e) // 4, len(pos_e) // 2]]) if len(pos_e) >= 3 else list(pos_e.index)
    neg = T[~T.label_any.astype(bool)]
    ex_ids += list(neg.sample(2, random_state=0).index)
    fig, axes = plt.subplots(len(ex_ids), 1, figsize=(9, 2.2 * len(ex_ids)), sharex=False)
    thr = al[(al.method == key[0]) & (al.threshold == key[1])].theta.iloc[0]
    for ax, fid in zip(np.atleast_1d(axes), ex_ids):
        g = D[D.flight_id == fid].sort_values("tau")
        t0 = g.tau.iloc[0]
        for name, col in [(key[0], primary), ("open loop", "Prw_any"), ("stateless", "Pstateless_any")]:
            ax.plot(g.tau - t0, g[col], marker=".", label=name)
        ax.axhline(thr, color="0.4", ls=":", lw=1)
        tv = F.set_index("flight_id").t_viol_any.get(fid)
        if np.isfinite(tv):
            ax.axvline(tv - t0, color="crimson", lw=1.5, label="first excursion")
        tr = g[g.react_any > 0].tau.min()
        if np.isfinite(tr):
            ax.axvline(tr - t0, color="crimson", ls="--", lw=1, label="reactive alarm")
        ax.set_ylim(-0.03, 1.03)
        lab = F.set_index("flight_id").loc[fid]
        bad = [f for f in FEATURES if lab[f"label_{f}"]]
        ax.set_title(f"{fid} ({lab.pattern_id}): {'leaves ' + ', '.join(bad) if bad else 'normal'}", fontsize=9)
        ax.set_ylabel("P(leave)")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper left")
    np.atleast_1d(axes)[-1].set_xlabel("seconds since first prediction")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "examples.png"), dpi=120)
    plt.close(fig)

    summary.update(discrimination=disc.to_dict("records"), calibration=cal.to_dict("records"),
                   per_feature=feat.to_dict("records"), alarms=al.to_dict("records"),
                   frame_consistency=cons.to_dict("records"), by_remaining=rem.to_dict("records"))
    json.dump(summary, open(os.path.join(test_dir, "summary.json"), "w"), indent=1, default=float)
    print(f"\nwrote {test_dir}/summary.json, tables/, figures/")
