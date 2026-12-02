#!/usr/bin/env python3
"""Ground-truth tests for scripts/incremental_learn.py.

Each rule of the event-triggered incremental learning is checked against a
case whose answer is worked out in advance:

  events        a synthetic operations record with a runway change at 08:00
                and back at 16:00, with stray movements and quiet quarter
                hours. A runway counts as in use once it carries a fifth
                of the last two hours' traffic, which opening runways reach
                within a few quarter hours and closing ones leave later;
                the change is an event once it has held an hour. Worked
                through by hand: 08:30 and 17:15 each day, nowhere else,
                known an hour later (09:30 and 18:15), when that hour ends.
  nightly       the baseline's trigger times
  admission     which pattern a new flight joins, and which joins none
  cost          Q, the cost of a model on a set of flights, equals P on the
                flights the model was learned from, and its tightness is
                measured against the new flights' centroid
  memory        a model set's sample of past flights, and a refit with it
                keeping what the model learned before
  dissimilarity the update types the thresholds give, how the thresholds
                move, and what each update keeps and refits
  replay        a small synthetic archive with a runway change in the
                middle, run end to end: triggers when each change is
                known, a model set per configuration, flights flown before
                a change was known learned from under it, every flight
                scored

Usage: python tests/test_incremental.py
"""
import contextlib
import io
import json
import math
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "..", "scripts")))
import cluster_trajectories as ct   # noqa: E402
import incremental_learn as il      # noqa: E402
import learn_models as lm           # noqa: E402

GRID = np.arange(0.0, 30.25, 0.5)
ALPHA = 0.0002
rng = np.random.default_rng(3)      # fixed seed: the tests are reproducible


def synthetic_config(airport="TEST"):
    """Three days of quarter hours: 21R alone, 21R|22L with 22L|22R landing between 08:00 and 16:00."""
    rows = []
    t0 = pd.Timestamp("2025-01-01 00:00")
    for day in range(3):
        for q in range(96):
            h = q / 4.0
            if 8.0 <= h < 16.0:
                dep, arr, nd, na = "21R:5|22L:5", "22L:5|22R:5", 10, 10
            else:
                dep, arr, nd, na = "21R:8", "22L:8", 8, 8
            if q % 37 == 5:                                    # now and then a stray movement ...
                dep, nd = dep + "|09L:1", nd + 1
            if q % 53 == 20:                                   # ... and a quiet quarter hour
                dep, arr, nd, na = "21R:1", "22L:1", 1, 1
            rows.append(dict(airport=airport, bin_utc=(t0 + pd.Timedelta(days=day, minutes=15 * q)
                                                       ).strftime("%Y-%m-%d %H:%M"),
                             departure_runways=dep, n_departure=nd, arrival_runways=arr, n_arrival=na))
    return pd.DataFrame(rows)


def test_events():
    ev = il.configuration_events(synthetic_config(), "TEST")
    changes = [t.strftime("%d %H:%M") for t, _, b, _ in ev if b is not None]
    known = [k.strftime("%d %H:%M") for _, k, b, _ in ev if b is not None]
    want = [f"0{d} {h:02d}:{m:02d}" for d in (1, 2, 3) for h, m in ((8, 30), (17, 15))]
    want_known = [f"0{d} {h:02d}:{m:02d}" for d in (1, 2, 3) for h, m in ((9, 30), (18, 15))]
    sets_ok = all(b == (("21R",), ("22L",)) and a == (("21R", "22L"), ("22L", "22R")) if t.hour == 8
                  else b == (("21R", "22L"), ("22L", "22R")) and a == (("21R",), ("22L",))
                  for t, _, b, a in ev if b is not None)
    first = ev[0]
    light = synthetic_config()
    for col in ("departure_runways", "n_departure", "arrival_runways", "n_arrival"):
        light[col] = "21R:1" if "runways" in col else 1
    ok = (len(changes) == 6 and changes == want and known == want_known and sets_ok and first[2] is None
          and first[3] == (("21R",), ("22L",)) and first[0] == pd.Timestamp("2025-01-01 00:15")
          and first[1] == pd.Timestamp("2025-01-01 00:30")
          and il.configuration_events(light, "TEST") == [])
    return ok, (f"6 changes, day 1 at {want[0]} and {want[1]} (runways opened at 08:00, closed at 16:00), "
                f"known at the end of the hour that confirms each ({want_known[0]}, {want_known[1]}); "
                f"stray movements and quiet quarter hours ignored; too little traffic -> "
                f"{len(il.configuration_events(light, 'TEST'))} configurations")


def test_nightly():
    args = SimpleNamespace(trigger="daily", daily_utc_hour=4)
    start = int(pd.Timestamp("2025-01-01 06:00").timestamp())
    stop = int(pd.Timestamp("2025-01-04 00:00").timestamp())
    trig = il.find_triggers(None, "TEST", args, start, stop)
    got = [pd.Timestamp(t, unit="s").strftime("%d %H:%M") for t in trig["times"]]
    none = il.find_triggers(None, "TEST", SimpleNamespace(trigger="none"), start, stop)
    ok = (got == ["02 04:00", "03 04:00"] and trig["kinds"] == ["daily"] * 2
          and none["times"] == [] and il.in_force(trig["timeline"], [start, stop]) == [None, None])
    return ok, f"midnight local time inside the replay: {got}; no updates: {len(none['times'])} triggers"


def test_admission():
    """Three straight patterns north, east and south; new flights near one, between two, or too short."""
    def path(bearing, x0=0.0):
        b = math.radians(bearing)
        x, y = x0 * np.cos(b), x0 * np.sin(b)
        return np.column_stack([x + GRID * math.sin(b), y + GRID * math.cos(b)])

    # the north pattern's flights: three close to its centroid path and one 0.22 nm east of it
    north = np.array([path(0.0, o) for o in (-0.05, 0.0, 0.05, 0.22)])
    sets = [SimpleNamespace(center=path(b), radius=0.3, members=north if b == 0 else np.array([path(b)]))
            for b in (0, 90, 180)]
    pats = ["north", "east", "south"]
    near = path(0.0, 0.1)                      # 0.1 nm beside the north path
    between = path(45.0)                       # as far from north as from east
    short = path(0.0, 0.1)                     # leaves the record after 10 nm
    short[20:] = np.nan
    east_side = path(0.0, 0.3)                 # 0.3 nm off: 0.08 from the eastern member -> joins
    west_side = path(0.0, -0.3)                # 0.3 nm off the other way: 0.25 from every member -> none
    got = il.assign(np.array([near, between, short, east_side, west_side]), "departure", pats, sets)
    name = lambda g: pats[g] if g >= 0 else "none"
    ok = list(got) == [0, -1, -1, 0, -1]
    return ok, (f"flight 0.1 nm off a pattern -> {name(got[0])}; between two -> {name(got[1])}; "
                f"10 nm of path -> {name(got[2])}; 0.3 nm off, near one of its flights -> {name(got[3])}, "
                f"0.3 nm off on the side it has none -> {name(got[4])} (both within 1.25 radii of the centroid)")


def make_flights(ids, shift=0.0, speed_scale=1.0, jitter=0.05):
    """Straight-out departures with jitter: (feature table, resampled paths)."""
    tab, P = [], []
    for fid in ids:
        x = shift + rng.normal(0, jitter, len(GRID))
        y = 1.5 + GRID
        alt = 3000.0 * (1.0 - np.exp(-GRID / 9.0)) + rng.normal(0, 30, len(GRID))
        spd = (75 + 1.2 * GRID) * speed_scale + rng.normal(0, 2, len(GRID))
        P.append(np.column_stack([x, y]))
        tab.append(pd.DataFrame(dict(
            flight_id=fid, u_nm=GRID, x_nm=x, y_nm=y, t=1e6 + 30.0 * np.arange(len(GRID)),
            altitude=alt, speed=spd, STE=alt + spd ** 2 / (2 * lm.G),
            SPER=np.gradient(alt, GRID) * spd / 1852.0)))
    return pd.concat(tab, ignore_index=True), np.array(P)


def learn(n=1500):
    """A pattern learned from 1,500 flights: past the 1/(alpha x piece length) = 700 or so at which
    the optimiser starts leaving flights outside the bounds, as the archive's patterns are."""
    tab, P = make_flights([f"base{i:04d}" for i in range(n)])
    pat = il.Pattern("TEST-DEP-21R-P1", "TEST", "departure", "21R")
    pat.sets["A"] = il.ModelSet(lm.pattern_models(pat.id, tab, GRID, ALPHA), P, GRID, 0.5, "departure", 0)
    return pat, tab, P


def test_cost():
    pat, tab, P = learn()
    ms = pat.sets["A"]
    S = ms.series(tab, P)
    same = max(abs(il.cost_of(ms.models[f], S[f]) - ms.models[f]["cost"]) / ms.models[f]["cost"]
               for f in lm.FEATURES)
    # ten identical flights inside the altitude band, then 50 m beyond its upper bound: the
    # tightness is the band's width while their centroid is inside, plus twice the excursion outside
    m = ms.models["altitude"]
    mu, up, lo = np.asarray(m["u"]), np.asarray(m["w_up"]), np.asarray(m["w_lo"])
    du = float(np.mean(np.diff(mu)))
    inside = np.tile(np.asarray(m["center"]) + 0.5 * up, (10, 1))
    outside = np.tile(np.asarray(m["center"]) + up + 50.0, (10, 1))
    want_in = float(((up + lo) * du).sum()) - m["eps"]
    want_out = float(((up + lo + 100.0) * du).sum()) - m["eps"] + 10 * 50.0 / (m["alpha"] * 10)
    q_in, q_out = il.cost_of(m, inside), il.cost_of(m, outside)
    d_ok = abs(q_in - want_in) <= 1e-9 * want_in and abs(q_out - want_out) <= 1e-9 * want_out
    ok = same < 1e-9 and d_ok
    return ok, (f"Q on the flights a model was learned from equals P to {same:.1e} relative, over 5 models; "
                f"centroid inside the band -> tightness = band width, 50 m outside -> width + 100 m: {d_ok}")


def test_memory():
    """A pattern learned from 1,500 flights with 0.05 nm of scatter, then 120 new flights flown
    with a tenth of it. Refitting with the memory keeps the corridor about as wide as before;
    refitting on the new flights alone shrinks it to them."""
    pat, tab, P = learn()
    ms = pat.sets["A"]
    ms.memory = il.remember(tab, P, 400, np.random.default_rng(0))
    mt, mp = ms.memory
    ids = mt.flight_id.unique()
    kept = (len(ids) == 400 == len(mp) and list(ids) == sorted(ids)
            and all(np.allclose(mp[i, :, 0], mt[mt.flight_id == f].x_nm) for i, f in enumerate(ids[:20])))
    global rng
    saved, rng = rng, np.random.default_rng(5)
    new_tab, new_P = make_flights([f"tidy{i:03d}" for i in range(120)], jitter=0.005)
    rng = saved
    both_tab, both_P = il.merge_flights(ms.memory, (new_tab, new_P))
    order = list(both_tab.flight_id.unique()) == sorted(both_tab.flight_id.unique()) and len(both_P) == 520
    aligned = all(np.allclose(both_P[i, :, 0], both_tab[both_tab.flight_id == f].x_nm)
                  for i, f in list(enumerate(both_tab.flight_id.unique()))[::25])
    types = {f: "parameter" for f in lm.FEATURES}
    width = lambda m: float(np.mean(np.asarray(m["w_up"]) + np.asarray(m["w_lo"])))
    w_old = width(ms.models["horizontal"])
    w_mem = width(il.refit(pat, ms, both_tab, both_P, types, GRID, ALPHA)["horizontal"])
    w_new = width(il.refit(pat, ms, new_tab, new_P, types, GRID, ALPHA)["horizontal"])
    ok = kept and order and aligned and w_mem > 0.8 * w_old and w_new < 0.2 * w_old
    return ok, (f"memory of 400 kept in order and aligned: {kept and order and aligned}; corridor width "
                f"{w_old:.3f} nm before, {w_mem:.3f} refitted with the memory, {w_new:.3f} on the new flights alone")


def test_dissimilarity():
    pat, tab, P = learn()
    ms = pat.sets["A"]

    same_tab, same_P = make_flights([f"same{i:03d}" for i in range(60)])
    rows = []
    types, d = il.dissimilarity_of(pat, ms, "A", same_tab, same_P, rows, 100, fixed=False)
    moved = {f: ms.thresholds[f] for f in lm.FEATURES}
    want = {f: [(0.25 + 0.25 * r["Q"] / r["P"]) / 2, (0.75 + 0.75 * r["Q"] / r["P"]) / 2]
            for f, r in zip(lm.FEATURES, rows)}          # one logged row per feature, in order
    a = ("new" not in types.values() and types["horizontal"] == "parameter"      # alike flights: nothing to relearn
         and all(np.allclose(moved[f], want[f]) for f in lm.FEATURES))

    fast_tab, fast_P = make_flights([f"fast{i:03d}" for i in range(60)], speed_scale=1.3)
    rows = []
    types2, d2 = il.dissimilarity_of(pat, ms, "A", fast_tab, fast_P, rows, 200, fixed=True)
    b = (types2["speed"] == "structure" and d2["speed"] > 0.75 and types2["horizontal"] == "parameter"
         and ms.thresholds["speed"] == moved["speed"])       # a profile cannot call for a new pattern; fixed: unmoved

    old_pieces = {f: list(ms.models[f]["pieces"]) for f in lm.FEATURES}
    models = il.refit(pat, ms, same_tab, same_P, {f: "parameter" for f in lm.FEATURES}, GRID, ALPHA)
    c = all(models[f]["pieces"] == old_pieces[f] for f in lm.FEATURES)

    moved_tab, moved_P = make_flights([f"away{i:03d}" for i in range(120)], shift=2.0)
    models = il.refit(pat, ms, moved_tab, moved_P, {f: "structure" for f in lm.FEATURES}, GRID, ALPHA)
    flags = sum(sum(m["anomalous"]) for m in models.values()) / (len(lm.FEATURES) * 120)
    c2 = abs(np.mean(models["horizontal"]["path"]["x"]) - 2.0) < 0.1 and flags < 0.03
    away_tab, away_P = make_flights([f"far{i:03d}" for i in range(60)], shift=1.0)
    rows, before = [], {f: list(ms.thresholds[f]) for f in lm.FEATURES}
    types3, d3 = il.dissimilarity_of(pat, ms, "A", away_tab, away_P, rows, 300, fixed=False)
    e = types3["horizontal"] == "new" and ms.thresholds["horizontal"][0] > before["horizontal"][0]

    ok = a and b and c and c2 and e
    return ok, (f"alike flights -> {sorted(set(types.values()))}, thresholds moved to {moved['speed'][0]:.3f}/"
                f"{moved['speed'][1]:.3f}; flights 1 nm aside -> horizontal {types3['horizontal']} "
                f"({d3['horizontal']:.1f}), horizontal thresholds raised: {e}; "
                f"flights 30% faster -> speed {types2['speed']} ({d2['speed']:.2f}), "
                f"horizontal {types2['horizontal']}; parameter update keeps the breakpoints: {c}; "
                f"structure update on a path 2 nm over: centroid at x {np.mean(models['horizontal']['path']['x']):.2f}, "
                f"{100 * flags:.1f}% of flights flagged")


def test_calibration():
    """Four base model sets of 500 ordinary flights each, calibrated with updates of 30 flights:
    350 fitted and five batches each, 20 in all. Ordinary traffic must fall below threshold 2, flights 1 nm
    aside above it, and traffic exactly as ordinary as the calibration must leave the
    thresholds where they start."""
    base = []
    for s in range(4):
        tab, P = make_flights([f"cal{s}_{i:04d}" for i in range(500)])
        base.append(("departure", f"TEST-DEP-21R-P{s + 1}", tab, P))
    args = SimpleNamespace(min_update_flights=30, min_flights=100, alpha=ALPHA, alpha_scaling=False)
    start, rows = il.calibrate(base, args, GRID)
    dep = start["departure"]
    calibrated = (all(r["source"] == "calibrated" and r["batches"] == 20 for r in rows if r["operation"] == "departure")
                  and all(r["source"].startswith("paper") for r in rows if r["operation"] == "arrival")
                  and all(0 <= dep[f][0] <= dep[f][1] for f in lm.FEATURES))

    pat, tab, P = learn()
    ms = pat.sets["A"].begin(dep)
    same_tab, same_P = make_flights([f"ord{i:03d}" for i in range(30)])
    far_tab, far_P = make_flights([f"far{i:03d}" for i in range(30)], shift=1.0)
    types_o, d_o = il.dissimilarity_of(pat, ms, "A", same_tab, same_P, [], 1, fixed=True)
    types_f, d_f = il.dissimilarity_of(pat, ms, "A", far_tab, far_P, [], 2, fixed=True)
    separated = types_o["horizontal"] != "new" and types_f["horizontal"] == "new"

    ms2 = pat.sets["A"].begin(dep)
    rows_u = []
    il.dissimilarity_of(pat, ms2, "A", same_tab, same_P, rows_u, 3, fixed=False)
    r = rows_u[0]                                         # horizontal
    t1_0, t2_0, typical = dep["horizontal"]
    want = [(t1_0 + t1_0 * (r["Q"] / r["P"]) / typical) / 2, (t2_0 + t2_0 * (r["Q"] / r["P"]) / typical) / 2]
    moves = np.allclose(ms2.thresholds["horizontal"], want)
    ok = calibrated and separated and moves
    return ok, (f"departure horizontal thresholds {dep['horizontal'][0]:.2f}/{dep['horizontal'][1]:.2f} from 20 "
                f"batches, arrivals left at the paper's: {calibrated}; ordinary batch {d_o['horizontal']:.2f} -> "
                f"{types_o['horizontal']}, 1 nm aside {d_f['horizontal']:.0f} -> {types_f['horizontal']}; "
                f"moving average relative to the typical Q / P {typical:.2f}: {moves}")


def test_replay():
    """Six days of departures from KDTW 21R; 21L|22L in use on days 4 and 5; run end to end."""
    if not os.path.exists(il.REF):
        return False, f"{il.REF} missing: run scripts/assign_runways.py once"
    ex, ey, hdg = ct.load_runway_ends(il.REF)[("KDTW", "21R")]
    ux, uy = math.sin(math.radians(hdg)), math.cos(math.radians(hdg))
    fixes, runway_rows = [], []
    t0 = pd.Timestamp("2025-01-01 06:00").timestamp()
    k = 0
    for day in range(6):
        for minutes in range(0, 16 * 60, 10):                 # 06:00 to 21:50, one every 10 min
            fid = f"2025010{day + 1}_f{k:04d}"
            along = 1.5 + np.linspace(0, 34, 70)              # 1.5 nm past the end out to 35 nm
            side = np.repeat(0.05 * rng.normal(), len(along))
            t = t0 + day * 86400 + minutes * 60 + 30.0 * np.arange(len(along))
            x, y = ex + along * ux - side * uy, ey + along * uy + side * ux
            alt = 10 + 5.5 * along
            fixes.append(pd.DataFrame(dict(flight_id=fid, t=t, x_nm=x, y_nm=y, alt_m=alt, spd_mps=80 + along,
                                           op="departure")))
            runway_rows.append(dict(flight_id=fid, icao24="abc123", callsign="TST1", op="departure",
                                    airport="KDTW", gate_time=int(t[0]), bearing=hdg, runway="21R",
                                    rwy_hdg=hdg, ang_err=0.0, xtrack_km=0.0, dist_km=2.8, margin=9.0, n_seg=4))
            k += 1
    cfg = []
    for day in range(6):
        for q in range(96):
            busy = 3 <= day and (day < 5 or q < 48)           # 21L|22L from day 4 00:00 to day 5 12:00
            cfg.append(dict(airport="KDTW", bin_utc=(pd.Timestamp("2025-01-01") + pd.Timedelta(days=day, minutes=15 * q)
                                                      ).strftime("%Y-%m-%d %H:%M"),
                            departure_runways="21R:6", n_departure=6,
                            arrival_runways="21L:4|22L:4" if busy else "21L:8",
                            n_arrival=8))
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        pd.concat(fixes, ignore_index=True).to_parquet(os.path.join(tmp, "flights.parquet"), index=False)
        pd.DataFrame(runway_rows).to_csv(os.path.join(tmp, "flights_runways.csv"), index=False)
        pd.DataFrame(cfg).to_csv(os.path.join(tmp, "airport_config.csv"), index=False)
        argv = sys.argv
        try:
            sys.argv = ["incremental_learn.py", "--traj", tmp, "--out", os.path.join(tmp, "out"),
                        "--base-days", "2", "--min-flights", "20", "--min-update-flights", "20",
                        "--airport", "KDTW", "--plot", "0"]
            with contextlib.redirect_stdout(out):
                il.main()
        finally:
            sys.argv = argv
        o = os.path.join(tmp, "out")
        sc = pd.read_csv(os.path.join(o, "flight_scores.csv"))
        ev = pd.read_csv(os.path.join(o, "events.csv"))
        up = pd.read_csv(os.path.join(o, "updates.csv"))
        lib = json.load(open(os.path.join(o, "library_final.json")))
    one = sc.drop_duplicates("flight_id")
    firsts = up[up.action == "first model set for this configuration"]
    # flights between the second change's beginning (13:00) and the trigger that makes it known (14:00):
    # learned from under the configuration they flew under, the one of the flights after the trigger
    w0 = int(pd.Timestamp("2025-01-06 13:00").timestamp())
    gap = one[(one.gate_time >= w0) & (one.gate_time < w0 + 3600)]
    after = one[(one.gate_time >= w0 + 3600) & (one.gate_time < w0 + 7200)]
    labelled = (len(gap) == 6 and len(set(after.configuration)) == 1
                and set(gap.configuration) == set(after.configuration))
    n_cfg = {m["configuration"] for m in lib}
    ok = (len(ev) == 2 and list(ev.kind) == ["configuration"] * 2
          and ev.time_utc.str[11:16].tolist() == ["01:45", "14:00"]      # when the change is known: an hour
          and ev.change_began_utc.str[11:16].tolist() == ["00:45", "13:00"]  # after it shows, 45 min after 22L opens
          and len(lib) == 2 and len(n_cfg) == 2 and len(firsts) == 1 and labelled
          # every flight scored, but those flown before the second change was known: they were judged in
          # flight under 21L|22L, which had no model set until the trigger that made the change known
          and set(one.role) == {"pattern", "no model for the configuration known in flight"}
          and set(one.flight_id[one.role != "pattern"]) == set(gap.flight_id)
          and (sc.role == "pattern").sum() == 5 * (one.role == "pattern").sum()
          and sc.anomalous.mean() < 0.03 and sc[sc.gate_time > int(ev.time.max())].on_arrival.all())
    return ok, (f"{len(one)} flights, triggers at {ev.time_utc.str[5:16].tolist()} for changes that began at "
                f"{ev.change_began_utc.str[11:16].tolist()}; {len(lib)} model sets for "
                f"{len(n_cfg)} configurations, {len(firsts)} learned as a configuration's first; flights flown "
                f"before the change was known labelled with it: {labelled}; "
                f"every flight scored but the {int((one.role != 'pattern').sum())} flown before it while no model "
                f"was known, {100 * sc.anomalous.mean():.1f}% of flight-features flagged"
                + ("" if ok else "\n" + out.getvalue()[-1500:]))


def main():
    tests = [test_events, test_nightly, test_admission, test_cost, test_memory, test_dissimilarity, test_calibration,
             test_replay]
    failures = 0
    for t in tests:
        ok, detail = t()
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {t.__name__[5:]:13s} {detail}")
    print(f"{len(tests) - failures} of {len(tests)} passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
