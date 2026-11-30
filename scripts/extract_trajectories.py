#!/usr/bin/env python3
"""Turn raw OpenSky snapshots into per-flight trajectories.

Input : data/live/*.parquet  (collector output: one row per aircraft per poll)
Output: data/trajs/flights.parquet      (long format: one row per flight sample)
        data/trajs/flights_summary.csv  (one row per flight)

The long-format output is the paper's {s_i}: for flight i, a time series of
features (horizontal x/y, altitude, speed, STE, SPER) used downstream for
clustering and temporal-logic anomaly detection.

Pipeline:
  1. concat snapshots, dedup, sort by aircraft and time
  2. blank bad pressure-altitude reports (clean_altitude): a few per
     thousand are garbage, and one on a track's last fix made the leg look
     like an overflight instead of an arrival
  3. split each aircraft's track into legs at sample gaps > GAP_S
  4. classify each leg by its endpoints (departure/arrival/overflight/...)
     against the metroplex airports
  5. enrich each sample: local x/y (nm) about the origin/destination airport,
     distance-to-airport, interpolated altitude/speed, STE, SPER

Usage:
    python extract_trajectories.py                 # reads data/live -> data/trajs
    python extract_trajectories.py --in data/live --out data/trajs
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

# Metroplex airports (verify coords before production use).
AIRPORTS = {  # ICAO: (lat, lon, name)
    "KDTW": (42.2125, -83.3534, "Detroit Metro"),
    "KYIP": (42.2379, -83.5329, "Willow Run"),
    "KDET": (42.4092, -83.0108, "Detroit City"),
    "CYQG": (42.2758, -82.9557, "Windsor"),
    "KTOL": (41.5869, -83.8074, "Toledo Express"),
}

GAP_S = 300          # sample gap (s) that splits one aircraft track into legs
MIN_SAMPLES = 5      # legs shorter than this are noise
AIRPORT_R_KM = 5.0   # endpoint within this range counts as "at the airport"
LINK_ALT_M = 2500.0  # ...and the endpoint must be below this (excludes en-route)
GROUND_ALT_M = 150   # never exceeded -> the leg never really flew
ALT_MISMATCH_M = 457.0  # a pressure altitude further than this (1,500 ft) from the
                       # aircraft's GNSS height is a bad report
ALT_SPIKE_M = 100.0   # ...or further than this from every neighbouring report of
ALT_RATE_MPS = 30.0   # the same aircraft within ALT_EVIDENCE_S, plus this per second
ALT_EVIDENCE_S = 90.0  # (the steepest genuine climb in this feed is 29 m/s)
ALT_OFFSET_M = 150.0  # (pressure altitude - GNSS height) moves by a few tens of metres
                      # between reports of one aircraft; a two-sided jump past this is bad
G = 9.81             # m/s^2, for STE = h + v^2/(2g)

HERE = os.path.dirname(os.path.abspath(__file__))


def dist_km(lat1, lon1, lat2, lon2):
    """Equirectangular distance; fine at metroplex scale (<1% vs haversine)."""
    return 111.32 * np.hypot(lat1 - lat2, (lon1 - lon2) * np.cos(np.radians((lat1 + lat2) / 2)))


def nearest_airport(lat, lon):
    """(icao, distance_km) of the closest airport."""
    best, bd = None, np.inf
    for icao, (al, ao, _) in AIRPORTS.items():
        d = dist_km(lat, lon, al, ao)
        if d < bd:
            best, bd = icao, d
    return best, bd


def clean_altitude(df: pd.DataFrame) -> pd.DataFrame:
    """Blank bad pressure-altitude reports, which then count as dropouts.

    A few per thousand fixes are garbage (spikes to 48,000 ft on final).
    Two kinds: a pressure altitude far from the aircraft's GNSS height, and
    one with no GNSS height to compare that disagrees with the neighbouring
    reports of the same aircraft. Ordinary reports agree with GNSS height
    within ~1,350 ft and climb or descend at well under 30 m/s.

    df must be sorted by aircraft and time. Only neighbours reported within
    ALT_EVIDENCE_S count: a report minutes later says nothing about this one.
    Fixes with a neighbour on both sides are judged first, then the ends of
    a track, so that a good last fix is not condemned merely because its
    only neighbour was garbage.
    """
    # Where both altitudes exist: an offset (pressure altitude - GNSS height)
    # that jumps away from the offsets on both sides is bad whichever altitude
    # is at fault. The pressure altitude goes only if it too disagrees with
    # both neighbours; otherwise the GNSS height is the wrong one.
    both = df.baro_altitude.notna() & df.geoaltitude.notna()
    w = df.loc[both, ["icao24", "baro_altitude"]].assign(off=(df.baro_altitude - df.geoaltitude)[both])
    g = w.groupby("icao24")
    from_side = lambda col: ((w[col] - g[col].shift()).abs() > ALT_OFFSET_M) \
        & ((w[col] - g[col].shift(-1)).abs() > ALT_OFFSET_M)
    df.loc[w.index[from_side("off") & from_side("baro_altitude")], "baro_altitude"] = np.nan

    df.loc[(df.baro_altitude - df.geoaltitude).abs() > ALT_MISMATCH_M, "baro_altitude"] = np.nan
    for interior_only in (True, False):
        v = df.loc[df.baro_altitude.notna(), ["icao24", "t", "baro_altitude"]]
        g = v.groupby("icao24")
        prev_t, prev_a = g.t.shift(), g.baro_altitude.shift()
        next_t, next_a = g.t.shift(-1), g.baro_altitude.shift(-1)
        gap = lambda tt: (v.t - tt).abs()

        def far(a, tt):                     # further from a than an aircraft can climb
            return (gap(tt) <= ALT_EVIDENCE_S) & ((v.baro_altitude - a).abs() > ALT_SPIKE_M + ALT_RATE_MPS * gap(tt))

        close = lambda tt: tt.notna() & (gap(tt) <= ALT_EVIDENCE_S)
        has_prev, has_next = close(prev_t), close(next_t)
        from_prev, from_next = far(prev_a, prev_t), far(next_a, next_t)
        if interior_only:
            bad = has_prev & has_next & from_prev & from_next
        else:                               # judged by a neighbour, and none of them agrees
            bad = (has_prev | has_next) & ~(has_prev & ~from_prev) & ~(has_next & ~from_next)
        df.loc[v.index[bad], "baro_altitude"] = np.nan
    return df


def load(paths):
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    # prefer the aircraft's own position timestamp; fall back to snapshot time
    df["t"] = df["time_position"].fillna(df["fetch_time"]).astype(float)
    df = df.drop_duplicates(subset=["icao24", "t"], keep="last")
    return clean_altitude(df.sort_values(["icao24", "t"]).reset_index(drop=True))


def split_legs(df):
    """New leg whenever an aircraft is silent for more than GAP_S."""
    gap = df.groupby("icao24")["t"].diff()
    df["leg"] = ((gap.isna()) | (gap > GAP_S)).cumsum() - 1
    return df


def classify(g):
    """Classify one leg from its endpoints -> (op_type, airport_icao)."""
    first_ap, first_d = nearest_airport(g.lat.iloc[0], g.lon.iloc[0])
    last_ap, last_d = nearest_airport(g.lat.iloc[-1], g.lon.iloc[-1])
    max_alt = np.nanmax(g.baro_altitude.values) if g.baro_altitude.notna().any() else 0.0
    # NaN endpoint altitude = unknown, typically an on-ground sample: treat as low
    alt0, alt1 = g.baro_altitude.iloc[0], g.baro_altitude.iloc[-1]
    first_near = first_d < AIRPORT_R_KM and (pd.isna(alt0) or alt0 < LINK_ALT_M)
    last_near = last_d < AIRPORT_R_KM and (pd.isna(alt1) or alt1 < LINK_ALT_M)

    if first_near and last_near and first_ap == last_ap:
        if max_alt < GROUND_ALT_M:
            return "ground", first_ap        # parked / taxiing noise (e.g. TOL)
        return "local", first_ap             # traffic pattern, closed loop
    if first_near and not last_near:
        return "departure", first_ap         # paper's departures (climb paths)
    if not first_near and last_near:
        return "arrival", last_ap            # paper's arrivals (approaches)
    return "overflight", None                # en-route, neither endpoint at apt


def enrich(g, op, ap):
    """Add local-frame coords (nm about the op airport) + paper features."""
    out = g.copy()
    alat, alon, _ = AIRPORTS[ap] if ap else (np.nan, np.nan, "")
    out["x_nm"] = (out.lon - alon) * 60.0 * np.cos(np.radians(alat))
    out["y_nm"] = (out.lat - alat) * 60.0
    out["dist_nm"] = np.hypot(out.x_nm, out.y_nm)
    # linear interpolation over the few ADS-B dropouts, per flight
    out["alt_m"] = out.baro_altitude.interpolate(limit_direction="both")
    out["spd_mps"] = out.velocity.interpolate(limit_direction="both")
    out["vs_mps"] = out.vertrate.interpolate(limit_direction="both")
    out["ste_m"] = out.alt_m + out.spd_mps ** 2 / (2 * G)   # specific total energy
    out["sper_mps"] = out.vs_mps                            # specific pot. energy rate
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=os.path.join(HERE, "..", "data", "live"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "trajs"))
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.inp, "*.parquet")))
    if not paths:
        raise SystemExit(f"no parquet files in {args.inp}")
    os.makedirs(args.out, exist_ok=True)

    df = split_legs(load(paths))

    keep, summary = [], []
    for (_, leg), g in df.groupby(["icao24", "leg"]):
        g = g.sort_values("t")
        if len(g) < MIN_SAMPLES:
            continue
        op, apt = classify(g)
        if op == "ground":
            continue
        callsign = g.callsign.dropna().bfill().ffill()
        flight_id = f"{pd.to_datetime(g.t.iloc[0], unit='s'):%Y%m%d_%H%M}_{g.icao24.iloc[0]}_{op}"
        e = enrich(g, op, apt)
        e["flight_id"], e["op"], e["airport"], e["callsign"] = flight_id, op, apt, callsign.iloc[0] if len(callsign) else ""
        keep.append(e)
        summary.append(dict(
            flight_id=flight_id, icao24=g.icao24.iloc[0], callsign=e.callsign.iloc[0],
            op=op, airport=apt, n=len(g),
            t0=pd.to_datetime(g.t.iloc[0], unit="s", utc=True),
            t1=pd.to_datetime(g.t.iloc[-1], unit="s", utc=True),
            max_alt_m=np.nanmax(g.baro_altitude.values) if g.baro_altitude.notna().any() else np.nan,
        ))

    flights = pd.concat(keep, ignore_index=True)
    summ = pd.DataFrame(summary)
    flights.to_parquet(os.path.join(args.out, "flights.parquet"), index=False)
    summ.to_csv(os.path.join(args.out, "flights_summary.csv"), index=False)

    print(f"{len(summ)} flights, {len(flights)} samples")
    if len(summ):
        print(summ.groupby(["op", "airport"], dropna=False).size().rename("flights").to_string())


if __name__ == "__main__":
    main()
