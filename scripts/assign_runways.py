#!/usr/bin/env python3
"""Assign each departure/arrival flight a specific runway end.

The paper's operations dataset (ASPM) provides the operating runway per
quarter hour. ASPM excludes Windsor (CYQG), so we derive runways from the
ADS-B tracks themselves: a departure's initial climb bearing (and an
arrival's final approach bearing) is compared against every runway end's
true heading at that airport, and the aircraft's position near the runway
end breaks ties between parallel runways.

Outputs (joined to flights_summary by flight_id):
  data/trajs/flights_runways.csv   one row per flight: matched runway end,
                                   angular error, distance to end, margin
                                   over the runner-up candidate
  data/trajs/airport_config.csv    per airport & 15-min bin: dominant
                                   departure/arrival runway = the airport
                                   configuration time series, i.e. the
                                   paper's operational event triggers.

Runway-end geometry comes from the OurAirports database (ident, endpoint
lat/lon, true heading), cached at data/ref/runways.csv. Headings on both
sides are TRUE, so no magnetic correction is needed.

Usage:
    python scripts/assign_runways.py             # uses cached runways.csv
    python scripts/assign_runways.py --refresh   # re-download the database
"""
import argparse
import math
import os
import re

import pandas as pd

AIRPORTS = ["KDTW", "KYIP", "KDET", "CYQG", "KTOL"]
RUNWAYS_URL = "https://ourairports.com/data/runways.csv"

SEG_ALT_M = 1200.0   # only use climb/final fixes below this altitude
SEG_MAX_NM = 6.0     # ...and this close to the op airport (airport frame)
SEG_N = 4            # fixes per segment (30 s cadence -> ~2 min of flight)
MAX_ANG_DEG = 35.0   # reject matches with a larger angular error
NEAR_END_KM = 8.0    # matched end must be within this of the gate fix
ANG_W = 1.0          # score = ANG_W * ang_err + XT_W * cross_track_km
XT_W = 1.0           # 1 km of centerline offset scores like 1 deg of heading
MAX_XT_KM = 2.0      # reject: gate fix nowhere near the centerline

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.normpath(os.path.join(HERE, "..", "data", "ref", "runways.csv"))
TRAJ = os.path.normpath(os.path.join(HERE, "..", "data", "trajs"))


def load_runway_ends(ref: str) -> pd.DataFrame:
    """One row per physical runway end: ident, lat/lon, true heading.

    Each end also carries the opposite end's coordinates (lat2/lon2) so
    the strip's centerline is available for cross-track scoring.
    """
    cols = ["airport", "ident", "lat", "lon", "hdg_t", "lat2", "lon2"]
    rw = pd.read_csv(ref)
    rw = rw[rw.airport_ident.isin(AIRPORTS) & ~rw.closed.astype(bool)]
    le = rw.rename(columns={"airport_ident": "airport", "le_ident": "ident",
                            "le_latitude_deg": "lat", "le_longitude_deg": "lon",
                            "le_heading_degT": "hdg_t",
                            "he_latitude_deg": "lat2", "he_longitude_deg": "lon2"})
    he = rw.rename(columns={"airport_ident": "airport", "he_ident": "ident",
                            "he_latitude_deg": "lat", "he_longitude_deg": "lon",
                            "he_heading_degT": "hdg_t",
                            "le_latitude_deg": "lat2", "le_longitude_deg": "lon2"})
    return pd.concat([le[cols], he[cols]], ignore_index=True).dropna(
        subset=["lat", "lon", "hdg_t", "lat2", "lon2"])


def bearing_deg(lat1, lon1, lat2, lon2) -> float:
    """Initial great-circle bearing from point 1 toward point 2 (deg true)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = (math.cos(p1) * math.sin(p2)
         - math.sin(p1) * math.cos(p2) * math.cos(dl))
    return math.degrees(math.atan2(x, y)) % 360.0


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2)
         * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def ang_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def cross_track_km(lat0, lon0, latA, lonA, latB, lonB) -> float:
    """Distance from P0 to the infinite line through A and B (local-flat km)."""
    kx = 111.32 * math.cos(math.radians((latA + latB) / 2))  # km per deg lon
    ky = 110.57                                              # km per deg lat
    ax, ay = lonA * kx, latA * ky
    bx, by = lonB * kx, latB * ky
    px, py = lon0 * kx, lat0 * ky
    abx, aby = bx - ax, by - ay
    apx, apy = px - ax, py - ay
    return abs(abx * apy - aby * apx) / math.hypot(abx, aby)


def segment(g: pd.DataFrame, op: str) -> pd.DataFrame:
    """The low, near-airport fixes that identify the runway in use.

    Departures: first SEG_N qualifying fixes (initial climb off the
    departure end). Arrivals: last SEG_N (final approach to the landing
    end). Rely on extractor output: alt_m interpolated, dist_nm about
    the op airport.
    """
    low = g[(g.alt_m < SEG_ALT_M) & (g.dist_nm < SEG_MAX_NM)].sort_values("t")
    return low.head(SEG_N) if op == "departure" else low.tail(SEG_N)


def flight_bearing(seg: pd.DataFrame) -> float:
    """Track bearing across the segment; heading field if a single fix."""
    if len(seg) >= 2:
        f, l = seg.iloc[0], seg.iloc[-1]
        return bearing_deg(f.lat, f.lon, l.lat, l.lon)
    if len(seg) == 1 and not pd.isna(seg.iloc[0].heading):
        return float(seg.iloc[0].heading)
    return float("nan")


def assign_flight(g: pd.DataFrame, op: str, ends: pd.DataFrame):
    """Match one flight against its airport's runway ends.

    Returns (row_dict, None) or (None, reason) if unassignable. Angular
    agreement picks the runway direction. Cross-track distance to the
    strip's extended centerline breaks ties between parallel runways:
    a departure's first climb fixes and an arrival's touchdown fixes lie
    on the extended centerline of the runway actually used, so the true
    parallel shows a near-zero cross-track while its neighbor shows the
    full strip separation (endpoint distance alone is too noisy - the
    gate fix is often 1-2 km past the threshold).
    """
    seg = segment(g, op)
    brg = flight_bearing(seg)
    if seg.empty or pd.isna(brg):
        return None, "no low-altitude segment"
    gate = seg.iloc[0] if op == "departure" else seg.iloc[-1]
    cands = []
    for _, e in ends[ends.airport == g.airport.iloc[0]].iterrows():
        ang = ang_diff(brg, e.hdg_t)
        xt = cross_track_km(gate.lat, gate.lon, e.lat, e.lon, e.lat2, e.lon2)
        d_km = haversine_km(gate.lat, gate.lon, e.lat, e.lon)
        cands.append(dict(ident=e.ident, hdg=e.hdg_t, ang=ang, xt=xt,
                          d_km=d_km, score=ANG_W * ang + XT_W * xt))
    if not cands:
        return None, "no runway ends for airport"
    cands.sort(key=lambda c: c["score"])
    best = cands[0]
    if best["ang"] > MAX_ANG_DEG:
        return None, f"best angular error {best['ang']:.0f} deg"
    if best["xt"] > MAX_XT_KM:
        return None, f"gate fix {best['xt']:.1f} km off centerline"
    if best["d_km"] > NEAR_END_KM:
        return None, f"gate fix {best['d_km']:.1f} km from end"
    margin = cands[1]["score"] - best["score"] if len(cands) > 1 else 99.0
    return dict(gate_time=int(gate.t), bearing=round(brg, 1),
                runway=best["ident"], rwy_hdg=round(best["hdg"], 1),
                ang_err=round(best["ang"], 1), xtrack_km=round(best["xt"], 2),
                dist_km=round(best["d_km"], 2),
                margin=round(margin, 2), n_seg=len(seg)), None


def build_config(assign: pd.DataFrame) -> pd.DataFrame:
    """Airport configuration per 15-min bin: dominant runway per op type."""
    a = assign.dropna(subset=["runway"]).copy()
    a["bin"] = (a.gate_time // 900) * 900
    rows = []
    for (ap, b), g in a.groupby(["airport", "bin"]):
        row = dict(airport=ap,
                   bin_utc=pd.to_datetime(b, unit="s", utc=True)
                            .strftime("%Y-%m-%d %H:%M"))
        for op in ("departure", "arrival"):
            vc = g[g.op == op].runway.value_counts()
            row[f"{op}_runways"] = "|".join(f"{k}:{v}" for k, v in vc.items())
            row[f"n_{op}"] = int((g.op == op).sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["airport", "bin_utc"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true",
                    help="re-download the OurAirports runway database")
    ap.add_argument("--traj", default=TRAJ, help="directory of the trajectory stage")
    args = ap.parse_args()

    if args.refresh or not os.path.exists(REF):
        import requests
        os.makedirs(os.path.dirname(REF), exist_ok=True)
        r = requests.get(RUNWAYS_URL, timeout=120, verify=False)
        r.raise_for_status()
        open(REF, "wb").write(r.content)
        print(f"cached runway database -> {REF} ({len(r.content) // 1024} KB)")
    ends = load_runway_ends(REF)
    print(f"runway ends loaded: {len(ends)} across "
          f"{ends.airport.nunique()} airports")

    summ = pd.read_csv(os.path.join(args.traj, "flights_summary.csv"))
    summ = summ[summ.op.isin(["departure", "arrival"])]
    flights = pd.read_parquet(os.path.join(args.traj, "flights.parquet"),
                              columns=["flight_id", "t", "lat", "lon", "alt_m", "dist_nm", "heading", "airport"])
    by_id = {fid: g for fid, g in flights[flights.flight_id.isin(summ.flight_id)]
             .groupby("flight_id", sort=False)}        # indexed once: a lookup per flight, not a scan

    rows, unassigned = [], {}
    for _, s in summ.iterrows():
        res, why = assign_flight(by_id[s.flight_id], s.op, ends)
        if res is None:
            kind = re.sub(r"[\d.]+", "#", why)          # the kind of reason, without its measured value
            unassigned[kind] = unassigned.get(kind, 0) + 1
            continue
        rows.append(dict(flight_id=s.flight_id, icao24=s.icao24,
                         callsign=s.callsign, op=s.op, airport=s.airport,
                         **res))
    assign = pd.DataFrame(rows)
    assign.to_csv(os.path.join(args.traj, "flights_runways.csv"), index=False)

    for why, n in sorted(unassigned.items(), key=lambda kv: -kv[1]):
        print(f"  unassigned: {n} flights, {why}")

    if assign.empty:
        print("no flights assigned; nothing else to do")
        return
    config = build_config(assign)
    config.to_csv(os.path.join(args.traj, "airport_config.csv"), index=False)

    print(f"\nassigned {len(assign)}/{len(summ)} flights")
    ok = assign[assign.runway.notna()]
    print(ok.groupby(["airport", "op", "runway"]).size()
            .rename("flights").to_string())
    print(f"\nmatch quality: median ang err "
          f"{ok.ang_err.median():.0f} deg, median x-track "
          f"{ok.xtrack_km.median():.2f} km, median margin "
          f"{ok.margin.median():.1f}")
    print(f"\nwrote {os.path.join(args.traj, 'flights_runways.csv')}")
    print(f"     {os.path.join(args.traj, 'airport_config.csv')}")


if __name__ == "__main__":
    main()
