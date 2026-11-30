#!/usr/bin/env python3
"""Pull live OpenSky state vectors for the Detroit-Windsor box (Path B).

Polls GET /api/states/all with the DTW bounding box every N seconds and
writes one Parquet file per hour under ../data/live/. Each snapshot is
merged into its hour's file as it arrives, so nothing is held in memory
and a killed process (WSL shutdown) loses at most the snapshot in flight.

Credits: a box of <= 25 sq deg costs 1 credit/call; a free registered
account gets 4,000 states-credits/day -> ~4,000 calls/day (every ~21 s).
The default interval of 30 s (~2,880 credits/day) leaves headroom.

Credentials (OAuth2 client credentials - NOT your username/password):
    My OpenSky -> API clients -> create -> copy client_id + client_secret
    export OPENSKY_CLIENT_ID=... OPENSKY_CLIENT_SECRET=...

Usage:
    python pull_opensky_live.py                     # poll every 30 s
    python pull_opensky_live.py --interval 15       # near max daily budget
"""
import argparse
import os
import signal
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

# Same Detroit-Windsor box as the historical puller (2.0 x 2.5 = 5 sq deg
# -> 1 credit per call; <= 25 sq deg stays in the cheapest band).
DTW_BOUNDS = (41.2, -84.6, 43.2, -82.1)  # (lamin, lomin, lamax, lomax)

TOKEN_URL = ("https://auth.opensky-network.org/auth/realms/opensky-network/"
             "protocol/openid-connect/token")
API_URL = "https://opensky-network.org/api/states/all"

# Field order of each entry in the response's `states` array (API docs).
COLUMNS = [
    "icao24", "callsign", "origin_country", "time_position", "last_contact",
    "lon", "lat", "baro_altitude", "onground", "velocity", "heading",
    "vertrate", "sensors", "geoaltitude", "squawk", "spi",
    "position_source", "category",
]

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.normpath(os.path.join(HERE, "..", "data", "live"))


class Client:
    """OAuth2 client-credentials session; tokens expire after 30 min."""

    def __init__(self, client_id: str, client_secret: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self._token = None
        self._expires_at = 0.0

    def _fetch_token(self):
        r = requests.post(TOKEN_URL, data={
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }, timeout=30)
        r.raise_for_status()
        tok = r.json()
        self._token = tok["access_token"]
        self._expires_at = time.time() + int(tok.get("expires_in", 1800)) - 120

    def token(self) -> str:
        if self._token is None or time.time() >= self._expires_at:
            self._fetch_token()
        return self._token

    def states(self, extended: bool = True) -> pd.DataFrame:
        lamin, lomin, lamax, lomax = DTW_BOUNDS
        params = {
            "lamin": lamin, "lomin": lomin, "lamax": lamax, "lomax": lomax,
            "extended": int(extended),  # adds the aircraft category field
        }
        r = requests.get(API_URL, params=params,
                         headers={"Authorization": f"Bearer {self.token()}"},
                         timeout=30)
        if r.status_code == 401:          # token revoked/expired: refresh once
            self._fetch_token()
            return self.states(extended)
        if r.status_code == 429:          # out of credits: honor Retry-After
            wait = int(r.headers.get("X-Rate-Limit-Retry-After-Seconds", 300))
            print(f"  rate-limited, sleeping {wait}s "
                  f"(remaining: {r.headers.get('X-Rate-Limit-Remaining')})")
            time.sleep(wait)
            return self.states(extended)
        r.raise_for_status()
        data = r.json()
        rows = data.get("states") or []
        df = pd.DataFrame(rows, columns=COLUMNS[:len(rows[0]) if rows else 0])
        df["fetch_time"] = data.get("time")
        df["callsign"] = df["callsign"].str.strip()
        return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=30.0,
                    help="seconds between polls (default 30; 21.6 s = max budget)")
    ap.add_argument("--minutes", type=float, default=None,
                    help="stop and flush after this many minutes (default: run until Ctrl-C)")
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    cid, csec = os.environ.get("OPENSKY_CLIENT_ID"), os.environ.get("OPENSKY_CLIENT_SECRET")
    if not (cid and csec):
        sys.exit("Set OPENSKY_CLIENT_ID and OPENSKY_CLIENT_SECRET "
                 "(My OpenSky -> API clients).")

    os.makedirs(args.out_dir, exist_ok=True)
    client = Client(cid, csec)

    stop = False
    stop_at = time.time() + args.minutes * 60 if args.minutes else None

    def store(df):
        """Merge a snapshot into the Parquet file of its UTC hour.

        Written through on every poll and replaced atomically, so a killed
        process (e.g. a WSL shutdown) loses at most the snapshot in flight.
        Merging rather than overwriting matters at the top of the hour: a
        poll issued just after the hour rolls over can still be stamped
        21:59:58, which used to replace the whole 21:00 file with that one
        snapshot.
        """
        ts = pd.to_datetime(df["fetch_time"].iloc[0], unit="s", utc=True)
        path = os.path.join(args.out_dir, f"dtw_live_{ts:%Y%m%d_%H}.parquet")
        if os.path.exists(path):          # earlier snapshots of this hour
            df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
            df = df.drop_duplicates(subset=["icao24", "fetch_time"], keep="last")
        tmp = path + ".tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)             # never leaves a half-written file
        print(f"wrote {path} ({len(df)} rows)", flush=True)

    def handle_sigint(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, handle_sigint)

    n = 0
    while not stop and (stop_at is None or time.time() < stop_at):
        try:
            df = client.states()
            n += len(df)
            if not df.empty:
                store(df)
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}Z] "
                  f"{len(df)} aircraft in box (total {n})", flush=True)
        except requests.RequestException as e:
            print(f"  request failed: {e}", flush=True)
        time.sleep(args.interval)

    print("stopped", flush=True)


if __name__ == "__main__":
    main()
