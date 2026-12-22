# Anomaly detection in Detroit–Windsor terminal operations

A replication, on public ADS-B data, of the anomaly-detection method of
Deshmukh et al. (2021), *Temporal logic learning-based anomaly detection in
metroplex terminal airspace operations*, Transportation Research Part C 126,
103036 (`paper.pdf`). The paper learns, for each horizontal pattern of
flights, a band around the mean flight for five features (horizontal
position, altitude, speed, specific total energy and its rate), and flags
flights that leave it. The library of bands is then kept current by an
event-triggered incremental algorithm.

Each script's docstring explains its stage in full, including where it
departs from the paper.

## Setup

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

Python 3.13. Everything below runs through `.venv/bin/python`.

## Data

OpenSky aircraft states over Detroit–Windsor (KDTW and four smaller
airports), either source:

- **Historical archive** (three months, Aug–Oct 2025, one file per UTC hour
  under `data/archive/`). Needs an OpenSky account with historical access;
  see "Pulling the archive" below.

- **Live feed** (only the last hour, polled every 30 s, under `data/live/`).

      export OPENSKY_CLIENT_ID=... OPENSKY_CLIENT_SECRET=...
      .venv/bin/python scripts/pull_opensky_live.py

### Pulling the archive

`scripts/pull_opensky_history.py` fetches OpenSky's archived state vectors,
one UTC hour per query, and writes one file per hour,
`dtw_hist_<date>_<hour>.parquet`, in the live feed's columns, so the
pipeline reads either source. An hour's file appears only once that hour
is complete, and an hour whose file exists is skipped, so an interrupted
pull resumes where it stopped.

| Flag | Use | Default |
|---|---|---|
| `--start`, `--stop` | The hours to fetch, UTC. A date alone means midnight; a date with an hour must fall on a whole hour. `--stop` is exclusive and must be later. | required |
| `--bounds` | The box to fetch, as `lamin,lomin,lamax,lomax`: south, west, north and east edges in degrees. | `41.2,-84.6,43.2,-82.1` |
| `--max-altitude-m` | Keep only the vectors at or below this many metres, by barometric or geometric altitude, and those reported on the ground. | every altitude |
| `--min-interval` | Keep at most one state vector per aircraft every N seconds. `0` keeps every vector. | `30` |
| `--out` | Directory for the hourly files. | `data/archive` |
| `--force` | Fetch hours whose file already exists, replacing the file. | off |
| `--dry-run` | Show what would be fetched; fetch nothing, write nothing, do not even load pyopensky. | off |

    # what would be fetched
    .venv/bin/python scripts/pull_opensky_history.py --start 2025-08-01 --stop 2025-11-01 --dry-run
    # the three months the pipeline was built on
    .venv/bin/python scripts/pull_opensky_history.py --start 2025-08-01 --stop 2025-11-01
    # 10 nm about KDTW, at or below 900 m, every vector, in a directory of its own
    .venv/bin/python scripts/pull_opensky_history.py --start 2025-11-01 --stop 2026-03-01 \
        --bounds 42.0458,-83.5784,42.3792,-83.1284 --max-altitude-m 900 --min-interval 0 \
        --out data/final_phase

- **Queries.** Every hour is one query, whatever the flags. OpenSky allows
  each user two running queries and two queued, and asks for a query to be
  split if it runs over five minutes; the script sends one hour at a time,
  one after another.
- **Resuming.** An hour is skipped when its file exists, whatever query
  wrote it. A pull with another box or cap needs its own `--out`; with
  `--force` on `data/archive` it would replace the pipeline's files.
- **Cache.** pyopensky keeps every query result under `~/.cache/opensky`
  for 90 days. `--min-interval` thins what came back, so the same hours at
  another spacing cost no query; another box or cap is another query.
- **Credentials.** Needed only to pull, not for `--dry-run`. Historical
  access needs OpenSky's approval (My OpenSky, Request Data Access);
  pyopensky reads the account from `~/.config/pyopensky/settings.conf` or
  from `OPENSKY_USERNAME` and `OPENSKY_PASSWORD`.
- **Another box is another product.** Step 1 can read it
  (`--in data/final_phase --out data/trajs_final`), but steps 3 to 5 compare
  each flight's path over at least 20 nm, which a small box does not give
  them.

## Pipeline

| Step | Command | Writes |
|---|---|---|
| 1 | `scripts/extract_trajectories.py --in data/archive` | `data/trajs/`: one row per fix (`flights.parquet`), one per leg (`flights_summary.csv`) |
| 2 | `scripts/assign_runways.py` | `data/trajs/`: runway per flight (`flights_runways.csv`), runway configuration per 15 min (`airport_config.csv`) |
| 3 | `scripts/cluster_trajectories.py` | `data/clusters/`: pattern per flight, pattern summaries, resampled paths, one figure per airport and operation |
| 4 | `scripts/learn_models.py` | `data/models/`: the model library, robustness of every flight, anomalies per 1,000 flights, one figure per pattern |
| 5 | `scripts/incremental_learn.py` | `data/incremental/`: a time-ordered replay with the library updated at runway-configuration changes |

On the two-day live sample, step 3 needs the parameters of that sparser
data: add `--eps-departure 0.5 --eps-arrival 0.75 --max-spread 0`.

Two evaluations print tables and write nothing: `scripts/evaluate_models.py`
(flags on held-out flights, by training size) and `incremental_learn.py
--trigger daily` (the paper's baseline, updated nightly without operations
data; `--trigger none` never updates).

## Tests

Six standalone scripts, each with cases whose answers are worked out by hand:

    for t in tests/test_*.py; do .venv/bin/python "$t"; done

## What the archive gives

Anomalies are counted as the paper's tables count them: occurrences, each
separate excursion of a flight outside a model's bounds counting once, so
a flight can count several times in one feature. The share of flights
flagged (once per flight and feature) is reported beside them.

- **Base learning:** 89,208 departures and arrivals with a runway, 375
  patterns, 455 models over the 91 patterns of at least 100 flights, 69,769
  flights scored. At KDTW, 9 to 14 anomalies per 1,000 flights per feature
  (7 to 9 flights flagged per 1,000); the paper's tables average 5.7
  (departures) and 7.8 (arrivals).
- **Incremental:** 249 runway-configuration triggers in 62 days, each fired
  when its change is known, an hour after it first shows. At the last
  scoring there are 7.8 to 26.3 anomalies per 1,000 flights. Departure
  horizontal anomalies are 9.2 against 11.8 for the nightly baseline, so
  the paper's result (11.2 to 12.5 against 3.4 to 7.2) is not reproduced.
  Of the KDTW flights replayed, 45% are scored and 37% end as noise (15% in
  the base period). New flights must lie within the clustering's eps of a
  pattern's flights to join it, and those that join none form new patterns
  only if enough like them gather within 30 triggers. 1,345 flights flown
  between a change's beginning and its trigger were judged in flight under
  a configuration with no model, and are not scored.
- **Caveat:** flags on *new* flights are unreliable (42 to 159 anomalies
  per 1,000), and no flag has been checked against ground truth.

## Where it departs from the paper

- **Data.** OpenSky ADS-B at 30 s for one airport, not 5-s radar plus the
  ASPM operations dataset for the New York metroplex. Runway configurations
  are derived from the traffic, so a change is known only once it has held
  for an hour, where ASPM reports it as it happens. The replay acts on
  nothing it could not have known at the time: a trigger fires when its
  change is known, a flight is judged in flight under the configuration
  known then, and is learned from under the one it flew under once the
  trigger has made that known.
- **Chosen where the paper is silent.** The clustering distance and eps
  (0.2 nm departures, 0.3 nm arrivals), a 30-degree cap on a pattern's
  direction span, alpha = 0.0002 for every feature, and how each update
  type is carried out. Parameter and structure updates refit on a sample of
  at most 1,000 past flights plus the new ones, so a model keeps what it
  learned. A new-pattern update keeps the existing model and sends the
  flights off to form a pattern of their own. Only the horizontal model
  can call for a new pattern.
- **Band shape.** By default the upper and lower offsets from the centroid
  are piecewise linear and continuous across the breakpoints, as in the
  paper's example regions (Fig. 5); `--bands wedge` lets them jump at a
  breakpoint and `--bands constant` gives a strip of constant width per
  piece (the earlier default, still what `incremental_learn.py` uses).
  `early_detection.py` uses continuous offsets about the piecewise-linear
  fit of the centroid (`--bands`, `--center`); `docs/early_detection.md`
  compares that with constant bands. `scripts/compare_bands.py` compares the three
  on one pattern. The base-learning numbers above were produced with
  constant bands.
- **The gap ε of Eq. (3) is always 0.** The paper's tightness term grows
  linearly with the band, so widening the band to make room for a gap
  always costs more than the gap gains (see `fit_bounds` in
  `learn_models.py`).
- **Not replicated.** Departure and arrival gates, time of day, procedures
  that tie one airport's departures to a neighbour's runways, validation
  against published minimum altitudes, and models written as temporal-logic
  formulas.

## Requirements

16 GB of memory (the clustering stage peaks at 7.8 GB), several CPU cores,
about 3 GB of disk, no GPU. On 32 cores, steps 2 to 5 take roughly 1.5, 11,
2 and 10-15 minutes; step 1 has not been timed.
