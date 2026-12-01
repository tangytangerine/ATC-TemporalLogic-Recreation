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
  under `data/archive/`). Needs an OpenSky account with historical access.

      .venv/bin/python scripts/pull_opensky_history.py --start 2025-08-01 --stop 2025-11-01 --dry-run
      .venv/bin/python scripts/pull_opensky_history.py --start 2025-08-01 --stop 2025-11-01

- **Live feed** (only the last hour, polled every 30 s, under `data/live/`).

      export OPENSKY_CLIENT_ID=... OPENSKY_CLIENT_SECRET=...
      .venv/bin/python scripts/pull_opensky_live.py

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

- **Base learning:** 89,208 departures and arrivals with a runway, 367
  patterns, 445 models over the 89 patterns of at least 100 flights, 69,770
  flights scored. About 8 anomalies per 1,000 flights per feature at KDTW;
  the paper's tables average 5.7 (departures) and 7.8 (arrivals).
- **Incremental:** 249 runway-configuration triggers in 62 days. At the
  last scoring there are 6.6 to 17.5 anomalies per 1,000 flights.
  Departure horizontal anomalies are 8.2 against 9.6 for the nightly
  baseline, so the paper's result (11.2 to 12.5 against 3.4 to 7.2) is not
  reproduced. Of the KDTW flights replayed, 47% are scored and 37% end as
  noise (15% in the base period). New flights must lie within the
  clustering's eps of a pattern's flights to join it, and those that join
  none form new patterns only if enough like them gather within 30
  triggers.
- **Caveat:** flags on *new* flights are unreliable (34 to 118 per 1,000),
  and no flag has been checked against ground truth.

## Where it departs from the paper

- **Data.** OpenSky ADS-B at 30 s for one airport, not 5-s radar plus the
  ASPM operations dataset for the New York metroplex. Runway configurations
  are derived from the traffic.
- **Chosen where the paper is silent.** The clustering distance and eps
  (0.2 nm departures, 0.3 nm arrivals), a 30-degree cap on a pattern's
  direction span, alpha = 0.0002 for every feature, and how each update
  type is carried out. Parameter and structure updates refit on a sample of
  at most 1,000 past flights plus the new ones, so a model keeps what it
  learned. A new-pattern update keeps the existing model and sends the
  flights off to form a pattern of their own. Only the horizontal model
  can call for a new pattern.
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
about 3 GB of disk, no GPU. On 16 cores, steps 2 to 5 take roughly 1.5, 15,
2 and 5 minutes; step 1 has not been timed.
