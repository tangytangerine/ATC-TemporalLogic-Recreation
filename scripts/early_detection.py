#!/usr/bin/env python3
"""Early anomaly detection: at each ADS-B report, the probability that a flight
will leave the safe region of its pattern's temporal-logic formula before it
reaches the end of the pattern.

In short:

  specification  the base method's STL formula per pattern, phi_p = AND_f
                 G_{u in D_f} (c_f - w_lo <= s_f <= c_f + w_up), learned here
                 by learn_models.pattern_models on the training flights only.
                 By default c_f is the piecewise-linear fit of the centroid and
                 the offsets are continuous piecewise linear (--bands, --center)
  aircraft model a 3-DOF point mass flown closed loop along the pattern,
                 linearised about the pattern's mean flight and discretised
                 on the 0.5-nm path grid: the standardised deviation
                 z = (y - mu(u)) / sigma(u) of y = (lateral offset, altitude,
                 ground speed) follows z_{k+1} = A1 z_k + A2 z_{k-1} + eps_k
  predictor      P_j = Pr(rho(phi_p, s) < 0 | reports 1..j), by Monte Carlo:
                 continuations of the observed prefix are simulated from the
                 model, the five features are computed from them with the base
                 method's own operators, and the formula is evaluated on the
                 whole joined trajectory. P_j = 1 once the prefix has left the
                 band (the formula is an "always": violation is final).
  alarm          A_j = [P_j >= theta]

Baselines, computed at the same instants: the base method run online
(reactive: alarm once the observed prefix has left a band), dead reckoning
(each channel extrapolated in a straight line over 1.5, 3 or 6 nm), the
open-loop point mass (random-walk controls, z_{k+1} = 2 z_k - z_{k-1} + eps)
and the closed-loop model started from its stationary distribution rather
than the observed state (stateless).

Real time: at report j only reports 1..j are used. Departures are measured
from the runway end as in the base method (known from the first report);
arrivals, whose offline u needs the last report, get u from the projection of
the latest report on the pattern's mean path, the prefix re-anchored on it.

Train/evaluation split by date: bands and dynamics are learned from the
flights before --train-end, predictions are made for the flights from
--eval-start to --eval-end, and their ground truth is the base method's
verdict on the whole flight against the training bands.

Outputs (in --out):
  decisions.parquet   one row per flight and report: probabilities, baselines
  flights.csv         one row per evaluated flight: ground truth per feature,
                      robustness, time and place of the first excursion
  dynamics.json       the fitted aircraft model of every pattern, with its
                      damping, natural frequency and residual diagnostics
  library_train.json  the bands learned from the training flights

Usage:
  python scripts/early_detection.py --train-end 2025-09-21 --eval-start 2025-09-21 \\
      --eval-end 2025-10-01 --out data/rerun/early/val
  python scripts/early_detection.py --train-end 2025-10-01 --eval-start 2025-10-01 \\
      --eval-end 2025-11-01 --out data/rerun/early/test
  python scripts/early_detection.py --analyze data/rerun/early/test --val data/rerun/early/val
"""
import argparse
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one process per pattern: BLAS threads on top only compete for the cores

import numpy as np                   # noqa: E402
import pandas as pd                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import learn_models as lm            # noqa: E402
import cluster_trajectories as ct    # noqa: E402

FEATURES = lm.FEATURES               # horizontal, altitude, speed, STE, SPER
TOL = lm.TOL
G = lm.G
W = lm.SPER_WINDOW                   # SPER window, grid points either side
N_SAMPLES = 500
BANDS, CENTER = "continuous", "piecewise"    # the band model monitored (learn_models.fit_model)
DR_HORIZONS = (3, 6, 12)             # dead-reckoning horizons, grid points (1.5, 3, 6 nm)
MIN_COUNT = 10                       # flights needed at a grid point for its mean and spread
DATA = os.path.normpath(os.path.join(HERE, "..", "data", "rerun"))


# ----------------------------------------------------------------------------- specification

class Spec:
    """A pattern's STL formula on the path grid: absolute lower and upper bounds
    of every feature (NaN outside the feature's domain), and the mean path the
    lateral offset is measured from."""

    def __init__(self, models, grid, op, end):
        self.pid = models["horizontal"]["pattern_id"]
        self.op, self.end, self.u = op, end, np.asarray(grid, float)
        M = len(grid)
        self.lo = np.full((len(FEATURES), M), np.nan)
        self.up = np.full((len(FEATURES), M), np.nan)
        for i, f in enumerate(FEATURES):
            m = models[f]
            idx = self.index(m["u"])
            c = np.asarray(m["center"])
            self.lo[i, idx] = c - np.asarray(m["w_lo"])
            self.up[i, idx] = c + np.asarray(m["w_up"])
        h = models["horizontal"]
        self.pidx = self.index(h["path"]["u"])
        self.pu = np.asarray(h["path"]["u"], float)
        self.px, self.py = np.asarray(h["path"]["x"], float), np.asarray(h["path"]["y"], float)
        self.pieces = lm.piece_indices(h)
        dom = np.flatnonzero(np.isfinite(self.lo).any(0))
        self.dom = (int(dom[0]), int(dom[-1]))
        # flight order: departures fly up the grid, arrivals down it
        self.order = np.arange(M) if op == "departure" else np.arange(M)[::-1]
        self.pos = np.argsort(self.order)            # grid index -> position in flight order
        self.end_pos = int(self.pos[self.dom[1]] if op == "departure" else self.pos[self.dom[0]])
        # continuations run to the end of the grid: the SPER window at the bands' last points
        # then sees the same neighbours as in the offline series
        self.sim_end = M - 1

    def index(self, us):
        return np.searchsorted(np.round(self.u, 3), np.round(np.asarray(us, float), 3))


def lateral(spec, X, Y):
    """Lateral offset (nm, + left of the direction of flight) from the mean path, on the grid."""
    X, Y = np.atleast_2d(X), np.atleast_2d(Y)
    e = np.full(X.shape, np.nan)
    e[:, spec.pidx] = lm.cross_track(X[:, spec.pidx], Y[:, spec.pidx], spec.px, spec.py, spec.pieces)
    return e


def features(e, h, V, u, op, first, last):
    """The five features from the three channels, (5, n, M), with the base method's
    operators (learn_models.feature_table): STE = h + V^2/2g and SPER = altitude
    slope over +-W grid points times ground speed, the window clipped to the
    flight's points first..last (grid indices, ascending)."""
    e, h, V = np.atleast_2d(e), np.atleast_2d(h), np.atleast_2d(V)
    idx = np.arange(first, last + 1)
    lo, hi = np.maximum(idx - W, first), np.minimum(idx + W, last)
    ok = hi > lo
    i, a, b = idx[ok], lo[ok], hi[ok]
    sper = np.full(h.shape, np.nan)
    sper[:, i] = (h[:, b] - h[:, a]) / (u[b] - u[a]) * V[:, i] / 1852.0
    if op == "arrival":
        sper = -sper                      # u counts down along an arrival
    return np.stack([e, h, V, h + V ** 2 / (2 * G), sper])


def margins(spec, F):
    """Signed distance inside the band at every point, (5, n, M); +inf where undefined."""
    with np.errstate(invalid="ignore"):
        m = np.minimum(spec.up[:, None, :] - F, F - spec.lo[:, None, :])
    return np.where(np.isfinite(m), m, np.inf)


# ----------------------------------------------------------------------------- aircraft model

def channel_stats(Y):
    """Pointwise mean and spread of each channel, (3, M), from (3, n, M) training series.
    Spread smoothed over +-1 nm; points with too few flights take the nearest value."""
    cnt = np.isfinite(Y).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nansum(Y, 1) / cnt
        var = np.nansum((Y - mu[:, None, :]) ** 2, 1) / np.maximum(cnt - 1, 1)
    sig = np.sqrt(var)
    for c in range(3):
        ok = cnt[c] >= MIN_COUNT
        if not ok.any():
            raise ValueError("a channel has no grid point with enough flights")
        j = np.flatnonzero(ok)
        near = j[np.clip(np.searchsorted(j, np.arange(Y.shape[2])), 0, len(j) - 1)]
        near = np.where(ok, np.arange(Y.shape[2]), near)
        mu[c], sig[c] = mu[c, near], sig[c, near]
        k = np.ones(5) / 5
        pad = np.r_[np.full(2, sig[c, 0]), sig[c], np.full(2, sig[c, -1])]
        sig[c] = np.convolve(pad, k, mode="valid")
        sig[c] = np.maximum(sig[c], 1e-3 * max(np.median(sig[c]), 1e-9))
    return mu, sig


class Marginal:
    """Static map between a channel's standardised deviation and a latent N(0, 1) variable,
    per grid point: the empirical quantile function of the training flights (pooled
    over +-1 nm), with straight-line extension beyond the outermost quantiles. With
    identity=True it is the identity (Gaussian deviations)."""

    LATENT = np.linspace(-2.75, 2.75, 45)          # latent knots (uniform)

    def __init__(self, Zraw=None, identity=False):
        from scipy.stats import norm
        self.identity = identity
        if identity:
            return
        d, n, M = Zraw.shape
        probs = norm.cdf(self.LATENT)
        self.knots = np.tile(self.LATENT, (d, M, 1))
        for c in range(d):
            for g in range(M):
                v = Zraw[c, :, max(0, g - 2): g + 3].ravel()
                v = v[np.isfinite(v)]
                if len(v) < 30:
                    continue
                q = np.quantile(v, probs)
                q = q + np.arange(len(q)) * 1e-9                 # strictly increasing
                self.knots[c, g] = q

    def to_latent(self, c, g, x):
        """x: values of channel c at grid indices g (broadcast to x's shape)."""
        if self.identity:
            return np.asarray(x, float)
        x = np.asarray(x, float)
        g = np.broadcast_to(np.asarray(g), x.shape)
        out = np.full(x.shape, np.nan)
        L, dl = self.LATENT, self.LATENT[1] - self.LATENT[0]
        fin = np.isfinite(x)
        for gg in np.unique(g[fin]):
            sel = fin & (g == gg)
            q = self.knots[c, gg]
            xs = x[sel]
            i = np.clip(np.searchsorted(q, xs) - 1, 0, len(q) - 2)
            z = L[i] + (xs - q[i]) / (q[i + 1] - q[i]) * dl
            # beyond the outermost quantiles: unit slope (Gaussian tails in standardised
            # units), so a value just outside the training range stays a moderate latent
            z = np.where(xs < q[0], L[0] + (xs - q[0]), z)
            z = np.where(xs > q[-1], L[-1] + (xs - q[-1]), z)
            out[sel] = z
        return out

    def from_latent(self, z, g):
        """z: (N, K, 3) latent values at grid indices g (K,) -> standardised deviations."""
        if self.identity:
            return z
        L, dl = self.LATENT, self.LATENT[1] - self.LATENT[0]
        pos = (z - L[0]) / dl
        i = np.clip(np.floor(pos).astype(int), 0, len(L) - 2)
        frac = pos - i
        out = np.empty_like(z)
        for c in range(z.shape[2]):
            q = self.knots[c][g]                              # (K, knots)
            ii = i[:, :, c]
            lo = np.take_along_axis(q[None].repeat(z.shape[0], 0), ii[..., None], 2)[..., 0]
            hi = np.take_along_axis(q[None].repeat(z.shape[0], 0), ii[..., None] + 1, 2)[..., 0]
            x = lo + frac[:, :, c] * (hi - lo)
            q0, q1 = q[None, :, 0], q[None, :, -1]
            zc = z[:, :, c]
            x = np.where(zc < L[0], q0 + (zc - L[0]), x)
            x = np.where(zc > L[-1], q1 + (zc - L[-1]), x)
            out[:, :, c] = x
        return out


class Dynamics:
    """The aircraft model of one pattern, in flight order k = 0..M-1:

        y_k = mu_k + sig_k * m_k(zeta_k)                       (standardisation, envelope map)
        zeta_{k+1} = A_{k,1} zeta_k + ... + A_{k,p} zeta_{k-p+1} + eps_k,  eps_k ~ N(0, Q_k)

    p = 2 is the linearised closed-loop point mass. The gains A_k and noise Q_k are those 
    of the linearisation along the path (C(u), K(u), B(u)); they are fitted by local least 
    squares within +-h grid points of k (h = 0: one fit for the whole path). m is the identity 
    or the empirical envelope map. A_glob, Q_glob is the path-wide fit, reported as the model's 
    physical summary.
    """

    def __init__(self, mu, sig, marg, A, Q, resid, kind, A_glob, Q_glob, Sc, local):
        self.mu, self.sig, self.marg, self.A, self.Q = mu, sig, marg, A, Q
        self.resid, self.kind, self.local = resid, kind, local
        self.A_glob, self.Q_glob, self.Sc = A_glob, Q_glob, Sc
        self.p = A.shape[2] // 3
        self.L = np.linalg.cholesky(Q + 1e-10 * np.eye(3))
        self.Lg = np.linalg.cholesky(Q_glob + 1e-10 * np.eye(3))
        d, p = 3, self.p
        C = np.zeros((d * p, d * p))
        C[:d] = A_glob
        C[d:, :-d] = np.eye(d * (p - 1))
        self.rho = float(np.max(np.abs(np.linalg.eigvals(C))))
        self.monotone = False

    @property
    def A_list(self):
        return [self.A_glob[:, 3 * i: 3 * i + 3] for i in range(self.p)]

    def latent(self, Y, idx):
        """Channels Y (3, K) at grid indices idx -> latent (3, K)."""
        Zr = (Y - self.mu[:, idx]) / self.sig[:, idx]
        return np.stack([self.marg.to_latent(c, idx, Zr[c]) for c in range(3)])

    def to_json(self):
        return dict(kind=self.kind, order=self.p, local_halfwidth=self.local, A=self.A_glob.tolist(),
                    Q=self.Q_glob.tolist(), spectral_radius=self.rho, envelope_map=not self.marg.identity,
                    vertical_limit=bool(self.monotone))


def transitions(Z, p=2):
    """Rows (z_{k+1}, [z_k, ..., z_{k-p+1}], k) of every flight, all finite. Z: (n, M, 3), flight order."""
    n, M, _ = Z.shape
    y = Z[:, p:]
    lags = [Z[:, p - 1 - i: M - 1 - i] for i in range(p)]
    ok = np.isfinite(y).all(2)
    for l_ in lags:
        ok &= np.isfinite(l_).all(2)
    k = np.broadcast_to(np.arange(p - 1, M - 1), (n, M - p))
    return y[ok], np.concatenate([l_[ok] for l_ in lags], 1), k[ok]


def standardised(Y, mu, sig, order, copula):
    Zr = (Y - mu[:, None, :]) / sig[:, None, :]
    marg = Marginal(Zr, identity=not copula)
    gidx = np.broadcast_to(np.arange(Zr.shape[2]), Zr.shape[1:])
    Zl = np.stack([marg.to_latent(c, gidx, Zr[c]) for c in range(3)])
    return Zl.transpose(1, 2, 0)[:, order], marg


def state_covariances(Z, p):
    """Per flight-order position k, the covariance of the state (z_k, ..., z_{k-p+1})
    across training flights, pooled over k-2..k+2. Used to draw lags not observed yet."""
    n, M, d = Z.shape
    S = np.zeros((M, d * p, d * p))
    st = np.full((n, M, d * p), np.nan)
    for i in range(p):
        st[:, i:, d * i: d * i + d] = Z[:, : M - i]
    for k in range(M):
        v = st[:, max(0, k - 2): k + 3].reshape(-1, d * p)
        v = v[np.isfinite(v).all(1)]
        S[k] = np.cov(v.T) if len(v) > 3 * d * p else np.eye(d * p)
    return S


def fit_var(Z, mu, sig, marg, p=2, local=10):
    """Least-squares VAR(p) on latent deviations Z (n, M, 3) in flight order, locally
    within +-local grid points of each position (0: one fit for the whole path)."""
    y, X, k = transitions(Z, p)
    M = Z.shape[1]
    Bg, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ Bg
    Qg = np.cov(resid.T)
    A = np.repeat(Bg.T[None], M, 0)
    Q = np.repeat(Qg[None], M, 0)
    if local:
        need = 30 * 3 * p
        for j in range(M):
            h = local
            sel = np.abs(k - j) <= h
            while sel.sum() < need and h < M:
                h += 2
                sel = np.abs(k - j) <= h
            if sel.sum() < need:
                continue
            B, *_ = np.linalg.lstsq(X[sel], y[sel], rcond=None)
            A[j], Q[j] = B.T, np.cov((y[sel] - X[sel] @ B).T)
    return Dynamics(mu, sig, marg, A, Q, resid, "closed loop", Bg.T, Qg, state_covariances(Z, p), local)


def fit_random_walk(Z, mu, sig, marg):
    """The open-loop point mass: controls a random walk, z_{k+1} = 2 z_k - z_{k-1} + eps."""
    y, X, k = transitions(Z, 2)
    resid = y - 2 * X[:, :3] + X[:, 3:]
    M = Z.shape[1]
    Ag = np.hstack([2 * np.eye(3), -np.eye(3)])
    Qg = np.cov(resid.T)
    return Dynamics(mu, sig, marg, np.repeat(Ag[None], M, 0), np.repeat(Qg[None], M, 0), resid,
                    "open loop", Ag, Qg, state_covariances(Z, 2), 0)


def physical(dyn, step=0.5):
    """Per channel, from its own AR part of the path-wide fit: the dominant pole as a
    continuous-time mode (decay length, wavelength, damping ratio). For p = 2 these are
    the closed-loop point mass's zeta and natural wavelength: a1 = 2 exp(-zeta w D)
    cos(w_d D), a2 = -exp(-2 zeta w D)."""
    out = {}
    for c, name in enumerate(("lateral", "altitude", "speed")):
        coef = [a[c, c] for a in dyn.A_list]
        r = np.roots(np.r_[1.0, -np.array(coef)])
        lam = r[np.argmax(np.abs(r))]
        if abs(lam) >= 1 or abs(lam) == 0:
            out[name] = dict(zeta=np.nan, wavelength_nm=np.nan, decay_nm=np.nan)
            continue
        s_ = np.log(complex(lam)) / step
        wn = abs(s_)
        out[name] = dict(zeta=float(-s_.real / wn), wavelength_nm=float(2 * np.pi / wn) if wn > 0 else np.inf,
                         decay_nm=float(-1 / s_.real))
    return out


class Predictor:
    """Monte Carlo estimate of P(leave the safe region | prefix) for one pattern and one model.

    Continuations are simulated by the model's recursion from the state at the last
    observed point, with innovations drawn once (common random numbers for every
    instant and flight). Lags before the first observed point are drawn from the
    training flights' state distribution at that point, conditioned on the observed
    lags; stateless=True draws the whole state that way, ignoring the observations.
    """

    def __init__(self, spec, dyn, n=N_SAMPLES, seed=0, innovations="gaussian", stateless=False):
        self.spec, self.dyn, self.n, self.stateless = spec, dyn, n, stateless
        M, d, p = len(spec.u), 3, dyn.p
        rng = np.random.default_rng(seed)
        if innovations == "bootstrap":
            white = dyn.resid @ np.linalg.inv(dyn.Lg).T            # whitened residual pool
            self.w = white[rng.integers(0, len(white), size=(n, M))]
        else:
            self.w = rng.standard_normal((n, M, d))
        self.xi = rng.standard_normal((n, d * p))

    def states(self, Yp, p0, pk):
        """(N, 3p) initial states: observed lags fixed, the others sampled conditionally."""
        sp, dyn, d = self.spec, self.dyn, 3
        s = np.full(d * dyn.p, np.nan)
        if not self.stateless:
            ks = [pk - i for i in range(dyn.p) if pk - i >= p0]
            idx = sp.order[ks]
            lat = dyn.latent(Yp[:, idx], idx)
            for i in range(len(ks)):
                s[d * i: d * i + d] = lat[:, i]
        obs = np.isfinite(s)
        if obs.all():
            return np.broadcast_to(s, (self.n, len(s)))
        P = dyn.Sc[pk]
        o, m = np.flatnonzero(obs), np.flatnonzero(~obs)
        out = np.empty((self.n, len(s)))
        if len(o):
            K = np.linalg.solve(P[np.ix_(o, o)] + 1e-9 * np.eye(len(o)), P[np.ix_(o, m)]).T
            mean = K @ s[o]
            cov = P[np.ix_(m, m)] - K @ P[np.ix_(o, m)]
            out[:, o] = s[o]
        else:
            mean, cov = np.zeros(len(m)), P[np.ix_(m, m)]
        w, V = np.linalg.eigh((cov + cov.T) / 2)
        out[:, m] = mean + (self.xi[:, : len(m)] * np.sqrt(np.clip(w, 0, None))) @ V.T
        return out

    def continuation(self, Yp, p0, pk):
        """(N, 3, M) channels: the observed prefix joined to N simulated continuations."""
        sp, dyn, d = self.spec, self.dyn, 3
        fut = sp.order[pk + 1: sp.sim_end + 1]
        K = len(fut)
        comp = np.broadcast_to(Yp, (self.n,) + Yp.shape).copy()
        if K:
            S = np.array(self.states(Yp, p0, pk))
            Zf = np.empty((self.n, K, d))
            for m in range(K):
                k = pk + m
                z = S @ dyn.A[k].T + self.w[:, m] @ dyn.L[k].T
                Zf[:, m] = z
                S = np.concatenate([z, S[:, :-d]], 1) if dyn.p > 1 else z
            Zr = dyn.marg.from_latent(Zf, fut)
            comp[:, :, fut] = (dyn.mu[:, fut].T[None] + dyn.sig[:, fut].T[None] * Zr).transpose(0, 2, 1)
            if dyn.monotone:
                # vertical control limit: departures climb or hold, arrivals descend or hold
                # (gamma >= 0, resp. <= 0): project the simulated altitude onto that set
                h = comp[:, 1, sp.order[pk: sp.sim_end + 1]]
                acc = np.fmax.accumulate if sp.op == "departure" else np.fmin.accumulate   # NaN-safe
                comp[:, 1, sp.order[pk + 1: sp.sim_end + 1]] = acc(h, axis=1)[:, 1:]
        return comp

    def predict(self, Yp, p0, pk):
        """P(each feature leaves its band), (5,), and P(any does), from the prefix at
        flight-order positions p0..pk of Yp (3, M)."""
        sp = self.spec
        comp = self.continuation(Yp, p0, pk)
        cov = sp.order[[p0, max(pk, sp.sim_end)]]
        F = features(comp[:, 0], comp[:, 1], comp[:, 2], sp.u, sp.op, cov.min(), cov.max())
        viol = margins(sp, F).min(2) < -TOL                # (5, N)
        return viol.mean(1), float(viol.any(0).mean())


def observed_check(spec, Yp, p0, pk):
    """Has the observed prefix already left a band? Per feature, (5,) bool, and the
    smallest band-normalised margin. SPER's last W points need reports not yet
    received, so they are left out."""
    idx = spec.order[p0: pk + 1]
    F = features(Yp[0][None], Yp[1][None], Yp[2][None], spec.u, spec.op, idx.min(), idx.max())
    m = margins(spec, F)[:, 0]
    keep = np.zeros(len(spec.u), bool)
    keep[idx] = True
    m[:, ~keep] = np.inf
    m[4, spec.order[max(p0, pk - W + 1): pk + 1]] = np.inf
    return m.min(1) < -TOL


def dead_reckoning(spec, Yp, p0, pk, H):
    """Controls frozen: each channel extrapolated linearly from its last two points over H
    grid points. Returns (violates within prefix + horizon, score = -smallest
    band-normalised margin there)."""
    end = min(pk + H, spec.end_pos)
    fut = spec.order[pk + 1: end + 1]
    Y = Yp.copy()
    i1, i0 = spec.order[pk], spec.order[pk - 1]
    slope = np.nan_to_num(Yp[:, i1] - Yp[:, i0])
    for m, g in enumerate(fut, 1):
        Y[:, g] = Yp[:, i1] + m * slope
    idx = spec.order[p0: end + 1]
    F = features(Y[0][None], Y[1][None], Y[2][None], spec.u, spec.op, idx.min(), idx.max())
    mg = margins(spec, F)[:, 0]
    keep = np.zeros(len(spec.u), bool)
    keep[idx] = True
    mg[:, ~keep] = np.inf
    width = spec.up - spec.lo
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.where(np.isfinite(mg) & (width > 0), mg / width, np.inf)
    return bool((mg.min(1) < -TOL).any()), float(-norm.min())


# ----------------------------------------------------------------------------- real-time frame

def project(spec, x, y, lo=None, hi=None):
    """u of the point of the mean path nearest (x, y), searching segments whose u lies in
    [lo, hi]; also whether it fell on an end of the path (the aircraft is beyond it)."""
    pu, px, py = spec.pu, spec.px, spec.py
    seg = np.arange(len(pu) - 1)
    if lo is not None:
        sel = seg[(pu[1:] >= lo) & (pu[:-1] <= hi)]
        seg = sel if len(sel) else seg
    ax, ay = px[seg], py[seg]
    bx, by = px[seg + 1] - ax, py[seg + 1] - ay
    L2 = np.maximum(bx * bx + by * by, 1e-12)
    t = np.clip(((x - ax) * bx + (y - ay) * by) / L2, 0, 1)
    d = np.hypot(ax + t * bx - x, ay + t * by - y)
    k = int(np.argmin(d))
    u = pu[seg[k]] + t[k] * (pu[seg[k] + 1] - pu[seg[k]])
    at_end = (seg[k] == len(pu) - 2 and t[k] >= 1) or (seg[k] == 0 and t[k] <= 0)
    return float(u), bool(at_end), float(d[k])


def decisions(spec, fx):
    """Yield (j, tau_j, Yp, p0, pk) for each report j at which a prediction is made, using
    reports 1..j only. fx: the flight's reports sorted by time (t, x_nm, y_nm, alt_m,
    spd_mps). Yp: (3, M) lateral offset, altitude and speed on the grid, NaN outside
    the prefix; p0..pk: the prefix's positions in flight order."""
    x, y, h, V, t = (fx[c].to_numpy(float) for c in ("x_nm", "y_nm", "alt_m", "spd_mps", "t"))
    ell = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    grid, M = spec.u, len(spec.u)
    if spec.op == "departure":
        ex, ey, hdg = spec.end
        along0 = (x[0] - ex) * math.sin(math.radians(hdg)) + (y[0] - ey) * math.cos(math.radians(hdg))
        u_all = ell + along0                       # = anchored_path: distance from the runway end
    u_prev = None
    for j in range(1, len(t)):
        if spec.op == "departure":
            u = u_all[: j + 1]
            lo_u, hi_u = u[0], u[j]
        else:
            if u_prev is None:
                uj, at_end, dist = project(spec, x[j], y[j])
            else:
                guess = u_prev - (ell[j] - ell[j - 1])
                uj, at_end, dist = project(spec, x[j], y[j], guess - 2.0, guess + 2.0)
            if at_end:
                if uj <= spec.pu[0] + 1e-9 and u_prev is not None:
                    break                          # past the near end: the pattern is over
                continue                           # not yet in the window
            u_prev = uj
            u = uj + ell[j] - ell[: j + 1]
            lo_u, hi_u = u[j], u[0]
        inside = (grid >= lo_u - 1e-9) & (grid <= hi_u + 1e-9)
        if inside.sum() < 2:
            continue
        gi = np.flatnonzero(inside)
        o = np.argsort(u, kind="stable")
        us = u[o]
        Yp = np.full((3, M), np.nan)
        X = np.full(M, np.nan)
        Yg = np.full(M, np.nan)
        X[gi] = np.interp(grid[gi], us, x[o])
        Yg[gi] = np.interp(grid[gi], us, y[o])
        Yp[0] = lateral(spec, X, Yg)[0]
        Yp[1, gi] = np.interp(grid[gi], us, h[o])
        Yp[2, gi] = np.interp(grid[gi], us, V[o])
        pos = spec.pos[gi]
        p0, pk = int(pos.min()), int(pos.max())
        if pk >= spec.end_pos:
            break                                  # nothing of the pattern left to predict
        if pk < 1 or not (spec.dom[0] <= spec.order[pk] <= spec.dom[1]):
            continue
        yield j, t[j], Yp, p0, pk


# ----------------------------------------------------------------------------- per pattern

_G = {}


def offline_truth(spec, tab_f, path_t):
    """Ground truth of one flight from its offline series: robustness per feature, verdict,
    and time and place of the first excursion (flight order)."""
    M = len(spec.u)
    idx = spec.index(tab_f.u_nm.to_numpy())
    S = np.full((5, M), np.nan)
    X, Y = np.full(M, np.nan), np.full(M, np.nan)
    X[idx], Y[idx] = tab_f.x_nm.to_numpy(), tab_f.y_nm.to_numpy()
    S[0] = lateral(spec, X, Y)[0]
    for i, f in enumerate(FEATURES[1:], 1):
        S[i, idx] = tab_f[f].to_numpy()
    m = margins(spec, S[:, None, :])[:, 0]
    r = m.min(1)
    out = {}
    tt = np.full(M, np.nan)
    tt[idx] = path_t
    first_any = (np.inf, None)
    for i, f in enumerate(FEATURES):
        bad = np.flatnonzero((m[i] < -TOL)[spec.order])
        out[f"r_{f}"] = float(r[i]) if np.isfinite(r[i]) else np.nan
        out[f"label_{f}"] = bool(len(bad))
        if len(bad):
            g = spec.order[bad[0]]
            out[f"t_viol_{f}"] = float(tt[g])
            if tt[g] < first_any[0]:
                first_any = (float(tt[g]), float(spec.u[g]))
        else:
            out[f"t_viol_{f}"] = np.nan
    out["label_any"] = any(out[f"label_{f}"] for f in FEATURES)
    out["t_viol_any"] = first_any[0] if first_any[1] is not None else np.nan
    out["u_viol_any"] = first_any[1] if first_any[1] is not None else np.nan
    return out


def process_pattern(pid):
    g = _G
    t0 = time.time()
    fc_p = g["fc"][g["fc"].pattern_id == pid]
    train_ids = fc_p.flight_id[fc_p.day < g["train_end"]].tolist()
    eval_ids = fc_p.flight_id[(fc_p.day >= g["eval_start"]) & (fc_p.day < g["eval_end"])].tolist()
    if len(train_ids) < lm.MIN_FLIGHTS or not eval_ids:
        return None
    tab, pos = g["tab"], g["tab_pos"]
    t_train = tab.iloc[np.concatenate([pos[f] for f in train_ids])]
    models = lm.pattern_models(pid, t_train, g["grid"], g["alpha"], bands=g["bands"], center=g["center"])
    for m in models.values():                       # keep the library small
        for k in ("r", "at", "anomalous", "occurrences", "r_hat", "flight_ids"):
            m.pop(k, None)
    row = fc_p.iloc[0]
    spec = Spec(models, g["grid"], row.op, g["ends"][(row.airport, row.runway)])
    M = len(spec.u)

    # channel series of the training flights, offline frame
    def channels(ids):
        Y = np.full((3, len(ids), M), np.nan)
        for n_, f in enumerate(ids):
            tf = tab.iloc[pos[f]]
            idx = spec.index(tf.u_nm.to_numpy())
            X, Yy = np.full(M, np.nan), np.full(M, np.nan)
            X[idx], Yy[idx] = tf.x_nm.to_numpy(), tf.y_nm.to_numpy()
            Y[0, n_] = lateral(spec, X, Yy)[0]
            Y[1, n_, idx] = tf.altitude.to_numpy()
            Y[2, n_, idx] = tf.speed.to_numpy()
        return Y

    Ytr = channels(train_ids)
    mu, sig = channel_stats(Ytr)
    Z, marg = standardised(Ytr, mu, sig, spec.order, g["copula"])
    var = fit_var(Z, mu, sig, marg, g["order"], g["local"])
    var.monotone = g["monotone"]
    preds = dict(prop=Predictor(spec, var, g["n"], seed=1))
    if g["baselines"]:
        Zg, ident = standardised(Ytr, mu, sig, spec.order, False)
        rw = fit_random_walk(Zg, mu, sig, ident)
        rw.monotone = g["monotone"]
        preds.update(boot=Predictor(spec, var, g["n"], seed=1, innovations="bootstrap"),
                     rw=Predictor(spec, rw, g["n"], seed=1),
                     stateless=Predictor(spec, var, g["n"], seed=1, stateless=True))

    # one-step-ahead residuals on the evaluation flights (offline frame, latent space)
    Yev = channels(eval_ids)
    Zev, _ = standardised(Yev, mu, sig, spec.order, False)
    if g["copula"]:
        Zr = ((Yev - mu[:, None, :]) / sig[:, None, :])
        gidx = np.broadcast_to(np.arange(Zr.shape[2]), Zr.shape[1:])
        Zev = np.stack([marg.to_latent(c, gidx, Zr[c]) for c in range(3)]).transpose(1, 2, 0)[:, spec.order]
    y, X, kk = transitions(Zev, var.p)
    res = y - np.einsum("rcs,rs->rc", var.A[kk], X)
    std = np.einsum("rij,rj->ri", np.linalg.inv(var.L)[kk], res)     # whitened by the local noise
    lag1 = [float(np.corrcoef(std[:-1, c], std[1:, c])[0, 1]) for c in range(3)]
    kurt = [float(((std[:, c] - std[:, c].mean()) ** 4).mean() / std[:, c].var() ** 2) for c in range(3)]
    dyn_info = dict(pattern_id=pid, op=spec.op, n_train=len(train_ids), n_eval=len(eval_ids),
                    n_transitions=int(len(var.resid)), closed_loop=var.to_json(),
                    open_loop=rw.to_json() if g["baselines"] else None, physical=physical(var),
                    eval_one_step_rmse=[float(v) for v in np.sqrt((std ** 2).mean(0))],
                    eval_resid_lag1_autocorr=lag1, eval_resid_kurtosis=kurt)

    rows, frows = [], []
    fixes, fpos = g["fixes"], g["fix_pos"]
    for f in eval_ids:
        tf = tab.iloc[pos[f]]
        pt = g["path_t"].iloc[g["path_pos"][f]]
        truth = offline_truth(spec, tf, pt.set_index(pt.u_nm.round(3)).t.reindex(tf.u_nm.round(3)).to_numpy())
        fx = fixes.iloc[fpos[f]].sort_values("t")
        n_dec = 0
        for j, tau, Yp, p0, pk in decisions(spec, fx):
            P_f, P_any = preds["prop"].predict(Yp, p0, pk)
            rec = dict(flight_id=f, pattern_id=pid, op=spec.op, j=j, tau=tau,
                       u_last=float(spec.u[spec.order[pk]]), remaining_nm=float(abs(
                           spec.u[spec.order[spec.end_pos]] - spec.u[spec.order[pk]])),
                       P_any=P_any, **{f"P_{x}": float(p) for x, p in zip(FEATURES, P_f)})
            obs = observed_check(spec, Yp, p0, pk)
            rec["react_any"] = bool(obs.any())
            for x, v in zip(FEATURES, obs):
                rec[f"react_{x}"] = bool(v)
            if g["baselines"]:
                rec["Pboot_any"] = preds["boot"].predict(Yp, p0, pk)[1]
                rec["Prw_any"] = preds["rw"].predict(Yp, p0, pk)[1]
                rec["Pstateless_any"] = (preds["stateless"].predict(Yp, p0, pk)[1]
                                         if preds["stateless"] is not None else np.nan)
                for H in DR_HORIZONS:
                    v, sc = dead_reckoning(spec, Yp, p0, pk, H)
                    rec[f"dr{H}_viol"], rec[f"dr{H}_score"] = v, sc
            rows.append(rec)
            n_dec += 1
        frows.append(dict(flight_id=f, pattern_id=pid, op=spec.op, airport=row.airport,
                          runway=row.runway, n_decisions=n_dec, t_first=float(fx.t.iloc[0]), **truth))
    lib = list(models.values())
    return rows, frows, dyn_info, lib, time.time() - t0


# ----------------------------------------------------------------------------- driver

def load_feature_table(cache, fc):
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    print("building the feature table of every flight in a pattern (cached for later runs)", flush=True)
    paths = pd.read_parquet(os.path.join(DATA, "clusters", "paths_resampled.parquet"))
    paths = paths[paths.flight_id.isin(fc.flight_id)]
    fl = pd.read_parquet(os.path.join(DATA, "trajs", "flights.parquet"),
                         columns=["flight_id", "t", "alt_m", "spd_mps", "op"])
    fl = fl[fl.flight_id.isin(fc.flight_id)]
    tab = lm.feature_table(paths, lm.Fixes(fl))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tab.to_parquet(cache)
    return tab


def run(args):
    t0 = time.time()
    fc = pd.read_csv(os.path.join(DATA, "clusters", "flights_clusters.csv"), dtype={"runway": str})
    fc = fc[fc.cluster >= 0].copy()
    fc["day"] = fc.flight_id.str[:8].map(lambda s: f"{s[:4]}-{s[4:6]}-{s[6:]}")
    if args.airport:
        fc = fc[fc.airport.isin(args.airport)]
    tab = load_feature_table(os.path.join(os.path.dirname(args.out.rstrip("/")), "feature_table.parquet"), fc)
    paths = pd.read_parquet(os.path.join(DATA, "clusters", "paths_resampled.parquet"), columns=["flight_id", "u_nm", "t"])
    in_eval = fc.flight_id[(fc.day >= args.eval_start) & (fc.day < args.eval_end)]
    paths = paths[paths.flight_id.isin(in_eval)]
    fixes = pd.read_parquet(os.path.join(DATA, "trajs", "flights.parquet"),
                            columns=["flight_id", "t", "x_nm", "y_nm", "alt_m", "spd_mps"],
                            filters=[("flight_id", "in", in_eval.tolist())])
    step = float(np.median(np.diff(np.sort(tab.u_nm.unique()))))
    grid = np.arange(0.0, 30.0 + step / 2, step)
    sizes = fc[fc.day < args.train_end].groupby("pattern_id").size()
    pids = sorted(sizes[sizes >= lm.MIN_FLIGHTS].index, key=lambda p: (-sizes[p], p))    # largest first: no straggler
    if args.pattern:
        pids = [p for p in pids if p in args.pattern]
    _G.update(fc=fc, tab=tab, tab_pos=tab.groupby("flight_id", sort=False).indices, grid=grid,
              fixes=fixes, fix_pos=fixes.groupby("flight_id", sort=False).indices,
              path_t=paths, path_pos=paths.groupby("flight_id", sort=False).indices,
              ends=ct.load_runway_ends(ct.REF), train_end=args.train_end, eval_start=args.eval_start,
              eval_end=args.eval_end, alpha=args.alpha, n=args.samples, order=args.order,
              copula=args.copula, baselines=not args.no_baselines,
              bands=args.bands, center=args.center, monotone=args.monotone, local=int(round(args.local_nm / 0.5)))
    print(f"{len(pids)} patterns with {lm.MIN_FLIGHTS}+ flights before {args.train_end}; evaluating "
          f"{args.eval_start} to {args.eval_end} ({len(in_eval)} flights in patterns); "
          f"{args.bands} bands about the {args.center} centre, at most {lm.MAX_PIECES} pieces, alpha {args.alpha}; "
          f"{args.samples} samples; order {args.order}, envelope map {'on' if args.copula else 'off'}, vertical limit {'on' if args.monotone else 'off'}, local gains +-{args.local_nm} nm; {args.workers} workers", flush=True)
    rows, frows, dyn, lib = [], [], [], []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as ex:
        for pid, res in zip(pids, ex.map(process_pattern, pids)):
            if res is None:
                continue
            r, fr, d, l, dt = res
            rows += r
            frows += fr
            dyn.append(d)
            lib += l
            print(f"  {pid}: {len(fr)} flights, {len(r)} decisions, {dt:.0f} s", flush=True)
    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame(rows).to_parquet(os.path.join(args.out, "decisions.parquet"))
    pd.DataFrame(frows).to_csv(os.path.join(args.out, "flights.csv"), index=False)
    json.dump(dyn, open(os.path.join(args.out, "dynamics.json"), "w"), indent=1)
    json.dump(lib, open(os.path.join(args.out, "library_train.json"), "w"))
    print(f"wrote {args.out}: {len(frows)} flights, {len(rows)} decisions in {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train-end", default="2025-10-01", help="first day not used for learning (YYYY-MM-DD)")
    ap.add_argument("--eval-start", default="2025-10-01")
    ap.add_argument("--eval-end", default="2025-11-01", help="first day not evaluated")
    ap.add_argument("--airport", action="append", help="ICAO code, repeatable (default: all)")
    ap.add_argument("--pattern", action="append", help="pattern id, repeatable (default: all)")
    ap.add_argument("--alpha", type=float, default=lm.ALPHA)
    ap.add_argument("--bands", choices=lm.BANDS, default=BANDS, help="band shape (default %(default)s)")
    ap.add_argument("--center", choices=lm.CENTERS, default=CENTER,
                    help="what the offsets are added to: the centroid or its piecewise-linear fit (default %(default)s)")
    ap.add_argument("--order", type=int, default=2, help="order p of the closed-loop model (2: point mass)")
    ap.add_argument("--copula", action=argparse.BooleanOptionalAction, default=True,
                    help="map each channel through its empirical envelope (default on)")
    ap.add_argument("--monotone", action=argparse.BooleanOptionalAction, default=True,
                    help="vertical control limit: departures climb or hold, arrivals descend or hold (default on)")
    ap.add_argument("--local-nm", type=float, default=5.0,
                    help="half-width of the path window the gains are fitted in, nm (0: one fit for the path)")
    ap.add_argument("--no-baselines", action="store_true", help="only the proposed predictor and the reactive check")
    ap.add_argument("--samples", type=int, default=N_SAMPLES, help="Monte Carlo continuations per instant")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=os.path.join(DATA, "early", "test"))
    ap.add_argument("--analyze", metavar="DIR", help="analyse a finished evaluation run instead")
    ap.add_argument("--val", metavar="DIR", help="with --analyze: the validation run thresholds are chosen on")
    args = ap.parse_args()
    if args.analyze:
        import early_analysis
        base = os.path.dirname(args.val.rstrip("/"))
        names = {"p=2, envelope map, local gains, vertical limit": os.path.join(base, "val"),
                 "p=4, envelope map, local gains, vertical limit (selected)": os.path.join(base, "val_p4"),
                 "p=2, gains constant along the path": os.path.join(base, "val_global"),
                 "p=2, no envelope map (Gaussian)": os.path.join(base, "val_nocopula"),
                 "p=2, no vertical limit": os.path.join(base, "val_nomono")}
        early_analysis.analyze(args.analyze, args.val, names)
    else:
        run(args)


if __name__ == "__main__":
    main()
