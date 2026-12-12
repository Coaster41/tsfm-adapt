"""Positive-control generator: seasonal nonlinear AR driven by a fixed random tanh MLP.

    u_t = c * tanh(v . tanh(W [u_{t-1}, ..., u_{t-k}] + b)) + sigma * eps_t,   eps ~ N(0, 1)
    x_t = level_i + amp_i * (u_t + a_i * sin(2 pi t / period + phi_i))

W, b, v are drawn once from ``seed`` (the same f for every series); per-series level,
amplitude, seasonal strength and phase vary. ``oracle_quantiles`` simulates the true
process forward from a context (Monte Carlo) and gives the Bayes-optimal quantile forecast:
the noise floor any model can at best reach.
"""

from __future__ import annotations

import numpy as np


class NonlinearAR:
    def __init__(self, k: int = 24, hidden: int = 32, gain: float = 2.5, c: float = 1.5,
                 sigma: float = 0.3, period: int = 24, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.k, self.c, self.sigma, self.period = k, c, sigma, period
        self.W = rng.normal(0, gain / np.sqrt(k), (hidden, k))
        self.b = rng.normal(0, 0.5, hidden)
        self.v = rng.normal(0, 1.0 / np.sqrt(hidden), hidden) * 2.0

    def f(self, lags: np.ndarray) -> np.ndarray:
        """lags[..., k] (most recent first) -> conditional mean of u_t."""
        return self.c * np.tanh(np.tanh(lags @ self.W.T + self.b) @ self.v)

    def simulate_u(self, n: int, rng, burn: int = 500, u0: np.ndarray | None = None) -> np.ndarray:
        u = np.zeros(n + burn + self.k) if u0 is None else None
        u[: self.k] = rng.normal(0, 1, self.k)
        for t in range(self.k, len(u)):
            u[t] = self.f(u[t - self.k : t][::-1]) + self.sigma * rng.normal()
        return u[burn + self.k :]

    def series(self, n_series: int, length: int, seed: int) -> tuple[list[np.ndarray], list[dict]]:
        rng = np.random.default_rng(seed)
        out, params = [], []
        for _ in range(n_series):
            p = {"level": float(rng.uniform(5, 50)), "amp": float(rng.uniform(1, 10)),
                 "a": float(rng.uniform(0.5, 1.5)), "phi": float(rng.uniform(0, 2 * np.pi))}
            u = self.simulate_u(length, rng)
            t = np.arange(length)
            x = p["level"] + p["amp"] * (u + p["a"] * np.sin(2 * np.pi * t / self.period + p["phi"]))
            out.append(x.astype(np.float32))
            params.append({**p, "u": u})
        return out, params

    def oracle_quantiles(self, u_ctx: np.ndarray, t0: int, p: dict, horizon: int, levels, n_paths: int = 500,
                         seed: int = 0) -> np.ndarray:
        """True predictive quantiles [horizon, len(levels)] of x after a context whose last
        latent values are ``u_ctx`` (>= k values) and whose first forecast step is time t0."""
        rng = np.random.default_rng(seed)
        lags = np.tile(u_ctx[-self.k:][::-1], (n_paths, 1))
        us = np.empty((n_paths, horizon))
        for h in range(horizon):
            u = self.f(lags) + self.sigma * rng.normal(size=n_paths)
            us[:, h] = u
            lags = np.concatenate([u[:, None], lags[:, :-1]], 1)
        t = t0 + np.arange(horizon)
        x = p["level"] + p["amp"] * (us + p["a"] * np.sin(2 * np.pi * t / self.period + p["phi"]))
        return np.quantile(x, levels, axis=0).T
