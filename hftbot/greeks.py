"""Black-Scholes on a forward (no rates, no dividends), with the partial derivatives a vol book needs.

S spot/forward, K strike, T years, v annual volatility, cp +1 call / -1 put. Symmetries used as tests:
put-call parity (C - P = S - K, so call and put share gamma, vega, vanna and volga) and put-call
symmetry (C(S, K) = (K/S) * P(S, S^2/K)).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

YEAR_H = 24 * 365.0


def _d(S, K, T, v):
    s = np.maximum(v, 1e-6) * np.sqrt(np.maximum(T, 1e-9))
    d1 = np.log(S / K) / s + 0.5 * s
    return d1, d1 - s, s


def _pdf(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def price(S, K, T, v, cp):
    d1, d2, _ = _d(S, K, T, v)
    return cp * (S * ndtr(cp * d1) - K * ndtr(cp * d2))


def delta(S, K, T, v, cp):                 # dV/dS
    return cp * ndtr(cp * _d(S, K, T, v)[0])


def gamma(S, K, T, v):                     # d2V/dS2
    d1, _, s = _d(S, K, T, v)
    return _pdf(d1) / (S * s)


def vega(S, K, T, v):                      # dV/dv, per 1.00 of vol
    return S * _pdf(_d(S, K, T, v)[0]) * np.sqrt(T)


def theta(S, K, T, v):                     # dV/dt, per year
    return -S * _pdf(_d(S, K, T, v)[0]) * v / (2 * np.sqrt(T))


def vanna(S, K, T, v):                     # d2V/dSdv: how delta moves when vol moves
    d1, d2, _ = _d(S, K, T, v)
    return -_pdf(d1) * d2 / v


def volga(S, K, T, v):                     # d2V/dv2: how vega moves when vol moves
    d1, d2, _ = _d(S, K, T, v)
    return vega(S, K, T, v) * d1 * d2 / v


def charm(S, K, T, v):                     # d(delta)/dt: overnight delta drift
    d1, d2, _ = _d(S, K, T, v)
    return _pdf(d1) * d2 / (2 * T)
