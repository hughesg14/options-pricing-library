"""
Black-Scholes analytical option pricing and Greeks.

Supports continuous dividend yield q; setting q=0 recovers the
standard non-dividend model.
"""
from __future__ import annotations


import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

_N = norm.cdf
_Npdf = norm.pdf


def bs_formula(
        S: float,
        K: float,
        r: float,
        tau: float,
        sigma: float,
        q: float = 0.0,
        option_type: str = "C"
) -> float:
    """
    Black-Scholes price for a European option with continuous dividend
    yield.

    Parameters
    ----------
    S : spot price
    K : strike price
    r : risk-free rate
    tau : time to expiry (years)
    sigma : implied volatility
    q : continuous dividend yield
    option_type : "C" for call, "P" for put

    Returns
    -------
    Float option price.
    """
    if option_type not in ("C", "P"):
        raise ValueError(
            f"Invalid option_type '{option_type}'. Use 'C' (call) or 'P' (put)."
        )
    if S <= 0 or K <= 0:
        return float("nan")
    if tau <= 1e-12:
        return max(S - K, 0.0) if option_type == "C" else max(K - S, 0.0)
    
    if sigma <= 0:
        forward_pv = S * math.exp(-q * tau) - K * math.exp(-r * tau)
        return max(forward_pv, 0.0) if option_type == "C" else max(-forward_pv, 0.0)
    
    sqrt_tau = math.sqrt(tau)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau

    if option_type == "C":
        return _N(d1) * S * math.exp(-q * tau) - _N(d2) * K * math.exp(-r * tau)
    return _N(-d2) * K * math.exp(-r * tau) - _N(-d1) * S * math.exp(-q * tau)



def call_bounds(
        S: float,
        K: float,
        r: float,
        tau: float,
        q: float = 0.0,
) -> tuple[float, float]:
    """
    No-arbitrage bounds for a European call.
    """
    lower = max(S * math.exp(-q * tau) - K * math.exp(-r * tau), 0.0)
    upper = S * math.exp(-q * tau)
    return lower, upper

def put_bounds(
        S: float,
        K: float,
        r: float,
        tau: float,
        q: float = 0.0,
) -> tuple[float, float]:
    """
    No-arbitrage bounds for a European put.
    """
    lower = max(K * math.exp(-r * tau) - S * math.exp(-q * tau), 0.0)
    upper = K * math.exp(-r * tau)
    return lower, upper


@dataclass
class Greeks:
    """Analytical Greeks."""
    Delta: float
    Gamma: float
    Vega: float
    Theta: float     # per year; divide by 365 for daily
    Rho: float


def option_greeks(
        S: float,
        K: float,
        r: float,
        tau: float,
        sigma: float,
        q: float = 0.0,
        option_type: str = "C"
) -> Greeks:
    """
    Closed-form Black-Scholes (BS) Greeks.

    Parameters
    ----------
    (same as bs_formula)
    """
    if option_type not in ("C", "P"):
        raise ValueError(
            f"Invalid option_type '{option_type}'. Use 'C' (call) or 'P' (put)."
        )
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be strictly positive.")
    if tau <= 1e-12:
        raise ValueError(
            "tau must be strictly positive; Greeks are not well-defined at expiry."
        )
    if sigma <= 0:
        # In the zero-vol limit most Greeks degenerate or are undefined
        return Greeks(Delta=float("nan"), Gamma=0.0, Vega=0.0, Theta=0.0, Rho=float("nan"))
    
    sqrt_tau = math.sqrt(tau)
    exp_q = math.exp(-q * tau)
    exp_r = math.exp(-r * tau)

    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau

    # Gamma & Vega are the same for calls and puts
    gamma = exp_q * _Npdf(d1) / (S * sigma * sqrt_tau)
    vega = exp_q * S * sqrt_tau * _Npdf(d1)
 
    if option_type == "C":
        delta = exp_q * _N(d1)
        theta = (
            -exp_q * S * _Npdf(d1) * sigma / (2.0 * sqrt_tau)
            + q * exp_q * S * _N(d1)
            - r * K * exp_r * _N(d2)
        )
        rho = K * tau * exp_r * _N(d2)
    else:
        delta = -exp_q * _N(-d1)
        theta = (
            -exp_q * S * _Npdf(d1) * sigma / (2.0 * sqrt_tau)
            - q * exp_q * S * _N(-d1)
            + r * K * exp_r * _N(-d2)
        )
        rho = -K * tau * exp_r * _N(-d2)
 
    return Greeks(delta, gamma, vega, theta, rho)