"""
Implied volatility inversion using Brent's method.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from options.black_scholes import bs_formula, call_bounds, put_bounds



def iv_call(
        S: float,
        K: float,
        r: float,
        tau: float,
        call_price: float,
        q: float = 0.0,
        a: float = 1e-6,
        b: float = 5.0,
        xtol: float = 1e-6
) -> float:
    """
    Implied volatility for a European call via Brent's method.

    Parameters
    ----------
    S, K, r, tau, q : BS params
    call_price : observed call price
    a, b : bracketing interval for Brent's
    xtol : convergence tolerance

    Returns
    -------
    Implied vol, or NaN on fail.
    """
    if tau <= 0 or S <= 0 or K <= 0:
        return float("nan")
    lower, upper = call_bounds(S, K, r, tau, q)
    if not (lower <= call_price <= upper):
        return float("nan")
 
    def objective(sigma: float) -> float:
        return call_price - bs_formula(S, K, r, tau, sigma, q, option_type="C")
 
    try:
        result = brentq(objective, a=a, b=b, xtol=xtol)
        return float("nan") if result <= xtol else float(result)
    except ValueError:
        return float("nan")
    

def iv_put(
    S: float,
    K: float,
    r: float,
    tau: float,
    put_price: float,
    q: float = 0.0,
    a: float = 1e-6,
    b: float = 5.0,
    xtol: float = 1e-6,
) -> float:
    """
    Same as above for puts.
    """
    if tau <= 0 or S <= 0 or K <= 0:
        return float("nan")
    lower, upper = put_bounds(S, K, r, tau, q)
    if not (lower <= put_price <= upper):
        return float("nan")
 
    def objective(sigma: float) -> float:
        return put_price - bs_formula(S, K, r, tau, sigma, q, option_type="P")
 
    try:
        result = brentq(objective, a=a, b=b, xtol=xtol)
        return float("nan") if result <= xtol else float(result)
    except ValueError:
        return float("nan")
    
def iv(
        S: float,
        K: float,
        r: float,
        tau: float,
        option_price: float,
        q: float = 0.0,
        option_type: str = "C"
) -> float:
    """
    Unified implied-volatility interface.
 
    Parameters
    ----------
    option_type : "C" for call, "P" for put
 
    Returns
    -------
    Implied volatility, or NaN on fail.
    """
    if option_type == "C":
        return iv_call(S, K, r, tau, option_price, q)
    if option_type == "P":
        return iv_put(S, K, r, tau, option_price, q)
    return float("nan")
 
 
# Backward-compatibility alias for notebook code using the old name
iv_call_put = iv