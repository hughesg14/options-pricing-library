"""
Monte Carlo option pricing and pathwise / likelihood-ratio Greeks.
"""

from __future__ import annotations
 
import math
 
import numpy as np
 
from options.black_scholes import Greeks


def monte_carlo_price(
        S0: float,
        K: float,
        r: float,
        tau: float,
        sigma: float,
        q: float = 0.0,
        num_simulations: int = 100_000,
        option_type: str = "C",
        rng: np.random.Generator | None = None
) -> tuple[float, float]:
    """
    Risk-neutral Monte Carlo price for a European option under GBM.
 
    Parameters
    ----------
    S0 : initial spot price
    K : strike price
    r : continuously-compounded risk-free rate
    tau : time to expiry (years)
    sigma : annualised volatility
    q : continuous dividend yield (default 0)
    num_simulations : number of GBM paths
    option_type : "C" call / "P" put
    rng : numpy Generator for reproducibility; if None a new
            unseeded Generator is created each call
 
    Returns
    -------
    (price, standard_error)  — both NaN for invalid S0/K inputs.
    """
    if option_type not in ("C", "P"):
        raise ValueError(
            f"Invalid option_type '{option_type}'. Use 'C' (call) or 'P' (put)."
        )
    if S0 <= 0 or K <= 0:
        return float("nan"), float("nan")
 
    if tau <= 1e-12:
        intrinsic = max(S0 - K, 0.0) if option_type == "C" else max(K - S0, 0.0)
        return intrinsic, 0.0
    if sigma <= 0:
        forward_pv = S0 * math.exp(-q * tau) - K * math.exp(-r * tau)
        intrinsic = max(forward_pv, 0.0) if option_type == "C" else max(-forward_pv, 0.0)
        return math.exp(-r * tau) * intrinsic, 0.0
 
    rng = rng or np.random.default_rng()
    Z = rng.standard_normal(num_simulations)
    S = S0 * np.exp((r - q - 0.5 * sigma ** 2) * tau + sigma * math.sqrt(tau) * Z)
 
    payoff = np.maximum(S - K, 0.0) if option_type == "C" else np.maximum(K - S, 0.0)
 
    discount = math.exp(-r * tau)
    price = discount * np.mean(payoff)
    stderr = discount * np.std(payoff, ddof=1) / math.sqrt(num_simulations)
    return float(price), float(stderr)


# Greeks
def monte_carlo_greeks(
        S0: float,
        K: float,
        r: float,
        tau: float,
        sigma: float,
        q: float = 0.0,
        num_simulations: int = 1_000_000,
        option_type: str = "C",
        rng: np.random.Generator | None = None
) -> Greeks:
    """
    Monte Carlo Greeks via pathwise (PW) differentiation and the
    likelihood-ratio method (LRM).
 
    Method assignments
    ------------------
    Delta — pathwise
    Gamma — LRM
    Vega — pathwise
    Rho — pathwise
    Theta — one-sided FD bumping tau down by one calendar day (common random
            numbers with the base path, giving very low estimator variance)
 
    Parameters
    ----------
    (same as monte_carlo_price)
 
    Returns
    -------
    Greeks dataclass (shared with black_scholes module).
    """
    if option_type not in ("C", "P"):
        raise ValueError(
            f"Invalid option_type '{option_type}'. Use 'C' (call) or 'P' (put)."
        )
    if S0 <= 0 or K <= 0:
        raise ValueError("S0 and K must be strictly positive.")
    if tau <= 1e-12:
        raise ValueError(
            "tau must be strictly positive; Greeks are not well-defined at expiry."
        )
    if sigma <= 0:
        return Greeks(Delta=float("nan"), Gamma=0.0, Vega=0.0, Theta=0.0, Rho=float("nan"))
 
    rng = rng or np.random.default_rng()
    sqrt_tau = math.sqrt(tau)
    discount = math.exp(-r * tau)
 
    Z = rng.standard_normal(num_simulations)
    S = S0 * np.exp((r - q - 0.5 * sigma ** 2) * tau + sigma * sqrt_tau * Z)
 
    if option_type == "C":
        payoff = np.maximum(S - K, 0.0)
        indicator = (S > K).astype(float)
    else:
        payoff = np.maximum(K - S, 0.0)
        indicator = -(S < K).astype(float)
 
    price_base = discount * np.mean(payoff)
 
    # Delta — pathwise
    delta = discount * np.mean(indicator * S / S0)
 
    # Gamma — LRM
    gamma = discount * np.mean(
        payoff * (
            (Z ** 2 - 1) / (S0 ** 2 * sigma ** 2 * tau)
            - Z / (S0 ** 2 * sigma * sqrt_tau)
        )
    )
 
    # Vega — pathwise
    vega = discount * np.mean(indicator * S * (sqrt_tau * Z - sigma * tau))
 
    # Rho — pathwise
    rho = -tau * price_base + discount * np.mean(indicator * tau * S)
 
    # Theta — one-sided finite difference (one calendar day bump, common RNs)
    h = 1.0 / 365
    if tau > h:
        sqrt_tau_h = math.sqrt(tau - h)
        S_h = S0 * np.exp(
            (r - q - 0.5 * sigma ** 2) * (tau - h) + sigma * sqrt_tau_h * Z
        )
        payoff_h = (
            np.maximum(S_h - K, 0.0) if option_type == "C" else np.maximum(K - S_h, 0.0)
        )
        price_h = math.exp(-r * (tau - h)) * np.mean(payoff_h)
        theta = (price_h - price_base) / h
    else:
        theta = 0.0
 
    return Greeks(
        Delta=float(delta),
        Gamma=float(gamma),
        Vega=float(vega),
        Theta=float(theta),
        Rho=float(rho),
    )