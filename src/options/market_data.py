"""
Market data retireval and option-chain processing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
 
import numpy as np
import pandas as pd
import yfinance as yf
 
from options.implied_vol import iv


@dataclass
class BSParams:
    """Black-Scholes model parameters extracted from a live market snapshot."""
    S: float      # spot price
    K: float      # strike price
    tau: float    # time to expiry (years)
    sigma: float  # implied volatility
    q: float      # continuous dividend yield



def get_spot(
        ticker_symbol: str,
        period: str = "1y"
) -> tuple:
    """
    Fetch closing-price history and current spot.

    Parameters
    ----------
    ticker_symbol : equity ticker e.g. "AAPL"
    period : yfinance lookback string e.g. "1d", "6mo", "1y"

    Returns
    -------
    (ticker, history_df, spot_float)
    """
    ticker = yf.Ticker(ticker_symbol)
    history = ticker.history(period=period)[["Close"]]

    spot_series = ticker.history(period="1d")["Close"]
    spot = float(spot_series.iloc[-1]) if not spot_series.empty else float(history.iloc[-1, 0])

    if spot is None or math.isnan(spot):
        raise ValueError(f"Could not retrieve a spot price for '{ticker_symbol}'.")
    
    return ticker, history, spot


def get_option_chain(
        ticker_symbol: str,
        option_type: str = "C"
) -> tuple[pd.DataFrame, tuple]:
    """
    Fetch complete option chain across all listings.

    Parameters
    ----------
    ticker_symbol : equity ticker
    option_type : "C" (calls) or "P" (puts)

    Returns
    -------
    (chain_df, expiry_dates_tuple)
    """
    if option_type not in ("C", "P"):
        raise ValueError("option_type must be 'C' or 'P'.")
 
    ticker = yf.Ticker(ticker_symbol)
    today = datetime.today()
    frames: list[pd.DataFrame] = []
 
    for expiry in ticker.options:
        try:
            chain = ticker.option_chain(expiry)
            if option_type == "C":
                df = chain.calls.copy()
            elif option_type == "P":
                df = chain.puts.copy()
            expiry_dt = datetime.strptime(expiry, "%Y-%m-%d")
            tau = max((expiry_dt - today).total_seconds() / (365.0 * 24 * 3600), 0.0)
            df["tau"] = tau
            frames.append(df)
        except Exception:
            continue
    
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return combined, ticker.options


def filter_options_data(
        option_data : pd.DataFrame,
        S_min : float,
        S_max : float
) -> pd.DataFrame:
    """
    Filter a raw option chain for IV surface construction.

    Parameters
    ----------
    option_data : DataFrame from get_option_chain
    S_min, S_max: strike filter bounds
    """
    df = option_data[
        (option_data["strike"] >= S_min) & (option_data["strike"] <= S_max)
    ].copy()

    df = df.rename(columns={"tau": "TimeToExpiry"})
    df = df[df["TimeToExpiry"] >= 0.07]

    bid, ask = df["bid"], df["ask"]
    df["midPrice"] = np.where(
        (bid > 0) & (ask > 0),
        (bid + ask) / 2.0,
        df["lastPrice"]
    )

    return df.reset_index(drop=True)


def compute_iv_surface(
        filtered_data: pd.DataFrame,
        S: float,
        r: float,
        q: float = 0.0,
        option_type: str = "C"
) -> pd.DataFrame:
    """
    Attach implied volatilities to a filtered option chain.

    Parameters
    ----------
    filtered_data : output of filter_options_data
    S, r, q : spot, risk-free rate, dividend yield
    option_type : "C" or "P"

    Returns
    -------
    DataFrame w/ columns:
        ContractSymbol, StrikePrice, TimeToExpiration, ImpliedVolatility
    """
    rows = []
    for _, row in filtered_data.iterrows():
        tau_val = row["TimeToExpiry"]
        mid = row["midPrice"]
        if not (np.isfinite(mid) and mid > 0 and np.isfinite(tau_val) and tau_val > 0):
            continue
        iv_val = iv(S, row["strike"], r, tau_val, mid, q, option_type=option_type)
        if np.isfinite(iv_val):
            rows.append((row["contractSymbol"], row["strike"], tau_val, iv_val))
 
    return pd.DataFrame(
        rows,
        columns=["ContractSymbol", "StrikePrice", "TimeToExpiration", "ImpliedVolatility"],
    ).dropna().reset_index(drop=True)


def get_atm_params(
        ticker_symbol: str,
        option_type: str = "C",
) -> tuple[BSParams, float]:
    """
    Extract ATM BS params for nearest listed expiry.

    Useful for convenience and sanity checks.

    Parameters
    ----------
    ticker_symbol : equity ticker
    option_type : "C" (call) or "P" (put)
 
    Returns
    -------
    (BSParams, market_price_float)
    """
    if option_type not in ("C", "P"):
        raise ValueError("option_type must be 'C' or 'P'.")
 
    ticker = yf.Ticker(ticker_symbol)
    S = float(ticker.history(period="1d")["Close"].iloc[-1])
 
    expiry = ticker.options[0]
    chain = ticker.option_chain(expiry)
    contracts = chain.calls if option_type == "C" else chain.puts
 
    idx = (contracts["strike"] - S).abs().idxmin()
    row = contracts.loc[idx]
 
    K = float(row["strike"])
    market_price = float(row["lastPrice"])
 
    expiry_dt = datetime.strptime(expiry, "%Y-%m-%d")
    tau = max((expiry_dt - datetime.today()).total_seconds() / (365.0 * 24 * 3600), 0.0)
 
    sigma = float(row["impliedVolatility"])
    q = float(ticker.info.get("dividendYield") or 0.0)
 
    return BSParams(S=S, K=K, tau=tau, sigma=sigma, q=q), market_price