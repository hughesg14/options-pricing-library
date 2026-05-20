"""
Implied volatility surface interpolation and visualisation.
"""

from __future__ import annotations
 
import numpy as np
import pandas as pd
import scipy.interpolate as interpolate
from scipy.ndimage import gaussian_filter
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# Style info
_BG = "#06090f"
_GRID = "#0d1520"
_AX_TITLE = dict(color="#3d4f68", size=11, family="Courier New")
_AX_TICK = dict(color="#2a3a52", size=9, family="Courier New")
_FONT = dict(color="#8892a4", family="Courier New", size=11)

_COLORSCALE = [
    [0.00, "#050d2a"],
    [0.12, "#0d2580"],
    [0.28, "#0055c8"],
    [0.45, "#0099aa"],
    [0.62, "#00bb66"],
    [0.76, "#f5a500"],
    [0.88, "#e04800"],
    [1.00, "#c80000"],
]

def _dark_layout(**overrides) -> dict:
    """Base Plotly layout dict for all dark-themed figures."""
    base = dict(
        paper_bgcolor=_BG,
        plot_bgcolor=_BG,
        font=_FONT,
        margin=dict(l=60, r=40, t=60, b=60)
    )
    base.update(overrides)
    return base

def _scene_axis(title: str) -> dict:
    return dict(
        title=dict(text=title, font=_AX_TITLE),
        tickfont=_AX_TICK,
        gridcolor=_GRID,
        showbackground=True,
        backgroundcolor=_BG,
        zerolinecolor="#151f2e"
    )



# Internal helpers
def _build_grid(
        X: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        n_grid: int,
        smoothing: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Interpolate scattered (X, Y, Z) onto a regular grid.

    Parameters
    ----------
    smoothing : sigma for scipy.ndimage.gaussian_filter
    """
    xi = np.linspace(X.min(), X.max(), n_grid)
    yi = np.linspace(Y.min(), Y.max(), n_grid)
    xi_grid, yi_grid = np.meshgrid(xi, yi)
 
    zi_lin = interpolate.griddata((X, Y), Z, (xi_grid, yi_grid), method="linear")
    zi_nn  = interpolate.griddata((X, Y), Z, (xi_grid, yi_grid), method="nearest")
    zi = np.where(np.isnan(zi_lin), zi_nn, zi_lin)
 
    if smoothing > 0:
        zi = gaussian_filter(zi, sigma=smoothing)

    return xi_grid, yi_grid, np.clip(zi, 0.001, 5.0)


# Public API

def iv_surface_arrays(
        df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract raw (X, Y, Z) scatter arrays from a compute_iv_surface DataFrame.
 
    Returns
    -------
    (X, Y, Z) — time-to-expiry, strike, implied-volatility arrays
    """
    X = df["TimeToExpiration"].to_numpy(dtype=float)
    Y = df["StrikePrice"].to_numpy(dtype=float)
    Z = df["ImpliedVolatility"].to_numpy(dtype=float)
    return X, Y, Z

def plot_iv_surface(
        X: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        *,
        ticker: str = "",
        n_grid: int = 80,
        smoothing: float = 0.8,
        show_points: bool = True
) -> go.Figure:
    """
    Render an interactive implied-volatility surface.
 
    Parameters
    ----------
    X, Y, Z : scattered time-to-expiry, strike, and IV arrays
    ticker : optional equity ticker shown in title
    n_grid : interpolation grid resolution per axis (default 80)
    smoothing : Gaussian smoothing sigma
    show_points : overlay raw data points as a scatter3d trace
 
    Returns
    -------
    plotly Figure — call .show() or return to a notebook cell.
    """
    xi_grid, yi_grid, zi = _build_grid(X, Y, Z, n_grid, smoothing)
 
    traces: list[go.BaseTraceType] = [
        go.Surface(
            x=xi_grid[0],           # 1-D time axis
            y=yi_grid[:, 0],         # 1-D strike axis
            z=zi,
            colorscale=_COLORSCALE,
            showscale=True,
            colorbar=dict(
                title=dict(text="IV", font=dict(**_AX_TITLE), side="right"),
                tickformat=".0%",
                tickfont=dict(**_AX_TICK),
                thickness=10,
                len=0.62,
                outlinewidth=0
            ),
            contours=dict(
                z=dict(show=True, usecolormap=True, project=dict(z=True), width=1)
            ),
            lighting=dict(
                ambient=0.62, diffuse=0.88, specular=0.40,
                roughness=0.42, fresnel=0.18
            ),
            lightposition=dict(x=150, y=-250, z=1400),
            opacity=0.90,
            hovertemplate=(
                "<b>Maturity:</b> %{x:.3f}y<br>"
                "<b>Strike:</b> %{y:,}<br>"
                "<b>IV:</b> %{z:.2%}<extra></extra>"
            ),
        )
    ]
 
    if show_points:
        traces.append(
            go.Scatter3d(
                x=X, y=Y, z=Z,
                mode="markers",
                marker=dict(size=2, color="rgba(200,220,255,0.4)", symbol="circle"),
                hovertemplate=(
                    "<b>Quote</b><br>"
                    "Maturity: %{x:.3f}y<br>"
                    "Strike: %{y:,}<br>"
                    "IV: %{z:.2%}<extra></extra>"
                ),
            )
        )
 
    title_str = f"{ticker}  ·  Implied Volatility Surface" if ticker else "Implied Volatility Surface"
 
    fig = go.Figure(data=traces)
    fig.update_layout(
        **_dark_layout(
            title=dict(text=title_str, font=dict(color="#dde4ef", size=14, family="Courier New"), x=0.04),
            margin=dict(l=0, r=10, t=50, b=0)
        ),
        scene=dict(
            bgcolor=_BG,
            camera=dict(eye=dict(x=1.55, y=-2.05, z=0.82), center=dict(x=0, y=0, z=-0.14)),
            xaxis=dict(**_scene_axis("Maturity (yrs)"), tickformat=".2f"),
            yaxis=_scene_axis("Strike"),
            zaxis=dict(**_scene_axis("Impl. Vol"), tickformat=".0%"),
            aspectmode="manual",
            aspectratio=dict(x=1.1, y=2.0, z=0.72)
        )
    )
    return fig


def plot_iv_smile(
    df: pd.DataFrame,
    tau_targets: list[float],
    *,
    ticker: str = "",
    tol: float = 0.03,
) -> go.Figure:
    """
    Plot the implied-volatility smile at one or more target maturities.
 
    For each value in tau_targets the function finds the closest available
    expiry within *tol* years and plots IV vs. strike as a line.
 
    Parameters
    ----------
    df : DataFrame from compute_iv_surface
    tau_targets : list of desired maturities in years, e.g. [0.25, 0.5, 1.0]
    ticker : optional ticker for title
    tol : maximum distance (years) between target and available expiry
    """
    colours = ["#0099ff", "#00cc88", "#f5a500", "#e04800", "#cc00cc", "#00dddd"]
    fig = go.Figure()
 
    for i, tau in enumerate(tau_targets):
        available = df["TimeToExpiration"].unique()
        closest = available[np.argmin(np.abs(available - tau))]
        if abs(closest - tau) > tol:
            continue
        slice_df = df[df["TimeToExpiration"] == closest].sort_values("StrikePrice")
        label = f"{closest:.2f}y"
        colour = colours[i % len(colours)]
        fig.add_trace(
            go.Scatter(
                x=slice_df["StrikePrice"],
                y=slice_df["ImpliedVolatility"],
                mode="lines+markers",
                name=label,
                line=dict(color=colour, width=2),
                marker=dict(size=5, color=colour),
                hovertemplate=f"<b>{label}</b><br>Strike: %{{x:,}}<br>IV: %{{y:.2%}}<extra></extra>"
            )
        )
 
    title_str = f"{ticker}  ·  Volatility Smile" if ticker else "Volatility Smile"
    fig.update_layout(
        **_dark_layout(title=dict(text=title_str, font=dict(color="#dde4ef", size=14, family="Courier New"))),
        xaxis=dict(
            title="Strike",
            titlefont=_AX_TITLE,
            tickfont=_AX_TICK,
            gridcolor=_GRID,
            showline=True,
            linecolor="#1a2535"
        ),
        yaxis=dict(
            title="Implied Volatility",
            titlefont=_AX_TITLE,
            tickfont=_AX_TICK,
            tickformat=".0%",
            gridcolor=_GRID,
            showline=True,
            linecolor="#1a2535"
        ),
        legend=dict(font=dict(**_AX_TICK), bgcolor="rgba(0,0,0,0)", bordercolor="#1a2535"),
        hovermode="x unified"
    )
    return fig
 
 
def plot_iv_term_structure(
    df: pd.DataFrame,
    S: float,
    *,
    ticker: str = "",
    moneyness_band: float = 0.02,
) -> go.Figure:
    """
    Plot ATM implied volatility vs. time to expiration.
 
    ATM is defined as the strike closest to *S* within *moneyness_band*
    fractional distance at each available expiry.
 
    Parameters
    ----------
    df : DataFrame from compute_iv_surface
    S : current spot price
    moneyness_band : fractional distance from S to consider ATM
    """
    records = []
    for tau, group in df.groupby("TimeToExpiration"):
        atm = group[
            (group["StrikePrice"] >= S * (1 - moneyness_band)) &
            (group["StrikePrice"] <= S * (1 + moneyness_band))
        ]
        if atm.empty:
            idx = (group["StrikePrice"] - S).abs().idxmin()
            atm = group.loc[[idx]]
        records.append({"tau": tau, "iv": atm["ImpliedVolatility"].mean()})
 
    ts = pd.DataFrame(records).sort_values("tau")
 
    title_str = f"{ticker}  ·  ATM Vol Term Structure" if ticker else "ATM Vol Term Structure"
    fig = go.Figure(
        go.Scatter(
            x=ts["tau"],
            y=ts["iv"],
            mode="lines+markers",
            line=dict(color="#0099ff", width=2.5),
            marker=dict(size=7, color="#0099ff", line=dict(color="#dde4ef", width=1)),
            hovertemplate="<b>Maturity:</b> %{x:.3f}y<br><b>ATM IV:</b> %{y:.2%}<extra></extra>"
        )
    )
    fig.update_layout(
        **_dark_layout(title=dict(text=title_str, font=dict(color="#dde4ef", size=14, family="Courier New"))),
        xaxis=dict(
            title="Time to Expiration (yrs)",
            titlefont=_AX_TITLE,
            tickfont=_AX_TICK,
            gridcolor=_GRID,
            showline=True,
            linecolor="#1a2535"
        ),
        yaxis=dict(
            title="ATM Implied Volatility",
            titlefont=_AX_TITLE,
            tickfont=_AX_TICK,
            tickformat=".0%",
            gridcolor=_GRID,
            showline=True,
            linecolor="#1a2535"
        )
    )
    return fig
 
 
def plot_iv_heatmap(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    *,
    ticker: str = "",
    n_grid: int = 80,
    smoothing: float = 0.8
) -> go.Figure:
    """
    2D heatmap of the implied-volatility surface.
 
    Easier to read precise values than a rotatable 3D surface; useful as a
    companion figure or for static reports.
 
    Parameters
    ----------
    (same as plot_iv_surface)
    """
    xi_grid, yi_grid, zi = _build_grid(X, Y, Z, n_grid, smoothing)
    xi = xi_grid[0]
    yi = yi_grid[:, 0]
 
    title_str = f"{ticker}  ·  Implied Volatility Heatmap" if ticker else "Implied Volatility Heatmap"
    fig = go.Figure(
        go.Heatmap(
            x=xi,
            y=yi,
            z=zi,
            colorscale=_COLORSCALE,
            colorbar=dict(
                title=dict(text="IV", font=dict(**_AX_TITLE), side="right"),
                tickformat=".0%",
                tickfont=dict(**_AX_TICK),
                thickness=10,
                outlinewidth=0
            ),
            hovertemplate=(
                "<b>Maturity:</b> %{x:.3f}y<br>"
                "<b>Strike:</b> %{y:,}<br>"
                "<b>IV:</b> %{z:.2%}<extra></extra>"
            )
        )
    )
    fig.update_layout(
        **_dark_layout(title=dict(text=title_str, font=dict(color="#dde4ef", size=14, family="Courier New"))),
        xaxis=dict(
            title="Time to Expiration (yrs)",
            titlefont=_AX_TITLE,
            tickfont=_AX_TICK,
            gridcolor=_GRID,
            showline=True,
            linecolor="#1a2535"
        ),
        yaxis=dict(
            title="Strike",
            titlefont=_AX_TITLE,
            tickfont=_AX_TICK,
            gridcolor=_GRID,
            showline=True,
            linecolor="#1a2535"
        )
    )
    return fig