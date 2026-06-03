#!/usr/bin/env python3
"""
gnn_contagion.py — Complete Experiment Pipeline
=================================================
A single-file implementation of:

    "How Financial Crises Spread Across Global Markets:
     A Graph Neural Network Approach with Dynamic Risk Mapping"

Stages:
    0. Data acquisition (Yahoo Finance, FRED, World Bank)
    1. Dynamic network construction (DCC-GARCH + Granger causality)
    2. GAT training & evaluation
    3. Diebold-Yilmaz (2012) baseline comparison
    4. Crisis-window backtesting
    5. Figures & results tables

Usage:
    pip install -r requirements.txt
    python gnn_contagion.py

All data is publicly available. No proprietary data or commercial APIs required.
A free FRED API key (https://fred.stlouisfed.org/docs/api/api_key.html) is
recommended but not required — the pipeline falls back to synthetic macro proxies.
"""

# ===========================================================================
# AUTO-INSTALL — works in Colab, local venv, or bare Python environment.
# Checks for each dependency before installing so re-runs are fast.
# ===========================================================================
import sys
import subprocess

def _pip(*pkgs):
    """Install packages quietly; only prints if something is actually installed."""
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade"] + list(pkgs)
    )

def _ensure_imports():
    missing = []

    # Standard packages — always available via pip
    _standard = {
        "numpy":        "numpy>=1.24",
        "pandas":       "pandas>=2.0",
        "scipy":        "scipy>=1.10",
        "sklearn":      "scikit-learn>=1.3",
        "matplotlib":   "matplotlib>=3.7",
        "seaborn":      "seaborn>=0.12",
        "yfinance":     "yfinance>=0.2.28",
        "fredapi":      "fredapi>=0.5.1",
        "statsmodels":  "statsmodels>=0.14",
        "networkx":     "networkx>=3.1",
        "tqdm":         "tqdm>=4.65",
    }
    for mod, pkg in _standard.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[setup] Installing: {missing}")
        _pip(*missing)

    # torch — check version is >= 2.0
    try:
        import torch
        major = int(torch.__version__.split(".")[0])
        if major < 2:
            raise ImportError(f"torch {torch.__version__} < 2.0")
    except ImportError:
        print("[setup] Installing PyTorch …")
        _pip("torch>=2.0")

    # torch_geometric — pure-pip install works for GATConv on CPU/GPU
    # The optional C++ scatter/sparse wheels are NOT required for this pipeline.
    try:
        import torch_geometric
    except ImportError:
        print("[setup] Installing torch_geometric …")
        _pip("torch_geometric>=2.4")
        # Verify it worked
        try:
            import torch_geometric
        except ImportError:
            print(
                "\n[setup] ERROR: torch_geometric could not be installed automatically.\n"
                "Please run the following in a Colab cell and then restart the runtime:\n\n"
                "    !pip install torch_geometric\n"
            )
            sys.exit(1)

_ensure_imports()

# ===========================================================================
# IMPORTS (all packages are now guaranteed to be present)
# ===========================================================================
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import yfinance as yf
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
from statsmodels.tsa.api import VAR
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from tqdm import tqdm
from datetime import datetime
from typing import Dict
from dataclasses import dataclass

# ===========================================================================
# CONFIGURATION
# ===========================================================================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# In Colab notebooks __file__ is not defined; fall back to cwd (/content).
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

DATA_DIR    = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
for _d in [DATA_DIR, RESULTS_DIR, FIGURES_DIR]:
    os.makedirs(_d, exist_ok=True)

# Suppress the statsmodels FutureWarning about verbose= in grangercausalitytests
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")

# --- 19 market indices ---
# NOTE: EEM (MSCI EM ETF) was removed — it is a US-listed fund whose returns
# mechanically embed constituent EM index movements, creating redundancy with
# Sensex, Jakarta, and Straits Times and producing spurious Granger links.
TICKERS: Dict[str, str] = {
    "^GSPC": "S&P 500", "^GSPTSE": "TSX", "^BVSP": "Bovespa", "^MXX": "IPC Mexico",
    "^FTSE": "FTSE 100", "^GDAXI": "DAX", "^FCHI": "CAC 40", "^IBEX": "IBEX 35",
    "FTSEMIB.MI": "FTSE MIB", "^AEX": "AEX", "^STOXX50E": "Euro Stoxx 50",
    "^N225": "Nikkei 225", "^HSI": "Hang Seng", "000300.SS": "CSI 300",
    "^KS11": "KOSPI", "^AXJO": "ASX 200", "^BSESN": "Sensex",
    "^JKSE": "Jakarta", "^STI": "Straits Times",
}
REGIONS: Dict[str, str] = {
    "^GSPC": "Americas", "^GSPTSE": "Americas", "^BVSP": "Americas", "^MXX": "Americas",
    "^FTSE": "Europe", "^GDAXI": "Europe", "^FCHI": "Europe", "^IBEX": "Europe",
    "FTSEMIB.MI": "Europe", "^AEX": "Europe", "^STOXX50E": "Europe",
    "^N225": "Asia-Pac", "^HSI": "Asia-Pac", "000300.SS": "Asia-Pac",
    "^KS11": "Asia-Pac", "^AXJO": "Asia-Pac", "^BSESN": "Asia-Pac",
    "^JKSE": "Asia-Pac", "^STI": "Asia-Pac",
}

# --- Time-varying GDP shares (World Bank, selected years) ---
# Interpolated linearly to daily frequency in build_gdp_trade_features().
# Each dict maps ticker → share for that snapshot year.
GDP_SNAPSHOTS = {
    2005: {
        "^GSPC": .278, "^GSPTSE": .025, "^BVSP": .018, "^MXX": .017,
        "^FTSE": .052, "^GDAXI": .060, "^FCHI": .046, "^IBEX": .025,
        "FTSEMIB.MI": .038, "^AEX": .014, "^STOXX50E": .200,
        "^N225": .100, "^HSI": .004, "000300.SS": .050, "^KS11": .019,
        "^AXJO": .015, "^BSESN": .018, "^JKSE": .006, "^STI": .003,
    },
    2010: {
        "^GSPC": .230, "^GSPTSE": .025, "^BVSP": .034, "^MXX": .017,
        "^FTSE": .039, "^GDAXI": .055, "^FCHI": .043, "^IBEX": .023,
        "FTSEMIB.MI": .034, "^AEX": .013, "^STOXX50E": .180,
        "^N225": .087, "^HSI": .004, "000300.SS": .096, "^KS11": .018,
        "^AXJO": .021, "^BSESN": .027, "^JKSE": .012, "^STI": .004,
    },
    2015: {
        "^GSPC": .243, "^GSPTSE": .021, "^BVSP": .024, "^MXX": .016,
        "^FTSE": .039, "^GDAXI": .046, "^FCHI": .034, "^IBEX": .017,
        "FTSEMIB.MI": .026, "^AEX": .011, "^STOXX50E": .165,
        "^N225": .058, "^HSI": .004, "000300.SS": .148, "^KS11": .019,
        "^AXJO": .017, "^BSESN": .028, "^JKSE": .012, "^STI": .004,
    },
    2020: {
        "^GSPC": .248, "^GSPTSE": .021, "^BVSP": .017, "^MXX": .014,
        "^FTSE": .034, "^GDAXI": .046, "^FCHI": .032, "^IBEX": .015,
        "FTSEMIB.MI": .023, "^AEX": .011, "^STOXX50E": .158,
        "^N225": .059, "^HSI": .004, "000300.SS": .174, "^KS11": .019,
        "^AXJO": .017, "^BSESN": .032, "^JKSE": .013, "^STI": .004,
    },
    2024: {
        "^GSPC": .254, "^GSPTSE": .021, "^BVSP": .019, "^MXX": .015,
        "^FTSE": .033, "^GDAXI": .046, "^FCHI": .032, "^IBEX": .016,
        "FTSEMIB.MI": .023, "^AEX": .011, "^STOXX50E": .160,
        "^N225": .051, "^HSI": .004, "000300.SS": .180, "^KS11": .020,
        "^AXJO": .017, "^BSESN": .035, "^JKSE": .013, "^STI": .005,
    },
}

TRADE_OPEN_SNAPSHOTS = {
    2005: {
        "^GSPC": .26, "^GSPTSE": .70, "^BVSP": .27, "^MXX": .58,
        "^FTSE": .55, "^GDAXI": .72, "^FCHI": .55, "^IBEX": .57,
        "FTSEMIB.MI": .52, "^AEX": 1.30, "^STOXX50E": .70,
        "^N225": .28, "^HSI": 3.60, "000300.SS": .64, "^KS11": .72,
        "^AXJO": .40, "^BSESN": .38, "^JKSE": .58, "^STI": 3.80,
    },
    2010: {
        "^GSPC": .28, "^GSPTSE": .62, "^BVSP": .22, "^MXX": .62,
        "^FTSE": .60, "^GDAXI": .80, "^FCHI": .58, "^IBEX": .57,
        "FTSEMIB.MI": .53, "^AEX": 1.40, "^STOXX50E": .74,
        "^N225": .31, "^HSI": 4.10, "000300.SS": .50, "^KS11": .96,
        "^AXJO": .41, "^BSESN": .40, "^JKSE": .48, "^STI": 3.50,
    },
    2015: {
        "^GSPC": .28, "^GSPTSE": .66, "^BVSP": .26, "^MXX": .73,
        "^FTSE": .58, "^GDAXI": .86, "^FCHI": .63, "^IBEX": .64,
        "FTSEMIB.MI": .57, "^AEX": 1.52, "^STOXX50E": .78,
        "^N225": .36, "^HSI": 3.90, "000300.SS": .40, "^KS11": .84,
        "^AXJO": .42, "^BSESN": .40, "^JKSE": .42, "^STI": 3.30,
    },
    2020: {
        "^GSPC": .26, "^GSPTSE": .62, "^BVSP": .33, "^MXX": .78,
        "^FTSE": .60, "^GDAXI": .86, "^FCHI": .62, "^IBEX": .65,
        "FTSEMIB.MI": .60, "^AEX": 1.50, "^STOXX50E": .78,
        "^N225": .35, "^HSI": 3.70, "000300.SS": .36, "^KS11": .82,
        "^AXJO": .45, "^BSESN": .38, "^JKSE": .37, "^STI": 3.20,
    },
    2024: {
        "^GSPC": .27, "^GSPTSE": .67, "^BVSP": .33, "^MXX": .78,
        "^FTSE": .63, "^GDAXI": .89, "^FCHI": .65, "^IBEX": .68,
        "FTSEMIB.MI": .62, "^AEX": 1.56, "^STOXX50E": .80,
        "^N225": .37, "^HSI": 3.75, "000300.SS": .38, "^KS11": .86,
        "^AXJO": .47, "^BSESN": .44, "^JKSE": .43, "^STI": 3.26,
    },
}

# --- Crisis windows ---
@dataclass
class Crisis:
    name: str
    start: str
    end: str

CRISES = [
    Crisis("GFC", "2008-09-01", "2009-03-31"),
    Crisis("Euro Debt", "2011-07-01", "2011-12-31"),
    Crisis("COVID-19", "2020-02-01", "2020-05-31"),
]

# ---------------------------------------------------------------------------
# FAST_MODE — set True to get results in ~15 min on Colab CPU.
# Set False for full-precision results used in the paper (~90 min on CPU).
#
# What changes in fast mode:
#   GC_STEP   : 10  -> 63  (Granger recomputed quarterly, not every 2 weeks)
#   GC_MAX_LAG:  5  ->  2  (2 lags instead of 5, much faster per test)
#   MAX_EPOCHS: 200 -> 60
#   PATIENCE  :  20 -> 10
# DCC, edge weights, data, evaluation are identical in both modes.
# ---------------------------------------------------------------------------
FAST_MODE = True          # <- flip to False for paper-quality run

# --- Hyperparameters (shared) ---
DCC_WINDOW   = 252        # 1-year rolling window for DCC and Granger
GC_SIG       = 0.05       # Granger p-value threshold
STRESS_DD    = -0.10      # Drawdown threshold for stress label
STRESS_VQTL  = 0.90       # Vol quantile threshold for stress label
STRESS_VOL_LOOKBACK = 252 # Rolling window for vol quantile
DY_LAGS      = 4          # VAR lags for DY baseline
DY_HORIZON   = 10         # GFEVD forecast horizon

if FAST_MODE:
    GC_STEP    = 63        # Recompute Granger every ~quarter
    GC_MAX_LAG = 2         # 2 lags: ~60% fewer regressions per test
    MAX_EPOCHS = 60
    PATIENCE   = 10
    print("[config] FAST_MODE=True  ->  ~15 min on Colab CPU")
    print("         Set FAST_MODE=False at top of file for paper-quality results.")
else:
    GC_STEP    = 10        # Full precision: recompute every 2 weeks
    GC_MAX_LAG = 5
    MAX_EPOCHS = 200
    PATIENCE   = 20
    print("[config] FAST_MODE=False  ->  full precision (~90 min on CPU)")

NODE_FEAT_DIM = 7
EDGE_FEAT_DIM = 1         # Edge weight dimension for GAT
GAT_HIDDEN    = 32
GAT_HEADS     = 4
GAT_DROPOUT   = 0.3
LR            = 1e-3
WEIGHT_DECAY  = 5e-4
THRESHOLD     = 0.5       # Stress classification cutoff
TRAIN_R, VAL_R = 0.6, 0.2

FFILL_LIMIT   = 10        # Forward-fill limit for cross-market holiday gaps

plt.rcParams.update({
    "figure.dpi": 150, "font.family": "serif",
    "font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
})
REGION_COLORS = {"Americas": "#1f77b4", "Europe": "#ff7f0e", "Asia-Pac": "#2ca02c"}

# Scaling factor for GARCH numerical stability
GARCH_SCALE = 100  # returns × 100 before fitting; std_resid is scale-invariant


# ===========================================================================
# STAGE 0: DATA
# ===========================================================================
def download_prices(start="2000-01-01", end="2024-12-31") -> pd.DataFrame:
    cache = os.path.join(DATA_DIR, "prices.pkl")
    if os.path.exists(cache):
        cached = pd.read_pickle(cache)
        # Validate cache: must have enough columns AND span enough history
        expected = set(TICKERS.keys())
        if expected.issubset(set(cached.columns)) and len(cached) > 2000:
            return cached[list(TICKERS.keys())]
        else:
            print("[data] Cache stale or truncated, re-downloading …")
            os.remove(cache)

    tickers = list(TICKERS.keys())
    print(f"[data] Downloading {len(tickers)} indices …")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, threads=True)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    prices = prices[tickers].dropna(how="all")

    # Diagnostic: show per-index data availability
    first_valid = prices.apply(lambda s: s.first_valid_index())
    last_valid = prices.apply(lambda s: s.last_valid_index())
    coverage = prices.notna().sum()
    print("[data] Per-index coverage:")
    for t in tickers:
        name = TICKERS[t]
        print(f"  {name:20s} {str(first_valid[t].date()):>12s} → {str(last_valid[t].date()):>12s}  ({coverage[t]:,d} obs)")

    # Strategy: use the MEDIAN first-valid date (not max) as common start.
    # This preserves early-starting indices even if one or two start late.
    # Indices that start after the common start will be NaN-filled.
    sorted_starts = first_valid.sort_values()
    # Use the date by which at least 80% of indices have started
    idx_80pct = int(len(sorted_starts) * 0.80)
    common_start = sorted_starts.iloc[min(idx_80pct, len(sorted_starts) - 1)]
    prices = prices.loc[common_start:]

    # Drop any index that has >30% missing data after common_start
    # (likely a data quality issue with that ticker on Yahoo Finance)
    missing_pct = prices.isna().mean()
    bad_cols = missing_pct[missing_pct > 0.30].index.tolist()
    if bad_cols:
        bad_names = [TICKERS.get(c, c) for c in bad_cols]
        print(f"[data] Dropping indices with >30% missing after {common_start.date()}: {bad_names}")
        prices = prices.drop(columns=bad_cols)

    # Forward-fill cross-market holiday gaps (generous limit for week-long holidays)
    prices = prices.ffill(limit=FFILL_LIMIT)

    # Drop rows where more than 20% of remaining indices are NaN
    min_valid = int(len(prices.columns) * 0.8)
    prices = prices.dropna(thresh=min_valid)

    # Final forward-fill for any remaining sporadic gaps
    prices = prices.ffill(limit=FFILL_LIMIT)
    # Drop any remaining NaN rows (should be very few at this point)
    prices = prices.dropna(how="any")

    print(f"[data] {prices.shape[0]:,d} trading days × {prices.shape[1]} indices from {prices.index[0].date()}")
    if prices.shape[0] < 2000:
        print(f"  WARNING: Only {prices.shape[0]} days — expected ~4,500+ for 2005-2024.")
        print(f"  This usually means Yahoo Finance returned sparse data for some indices.")
        print(f"  Consider re-running after deleting data/prices.pkl.")

    prices.to_pickle(cache)
    return prices


def download_macro() -> pd.DataFrame:
    cache = os.path.join(DATA_DIR, "macro.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    try:
        from fredapi import Fred
        fred = Fred(api_key=os.environ.get("FRED_API_KEY", "DEMO_KEY"))
        vix = fred.get_series("VIXCLS", observation_start="2000-01-01")
        try:
            usd = fred.get_series("TWEXBMTH", observation_start="2000-01-01")
        except Exception:
            usd = fred.get_series("DTWEXBGS", observation_start="2000-01-01")
        ff = fred.get_series("DFF", observation_start="2000-01-01")
        macro = pd.DataFrame({"VIX": vix, "USD": usd, "FF": ff})
        macro.index = pd.to_datetime(macro.index)
        # Forward-fill only — no bfill to avoid look-ahead bias at series start
        macro = macro.ffill()
        # Drop initial NaN rows (before the earliest series begins)
        macro = macro.dropna()
        macro.to_pickle(cache)
        return macro
    except Exception as e:
        print(f"[data] FRED failed ({e}); using synthetic macro.")
        idx = pd.bdate_range("2000-01-01", "2024-12-31")
        macro = pd.DataFrame({
            "VIX": np.random.lognormal(2.8, 0.4, len(idx)),
            "USD": np.cumsum(np.random.normal(0, 0.5, len(idx))) / 100 + 100,
            "FF": np.clip(np.random.normal(2, 1.5, len(idx)), 0, 6),
        }, index=idx)
        macro.to_pickle(cache)
        return macro


def _interpolate_snapshots(snapshots: dict, date_index: pd.DatetimeIndex, tickers: list) -> pd.DataFrame:
    """
    Linearly interpolate snapshot dicts (keyed by year) to a daily DatetimeIndex.
    Returns a DataFrame with columns = tickers, index = date_index.
    """
    years = sorted(snapshots.keys())
    # Build yearly DataFrame
    yearly = pd.DataFrame(
        {t: [snapshots[y].get(t, np.nan) for y in years] for t in tickers},
        index=pd.to_datetime([f"{y}-07-01" for y in years]),
    )
    # Reindex to daily, interpolate linearly, extend edges with ffill/bfill
    daily = yearly.reindex(date_index).interpolate(method="time", limit_direction="both")
    daily = daily.ffill().bfill()
    return daily


def compute_returns_vol_dd(prices: pd.DataFrame):
    """
    Compute log returns, realized vol, and drawdown once.
    Shared across build_features, build_stress_labels, and main pipeline.
    """
    log_returns = np.log(prices / prices.shift(1))
    realized_vol = log_returns.rolling(20).std() * np.sqrt(252)
    drawdown = (prices - prices.rolling(20).max()) / prices.rolling(20).max()
    return log_returns, realized_vol, drawdown


def build_features(
    prices: pd.DataFrame,
    macro: pd.DataFrame,
    log_returns: pd.DataFrame,
    realized_vol: pd.DataFrame,
    drawdown: pd.DataFrame,
) -> pd.DataFrame:
    """Node features: log_return, realized_vol, drawdown, vix, usd, gdp_weight, trade_openness."""
    tickers = prices.columns.tolist()
    m = macro.reindex(prices.index).ffill()
    # Drop rows at the very start where macro data hasn't begun yet
    m = m.dropna()

    vix_series = m["VIX"] if "VIX" in m.columns else pd.Series(20.0, index=prices.index)
    usd_series = m["USD"] if "USD" in m.columns else pd.Series(100.0, index=prices.index)

    # Time-varying GDP and trade openness (interpolated from snapshots)
    gdp_daily = _interpolate_snapshots(GDP_SNAPSHOTS, prices.index, tickers)
    trade_daily = _interpolate_snapshots(TRADE_OPEN_SNAPSHOTS, prices.index, tickers)

    frames = []
    for t in tickers:
        df = pd.DataFrame({
            "ticker": t,
            "log_return": log_returns[t],
            "realized_vol": realized_vol[t],
            "drawdown": drawdown[t],
            "vix": vix_series,
            "usd": usd_series,
            "gdp_w": gdp_daily[t],
            "trade_open": trade_daily[t],
        }, index=prices.index)
        frames.append(df)
    return pd.concat(frames).dropna()


def build_stress_labels(
    realized_vol: pd.DataFrame,
    drawdown: pd.DataFrame,
) -> pd.DataFrame:
    """
    Stress label: drawdown below threshold AND realized vol above rolling quantile.
    Uses a rolling window (not expanding) for the vol quantile to avoid coupling
    the label definition to the full sample distribution.
    """
    vol_thresh = realized_vol.rolling(
        STRESS_VOL_LOOKBACK, min_periods=60
    ).quantile(STRESS_VQTL)
    return ((drawdown < STRESS_DD) & (realized_vol > vol_thresh)).astype(int)


# ===========================================================================
# STAGE 1: DYNAMIC NETWORK (DCC-GARCH + GRANGER)
# ===========================================================================
def adf_check(returns: pd.DataFrame):
    print("[ADF] Stationarity check …")
    for col in returns.columns:
        s = returns[col].dropna()
        if len(s) < 50:
            continue
        p = adfuller(s, maxlag=20, autolag="AIC")[1]
        if p >= 0.05:
            print(f"  WARNING: {TICKERS.get(col, col)} non-stationary (p={p:.4f})")
    print("[ADF] Done.")


def _garch11_filter(y: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray:
    """
    Pure-numpy GARCH(1,1) variance filter.
    h[t] = omega + alpha * eps[t-1]^2 + beta * h[t-1]
    Initialises h[0] with the unconditional variance omega / (1 - alpha - beta).
    Returns the conditional standard deviations (sqrt of h).
    """
    T = len(y)
    h = np.empty(T)
    persist = alpha + beta
    # Cap persistence at 0.9999 to keep unconditional variance finite
    if persist >= 1.0:
        alpha = alpha * 0.9999 / persist
        beta  = beta  * 0.9999 / persist
        persist = 0.9999
    h[0] = omega / max(1.0 - persist, 1e-8)
    for t in range(1, T):
        h[t] = omega + alpha * y[t - 1] ** 2 + beta * h[t - 1]
        if h[t] <= 0:
            h[t] = h[t - 1]   # safety: variance must be positive
    return np.sqrt(h)


def _fit_garch11_numpy(y: np.ndarray):
    """
    Estimate GARCH(1,1) parameters by quasi-MLE using scipy.optimize.minimize.
    Demeans y first (constant mean model).
    Returns (omega, alpha, beta) and the fitted conditional std array.
    Falls back to (omega, 0.05, 0.90) if optimisation fails.
    """
    from scipy.optimize import minimize

    mu = y.mean()
    eps = y - mu

    def neg_loglik(params):
        omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
            return 1e10
        sigma = _garch11_filter(eps, omega, alpha, beta)
        # Gaussian log-likelihood
        return 0.5 * np.sum(np.log(sigma ** 2) + (eps / sigma) ** 2)

    # Starting values: EWMA-like
    var0 = eps.var()
    x0 = [var0 * 0.05, 0.05, 0.90]
    bounds = [(1e-8, None), (1e-6, 0.4999), (1e-6, 0.9999)]

    try:
        res = minimize(neg_loglik, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 300, "ftol": 1e-9})
        omega, alpha, beta = res.x
        if omega <= 0 or alpha + beta >= 1:
            raise ValueError("bad params")
    except Exception:
        # Safe fallback: EWMA-like parameters
        omega = var0 * (1 - 0.05 - 0.90)
        alpha, beta = 0.05, 0.90

    sigma = _garch11_filter(eps, omega, alpha, beta)
    return omega, alpha, beta, sigma


def fit_garch(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Fit GARCH(1,1) per index using pure numpy/scipy (no arch package needed).
    Returns standardised residuals: eps_t / sigma_t.
    Returns are scaled by GARCH_SCALE (×100) for numerical stability.
    Standardised residuals are scale-invariant so no unscaling is required.
    """
    std_r = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=float)
    for col in tqdm(returns.columns, desc="GARCH(1,1)"):
        s = returns[col].dropna()
        y = s.values * GARCH_SCALE
        try:
            _, _, _, sigma = _fit_garch11_numpy(y)
            eps = y - y.mean()
            std_r.loc[s.index, col] = eps / np.maximum(sigma, 1e-8)
        except Exception:
            # Last-resort fallback: standardise by rolling std
            eps = y - y.mean()
            roll_std = pd.Series(y).rolling(20, min_periods=5).std().fillna(
                pd.Series(y).std()).values
            std_r.loc[s.index, col] = eps / np.maximum(roll_std, 1e-8)
    return std_r.astype(float)


def dcc_correlations(std_r: pd.DataFrame) -> dict:
    """
    DCC correlation estimation (Engle 2002).
    NOTE: a=0.05, b=0.93 are commonly used fixed parameters.
    A full MLE estimation of (a, b) is a possible extension — see paper
    discussion for sensitivity analysis.
    """
    dates = std_r.dropna().index
    N = std_r.shape[1]
    Q_bar = std_r.dropna().iloc[:DCC_WINDOW].corr().values
    Q_t = Q_bar.copy()
    a, b = 0.05, 0.93
    corrs = {}
    for date in tqdm(dates, desc="DCC"):
        eps = std_r.loc[date].values.astype(float)
        if np.any(np.isnan(eps)):
            corrs[date] = np.full((N, N), np.nan)
            continue
        Q_t = (1 - a - b) * Q_bar + a * np.outer(eps, eps) + b * Q_t
        diag_sqrt = np.sqrt(np.diag(Q_t))
        diag_sqrt[diag_sqrt == 0] = 1e-8
        R = np.clip(Q_t / np.outer(diag_sqrt, diag_sqrt), -1, 1)
        np.fill_diagonal(R, 1.0)
        corrs[date] = R
    return corrs


def _granger_one_pair(args):
    """
    Worker function for parallel Granger tests.
    Tests whether series i Granger-causes series j in the sub-window.
    Returns (j, i, 1.0) if causality detected, (j, i, 0.0) otherwise.
    Runs in a separate process — must be picklable (no closures).
    """
    j, i, data_ji, maxlag, sig = args
    try:
        from statsmodels.tsa.stattools import grangercausalitytests
        if len(data_ji) < maxlag + 10:
            return j, i, 0.0
        res = grangercausalitytests(data_ji, maxlag=maxlag, verbose=False)
        pval = min(res[lag][0]["ssr_ftest"][1] for lag in range(1, maxlag + 1))
        return j, i, 1.0 if pval < sig else 0.0
    except Exception:
        return j, i, 0.0


def rolling_granger(returns: pd.DataFrame) -> dict:
    """
    Rolling Granger causality test over DCC_WINDOW-sized windows.

    Uses multiprocessing to parallelise the N*(N-1) pairwise tests.
    Falls back to single-process if multiprocessing is unavailable
    (e.g. some restricted Colab runtimes).

    grangercausalitytests(data, maxlag) tests whether the 2nd column
    Granger-causes the 1st column. To test whether ticker i causes
    ticker j, we pass columns [j, i] so that:
        H0: column i does NOT Granger-cause column j
    and store the result in gc[j, i] = 1.0 if we reject H0 (i->j).
    """
    import multiprocessing as mp

    tickers = returns.columns.tolist()
    N = len(tickers)
    dates = returns.dropna().index.tolist()
    gc_mats = {}
    prev = np.zeros((N, N))

    # Use min(cpu_count, 4) workers — Colab free has 2 vCPUs
    n_workers = min(mp.cpu_count(), 4)

    window_indices = list(range(DCC_WINDOW, len(dates), GC_STEP))
    for idx in tqdm(window_indices, desc="Granger"):
        date = dates[idx]
        sub = returns.iloc[idx - DCC_WINDOW: idx].dropna()
        if len(sub) < DCC_WINDOW * 0.8:
            gc_mats[date] = prev.copy()
            continue

        # Build all (j, i, data, maxlag, sig) tuples for this window
        tasks = []
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                pair = sub.iloc[:, [j, i]].dropna().values
                tasks.append((j, i, pair, GC_MAX_LAG, GC_SIG))

        gc = np.zeros((N, N))
        try:
            with mp.Pool(n_workers) as pool:
                results = pool.map(_granger_one_pair, tasks)
            for j, i, val in results:
                gc[j, i] = val
        except Exception:
            # Fallback: single-process (works in all environments)
            for task in tasks:
                j, i, val = _granger_one_pair(task)
                gc[j, i] = val

        prev = gc.copy()
        gc_mats[date] = gc
        # Backfill to cover the GC_STEP gap between recomputations
        for fi in range(max(0, idx - GC_STEP + 1), idx):
            if dates[fi] not in gc_mats:
                gc_mats[dates[fi]] = gc.copy()

    # Fill remaining early dates with zeros (no look-ahead bias)
    zero_mat = np.zeros((N, N))
    for d in dates:
        if d not in gc_mats:
            gc_mats[d] = zero_mat.copy()
    return gc_mats


def build_graphs(returns: pd.DataFrame) -> dict:
    print("\n=== Stage 1: Dynamic Network ===")
    import pickle
    gc_cache = os.path.join(DATA_DIR, "granger_cache.pkl")

    adf_check(returns)
    std_r = fit_garch(returns)
    corrs = dcc_correlations(std_r)

    # Cache Granger results — recomputing takes ~2 min and is deterministic
    if os.path.exists(gc_cache):
        print("[graph] Loading Granger cache …")
        with open(gc_cache, "rb") as f:
            gc = pickle.load(f)
    else:
        gc = rolling_granger(returns)
        with open(gc_cache, "wb") as f:
            pickle.dump(gc, f)
        print(f"[graph] Granger cache saved → {gc_cache}")

    common = sorted(set(corrs) & set(gc))
    adj = {}
    for d in common:
        rho = corrs[d]
        if rho is None or np.all(np.isnan(rho)):
            continue
        W = np.abs(rho) * gc[d]
        np.fill_diagonal(W, 0.0)
        adj[d] = W
    print(f"[graph] {len(adj)} daily graphs")
    return adj


def adj_to_pyg(adj: np.ndarray):
    mask = adj > 0
    src, dst = np.where(mask)
    ei = torch.tensor(np.stack([src, dst]), dtype=torch.long)
    ew = torch.tensor(adj[mask], dtype=torch.float).unsqueeze(-1)  # [E, 1] for edge_dim
    return ei, ew


# ===========================================================================
# STAGE 2: GAT MODEL
# ===========================================================================
class GAT(nn.Module):
    """
    Graph Attention Network for node-level stress classification.
    edge_dim is set so that DCC×Granger edge weights are used by the
    attention mechanism (not just topology).
    """
    def __init__(self):
        super().__init__()
        # add_self_loops=False: self-loops are semantically meaningless for
        # contagion (a market doesn't "cause" itself), and disabling them avoids
        # PyG's scatter-based self-loop addition which can fail when num_nodes
        # is inferred from edge_index and some nodes have no edges.
        self.conv1 = GATConv(
            NODE_FEAT_DIM, GAT_HIDDEN,
            heads=GAT_HEADS, dropout=GAT_DROPOUT, concat=True,
            edge_dim=EDGE_FEAT_DIM,
            add_self_loops=False,
        )
        self.conv2 = GATConv(
            GAT_HIDDEN * GAT_HEADS, GAT_HIDDEN,
            heads=1, dropout=GAT_DROPOUT, concat=False,
            edge_dim=EDGE_FEAT_DIM,
            add_self_loops=False,
        )
        self.head = nn.Sequential(
            nn.Linear(GAT_HIDDEN, 16),
            nn.ELU(),
            nn.Dropout(GAT_DROPOUT),
            nn.Linear(16, 1),
        )

    def forward(self, x, edge_index, edge_attr=None):
        if edge_index.numel() == 0:
            return torch.sigmoid(self.head(torch.zeros(x.size(0), GAT_HIDDEN, device=x.device)))
        h = F.dropout(F.elu(self.conv1(x, edge_index, edge_attr=edge_attr)), p=GAT_DROPOUT, training=self.training)
        h = F.elu(self.conv2(h, edge_index, edge_attr=edge_attr))
        return torch.sigmoid(self.head(h))


def make_dataset(feats, labels, adj_dict, tickers):
    """Build PyG Data objects with pre-pivoted feature lookup for O(1) access."""
    fcols = ["log_return", "realized_vol", "drawdown", "vix", "usd", "gdp_w", "trade_open"]

    # Pre-build lookup: feat_lookup[date][ticker] = np.array of features
    feat_lookup: Dict[pd.Timestamp, Dict[str, np.ndarray]] = {}
    for ticker in tickers:
        ticker_data = feats.loc[feats["ticker"] == ticker, fcols]
        for date in ticker_data.index:
            if date not in feat_lookup:
                feat_lookup[date] = {}
            vals = ticker_data.loc[date].values
            # Handle duplicate-index edge case
            if vals.ndim > 1:
                vals = vals[0]
            feat_lookup[date][ticker] = vals

    dataset = []
    dates = sorted(set(adj_dict) & set(labels.index))
    for date in dates:
        date_feats = feat_lookup.get(date, {})
        xlist, ylist, skip = [], [], False
        for t in tickers:
            if t not in date_feats:
                skip = True
                break
            xlist.append(date_feats[t])
            ylist.append(labels.loc[date, t] if t in labels.columns else 0)
        if skip:
            continue
        ei, ew = adj_to_pyg(adj_dict[date])
        n_nodes = len(tickers)
        graph = Data(
            x=torch.tensor(np.stack(xlist), dtype=torch.float),
            edge_index=ei,
            edge_attr=ew,
            y=torch.tensor(ylist, dtype=torch.float),
            num_nodes=n_nodes,  # explicit — prevents PyG from inferring from edge_index
        )
        graph.date = str(date.date()) if hasattr(date, "date") else str(date)
        dataset.append(graph)
    return dataset


def train_model(train_data, val_data):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GAT().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    all_y = torch.cat([graph.y for graph in train_data])
    pw = (len(all_y) - all_y.sum().item()) / max(all_y.sum().item(), 1)

    def loss_fn(pred, target):
        w = torch.where(target == 1, pw, 1.0)
        return F.binary_cross_entropy(pred, target, weight=w)

    hist = {"tl": [], "vl": [], "vf": [], "va": []}
    best_f1, best_vl, patience_ctr, best_state = 0, float("inf"), 0, None
    # Track whether we've ever seen a nonzero val F1
    seen_nonzero_f1 = False

    for ep in range(1, MAX_EPOCHS + 1):
        # --- Train ---
        model.train()
        tl = 0
        for graph in train_data:
            graph = graph.to(device)
            opt.zero_grad()
            pred = model(graph.x, graph.edge_index, edge_attr=graph.edge_attr).squeeze(-1)
            loss = loss_fn(pred, graph.y)
            loss.backward()
            opt.step()
            tl += loss.item()

        # --- Validate (memory safe) ---
        model.eval()
        val_preds, val_labels_list, vl = [], [], 0
        with torch.no_grad():
            for vstart in range(0, len(val_data), BATCH_SIZE):
                for graph in val_data[vstart:vstart + BATCH_SIZE]:
                    graph = graph.to(device)
                    p = model(graph.x, graph.edge_index,
                              edge_attr=graph.edge_attr).squeeze(-1)
                    vl += loss_fn(p, graph.y).item()
                    val_preds.append(p.cpu().numpy())
                    val_labels_list.append(graph.y.cpu().numpy())

        val_preds_arr = np.concatenate(val_preds)
        val_labels_arr = np.concatenate(val_labels_list).astype(int)
        vf = f1_score(val_labels_arr, (val_preds_arr >= THRESHOLD).astype(int), zero_division=0)
        try:
            va = roc_auc_score(val_labels_arr, val_preds_arr)
        except ValueError:
            va = 0.5

        avg_vl = vl / max(len(val_data), 1)
        hist["tl"].append(tl / max(len(train_data), 1))
        hist["vl"].append(avg_vl)
        hist["vf"].append(vf)
        hist["va"].append(va)

        if vf > 0:
            seen_nonzero_f1 = True

        # Early stopping: prefer F1 when available, fall back to val loss
        improved = False
        if seen_nonzero_f1:
            if vf > best_f1:
                best_f1 = vf
                improved = True
        else:
            # No positive val predictions yet — use val loss to avoid immediate stop
            if avg_vl < best_vl:
                best_vl = avg_vl
                improved = True

        if improved:
            patience_ctr = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_ctr += 1

        if ep % 20 == 0 or ep == 1:
            print(f"  Ep {ep:3d} | TL {hist['tl'][-1]:.4f} VL {avg_vl:.4f} F1 {vf:.4f} AUC {va:.4f}")
        if patience_ctr >= PATIENCE:
            metric_used = "F1" if seen_nonzero_f1 else "val_loss"
            print(f"  Early stop @ {ep} (on {metric_used})")
            break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return model, hist


def evaluate(model, data, label="GAT"):
    device = next(model.parameters()).device
    model.eval()
    all_preds, all_labels, detail = [], [], []
    with torch.no_grad():
        for graph in data:
            graph = graph.to(device)
            p = model(graph.x, graph.edge_index, edge_attr=graph.edge_attr).squeeze(-1).cpu().numpy()
            y = graph.y.cpu().numpy()
            all_preds.append(p)
            all_labels.append(y)
            detail.append({
                "date": graph.date,
                "prob": p,
                "pred": (p >= THRESHOLD).astype(int),
                "true": y.astype(int),
            })

    preds_arr = np.concatenate(all_preds)
    labels_arr = np.concatenate(all_labels).astype(int)
    binary = (preds_arr >= THRESHOLD).astype(int)
    f1 = f1_score(labels_arr, binary, zero_division=0)
    prec = precision_score(labels_arr, binary, zero_division=0)
    rec = recall_score(labels_arr, binary, zero_division=0)
    try:
        auc = roc_auc_score(labels_arr, preds_arr)
    except ValueError:
        auc = 0.5

    print(f"\n  {label}: F1={f1:.4f}  AUC={auc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}")
    return {"model": label, "f1": f1, "auroc": auc, "precision": prec, "recall": rec, "detail": detail}


# ===========================================================================
# STAGE 3: DIEBOLD-YILMAZ BASELINE
# ===========================================================================
def gfevd(var_res, H=DY_HORIZON):
    """
    Generalized Forecast Error Variance Decomposition (Diebold-Yilmaz 2012).
    Uses variance (diagonal of sigma_u) for normalization per the DY formula:
        theta_{ij} = sigma_{jj}^{-1} * sum_h (e_i' Phi_h Sigma e_j)^2
                     / sum_h (e_i' Phi_h Sigma Phi_h' e_i)
    """
    N = var_res.neqs
    sigma = var_res.sigma_u
    variance_diag = np.diag(sigma)
    ma = var_res.ma_rep(maxn=H)
    theta = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            num, den = 0.0, 0.0
            ej = np.zeros(N)
            ej[j] = 1
            for h in range(H + 1):
                phi = ma[h]
                num += (phi[i] @ sigma @ ej) ** 2 / variance_diag[j]
                den += phi[i] @ sigma @ phi[i]
            theta[i, j] = num / max(den, 1e-12)
    row_sums = theta.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return theta / row_sums


def dy_baseline(returns: pd.DataFrame, labels: pd.DataFrame):
    """
    Diebold-Yilmaz spillover baseline.
    DY is computed every DY_STEP days, then forward-filled to daily frequency
    so the comparison with the daily GAT model is fair.
    """
    DY_STEP = 20  # recompute DY every N days

    print("\n=== Stage 3: DY Baseline ===")
    tickers = returns.columns.tolist()
    dates = returns.index.tolist()
    preds = {}
    hist_tracker = {t: [] for t in tickers}

    for idx in tqdm(range(DCC_WINDOW, len(dates), DY_STEP), desc="DY"):
        sub = returns.iloc[idx - DCC_WINDOW: idx].dropna()
        if len(sub) < DCC_WINDOW * 0.7:
            continue
        try:
            vr = VAR(sub.values).fit(maxlags=DY_LAGS, ic=None)
            theta = gfevd(vr)
            np.fill_diagonal(theta, 0)
            from_others = theta.sum(axis=1)
            row = {}
            for j, t in enumerate(tickers):
                hist_tracker[t].append(from_others[j])
                if len(hist_tracker[t]) > 10:
                    row[t] = min(from_others[j] / max(np.quantile(hist_tracker[t], 0.85), 1e-8), 1.0)
                else:
                    row[t] = 0.0
            preds[dates[idx]] = row
        except (np.linalg.LinAlgError, ValueError):
            continue

    pdf = pd.DataFrame(preds).T
    pdf.index = pd.to_datetime(pdf.index)

    # Forward-fill DY predictions to daily frequency for fair comparison with GAT
    all_dates = pd.DatetimeIndex(dates)
    pdf = pdf.reindex(all_dates).ffill()

    # Evaluate
    common_d = pdf.index.intersection(labels.index)
    common_t = [c for c in pdf.columns if c in labels.columns]
    if len(common_d) == 0:
        return {"model": "DY", "f1": 0, "auroc": .5, "precision": 0, "recall": 0, "detail": []}

    p = pdf.loc[common_d, common_t].values.flatten()
    t = labels.loc[common_d, common_t].values.flatten()
    mask = ~(np.isnan(p) | np.isnan(t))
    p, t = p[mask], t[mask].astype(int)
    pb = (p >= THRESHOLD).astype(int)
    f1 = f1_score(t, pb, zero_division=0)
    prec = precision_score(t, pb, zero_division=0)
    rec = recall_score(t, pb, zero_division=0)
    try:
        auc = roc_auc_score(t, p)
    except ValueError:
        auc = 0.5
    print(f"  DY Baseline: F1={f1:.4f}  AUC={auc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}")
    return {"model": "DY", "f1": f1, "auroc": auc, "precision": prec, "recall": rec, "detail": []}


# ===========================================================================
# FIGURES
# ===========================================================================
def _save(fig, name):
    fig.savefig(os.path.join(FIGURES_DIR, f"{name}.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_network(adj, tickers, title, fname):
    G = nx.DiGraph()
    names = [TICKERS.get(t, t) for t in tickers]
    for i, n in enumerate(names):
        G.add_node(n, region=REGIONS.get(tickers[i], "Asia-Pac"))
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and adj[i, j] > 0.05:
                G.add_edge(names[i], names[j], weight=adj[i, j])
    fig, ax = plt.subplots(figsize=(12, 10))
    pos = nx.spring_layout(G, seed=42, k=2)
    colors = [REGION_COLORS.get(G.nodes[n]["region"], "#999") for n in G.nodes]
    ew = [G[u][v]["weight"] * 5 for u, v in G.edges()]
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=600, alpha=.85, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=7, font_weight="bold", ax=ax)
    nx.draw_networkx_edges(
        G, pos, width=ew, alpha=.4, edge_color="#555", arrows=True,
        arrowsize=10, connectionstyle="arc3,rad=0.1", ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")
    for r, c in REGION_COLORS.items():
        ax.scatter([], [], c=c, s=100, label=r)
    ax.legend(loc="lower left", fontsize=9)
    _save(fig, fname)


def plot_comparison(gat_r, dy_r):
    metrics = ["f1", "auroc", "precision", "recall"]
    metric_labels = ["F1", "AUROC", "Precision", "Recall"]
    x = np.arange(len(metrics))
    w = .35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, [gat_r[m] for m in metrics], w, label="GAT (Ours)", color="#2ca02c", alpha=.85)
    ax.bar(x + w / 2, [dy_r[m] for m in metrics], w, label="DY Baseline", color="#ff7f0e", alpha=.85)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("GAT vs. Diebold-Yilmaz", fontweight="bold")
    _save(fig, "comparison")


def plot_training(hist):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ep = range(1, len(hist["tl"]) + 1)
    axes[0].plot(ep, hist["tl"], label="Train")
    axes[0].plot(ep, hist["vl"], label="Val")
    axes[0].legend()
    axes[0].set_title("Loss")
    axes[1].plot(ep, hist["vf"], color="#2ca02c")
    axes[1].set_title("Val F1")
    axes[2].plot(ep, hist["va"], color="#d62728")
    axes[2].set_title("Val AUROC")
    fig.suptitle("Training Progress", fontweight="bold")
    fig.tight_layout()
    _save(fig, "training")


def plot_stress_heatmap(stress_labels):
    names = [TICKERS.get(c, c) for c in stress_labels.columns]
    data = stress_labels.copy()
    data.columns = names
    if len(data) > 200:
        data = data.iloc[::max(1, len(data) // 200)]
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(data.T, cmap="YlOrRd", cbar_kws={"label": "Stress"}, xticklabels=50, ax=ax)
    ax.set_title("Stress Labels Over Time", fontweight="bold")
    _save(fig, "stress_heatmap")


# ===========================================================================
# MAIN PIPELINE
# ===========================================================================
def main():
    print("=" * 70)
    print("  GNN Financial Contagion — Full Pipeline")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 70)

    # Stage 0: Data
    prices = download_prices()
    macro = download_macro()

    # Derive tickers from the actual downloaded data (some indices may have been
    # dropped due to poor Yahoo Finance coverage)
    tickers = prices.columns.tolist()
    print(f"  Using {len(tickers)} indices")

    # Compute shared derived series once (avoids triple computation)
    log_returns, realized_vol, drawdown = compute_returns_vol_dd(prices)
    returns = log_returns.dropna()

    feats = build_features(prices, macro, log_returns, realized_vol, drawdown)
    stress_labels = build_stress_labels(realized_vol, drawdown)
    print(f"  {prices.shape[0]} days, {prices.shape[1]} indices, {stress_labels.sum().sum():.0f} stressed obs")

    # Stage 1: Dynamic network
    adj = build_graphs(returns)

    # Network snapshots
    sdates = sorted(adj.keys())
    for target, lbl, fn in [
        (pd.Timestamp("2006-06-15"), "Calm (2006)", "net_calm"),
        (pd.Timestamp("2008-10-15"), "Crisis (2008)", "net_crisis"),
    ]:
        nearest = min(sdates, key=lambda d: abs(d - target))
        plot_network(adj[nearest], tickers, f"Market Network — {lbl}", fn)

    # Stage 2: GAT
    print("\n=== Stage 2: GAT ===")
    import gc as _gc
    _gc.collect()  # free memory before building dataset
    dataset = make_dataset(feats, stress_labels, adj, tickers)
    _gc.collect()  # free memory after building dataset
    print(f"  {len(dataset)} daily graph snapshots")
    if len(dataset) > 0:
        print(f"  Date range: {dataset[0].date} → {dataset[-1].date}")

    # --- Chronological split with validation stress guarantee ---
    # The naive 60/20/20 split can place the validation window entirely in a calm
    # period, leaving zero positive labels → F1=0 every epoch → immediate early stop.
    # Fix: scan backward from the default val-end to find a split where val has ≥1%
    # positive rate. If that fails, fall back to the naive split with a warning.
    n = len(dataset)
    tr_end = int(n * TRAIN_R)
    va_end = int(n * (TRAIN_R + VAL_R))

    def _pos_rate(data_slice):
        if len(data_slice) == 0:
            return 0.0
        ys = torch.cat([g.y for g in data_slice])
        return ys.sum().item() / max(len(ys), 1)

    # Try shifting the val window earlier if it has no stressed obs
    best_tr_end = tr_end
    for shift in range(0, tr_end - int(n * 0.3), 20):
        candidate_tr_end = tr_end - shift
        candidate_va_end = candidate_tr_end + (va_end - tr_end)
        va_candidate = dataset[candidate_tr_end:candidate_va_end]
        if _pos_rate(va_candidate) >= 0.01:
            best_tr_end = candidate_tr_end
            break

    tr = dataset[:best_tr_end]
    va = dataset[best_tr_end:best_tr_end + (va_end - tr_end)]
    te = dataset[best_tr_end + (va_end - tr_end):]

    tr_pos = _pos_rate(tr)
    va_pos = _pos_rate(va)
    te_pos = _pos_rate(te)
    print(f"  Train {len(tr)} ({tr_pos:.1%} stressed) | Val {len(va)} ({va_pos:.1%} stressed) | Test {len(te)} ({te_pos:.1%} stressed)")
    if va_pos == 0:
        print("  WARNING: Validation set has no stressed observations. Early stopping may be unreliable.")

    # Normalize features using train statistics.
    # Normalize the FULL dataset so crisis backtesting graphs are also normalized.
    all_x = torch.cat([graph.x for graph in tr])
    norm_mu, norm_sig = all_x.mean(0), all_x.std(0)
    norm_sig[norm_sig < 1e-8] = 1
    for graph in dataset:
        graph.x = (graph.x - norm_mu) / norm_sig

    model, hist = train_model(tr, va)
    plot_training(hist)
    gat_res = evaluate(model, te, "GAT")
    plot_stress_heatmap(stress_labels)

    # Stage 3: DY Baseline
    dy_res = dy_baseline(returns, stress_labels)

    # Comparison table
    plot_comparison(gat_res, dy_res)
    comp = pd.DataFrame([
        {
            "Model": "GAT",
            "F1": gat_res["f1"], "AUROC": gat_res["auroc"],
            "Precision": gat_res["precision"], "Recall": gat_res["recall"],
        },
        {
            "Model": "DY",
            "F1": dy_res["f1"], "AUROC": dy_res["auroc"],
            "Precision": dy_res["precision"], "Recall": dy_res["recall"],
        },
    ])
    print(f"\n{'=' * 50}\n  COMPARISON\n{'=' * 50}\n{comp.to_string(index=False)}")
    comp.to_csv(os.path.join(RESULTS_DIR, "comparison.csv"), index=False)

    # Crisis backtesting — uses full (normalized) dataset, not just the test split
    print("\n=== Crisis Backtesting ===")
    for cw in CRISES:
        cw_start = str(cw.start)
        cw_end = str(cw.end)
        cd = [graph for graph in dataset if cw_start <= graph.date <= cw_end]
        if len(cd) < 5:
            print(f"  {cw.name}: insufficient data ({len(cd)} snapshots)")
            continue
        evaluate(model, cd, f"GAT — {cw.name}")

    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "gat.pt"))
    print(f"\n  Done. Figures → {FIGURES_DIR}/  Results → {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
