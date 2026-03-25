"""
Time-series aggregation utilities.

This module aggregates post-level data into time-series features used to test
the theoretical predictions.

Core output features
--------------------
- X_H, X_M, X_L: public emotion shares
- a = X_H + X_L = 1 - X_M: Activity, i.e. the absence of medium-arousal posts
- Q = X_H - X_L: polarization direction
- p_risk_mainstream, p_risk_wemedia: media risk-reporting shares

Typical usage
-------------
    df_ts = aggregate_time_series(df, time_col='publish_time', freq='1H')
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Literal, Optional, List, Dict, Any
from dataclasses import dataclass


OFFICIAL_NARRATIVE_TYPES = ("mainstream", "government")


@dataclass
class TimeSeriesConfig:
    """Configuration for time-series aggregation."""
    time_col: str = "publish_time"
    emotion_col: str = "emotion_class"
    risk_col: str = "risk_class"
    user_type_col: str = "user_type"
    freq: str = "1h"  # Time window, e.g. 1h, 4h, or 1D; pandas>=2.2 prefers lowercase h
    min_posts: int = 5  # Minimum posts required for a valid window


def aggregate_time_series(
    df: pd.DataFrame,
    config: Optional[TimeSeriesConfig] = None,
) -> pd.DataFrame:
    """
    Aggregate post-level data into a time series.
    
    Parameters
    ----------
    df : pd.DataFrame
        Post-level DataFrame; must contain the following columns:
        - time_col: Publish timestamp
        - emotion_col: Emotion class (H/M/L)
        - user_type_col: User type (mainstream/wemedia/public/...)
        - risk_col (optional): Risk class (risk/norisk)
    config : TimeSeriesConfig
        Aggregation configuration
        
    Returns
    -------
    pd.DataFrame
        Aggregated time-series DataFrame with the following columns:
        - time_window: time window
        - X_H, X_M, X_L: public emotion shares
        - a: Activity = 1 - X_M
        - Q: Polarization = X_H - X_L
        - p_risk_mainstream: mainstream-media risk share
        - p_risk_wemedia: we-media risk share
        - n_posts: total posts
        - n_public: public posts
        - n_mainstream: mainstream-media posts
        - n_wemedia: we-media posts
    """
    if config is None:
        config = TimeSeriesConfig()
    
    # Copy and preprocess.
    df = df.copy()
    try:
        df[config.time_col] = pd.to_datetime(df[config.time_col], errors="coerce", format="mixed")
    except TypeError:
        df[config.time_col] = pd.to_datetime(df[config.time_col], errors="coerce")
    
    # Create time windows.
    df["time_window"] = df[config.time_col].dt.floor(config.freq)
    
    # Aggregate by time window.
    results = []
    
    for window, group in df.groupby("time_window"):
        row = {"time_window": window}
        
        # Total post count.
        row["n_posts"] = len(group)
        
        # Public emotion distribution, computed on public users only.
        public_posts = group[group[config.user_type_col] == "public"]
        row["n_public"] = len(public_posts)
        
        if len(public_posts) >= config.min_posts:
            emotions = public_posts[config.emotion_col].value_counts(normalize=True)
            row["X_H"] = emotions.get("H", 0.0)
            row["X_M"] = emotions.get("M", 0.0)
            row["X_L"] = emotions.get("L", 0.0)
        else:
            row["X_H"] = np.nan
            row["X_M"] = np.nan
            row["X_L"] = np.nan
        
        # Activity and polarization.
        if not np.isnan(row.get("X_H", np.nan)):
            row["a"] = row["X_H"] + row["X_L"]  # Activity = 1 - X_M
            row["Q"] = row["X_H"] - row["X_L"]  # Polarization direction
        else:
            row["a"] = np.nan
            row["Q"] = np.nan
        
        # Mainstream-media risk share.
        mainstream = group[group[config.user_type_col] == "mainstream"]
        row["n_mainstream"] = len(mainstream)
        if len(mainstream) > 0 and config.risk_col in group.columns:
            row["p_risk_mainstream"] = (mainstream[config.risk_col] == "risk").mean()
        else:
            row["p_risk_mainstream"] = np.nan
        
        # We-media risk share.
        wemedia = group[group[config.user_type_col] == "wemedia"]
        row["n_wemedia"] = len(wemedia)
        if len(wemedia) > 0 and config.risk_col in group.columns:
            row["p_risk_wemedia"] = (wemedia[config.risk_col] == "risk").mean()
        else:
            row["p_risk_wemedia"] = np.nan
        
        # Government accounts.
        gov = group[group[config.user_type_col] == "government"]
        row["n_government"] = len(gov)
        
        results.append(row)
    
    df_ts = pd.DataFrame(results)
    df_ts = df_ts.sort_values("time_window").reset_index(drop=True)
    
    return df_ts


def calculate_rolling_stats(
    df_ts: pd.DataFrame,
    window_size: int = 6,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute rolling-window statistics used for critical-slowing-down detection.
    
    Parameters
    ----------
    df_ts : pd.DataFrame
        Time-series data
    window_size : int
        Rolling-window size
    columns : List[str], optional
        Columns to compute; defaults to ["a", "Q"]
        
    Returns
    -------
    pd.DataFrame
        Time series with rolling statistics
    """
    df_ts = df_ts.copy()
    
    if columns is None:
        columns = ["a", "Q"]
    
    for col in columns:
        if col in df_ts.columns:
            # Rolling mean.
            df_ts[f"{col}_rolling_mean"] = df_ts[col].rolling(window_size, min_periods=1).mean()
            # Rolling variance.
            df_ts[f"{col}_rolling_var"] = df_ts[col].rolling(window_size, min_periods=1).var()
            # Rolling standard deviation.
            df_ts[f"{col}_rolling_std"] = df_ts[col].rolling(window_size, min_periods=1).std()
    
    return df_ts


def calculate_autocorrelation(
    series: pd.Series,
    lag: int = 1,
) -> float:
    """
    Compute the lag-k autocorrelation coefficient.
    
    Parameters
    ----------
    series : pd.Series
        Time series
    lag : int
        Lag order
        
    Returns
    -------
    float
        Autocorrelation coefficient
    """
    series = series.dropna()
    if len(series) <= lag:
        return np.nan
    
    x = series.values
    x = x - x.mean()
    
    x1 = x[:-lag]
    x2 = x[lag:]
    
    denom = np.sqrt(np.sum(x1**2) * np.sum(x2**2))
    if denom == 0:
        return 0.0
    
    return float(np.sum(x1 * x2) / denom)


def calculate_rolling_ac1(
    df_ts: pd.DataFrame,
    column: str = "Q",
    window_size: int = 12,
) -> pd.DataFrame:
    """
    Compute rolling lag-1 autocorrelation as a critical-slowing-down signal.
    
    Parameters
    ----------
    df_ts : pd.DataFrame
        Time-series data
    column : str
        Target column
    window_size : int
        Rolling-window size
        
    Returns
    -------
    pd.DataFrame
        Time series with rolling AC1
    """
    df_ts = df_ts.copy()
    
    ac1_values = []
    series = df_ts[column].values
    
    for i in range(len(series)):
        if i < window_size - 1:
            ac1_values.append(np.nan)
        else:
            window = series[i - window_size + 1 : i + 1]
            window = window[~np.isnan(window)]
            if len(window) > 2:
                ac1 = calculate_autocorrelation(pd.Series(window), lag=1)
                ac1_values.append(ac1)
            else:
                ac1_values.append(np.nan)
    
    df_ts[f"{column}_rolling_ac1"] = ac1_values
    
    return df_ts


def calculate_r_proxy(df_ts: pd.DataFrame) -> pd.Series:
    """
    Compute the proxy for r, i.e. the relative absence of mainstream media.
    
    r_proxy = n_wemedia / (n_mainstream + n_government + n_wemedia)
    
    Higher r_proxy means stronger we-media dominance and a system closer to high r.
    Lower r_proxy means stronger mainstream dominance and a system closer to low r.
    
    Parameters
    ----------
    df_ts : pd.DataFrame
        Time-series data
        
    Returns
    -------
    pd.Series
        r_proxy series
    """
    n_mainstream = df_ts.get("n_mainstream", 0)
    n_government = df_ts.get("n_government", 0)
    total_media = n_mainstream + n_government + df_ts["n_wemedia"]
    # Avoid division by zero.
    r_proxy = df_ts["n_wemedia"] / total_media.replace(0, np.nan)
    return r_proxy


def calculate_feedback_balance(df_ts: pd.DataFrame) -> pd.Series:
    """
    Compute the balance between positive and negative feedback.
    
    When p_risk_mainstream ≈ p_risk_wemedia, the feedback structure is close to symmetric.
    
    balance = |p_risk_mainstream - p_risk_wemedia|
    
    Small balance values indicate near symmetry and therefore a greater chance of a transition.
    Large balance values indicate asymmetry and therefore smoother change.
    
    Parameters
    ----------
    df_ts : pd.DataFrame
        Time-series data
        
    Returns
    -------
    pd.Series
        feedback_balance series
    """
    if "p_risk_mainstream" in df_ts.columns and "p_risk_wemedia" in df_ts.columns:
        balance = (df_ts["p_risk_mainstream"] - df_ts["p_risk_wemedia"]).abs()
        return balance
    return pd.Series([np.nan] * len(df_ts))


def get_topic_summary(df_ts: pd.DataFrame, topic_name: str = "") -> Dict[str, Any]:
    """
    Compute topic-level summary statistics.
    
    Parameters
    ----------
    df_ts : pd.DataFrame
        Time-series data
    topic_name : str
        Topic name
        
    Returns
    -------
    Dict[str, Any]
        Summary statistics
    """
    valid_a = df_ts["a"].dropna()
    valid_Q = df_ts["Q"].dropna()
    
    # Compute r_proxy.
    r_proxy = calculate_r_proxy(df_ts)
    valid_r = r_proxy.dropna()
    
    summary = {
        "topic_name": topic_name,
        "n_windows": len(df_ts),
        "n_valid_windows": len(valid_a),
        "total_posts": df_ts["n_posts"].sum(),
        "duration_hours": (df_ts["time_window"].max() - df_ts["time_window"].min()).total_seconds() / 3600,
        
        # Activity summary (a = 1 - X_M, the absence of medium-arousal posts).
        "a_mean": valid_a.mean() if len(valid_a) > 0 else np.nan,
        "a_max": valid_a.max() if len(valid_a) > 0 else np.nan,
        "a_min": valid_a.min() if len(valid_a) > 0 else np.nan,
        "a_std": valid_a.std() if len(valid_a) > 0 else np.nan,
        
        # r_proxy summary (relative absence of mainstream media).
        "r_proxy_mean": valid_r.mean() if len(valid_r) > 0 else np.nan,
        "r_proxy_max": valid_r.max() if len(valid_r) > 0 else np.nan,
        "r_proxy_std": valid_r.std() if len(valid_r) > 0 else np.nan,
        
        # Polarization summary.
        "Q_mean": valid_Q.mean() if len(valid_Q) > 0 else np.nan,
        "Q_abs_max": valid_Q.abs().max() if len(valid_Q) > 0 else np.nan,
        "Q_std": valid_Q.std() if len(valid_Q) > 0 else np.nan,
        
        # Mean emotion shares.
        "X_H_mean": df_ts["X_H"].mean(),
        "X_M_mean": df_ts["X_M"].mean(),
        "X_L_mean": df_ts["X_L"].mean(),
        
        # Media distribution totals.
        "n_mainstream_total": df_ts["n_mainstream"].sum(),
        "n_wemedia_total": df_ts["n_wemedia"].sum(),
        "n_public_total": df_ts["n_public"].sum(),
    }
    
    return summary
