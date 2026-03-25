"""
Hypothesis-testing utilities.

This module evaluates the core empirical expectation that higher activity ``a``
is associated with sharper emotional transitions.

Main capabilities
-----------------
1. Compute jump metrics (peak dP/dt, changepoints)
2. Detect critical-slowing-down signals (AC1 and variance trends)
3. Test correlations between ``a`` and jump indicators

Typical usage
-------------
    metrics = calculate_jump_metrics(df_ts)
    csd_signals = detect_csd_signals(df_ts)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, List
from scipy import stats
from dataclasses import dataclass


@dataclass
class JumpMetrics:
    """Summary jump metrics."""
    dP_dt_max: float  # Peak absolute polarization derivative
    dP_dt_max_time: pd.Timestamp  # Time of the peak derivative
    da_dt_max: float  # Peak absolute activity derivative
    n_changepoints: int  # Number of detected changepoints
    changepoint_times: List[pd.Timestamp]  # Changepoint timestamps
    jump_score: float  # Composite jump score in [0, 1]


@dataclass  
class CSDSignals:
    """Critical-slowing-down signals."""
    ac1_trend: float  # AC1 trend (positive = rising)
    var_trend: float  # Variance trend (positive = rising)
    ac1_before_peak: float  # AC1 prior to the peak
    var_before_peak: float  # Variance prior to the peak
    csd_detected: bool  # Whether CSD is detected


def calculate_derivative(series: pd.Series, dt: float = 1.0) -> pd.Series:
    """
    Compute the derivative (rate of change) of a time series.

    Parameters
    ----------
    series : pd.Series
        Input time series.
    dt : float
        Time step.

    Returns
    -------
    pd.Series
        Derivative series.
    """
    return series.diff() / dt


def calculate_jump_metrics(
    df_ts: pd.DataFrame,
    Q_col: str = "Q",
    a_col: str = "a",
    time_col: str = "time_window",
    changepoint_penalty: float = 3.0,
) -> JumpMetrics:
    """
    Compute jump metrics from a topic-level time series.

    Parameters
    ----------
    df_ts : pd.DataFrame
        Time-series data.
    Q_col : str
        Polarization column.
    a_col : str
        Activity column.
    time_col : str
        Timestamp column.
    changepoint_penalty : float
        Penalty for changepoint detection; larger values yield fewer breaks.

    Returns
    -------
    JumpMetrics
        Computed jump metrics.
    """
    df = df_ts.copy().dropna(subset=[Q_col, a_col])
    
    if len(df) < 3:
        return JumpMetrics(
            dP_dt_max=0.0,
            dP_dt_max_time=pd.NaT,
            da_dt_max=0.0,
            n_changepoints=0,
            changepoint_times=[],
            jump_score=0.0,
        )
    
    # 1. Compute derivatives
    dQ_dt = calculate_derivative(df[Q_col].abs())  # Use the derivative of |Q|
    da_dt = calculate_derivative(df[a_col])
    
    # 2. Locate peak changes
    dQ_dt_abs = dQ_dt.abs()
    dP_dt_max = dQ_dt_abs.max() if len(dQ_dt_abs.dropna()) > 0 else 0.0
    
    if dP_dt_max > 0:
        peak_idx = dQ_dt_abs.idxmax()
        dP_dt_max_time = df.loc[peak_idx, time_col] if peak_idx in df.index else pd.NaT
    else:
        dP_dt_max_time = pd.NaT
    
    da_dt_max = da_dt.abs().max() if len(da_dt.dropna()) > 0 else 0.0
    
    # 3. Changepoint detection
    changepoint_times = []
    n_changepoints = 0
    
    try:
        import ruptures as rpt
        
        signal = df[Q_col].abs().values
        signal = signal[~np.isnan(signal)]
        
        if len(signal) > 10:
            algo = rpt.Pelt(model="rbf").fit(signal)
            change_points = algo.predict(pen=changepoint_penalty)
            # Exclude the final point, which is always returned as a break
            change_points = [cp for cp in change_points if cp < len(signal)]
            n_changepoints = len(change_points)
            
            # Map changepoints back to timestamps
            valid_times = df[time_col].iloc[:len(signal)]
            changepoint_times = [valid_times.iloc[cp] for cp in change_points if cp < len(valid_times)]
    except ImportError:
        # Skip changepoint detection when ruptures is unavailable
        pass
    except Exception:
        pass
    
    # 4. Composite jump score
    # Normalize each ingredient to [0, 1] and combine them
    dP_dt_norm = min(dP_dt_max / 0.5, 1.0)  # Treat 0.5 as a large derivative
    n_cp_norm = min(n_changepoints / 3.0, 1.0)  # Treat three changepoints as many
    
    jump_score = 0.6 * dP_dt_norm + 0.4 * n_cp_norm
    
    return JumpMetrics(
        dP_dt_max=dP_dt_max,
        dP_dt_max_time=dP_dt_max_time,
        da_dt_max=da_dt_max,
        n_changepoints=n_changepoints,
        changepoint_times=changepoint_times,
        jump_score=jump_score,
    )


def detect_csd_signals(
    df_ts: pd.DataFrame,
    Q_col: str = "Q",
    window_size: int = 6,
    peak_time: Optional[pd.Timestamp] = None,
    lookback: int = 12,
) -> CSDSignals:
    """
    Detect critical-slowing-down signals.

    Parameters
    ----------
    df_ts : pd.DataFrame
        Time-series data.
    Q_col : str
        Polarization column.
    window_size : int
        Rolling-window size.
    peak_time : pd.Timestamp, optional
        Peak timestamp used to examine pre-peak signals.
    lookback : int
        Number of steps to look back from the peak.

    Returns
    -------
    CSDSignals
        Estimated critical-slowing-down signals.
    """
    df = df_ts.copy()
    series = df[Q_col].dropna()
    
    if len(series) < window_size + 2:
        return CSDSignals(
            ac1_trend=0.0,
            var_trend=0.0,
            ac1_before_peak=np.nan,
            var_before_peak=np.nan,
            csd_detected=False,
        )
    
    # Compute rolling AC1 and variance
    from .time_series import calculate_rolling_ac1, calculate_rolling_stats
    
    df = calculate_rolling_ac1(df, column=Q_col, window_size=window_size)
    df = calculate_rolling_stats(df, window_size=window_size, columns=[Q_col])
    
    ac1_col = f"{Q_col}_rolling_ac1"
    var_col = f"{Q_col}_rolling_var"
    
    # Estimate trends via linear-regression slopes
    def calc_trend(series: pd.Series) -> float:
        valid = series.dropna()
        if len(valid) < 3:
            return 0.0
        x = np.arange(len(valid))
        slope, _, _, _, _ = stats.linregress(x, valid.values)
        return slope
    
    ac1_trend = calc_trend(df[ac1_col]) if ac1_col in df.columns else 0.0
    var_trend = calc_trend(df[var_col]) if var_col in df.columns else 0.0
    
    # Signals before the peak
    ac1_before_peak = np.nan
    var_before_peak = np.nan
    
    if peak_time is not None and "time_window" in df.columns:
        peak_idx = df[df["time_window"] <= peak_time].index
        if len(peak_idx) > lookback:
            before_peak = df.loc[peak_idx[-lookback:]]
            ac1_before_peak = before_peak[ac1_col].mean() if ac1_col in before_peak.columns else np.nan
            var_before_peak = before_peak[var_col].mean() if var_col in before_peak.columns else np.nan
    
    # Flag CSD when both AC1 and variance trend upward
    csd_detected = (ac1_trend > 0.01) and (var_trend > 0)
    
    return CSDSignals(
        ac1_trend=ac1_trend,
        var_trend=var_trend,
        ac1_before_peak=ac1_before_peak,
        var_before_peak=var_before_peak,
        csd_detected=csd_detected,
    )


def test_a_jump_correlation(
    topic_data: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Test the correlation between activity ``a`` and jump metrics.

    Parameters
    ----------
    topic_data : List[Dict]
        Per-topic summary records, expected to include:
        - a_mean: mean activity
        - a_max: peak activity
        - jump_score: composite jump score

    Returns
    -------
    Dict[str, Any]
        Correlation-test results.
    """
    if len(topic_data) < 3:
        return {
            "n_topics": len(topic_data),
            "error": "Insufficient sample size (at least 3 topics required)",
        }
    
    df = pd.DataFrame(topic_data)
    
    results = {
        "n_topics": len(df),
    }
    
    # a_mean vs jump_score
    if "a_mean" in df.columns and "jump_score" in df.columns:
        valid = df[["a_mean", "jump_score"]].dropna()
        if len(valid) >= 3:
            r, p = stats.pearsonr(valid["a_mean"], valid["jump_score"])
            results["a_mean_vs_jump"] = {
                "correlation": r,
                "p_value": p,
                "significant": p < 0.05,
            }
    
    # a_max vs jump_score
    if "a_max" in df.columns and "jump_score" in df.columns:
        valid = df[["a_max", "jump_score"]].dropna()
        if len(valid) >= 3:
            r, p = stats.pearsonr(valid["a_max"], valid["jump_score"])
            results["a_max_vs_jump"] = {
                "correlation": r,
                "p_value": p,
                "significant": p < 0.05,
            }
    
    return results


def test_r_a_interaction(
    df_ts: pd.DataFrame,
    volatility_col: str = "Q",
) -> Dict[str, Any]:
    """
    Test the interaction between ``r_proxy`` and ``a``.

    The theoretical prediction is that topics with both high ``r_proxy`` and high
    ``a`` are most fragile and therefore most volatile.

    Parameters
    ----------
    df_ts : pd.DataFrame
        Time-series data.
    volatility_col : str
        Column used as the volatility measure.

    Returns
    -------
    Dict[str, Any]
        Interaction-test results.
    """
    from .time_series import calculate_r_proxy
    
    df = df_ts.copy()
    df["r_proxy"] = calculate_r_proxy(df)
    
    # Compute volatility as a rolling standard deviation
    df["volatility"] = df[volatility_col].rolling(6, min_periods=1).std()
    
    # Remove missing values
    valid = df[["r_proxy", "a", "volatility"]].dropna()
    
    if len(valid) < 10:
        return {"error": "Insufficient data", "n_samples": len(valid)}
    
    results = {"n_samples": len(valid)}
    
    # 1. Correlation between r_proxy and volatility
    r_vol, p_vol = stats.pearsonr(valid["r_proxy"], valid["volatility"])
    results["r_proxy_vs_volatility"] = {
        "correlation": r_vol,
        "p_value": p_vol,
        "significant": p_vol < 0.05,
    }
    
    # 2. Correlation between a and volatility
    a_vol, p_a = stats.pearsonr(valid["a"], valid["volatility"])
    results["a_vs_volatility"] = {
        "correlation": a_vol,
        "p_value": p_a,
        "significant": p_a < 0.05,
    }
    
    # 3. Interaction effect (simplified grouped comparison)
    r_median = valid["r_proxy"].median()
    a_median = valid["a"].median()
    
    # Group observations into quadrants
    high_r_high_a = valid[(valid["r_proxy"] > r_median) & (valid["a"] > a_median)]["volatility"]
    low_r_low_a = valid[(valid["r_proxy"] <= r_median) & (valid["a"] <= a_median)]["volatility"]
    
    if len(high_r_high_a) > 2 and len(low_r_low_a) > 2:
        t_stat, p_interaction = stats.ttest_ind(high_r_high_a, low_r_low_a)
        results["interaction_effect"] = {
            "high_r_high_a_volatility": high_r_high_a.mean(),
            "low_r_low_a_volatility": low_r_low_a.mean(),
            "t_statistic": t_stat,
            "p_value": p_interaction,
            "significant": p_interaction < 0.05,
            "theory_supported": high_r_high_a.mean() > low_r_low_a.mean(),
        }
    
    return results


def run_full_hypothesis_test(
    df_ts: pd.DataFrame,
    topic_name: str = "",
) -> Dict[str, Any]:
    """
    Run the full hypothesis-testing workflow.

    Hypotheses
    ----------
    - H1: higher activity ``a`` is associated with sharper transitions
    - H2: higher ``r_proxy`` is associated with stronger volatility
    - H3: ``r_proxy × a`` exhibits an interaction effect
    - H4: critical-slowing-down signals emerge before sharp transitions

    Parameters
    ----------
    df_ts : pd.DataFrame
        Time-series data.
    topic_name : str
        Topic name.

    Returns
    -------
    Dict[str, Any]
        Full test results.
    """
    from .time_series import get_topic_summary, calculate_r_proxy
    
    # 1. Descriptive statistics
    summary = get_topic_summary(df_ts, topic_name)
    
    # 2. Jump metrics
    jump_metrics = calculate_jump_metrics(df_ts)
    
    # 3. Critical-slowing-down signals
    csd_signals = detect_csd_signals(
        df_ts, 
        peak_time=jump_metrics.dP_dt_max_time,
    )
    
    # 4. Interaction between r_proxy and a
    interaction_results = test_r_a_interaction(df_ts)
    
    # 5. Collect the results
    results = {
        "topic_name": topic_name,
        "summary": summary,
        "jump_metrics": {
            "dP_dt_max": jump_metrics.dP_dt_max,
            "dP_dt_max_time": str(jump_metrics.dP_dt_max_time),
            "da_dt_max": jump_metrics.da_dt_max,
            "n_changepoints": jump_metrics.n_changepoints,
            "jump_score": jump_metrics.jump_score,
        },
        "csd_signals": {
            "ac1_trend": csd_signals.ac1_trend,
            "var_trend": csd_signals.var_trend,
            "csd_detected": csd_signals.csd_detected,
        },
        "parameter_effects": interaction_results,
        "hypothesis_support": {
            "H1_high_a_high_jump": summary["a_mean"] > 0.5 and jump_metrics.jump_score > 0.3,
            "H2_high_r_high_volatility": interaction_results.get("r_proxy_vs_volatility", {}).get("correlation", 0) > 0,
            "H3_interaction_effect": interaction_results.get("interaction_effect", {}).get("theory_supported", False),
            "H4_csd_before_jump": csd_signals.csd_detected,
        },
    }
    
    return results

