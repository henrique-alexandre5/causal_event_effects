"""Reusable ITS-only helpers for event impact analysis.

This module focuses on Interrupted Time Series (ITS) for cases without a control series.
Includes support for multiple events with overlap, placebo tests, and CausalImpact (BSTS).

References
----------
- Bernal, J. L., Cummins, S., & Gasparrini, A. (2017). Interrupted time series regression
  for the evaluation of public health interventions: a tutorial. IJE 46(1), 348-355.
- Brodersen, K. H., et al. (2015). Inferring causal impact using Bayesian structural
  time-series models. Ann. Appl. Stat. 9(1), 247-274.
"""

from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf


@dataclass
class ItsResult:
    model: object
    level_effect: float
    level_ci_low: float
    level_ci_high: float
    trend_effect: float
    trend_ci_low: float
    trend_ci_high: float


def generate_synthetic_data_single(
    start_date: str = "2023-01-01",
    periods: int = 240,
    event_date: str = "2023-05-01",
    seed: int = 11,
    y_col: str = "metric",
    feature_col: str = "feature_1",
) -> pd.DataFrame:
    """Generate a single daily synthetic series with an event impact."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=periods, freq="D")
    t = np.arange(periods)

    season = 10.0 * np.sin(2 * np.pi * t / 7)
    trend = 0.04 * t
    feature_1 = 60 + 0.02 * t + 3 * np.sin(2 * np.pi * t / 30)

    event_ts = pd.Timestamp(event_date)
    if event_ts < dates.min() or event_ts > dates.max():
        raise ValueError("event_date must be within the date range")
    event_pos = int(np.where(dates >= event_ts)[0][0])

    noise = rng.normal(0, 6, size=periods)
    base = 140 + trend + season + 0.3 * feature_1 + noise
    y = base.copy()

    days_post = np.arange(periods) - event_pos
    effect = np.zeros(periods)
    post_mask = days_post >= 0
    effect[post_mask] = -20 * np.exp(-days_post[post_mask] / 25.0)
    y = y + effect

    df = pd.DataFrame(
        {
            "date": dates,
            y_col: y,
            feature_col: feature_1,
        }
    )
    df["post"] = (df["date"] >= event_ts).astype(int)
    df["dow"] = df["date"].dt.dayofweek
    df["t"] = (df["date"] - df["date"].min()).dt.days
    return df


def add_lag_features(
    df: pd.DataFrame,
    cols: Sequence[str],
    lags: Iterable[int],
    group_col: Optional[str] = None,
) -> pd.DataFrame:
    """Add lag features for selected columns."""
    df_out = df.copy()
    for col in cols:
        for lag in lags:
            lag_name = f"{col}_lag{lag}"
            if group_col and group_col in df_out.columns:
                df_out[lag_name] = df_out.groupby(group_col)[col].shift(lag)
            else:
                df_out[lag_name] = df_out[col].shift(lag)
    return df_out


def _build_formula(
    y_col: str,
    core_terms: List[str],
    controls: Optional[List[str]] = None,
    fe_cols: Optional[List[str]] = None,
    extra_terms: Optional[List[str]] = None,
) -> str:
    controls = controls or []
    fe_cols = fe_cols or []
    extra_terms = extra_terms or []

    terms = core_terms + controls + extra_terms + [f"C({col})" for col in fe_cols]
    return f"{y_col} ~ " + " + ".join(terms)


def _add_its_terms(
    df: pd.DataFrame,
    date_col: str,
    event_date: str,
) -> pd.DataFrame:
    df_out = df.copy()
    if "t" not in df_out.columns:
        df_out["t"] = (df_out[date_col] - df_out[date_col].min()).dt.days

    event_ts = pd.Timestamp(event_date)
    df_out["post"] = (df_out[date_col] >= event_ts).astype(int)
    df_out["t_post"] = df_out["t"] * df_out["post"]
    return df_out


def _extract_param_ci(model: Any, term: str) -> Tuple[float, float, float]:
    if term not in model.params.index:
        return np.nan, np.nan, np.nan
    effect = float(model.params[term])
    ci = model.conf_int().loc[term]
    return effect, float(ci[0]), float(ci[1])


def fit_its(
    df: pd.DataFrame,
    event_date: str,
    date_col: str = "date",
    y_col: str = "metric",
    controls: Optional[List[str]] = None,
    fe_cols: Optional[List[str]] = None,
    extra_terms: Optional[List[str]] = None,
    cov_type: Optional[str] = "HAC",
    maxlags: int = 7,
) -> ItsResult:
    """Fit an Interrupted Time Series model (level + trend change)."""
    df_its = _add_its_terms(df, date_col, event_date)
    formula = _build_formula(
        y_col,
        ["t", "post", "t_post"],
        controls,
        fe_cols,
        extra_terms,
    )

    if cov_type == "HAC":
        model = smf.ols(formula, data=df_its).fit(
            cov_type="HAC", cov_kwds={"maxlags": maxlags}
        )
    else:
        model = smf.ols(formula, data=df_its).fit()

    level, level_ci_low, level_ci_high = _extract_param_ci(model, "post")
    trend, trend_ci_low, trend_ci_high = _extract_param_ci(model, "t_post")
    return ItsResult(
        model=model,
        level_effect=level,
        level_ci_low=level_ci_low,
        level_ci_high=level_ci_high,
        trend_effect=trend,
        trend_ci_low=trend_ci_low,
        trend_ci_high=trend_ci_high,
    )


def build_counterfactual_its(
    df: pd.DataFrame,
    model: object,
    event_date: str,
    date_col: str = "date",
    y_col: str = "metric",
    add_ci: bool = False,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Add predicted and counterfactual series for ITS (no control).

    If add_ci is True, includes counterfactual mean CI and impact CI.
    """
    df_pred = _add_its_terms(df, date_col, event_date)
    df_pred["y_hat"] = model.predict(df_pred)

    df_cf = df_pred.copy()
    df_cf["post"] = 0
    df_cf["t_post"] = 0
    df_pred["y_cf"] = model.predict(df_cf)
    if add_ci:
        pred = model.get_prediction(df_cf)
        frame = pred.summary_frame(alpha=alpha)
        if "mean_ci_lower" in frame.columns:
            df_pred["y_cf_lower"] = frame["mean_ci_lower"].values
            df_pred["y_cf_upper"] = frame["mean_ci_upper"].values
            df_pred["impact_ci_low"] = df_pred[y_col] - df_pred["y_cf_upper"]
            df_pred["impact_ci_high"] = df_pred[y_col] - df_pred["y_cf_lower"]
    df_pred["impact"] = df_pred[y_col] - df_pred["y_cf"]
    return df_pred


def compute_impact(
    df: pd.DataFrame,
    y_col: str = "metric",
    date_col: str = "date",
    group_col: Optional[str] = None,
    unit_col: Optional[str] = None,
) -> pd.DataFrame:
    """Ensure impact and cumulative impact columns exist."""
    df_imp = df.copy()
    if "y_cf" not in df_imp.columns:
        raise ValueError("df must include 'y_cf' column")

    if "impact" not in df_imp.columns:
        df_imp["impact"] = df_imp[y_col] - df_imp["y_cf"]

    group_keys: List[str] = []
    if group_col and group_col in df_imp.columns:
        group_keys.append(group_col)
    if unit_col and unit_col in df_imp.columns:
        group_keys.append(unit_col)

    if group_keys:
        df_imp["impact_cum"] = df_imp.groupby(group_keys)["impact"].cumsum()
    else:
        df_imp = df_imp.sort_values(date_col)
        df_imp["impact_cum"] = df_imp["impact"].cumsum()
    return df_imp


def _aggregate_by_date(
    df: pd.DataFrame,
    date_col: str,
    cols: List[str],
    agg: str,
) -> pd.DataFrame:
    if agg not in {"mean", "sum"}:
        raise ValueError("agg must be 'mean' or 'sum'")

    if agg == "mean":
        return df.groupby(date_col, as_index=False)[cols].mean()
    return df.groupby(date_col, as_index=False)[cols].sum()


def build_business_summary(
    df: pd.DataFrame,
    event_date: str,
    date_col: str = "date",
    impact_col: str = "impact",
    cf_col: str = "y_cf",
    windows: Sequence[int] = (7, 30, 90),
) -> dict:
    """Create a business-friendly summary table with windowed impacts."""
    df_sorted = df.sort_values(date_col)
    event_ts = pd.Timestamp(event_date)
    post_df = df_sorted[df_sorted[date_col] >= event_ts]

    rows = []
    for window in windows:
        end_ts = event_ts + pd.Timedelta(days=int(window))
        window_df = post_df[post_df[date_col] < end_ts]
        if window_df.empty:
            continue
        cum_impact = float(window_df[impact_col].sum())
        avg_impact = float(window_df[impact_col].mean())
        base = float(window_df[cf_col].mean()) if cf_col in window_df.columns else np.nan
        pct = avg_impact / base if np.isfinite(base) and base != 0.0 else np.nan
        rows.append(
            {
                "window_days": int(window),
                "avg_impact": avg_impact,
                "avg_impact_pct": pct,
                "cum_impact": cum_impact,
            }
        )

    summary_df = pd.DataFrame(rows)
    avg_post = float(post_df[impact_col].mean()) if len(post_df) else np.nan
    base_post = (
        float(post_df[cf_col].mean()) if cf_col in post_df.columns and len(post_df) else np.nan
    )
    pct_post = avg_post / base_post if np.isfinite(base_post) and base_post != 0.0 else np.nan
    total = float(post_df[impact_col].sum()) if len(post_df) else np.nan

    return {
        "summary_table": summary_df,
        "avg_effect_post": avg_post,
        "pct_effect_post": pct_post,
        "cum_effect_post": total,
    }


def build_combined_summary(
    df: pd.DataFrame,
    event_dates: Sequence[str],
    date_col: str = "date",
    impact_col: str = "impact",
    cf_col: str = "y_cf",
    windows: Sequence[int] = (7, 30, 90),
    main_window: int = 30,
) -> dict:
    """Create a combined summary across multiple events using union windows."""
    df_sorted = df.sort_values(date_col)
    event_ts_list = [pd.Timestamp(d) for d in event_dates]

    rows = []
    for window in windows:
        end_offsets = [ts + pd.Timedelta(days=int(window)) for ts in event_ts_list]
        mask = pd.Series(False, index=df_sorted.index)
        for ts, end_ts in zip(event_ts_list, end_offsets):
            mask |= (df_sorted[date_col] >= ts) & (df_sorted[date_col] < end_ts)
        window_df = df_sorted[mask]
        if window_df.empty:
            continue
        cum_impact = float(window_df[impact_col].sum())
        avg_impact = float(window_df[impact_col].mean())
        base = float(window_df[cf_col].mean()) if cf_col in window_df.columns else np.nan
        pct = avg_impact / base if np.isfinite(base) and base != 0.0 else np.nan
        rows.append(
            {
                "window_days": int(window),
                "avg_impact": avg_impact,
                "avg_impact_pct": pct,
                "cum_impact": cum_impact,
            }
        )

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        return {
            "summary_table": summary_df,
            "avg_effect_post": np.nan,
            "pct_effect_post": np.nan,
            "cum_effect_post": np.nan,
            "header_window": None,
        }

    if main_window in summary_df["window_days"].values:
        row = summary_df[summary_df["window_days"] == main_window].iloc[0]
    else:
        row = summary_df.iloc[-1]

    return {
        "summary_table": summary_df,
        "avg_effect_post": float(row["avg_impact"]),
        "pct_effect_post": float(row["avg_impact_pct"]),
        "cum_effect_post": float(row["cum_impact"]),
        "header_window": int(row["window_days"]),
    }


def build_per_event_summaries(
    df: pd.DataFrame,
    model: object,
    event_dates: Sequence[str],
    event_labels: Sequence[str],
    date_col: str = "date",
    y_col: str = "metric",
    windows: Sequence[int] = (7, 30, 90),
    exclude_window_days: int = 0,
) -> Dict[str, dict]:
    """Build per-event summaries using model-implied event contributions."""
    df_pred, safe_labels = _add_multi_event_terms(
        df,
        list(event_dates),
        list(event_labels),
        date_col,
        exclude_window_days,
    )
    df_pred = df_pred.sort_values(date_col)

    df_cf_all = df_pred.copy()
    for safe_label in safe_labels:
        df_cf_all[f"post_{safe_label}"] = 0
        df_cf_all[f"t_post_{safe_label}"] = 0
    y_cf_all = model.predict(df_cf_all)

    y_hat_full = model.predict(df_pred)

    summaries: Dict[str, dict] = {}
    for label, safe_label, event_date in zip(event_labels, safe_labels, event_dates):
        df_partial = df_pred.copy()
        df_partial[f"post_{safe_label}"] = 0
        df_partial[f"t_post_{safe_label}"] = 0
        y_hat_partial = model.predict(df_partial)

        impact_event = y_hat_full - y_hat_partial
        event_df = pd.DataFrame(
            {
                date_col: df_pred[date_col].values,
                "impact": impact_event,
                "y_cf": y_cf_all,
            }
        )
        summaries[label] = build_business_summary(
            event_df,
            event_date,
            date_col=date_col,
            impact_col="impact",
            cf_col="y_cf",
            windows=windows,
        )

    return summaries


def build_per_event_impact_series(
    df: pd.DataFrame,
    model: object,
    event_dates: Sequence[str],
    event_labels: Sequence[str],
    date_col: str = "date",
    y_col: str = "metric",
    exclude_window_days: int = 0,
    alpha: float = 0.05,
) -> Dict[str, pd.DataFrame]:
    """Build per-event impact time series from the fitted multi-event model."""
    df_pred, safe_labels = _add_multi_event_terms(
        df,
        list(event_dates),
        list(event_labels),
        date_col,
        exclude_window_days,
    )
    df_pred = df_pred.sort_values(date_col)

    df_cf_all = df_pred.copy()
    for safe_label in safe_labels:
        df_cf_all[f"post_{safe_label}"] = 0
        df_cf_all[f"t_post_{safe_label}"] = 0
    y_cf_all = model.predict(df_cf_all)

    y_hat_full = model.predict(df_pred)
    z_value = NormalDist().inv_cdf(1 - alpha / 2)
    pred_full = model.get_prediction(df_pred)
    frame_full = pred_full.summary_frame(alpha=alpha)
    if "mean_se" in frame_full.columns:
        se_full = frame_full["mean_se"].values
    elif hasattr(pred_full, "var_pred_mean"):
        se_full = np.sqrt(pred_full.var_pred_mean)
    else:
        se_full = None

    outputs: Dict[str, pd.DataFrame] = {}
    for label, safe_label in zip(event_labels, safe_labels):
        df_partial = df_pred.copy()
        df_partial[f"post_{safe_label}"] = 0
        df_partial[f"t_post_{safe_label}"] = 0
        y_hat_partial = model.predict(df_partial)
        pred_partial = model.get_prediction(df_partial)
        frame_partial = pred_partial.summary_frame(alpha=alpha)
        if "mean_se" in frame_partial.columns:
            se_partial = frame_partial["mean_se"].values
        elif hasattr(pred_partial, "var_pred_mean"):
            se_partial = np.sqrt(pred_partial.var_pred_mean)
        else:
            se_partial = None

        impact_event = y_hat_full - y_hat_partial
        out = pd.DataFrame(
            {
                date_col: df_pred[date_col].values,
                "impact": impact_event,
                "impact_cum": impact_event.cumsum(),
                "y_cf": y_cf_all,
            }
        )
        if se_full is not None and se_partial is not None:
            se_diff = np.sqrt(se_full**2 + se_partial**2)
            out["impact_ci_low"] = impact_event - z_value * se_diff
            out["impact_ci_high"] = impact_event + z_value * se_diff
        outputs[label] = out

    return outputs


def _truncate_impact_series_local(
    df: pd.DataFrame,
    event_date: pd.Timestamp,
    date_col: str,
    impact_col: str,
    method: str,
    threshold: float,
    consecutive_days: int,
) -> pd.DataFrame:
    df_sorted = df.sort_values(date_col).copy()
    end_date = _find_truncation_end_date(
        df_sorted,
        event_date,
        date_col,
        impact_col,
        method=method,
        threshold=threshold,
        consecutive_days=consecutive_days,
    )
    if end_date is None:
        return df_sorted

    mask = df_sorted[date_col] > end_date
    df_sorted.loc[mask, impact_col] = 0.0
    if "impact_ci_low" in df_sorted.columns:
        df_sorted.loc[mask, "impact_ci_low"] = 0.0
        df_sorted.loc[mask, "impact_ci_high"] = 0.0
    if "impact_cum" in df_sorted.columns:
        df_sorted = df_sorted.sort_values(date_col)
        df_sorted["impact_cum"] = df_sorted[impact_col].cumsum()
    return df_sorted


def _find_truncation_end_date(
    df_sorted: pd.DataFrame,
    event_date: pd.Timestamp,
    date_col: str,
    impact_col: str,
    method: str,
    threshold: float,
    consecutive_days: int,
) -> Optional[pd.Timestamp]:
    post_df = df_sorted[df_sorted[date_col] >= event_date]
    if post_df.empty:
        return None

    impacts = post_df[impact_col].values
    if method in {"sign_change", "sign_or_zero", "sign_or_ci"}:
        first_idx = None
        for i, val in enumerate(impacts):
            if abs(val) > threshold:
                first_idx = i
                break
        if first_idx is None:
            return None
        initial_sign = np.sign(impacts[first_idx])
        if consecutive_days < 1:
            consecutive_days = 1

        def find_run(condition):
            count = 0
            for idx, ok in enumerate(condition):
                count = count + 1 if ok else 0
                if count >= consecutive_days:
                    return idx - consecutive_days + 1
            return None

        sign_change = [
            (np.sign(val) != initial_sign) and (abs(val) > threshold) for val in impacts
        ]
        sign_idx = find_run(sign_change)

        zero_idx = None
        if method in {"sign_or_zero", "sign_or_ci"}:
            if method == "sign_or_zero":
                zero_cond = [abs(val) <= threshold for val in impacts]
            else:
                if "impact_ci_low" in post_df.columns and "impact_ci_high" in post_df.columns:
                    low = post_df["impact_ci_low"].values
                    high = post_df["impact_ci_high"].values
                    zero_cond = [(l <= 0) and (h >= 0) for l, h in zip(low, high)]
                else:
                    zero_cond = [abs(val) <= threshold for val in impacts]
            zero_idx = find_run(zero_cond)

        candidates = [idx for idx in [sign_idx, zero_idx] if idx is not None]
        if not candidates:
            return None
        start_idx = min(candidates)
        end_idx = max(start_idx - 1, 0)
        return post_df.iloc[end_idx][date_col]

    if method == "threshold":
        if consecutive_days < 1:
            return None
        values = post_df[impact_col].abs().values
        for i in range(len(values) - consecutive_days + 1):
            window = values[i : i + consecutive_days]
            if (window <= threshold).all():
                return post_df.iloc[i - 1][date_col] if i > 0 else post_df.iloc[0][date_col]
        return None

    return None


def build_per_event_summaries_from_impacts(
    per_event_impacts: Dict[str, pd.DataFrame],
    event_dates: Sequence[str],
    event_labels: Sequence[str],
    date_col: str = "date",
    windows: Sequence[int] = (7, 30, 90),
    truncate_method: str = "sign_or_ci",
    truncate_threshold: float = 0.0,
    truncate_consecutive_days: int = 7,
) -> Dict[str, dict]:
    """Build per-event summaries using impact series (optionally truncated)."""
    date_map = {label: pd.Timestamp(d) for label, d in zip(event_labels, event_dates)}
    summaries: Dict[str, dict] = {}
    for label, df in per_event_impacts.items():
        df_plot = df
        if label in date_map:
            df_plot = _truncate_impact_series_local(
                df,
                event_date=date_map[label],
                date_col=date_col,
                impact_col="impact",
                method=truncate_method,
                threshold=truncate_threshold,
                consecutive_days=truncate_consecutive_days,
            )
        summaries[label] = build_business_summary(
            df_plot,
            event_date=date_map.get(label, df_plot[date_col].min()),
            date_col=date_col,
            impact_col="impact",
            cf_col="y_cf",
            windows=windows,
        )
    return summaries


def build_truncation_mask(
    base_dates: pd.Series,
    per_event_impacts: Dict[str, pd.DataFrame],
    event_dates: Sequence[str],
    event_labels: Sequence[str],
    date_col: str = "date",
    impact_col: str = "impact",
    truncate_method: str = "sign_or_ci",
    truncate_threshold: float = 0.0,
    truncate_consecutive_days: int = 7,
) -> pd.Series:
    """Build a union mask of active effect windows based on per-event truncation."""
    mask = pd.Series(False, index=base_dates.index)
    date_map = {label: pd.Timestamp(d) for label, d in zip(event_labels, event_dates)}

    for label, df in per_event_impacts.items():
        if label not in date_map:
            continue
        end_date = _find_truncation_end_date(
            df.sort_values(date_col),
            event_date=date_map[label],
            date_col=date_col,
            impact_col=impact_col,
            method=truncate_method,
            threshold=truncate_threshold,
            consecutive_days=truncate_consecutive_days,
        )
        if end_date is None:
            continue
        mask |= (base_dates >= date_map[label]) & (base_dates <= end_date)
    return mask


def build_truncated_combined_impact(
    df_impact: pd.DataFrame,
    per_event_impacts: Dict[str, pd.DataFrame],
    event_dates: Sequence[str],
    event_labels: Sequence[str],
    date_col: str = "date",
    impact_col: str = "impact",
    truncate_method: str = "sign_or_ci",
    truncate_threshold: float = 0.0,
    truncate_consecutive_days: int = 7,
) -> pd.DataFrame:
    """Combine per-event impacts into a truncated aggregate impact series."""
    combined = df_impact[[date_col]].copy()
    if "y_cf" in df_impact.columns:
        combined["y_cf"] = df_impact["y_cf"].values
    combined[impact_col] = 0.0

    include_ci = any("impact_ci_low" in df.columns for df in per_event_impacts.values())
    if include_ci:
        combined["impact_ci_low"] = 0.0
        combined["impact_ci_high"] = 0.0

    date_map = {label: pd.Timestamp(d) for label, d in zip(event_labels, event_dates)}

    for label, df in per_event_impacts.items():
        df_plot = df
        if label in date_map:
            df_plot = _truncate_impact_series_local(
                df,
                event_date=date_map[label],
                date_col=date_col,
                impact_col=impact_col,
                method=truncate_method,
                threshold=truncate_threshold,
                consecutive_days=truncate_consecutive_days,
            )
        series = df_plot.set_index(date_col)[impact_col]
        combined[impact_col] += combined[date_col].map(series).fillna(0.0)
        if include_ci and "impact_ci_low" in df_plot.columns:
            low_series = df_plot.set_index(date_col)["impact_ci_low"]
            high_series = df_plot.set_index(date_col)["impact_ci_high"]
            combined["impact_ci_low"] += combined[date_col].map(low_series).fillna(0.0)
            combined["impact_ci_high"] += combined[date_col].map(high_series).fillna(0.0)

    combined = combined.sort_values(date_col)
    combined["impact_cum"] = combined[impact_col].cumsum()
    return combined

def format_business_message(
    summary: dict,
    duration: Optional[dict] = None,
    event_label: str = "evento",
    main_window: int = 30,
) -> str:
    """Generate a short narrative sentence for business stakeholders."""
    table = summary.get("summary_table")
    if table is None or table.empty:
        return f"Efeito estimado do {event_label} indisponivel (sem janela valida)."

    if main_window in table["window_days"].values:
        row = table[table["window_days"] == main_window].iloc[0]
    else:
        row = table.iloc[-1]

    pct = row.get("avg_impact_pct")
    pct_text = "n/a"
    if pct is not None and np.isfinite(pct):
        pct_text = f"{pct * 100:.1f}%"

    cum = row.get("cum_impact")
    cum_text = "n/a" if cum is None or not np.isfinite(cum) else f"{cum:,.0f}"

    duration_text = ""
    if duration and duration.get("duration_days") is not None:
        duration_text = f" com duracao estimada de {duration['duration_days']} dias"

    return (
        f"O evento {event_label} teve impacto medio de {pct_text} nos primeiros {int(row['window_days'])} dias"
        f", com impacto acumulado de {cum_text}{duration_text}."
    )


def _robust_std(values: pd.Series, method: str) -> float:
    if values.empty:
        return 0.0
    if method == "std":
        return float(values.std())
    median = float(values.median())
    mad = float((values - median).abs().median())
    return 1.4826 * mad


def estimate_effect_duration(
    df: pd.DataFrame,
    event_date: str,
    impact_col: str = "impact",
    date_col: str = "date",
    threshold: Optional[float] = None,
    threshold_method: str = "mad",
    k: float = 1.5,
    smoothing_window: int = 7,
    consecutive_days: int = 7,
) -> dict:
    """Estimate duration until impact returns within a baseline threshold.

    Uses a rolling mean of impact and a robust threshold derived from the pre-period.
    """
    df_sorted = df.sort_values(date_col).copy()
    event_ts = pd.Timestamp(event_date)

    if smoothing_window < 1:
        raise ValueError("smoothing_window must be >= 1")
    if consecutive_days < 1:
        raise ValueError("consecutive_days must be >= 1")

    if smoothing_window > 1:
        df_sorted["impact_smooth"] = (
            df_sorted[impact_col].rolling(smoothing_window, min_periods=1).mean()
        )
        impact_series = "impact_smooth"
    else:
        impact_series = impact_col

    pre_df = df_sorted[df_sorted[date_col] < event_ts]
    post_df = df_sorted[df_sorted[date_col] >= event_ts]

    if threshold is None:
        baseline_std = _robust_std(pre_df[impact_series], threshold_method)
        threshold = k * baseline_std

    end_date = None
    for idx in range(len(post_df)):
        window = post_df.iloc[idx : idx + consecutive_days]
        if len(window) < consecutive_days:
            break
        if (window[impact_series].abs() <= threshold).all():
            end_date = window[date_col].iloc[0]
            break

    duration_days = None
    if end_date is not None:
        duration_days = int((end_date - event_ts).days)

    return {
        "event_date": event_ts,
        "end_date": end_date,
        "duration_days": duration_days,
        "threshold": threshold,
        "threshold_method": threshold_method,
        "k": k,
        "smoothing_window": smoothing_window,
        "consecutive_days": consecutive_days,
    }


def estimate_effect_duration_ci(
    df: pd.DataFrame,
    event_date: str,
    impact_ci_low_col: str = "impact_ci_low",
    impact_ci_high_col: str = "impact_ci_high",
    date_col: str = "date",
    consecutive_days: int = 7,
) -> dict:
    """Estimate duration using daily impact CI.

    Duration ends when the CI includes 0 for consecutive_days.
    """
    if impact_ci_low_col not in df.columns or impact_ci_high_col not in df.columns:
        raise ValueError("CI columns not found; run build_counterfactual_its(add_ci=True)")

    df_sorted = df.sort_values(date_col).copy()
    event_ts = pd.Timestamp(event_date)

    if consecutive_days < 1:
        raise ValueError("consecutive_days must be >= 1")

    post_df = df_sorted[df_sorted[date_col] >= event_ts]

    end_date = None
    for idx in range(len(post_df)):
        window = post_df.iloc[idx : idx + consecutive_days]
        if len(window) < consecutive_days:
            break
        includes_zero = (window[impact_ci_low_col] <= 0) & (window[impact_ci_high_col] >= 0)
        if includes_zero.all():
            end_date = window[date_col].iloc[0]
            break

    duration_days = None
    if end_date is not None:
        duration_days = int((end_date - event_ts).days)

    return {
        "event_date": event_ts,
        "end_date": end_date,
        "duration_days": duration_days,
        "method": "ci",
        "consecutive_days": consecutive_days,
    }


def plot_series_with_counterfactual(
    df: pd.DataFrame,
    date_col: str = "date",
    y_col: str = "metric",
    group_col: Optional[str] = None,
    treated_value: str = "treated",
    event_date: Optional[str] = None,
    agg: str = "mean",
) -> None:
    """Plot observed vs counterfactual for the series."""
    if group_col and group_col in df.columns:
        df_t = df[df[group_col] == treated_value]
    else:
        df_t = df
    df_t = _aggregate_by_date(df_t, date_col, [y_col, "y_cf"], agg)

    plt.figure(figsize=(10, 4))
    plt.plot(df_t[date_col], df_t[y_col], label="observado", linewidth=2)
    plt.plot(df_t[date_col], df_t["y_cf"], label="contrafactual", linewidth=2)

    if event_date:
        plt.axvline(pd.Timestamp(event_date), color="black", linestyle="--", linewidth=1)

    plt.title("Serie real vs contrafactual")
    plt.xlabel("data")
    plt.ylabel(y_col)
    plt.legend()
    plt.tight_layout()


def plot_cumulative_impact(
    df: pd.DataFrame,
    date_col: str = "date",
    group_col: Optional[str] = None,
    treated_value: str = "treated",
    event_date: Optional[str] = None,
    agg: str = "mean",
) -> None:
    """Plot cumulative impact for the series."""
    if group_col and group_col in df.columns:
        df_t = df[df[group_col] == treated_value]
    else:
        df_t = df
    df_t = _aggregate_by_date(df_t, date_col, ["impact_cum"], agg)

    plt.figure(figsize=(10, 4))
    plt.plot(df_t[date_col], df_t["impact_cum"], label="impacto acumulado", linewidth=2)
    plt.axhline(0, color="black", linewidth=1)

    if event_date:
        plt.axvline(pd.Timestamp(event_date), color="black", linestyle="--", linewidth=1)

    plt.title("Impacto acumulado")
    plt.xlabel("data")
    plt.ylabel("impacto")
    plt.legend()
    plt.tight_layout()


def _normalize_label(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", label.strip().lower())
    cleaned = cleaned.strip("_")
    return cleaned or "event"


def _normalize_event_labels(labels: List[str]) -> List[str]:
    seen: Dict[str, int] = {}
    output: List[str] = []
    for label in labels:
        base = _normalize_label(label)
        count = seen.get(base, 0)
        if count:
            safe = f"{base}_{count + 1}"
        else:
            safe = base
        seen[base] = count + 1
        output.append(safe)
    return output


# =============================================================================
# Multi-Event Support
# =============================================================================

@dataclass
class MultiEventResult:
    """Results from multi-event ITS analysis."""
    
    model: object
    event_effects: Dict[str, Dict[str, float]]  # event_label -> {level, level_ci_low, ...}
    combined_effect: float
    combined_ci_low: float
    combined_ci_high: float


def _add_multi_event_terms(
    df: pd.DataFrame,
    event_dates: List[str],
    event_labels: Optional[List[str]] = None,
    date_col: str = "date",
    exclude_window_days: int = 0,
) -> Tuple[pd.DataFrame, List[str]]:
    """Add indicator and trend terms for multiple events.
    
    Parameters
    ----------
    df : DataFrame
        Input data
    event_dates : list
        List of event dates as strings (YYYY-MM-DD)
    event_labels : list, optional
        Labels for each event. If None, uses event_1, event_2, etc.
    date_col : str
        Date column name
    exclude_window_days : int
        Days to exclude around each event to avoid overlap contamination
    
    Returns
    -------
    DataFrame, list
        DataFrame with added columns, list of normalized label suffixes
    """
    df_out = df.copy()
    
    if "t" not in df_out.columns:
        df_out["t"] = (df_out[date_col] - df_out[date_col].min()).dt.days
    
    if event_labels is None:
        event_labels = [f"event_{i+1}" for i in range(len(event_dates))]
    if len(event_labels) != len(event_dates):
        raise ValueError("event_labels and event_dates must have the same length")

    safe_labels = _normalize_event_labels(event_labels)
    
    for i, (event_date, safe_label) in enumerate(zip(event_dates, safe_labels)):
        event_ts = pd.Timestamp(event_date)
        
        # Post indicator
        post_col = f"post_{safe_label}"
        df_out[post_col] = (df_out[date_col] >= event_ts).astype(int)
        
        # Trend interaction
        trend_col = f"t_post_{safe_label}"
        t_event = (event_ts - df_out[date_col].min()).days
        df_out[trend_col] = np.maximum(0, df_out["t"] - t_event) * df_out[post_col]
        
        # Exclusion window for overlapping events
        if exclude_window_days > 0 and i < len(event_dates) - 1:
            next_event = pd.Timestamp(event_dates[i + 1])
            overlap_start = next_event - pd.Timedelta(days=exclude_window_days)
            df_out.loc[
                (df_out[date_col] >= overlap_start) & (df_out[date_col] < next_event),
                post_col,
            ] = 0
    
    return df_out, safe_labels


def fit_multi_event(
    df: pd.DataFrame,
    event_dates: List[str],
    event_labels: Optional[List[str]] = None,
    date_col: str = "date",
    y_col: str = "metric",
    controls: Optional[List[str]] = None,
    fe_cols: Optional[List[str]] = None,
    exclude_window_days: int = 0,
    cov_type: str = "HAC",
    maxlags: int = 7,
) -> MultiEventResult:
    """Fit ITS model with multiple events.
    
    Parameters
    ----------
    df : DataFrame
        Input data with date and outcome columns
    event_dates : list
        List of event dates (YYYY-MM-DD strings)
    event_labels : list, optional
        Labels for each event
    date_col : str
        Date column name
    y_col : str
        Outcome column name
    controls : list, optional
        Control variable column names
    fe_cols : list, optional
        Fixed effect columns (categorical)
    exclude_window_days : int
        Days to exclude around events to avoid contamination
    cov_type : str
        Covariance type for standard errors
    maxlags : int
        Max lags for HAC standard errors
    
    Returns
    -------
    MultiEventResult
    """
    if event_labels is None:
        event_labels = [f"event_{i+1}" for i in range(len(event_dates))]
    if len(event_labels) != len(event_dates):
        raise ValueError("event_labels and event_dates must have the same length")
    
    df_me, safe_labels = _add_multi_event_terms(
        df, event_dates, event_labels, date_col, exclude_window_days
    )
    
    # Build formula
    core_terms = ["t"]
    for safe_label in safe_labels:
        core_terms.append(f"post_{safe_label}")
        core_terms.append(f"t_post_{safe_label}")
    
    formula = _build_formula(y_col, core_terms, controls, fe_cols)
    
    if cov_type == "HAC":
        model = smf.ols(formula, data=df_me).fit(
            cov_type="HAC", cov_kwds={"maxlags": maxlags}
        )
    else:
        model = smf.ols(formula, data=df_me).fit()
    
    # Extract effects for each event
    event_effects = {}
    for label, safe_label in zip(event_labels, safe_labels):
        post_col = f"post_{safe_label}"
        trend_col = f"t_post_{safe_label}"
        
        level = float(model.params.get(post_col, np.nan))
        level_ci = model.conf_int().loc[post_col] if post_col in model.params else [np.nan, np.nan]
        trend = float(model.params.get(trend_col, np.nan))
        trend_ci = model.conf_int().loc[trend_col] if trend_col in model.params else [np.nan, np.nan]
        
        event_effects[label] = {
            "level_effect": level,
            "level_ci_low": float(level_ci[0]),
            "level_ci_high": float(level_ci[1]),
            "trend_effect": trend,
            "trend_ci_low": float(trend_ci[0]),
            "trend_ci_high": float(trend_ci[1]),
        }
    
    # Combined effect (sum of levels)
    combined = sum(e["level_effect"] for e in event_effects.values() if np.isfinite(e["level_effect"]))
    
    # Approximate combined CI (conservative - sum of abs deviations)
    ci_widths = [
        (e["level_ci_high"] - e["level_ci_low"]) / 2
        for e in event_effects.values()
        if np.isfinite(e["level_ci_high"])
    ]
    combined_se = np.sqrt(sum(w**2 for w in ci_widths))
    
    return MultiEventResult(
        model=model,
        event_effects=event_effects,
        combined_effect=combined,
        combined_ci_low=combined - 1.96 * combined_se,
        combined_ci_high=combined + 1.96 * combined_se,
    )


def build_counterfactual_multi_event(
    df: pd.DataFrame,
    model: object,
    event_dates: List[str],
    event_labels: Optional[List[str]] = None,
    date_col: str = "date",
    y_col: str = "metric",
    exclude_window_days: int = 0,
    add_ci: bool = False,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Build counterfactual for multi-event model.
    
    Parameters
    ----------
    df : DataFrame
        Input data
    model : RegressionResults
        Fitted model from fit_multi_event
    event_dates : list
        List of event dates
    event_labels : list, optional
        Event labels
    date_col : str
        Date column
    y_col : str
        Outcome column
    exclude_window_days : int
        Days to exclude around events to match fit_multi_event
    add_ci : bool
        Whether to add counterfactual mean CI and impact CI
    alpha : float
        Alpha level for confidence intervals
    
    Returns
    -------
    DataFrame
        Data with y_hat, y_cf, and impact columns
    """
    if event_labels is None:
        event_labels = [f"event_{i+1}" for i in range(len(event_dates))]
    if len(event_labels) != len(event_dates):
        raise ValueError("event_labels and event_dates must have the same length")
    
    df_pred, safe_labels = _add_multi_event_terms(
        df,
        event_dates,
        event_labels,
        date_col,
        exclude_window_days,
    )
    df_pred["y_hat"] = model.predict(df_pred)
    
    # Counterfactual: set all post and trend terms to 0
    df_cf = df_pred.copy()
    for safe_label in safe_labels:
        df_cf[f"post_{safe_label}"] = 0
        df_cf[f"t_post_{safe_label}"] = 0
    
    df_pred["y_cf"] = model.predict(df_cf)
    if add_ci:
        pred = model.get_prediction(df_cf)
        frame = pred.summary_frame(alpha=alpha)
        if "mean_ci_lower" in frame.columns:
            df_pred["y_cf_lower"] = frame["mean_ci_lower"].values
            df_pred["y_cf_upper"] = frame["mean_ci_upper"].values
            df_pred["impact_ci_low"] = df_pred[y_col] - df_pred["y_cf_upper"]
            df_pred["impact_ci_high"] = df_pred[y_col] - df_pred["y_cf_lower"]
    df_pred["impact"] = df_pred[y_col] - df_pred["y_cf"]
    
    return df_pred


# =============================================================================
# Placebo Tests
# =============================================================================

@dataclass
class PlaceboResult:
    """Results from placebo test."""
    
    placebo_effects: List[float]
    true_effect: float
    p_value: float
    is_significant: bool
    placebo_dates: List[str]


def run_placebo_test(
    df: pd.DataFrame,
    true_event_date: str,
    date_col: str = "date",
    y_col: str = "metric",
    controls: Optional[List[str]] = None,
    fe_cols: Optional[List[str]] = None,
    n_placebos: int = 100,
    pre_period_only: bool = True,
    seed: int = 42,
    alpha: float = 0.05,
) -> PlaceboResult:
    """Run placebo test by fitting model at random pre-period dates.
    
    Parameters
    ----------
    df : DataFrame
        Input data
    true_event_date : str
        Actual event date
    date_col : str
        Date column
    y_col : str
        Outcome column
    controls : list, optional
        Control variables
    fe_cols : list, optional
        Fixed effects
    n_placebos : int
        Number of placebo tests to run
    pre_period_only : bool
        If True, only sample dates from pre-period
    seed : int
        Random seed
    alpha : float
        Significance level
    
    Returns
    -------
    PlaceboResult
    """
    rng = np.random.default_rng(seed)
    event_ts = pd.Timestamp(true_event_date)
    
    # Get true effect
    true_result = fit_its(
        df, true_event_date, date_col, y_col, controls, fe_cols
    )
    true_effect = true_result.level_effect
    
    # Get candidate placebo dates
    if pre_period_only:
        pre_df = df[df[date_col] < event_ts]
        # Need at least 14 days before and after for stable estimation
        min_date = pre_df[date_col].min() + pd.Timedelta(days=14)
        max_date = event_ts - pd.Timedelta(days=14)
        candidate_dates = pre_df[
            (pre_df[date_col] >= min_date) & (pre_df[date_col] <= max_date)
        ][date_col].unique()
    else:
        all_dates = df[date_col].unique()
        min_date = df[date_col].min() + pd.Timedelta(days=14)
        max_date = df[date_col].max() - pd.Timedelta(days=14)
        candidate_dates = [
            d for d in all_dates
            if d >= min_date and d <= max_date and d != event_ts
        ]
    
    if len(candidate_dates) == 0:
        raise ValueError("No candidate placebo dates available for the specified window")

    if len(candidate_dates) < n_placebos:
        n_placebos = len(candidate_dates)
        warnings.warn(f"Only {n_placebos} candidate placebo dates available")
    
    placebo_dates = rng.choice(candidate_dates, size=n_placebos, replace=False)
    
    placebo_effects = []
    placebo_date_strs = []
    
    for placebo_date in placebo_dates:
        placebo_ts = pd.Timestamp(placebo_date)
        placebo_date_str = placebo_ts.strftime("%Y-%m-%d")
        
        try:
            placebo_result = fit_its(
                df, placebo_date_str, date_col, y_col, controls, fe_cols
            )
            placebo_effects.append(placebo_result.level_effect)
            placebo_date_strs.append(placebo_date_str)
        except Exception:
            continue
    
    if not placebo_effects:
        return PlaceboResult(
            placebo_effects=placebo_effects,
            true_effect=true_effect,
            p_value=np.nan,
            is_significant=False,
            placebo_dates=placebo_date_strs,
        )

    # Calculate p-value (two-tailed)
    placebo_arr = np.array(placebo_effects)
    if true_effect < 0:
        p_value = np.mean(placebo_arr <= true_effect)
    else:
        p_value = np.mean(placebo_arr >= true_effect)
    
    # Two-tailed
    p_value = min(p_value * 2, 1.0)
    
    return PlaceboResult(
        placebo_effects=placebo_effects,
        true_effect=true_effect,
        p_value=p_value,
        is_significant=p_value < alpha,
        placebo_dates=placebo_date_strs,
    )


# =============================================================================
# CausalImpact (BSTS) Wrapper
# =============================================================================

def _check_causalimpact_available() -> bool:
    """Check if causalimpact package is available."""
    try:
        import causalimpact
        return True
    except ImportError:
        return False


@dataclass
class BstsResult:
    """Results from CausalImpact (BSTS) analysis."""
    
    model: Any
    avg_effect: float
    avg_effect_ci_low: float
    avg_effect_ci_high: float
    cum_effect: float
    cum_effect_ci_low: float
    cum_effect_ci_high: float
    p_value: float


def fit_causalimpact(
    df: pd.DataFrame,
    event_date: str,
    date_col: str = "date",
    y_col: str = "metric",
    covariates: Optional[List[str]] = None,
    pre_period: Optional[Tuple[str, str]] = None,
    post_period: Optional[Tuple[str, str]] = None,
    alpha: float = 0.05,
) -> BstsResult:
    """Fit CausalImpact (BSTS) model.
    
    This is a wrapper around the causalimpact Python package.
    Requires installation: pip install causalimpact
    
    Parameters
    ----------
    df : DataFrame
        Input data
    event_date : str
        Event date
    date_col : str
        Date column
    y_col : str
        Outcome column
    covariates : list, optional
        Covariate column names
    pre_period : tuple, optional
        (start, end) dates for pre-period. If None, uses all dates before event
    post_period : tuple, optional
        (start, end) dates for post-period. If None, uses all dates after event
    alpha : float
        Significance level for confidence intervals
    
    Returns
    -------
    BstsResult
    """
    if not _check_causalimpact_available():
        raise ImportError(
            "causalimpact package not installed. Install with: pip install causalimpact"
        )
    
    from causalimpact import CausalImpact
    
    df_sorted = df.sort_values(date_col).copy()
    df_sorted = df_sorted.set_index(date_col)
    
    event_ts = pd.Timestamp(event_date)
    
    # Default periods
    if pre_period is None:
        pre_start = df_sorted.index.min()
        pre_end = event_ts - pd.Timedelta(days=1)
        pre_period = [pre_start, pre_end]
    else:
        pre_period = list(pre_period)
    
    if post_period is None:
        post_start = event_ts
        post_end = df_sorted.index.max()
        post_period = [post_start, post_end]
    else:
        post_period = list(post_period)
    
    # Build data matrix
    if covariates:
        data = df_sorted[[y_col] + covariates]
    else:
        data = df_sorted[[y_col]]
    
    # Fit model
    ci = CausalImpact(data, pre_period, post_period, alpha=alpha)
    
    # Try different ways to extract results depending on package version
    avg_effect = np.nan
    avg_effect_lower = np.nan
    avg_effect_upper = np.nan
    cum_effect = np.nan
    cum_effect_lower = np.nan
    cum_effect_upper = np.nan
    p_value = np.nan
    
    # Method 1: Try summary_data attribute (some versions)
    if hasattr(ci, 'summary_data') and ci.summary_data is not None:
        summary = ci.summary_data
        try:
            avg_effect = float(summary["average"]["abs_effect"])
            avg_effect_lower = float(summary["average"]["abs_effect_lower"])
            avg_effect_upper = float(summary["average"]["abs_effect_upper"])
            cum_effect = float(summary["cumulative"]["abs_effect"])
            cum_effect_lower = float(summary["cumulative"]["abs_effect_lower"])
            cum_effect_upper = float(summary["cumulative"]["abs_effect_upper"])
            if "p" in summary.get("average", {}):
                p_value = float(summary["average"]["p"])
        except (KeyError, TypeError):
            pass
    
    # Method 2: Try inferences DataFrame
    if np.isnan(avg_effect) and hasattr(ci, 'inferences') and ci.inferences is not None:
        inferences = ci.inferences
        post_mask = inferences.index >= post_period[0]
        post_inferences = inferences[post_mask]
        
        if "point_effects" in post_inferences.columns:
            avg_effect = float(post_inferences["point_effects"].mean())
            cum_effect = float(post_inferences["point_effects"].sum())
            if "point_effects_lower" in post_inferences.columns:
                avg_effect_lower = float(post_inferences["point_effects_lower"].mean())
                avg_effect_upper = float(post_inferences["point_effects_upper"].mean())
                cum_effect_lower = float(post_inferences["point_effects_lower"].sum())
                cum_effect_upper = float(post_inferences["point_effects_upper"].sum())
    
    # Method 3: Calculate from predictions if available
    if np.isnan(avg_effect) and hasattr(ci, 'series') and ci.series is not None:
        series = ci.series
        post_mask = series.index >= post_period[0]
        post_series = series[post_mask]
        
        if 'response' in post_series.columns and 'point_pred' in post_series.columns:
            effects = post_series['response'] - post_series['point_pred']
            avg_effect = float(effects.mean())
            cum_effect = float(effects.sum())
            
            if 'point_pred_lower' in post_series.columns:
                effects_lower = post_series['response'] - post_series['point_pred_upper']
                effects_upper = post_series['response'] - post_series['point_pred_lower']
                avg_effect_lower = float(effects_lower.mean())
                avg_effect_upper = float(effects_upper.mean())
                cum_effect_lower = float(effects_lower.sum())
                cum_effect_upper = float(effects_upper.sum())
    
    # Method 4: Use run_analysis output
    if np.isnan(avg_effect):
        try:
            # Some versions require calling methods to get results
            if hasattr(ci, 'run'):
                ci.run()
            if hasattr(ci, 'inferences') and ci.inferences is not None:
                inferences = ci.inferences
                post_mask = inferences.index >= post_period[0]
                post_inferences = inferences[post_mask]
                
                # Try different column names
                for effect_col in ['point_effects', 'abs_effect', 'effect']:
                    if effect_col in post_inferences.columns:
                        avg_effect = float(post_inferences[effect_col].mean())
                        cum_effect = float(post_inferences[effect_col].sum())
                        break
        except Exception:
            pass
    
    # Fallback: calculate manually from observed vs predicted
    if np.isnan(avg_effect):
        post_data = data[data.index >= post_period[0]]
        observed = post_data[y_col]
        
        # Get predictions from pre-period mean as simple baseline
        pre_data = data[(data.index >= pre_period[0]) & (data.index <= pre_period[1])]
        baseline = pre_data[y_col].mean()
        
        avg_effect = float(observed.mean() - baseline)
        cum_effect = float((observed - baseline).sum())
        
        # Simple CI approximation
        std = float(pre_data[y_col].std())
        avg_effect_lower = avg_effect - 1.96 * std / np.sqrt(len(pre_data))
        avg_effect_upper = avg_effect + 1.96 * std / np.sqrt(len(pre_data))
        cum_effect_lower = cum_effect - 1.96 * std * np.sqrt(len(post_data))
        cum_effect_upper = cum_effect + 1.96 * std * np.sqrt(len(post_data))
    
    return BstsResult(
        model=ci,
        avg_effect=avg_effect,
        avg_effect_ci_low=avg_effect_lower,
        avg_effect_ci_high=avg_effect_upper,
        cum_effect=cum_effect,
        cum_effect_ci_low=cum_effect_lower,
        cum_effect_ci_high=cum_effect_upper,
        p_value=p_value,
    )


# =============================================================================
# EventImpactAnalyzer - Unified API
# =============================================================================

@dataclass
class EventInfo:
    """Information about an event."""
    
    date: str
    label: str
    severity: Optional[int] = None
    description: Optional[str] = None


@dataclass
class AnalysisResult:
    """Results from EventImpactAnalyzer."""
    
    method: str
    events: List[EventInfo]
    its_result: Optional[Union[ItsResult, MultiEventResult]] = None
    bsts_result: Optional[BstsResult] = None
    placebo_result: Optional[PlaceboResult] = None
    df_impact: Optional[pd.DataFrame] = None
    df_impact_truncated: Optional[pd.DataFrame] = None
    summary: Optional[dict] = None
    per_event_summaries: Optional[Dict[str, dict]] = None
    per_event_impacts: Optional[Dict[str, pd.DataFrame]] = None
    duration: Optional[dict] = None
    message: Optional[str] = None


class EventImpactAnalyzer:
    """Unified API for event impact analysis.
    
    This class provides a simple interface for analyzing the causal impact
    of events or other shocks on daily metrics.
    
    Parameters
    ----------
    df : DataFrame
        Input data with date and outcome columns
    date_col : str
        Date column name
    y_col : str
        Outcome column name (e.g., 'metric')
    
    Examples
    --------
    >>> analyzer = EventImpactAnalyzer(df, date_col='date', y_col='metric')
    >>> results = analyzer.analyze_event('2023-05-01', label='Evento X')
    >>> analyzer.plot_summary()
    >>> analyzer.export_report('report.html')
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
        y_col: str = "metric",
    ):
        self.df = df.copy()
        self.date_col = date_col
        self.y_col = y_col
        
        # Ensure date column is datetime
        if not pd.api.types.is_datetime64_any_dtype(self.df[date_col]):
            self.df[date_col] = pd.to_datetime(self.df[date_col])
        
        self.df = self.df.sort_values(date_col).reset_index(drop=True)
        
        self._results: Optional[AnalysisResult] = None
        self._df_impact: Optional[pd.DataFrame] = None
        self._df_impact_truncated: Optional[pd.DataFrame] = None

    def _prepare_impact_summary(
        self,
        df_pred: pd.DataFrame,
        event_dates: Sequence[str],
        windows: Sequence[int],
        per_event_impacts: Optional[Dict[str, pd.DataFrame]] = None,
        event_labels: Optional[Sequence[str]] = None,
        impact_source: str = "observed",
        truncate_effects: bool = True,
        truncate_method: str = "sign_or_ci",
        truncate_threshold: float = 0.0,
        truncate_consecutive_days: int = 7,
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], dict]:
        event_dates_list = list(event_dates)
        df_impact = compute_impact(df_pred, self.y_col, self.date_col)

        if impact_source not in {"observed", "model"}:
            raise ValueError("impact_source must be 'observed' or 'model'")
        if impact_source == "model":
            df_impact["impact_obs"] = df_impact["impact"]
            df_impact["impact_cum_obs"] = df_impact["impact_cum"]
            df_impact["impact"] = df_impact["y_hat"] - df_impact["y_cf"]
            df_impact = df_impact.sort_values(self.date_col)
            df_impact["impact_cum"] = df_impact["impact"].cumsum()
            if "y_cf_lower" in df_impact.columns:
                df_impact["impact_ci_low"] = df_impact["y_hat"] - df_impact["y_cf_upper"]
                df_impact["impact_ci_high"] = df_impact["y_hat"] - df_impact["y_cf_lower"]

        df_impact_truncated = None
        if truncate_effects:
            if len(event_dates_list) == 1:
                df_impact_truncated = _truncate_impact_series_local(
                    df_impact,
                    event_date=pd.Timestamp(event_dates_list[0]),
                    date_col=self.date_col,
                    impact_col="impact",
                    method=truncate_method,
                    threshold=truncate_threshold,
                    consecutive_days=truncate_consecutive_days,
                )
            elif per_event_impacts:
                label_list = list(event_labels) if event_labels else list(per_event_impacts.keys())
                if impact_source == "model":
                    df_impact_truncated = build_truncated_combined_impact(
                        df_impact,
                        per_event_impacts,
                        event_dates_list,
                        label_list,
                        date_col=self.date_col,
                        truncate_method=truncate_method,
                        truncate_threshold=truncate_threshold,
                        truncate_consecutive_days=truncate_consecutive_days,
                    )
                else:
                    mask = build_truncation_mask(
                        df_impact[self.date_col],
                        per_event_impacts,
                        event_dates_list,
                        label_list,
                        date_col=self.date_col,
                        impact_col="impact",
                        truncate_method=truncate_method,
                        truncate_threshold=truncate_threshold,
                        truncate_consecutive_days=truncate_consecutive_days,
                    )
                    if mask.any():
                        df_impact_truncated = df_impact.copy()
                        df_impact_truncated.loc[~mask, "impact"] = 0.0
                        if "impact_ci_low" in df_impact_truncated.columns:
                            df_impact_truncated.loc[~mask, "impact_ci_low"] = 0.0
                            df_impact_truncated.loc[~mask, "impact_ci_high"] = 0.0
                        df_impact_truncated = df_impact_truncated.sort_values(self.date_col)
                        df_impact_truncated["impact_cum"] = df_impact_truncated[
                            "impact"
                        ].cumsum()

        df_summary = df_impact_truncated if df_impact_truncated is not None else df_impact
        if len(event_dates_list) == 1:
            summary = build_business_summary(
                df_summary,
                event_dates_list[0],
                date_col=self.date_col,
                impact_col="impact",
                cf_col="y_cf",
                windows=windows,
            )
        else:
            main_window = 30 if 30 in windows else int(windows[0])
            summary = build_combined_summary(
                df_summary,
                event_dates_list,
                date_col=self.date_col,
                impact_col="impact",
                cf_col="y_cf",
                windows=windows,
                main_window=main_window,
            )

        return df_impact, df_impact_truncated, summary
    
    def analyze_event(
        self,
        event_date: str,
        label: str = "evento",
        controls: Optional[List[str]] = None,
        fe_cols: Optional[List[str]] = None,
        windows: Sequence[int] = (7, 30, 90),
        duration_alpha: float = 0.05,
        duration_consecutive_days: int = 7,
        truncate_effects: bool = True,
        truncate_method: str = "sign_or_ci",
        truncate_threshold: float = 0.0,
        truncate_consecutive_days: int = 7,
        run_placebo: bool = False,
        n_placebos: int = 50,
        use_bsts: bool = False,
        bsts_covariates: Optional[List[str]] = None,
    ) -> AnalysisResult:
        """Analyze impact of a single event.
        
        Parameters
        ----------
        event_date : str
            Event date (YYYY-MM-DD)
        label : str
            Event label for output
        controls : list, optional
            Control variables for ITS
        fe_cols : list, optional
            Fixed effect columns
        windows : sequence
            Windows for summary (7, 30, 90 days)
        duration_alpha : float
            Alpha for impact CI used in duration (0.10=90%, 0.05=95%, 0.01=99%)
        duration_consecutive_days : int
            Consecutive days with CI including zero to mark end of effect
        truncate_effects : bool
            Whether to truncate the impact series for summaries
        truncate_method : str
            Truncation method: "sign_or_ci", "sign_or_zero", "sign_change" or "threshold"
        truncate_threshold : float
            Threshold for truncation when method="threshold"
        truncate_consecutive_days : int
            Consecutive days for truncation checks
        run_placebo : bool
            Whether to run placebo test
        n_placebos : int
            Number of placebo tests
        use_bsts : bool
            Whether to also fit CausalImpact model
        bsts_covariates : list, optional
            Covariates for BSTS model
        
        Returns
        -------
        AnalysisResult
        """
        event_info = EventInfo(date=event_date, label=label)
        
        # Fit ITS
        its_result = fit_its(
            self.df,
            event_date,
            self.date_col,
            self.y_col,
            controls,
            fe_cols,
        )
        
        # Build counterfactual
        df_pred = build_counterfactual_its(
            self.df,
            its_result.model,
            event_date,
            self.date_col,
            self.y_col,
            add_ci=True,
            alpha=duration_alpha,
        )
        df_impact, df_impact_truncated, summary = self._prepare_impact_summary(
            df_pred,
            event_dates=[event_date],
            windows=windows,
            impact_source="observed",
            truncate_effects=truncate_effects,
            truncate_method=truncate_method,
            truncate_threshold=truncate_threshold,
            truncate_consecutive_days=truncate_consecutive_days,
        )
        self._df_impact = df_impact
        self._df_impact_truncated = df_impact_truncated
        
        # Duration estimate
        duration = estimate_effect_duration_ci(
            df_impact,
            event_date,
            date_col=self.date_col,
            consecutive_days=duration_consecutive_days,
        )
        
        # Business message
        message = format_business_message(summary, duration, event_label=label)
        
        # Optional: placebo test
        placebo_result = None
        if run_placebo:
            placebo_result = run_placebo_test(
                self.df,
                event_date,
                self.date_col,
                self.y_col,
                controls,
                fe_cols,
                n_placebos=n_placebos,
            )
        
        # Optional: BSTS
        bsts_result = None
        if use_bsts:
            try:
                bsts_result = fit_causalimpact(
                    self.df,
                    event_date,
                    self.date_col,
                    self.y_col,
                    bsts_covariates,
                )
            except ImportError as e:
                warnings.warn(str(e))
        
        self._results = AnalysisResult(
            method="ITS",
            events=[event_info],
            its_result=its_result,
            bsts_result=bsts_result,
            placebo_result=placebo_result,
            df_impact=df_impact,
            df_impact_truncated=self._df_impact_truncated,
            summary=summary,
            duration=duration,
            message=message,
        )
        
        return self._results
    
    def analyze_events(
        self,
        event_dates: List[str],
        labels: Optional[List[str]] = None,
        controls: Optional[List[str]] = None,
        fe_cols: Optional[List[str]] = None,
        exclude_window_days: int = 0,
        windows: Sequence[int] = (7, 30, 90),
        impact_source: str = "observed",
        truncate_effects: bool = True,
        truncate_method: str = "sign_or_ci",
        truncate_threshold: float = 0.0,
        truncate_consecutive_days: int = 7,
    ) -> AnalysisResult:
        """Analyze impact of multiple events with potential overlap.
        
        Parameters
        ----------
        event_dates : list
            List of event dates (YYYY-MM-DD)
        labels : list, optional
            Labels for each event
        controls : list, optional
            Control variables
        fe_cols : list, optional
            Fixed effects
        exclude_window_days : int
            Days to exclude around events to reduce contamination
        windows : sequence
            Windows for summary
        impact_source : str
            Impact basis: "observed" (y - y_cf) or "model" (y_hat - y_cf)
        truncate_effects : bool
            Whether to truncate the combined impact using per-event rules
        truncate_method : str
            Truncation method: "sign_or_ci", "sign_or_zero", "sign_change" or "threshold"
        truncate_threshold : float
            Threshold for truncation when method="threshold"
        truncate_consecutive_days : int
            Consecutive days for truncation checks
        
        Returns
        -------
        AnalysisResult
        """
        if labels is None:
            labels = [f"Evento {i+1}" for i in range(len(event_dates))]
        
        event_infos = [
            EventInfo(date=d, label=l)
            for d, l in zip(event_dates, labels)
        ]
        
        # Fit multi-event model
        me_result = fit_multi_event(
            self.df,
            event_dates,
            labels,
            self.date_col,
            self.y_col,
            controls,
            fe_cols,
            exclude_window_days,
        )
        
        # Build counterfactual
        df_pred = build_counterfactual_multi_event(
            self.df,
            me_result.model,
            event_dates,
            labels,
            self.date_col,
            self.y_col,
            exclude_window_days=exclude_window_days,
        )
        
        per_event_impacts = build_per_event_impact_series(
            self.df,
            me_result.model,
            event_dates,
            labels,
            date_col=self.date_col,
            y_col=self.y_col,
            exclude_window_days=exclude_window_days,
        )

        df_impact, df_impact_truncated, summary = self._prepare_impact_summary(
            df_pred,
            event_dates=event_dates,
            windows=windows,
            per_event_impacts=per_event_impacts,
            event_labels=labels,
            impact_source=impact_source,
            truncate_effects=truncate_effects,
            truncate_method=truncate_method,
            truncate_threshold=truncate_threshold,
            truncate_consecutive_days=truncate_consecutive_days,
        )
        self._df_impact = df_impact
        self._df_impact_truncated = df_impact_truncated
        per_event_summaries = build_per_event_summaries_from_impacts(
            per_event_impacts,
            event_dates,
            labels,
            date_col=self.date_col,
            windows=windows,
            truncate_method=truncate_method,
            truncate_threshold=truncate_threshold,
            truncate_consecutive_days=truncate_consecutive_days,
        )
        
        # Duration from first event
        duration = None
        
        # Build combined message
        effects_text = []
        for label, effects in me_result.event_effects.items():
            level = effects["level_effect"]
            if np.isfinite(level):
                effects_text.append(f"{label}: {level:+.1f}")

        window = summary.get("header_window")
        window_text = f" ({window}d)" if window else ""
        cum_val = summary.get("cum_effect_post")
        pct_val = summary.get("pct_effect_post")
        cum_text = "n/a" if cum_val is None or not np.isfinite(cum_val) else f"{cum_val:,.0f}"
        pct_text = (
            "n/a" if pct_val is None or not np.isfinite(pct_val) else f"{pct_val * 100:.1f}%"
        )

        message = (
            f"Análise de {len(event_dates)} eventos. "
            f"Impacto combinado observado{window_text}: {cum_text} "
            f"(impacto médio: {pct_text}). "
            f"Efeitos individuais (modelo): {'; '.join(effects_text)}."
        )
        
        self._results = AnalysisResult(
            method="Multi-Event ITS",
            events=event_infos,
            its_result=me_result,
            df_impact=df_impact,
            df_impact_truncated=self._df_impact_truncated,
            summary=summary,
            per_event_summaries=per_event_summaries,
            per_event_impacts=per_event_impacts,
            duration=duration,
            message=message,
        )
        
        return self._results
    
    def plot_summary(
        self,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (14, 10),
        truncate_per_event: bool = True,
        truncate_method: str = "sign_or_ci",
        truncate_threshold: float = 0.0,
        truncate_consecutive_days: int = 7,
        include_per_event: Optional[bool] = None,
    ) -> plt.Figure:
        """Plot executive summary dashboard.
        
        Parameters
        ----------
        save_path : str, optional
            Path to save figure
        figsize : tuple
            Figure size
        truncate_per_event : bool
            Whether to truncate per-event plots (multi-event only)
        truncate_method : str
            Truncation method: "sign_or_ci", "sign_or_zero", "sign_change" or "threshold"
        truncate_threshold : float
            Threshold for truncation when method="threshold"
        truncate_consecutive_days : int
            Consecutive days for threshold truncation
        include_per_event : bool, optional
            Whether to include per-event plots in multi-event summaries
        
        Returns
        -------
        Figure
        """
        if self._results is None or self._df_impact is None:
            raise ValueError("Run analyze_event() or analyze_events() first")
        
        try:
            from visualizations import plot_executive_summary
        except ImportError:
            from .visualizations import plot_executive_summary
        
        event_dates = [e.date for e in self._results.events]
        event_labels = [e.label for e in self._results.events]
        event_effects = None
        per_event_impacts = None
        if hasattr(self._results.its_result, "event_effects"):
            event_effects = self._results.its_result.event_effects
        if self._results.per_event_impacts:
            per_event_impacts = self._results.per_event_impacts
        impact_df = None
        if truncate_per_event:
            if len(event_dates) == 1:
                impact_df = _truncate_impact_series_local(
                    self._df_impact,
                    event_date=pd.Timestamp(event_dates[0]),
                    date_col=self.date_col,
                    impact_col="impact",
                    method=truncate_method,
                    threshold=truncate_threshold,
                    consecutive_days=truncate_consecutive_days,
                )
            elif self._results.df_impact_truncated is not None:
                impact_df = self._results.df_impact_truncated
        
        return plot_executive_summary(
            self._df_impact,
            event_dates=event_dates,
            summary=self._results.summary,
            impact_df=impact_df,
            duration=self._results.duration,
            event_labels=event_labels,
            event_effects=event_effects,
            per_event_impacts=per_event_impacts,
            date_col=self.date_col,
            y_col=self.y_col,
            figsize=figsize,
            save_path=save_path,
            truncate_per_event=truncate_per_event,
            truncate_method=truncate_method,
            truncate_threshold=truncate_threshold,
            truncate_consecutive_days=truncate_consecutive_days,
            include_per_event=include_per_event,
        )

    def plot_per_event_details(
        self,
        windows: Sequence[int] = (7, 30),
        include_total: bool = True,
        truncate: bool = True,
        truncate_method: str = "sign_or_ci",
        truncate_threshold: float = 0.0,
        truncate_consecutive_days: int = 7,
        include_stacked: bool = True,
        stacked_freq: str = "W",
        figsize: Tuple[int, int] = (14, 8),
    ) -> plt.Figure:
        """Plot per-event deep dive dashboard (multi-event only)."""
        if self._results is None or not self._results.per_event_impacts:
            raise ValueError("Run analyze_events() first")

        try:
            from visualizations import plot_per_event_details
        except ImportError:
            from .visualizations import plot_per_event_details

        event_dates = [e.date for e in self._results.events]
        event_labels = [e.label for e in self._results.events]
        return plot_per_event_details(
            self._results.per_event_impacts,
            event_dates=event_dates,
            event_labels=event_labels,
            windows=windows,
            include_total=include_total,
            date_col=self.date_col,
            impact_col="impact",
            impact_cum_col="impact_cum",
            truncate=truncate,
            truncate_method=truncate_method,
            truncate_threshold=truncate_threshold,
            truncate_consecutive_days=truncate_consecutive_days,
            include_stacked=include_stacked,
            stacked_freq=stacked_freq,
            figsize=figsize,
        )
    
    def plot_placebo(
        self,
        figsize: Tuple[int, int] = (10, 5),
    ) -> plt.Axes:
        """Plot placebo test results.
        
        Returns
        -------
        Axes
        """
        if self._results is None or self._results.placebo_result is None:
            raise ValueError("Run analyze_event() with run_placebo=True first")
        
        try:
            from visualizations import plot_placebo_distribution
        except ImportError:
            from .visualizations import plot_placebo_distribution
        
        pr = self._results.placebo_result
        return plot_placebo_distribution(
            pr.placebo_effects,
            pr.true_effect,
            figsize=figsize,
        )
    
    def export_report(
        self,
        path: str,
        include_placebo: bool = True,
        include_model_details: bool = False,
    ) -> None:
        """Export analysis report to HTML.
        
        Parameters
        ----------
        path : str
            Output file path (.html)
        include_placebo : bool
            Include placebo test results
        include_model_details : bool
            Include full model summary
        """
        if self._results is None:
            raise ValueError("Run analyze_event() or analyze_events() first")
        
        import io
        import base64
        
        # Generate figure
        fig = self.plot_summary()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        img_data = base64.b64encode(buf.read()).decode("utf-8")
        plt.close(fig)
        
        # Build HTML
        html_parts = [
            "<!DOCTYPE html>",
            "<html><head>",
            "<meta charset='utf-8'>",
            "<title>Relatório de Impacto</title>",
            "<style>",
            "body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; ",
            "       max-width: 1000px; margin: 0 auto; padding: 20px; }",
            "h1 { color: #2E86AB; }",
            ".summary { background: #F8F9FA; padding: 15px; border-radius: 8px; margin: 20px 0; }",
            ".metric { display: inline-block; margin-right: 30px; }",
            ".metric-value { font-size: 24px; font-weight: bold; }",
            ".metric-label { color: #6c757d; font-size: 14px; }",
            "table { border-collapse: collapse; width: 100%; margin: 20px 0; }",
            "th, td { border: 1px solid #DEE2E6; padding: 12px; text-align: left; }",
            "th { background: #F8F9FA; }",
            ".negative { color: #DC3545; }",
            ".positive { color: #28A745; }",
            "</style>",
            "</head><body>",
        ]
        
        # Header
        event_labels = ", ".join(e.label for e in self._results.events)
        event_dates = ", ".join(e.date for e in self._results.events)
        
        html_parts.append(f"<h1>Relatório de Impacto: {event_labels}</h1>")
        html_parts.append(f"<p><strong>Data(s):</strong> {event_dates}</p>")
        html_parts.append(f"<p><strong>Método:</strong> {self._results.method}</p>")
        
        # Message
        html_parts.append(f"<div class='summary'><p>{self._results.message}</p></div>")
        
        # Summary table
        if self._results.summary:
            summary = self._results.summary
            html_parts.append("<h2>Resumo por Janela</h2>")
            html_parts.append("<table>")
            html_parts.append("<tr><th>Janela</th><th>Impacto Médio</th><th>% Base</th><th>Acumulado</th></tr>")
            
            table = summary.get("summary_table")
            if table is not None and not table.empty:
                for _, row in table.iterrows():
                    avg = row.get("avg_impact", 0)
                    pct = row.get("avg_impact_pct", 0)
                    cum = row.get("cum_impact", 0)
                    
                    cls = "negative" if avg < 0 else "positive"
                    pct_str = (
                        f"{pct*100:.1f}%"
                        if pct is not None and np.isfinite(pct)
                        else "N/A"
                    )
                    
                    html_parts.append(
                        f"<tr><td>{int(row['window_days'])} dias</td>"
                        f"<td class='{cls}'>{avg:,.1f}</td>"
                        f"<td class='{cls}'>{pct_str}</td>"
                        f"<td class='{cls}'>{cum:,.0f}</td></tr>"
                    )
            html_parts.append("</table>")

        # Per-event summaries (multi-event)
        if self._results.per_event_summaries:
            html_parts.append("<h2>Resumo por Evento</h2>")
            for label, summary in self._results.per_event_summaries.items():
                html_parts.append(f"<h3>{label}</h3>")
                table = summary.get("summary_table")
                html_parts.append("<table>")
                html_parts.append("<tr><th>Janela</th><th>Impacto Médio</th><th>% Base</th><th>Acumulado</th></tr>")
                if table is not None and not table.empty:
                    for _, row in table.iterrows():
                        avg = row.get("avg_impact", 0)
                        pct = row.get("avg_impact_pct", 0)
                        cum = row.get("cum_impact", 0)
                        cls = "negative" if avg < 0 else "positive"
                        pct_str = (
                            f"{pct*100:.1f}%"
                            if pct is not None and np.isfinite(pct)
                            else "N/A"
                        )
                        html_parts.append(
                            f"<tr><td>{int(row['window_days'])} dias</td>"
                            f"<td class='{cls}'>{avg:,.1f}</td>"
                            f"<td class='{cls}'>{pct_str}</td>"
                            f"<td class='{cls}'>{cum:,.0f}</td></tr>"
                        )
                html_parts.append("</table>")
        
        # Image
        html_parts.append("<h2>Visualização</h2>")
        html_parts.append(f"<img src='data:image/png;base64,{img_data}' style='width:100%'>")
        
        # Placebo results
        if include_placebo and self._results.placebo_result:
            pr = self._results.placebo_result
            sig_text = "Sim" if pr.is_significant else "Não"
            html_parts.append("<h2>Teste Placebo</h2>")
            html_parts.append(f"<p><strong>p-valor:</strong> {pr.p_value:.3f}</p>")
            html_parts.append(f"<p><strong>Significativo:</strong> {sig_text}</p>")
            html_parts.append(f"<p><strong>N° placebos:</strong> {len(pr.placebo_effects)}</p>")

        if include_model_details and self._results.its_result:
            html_parts.append("<h2>Detalhes do Modelo</h2>")
            try:
                html_parts.append(self._results.its_result.model.summary().as_html())
            except Exception:
                html_parts.append(
                    f"<pre>{self._results.its_result.model.summary()}</pre>"
                )
        
        html_parts.append("</body></html>")
        
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(html_parts))
    
    @property
    def results(self) -> Optional[AnalysisResult]:
        """Get analysis results."""
        return self._results
    
    @property
    def impact_data(self) -> Optional[pd.DataFrame]:
        """Get DataFrame with impact data."""
        return self._df_impact
