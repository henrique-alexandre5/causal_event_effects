import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_frame import (
    EventImpactAnalyzer,
    _add_multi_event_terms,
    build_truncation_mask,
    fit_its,
)


def _make_linear_data(
    start_date: str,
    periods: int,
    event_date: str,
    level_effect: float,
    slope_effect: float,
    base_level: float = 100.0,
    base_trend: float = 0.2,
) -> pd.DataFrame:
    dates = pd.date_range(start_date, periods=periods, freq="D")
    t = np.arange(periods, dtype=float)
    event_pos = int(np.where(dates >= pd.Timestamp(event_date))[0][0])
    post = (t >= event_pos).astype(float)
    t_post = np.maximum(0, t - event_pos)
    y = base_level + base_trend * t + level_effect * post + slope_effect * t_post
    return pd.DataFrame({"date": dates, "metric": y})


def test_fit_its_level_effect_is_event_day_jump():
    df = _make_linear_data(
        start_date="2023-01-01",
        periods=180,
        event_date="2023-03-15",
        level_effect=-12.0,
        slope_effect=-0.15,
    )
    result = fit_its(df, event_date="2023-03-15", cov_type=None)
    assert np.isclose(result.level_effect, -12.0, atol=1e-8)
    assert np.isclose(result.trend_effect, -0.15, atol=1e-8)


def test_overlap_exclusion_zeros_post_and_trend_terms():
    dates = pd.date_range("2023-01-01", periods=15, freq="D")
    df = pd.DataFrame({"date": dates, "metric": np.arange(len(dates), dtype=float)})
    out, _ = _add_multi_event_terms(
        df,
        event_dates=["2023-01-05", "2023-01-10"],
        event_labels=["Evento A", "Evento B"],
        exclude_window_days=2,
    )
    overlap_mask = (out["date"] >= pd.Timestamp("2023-01-08")) & (
        out["date"] < pd.Timestamp("2023-01-10")
    )
    assert (out.loc[overlap_mask, "post_evento_a"] == 0).all()
    assert (out.loc[overlap_mask, "t_post_evento_a"] == 0).all()


def test_truncation_mask_ci_only():
    dates = pd.date_range("2023-01-01", periods=8, freq="D")
    impacts = np.array([-5, -4, -3, -2, -2, -2, -2, -2], dtype=float)
    # CI includes zero from index 3 onward.
    ci_low = np.array([-6, -5, -4, -1, -1, -1, -1, -1], dtype=float)
    ci_high = np.array([-4, -3, -2, 1, 1, 1, 1, 1], dtype=float)
    df = pd.DataFrame(
        {
            "date": dates,
            "impact": impacts,
            "impact_ci_low": ci_low,
            "impact_ci_high": ci_high,
        }
    )
    mask = build_truncation_mask(
        base_dates=df["date"],
        per_event_impacts={"E1": df},
        event_dates=["2023-01-01"],
        event_labels=["E1"],
        truncate_method="ci_only",
        truncate_consecutive_days=2,
    )
    assert mask.sum() == 3
    assert bool(mask.iloc[0])
    assert bool(mask.iloc[2])
    assert not bool(mask.iloc[3])


def test_plot_defaults_reuse_analyze_truncation_params():
    df = _make_linear_data(
        start_date="2023-01-01",
        periods=160,
        event_date="2023-03-01",
        level_effect=-10.0,
        slope_effect=-0.1,
    )
    analyzer = EventImpactAnalyzer(df, date_col="date", y_col="metric")
    analyzer.analyze_event(
        event_date="2023-03-01",
        truncate_effects=False,
        truncate_method="threshold",
        truncate_threshold=1.5,
        truncate_consecutive_days=3,
        windows=(30,),
    )

    enabled, method, threshold, consecutive_days = analyzer._resolve_truncation_params(
        None, None, None, None
    )
    assert not enabled
    assert method == "threshold"
    assert np.isclose(threshold, 1.5)
    assert consecutive_days == 3


def test_analyze_event_duration_defaults_to_truncation_window():
    df = _make_linear_data(
        start_date="2023-01-01",
        periods=170,
        event_date="2023-03-01",
        level_effect=-9.0,
        slope_effect=-0.08,
    )
    analyzer = EventImpactAnalyzer(df, date_col="date", y_col="metric")
    result = analyzer.analyze_event(
        event_date="2023-03-01",
        truncate_consecutive_days=5,
        duration_consecutive_days=None,
        cov_type=None,
        windows=(30,),
    )

    assert result.duration is not None
    assert result.duration["consecutive_days"] == 5


def test_fit_its_include_trend_false_drops_time_term():
    df = _make_linear_data(
        start_date="2023-01-01",
        periods=140,
        event_date="2023-03-01",
        level_effect=-6.0,
        slope_effect=-0.05,
    )
    result = fit_its(
        df,
        event_date="2023-03-01",
        cov_type=None,
        include_trend=False,
    )
    params = set(result.model.params.index)
    assert "t" not in params
    assert "post" in params
    assert "t_post" in params
