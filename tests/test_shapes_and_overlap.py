import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_frame import (
    EventImpactAnalyzer,
    build_counterfactual_its,
    compare_effect_shapes,
    fit_its,
    fit_multi_event,
)


def test_abrupt_decay_shape_recovery_deterministic():
    n = 220
    event_date = "2023-03-01"
    halflife = 14.0
    level_new = -8.0
    transient = -12.0

    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    t = np.arange(n, dtype=float)
    event_pos = int(np.where(dates >= pd.Timestamp(event_date))[0][0])
    post = (t >= event_pos).astype(float)
    t_post = np.maximum(0, t - event_pos)
    decay = np.exp(-np.log(2.0) * t_post / halflife) * post
    y = 100 + 0.1 * t + level_new * post + transient * decay
    df = pd.DataFrame({"date": dates, "metric": y})

    result = fit_its(
        df,
        event_date=event_date,
        cov_type=None,
        effect_shape="abrupt_decay",
        decay_halflife_days=halflife,
    )
    assert np.isclose(result.level_effect, level_new + transient, atol=1e-8)
    assert np.isclose(result.long_run_effect, level_new, atol=1e-8)
    assert np.isclose(result.decay_effect, transient, atol=1e-8)

    pred = build_counterfactual_its(
        df,
        result.model,
        event_date=event_date,
        effect_shape="abrupt_decay",
        decay_halflife_days=halflife,
    )
    post_df = pred[pred["date"] >= pd.Timestamp(event_date)].copy()
    assert np.isclose(post_df["impact"].iloc[0], level_new + transient, atol=1e-8)
    assert np.isclose(post_df["impact"].iloc[-1], level_new, atol=0.05)


def test_temporary_change_shape_recovery_deterministic():
    n = 180
    event_date = "2023-03-01"
    window = 21
    temp_shift = -10.0

    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    t = np.arange(n, dtype=float)
    event_ts = pd.Timestamp(event_date)
    temp_end = event_ts + pd.Timedelta(days=window)
    pulse = ((dates >= event_ts) & (dates < temp_end)).astype(float)
    y = 90 + 0.2 * t + temp_shift * pulse
    df = pd.DataFrame({"date": dates, "metric": y})

    result = fit_its(
        df,
        event_date=event_date,
        cov_type=None,
        effect_shape="temporary_change",
        temporary_window_days=window,
    )
    assert np.isclose(result.level_effect, temp_shift, atol=1e-8)
    assert np.isclose(result.long_run_effect, 0.0, atol=1e-8)

    pred = build_counterfactual_its(
        df,
        result.model,
        event_date=event_date,
        effect_shape="temporary_change",
        temporary_window_days=window,
    )
    in_window = (pred["date"] >= event_ts) & (pred["date"] < temp_end)
    after_window = pred["date"] >= temp_end
    assert np.isclose(pred.loc[in_window, "impact"].mean(), temp_shift, atol=1e-8)
    assert np.isclose(pred.loc[after_window, "impact"].mean(), 0.0, atol=1e-8)


def test_overlap_drop_rows_recovers_true_effect_better_than_zero_terms():
    n = 260
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    t = np.arange(n, dtype=float)
    y = 100 + 0.12 * t
    spec = [("A", "2023-03-15", -10.0, -0.08), ("B", "2023-06-20", -6.0, -0.04)]
    for _, d, level, slope in spec:
        pos = int(np.where(dates >= pd.Timestamp(d))[0][0])
        post = (t >= pos).astype(float)
        t_post = np.maximum(0, t - pos)
        y = y + level * post + slope * t_post
    df = pd.DataFrame({"date": dates, "metric": y})

    zero_terms = fit_multi_event(
        df,
        event_dates=["2023-03-15", "2023-06-20"],
        event_labels=["A", "B"],
        exclude_window_days=5,
        overlap_mode="zero_terms",
        cov_type=None,
    )
    drop_rows = fit_multi_event(
        df,
        event_dates=["2023-03-15", "2023-06-20"],
        event_labels=["A", "B"],
        exclude_window_days=5,
        overlap_mode="drop_rows",
        cov_type=None,
    )

    err_zero = abs(zero_terms.event_effects["A"]["level_effect"] - (-10.0))
    err_drop = abs(drop_rows.event_effects["A"]["level_effect"] - (-10.0))
    assert err_drop < 1e-8
    assert err_zero > 1.0


def test_compare_effect_shapes_prefers_true_abrupt_decay():
    n = 220
    event_date = "2023-03-01"
    halflife = 14
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    t = np.arange(n, dtype=float)
    pos = int(np.where(dates >= pd.Timestamp(event_date))[0][0])
    post = (t >= pos).astype(float)
    t_post = np.maximum(0, t - pos)
    y = 120 + 0.1 * t - 7.0 * post - 9.0 * np.exp(-np.log(2.0) * t_post / halflife) * post
    df = pd.DataFrame({"date": dates, "metric": y})

    table = compare_effect_shapes(
        df,
        event_date=event_date,
        candidate_shapes=("abrupt_decay", "temporary_change"),
        decay_halflife_grid=(7, 14, 21),
        temporary_window_grid=(7, 14, 21),
        cov_type=None,
    )
    assert table.iloc[0]["shape"] == "abrupt_decay"


def test_analyze_event_auto_shape_and_shape_plots():
    n = 200
    event_date = "2023-03-15"
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    t = np.arange(n, dtype=float)
    pos = int(np.where(dates >= pd.Timestamp(event_date))[0][0])
    post = (t >= pos).astype(float)
    t_post = np.maximum(0, t - pos)
    y = 100 + 0.1 * t - 6.0 * post - 8.0 * np.exp(-np.log(2.0) * t_post / 14.0) * post
    df = pd.DataFrame({"date": dates, "metric": y})

    analyzer = EventImpactAnalyzer(df, date_col="date", y_col="metric")
    result = analyzer.analyze_event(event_date=event_date, cov_type=None)

    assert result.shape_comparison is not None
    assert not result.shape_comparison.empty
    assert result.selected_shape in {"abrupt_decay", "temporary_change", "level_slope"}

    ax1 = analyzer.plot_shape_tradeoffs()
    ax2 = analyzer.plot_effect_shape()
    assert ax1 is not None
    assert ax2 is not None
    plt.close("all")
