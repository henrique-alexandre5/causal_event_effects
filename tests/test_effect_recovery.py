import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_frame import EventImpactAnalyzer


def _make_linear_effect_data(
    start_date: str,
    periods: int,
    event_dates: list[str],
    level_effects: list[float],
    slope_effects: list[float],
    base_level: float = 100.0,
    base_trend: float = 0.2,
    noise_std: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=periods, freq="D")
    t = np.arange(periods)

    y = base_level + base_trend * t
    for event_date, level, slope in zip(event_dates, level_effects, slope_effects):
        event_pos = int(np.where(dates >= pd.Timestamp(event_date))[0][0])
        t_post = np.maximum(0, t - event_pos)
        post = (t >= event_pos).astype(float)
        y = y + level * post + slope * t_post

    if noise_std > 0:
        y = y + rng.normal(0, noise_std, size=periods)

    return pd.DataFrame({"date": dates, "metric": y})


def _expected_cum_effect(level: float, slope: float, window: int) -> float:
    days = np.arange(window, dtype=float)
    return float((level + slope * days).sum())


def test_single_event_effect_recovery():
    df = _make_linear_effect_data(
        start_date="2023-01-01",
        periods=200,
        event_dates=["2023-04-01"],
        level_effects=[-15.0],
        slope_effects=[-0.2],
        noise_std=0.0,
    )
    analyzer = EventImpactAnalyzer(df, date_col="date", y_col="metric")
    results = analyzer.analyze_event(
        "2023-04-01",
        windows=(30,),
        truncate_effects=False,
    )

    table = results.summary["summary_table"]
    cum_impact = float(table.loc[table["window_days"] == 30, "cum_impact"].iloc[0])
    expected = _expected_cum_effect(-15.0, -0.2, 30)
    assert np.isclose(cum_impact, expected, atol=1e-3)


def test_multi_event_effect_recovery():
    event_dates = ["2023-03-01", "2023-06-01"]
    level_effects = [-12.0, -8.0]
    slope_effects = [-0.1, -0.05]
    df = _make_linear_effect_data(
        start_date="2023-01-01",
        periods=240,
        event_dates=event_dates,
        level_effects=level_effects,
        slope_effects=slope_effects,
        noise_std=0.0,
    )
    analyzer = EventImpactAnalyzer(df, date_col="date", y_col="metric")
    results = analyzer.analyze_events(
        event_dates=event_dates,
        labels=["Evento A", "Evento B"],
        windows=(30,),
        truncate_effects=False,
        impact_source="model",
    )

    for label, level, slope, date in zip(
        ["Evento A", "Evento B"], level_effects, slope_effects, event_dates
    ):
        df_event = results.per_event_impacts[label]
        start = pd.Timestamp(date)
        end = start + pd.Timedelta(days=30)
        window_df = df_event[(df_event["date"] >= start) & (df_event["date"] < end)]
        cum_impact = float(window_df["impact"].sum())
        expected = _expected_cum_effect(level, slope, 30)
        assert np.isclose(cum_impact, expected, atol=1e-3)
