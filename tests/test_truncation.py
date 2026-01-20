import sys
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_frame import (
    build_truncation_mask,
    build_truncated_combined_impact,
)


def _make_event_df(start_date: str, impacts: list[float]) -> pd.DataFrame:
    dates = pd.date_range(start_date, periods=len(impacts), freq="D")
    impacts_arr = np.array(impacts, dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "impact": impacts_arr,
            "impact_cum": impacts_arr.cumsum(),
            "y_cf": np.zeros(len(impacts)),
            "impact_ci_low": impacts_arr - 0.1,
            "impact_ci_high": impacts_arr + 0.1,
        }
    )


def test_truncation_mask_sign_change():
    df = _make_event_df("2023-01-01", [-1, -1, -1, -1, -1, 1, 1, 1, 1, 1])
    per_event_impacts = {"E1": df}
    mask = build_truncation_mask(
        df["date"],
        per_event_impacts,
        event_dates=["2023-01-01"],
        event_labels=["E1"],
        date_col="date",
        impact_col="impact",
        truncate_method="sign_or_ci",
        truncate_threshold=0.0,
        truncate_consecutive_days=2,
    )
    assert mask.sum() == 5
    assert bool(mask.iloc[0])
    assert bool(mask.iloc[4])
    assert not bool(mask.iloc[5])


def test_truncated_combined_impact_model_sum():
    df1 = _make_event_df("2023-01-01", [-2, -2, -2, 1, 1])
    df2 = _make_event_df("2023-01-06", [-3, -3, -3, -3, -3])
    per_event_impacts = {"E1": df1, "E2": df2}

    base_dates = pd.date_range("2023-01-01", periods=10, freq="D")
    df_impact = pd.DataFrame({"date": base_dates, "y_cf": 0.0})

    out = build_truncated_combined_impact(
        df_impact,
        per_event_impacts,
        event_dates=["2023-01-01", "2023-01-06"],
        event_labels=["E1", "E2"],
        date_col="date",
        truncate_method="sign_or_ci",
        truncate_threshold=0.0,
        truncate_consecutive_days=2,
    )

    expected = pd.Series(0.0, index=base_dates)
    df1_trunc = df1[df1["date"] <= pd.Timestamp("2023-01-03")]
    df2_trunc = df2[df2["date"] <= pd.Timestamp("2023-01-10")]
    expected = expected.add(df1_trunc.set_index("date")["impact"], fill_value=0.0)
    expected = expected.add(df2_trunc.set_index("date")["impact"], fill_value=0.0)

    assert np.allclose(out.set_index("date")["impact"].values, expected.values)
