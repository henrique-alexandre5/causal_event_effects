"""Visualization utilities for event impact analysis.

This module provides standardized, publication-quality visualizations
for communicating causal impact results to business stakeholders.
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

# Color palette for consistent styling
COLORS = {
    "observed": "#2E86AB",
    "counterfactual": "#E94F37",
    "ci_fill": "#E94F37",
    "impact_positive": "#28A745",
    "impact_negative": "#DC3545",
    "event_line": "#343A40",
    "grid": "#E9ECEF",
    "text": "#212529",
}

# Style configuration
STYLE_CONFIG = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.3,
    "font.family": "sans-serif",
    "font.size": 10,
}


def _apply_style():
    """Apply consistent style to matplotlib."""
    for key, value in STYLE_CONFIG.items():
        plt.rcParams[key] = value


def _format_value(value: float, decimals: int = 1) -> str:
    """Format large numbers with K/M/B suffixes."""
    if abs(value) >= 1e9:
        return f"{value/1e9:.{decimals}f}B"
    if abs(value) >= 1e6:
        return f"{value/1e6:.{decimals}f}M"
    if abs(value) >= 1e3:
        return f"{value/1e3:.{decimals}f}K"
    return f"{value:.{decimals}f}"


def plot_series_with_ci(
    df: pd.DataFrame,
    event_dates: Union[str, List[str]],
    date_col: str = "date",
    y_col: str = "metric",
    y_hat_col: str = "y_hat",
    y_cf_col: str = "y_cf",
    ci_lower_col: Optional[str] = None,
    ci_upper_col: Optional[str] = None,
    event_labels: Optional[List[str]] = None,
    title: str = "Série Observada vs Contrafactual",
    figsize: Tuple[int, int] = (12, 5),
    show_legend: bool = True,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot observed series vs counterfactual with confidence intervals.
    
    Parameters
    ----------
    df : DataFrame
        Data with observed, predicted, and counterfactual values
    event_dates : str or list
        Single event date or list of event dates
    date_col : str
        Column with dates
    y_col : str
        Column with observed values
    y_hat_col : str
        Column with predicted values
    y_cf_col : str
        Column with counterfactual values
    ci_lower_col, ci_upper_col : str, optional
        Columns with confidence interval bounds
    event_labels : list, optional
        Labels for each event
    title : str
        Plot title
    figsize : tuple
        Figure size
    show_legend : bool
        Whether to show legend
    ax : Axes, optional
        Matplotlib axes to plot on
    
    Returns
    -------
    Axes
    """
    _apply_style()
    
    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(figsize=figsize)
    
    # Ensure event_dates is a list
    if isinstance(event_dates, str):
        event_dates = [event_dates]
    
    # Plot observed
    ax.plot(
        df[date_col],
        df[y_col],
        color=COLORS["observed"],
        linewidth=2,
        label="Observado",
        zorder=3,
    )
    
    # Plot counterfactual
    if y_cf_col in df.columns:
        ax.plot(
            df[date_col],
            df[y_cf_col],
            color=COLORS["counterfactual"],
            linewidth=2,
            linestyle="--",
            label="Contrafactual",
            zorder=2,
        )
        
        # Add confidence interval if available
        if ci_lower_col and ci_upper_col and ci_lower_col in df.columns:
            ax.fill_between(
                df[date_col],
                df[ci_lower_col],
                df[ci_upper_col],
                color=COLORS["ci_fill"],
                alpha=0.15,
                label="IC 95%",
                zorder=1,
            )
    
    # Add event lines
    for i, event_date in enumerate(event_dates):
        event_ts = pd.Timestamp(event_date)
        label = event_labels[i] if event_labels and i < len(event_labels) else None
        ax.axvline(
            event_ts,
            color=COLORS["event_line"],
            linestyle="--",
            linewidth=1.5,
            alpha=0.8,
            zorder=4,
        )
        if label:
            y_pos = ax.get_ylim()[1] * 0.95
            ax.annotate(
                label,
                xy=(event_ts, y_pos),
                xytext=(5, 0),
                textcoords="offset points",
                fontsize=9,
                fontweight="bold",
                color=COLORS["event_line"],
                rotation=90,
                va="top",
            )
    
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Data", fontsize=10)
    ax.set_ylabel(y_col.replace("_", " ").title(), fontsize=10)
    
    # Format x-axis dates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    
    if show_legend:
        ax.legend(loc="upper left", framealpha=0.9)
    
    ax.grid(True, alpha=0.3)
    if created_ax:
        plt.tight_layout()
    
    return ax


def plot_event_study(
    df: pd.DataFrame,
    event_date: str,
    impact_col: str = "impact",
    date_col: str = "date",
    ci_lower_col: Optional[str] = None,
    ci_upper_col: Optional[str] = None,
    pre_periods: int = 30,
    post_periods: int = 60,
    title: str = "Event Study: Impacto por Dia",
    figsize: Tuple[int, int] = (12, 5),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot event study showing daily impact relative to event date.
    
    Parameters
    ----------
    df : DataFrame
        Data with impact column
    event_date : str
        Event date
    impact_col : str
        Column with impact values
    date_col : str
        Column with dates
    ci_lower_col, ci_upper_col : str, optional
        Columns with confidence interval bounds
    pre_periods, post_periods : int
        Number of periods to show before/after event
    title : str
        Plot title
    figsize : tuple
        Figure size
    ax : Axes, optional
        Matplotlib axes
        
    Returns
    -------
    Axes
    """
    _apply_style()
    
    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(figsize=figsize)
    
    event_ts = pd.Timestamp(event_date)
    df_plot = df.copy()
    df_plot["event_time"] = (df_plot[date_col] - event_ts).dt.days
    
    # Filter to window
    df_plot = df_plot[
        (df_plot["event_time"] >= -pre_periods) & 
        (df_plot["event_time"] <= post_periods)
    ]
    
    # Color bars by sign
    colors = [
        COLORS["impact_negative"] if v < 0 else COLORS["impact_positive"]
        for v in df_plot[impact_col]
    ]
    
    bars = ax.bar(
        df_plot["event_time"],
        df_plot[impact_col],
        color=colors,
        alpha=0.7,
        edgecolor="white",
        linewidth=0.5,
    )
    
    # Add error bars if CI available
    if ci_lower_col and ci_upper_col and ci_lower_col in df_plot.columns:
        errors = [
            df_plot[impact_col] - df_plot[ci_lower_col],
            df_plot[ci_upper_col] - df_plot[impact_col],
        ]
        ax.errorbar(
            df_plot["event_time"],
            df_plot[impact_col],
            yerr=errors,
            fmt="none",
            color=COLORS["text"],
            alpha=0.5,
            capsize=2,
        )
    
    # Reference lines
    ax.axhline(0, color=COLORS["text"], linewidth=1, zorder=1)
    ax.axvline(0, color=COLORS["event_line"], linestyle="--", linewidth=2, zorder=2)
    
    # Annotations
    ax.annotate(
        "Evento",
        xy=(0, ax.get_ylim()[1]),
        xytext=(5, -5),
        textcoords="offset points",
        fontsize=10,
        fontweight="bold",
        color=COLORS["event_line"],
    )
    
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Dias desde o evento", fontsize=10)
    ax.set_ylabel("Impacto", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    
    if created_ax:
        plt.tight_layout()
    return ax


def plot_cumulative_impact(
    df: pd.DataFrame,
    event_date: str,
    impact_cum_col: str = "impact_cum",
    date_col: str = "date",
    windows: Sequence[int] = (7, 30, 90),
    title: str = "Impacto Acumulado",
    figsize: Tuple[int, int] = (12, 5),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot cumulative impact with window annotations.
    
    Parameters
    ----------
    df : DataFrame
        Data with cumulative impact
    event_date : str
        Event date
    impact_cum_col : str
        Column with cumulative impact
    date_col : str
        Column with dates
    windows : sequence
        Windows to annotate (in days)
    title : str
        Plot title
    figsize : tuple
        Figure size
    ax : Axes, optional
        Matplotlib axes
        
    Returns
    -------
    Axes
    """
    _apply_style()
    
    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(figsize=figsize)
    
    event_ts = pd.Timestamp(event_date)
    df_sorted = df.sort_values(date_col)
    
    # Determine color based on final value
    final_impact = df_sorted[impact_cum_col].iloc[-1]
    line_color = COLORS["impact_negative"] if final_impact < 0 else COLORS["impact_positive"]
    
    ax.plot(
        df_sorted[date_col],
        df_sorted[impact_cum_col],
        color=line_color,
        linewidth=2.5,
    )
    
    ax.fill_between(
        df_sorted[date_col],
        0,
        df_sorted[impact_cum_col],
        alpha=0.2,
        color=line_color,
    )
    
    # Reference lines
    ax.axhline(0, color=COLORS["text"], linewidth=1)
    ax.axvline(event_ts, color=COLORS["event_line"], linestyle="--", linewidth=1.5)
    
    # Annotate windows
    post_df = df_sorted[df_sorted[date_col] >= event_ts]
    for window in windows:
        end_ts = event_ts + pd.Timedelta(days=window)
        window_df = post_df[post_df[date_col] <= end_ts]
        if not window_df.empty:
            cum_val = window_df[impact_cum_col].iloc[-1]
            ax.annotate(
                f"{window}d: {_format_value(cum_val)}",
                xy=(end_ts, cum_val),
                xytext=(5, 10 if cum_val > 0 else -10),
                textcoords="offset points",
                fontsize=9,
                fontweight="bold",
                color=line_color,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
            )
            ax.scatter([end_ts], [cum_val], color=line_color, s=50, zorder=5)

    last_date = df_sorted[date_col].iloc[-1]
    if "impact" in df_sorted.columns:
        non_zero = df_sorted[(df_sorted[date_col] >= event_ts) & (df_sorted["impact"] != 0)]
        if not non_zero.empty:
            last_date = non_zero[date_col].iloc[-1]
    last_value = df_sorted.loc[df_sorted[date_col] == last_date, impact_cum_col].iloc[-1]
    ax.annotate(
        f"Final: {_format_value(last_value)}",
        xy=(last_date, last_value),
        xytext=(8, 10 if last_value > 0 else -10),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color=line_color,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )
    ax.scatter([last_date], [last_value], color=line_color, s=50, zorder=5)
    
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Data", fontsize=10)
    ax.set_ylabel("Impacto Acumulado", fontsize=10)
    
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    ax.grid(True, alpha=0.3)
    
    if created_ax:
        plt.tight_layout()
    return ax


def plot_event_effects_bar(
    per_event_impacts: Dict[str, pd.DataFrame],
    event_dates: Sequence[str],
    event_labels: Optional[Sequence[str]] = None,
    windows: Sequence[int] = (7, 30),
    include_total: bool = True,
    date_col: str = "date",
    impact_col: str = "impact",
    truncate: bool = True,
    truncate_method: str = "sign_or_ci",
    truncate_threshold: float = 0.0,
    truncate_consecutive_days: int = 7,
    title: str = "Efeito por evento (acumulado)",
    figsize: Tuple[int, int] = (12, 5),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot per-event cumulative effects for selected windows."""
    _apply_style()

    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(figsize=figsize)

    label_list = list(per_event_impacts.keys())
    if event_labels and len(event_labels) == len(event_dates):
        date_map = {label: pd.Timestamp(d) for label, d in zip(event_labels, event_dates)}
    else:
        date_map = {label: pd.Timestamp(d) for label, d in zip(label_list, event_dates)}

    window_list = list(windows)
    if include_total:
        window_list.append("total")
    colors = plt.cm.Set2.colors
    width = 0.8 / max(1, len(window_list))
    y_pos = np.arange(len(label_list))

    for j, window in enumerate(window_list):
        values = []
        for label in label_list:
            df = per_event_impacts[label]
            df_plot = df
            if truncate and label in date_map:
                df_plot = _truncate_impact_series(
                    df,
                    event_date=date_map[label],
                    date_col=date_col,
                    impact_col=impact_col,
                    ci_low_col="impact_ci_low" if "impact_ci_low" in df.columns else None,
                    ci_high_col="impact_ci_high" if "impact_ci_high" in df.columns else None,
                    method=truncate_method,
                    threshold=truncate_threshold,
                    consecutive_days=truncate_consecutive_days,
                )
            if window == "total":
                window_df = df_plot[df_plot[date_col] >= date_map[label]]
                values.append(float(window_df[impact_col].sum()) if not window_df.empty else 0.0)
            else:
                end_ts = date_map[label] + pd.Timedelta(days=int(window))
                window_df = df_plot[(df_plot[date_col] >= date_map[label]) & (df_plot[date_col] <= end_ts)]
                values.append(float(window_df[impact_col].sum()) if not window_df.empty else 0.0)

        offset = (j - (len(window_list) - 1) / 2) * width
        ax.barh(
            y_pos + offset,
            values,
            height=width * 0.9,
            color=colors[j % len(colors)],
            alpha=0.85,
            edgecolor="white",
            label="Total" if window == "total" else f"{int(window)} dias",
        )

    ax.axvline(0, color=COLORS["text"], linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(label_list)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=18)
    ax.set_xlabel("Impacto acumulado", fontsize=10, labelpad=8)
    ax.margins(y=0.12)
    ax.grid(True, alpha=0.3, axis="x")
    ax.legend(loc="upper right", framealpha=0.9)

    if created_ax:
        plt.tight_layout()
    return ax


def plot_daily_impact(
    df: pd.DataFrame,
    event_dates: Union[str, List[str]],
    date_col: str = "date",
    impact_col: str = "impact",
    ci_lower_col: Optional[str] = None,
    ci_upper_col: Optional[str] = None,
    style: str = "line",
    title: str = "Impacto Diário (total)",
    figsize: Tuple[int, int] = (12, 5),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot daily impact over calendar time with optional CI."""
    _apply_style()

    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(figsize=figsize)

    if isinstance(event_dates, str):
        event_dates = [event_dates]

    if style == "bar":
        colors = [
            COLORS["impact_negative"] if v < 0 else COLORS["impact_positive"]
            for v in df[impact_col]
        ]
        ax.bar(
            df[date_col],
            df[impact_col],
            color=colors,
            alpha=0.75,
            edgecolor="white",
            linewidth=0.5,
            label="Impacto diário",
            width=0.9,
        )
        if ci_lower_col and ci_upper_col and ci_lower_col in df.columns:
            errors = [
                df[impact_col] - df[ci_lower_col],
                df[ci_upper_col] - df[impact_col],
            ]
            ax.errorbar(
                df[date_col],
                df[impact_col],
                yerr=errors,
                fmt="none",
                color=COLORS["text"],
                alpha=0.45,
                capsize=2,
            )
    else:
        ax.plot(
            df[date_col],
            df[impact_col],
            color=COLORS["observed"],
            linewidth=2,
            label="Impacto diário",
        )
        if ci_lower_col and ci_upper_col and ci_lower_col in df.columns:
            ax.fill_between(
                df[date_col],
                df[ci_lower_col],
                df[ci_upper_col],
                color=COLORS["ci_fill"],
                alpha=0.12,
                label="IC 95%",
            )

    for event_date in event_dates:
        ax.axvline(
            pd.Timestamp(event_date),
            color=COLORS["event_line"],
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
        )

    ax.axhline(0, color=COLORS["text"], linewidth=1)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Data", fontsize=10)
    ax.set_ylabel("Impacto", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    if created_ax:
        plt.tight_layout()
    return ax


def plot_cumulative_impact_by_event(
    per_event_impacts: Dict[str, pd.DataFrame],
    event_dates: Optional[Sequence[str]] = None,
    event_labels: Optional[Sequence[str]] = None,
    date_col: str = "date",
    impact_cum_col: str = "impact_cum",
    truncate: bool = True,
    truncate_method: str = "sign_or_ci",
    truncate_threshold: float = 0.0,
    truncate_consecutive_days: int = 7,
    title: str = "Impacto Acumulado por Evento",
    figsize: Tuple[int, int] = (12, 5),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot cumulative impact lines broken out by event."""
    _apply_style()

    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(figsize=figsize)

    label_list = list(per_event_impacts.keys())
    date_map = {}
    if event_dates and event_labels and len(event_dates) == len(event_labels):
        date_map = {label: pd.Timestamp(d) for label, d in zip(event_labels, event_dates)}

    colors = plt.cm.tab10.colors
    for idx, label in enumerate(label_list):
        df = per_event_impacts[label]
        df_plot = df
        if truncate and label in date_map:
            df_plot = _truncate_impact_series(
                df,
                event_date=date_map[label],
                date_col=date_col,
                impact_col="impact",
                ci_low_col="impact_ci_low" if "impact_ci_low" in df.columns else None,
                ci_high_col="impact_ci_high" if "impact_ci_high" in df.columns else None,
                method=truncate_method,
                threshold=truncate_threshold,
                consecutive_days=truncate_consecutive_days,
            )
        color = colors[idx % len(colors)]
        ax.plot(
            df_plot[date_col],
            df_plot[impact_cum_col],
            label=label,
            linewidth=2,
            color=color,
        )

    ax.axhline(0, color=COLORS["text"], linewidth=1)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=18)
    ax.set_xlabel("Data", fontsize=10, labelpad=8)
    ax.set_ylabel("Impacto Acumulado", fontsize=10, labelpad=8)
    ax.margins(y=0.18)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    ax.legend(loc="upper left", framealpha=0.9)

    if created_ax:
        plt.tight_layout()
    return ax


def plot_stacked_impact_by_period(
    per_event_impacts: Dict[str, pd.DataFrame],
    event_dates: Sequence[str],
    event_labels: Optional[Sequence[str]] = None,
    date_col: str = "date",
    impact_col: str = "impact",
    freq: str = "W",
    truncate: bool = True,
    truncate_method: str = "sign_or_ci",
    truncate_threshold: float = 0.0,
    truncate_consecutive_days: int = 7,
    title: str = "Impacto por Período (stacked)",
    figsize: Tuple[int, int] = (12, 5),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot stacked impact by period (weekly/monthly) broken out by event."""
    _apply_style()

    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(figsize=figsize)

    label_list = list(per_event_impacts.keys())
    if event_labels and len(event_labels) == len(event_dates):
        date_map = {label: pd.Timestamp(d) for label, d in zip(event_labels, event_dates)}
    else:
        date_map = {label: pd.Timestamp(d) for label, d in zip(label_list, event_dates)}

    frames = []
    for label in label_list:
        df = per_event_impacts[label]
        df_plot = df
        if truncate and label in date_map:
            df_plot = _truncate_impact_series(
                df,
                event_date=date_map[label],
                date_col=date_col,
                impact_col=impact_col,
                ci_low_col="impact_ci_low" if "impact_ci_low" in df.columns else None,
                ci_high_col="impact_ci_high" if "impact_ci_high" in df.columns else None,
                method=truncate_method,
                threshold=truncate_threshold,
                consecutive_days=truncate_consecutive_days,
            )
        tmp = df_plot[[date_col, impact_col]].copy()
        tmp["event"] = label
        frames.append(tmp)

    if not frames:
        return ax

    df_all = pd.concat(frames, ignore_index=True)
    df_all[date_col] = pd.to_datetime(df_all[date_col])
    grouped = (
        df_all.groupby([pd.Grouper(key=date_col, freq=freq), "event"])[impact_col]
        .sum()
        .reset_index()
    )
    pivot = grouped.pivot(index=date_col, columns="event", values=impact_col).fillna(0)

    pivot.plot(kind="bar", stacked=True, ax=ax, width=0.9)
    ax.axhline(0, color=COLORS["text"], linewidth=1)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Período", fontsize=10, labelpad=6)
    ax.set_ylabel("Impacto", fontsize=10, labelpad=6)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: _format_value(x)))
    ax.legend(loc="upper left", framealpha=0.9)

    tick_labels = []
    for idx in pivot.index:
        if isinstance(idx, pd.Timestamp):
            fmt = "%b %Y" if freq.upper().startswith("M") else "%d/%m"
            tick_labels.append(idx.strftime(fmt))
        else:
            tick_labels.append(str(idx))
    ax.set_xticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(tick_labels, rotation=45, ha="right")
    ax.grid(True, alpha=0.3, axis="y")

    pos_stack = pivot.clip(lower=0).sum(axis=1)
    neg_stack = pivot.clip(upper=0).sum(axis=1)
    max_pos = float(pos_stack.max()) if not pos_stack.empty else 0.0
    min_neg = float(neg_stack.min()) if not neg_stack.empty else 0.0
    max_abs_stack = max(abs(max_pos), abs(min_neg), 1.0)
    pad = max_abs_stack * 0.12
    ax.set_ylim(min_neg - pad, max_pos + pad)

    offset = max_abs_stack * 0.03
    for idx, row in enumerate(pivot.itertuples(index=False)):
        values = np.array(row, dtype=float)
        total = float(np.nansum(values))
        pos = float(np.nansum(values[values > 0])) if values.size else 0.0
        neg = float(np.nansum(values[values < 0])) if values.size else 0.0
        if total >= 0:
            y = pos + offset
            va = "bottom"
        else:
            y = neg - offset
            va = "top"
        ax.annotate(
            _format_value(total),
            xy=(idx, y),
            ha="center",
            va=va,
            fontsize=9,
            fontweight="bold",
            clip_on=False,
        )

    if created_ax:
        plt.tight_layout()
    return ax


def _truncate_impact_series(
    df: pd.DataFrame,
    event_date: pd.Timestamp,
    date_col: str,
    impact_col: str,
    ci_low_col: Optional[str],
    ci_high_col: Optional[str],
    method: str,
    threshold: float,
    consecutive_days: int,
) -> pd.DataFrame:
    df_sorted = df.sort_values(date_col).copy()
    post_df = df_sorted[df_sorted[date_col] >= event_date]
    if post_df.empty:
        return df_sorted

    impacts = post_df[impact_col].values
    end_date = None
    if consecutive_days < 1:
        consecutive_days = 1

    def find_run(condition: Sequence[bool]) -> Optional[int]:
        count = 0
        for idx, ok in enumerate(condition):
            count = count + 1 if ok else 0
            if count >= consecutive_days:
                return idx - consecutive_days + 1
        return None

    if method in {"ci_only", "ci"}:
        if ci_low_col and ci_high_col and ci_low_col in post_df.columns:
            low = post_df[ci_low_col].values
            high = post_df[ci_high_col].values
            zero_cond = [(l <= 0) and (h >= 0) for l, h in zip(low, high)]
            zero_idx = find_run(zero_cond)
            if zero_idx is not None:
                end_idx = max(zero_idx - 1, 0)
                end_date = post_df.iloc[end_idx][date_col]

    if method in {"sign_change", "sign_or_zero", "sign_or_ci"}:
        first_idx = None
        for i, val in enumerate(impacts):
            if abs(val) > threshold:
                first_idx = i
                break
        if first_idx is not None:
            initial_sign = np.sign(impacts[first_idx])

            sign_change = [
                (np.sign(val) != initial_sign) and (abs(val) > threshold) for val in impacts
            ]
            sign_idx = find_run(sign_change)

            zero_idx = None
            if method in {"sign_or_zero", "sign_or_ci"}:
                if method == "sign_or_zero":
                    zero_cond = [abs(val) <= threshold for val in impacts]
                else:
                    if ci_low_col and ci_high_col and ci_low_col in post_df.columns:
                        low = post_df[ci_low_col].values
                        high = post_df[ci_high_col].values
                        zero_cond = [(l <= 0) and (h >= 0) for l, h in zip(low, high)]
                    else:
                        zero_cond = [abs(val) <= threshold for val in impacts]
                zero_idx = find_run(zero_cond)

            candidates = [idx for idx in [sign_idx, zero_idx] if idx is not None]
            if candidates:
                start_idx = min(candidates)
                end_idx = max(start_idx - 1, 0)
                end_date = post_df.iloc[end_idx][date_col]

    if method == "threshold" and end_date is None:
        values = post_df[impact_col].abs().values
        for i in range(len(values) - consecutive_days + 1):
            window = values[i : i + consecutive_days]
            if (window <= threshold).all():
                end_date = post_df.iloc[i - 1][date_col] if i > 0 else post_df.iloc[0][date_col]
                break

    if end_date is None:
        return df_sorted

    mask = df_sorted[date_col] > end_date
    df_sorted.loc[mask, impact_col] = 0.0
    if ci_low_col and ci_high_col and ci_low_col in df_sorted.columns:
        df_sorted.loc[mask, ci_low_col] = 0.0
        df_sorted.loc[mask, ci_high_col] = 0.0
    if "impact_cum" in df_sorted.columns:
        df_sorted = df_sorted.sort_values(date_col)
        df_sorted["impact_cum"] = df_sorted[impact_col].cumsum()
    return df_sorted


def plot_executive_summary(
    df: pd.DataFrame,
    event_dates: Union[str, List[str]],
    summary: dict,
    impact_df: Optional[pd.DataFrame] = None,
    duration: Optional[dict] = None,
    event_labels: Optional[List[str]] = None,
    event_effects: Optional[Dict[str, dict]] = None,
    per_event_impacts: Optional[Dict[str, pd.DataFrame]] = None,
    date_col: str = "date",
    y_col: str = "metric",
    impact_col: str = "impact",
    impact_cum_col: str = "impact_cum",
    y_cf_col: str = "y_cf",
    figsize: Tuple[int, int] = (14, 10),
    save_path: Optional[str] = None,
    truncate_per_event: bool = True,
    truncate_method: str = "sign_or_ci",
    truncate_threshold: float = 0.0,
    truncate_consecutive_days: int = 7,
    include_per_event: Optional[bool] = None,
) -> plt.Figure:
    """Create executive summary dashboard with key visualizations.
    
    Parameters
    ----------
    summary : dict
        Output from build_business_summary()
    event_dates : str or list
        Event date(s)
    impact_df : DataFrame, optional
        Data to use for impact plots (defaults to df)
    duration : dict, optional
        Output from estimate_effect_duration()
    event_labels : list, optional
        Labels for events
    event_effects : dict, optional
        Per-event effects for multi-event summaries
    per_event_impacts : dict, optional
        Per-event impact series for multi-event summaries
    truncate_per_event : bool
        Whether to truncate per-event plots (multi-event only)
    truncate_method : str
        Truncation method: "sign_or_ci", "sign_or_zero", "sign_change",
        "ci_only"/"ci" or "threshold"
    truncate_threshold : float
        Threshold for truncation when method="threshold"
    truncate_consecutive_days : int
        Consecutive days for threshold truncation
    include_per_event : bool, optional
        Whether to include per-event plots in multi-event summaries
    date_col, y_col, impact_col, impact_cum_col, y_cf_col : str
        Column names
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure
        
    Returns
    -------
    Figure
    """
    _apply_style()
    
    # Ensure event_dates is a list
    if isinstance(event_dates, str):
        event_dates = [event_dates]

    multi_mode = per_event_impacts is not None and len(per_event_impacts) > 1
    if include_per_event is None:
        include_per_event = not multi_mode
    if multi_mode and include_per_event and figsize == (14, 10):
        figsize = (14, 12)

    fig = plt.figure(figsize=figsize)
    impact_df = impact_df if impact_df is not None else df

    # Grid layout
    if multi_mode and include_per_event:
        gs = fig.add_gridspec(4, 2, height_ratios=[0.3, 1, 1, 1], hspace=0.55, wspace=0.25)
    else:
        gs = fig.add_gridspec(3, 2, height_ratios=[0.3, 1, 1], hspace=0.5, wspace=0.25)
    
    # === Header with key metrics ===
    ax_header = fig.add_subplot(gs[0, :])
    ax_header.axis("off")
    
    # Build header text
    if event_labels and len(event_labels) > 1:
        main_event = ""
        min_date = min(pd.Timestamp(d) for d in event_dates).strftime("%d/%m/%Y")
        max_date = max(pd.Timestamp(d) for d in event_dates).strftime("%d/%m/%Y")
        main_date = f"{min_date} - {max_date}"
        label_prefix = f"EVENTOS ({len(event_labels)})"
    else:
        main_event = event_labels[0] if event_labels else "Evento"
        main_date = pd.Timestamp(event_dates[0]).strftime("%d/%m/%Y")
        label_prefix = "EVENTO"
    
    pct_effect = summary.get("pct_effect_post")
    cum_effect = summary.get("cum_effect_post")
    
    pct_str = (
        f"{pct_effect*100:.1f}%"
        if pct_effect is not None and np.isfinite(pct_effect)
        else "N/A"
    )
    cum_str = (
        _format_value(cum_effect)
        if cum_effect is not None and np.isfinite(cum_effect)
        else "N/A"
    )
    
    duration_str = ""
    if duration and duration.get("duration_days") is not None:
        duration_str = f" | Duração: ~{duration['duration_days']} dias"
    
    header_window = summary.get("header_window")
    window_text = f" ({header_window}d)" if header_window else ""
    event_text = f"{label_prefix}: {main_event}  |  " if main_event else f"{label_prefix}  |  "
    header_text = (
        f"{event_text}Data: {main_date}  |  "
        f"Impacto Médio{window_text}: {pct_str}  |  Acumulado{window_text}: {cum_str}{duration_str}"
    )
    
    ax_header.text(
        0.5, 0.5, header_text,
        transform=ax_header.transAxes,
        fontsize=14,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="#F8F9FA",
            edgecolor="#DEE2E6",
            linewidth=2,
        ),
    )
    
    # === Series vs Counterfactual (top row) ===
    ax_series = fig.add_subplot(gs[1, :])
    ci_lower_col = "y_cf_lower" if "y_cf_lower" in df.columns else None
    ci_upper_col = "y_cf_upper" if "y_cf_upper" in df.columns else None
    plot_series_with_ci(
        df,
        event_dates=event_dates,
        date_col=date_col,
        y_col=y_col,
        y_cf_col=y_cf_col,
        ci_lower_col=ci_lower_col,
        ci_upper_col=ci_upper_col,
        event_labels=event_labels,
        title="Série Observada vs Contrafactual",
        ax=ax_series,
    )
    
    # === Bottom rows ===
    ax_event = fig.add_subplot(gs[2, 0])
    impact_ci_low_col = "impact_ci_low" if "impact_ci_low" in df.columns else None
    impact_ci_high_col = "impact_ci_high" if "impact_ci_high" in df.columns else None
    if multi_mode:
        plot_daily_impact(
            impact_df,
            event_dates=event_dates,
            date_col=date_col,
            impact_col=impact_col,
            ci_lower_col=impact_ci_low_col,
            ci_upper_col=impact_ci_high_col,
            style="bar",
            title="Impacto Diário (total)",
            ax=ax_event,
        )
    else:
        plot_event_study(
            impact_df,
            event_date=event_dates[0],
            impact_col=impact_col,
            date_col=date_col,
            ci_lower_col=impact_ci_low_col,
            ci_upper_col=impact_ci_high_col,
            title="Event Study: Impacto Diário",
            ax=ax_event,
        )
    
    ax_cum = fig.add_subplot(gs[2, 1])
    plot_cumulative_impact(
        impact_df,
        event_date=event_dates[0],
        impact_cum_col=impact_cum_col,
        date_col=date_col,
        title="Impacto Acumulado",
        ax=ax_cum,
    )

    if multi_mode and include_per_event:
        ax_event_bar = fig.add_subplot(gs[3, 0])
        plot_event_effects_bar(
            per_event_impacts,
            event_dates=event_dates,
            event_labels=event_labels,
            windows=(7, 30),
            date_col=date_col,
            impact_col=impact_col,
            truncate=truncate_per_event,
            truncate_method=truncate_method,
            truncate_threshold=truncate_threshold,
            truncate_consecutive_days=truncate_consecutive_days,
            title="Efeito por evento (modelo, acumulado)",
            ax=ax_event_bar,
        )

        ax_cum_events = fig.add_subplot(gs[3, 1])
        plot_cumulative_impact_by_event(
            per_event_impacts,
            event_dates=event_dates,
            event_labels=event_labels,
            date_col=date_col,
            impact_cum_col="impact_cum",
            truncate=truncate_per_event,
            truncate_method=truncate_method,
            truncate_threshold=truncate_threshold,
            truncate_consecutive_days=truncate_consecutive_days,
            title="Impacto Acumulado por Evento (modelo)",
            ax=ax_cum_events,
        )
    
    if multi_mode and include_per_event:
        fig.subplots_adjust(
            top=0.9,
            bottom=0.05,
            left=0.06,
            right=0.98,
            hspace=0.6,
            wspace=0.25,
        )
    else:
        fig.subplots_adjust(
            top=0.9,
            bottom=0.06,
            left=0.06,
            right=0.98,
            hspace=0.5,
            wspace=0.25,
        )
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    
    return fig


def plot_per_event_details(
    per_event_impacts: Dict[str, pd.DataFrame],
    event_dates: Sequence[str],
    event_labels: Optional[Sequence[str]] = None,
    windows: Sequence[int] = (7, 30),
    include_total: bool = True,
    date_col: str = "date",
    impact_col: str = "impact",
    impact_cum_col: str = "impact_cum",
    truncate: bool = True,
    truncate_method: str = "sign_or_ci",
    truncate_threshold: float = 0.0,
    truncate_consecutive_days: int = 7,
    include_stacked: bool = True,
    stacked_freq: str = "W",
    figsize: Tuple[int, int] = (14, 8),
) -> plt.Figure:
    """Create a per-event deep dive dashboard."""
    _apply_style()

    if include_stacked:
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.6, wspace=0.35)
        ax_bar = fig.add_subplot(gs[0, 0])
        ax_cum = fig.add_subplot(gs[0, 1])
        ax_stack = fig.add_subplot(gs[1, :])
    else:
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(1, 2, hspace=0.4, wspace=0.35)
        ax_bar = fig.add_subplot(gs[0, 0])
        ax_cum = fig.add_subplot(gs[0, 1])
        ax_stack = None

    plot_event_effects_bar(
        per_event_impacts,
        event_dates=event_dates,
        event_labels=event_labels,
        windows=windows,
        include_total=include_total,
        date_col=date_col,
        impact_col=impact_col,
        truncate=truncate,
        truncate_method=truncate_method,
        truncate_threshold=truncate_threshold,
        truncate_consecutive_days=truncate_consecutive_days,
        title="Efeito por evento (modelo, acumulado)",
        ax=ax_bar,
    )

    plot_cumulative_impact_by_event(
        per_event_impacts,
        event_dates=event_dates,
        event_labels=event_labels,
        date_col=date_col,
        impact_cum_col=impact_cum_col,
        truncate=truncate,
        truncate_method=truncate_method,
        truncate_threshold=truncate_threshold,
        truncate_consecutive_days=truncate_consecutive_days,
        title="Impacto Acumulado por Evento (modelo)",
        ax=ax_cum,
    )

    if include_stacked and ax_stack is not None:
        plot_stacked_impact_by_period(
            per_event_impacts,
            event_dates=event_dates,
            event_labels=event_labels,
            date_col=date_col,
            impact_col=impact_col,
            freq=stacked_freq,
            truncate=truncate,
            truncate_method=truncate_method,
            truncate_threshold=truncate_threshold,
            truncate_consecutive_days=truncate_consecutive_days,
            title="Impacto por Período (stacked)",
            ax=ax_stack,
        )

    fig.subplots_adjust(top=0.92, bottom=0.07, left=0.06, right=0.98)
    return fig


def plot_multi_event_comparison(
    results: Dict[str, dict],
    metric: str = "cum_effect_post",
    window_days: Optional[int] = 30,
    title: str = "Comparativo de Eventos",
    figsize: Tuple[int, int] = (10, 6),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot comparison of multiple events side by side.
    
    Parameters
    ----------
    results : dict
        Dictionary mapping event labels to summary dicts
    metric : str
        Metric to compare (from summary dict)
    title : str
        Plot title
    figsize : tuple
        Figure size
    ax : Axes, optional
        Matplotlib axes
        
    Returns
    -------
    Axes
    """
    _apply_style()
    
    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(figsize=figsize)
    
    events = list(results.keys())
    values = []
    for e in events:
        summary = results[e]
        value = summary.get(metric, 0)
        if window_days and "summary_table" in summary:
            table = summary["summary_table"]
            if not table.empty and window_days in table["window_days"].values:
                row = table[table["window_days"] == window_days].iloc[0]
                value = row.get("cum_impact", value)
        values.append(value)
    
    colors = [
        COLORS["impact_negative"] if v < 0 else COLORS["impact_positive"]
        for v in values
    ]
    
    bars = ax.barh(events, values, color=colors, alpha=0.8, edgecolor="white")
    
    # Add value labels
    for bar, val in zip(bars, values):
        x_pos = bar.get_width()
        offset = 5 if val >= 0 else -5
        ha = "left" if val >= 0 else "right"
        ax.annotate(
            _format_value(val),
            xy=(x_pos, bar.get_y() + bar.get_height() / 2),
            xytext=(offset, 0),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            va="center",
            ha=ha,
        )
    
    ax.axvline(0, color=COLORS["text"], linewidth=1)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Impacto Acumulado", fontsize=10)
    ax.grid(True, alpha=0.3, axis="x")
    
    if created_ax:
        plt.tight_layout()
    return ax


def plot_shape_tradeoffs(
    shape_table: pd.DataFrame,
    x_metric: str = "bic",
    y_metric: str = "rmse_post",
    annotate_top: int = 5,
    title: str = "Trade-off entre Shapes",
    figsize: Tuple[int, int] = (10, 5),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot trade-offs across candidate single-event shapes."""
    _apply_style()

    if x_metric not in shape_table.columns or y_metric not in shape_table.columns:
        raise ValueError(f"shape_table must include '{x_metric}' and '{y_metric}'")
    if "shape" not in shape_table.columns:
        raise ValueError("shape_table must include 'shape' column")

    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(figsize=figsize)

    df_plot = shape_table.copy()
    colors = {
        "abrupt_decay": COLORS["impact_negative"],
        "temporary_change": COLORS["impact_positive"],
        "level_slope": COLORS["observed"],
    }

    for shape, group in df_plot.groupby("shape"):
        ax.scatter(
            group[x_metric],
            group[y_metric],
            s=60,
            alpha=0.85,
            label=shape,
            color=colors.get(shape, COLORS["text"]),
            edgecolor="white",
            linewidth=0.8,
        )

    if "rank" in df_plot.columns:
        top_df = df_plot.nsmallest(max(1, int(annotate_top)), "rank")
    else:
        top_df = df_plot.nsmallest(max(1, int(annotate_top)), [x_metric, y_metric])

    for _, row in top_df.iterrows():
        label = str(row["shape"])
        if row.get("shape") == "abrupt_decay" and np.isfinite(row.get("decay_halflife_days", np.nan)):
            label += f" ({int(row['decay_halflife_days'])}d)"
        if row.get("shape") == "temporary_change" and np.isfinite(row.get("temporary_window_days", np.nan)):
            label += f" ({int(row['temporary_window_days'])}d)"
        ax.annotate(
            label,
            xy=(row[x_metric], row[y_metric]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7),
        )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(x_metric.upper(), fontsize=10)
    ax.set_ylabel(y_metric.replace("_", " ").title(), fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", framealpha=0.9)

    if created_ax:
        plt.tight_layout()
    return ax


def plot_effect_shape(
    df: pd.DataFrame,
    event_date: str,
    date_col: str = "date",
    model_impact_col: str = "impact_model",
    observed_impact_col: str = "impact",
    pre_periods: int = 14,
    post_periods: int = 90,
    title: str = "Shape do Efeito (Modelo vs Observado)",
    figsize: Tuple[int, int] = (10, 5),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot estimated effect shape in event time."""
    _apply_style()

    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(figsize=figsize)

    event_ts = pd.Timestamp(event_date)
    df_plot = df.copy()
    df_plot["event_time"] = (pd.to_datetime(df_plot[date_col]) - event_ts).dt.days
    df_plot = df_plot[
        (df_plot["event_time"] >= -int(pre_periods))
        & (df_plot["event_time"] <= int(post_periods))
    ]

    if model_impact_col not in df_plot.columns:
        if observed_impact_col in df_plot.columns:
            model_impact_col = observed_impact_col
        else:
            raise ValueError(
                f"DataFrame must include '{model_impact_col}' or '{observed_impact_col}'."
            )

    ax.plot(
        df_plot["event_time"],
        df_plot[model_impact_col],
        color=COLORS["counterfactual"],
        linewidth=2.5,
        label="Shape estimado (modelo)",
    )

    if observed_impact_col in df_plot.columns and observed_impact_col != model_impact_col:
        ax.plot(
            df_plot["event_time"],
            df_plot[observed_impact_col],
            color=COLORS["observed"],
            linewidth=1.4,
            alpha=0.45,
            label="Impacto observado",
        )

    ax.axvline(0, color=COLORS["event_line"], linestyle="--", linewidth=1.4)
    ax.axhline(0, color=COLORS["text"], linewidth=1)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Dias desde o evento", fontsize=10)
    ax.set_ylabel("Impacto", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", framealpha=0.9)

    if created_ax:
        plt.tight_layout()
    return ax


def plot_placebo_distribution(
    placebo_effects: List[float],
    true_effect: float,
    title: str = "Teste Placebo: Distribuição de Efeitos",
    figsize: Tuple[int, int] = (10, 5),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot distribution of placebo effects vs true effect.
    
    Parameters
    ----------
    placebo_effects : list
        List of estimated effects from placebo tests
    true_effect : float
        True estimated effect
    title : str
        Plot title
    figsize : tuple
        Figure size
    ax : Axes, optional
        Matplotlib axes
        
    Returns
    -------
    Axes
    """
    _apply_style()
    
    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(figsize=figsize)
    
    # Histogram of placebo effects
    ax.hist(
        placebo_effects,
        bins=min(30, len(placebo_effects)),
        color=COLORS["grid"],
        edgecolor="white",
        alpha=0.8,
        label="Placebos",
    )
    
    # True effect line
    ax.axvline(
        true_effect,
        color=COLORS["impact_negative"] if true_effect < 0 else COLORS["impact_positive"],
        linewidth=3,
        label=f"Efeito Real: {_format_value(true_effect)}",
    )
    
    # Calculate p-value
    placebo_arr = np.array(placebo_effects)
    if true_effect < 0:
        p_value = np.mean(placebo_arr <= true_effect)
    else:
        p_value = np.mean(placebo_arr >= true_effect)
    
    ax.set_title(f"{title} (p-valor: {p_value:.3f})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Efeito Estimado", fontsize=10)
    ax.set_ylabel("Frequência", fontsize=10)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")
    
    if created_ax:
        plt.tight_layout()
    return ax
