"""Rest-activity features from hourly movement (MIMS units)."""
from __future__ import annotations

import numpy as np
import pandas as pd

MOVEMENT = ["log_total", "log_m10", "log_l5", "relative_amplitude", "stability", "fragmentation", "log_peak_hour",
            "day_to_day_cv", "sleep_hours", "evening_share", "m10_midpoint"]


def circular_window(profile: np.ndarray, width: int, largest: bool) -> tuple[float, float]:
    """Mean and midpoint (clock hour) of the most or least active `width` hours, wrapping past midnight."""
    sums = np.convolve(np.r_[profile, profile[: width - 1]], np.ones(width), "valid")
    k = int(np.argmax(sums) if largest else np.argmin(sums))
    return float(sums[k] / width), (k + width / 2) % 24


def interdaily_stability(x: np.ndarray) -> float:
    """Share of hourly variance explained by the average day (0 = no routine, 1 = identical days)."""
    grand = np.nanmean(x)
    total = np.nanmean((x - grand) ** 2)
    # Weight each hour by how often it was observed; otherwise sparse hours can push the ratio above 1.
    average_day = np.where(np.isnan(x), np.nan, np.nanmean(x, axis=0))
    return float(np.nanmean((average_day - grand) ** 2) / total) if total > 0 else np.nan


def intradaily_variability(x: np.ndarray) -> float:
    """Hour-to-hour swings relative to overall variance; higher means a more fragmented day."""
    flat = x.ravel()
    total = np.nanmean((flat - np.nanmean(flat)) ** 2)
    return float(np.nanmean(np.diff(flat) ** 2) / total) if total > 0 else np.nan


def one_person(x: np.ndarray, asleep: np.ndarray) -> dict:
    """`x`: days x 24 matrix of MIMS per hour (NaN = not worn)."""
    profile = np.nanmean(x, axis=0)
    m10, mid = circular_window(profile, 10, True)
    l5, _ = circular_window(profile, 5, False)
    days = np.nanmean(x, axis=1)
    return {
        "log_total": np.log(profile.sum()), "log_m10": np.log(m10), "log_l5": np.log(l5 + 1.0),
        "relative_amplitude": (m10 - l5) / (m10 + l5), "stability": interdaily_stability(x),
        "fragmentation": intradaily_variability(x),
        "log_peak_hour": np.log(np.nanmean(np.nanmax(x, axis=1))),
        "day_to_day_cv": float(np.std(days) / np.mean(days)),
        "sleep_hours": float(np.nansum(np.nanmean(asleep, axis=0)) / 60),
        "evening_share": float(profile[18:24].sum() / profile.sum()), "m10_midpoint": mid,
    }


def participant_features(h: pd.DataFrame, min_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    worn = h[h.wear >= 45]  # an hour counts if it was worn for at least three quarters of it
    rows, profiles = {}, {}
    for seqn, g in worn.groupby("SEQN"):
        days = np.sort(g.day.unique())
        x, asleep = np.full((len(days), 24), np.nan), np.full((len(days), 24), np.nan)
        r = np.searchsorted(days, g.day.to_numpy())
        x[r, g.hour.to_numpy()] = g.mims.to_numpy()
        asleep[r, g.hour.to_numpy()] = g.asleep.to_numpy()
        # Need enough days, and every clock hour seen at least once, or the profile has holes.
        if len(days) < min_days or np.isnan(x).all(axis=0).any() or np.nansum(x) <= 0:
            continue
        rows[seqn] = {**one_person(x, asleep), "valid_days": len(days)}
        profiles[seqn] = np.nanmean(x, axis=0)
    return (pd.DataFrame.from_dict(rows, orient="index").rename_axis("SEQN"),
            pd.DataFrame.from_dict(profiles, orient="index").rename_axis("SEQN"))
