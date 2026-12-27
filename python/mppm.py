"""Exact MPPM(gamma=10), MPPM(gamma=3), and drawdown scoring matching RULES.txt."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Sequence

MPPM_FLOOR = -100.0
PERIODS_PER_YEAR = 365.0


@dataclass(frozen=True)
class PerformanceSummary:
    mppm_gamma10: float
    mppm_gamma3: float
    max_drawdown: float
    raw_profit_usd: float
    total_return_pct: float
    daily_returns: list[float]
    split_days: list[str]
    liquidated: bool
    fills: int


def compute_mppm(
    daily_returns: Sequence[float],
    gamma: float = 10.0,
    rf_returns: Sequence[float] | None = None,
    periods_per_year: float = PERIODS_PER_YEAR,
    liquidated: bool = False,
    ruin: bool = False,
) -> float:
    """Compute annualized Goetzmann-Ingersoll-Spiegel-Welch MPPM(gamma).

    MPPM(gamma) = (365 / (1 - gamma)) * ln((1 / T) * sum_{t=1..T} ((1 + r_t) / (1 + rf_t))^(1 - gamma))
    Liquidations, ruin splits (1 + r_t <= 0), or figures below -100 score at -100.
    """
    if liquidated or ruin:
        return MPPM_FLOOR
    if not daily_returns:
        return 0.0
    if rf_returns is not None and len(rf_returns) != len(daily_returns):
        raise ValueError("rf_returns must have the same length as daily_returns")

    power = 1.0 - gamma
    if abs(power) < 1e-12:
        raise ValueError("gamma must not equal 1.0")

    terms: list[float] = []
    for idx, ret in enumerate(daily_returns):
        rf = rf_returns[idx] if rf_returns is not None else 0.0
        if not (math.isfinite(ret) and math.isfinite(rf)):
            return MPPM_FLOOR
        if 1.0 + ret <= 0.0 or 1.0 + rf <= 0.0:
            return MPPM_FLOOR
        ratio = (1.0 + ret) / (1.0 + rf)
        # Guard against float overflow on catastrophic splits.
        log_term = power * math.log(ratio)
        if log_term > 700.0:
            return MPPM_FLOOR
        terms.append(math.exp(log_term))

    mean_g = sum(terms) / len(terms)
    if mean_g <= 0.0 or not math.isfinite(mean_g):
        return MPPM_FLOOR
    score = (periods_per_year / power) * math.log(mean_g)
    if not math.isfinite(score) or score < MPPM_FLOOR:
        return MPPM_FLOOR
    return score


def compute_max_drawdown(equities: Sequence[float], liquidated: bool = False) -> float:
    """Compute peak-to-trough max drawdown in [0, 1]; liquidation/ruin returns 1.0."""
    if liquidated:
        return 1.0
    if not equities:
        return 0.0
    peak = equities[0]
    if not math.isfinite(peak) or peak <= 0.0:
        return 1.0
    max_dd = 0.0
    for eq in equities:
        if not math.isfinite(eq) or eq <= 0.0:
            return 1.0
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak
        if dd > max_dd:
            max_dd = dd
    return min(1.0, max(0.0, max_dd))


def compute_utc_daily_splits(
    timestamps_ms: Sequence[int],
    equities: Sequence[float],
) -> tuple[list[str], list[float], bool]:
    """Compute UTC calendar-day split returns matching predicted.gg window accounting.

    Each UTC day's return uses the prior day's closing equity as its opening equity
    (and the first observation's equity for the very first split).
    """
    if len(timestamps_ms) != len(equities):
        raise ValueError("timestamps_ms and equities must have equal length")
    if not timestamps_ms:
        return [], [], False

    day_close: dict[str, float] = {}
    ordered_days: list[str] = []
    ruin = False
    for ts_ms, eq in zip(timestamps_ms, equities):
        if not math.isfinite(eq) or eq <= 0.0:
            ruin = True
        day = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        if day not in day_close:
            ordered_days.append(day)
        day_close[day] = eq

    prev_close = equities[0]
    daily_returns: list[float] = []
    for day in ordered_days:
        close_eq = day_close[day]
        if prev_close <= 0.0 or close_eq <= 0.0 or not math.isfinite(close_eq):
            ruin = True
            daily_returns.append(-1.0)
        else:
            daily_returns.append((close_eq / prev_close) - 1.0)
        prev_close = close_eq
    return ordered_days, daily_returns, ruin


def evaluate_equity_series(
    timestamps_ms: Sequence[int],
    equities: Sequence[float],
    liquidated: bool = False,
    fills: int = 0,
    rf_returns: Sequence[float] | None = None,
) -> PerformanceSummary:
    """Evaluate full competition metrics over an equity time series."""
    if not equities:
        return PerformanceSummary(0.0, 0.0, 0.0, 0.0, 0.0, [], [], liquidated, fills)
    split_days, daily_returns, ruin = compute_utc_daily_splits(timestamps_ms, equities)
    is_ruined = liquidated or ruin
    m10 = compute_mppm(daily_returns, gamma=10.0, rf_returns=rf_returns, liquidated=liquidated, ruin=ruin)
    m3 = compute_mppm(daily_returns, gamma=3.0, rf_returns=rf_returns, liquidated=liquidated, ruin=ruin)
    max_dd = compute_max_drawdown(equities, liquidated=is_ruined)
    start_eq = equities[0]
    end_eq = equities[-1]
    raw_profit = end_eq - start_eq
    total_ret_pct = ((end_eq / start_eq) - 1.0) * 100.0 if start_eq > 0.0 else -100.0
    return PerformanceSummary(
        mppm_gamma10=m10,
        mppm_gamma3=m3,
        max_drawdown=max_dd,
        raw_profit_usd=raw_profit,
        total_return_pct=total_ret_pct,
        daily_returns=daily_returns,
        split_days=split_days,
        liquidated=is_ruined,
        fills=fills,
    )
