"""100% causal Regime-Dual (Macro Trend + TS/CS Stretch Reversal) & funding signals."""

from __future__ import annotations

from dataclasses import dataclass
import math

from python.config import StrategyParams
from python.market_data import Candle, MarketSnapshot, aggregate_4h_candles


@dataclass(frozen=True)
class SymbolSignal:
    symbol: str
    side: int
    conviction: float
    raw_score: float
    regime_4h: float
    trend_1h: float
    fast_15m: float
    breakout_1h: float
    efficiency: float
    cs_zscore: float
    funding_hourly: float
    daily_vol: float
    atr_1h: float
    price: float
    reason: str
    regime_mode: str = ""


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _ema_series(values: list[float], span: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (span + 1.0)
    out = [values[0]]
    for x in values[1:]:
        out.append(alpha * x + (1.0 - alpha) * out[-1])
    return out


def _atr(candles: list[Candle], period: int = 14) -> float:
    if len(candles) < 2:
        return 0.0
    trs = [max(b.high - b.low, abs(b.high - a.close), abs(b.low - a.close)) for a, b in zip(candles[:-1], candles[1:])]
    win = trs[-period:]
    return sum(win) / len(win) if win else 0.0


def _efficiency_ratio(closes: list[float], lookback: int) -> float:
    if len(closes) <= lookback:
        return 0.0
    net = abs(closes[-1] - closes[-1 - lookback])
    path = sum(abs(closes[i] - closes[i - 1]) for i in range(len(closes) - lookback, len(closes)))
    return _clamp(net / path, 0.0, 1.0) if path > 1e-12 else 0.0


def _realized_daily_vol(closes_1h: list[float]) -> float:
    rets = [math.log(closes_1h[i] / closes_1h[i - 1]) for i in range(1, len(closes_1h)) if closes_1h[i] > 0.0 and closes_1h[i - 1] > 0.0]
    if len(rets) < 8:
        return 0.04

    def _std(xs: list[float]) -> float:
        m = sum(xs) / len(xs)
        return math.sqrt(max(0.0, sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)))

    s_vol = _std(rets[-48:]) * math.sqrt(24.0)
    l_vol = _std(rets[-96:]) * math.sqrt(24.0) if len(rets) >= 60 else s_vol
    return _clamp(0.80 * s_vol + 0.20 * l_vol, 0.015, 0.25)


def _donchian_score(ref_px: float, prior: list[Candle], atr_val: float) -> float:
    if not prior or atr_val <= 0.0:
        return 0.0
    hh, ll = max(c.high for c in prior), min(c.low for c in prior)
    return _clamp((ref_px - 0.5 * (hh + ll)) / max(0.5 * (hh - ll), atr_val), -1.25, 1.25) / 1.25


def _compute_15m_z(candles_15m: list[Candle]) -> float:
    if len(candles_15m) < 16:
        return 0.0
    cl = [c.close for c in candles_15m[-24:]]
    a15 = max(sum(abs(cl[i] - cl[i - 1]) for i in range(1, len(cl))) / max(1, len(cl) - 1), cl[-1] * 0.0005)
    return (cl[-1] - _ema_series(cl, 12)[-1]) / a15


def _zscore_map(values: dict[str, float], min_std: float) -> dict[str, float]:
    if len(values) < 2:
        return {k: 0.0 for k in values}
    vs = list(values.values())
    mean = sum(vs) / len(vs)
    std = max(math.sqrt(sum((v - mean) ** 2 for v in vs) / len(vs)), min_std)
    return {k: (v - mean) / std for k, v in values.items()}


def _funding_adj(side: int, funding: float, daily_vol: float, p: StrategyParams) -> tuple[bool, float]:
    """Return (blocked, score_multiplier) for vol-normalized funding carry filter."""
    adv_f = side * funding
    daily_f_ratio = (24.0 * adv_f) / max(daily_vol, 0.015)
    if adv_f > p.funding_penalty_start_hourly and daily_f_ratio > p.funding_max_vol_share:
        return True, 0.0
    if adv_f > p.funding_penalty_start_hourly:
        return False, max(0.40, 1.0 - 0.60 * (daily_f_ratio / max(p.funding_max_vol_share, 1e-6)))
    if adv_f < 0.0:
        return False, min(1.08, 1.0 + abs(adv_f) * 500.0)
    return False, 1.0


def generate_signals(
    snapshot: MarketSnapshot,
    params: StrategyParams,
    current_sides: dict[str, int] | None = None,
    current_modes: dict[str, str] | None = None,
) -> dict[str, SymbolSignal]:
    """Generate strictly causal Regime-Dual directional signals across all 7 perpetuals."""
    held = current_sides or {}
    modes = current_modes or {}
    feats: dict[str, dict[str, float]] = {}
    cs_inputs: dict[str, float] = {}
    z24_inputs: dict[str, float] = {}

    for sym, ctx in snapshot.contexts.items():
        c1h = [c for c in snapshot.candles_1h.get(sym, []) if c.close_ms <= snapshot.as_of_ms]
        c15 = [c for c in snapshot.candles_15m.get(sym, []) if c.close_ms <= snapshot.as_of_ms]
        live_px = ctx.mark_price
        if len(c1h) < max(params.macro_ema_slow_hours + 2, 32) or live_px <= 0.0:
            continue

        bars_win = c1h[-120:]
        closes = [c.close for c in bars_win]
        ref_px = closes[-1]
        daily_vol = _realized_daily_vol(closes)
        atr_1h = max(_atr(bars_win, 14), ref_px * 0.0015)
        stop_atr = max(atr_1h, 0.85 * ref_px * (daily_vol / math.sqrt(24.0)), ref_px * 0.0020)

        ef = _ema_series(closes, params.macro_ema_fast_hours)[-1]
        es = _ema_series(closes, params.macro_ema_slow_hours)[-1]
        e_mr = _ema_series(closes, params.mr_ema_hours)[-1]
        macro_z = (ef - es) / atr_1h
        z_e24 = (ref_px - e_mr) / (ref_px * daily_vol * 0.65)

        bars_4h = aggregate_4h_candles(bars_win)
        if len(bars_4h) >= 12:
            c4 = [b.close for b in bars_4h]
            a4 = max(_atr(bars_4h, 6), ref_px * 0.004)
            regime_4h = math.tanh(0.45 * macro_z + 0.45 * (_ema_series(c4, 4)[-1] - _ema_series(c4, 15)[-1]) / a4)
        else:
            regime_4h = math.tanh(0.60 * macro_z)

        e6, e20 = _ema_series(closes, 6)[-1], _ema_series(closes, 20)[-1]
        r24_z = (ref_px - closes[-25]) / (math.sqrt(24.0) * atr_1h)
        trend_1h = math.tanh(0.50 * (e6 - e20) / atr_1h + 0.35 * r24_z)
        breakout_1h = _donchian_score(ref_px, bars_win[-17:-1], atr_1h)
        z_15 = _compute_15m_z(c15)
        efficiency = _efficiency_ratio(closes, min(params.efficiency_lookback_hours, len(closes) - 1))
        er_short = _efficiency_ratio(closes, min(params.mr_short_er_hours, len(closes) - 1))
        cs_lb = min(72, len(closes) - 1)
        cs_inputs[sym] = ((ref_px / closes[-1 - cs_lb]) - 1.0) / max(daily_vol, 0.015)
        z24_inputs[sym] = z_e24

        feats[sym] = {
            "price": live_px, "atr_1h": stop_atr, "daily_vol": daily_vol, "macro_z": macro_z,
            "z_e24": z_e24, "regime_4h": regime_4h, "trend_1h": trend_1h, "breakout_1h": breakout_1h,
            "fast_15m": math.tanh(0.45 * z_15), "z_15": z_15, "efficiency": efficiency,
            "er_short": er_short, "funding": ctx.funding_hourly,
        }

    cs_scores = _zscore_map(cs_inputs, 0.35)
    cs_z24 = _zscore_map(z24_inputs, 0.45)

    out: dict[str, SymbolSignal] = {}
    for sym, f in feats.items():
        cs_z, cz24 = cs_scores.get(sym, 0.0), cs_z24.get(sym, 0.0)
        cs_tanh = math.tanh(0.65 * cs_z)
        macro_z, z_e24, eff, er_s = f["macro_z"], f["z_e24"], f["efficiency"], f["er_short"]
        held_side = held.get(sym, 0)
        held_mode = modes.get(sym) or ("trend" if eff >= params.er_mr_max else "mr")
        raw_score = 0.50 * f["regime_4h"] + 0.22 * f["trend_1h"] + 0.14 * f["breakout_1h"] + 0.14 * cs_tanh

        side, conv, reason, rmode = 0, 0.0, "regime_neutral", ""
        if held_side != 0:
            adv_f = held_side * f["funding"]
            daily_f_ratio = (24.0 * adv_f) / max(f["daily_vol"], 0.015)
            if adv_f > params.funding_penalty_start_hourly and daily_f_ratio > params.funding_max_vol_share * 1.6:
                reason = "funding_exit"
            elif held_mode == "trend":
                if held_side * macro_z < params.macro_exit_z:
                    reason = "macro_reversed"
                else:
                    side, rmode, reason = held_side, "trend", "held_trend"
                    conv = math.tanh(0.45 * max(0.15, min(2.0, abs(macro_z)) * 0.45 + eff + 0.25 * held_side * cs_z))
            else:
                anchor = cz24 if held_mode == "mr_cs" else z_e24
                if held_side * anchor >= params.mr_exit_z:
                    reason = "mr_cs_reverted" if held_mode == "mr_cs" else "mr_reverted"
                elif eff > params.mr_abort_er or (er_s > params.mr_short_er_max and held_side * f["trend_1h"] < -0.40):
                    reason = "mr_breakout_abort"
                else:
                    side, rmode = held_side, ("mr_cs" if held_mode == "mr_cs" else "mr")
                    reason = "held_mr_cs" if rmode == "mr_cs" else "held_mr"
                    conv = math.tanh(0.45 * max(0.25, abs(anchor) * 0.65))
        elif eff >= params.er_trend_min and abs(macro_z) >= params.macro_entry_z:
            cand = 1 if macro_z > 0.0 else -1
            f_blk, f_mult = _funding_adj(cand, f["funding"], f["daily_vol"], params)
            if cand * f["regime_4h"] < params.min_regime_4h_entry:
                reason = "4h_disagree"
            elif cand * z_e24 >= params.trend_max_chase_z:
                reason = "anti_chase"
            elif cand * f["z_15"] < -params.fast_veto_z:
                reason = "15m_reversal_veto"
            elif f_blk:
                reason = "funding_blocked"
            else:
                side, rmode, reason = cand, "trend", "qualified_trend"
                conv = math.tanh(0.45 * max(0.15, (min(2.0, abs(macro_z)) * 0.45 + eff + 0.20 * cand * cs_z) * f_mult))
        elif eff <= params.er_mr_max and abs(z_e24) >= params.mr_entry_z:
            cand = -1 if z_e24 > 0.0 else 1
            f_blk, f_mult = _funding_adj(cand, f["funding"], f["daily_vol"], params)
            if abs(z_e24) > params.mr_max_z:
                reason = "mr_waterfall_cap"
            elif er_s > params.mr_short_er_max and cand * f["trend_1h"] < -0.40:
                reason = "mr_short_breakout_veto"
            elif cand * macro_z < -params.mr_max_against_macro:
                reason = "mr_against_macro"
            elif f_blk:
                reason = "funding_blocked"
            else:
                side, rmode, reason = cand, "mr", "qualified_mr"
                conv = math.tanh(0.45 * max(0.20, abs(z_e24) * 0.70 * f_mult))
        elif eff <= params.er_mr_max and abs(cz24) >= params.mr_cs_entry_z and abs(z_e24) <= params.mr_max_z:
            cand = -1 if cz24 > 0.0 else 1
            f_blk, f_mult = _funding_adj(cand, f["funding"], f["daily_vol"], params)
            if er_s > max(0.35, params.mr_short_er_max - 0.08) and cand * f["trend_1h"] < -0.40:
                reason = "mr_cs_breakout_veto"
            elif (-cand * z_e24) < params.mr_cs_min_ts_z:
                reason = "mr_cs_not_stretched"
            elif cand * macro_z < -params.mr_cs_max_against_macro:
                reason = "mr_cs_against_macro"
            elif f_blk:
                reason = "funding_blocked"
            else:
                side, rmode, reason = cand, "mr_cs", "qualified_mr_cs"
                conv = math.tanh(0.45 * max(0.20, abs(cz24) * 0.60 * f_mult))

        out[sym] = SymbolSignal(
            sym, side, conv, raw_score, f["regime_4h"], f["trend_1h"], f["fast_15m"], f["breakout_1h"],
            eff, cs_tanh, f["funding"], f["daily_vol"], f["atr_1h"], f["price"], reason, rmode,
        )
    return out
