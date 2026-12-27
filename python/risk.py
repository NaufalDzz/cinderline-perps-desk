"""MPPM(gamma=10) Risk, Unified Ranking, Smooth UTC-Day Shield, ATR Stop & Liq Guard."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any

from python.config import StrategyParams
from python.signals import SymbolSignal


@dataclass(frozen=True)
class PositionSnapshot:
    symbol: str
    qty: float
    qty_text: str
    avg_cost: float
    mark_price: float
    liquidation_price: float | None = None


@dataclass
class PositionTracker:
    side: int; entry_price: float; entry_atr: float; peak_fav_price: float; stop_price: float

    def to_dict(self) -> dict[str, Any]:
        return {"side": self.side, "entry_price": self.entry_price, "entry_atr": self.entry_atr, "peak_fav_price": self.peak_fav_price, "stop_price": self.stop_price}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PositionTracker:
        return cls(int(d["side"]), float(d["entry_price"]), float(d["entry_atr"]), float(d["peak_fav_price"]), float(d["stop_price"]))


@dataclass
class RiskState:
    utc_day: str = ""
    day_start_equity: float = 0.0
    day_peak_equity: float = 0.0
    day_min_scale: float = 1.0
    daily_locked: bool = False
    daily_lock_reason: str = ""
    day_base_weights: dict[str, float] = field(default_factory=dict)
    position_modes: dict[str, str] = field(default_factory=dict)
    trackers: dict[str, PositionTracker] = field(default_factory=dict)
    cooldown_until_ms: dict[str, int] = field(default_factory=dict)
    cooldown_side: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "utc_day": self.utc_day, "day_start_equity": self.day_start_equity, "day_peak_equity": self.day_peak_equity,
            "day_min_scale": self.day_min_scale, "daily_locked": self.daily_locked, "daily_lock_reason": self.daily_lock_reason,
            "day_base_weights": dict(self.day_base_weights), "position_modes": dict(self.position_modes),
            "trackers": {k: v.to_dict() for k, v in self.trackers.items()},
            "cooldown_until_ms": dict(self.cooldown_until_ms), "cooldown_side": dict(self.cooldown_side),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RiskState:
        return cls(
            str(d.get("utc_day") or ""), float(d.get("day_start_equity") or 0.0), float(d.get("day_peak_equity") or 0.0),
            float(d.get("day_min_scale") if d.get("day_min_scale") is not None else 1.0),
            bool(d.get("daily_locked") or False), str(d.get("daily_lock_reason") or ""),
            {k: float(v) for k, v in (d.get("day_base_weights") or {}).items()},
            {k: str(v) for k, v in (d.get("position_modes") or {}).items()},
            {k: PositionTracker.from_dict(v) for k, v in (d.get("trackers") or {}).items()},
            {k: int(v) for k, v in (d.get("cooldown_until_ms") or {}).items()},
            {k: int(v) for k, v in (d.get("cooldown_side") or {}).items()},
        )


@dataclass(frozen=True)
class RiskDecision:
    target_weights: dict[str, float]
    risk_scale: float
    day_return: float
    day_peak_return: float
    daily_locked: bool
    daily_lock_reason: str
    emergency_symbols: set[str]
    notes: list[str]


def _utc_day_str(now_ms: int) -> str:
    return datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _check_liquidation_danger(pos: PositionSnapshot, buffer_frac: float) -> bool:
    liq, mark = pos.liquidation_price, pos.mark_price
    if liq is None or not math.isfinite(liq) or liq <= 0.0 or mark <= 0.0 or abs(pos.qty) <= 0.0:
        return False
    return (((mark - liq) / mark) if pos.qty > 0.0 else ((liq - mark) / mark)) <= buffer_frac


def _update_atr_stop(mark: float, atr: float, tr: PositionTracker, p: StrategyParams) -> bool:
    eff = max(0.5 * tr.entry_atr + 0.5 * atr, mark * 0.004)
    if tr.side > 0:
        tr.peak_fav_price = max(tr.peak_fav_price, mark)
        tm = p.atr_tight_trail_mult if ((tr.peak_fav_price - tr.entry_price) / eff) >= p.atr_tighten_profit_mult else p.atr_trail_stop_mult
        tr.stop_price = max(tr.stop_price, tr.entry_price - p.atr_initial_stop_mult * eff, tr.peak_fav_price - tm * eff)
        return mark <= tr.stop_price
    tr.peak_fav_price = min(tr.peak_fav_price, mark)
    tm = p.atr_tight_trail_mult if ((tr.entry_price - tr.peak_fav_price) / eff) >= p.atr_tighten_profit_mult else p.atr_trail_stop_mult
    tr.stop_price = min(tr.stop_price, tr.entry_price + p.atr_initial_stop_mult * eff, tr.peak_fav_price + tm * eff)
    return mark >= tr.stop_price


def _evaluate_daily_shield(day_ret: float, peak_ret: float, st: RiskState, p: StrategyParams) -> None:
    """Smooth parameterized UTC-day loss taper & wide profit-lock ratchet (zero magic constants)."""
    if st.daily_locked:
        return
    if day_ret <= p.daily_hard_loss_limit:
        st.daily_locked, st.daily_lock_reason = True, "daily_hard_loss"
        return
    if peak_ret >= p.profit_lock_t2_peak:
        if day_ret <= peak_ret - p.profit_lock_t2_trail:
            st.daily_locked, st.daily_lock_reason = True, "profit_lock_t2"
            return
        st.day_min_scale = min(st.day_min_scale, p.profit_lock_t2_scale)
    elif peak_ret >= p.profit_lock_t1_peak:
        if day_ret <= peak_ret - p.profit_lock_t1_trail:
            st.daily_locked, st.daily_lock_reason = True, "profit_lock_t1"
            return
        st.day_min_scale = min(st.day_min_scale, p.profit_lock_t1_scale)
    if day_ret < p.daily_soft_loss_start:
        span = max(p.daily_soft_loss_start - p.daily_soft_loss_end, 1e-6)
        frac = min(1.0, (p.daily_soft_loss_start - day_ret) / span)
        tapered = 1.0 - (1.0 - p.daily_soft_loss_scale) * frac
        st.day_min_scale = min(st.day_min_scale, tapered)


def _trip_stop(sym: str, p_side: int, now_ms: int, st: RiskState, p: StrategyParams, stopped: set[str], emerg: set[str]) -> None:
    stopped.add(sym); emerg.add(sym)
    st.cooldown_until_ms[sym] = now_ms + p.stop_cooldown_sec * 1000
    st.cooldown_side[sym] = p_side
    st.trackers.pop(sym, None); st.day_base_weights.pop(sym, None); st.position_modes.pop(sym, None)


def evaluate_risk_and_targets(
    now_ms: int,
    equity: float,
    positions: dict[str, PositionSnapshot],
    signals: dict[str, SymbolSignal],
    state: RiskState,
    params: StrategyParams,
    allow_new_entries: bool = True,
) -> RiskDecision:
    """Compute MPPM-safe targets via unified ranking, smooth UTC-day shield, ATR stops & liq guard."""
    notes: list[str] = []
    emerg: set[str] = set()
    all_syms = sorted(set(positions.keys()) | set(signals.keys()))

    today = _utc_day_str(now_ms)
    if state.utc_day != today or state.day_start_equity <= 0.0:
        state.utc_day, state.day_start_equity, state.day_peak_equity = today, equity, equity
        state.day_min_scale, state.daily_locked, state.daily_lock_reason = 1.0, False, ""
        state.day_base_weights.clear()
        notes.append(f"utc_reset:{today}")

    state.day_peak_equity = max(state.day_peak_equity, equity)
    day_ret = (equity - state.day_start_equity) / state.day_start_equity
    peak_ret = (state.day_peak_equity - state.day_start_equity) / state.day_start_equity
    _evaluate_daily_shield(day_ret, peak_ret, state, params)

    risk_scale = 0.0 if state.daily_locked else state.day_min_scale
    if state.daily_locked:
        emerg.update(sym for sym, pos in positions.items() if abs(pos.qty) > 0.0)
        state.trackers.clear(); state.day_base_weights.clear(); state.position_modes.clear()
        return RiskDecision({s: 0.0 for s in all_syms}, 0.0, day_ret, peak_ret, True, state.daily_lock_reason, emerg, notes)

    stopped: set[str] = set()
    cur_weights: dict[str, float] = {}
    for sym in all_syms:
        pos = positions.get(sym)
        if pos is None or abs(pos.qty) <= 0.0:
            state.trackers.pop(sym, None); state.day_base_weights.pop(sym, None); state.position_modes.pop(sym, None)
            cur_weights[sym] = 0.0
            continue
        p_side = 1 if pos.qty > 0.0 else -1
        mark = pos.mark_price if pos.mark_price > 0.0 else (signals[sym].price if sym in signals else pos.avg_cost)
        cur_w = (pos.qty * mark / equity) if equity > 0.0 else 0.0
        cur_weights[sym] = cur_w
        if sym not in state.day_base_weights:
            state.day_base_weights[sym] = abs(cur_w) / max(risk_scale, 0.1)

        if _check_liquidation_danger(pos, params.liquidation_buffer_frac):
            _trip_stop(sym, p_side, now_ms, state, params, stopped, emerg)
            continue
        sig = signals.get(sym)
        atr = sig.atr_1h if (sig is not None and sig.atr_1h > 0.0) else max(mark * 0.015, 1e-8)
        tr = state.trackers.get(sym)
        if tr is None or tr.side != p_side:
            entry = pos.avg_cost if pos.avg_cost > 0.0 else mark
            tr = PositionTracker(p_side, entry, atr, mark, entry - p_side * params.atr_initial_stop_mult * atr)
            state.trackers[sym] = tr
        if _update_atr_stop(mark, atr, tr, params):
            _trip_stop(sym, p_side, now_ms, state, params, stopped, emerg)

    targets: dict[str, float] = {s: 0.0 for s in all_syms}
    sym_cap = params.max_symbol_weight * risk_scale
    gross_cap = params.max_gross_leverage * risk_scale
    net_cap = params.max_net_leverage * risk_scale

    # Unified candidate ranking: held positions genuinely compete against new signals via +incumbency_rank_bonus
    ranked: list[tuple[float, float, bool, SymbolSignal]] = []
    for sym, sig in signals.items():
        if sig.side == 0 or sym in stopped:
            continue
        is_held = cur_weights.get(sym, 0.0) * sig.side > 0.0
        if not is_held:
            if not allow_new_entries:
                continue
            if now_ms < state.cooldown_until_ms.get(sym, 0) and state.cooldown_side.get(sym, 0) == sig.side:
                continue
        score = sig.conviction + (params.incumbency_rank_bonus if is_held else 0.0)
        ranked.append((score, abs(sig.raw_score), is_held, sig))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

    selected = ranked[: params.max_positions]
    # Allocate held winners first so new legs accurately see existing net/gross exposure
    for _, _, is_held, sig in selected:
        if not is_held:
            continue
        cw = abs(cur_weights[sig.symbol])
        tgt_mag = min(cw, state.day_base_weights.get(sig.symbol, cw) * risk_scale, sym_cap)
        targets[sig.symbol] = sig.side * tgt_mag
        if sig.regime_mode:
            state.position_modes[sig.symbol] = sig.regime_mode
        if tgt_mag < cw - 1e-6:
            emerg.add(sig.symbol)

    for _, _, is_held, sig in selected:
        if is_held:
            continue
        cur_net, cur_gross = sum(targets.values()), sum(abs(v) for v in targets.values())
        corr_div = 1.05 if (sig.side * cur_net < -0.05) else math.sqrt(params.max_positions * 1.45)
        leg_w = min(sym_cap, (params.target_daily_vol * risk_scale) / (max(sig.daily_vol, 0.015) * corr_div), max(0.0, gross_cap - cur_gross))
        if sig.side * cur_net > 0.0:
            leg_w = min(leg_w, max(0.0, net_cap - abs(cur_net)))
        if leg_w >= 0.04:
            targets[sig.symbol] = sig.side * leg_w
            if sig.regime_mode:
                state.position_modes[sig.symbol] = sig.regime_mode

    gross = sum(abs(v) for v in targets.values())
    if gross > gross_cap and gross > 0.0:
        for sym in targets:
            targets[sym] *= gross_cap / gross
            if abs(targets[sym]) < abs(cur_weights.get(sym, 0.0)) - 1e-6:
                emerg.add(sym)
    net = sum(targets.values())
    if abs(net) > net_cap and abs(net) > 0.0:
        for sym in targets:
            if targets[sym] * net > 0.0:
                targets[sym] *= net_cap / abs(net)
                if abs(targets[sym]) < abs(cur_weights.get(sym, 0.0)) - 1e-6:
                    emerg.add(sym)

    return RiskDecision(targets, risk_scale, day_ret, peak_ret, False, "", emerg, notes)
