"""Strict next-bar-open causal walk-forward backtester & 12-regime stress evaluator."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from python.config import DEFAULT_SYMBOLS, INSTRUMENT_SPECS, StrategyParams
from python.execution import PlannedOrder, plan_orders
from python.market_data import AssetContext, Candle, MarketSnapshot, parse_candle_row
from python.mppm import PerformanceSummary, evaluate_equity_series
from python.regimes import build_all_regimes
from python.risk import PositionSnapshot, PositionTracker, RiskState, evaluate_risk_and_targets
from python.signals import SymbolSignal, generate_signals

MAINT_MARGIN_RATE = 0.10


@dataclass
class SimPos:
    qty: float = 0.0
    avg_cost: float = 0.0


def _approx_liq(pos: SimPos, equity: float, gross_ntl: float) -> float | None:
    if abs(pos.qty) <= 1e-12 or pos.avg_cost <= 0.0:
        return None
    move = max(0.0, equity - MAINT_MARGIN_RATE * gross_ntl) / abs(pos.qty)
    return max(0.0, pos.avg_cost - move) if pos.qty > 0.0 else pos.avg_cost + move


def simulate_series(
    candles_exec: dict[str, list[Candle]],
    candles_1h_ref: dict[str, list[Candle]],
    funding_by_sym: dict[str, list[float]] | None,
    params: StrategyParams,
    fee_bps_per_side: float = 6.0,
    start_idx: int = 64,
    end_idx: int | None = None,
    initial_equity: float = 100_000.0,
    is_15m_exec: bool = False,
) -> PerformanceSummary:
    """Strictly causal simulator: bar t signals fill at bar t+1 open + immediate ATR arming."""
    symbols = [s for s in DEFAULT_SYMBOLS if s in candles_exec and candles_exec[s]]
    n_bars = min(len(candles_exec[s]) for s in symbols)
    stop_idx = n_bars if end_idx is None else min(n_bars, end_idx)
    if start_idx >= stop_idx:
        return evaluate_equity_series([], [], False, 0)

    fee_rate = fee_bps_per_side / 10_000.0
    cash = initial_equity
    positions: dict[str, SimPos] = {s: SimPos() for s in symbols}
    risk_state = RiskState()
    seq, fills, liquidated = 1, 0, False
    ts_list: list[int] = []
    eq_list: list[float] = []
    h1_ptrs = {s: 0 for s in symbols}
    last_funding_hour, last_sig_h1 = -1, -1
    cached_sigs: dict[str, SymbolSignal] = {}
    pending_orders: list[tuple[PlannedOrder, float, str]] = []  # (order, entry_atr_hint, mode_hint)

    for idx in range(start_idx, stop_idx):
        as_of_ms = candles_exec[symbols[0]][idx].close_ms
        cur_bars = {s: candles_exec[s][idx] for s in symbols}

        # 1. Execute orders queued at prior bar close strictly at current bar OPEN + fee/slippage
        for order, atr_hint, mode_hint in pending_orders:
            s = order.symbol
            px = cur_bars[s].open
            q_mag = float(order.qty)
            dq = q_mag if order.side == "buy" else -q_mag
            p = positions[s]
            nq = p.qty + dq
            cash -= q_mag * px * fee_rate
            if abs(p.qty) <= 1e-12:
                positions[s] = SimPos(nq, px)
                p_side = 1 if nq > 0.0 else -1
                atr_val = atr_hint if atr_hint > 0.0 else max(px * 0.015, 1e-8)
                risk_state.trackers[s] = PositionTracker(
                    p_side, px, atr_val, px, px - p_side * params.atr_initial_stop_mult * atr_val
                )
                if mode_hint:
                    risk_state.position_modes[s] = mode_hint
            elif p.qty * dq > 0.0:
                positions[s] = SimPos(nq, (abs(p.qty) * p.avg_cost + q_mag * px) / abs(nq))
            else:
                closed = min(abs(p.qty), q_mag)
                cash += (1.0 if p.qty > 0.0 else -1.0) * closed * (px - p.avg_cost)
                if abs(nq) <= 1e-9:
                    positions[s] = SimPos()
                    risk_state.trackers.pop(s, None); risk_state.day_base_weights.pop(s, None); risk_state.position_modes.pop(s, None)
                else:
                    positions[s] = SimPos(nq, p.avg_cost)
            fills += 1
        pending_orders = []

        # 2. Advance causal 1h pointers strictly <= as_of_ms BEFORE reading funding or signals
        for s in symbols:
            h1 = candles_1h_ref[s]
            ptr = h1_ptrs[s]
            while ptr < len(h1) and h1[ptr].close_ms <= as_of_ms:
                ptr += 1
            h1_ptrs[s] = ptr

        # 3. Conservative intrabar simultaneous worst-wick liquidation check
        worst_upnl, gross_ntl = 0.0, 0.0
        for s in symbols:
            p = positions[s]
            if abs(p.qty) <= 1e-12:
                continue
            wpx = cur_bars[s].low if p.qty > 0.0 else cur_bars[s].high
            worst_upnl += p.qty * (wpx - p.avg_cost)
            gross_ntl += abs(p.qty) * wpx
        if gross_ntl > 0.0 and (cash + worst_upnl) <= MAINT_MARGIN_RATE * gross_ntl:
            liquidated = True; ts_list.append(as_of_ms); eq_list.append(max(0.0, cash + worst_upnl)); break

        # 4. Conservative intrabar ATR stop fills (protects even bar-0 entries immediately!)
        for s in symbols:
            p, tr = positions[s], risk_state.trackers.get(s)
            if abs(p.qty) <= 1e-12 or tr is None:
                continue
            b = cur_bars[s]
            if (p.qty > 0.0 and b.low <= tr.stop_price) or (p.qty < 0.0 and b.high >= tr.stop_price):
                fpx = min(b.open, tr.stop_price) if p.qty > 0.0 else max(b.open, tr.stop_price)
                cash += p.qty * (fpx - p.avg_cost) - abs(p.qty) * fpx * fee_rate
                risk_state.cooldown_until_ms[s] = as_of_ms + params.stop_cooldown_sec * 1000
                risk_state.cooldown_side[s] = 1 if p.qty > 0.0 else -1
                positions[s] = SimPos()
                risk_state.trackers.pop(s, None); risk_state.day_base_weights.pop(s, None); risk_state.position_modes.pop(s, None)
                fills += 1

        # 5. Strictly causal hourly funding accrual (uses completed closed bar ptr - 1)
        cur_hour = as_of_ms // 3_600_000
        if cur_hour != last_funding_hour:
            last_funding_hour = cur_hour
            for s in symbols:
                p = positions[s]
                if abs(p.qty) <= 1e-12:
                    continue
                fl = funding_by_sym.get(s) if funding_by_sym else None
                f_idx = max(0, h1_ptrs[s] - 1)
                f_rate = fl[min(f_idx, len(fl) - 1)] if fl else 0.0000125
                cash -= p.qty * cur_bars[s].close * f_rate

        # 6. Mark-to-market equity at bar close
        equity = cash + sum(positions[s].qty * (cur_bars[s].close - positions[s].avg_cost) for s in symbols)
        ts_list.append(as_of_ms)
        eq_list.append(equity)
        if equity <= 0.0:
            liquidated = True
            break

        # 7. Build causal snapshot & queue next-bar-open orders
        contexts, c1h_sl, c15_sl = {}, {}, {}
        for s in symbols:
            ptr = h1_ptrs[s]
            c1h_sl[s] = candles_1h_ref[s][max(0, ptr - 120) : ptr]
            if is_15m_exec:
                c15_sl[s] = candles_exec[s][max(0, idx - 95) : idx + 1]
            fl = funding_by_sym.get(s) if funding_by_sym else None
            f_rate = fl[min(max(0, ptr - 1), len(fl) - 1)] if fl else 0.0000125
            px = cur_bars[s].close
            contexts[s] = AssetContext(s, INSTRUMENT_SPECS[s].coin, px, px, funding_hourly=f_rate)

        gross_now = sum(abs(positions[s].qty) * cur_bars[s].close for s in symbols)
        pos_snaps = {
            s: PositionSnapshot(s, positions[s].qty, f"{positions[s].qty:.8f}", positions[s].avg_cost, cur_bars[s].close, _approx_liq(positions[s], equity, gross_now))
            for s in symbols
        }
        cur_sides = {s: (1 if positions[s].qty > 0.0 else (-1 if positions[s].qty < 0.0 else 0)) for s in symbols}
        h1_cnt = h1_ptrs[symbols[0]]
        new_h1_bar = (h1_cnt != last_sig_h1) or not cached_sigs
        if new_h1_bar:
            cached_sigs = generate_signals(MarketSnapshot(as_of_ms, contexts, c1h_sl, c15_sl), params, cur_sides, risk_state.position_modes)
            last_sig_h1 = h1_cnt

        dec = evaluate_risk_and_targets(as_of_ms, equity, pos_snaps, cached_sigs, risk_state, params, allow_new_entries=new_h1_bar)
        prices = {s: cur_bars[s].close for s in symbols}
        orders, seq = plan_orders(equity, pos_snaps, dec.target_weights, prices, "deadbeef", seq, params, dec.emergency_symbols)
        pending_orders = [(o, cached_sigs[o.symbol].atr_1h if o.symbol in cached_sigs else 0.0, cached_sigs[o.symbol].regime_mode if o.symbol in cached_sigs else "") for o in orders]

    return evaluate_equity_series(ts_list, eq_list, liquidated=liquidated, fills=fills)


def load_real_14d_1h(path: str = "/tmp/hl_candles_14d.json") -> tuple[dict[str, list[Candle]], dict[str, list[float]]]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    fmap = {f"{r[1]}-PERP.HYPERLIQUID": float(r[3]) for r in doc.get("top_ranked", []) if len(r) >= 4}
    candles, funding = {}, {}
    for coin, rows in doc.get("candles_1h", {}).items():
        sym = f"{coin}-PERP.HYPERLIQUID"
        if sym in INSTRUMENT_SPECS:
            parsed = sorted((c for r in rows if (c := parse_candle_row(r)) is not None), key=lambda c: c.t_ms)
            candles[sym] = parsed
            funding[sym] = [fmap.get(sym, 0.0000125)] * len(parsed)
    return candles, funding


def load_real_7d_15m(path: str = "/tmp/hl_candles_15m_7d.json") -> dict[str, list[Candle]]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, list[Candle]] = {}
    for coin, rows in doc.items():
        sym = f"{coin}-PERP.HYPERLIQUID"
        if sym in INSTRUMENT_SPECS:
            out[sym] = sorted((c for r in rows if (c := parse_candle_row(r)) is not None), key=lambda c: c.t_ms)
    return out


def format_summary(label: str, res: PerformanceSummary) -> str:
    return (
        f"{label:28s} | MPPM10={res.mppm_gamma10:+7.3f} | MPPM3={res.mppm_gamma3:+7.3f} | "
        f"Ret={res.total_return_pct:+6.2f}% | MaxDD={res.max_drawdown*100:5.2f}% | "
        f"Fills={res.fills:3d} | Liq={int(res.liquidated)}"
    )


def run_full_report(params: StrategyParams) -> None:
    c1h, fund1h = load_real_14d_1h()
    c15 = load_real_7d_15m()
    n1h = min(len(v) for v in c1h.values())
    split_idx = n1h - 168

    print("=== REAL HYPERLIQUID WALK-FORWARD (STRICT NEXT-BAR-OPEN, 1h 14d & 15m 7d) ===")
    for lbl, bps in (("1x (6bps)", 6.0), ("2x (12bps)", 12.0)):
        print(format_summary(f"1h IS  (d1-7)  {lbl}", simulate_series(c1h, c1h, fund1h, params, bps, 64, split_idx)))
        print(format_summary(f"1h OOS (d8-14) {lbl}", simulate_series(c1h, c1h, fund1h, params, bps, split_idx, n1h)))
        print(format_summary(f"1h ALL (14d)   {lbl}", simulate_series(c1h, c1h, fund1h, params, bps, 64, n1h)))
        print(format_summary(f"15m OOS (7d)   {lbl}", simulate_series(c15, c1h, fund1h, params, bps, 24, is_15m_exec=True)))

    print("\n=== 12 BLIND SYNTHETIC MONTE CARLO REGIMES (STRICT NEXT-BAR-OPEN) ===")
    regimes = build_all_regimes()
    for bps in (6.0, 12.0):
        print(f"-- Fee {bps:.0f} bps/side --")
        scores, dds, liqs = [], [], 0
        for reg in regimes:
            res = simulate_series(reg.candles_1h, reg.candles_1h, reg.funding_1h, params, bps, reg.score_start_idx)
            scores.append(res.mppm_gamma10)
            dds.append(res.max_drawdown)
            liqs += int(res.liquidated)
            print(format_summary(reg.name, res))
        print(
            f"SUMMARY ({bps:.0f}bps): mean_MPPM10={sum(scores)/len(scores):+.3f} "
            f"median={sorted(scores)[len(scores)//2]:+.3f} pos={sum(x > 0 for x in scores)}/{len(scores)} "
            f"worst_DD={max(dds)*100:.2f}% total_liqs={liqs}"
        )


if __name__ == "__main__":
    run_full_report(StrategyParams())
