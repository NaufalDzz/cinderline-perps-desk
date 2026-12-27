"""Core unit tests for MPPM math, strict causality, signals, and MPPM risk shields."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python.config import INSTRUMENT_SPECS, StrategyParams
from python.execution import plan_orders
from python.market_data import AssetContext, Candle, MarketSnapshot
from python.mppm import compute_max_drawdown, compute_mppm, evaluate_equity_series
from python.risk import PositionSnapshot, RiskState, evaluate_risk_and_targets
from python.signals import SymbolSignal, generate_signals


def _make_trend_candles(start_ms: int, n: int, start_px: float, drift: float, vol: float = 0.004) -> list[Candle]:
    bars: list[Candle] = []
    px = start_px
    svol = math.copysign(vol, drift) if drift != 0.0 else vol
    for i in range(n):
        t = start_ms + i * 3_600_000
        nxt = px * math.exp(drift + svol * math.sin(i * 0.7) * 0.25)
        bars.append(Candle(t, t + 3_599_999, px, max(px, nxt) * 1.003, min(px, nxt) * 0.997, nxt, 1000.0))
        px = nxt
    return bars


class TestMppmMath(unittest.TestCase):
    def test_flat_and_constant_returns(self) -> None:
        self.assertAlmostEqual(compute_mppm([0.0] * 8, gamma=10.0), 0.0, places=9)
        r = 0.005
        expected = 365.0 * math.log(1.0 + r)
        self.assertAlmostEqual(compute_mppm([r] * 8, gamma=10.0), expected, places=9)
        self.assertAlmostEqual(compute_mppm([r] * 8, gamma=3.0), expected, places=9)

    def test_exact_formula_mixed_days(self) -> None:
        rets = [0.01, -0.02, 0.015, 0.005, -0.005, 0.012, 0.008, 0.002]
        g_vals = [(1.0 + r) ** (-9.0) for r in rets]
        expected = (365.0 / -9.0) * math.log(sum(g_vals) / len(g_vals))
        self.assertAlmostEqual(compute_mppm(rets, gamma=10.0), expected, places=10)

    def test_liquidation_and_ruin_floor(self) -> None:
        self.assertEqual(compute_mppm([0.02, 0.02], gamma=10.0, liquidated=True), -100.0)
        self.assertEqual(compute_mppm([0.02, -1.0], gamma=10.0), -100.0)
        self.assertEqual(compute_max_drawdown([100.0, 120.0], liquidated=True), 1.0)
        self.assertEqual(compute_max_drawdown([100.0, 0.0]), 1.0)
        self.assertAlmostEqual(compute_max_drawdown([100.0, 120.0, 108.0, 115.0]), 0.10, places=9)

    def test_utc_daily_splits_continuity(self) -> None:
        day1 = 1_798_000_000_000 - (1_798_000_000_000 % 86_400_000)
        ts = [day1 + 3_600_000, day1 + 7_200_000, day1 + 86_400_000 + 3_600_000]
        eq = [100_000.0, 101_000.0, 102_010.0]
        summary = evaluate_equity_series(ts, eq, fills=12)
        self.assertEqual(len(summary.daily_returns), 2)
        self.assertAlmostEqual(summary.daily_returns[0], 0.01, places=9)
        self.assertAlmostEqual(summary.daily_returns[1], 0.01, places=9)


class TestCausalityAndSignals(unittest.TestCase):
    def test_strict_zero_lookahead_causality(self) -> None:
        start_ms = 1_797_000_000_000
        params = StrategyParams()
        bars_a = {
            "BTC-PERP.HYPERLIQUID": _make_trend_candles(start_ms, 100, 50000.0, 0.0024, vol=0.025),
            "NEAR-PERP.HYPERLIQUID": _make_trend_candles(start_ms, 100, 2.5, -0.0024, vol=0.025),
        }
        t_cut = bars_a["BTC-PERP.HYPERLIQUID"][79].close_ms
        bars_b = {}
        for sym, blist in bars_a.items():
            mut = list(blist[:80]) + [
                Candle(b.t_ms, b.close_ms, b.open * 5, b.high * 9, b.low * 0.1, b.close * 7, b.volume)
                for b in blist[80:]
            ]
            bars_b[sym] = mut
        ctxs = {s: AssetContext(s, INSTRUMENT_SPECS[s].coin, bars_a[s][79].close, bars_a[s][79].close) for s in bars_a}
        sig_a = generate_signals(MarketSnapshot(t_cut, ctxs, {s: bars_a[s][:80] for s in bars_a}), params)
        sig_b = generate_signals(MarketSnapshot(t_cut, ctxs, bars_b), params)
        self.assertEqual(sig_a, sig_b)
        self.assertEqual(sig_a["BTC-PERP.HYPERLIQUID"].side, 1)
        self.assertEqual(sig_a["NEAR-PERP.HYPERLIQUID"].side, -1)

    def test_funding_filter_allows_benign_blocks_toxic(self) -> None:
        start_ms = 1_797_000_000_000
        params = StrategyParams()
        bars = _make_trend_candles(start_ms, 90, 50000.0, 0.0028, vol=0.026)
        t_cut = bars[-1].close_ms
        # Realistic BTC vol (~2.3%/day) + persistent trend (ER>=0.45): 0.02%/hr passes, 0.05%/hr blocked
        s_ok = generate_signals(
            MarketSnapshot(t_cut, {"BTC-PERP.HYPERLIQUID": AssetContext("BTC-PERP.HYPERLIQUID", "BTC", bars[-1].close, bars[-1].close, funding_hourly=0.00020)}, {"BTC-PERP.HYPERLIQUID": bars}),
            params,
        )
        s_bad = generate_signals(
            MarketSnapshot(t_cut, {"BTC-PERP.HYPERLIQUID": AssetContext("BTC-PERP.HYPERLIQUID", "BTC", bars[-1].close, bars[-1].close, funding_hourly=0.00050)}, {"BTC-PERP.HYPERLIQUID": bars}),
            params,
        )
        self.assertEqual(s_ok["BTC-PERP.HYPERLIQUID"].side, 1)
        self.assertEqual(s_ok["BTC-PERP.HYPERLIQUID"].regime_mode, "trend")
        self.assertEqual(s_bad["BTC-PERP.HYPERLIQUID"].side, 0)
        self.assertEqual(s_bad["BTC-PERP.HYPERLIQUID"].reason, "funding_blocked")

    def test_regime_dual_mr_entry_and_reversion_exit(self) -> None:
        start_ms = 1_797_000_000_000
        params = StrategyParams()
        # Choppy oscillating range (low ER <= 0.28) followed by sharp final-bar oversold dip (z_e24 < -1.46)
        bars: list[Candle] = []
        px = 100.0
        for i in range(90):
            t = start_ms + i * 3_600_000
            nxt = 100.0 * (1.0 + 0.015 * math.sin(i * 0.9))
            if i == 89:
                nxt = 92.5  # sharp oversold flush in low-ER chop
            bars.append(Candle(t, t + 3_599_999, px, max(px, nxt) * 1.002, min(px, nxt) * 0.998, nxt, 1000.0))
            px = nxt
        snap = MarketSnapshot(bars[-1].close_ms, {"SOL-PERP.HYPERLIQUID": AssetContext("SOL-PERP.HYPERLIQUID", "SOL", bars[-1].close, bars[-1].close)}, {"SOL-PERP.HYPERLIQUID": bars})
        sig_in = generate_signals(snap, params)["SOL-PERP.HYPERLIQUID"]
        self.assertEqual(sig_in.side, 1)
        self.assertEqual(sig_in.regime_mode, "mr")
        # Append mean-reversion bounce back above EMA(24) -> MR trade exits cleanly
        t_next = start_ms + 90 * 3_600_000
        bars2 = bars + [Candle(t_next, t_next + 3_599_999, 92.5, 101.5, 92.5, 101.0, 1000.0)]
        snap2 = MarketSnapshot(bars2[-1].close_ms, {"SOL-PERP.HYPERLIQUID": AssetContext("SOL-PERP.HYPERLIQUID", "SOL", 101.0, 101.0)}, {"SOL-PERP.HYPERLIQUID": bars2})
        sig_out = generate_signals(snap2, params, current_sides={"SOL-PERP.HYPERLIQUID": 1}, current_modes={"SOL-PERP.HYPERLIQUID": "mr"})["SOL-PERP.HYPERLIQUID"]
        self.assertEqual(sig_out.side, 0)
        self.assertEqual(sig_out.reason, "mr_reverted")

    def test_mr_waterfall_cap_and_vturn_breakout_veto(self) -> None:
        start_ms = 1_797_000_000_000
        params = StrategyParams()
        # 1. Waterfall crash (sharp flush inside noisy low-ER range -> |z_e24| > mr_max_z -> blocked!)
        bars: list[Candle] = []
        px = 100.0
        for i in range(90):
            t = start_ms + i * 3_600_000
            nxt = 58.0 if i == 89 else 100.0 * (1.0 + 0.045 * math.sin(i * 1.4))
            bars.append(Candle(t, t + 3_599_999, px, max(px, nxt) * 1.002, min(px, nxt) * 0.998, nxt, 1000.0))
            px = nxt
        snap_wf = MarketSnapshot(bars[-1].close_ms, {"SOL-PERP.HYPERLIQUID": AssetContext("SOL-PERP.HYPERLIQUID", "SOL", 58.0, 58.0)}, {"SOL-PERP.HYPERLIQUID": bars})
        sig_wf = generate_signals(snap_wf, params)["SOL-PERP.HYPERLIQUID"]
        self.assertEqual(sig_wf.side, 0)
        self.assertEqual(sig_wf.reason, "mr_waterfall_cap")

        # 2. V-turn breakout: 32h down then 16h straight up (ER_48h tiny <= 0.32, but ER_16h ~ 1.0 -> vetoed!)
        vbars: list[Candle] = []
        px = 100.0
        for i in range(90):
            t = start_ms + i * 3_600_000
            nxt = px * (0.996 if 42 <= i < 74 else (1.008 if i >= 74 else 1.0))
            vbars.append(Candle(t, t + 3_599_999, px, max(px, nxt) * 1.001, min(px, nxt) * 0.999, nxt, 1000.0))
            px = nxt
        snap_v = MarketSnapshot(vbars[-1].close_ms, {"SOL-PERP.HYPERLIQUID": AssetContext("SOL-PERP.HYPERLIQUID", "SOL", px, px)}, {"SOL-PERP.HYPERLIQUID": vbars})
        sig_v = generate_signals(snap_v, params)["SOL-PERP.HYPERLIQUID"]
        self.assertEqual(sig_v.side, 0)
        self.assertIn(sig_v.reason, {"mr_short_breakout_veto", "mr_waterfall_cap", "regime_neutral"})


class TestRiskShields(unittest.TestCase):
    def _dummy_sig(self, sym: str = "BTC-PERP.HYPERLIQUID", side: int = 1, price: float = 50000.0, conv: float = 0.75) -> SymbolSignal:
        return SymbolSignal(sym, side, conv, conv * side, 0.6 * side, 0.7 * side, 0.5 * side, 0.8 * side, 0.65, 0.3 * side, 0.0, 0.03, 500.0, price, "qualified_trend", "trend")

    def test_soft_taper_and_t2_actually_reduce_held_positions(self) -> None:
        """Regression test: smooth soft loss taper (-1.35%) and T2 (+2.9%) MUST emit reducing orders on held gross=0.50."""
        params = StrategyParams()
        t0 = 1_798_000_000_000 - (1_798_000_000_000 % 86_400_000) + 3_600_000
        sigs = {
            "BTC-PERP.HYPERLIQUID": self._dummy_sig("BTC-PERP.HYPERLIQUID", 1, 50000.0),
            "ETH-PERP.HYPERLIQUID": self._dummy_sig("ETH-PERP.HYPERLIQUID", 1, 2000.0),
        }
        prices = {"BTC-PERP.HYPERLIQUID": 50000.0, "ETH-PERP.HYPERLIQUID": 2000.0}
        pos = {
            "BTC-PERP.HYPERLIQUID": PositionSnapshot("BTC-PERP.HYPERLIQUID", 0.5, "0.50000", 50000.0, 50000.0),
            "ETH-PERP.HYPERLIQUID": PositionSnapshot("ETH-PERP.HYPERLIQUID", 12.5, "12.5000", 2000.0, 2000.0),
        }
        # 1. Mid-taper (-1.00%) gives intermediate smooth scale; full taper (-1.35%) hits daily_soft_loss_scale (0.35)
        st1 = RiskState()
        evaluate_risk_and_targets(t0, 100_000.0, pos, sigs, st1, params)
        d_mid = evaluate_risk_and_targets(t0 + 30_000, 99_000.0, pos, sigs, st1, params)
        self.assertGreater(d_mid.risk_scale, params.daily_soft_loss_scale)
        self.assertLess(d_mid.risk_scale, 1.0)
        d_soft = evaluate_risk_and_targets(t0 + 60_000, 98_650.0, pos, sigs, st1, params)
        self.assertAlmostEqual(d_soft.risk_scale, params.daily_soft_loss_scale)
        self.assertLess(sum(abs(w) for w in d_soft.target_weights.values()), 0.20)
        orders, _ = plan_orders(98_650.0, pos, d_soft.target_weights, prices, "a1b2c3d4", 1, params, d_soft.emergency_symbols)
        self.assertEqual(len(orders), 2)
        self.assertTrue(all(o.is_reducing and o.side == "sell" for o in orders))

        # 2. Profit-lock T2 at +2.9% -> risk_scale=0.50 -> both held legs MUST reduce
        st2 = RiskState()
        evaluate_risk_and_targets(t0, 100_000.0, pos, sigs, st2, params)
        d_t2 = evaluate_risk_and_targets(t0 + 60_000, 102_900.0, pos, sigs, st2, params)
        self.assertAlmostEqual(d_t2.risk_scale, params.profit_lock_t2_scale)
        self.assertLess(sum(abs(w) for w in d_t2.target_weights.values()), 0.27)
        orders2, _ = plan_orders(102_900.0, pos, d_t2.target_weights, prices, "a1b2c3d4", 10, params, d_t2.emergency_symbols)
        self.assertEqual(len(orders2), 2)
        self.assertTrue(all(o.is_reducing and o.side == "sell" for o in orders2))

    def test_unified_incumbency_ranking_protects_strong_and_rotates_weak(self) -> None:
        """Regression test: unified ranking genuinely compares held + bonus against new challengers."""
        params = StrategyParams(max_positions=1, incumbency_rank_bonus=0.55)
        t0 = 1_798_000_000_000
        pos = {"BTC-PERP.HYPERLIQUID": PositionSnapshot("BTC-PERP.HYPERLIQUID", 0.4, "0.4", 50000.0, 50000.0)}
        # Weak incumbent (0.20 + 0.55 = 0.75) IS displaced by stronger challenger (0.90)
        sigs_weak = {
            "BTC-PERP.HYPERLIQUID": self._dummy_sig("BTC-PERP.HYPERLIQUID", 1, 50000.0, conv=0.20),
            "ETH-PERP.HYPERLIQUID": self._dummy_sig("ETH-PERP.HYPERLIQUID", 1, 2000.0, conv=0.90),
        }
        d_rot = evaluate_risk_and_targets(t0, 100_000.0, pos, sigs_weak, RiskState(), params)
        self.assertEqual(d_rot.target_weights["BTC-PERP.HYPERLIQUID"], 0.0)
        self.assertGreater(d_rot.target_weights["ETH-PERP.HYPERLIQUID"], 0.0)
        # Strong incumbent (0.50 + 0.55 = 1.05) IS protected against challenger (0.90)
        sigs_strong = {
            "BTC-PERP.HYPERLIQUID": self._dummy_sig("BTC-PERP.HYPERLIQUID", 1, 50000.0, conv=0.50),
            "ETH-PERP.HYPERLIQUID": self._dummy_sig("ETH-PERP.HYPERLIQUID", 1, 2000.0, conv=0.90),
        }
        d_hold = evaluate_risk_and_targets(t0, 100_000.0, pos, sigs_strong, RiskState(), params)
        self.assertGreater(d_hold.target_weights["BTC-PERP.HYPERLIQUID"], 0.0)
        self.assertEqual(d_hold.target_weights["ETH-PERP.HYPERLIQUID"], 0.0)

    def test_hard_loss_lock_profit_ratchet_and_utc_reset(self) -> None:
        params = StrategyParams()
        st = RiskState()
        day1 = 1_798_000_000_000 - (1_798_000_000_000 % 86_400_000) + 3_600_000
        sigs = {"BTC-PERP.HYPERLIQUID": self._dummy_sig()}
        pos = {"BTC-PERP.HYPERLIQUID": PositionSnapshot("BTC-PERP.HYPERLIQUID", 0.5, "0.5", 50000.0, 50000.0)}
        evaluate_risk_and_targets(day1, 100_000.0, pos, sigs, st, params)
        d_hard = evaluate_risk_and_targets(day1 + 60_000, 98_500.0, pos, sigs, st, params)  # -1.50% <= -1.45%
        self.assertTrue(d_hard.daily_locked)
        self.assertEqual(d_hard.target_weights["BTC-PERP.HYPERLIQUID"], 0.0)
        # Unlocks after 00:00 UTC next day
        d_next = evaluate_risk_and_targets(day1 + 86_400_000, 98_500.0, {}, sigs, st, params)
        self.assertFalse(d_next.daily_locked)
        self.assertGreater(d_next.target_weights["BTC-PERP.HYPERLIQUID"], 0.0)
        # Profit-lock T1 trail test (+2.0% peak -> pull back >0.55% locks)
        evaluate_risk_and_targets(day1 + 86_460_000, 100_470.0, {}, sigs, st, params)  # +2.00% peak
        d_pl = evaluate_risk_and_targets(day1 + 86_520_000, 99_880.0, {}, sigs, st, params)  # -0.60% off peak
        self.assertTrue(d_pl.daily_locked)
        self.assertEqual(d_pl.daily_lock_reason, "profit_lock_t1")

    def test_liquidation_guard_and_atr_stop(self) -> None:
        params = StrategyParams()
        t0 = 1_798_000_000_000
        sigs = {"BTC-PERP.HYPERLIQUID": self._dummy_sig(price=50000.0)}
        pos_liq = {"BTC-PERP.HYPERLIQUID": PositionSnapshot("BTC-PERP.HYPERLIQUID", 1.0, "1.0", 50000.0, 50000.0, liquidation_price=40000.0)}
        d_liq = evaluate_risk_and_targets(t0, 100_000.0, pos_liq, sigs, RiskState(), params)
        self.assertEqual(d_liq.target_weights["BTC-PERP.HYPERLIQUID"], 0.0)
        self.assertIn("BTC-PERP.HYPERLIQUID", d_liq.emergency_symbols)

        st2 = RiskState()
        evaluate_risk_and_targets(t0, 100_000.0, {"BTC-PERP.HYPERLIQUID": PositionSnapshot("BTC-PERP.HYPERLIQUID", 0.5, "0.5", 50000.0, 50000.0)}, sigs, st2, params)
        evaluate_risk_and_targets(t0 + 60_000, 101_000.0, {"BTC-PERP.HYPERLIQUID": PositionSnapshot("BTC-PERP.HYPERLIQUID", 0.5, "0.5", 50000.0, 52500.0)}, {"BTC-PERP.HYPERLIQUID": self._dummy_sig(price=52500.0)}, st2, params)
        stop_px = st2.trackers["BTC-PERP.HYPERLIQUID"].stop_price
        self.assertGreater(stop_px, 50000.0)
        d_stp = evaluate_risk_and_targets(t0 + 120_000, 100_500.0, {"BTC-PERP.HYPERLIQUID": PositionSnapshot("BTC-PERP.HYPERLIQUID", 0.5, "0.5", 50000.0, stop_px - 10.0)}, {"BTC-PERP.HYPERLIQUID": self._dummy_sig(price=stop_px - 10.0)}, st2, params)
        self.assertEqual(d_stp.target_weights["BTC-PERP.HYPERLIQUID"], 0.0)


if __name__ == "__main__":
    unittest.main()
