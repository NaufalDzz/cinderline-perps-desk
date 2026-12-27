"""Execution safety, live runtime, next-bar-open backtest & sandbox entrypoint tests."""

from __future__ import annotations

from decimal import Decimal
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python.backtest import simulate_series
from python.config import DEFAULT_SYMBOLS, INSTRUMENT_SPECS, RuntimeConfig, StrategyParams, get_instrument_spec, load_api_key
from python.execution import PredictedClient, clean_exact_abs_qty, format_qty, plan_orders, quantize_qty
from python.main import run_cycle
from python.market_data import AssetContext, Candle, MarketSnapshot
from python.risk import PositionSnapshot, RiskState


class _MockFeed:
    def __init__(self, snap: MarketSnapshot) -> None:
        self.snap = snap

    def fetch_snapshot(self, now_ms: int | None = None) -> MarketSnapshot:
        return self.snap


class _MockClient:
    def __init__(self, positions: dict[str, PositionSnapshot], fail_sym: str = "") -> None:
        self.positions = positions
        self.fail_sym = fail_sym
        self.submitted: list[tuple[str, str]] = []

    def get_account(self) -> dict[str, str]:
        return {"equity": "100000.0"}

    def get_positions(self) -> dict[str, PositionSnapshot]:
        return dict(self.positions)

    def get_open_order_symbols(self) -> set[str]:
        return set()

    def submit_order(self, order) -> dict[str, dict[str, str]]:
        self.submitted.append((order.symbol, order.qty))
        if order.symbol == self.fail_sym:
            raise RuntimeError("simulated refusal")
        return {"order": {"id": "ord_test", "status": "accepted"}, "receipt": {"order_id": "ord_test"}}


class TestExecutionSafety(unittest.TestCase):
    def test_close_before_flip_both_directions(self) -> None:
        params = StrategyParams()
        prices = {"ETH-PERP.HYPERLIQUID": 2000.0}
        pos_l = {"ETH-PERP.HYPERLIQUID": PositionSnapshot("ETH-PERP.HYPERLIQUID", 5.25, "5.2500", 1950.0, 2000.0)}
        orders, seq = plan_orders(100_000.0, pos_l, {"ETH-PERP.HYPERLIQUID": -0.30}, prices, "a1b2c3d4", 10, params)
        self.assertEqual(len(orders), 1)
        self.assertEqual((orders[0].side, orders[0].qty, orders[0].action, seq), ("sell", "5.2500", "close_for_flip", 11))

        pos_s = {"ETH-PERP.HYPERLIQUID": PositionSnapshot("ETH-PERP.HYPERLIQUID", -3.5, "-3.5000", 2050.0, 2000.0)}
        orders2, _ = plan_orders(100_000.0, pos_s, {"ETH-PERP.HYPERLIQUID": 0.30}, prices, "a1b2c3d4", 11, params)
        self.assertEqual(len(orders2), 1)
        self.assertEqual((orders2[0].side, orders2[0].qty, orders2[0].action), ("buy", "3.5000", "close_for_flip"))

    def test_scientific_notation_normalization(self) -> None:
        self.assertEqual(clean_exact_abs_qty("1e-05"), "0.00001")
        self.assertEqual(clean_exact_abs_qty("-1.5e-04"), "0.00015")
        self.assertEqual(clean_exact_abs_qty("-5.2500"), "5.2500")
        self.assertEqual(clean_exact_abs_qty("0"), "0")

    def test_22pct_slicing_and_tag_format(self) -> None:
        params = StrategyParams()
        equity = 100_000.0
        orders, seq = plan_orders(equity, {}, {"SOL-PERP.HYPERLIQUID": 0.45}, {"SOL-PERP.HYPERLIQUID": 60.0}, "1234abcd", 100, params)
        self.assertGreaterEqual(len(orders), 2)
        tag_re = re.compile(r"^mf1\.1234abcd\.[0-9]+$")
        for idx, o in enumerate(orders):
            self.assertRegex(o.client_order_id, tag_re)
            self.assertEqual(o.client_order_id, f"mf1.1234abcd.{101 + idx}")
            self.assertLessEqual(o.est_notional, equity * 0.22 + 1e-6)
            self.assertEqual(o.to_request_body()["asset_class"], "crypto")
        self.assertEqual(seq, 100 + len(orders))

    def test_reducing_orders_emitted_and_numbered_before_opens(self) -> None:
        """Regression test: closing XRP-PERP MUST execute & be numbered BEFORE opening BTC-PERP."""
        params = StrategyParams()
        prices = {"BTC-PERP.HYPERLIQUID": 50_000.0, "XRP-PERP.HYPERLIQUID": 1.0}
        pos = {"XRP-PERP.HYPERLIQUID": PositionSnapshot("XRP-PERP.HYPERLIQUID", 20_000.0, "20000", 1.0, 1.0)}
        targets = {"BTC-PERP.HYPERLIQUID": 0.30, "XRP-PERP.HYPERLIQUID": 0.0}
        orders, seq = plan_orders(100_000.0, pos, targets, prices, "a1b2c3d4", 50, params)
        self.assertGreaterEqual(len(orders), 3)
        self.assertTrue(orders[0].is_reducing)
        self.assertEqual((orders[0].symbol, orders[0].action, orders[0].client_order_id), ("XRP-PERP.HYPERLIQUID", "close_flat", "mf1.a1b2c3d4.51"))
        self.assertTrue(all((not o.is_reducing) and o.symbol == "BTC-PERP.HYPERLIQUID" for o in orders[1:]))
        seqs = [int(o.client_order_id.rsplit(".", 1)[1]) for o in orders]
        self.assertEqual(seqs, list(range(51, 51 + len(orders))))
        self.assertEqual(seq, seqs[-1])

    def test_precision_all_7_symbols_and_out_of_class_rejection(self) -> None:
        expected_inc = {
            "BTC-PERP.HYPERLIQUID": Decimal("0.00001"), "ETH-PERP.HYPERLIQUID": Decimal("0.0001"),
            "SOL-PERP.HYPERLIQUID": Decimal("0.01"), "ZEC-PERP.HYPERLIQUID": Decimal("0.01"),
            "HYPE-PERP.HYPERLIQUID": Decimal("0.01"), "XRP-PERP.HYPERLIQUID": Decimal("1"),
            "NEAR-PERP.HYPERLIQUID": Decimal("0.1"),
        }
        self.assertEqual(set(DEFAULT_SYMBOLS), set(expected_inc.keys()))
        for sym, inc in expected_inc.items():
            spec = get_instrument_spec(sym)
            self.assertEqual((spec.qty_increment, spec.min_qty), (inc, inc))
            q = quantize_qty(float(inc) * 12.9, spec)
            self.assertEqual(q, inc * 12)
            self.assertNotIn("E", format_qty(q, spec).upper())
            self.assertEqual(quantize_qty(float(inc) * 0.5, spec), Decimal("0"))
        for bad in ("BTC-USD", "ETH-USD", "AAPL", "SOL-PERP.BINANCE"):
            with self.assertRaises(ValueError):
                plan_orders(100_000.0, {}, {bad: 0.1}, {bad: 100.0}, "1234abcd", 1, StrategyParams())

    def test_missing_mark_price_defaults_zero_for_hl_fallback(self) -> None:
        client = PredictedClient("https://example.invalid", "dummy")
        client._request = lambda path, payload=None: {"items": [{"symbol": "BTC-PERP.HYPERLIQUID", "qty": "0.1", "avg_cost": "50000"}]}  # type: ignore[method-assign]
        pos = client.get_positions()
        self.assertEqual(pos["BTC-PERP.HYPERLIQUID"].mark_price, 0.0)


class TestRuntimeAndBacktestRegressions(unittest.TestCase):
    def test_dry_run_dummy_key_no_network_no_state_write_and_once_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / "state.json"
            env = {
                "PATH": os.environ.get("PATH", ""),
                "DRY_RUN": "1", "ONCE": "1", "RACE_COMMIT8": "1234abcd",
                "CT_API_KEY": "dryrun_dummy", "STATE_FILE": str(state_path),
                "REFERENCE_PRICES": "BTC-PERP.HYPERLIQUID=50000,ETH-PERP.HYPERLIQUID=1600",
                "TRADE_SYMBOLS": "BTC-PERP.HYPERLIQUID,ETH-PERP.HYPERLIQUID",
            }
            proc = subprocess.run([sys.executable, "-P", "-s", str(REPO_ROOT / "python/main.py")], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertFalse(state_path.exists())

            # ONCE=1 with unreachable custom feed must exit non-zero
            env_bad = dict(env, PRICE_FEED_URL="http://127.0.0.1:9/bad/{symbol}")
            env_bad.pop("REFERENCE_PRICES", None)
            proc2 = subprocess.run([sys.executable, "-P", "-s", str(REPO_ROOT / "python/main.py")], env=env_bad, capture_output=True, text=True, check=False)
            self.assertNotEqual(proc2.returncode, 0)

    def test_non_perp_filtered_and_slice_error_short_circuit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            start_ms = 1_797_000_000_000
            bars = [Candle(start_ms + i * 3_600_000, start_ms + (i + 1) * 3_600_000 - 1, 60.0 + i * 0.2, 60.5 + i * 0.2, 59.8 + i * 0.2, 60.2 + i * 0.2, 1000.0) for i in range(90)]
            snap = MarketSnapshot(
                bars[-1].close_ms,
                {"SOL-PERP.HYPERLIQUID": AssetContext("SOL-PERP.HYPERLIQUID", "SOL", bars[-1].close, bars[-1].close)},
                {"SOL-PERP.HYPERLIQUID": bars},
            )
            # Include a stray spot position BTC-USD AND force slice #1 on SOL to fail -> must not crash or send slice #2
            client = _MockClient(
                positions={"BTC-USD": PositionSnapshot("BTC-USD", 0.0001, "0.0001", 1.0, 0.0)},
                fail_sym="SOL-PERP.HYPERLIQUID",
            )
            cfg = RuntimeConfig(
                base_url="https://example.invalid", api_key="k", commit8="1234abcd",
                symbols=["SOL-PERP.HYPERLIQUID"], dry_run=False, once=True,
                state_file=Path(td) / "st.json",
                params=StrategyParams(target_daily_vol=0.04, max_symbol_weight=0.45, trend_max_chase_z=99.0),
            )
            run_cycle(cfg, _MockFeed(snap), client, 10, RiskState())  # type: ignore[arg-type]
            # Even though target needed 2 slices (>22%), client saw ONLY 1 attempt on SOL because slice 2 was skipped
            self.assertEqual(len(client.submitted), 1)

    def test_next_bar_open_and_bar0_intrabar_stop_protection(self) -> None:
        start_ms = 1_797_000_000_000
        # Build clean uptrend for 70 bars so bar 69 queues a buy -> fills at bar 70 OPEN, then bar 70 LOW crashes -25%
        bars = [Candle(start_ms + i * 3_600_000, start_ms + (i + 1) * 3_600_000 - 1, 100.0 + i * 0.3, 100.4 + i * 0.3, 99.8 + i * 0.3, 100.3 + i * 0.3, 1000.0) for i in range(70)]
        bars.append(Candle(start_ms + 70 * 3_600_000, start_ms + 71 * 3_600_000 - 1, 121.0, 121.5, 90.0, 120.5, 5000.0))
        res = simulate_series({"BTC-PERP.HYPERLIQUID": bars}, {"BTC-PERP.HYPERLIQUID": bars}, None, StrategyParams(trend_max_chase_z=99.0), 6.0, start_idx=68)
        # Entry fill at bar 70 open + immediate bar 70 intrabar ATR stop fill = >=2 fills, 0 liquidations
        self.assertGreaterEqual(res.fills, 2)
        self.assertFalse(res.liquidated)

    def test_credentials_file_and_two_run_sandbox_entrypoint(self) -> None:
        src_bytes = (REPO_ROOT / "PREDICTED.json").read_bytes()
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            cred = Path(td1) / "creds.json"
            cred.write_text(json.dumps({"api_key": "file_key_test"}), encoding="utf-8")
            old_k, old_f = os.environ.pop("CT_API_KEY", None), os.environ.get("CT_CREDENTIALS_FILE")
            try:
                os.environ["CT_CREDENTIALS_FILE"] = str(cred)
                self.assertEqual(load_api_key(True), "file_key_test")
            finally:
                if old_k is not None: os.environ["CT_API_KEY"] = old_k
                if old_f is not None: os.environ["CT_CREDENTIALS_FILE"] = old_f
                else: os.environ.pop("CT_CREDENTIALS_FILE", None)

            for td in (td1, td2):
                env = {"PATH": os.environ.get("PATH", ""), "MAKEFUN_BOT_DIR": str(REPO_ROOT), "MAKEFUN_OUTPUT_DIR": td}
                proc = subprocess.run([sys.executable, "-P", "-s", str(REPO_ROOT / "main.py")], env=env, capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual((Path(td1) / "PREDICTED.json").read_bytes(), src_bytes)
            self.assertEqual((Path(td2) / "PREDICTED.json").read_bytes(), src_bytes)

    def test_candle_refresh_retries_stale_bucket_and_isolates_symbol_errors(self) -> None:
        from unittest import mock
        import python.market_data as md

        self.assertIsNone(md.parse_candle_row({"t": 0, "T": 1, "o": 10.0, "h": 9.0, "l": 11.0, "c": 10.0}))
        self.assertIsNone(md.parse_candle_row({"t": 0, "T": 1, "o": 10.0, "h": 11.0, "l": 0.0, "c": 10.0}))

        b1h = 500_000
        now_ms = b1h * 3_600_000 + 1_000  # HH:00:01 UTC
        stale = Candle((b1h - 2) * 3_600_000, (b1h - 1) * 3_600_000 - 1, 100.0, 101.0, 99.0, 100.5, 10.0)
        fresh = Candle((b1h - 1) * 3_600_000, b1h * 3_600_000 - 1, 100.5, 102.0, 100.0, 101.5, 10.0)
        cfg = RuntimeConfig("https://example.invalid", "k", "1234abcd", ["BTC-PERP.HYPERLIQUID", "ETH-PERP.HYPERLIQUID"])
        feed = md.MarketDataFeed(cfg)
        feed._candles_1h["ETH-PERP.HYPERLIQUID"] = [stale]

        calls = {"BTC": 0}
        def fake_fetch(coin: str, interval: str, limit: int, ts: int) -> list[Candle]:
            if interval == "15m":
                return [Candle(ts - 900_000, (ts // 900_000) * 900_000 - 1, 10.0, 11.0, 9.0, 10.5, 1.0)]
            if coin == "ETH":
                raise TimeoutError("transient ETH timeout")
            calls["BTC"] += 1
            return [stale] if calls["BTC"] == 1 else [stale, fresh]

        with mock.patch.object(md, "fetch_hyperliquid_candles", side_effect=fake_fetch):
            feed._refresh_candles_if_due(now_ms)
            # Stale BTC bar & ETH timeout -> must NOT advance bucket, must keep cached ETH bar, must NOT crash
            self.assertNotEqual(feed._last_1h_bucket, b1h)
            self.assertEqual(len(feed._candles_1h["ETH-PERP.HYPERLIQUID"]), 1)
            # Next tick retries BTC and gets the freshly closed bar!
            feed._refresh_candles_if_due(now_ms + 60_000)
            self.assertEqual(feed._candles_1h["BTC-PERP.HYPERLIQUID"][-1].close_ms, fresh.close_ms)
            self.assertEqual(calls["BTC"], 2)


if __name__ == "__main__":
    unittest.main()
