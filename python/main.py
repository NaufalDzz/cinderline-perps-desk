"""Live runner for Cinderline Perps Desk (predicted-perps-week-01, Python 3.13 stdlib)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from python.config import RuntimeConfig, is_allowed_perp, load_runtime_config
from python.execution import PredictedClient, plan_orders
from python.market_data import MarketDataFeed
from python.risk import PositionSnapshot, RiskState, evaluate_risk_and_targets
from python.signals import SymbolSignal, generate_signals


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_persisted_state(path: Path) -> tuple[int, RiskState]:
    default_seq = int(time.time())
    if not path.exists():
        return default_seq, RiskState()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        saved_seq = int(raw.get("seq") or 0)
        risk = RiskState.from_dict(raw.get("risk") or {})
        return max(default_seq, saved_seq), risk
    except Exception as exc:
        print(f"[{_utc_now_str()}] state load warning ({path}): {exc}", file=sys.stderr)
        return default_seq, RiskState()


def save_persisted_state(path: Path, seq: int, risk: RiskState) -> None:
    payload = {"updated_at": _utc_now_str(), "seq": seq, "risk": risk.to_dict()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class SignalCache:
    """Evaluates entry/exit signals on completed 1h candle closes while risk runs every tick."""

    def __init__(self) -> None:
        self.last_h1_close_ms: int = -1
        self.signals: dict[str, SymbolSignal] = {}


def run_cycle(
    config: RuntimeConfig,
    feed: MarketDataFeed,
    client: PredictedClient | None,
    seq: int,
    risk_state: RiskState,
    sig_cache: SignalCache | None = None,
) -> int:
    now_ms = int(time.time() * 1000)
    if not config.dry_run and client is not None:
        account = client.get_account()
        equity = float(account.get("equity") or 0.0)
        if not math.isfinite(equity) or equity <= 0.0:
            raise RuntimeError("Account equity unavailable or non-positive")
        raw_positions = client.get_positions()
        try:
            open_order_symbols = client.get_open_order_symbols()
        except Exception:
            open_order_symbols = set()
    else:
        equity, raw_positions, open_order_symbols = 100_000.0, {}, set()

    snapshot = feed.fetch_snapshot(now_ms=now_ms)
    prices = {sym: ctx.mark_price for sym, ctx in snapshot.contexts.items()}
    if not prices:
        raise RuntimeError("No market prices available from feed")

    # Filter strictly to allowed Hyperliquid perps and fall back to live HL mark when unmarked
    enriched: dict[str, PositionSnapshot] = {}
    for sym, pos in raw_positions.items():
        if not is_allowed_perp(sym):
            print(f"[{_utc_now_str()}] ignoring non-perp position: {sym}", file=sys.stderr)
            continue
        mark = pos.mark_price if pos.mark_price > 0.0 else prices.get(sym, pos.avg_cost)
        enriched[sym] = PositionSnapshot(sym, pos.qty, pos.qty_text, pos.avg_cost, mark, pos.liquidation_price)

    current_sides = {s: (1 if p.qty > 0.0 else (-1 if p.qty < 0.0 else 0)) for s, p in enriched.items()}
    latest_h1_ms = max((bars[-1].close_ms for bars in snapshot.candles_1h.values() if bars), default=-1)
    new_h1_bar = sig_cache is None or not sig_cache.signals or latest_h1_ms != sig_cache.last_h1_close_ms
    if new_h1_bar:
        signals = generate_signals(
            snapshot, config.params, current_sides=current_sides, current_modes=risk_state.position_modes
        )
        if sig_cache is not None:
            sig_cache.signals = signals
            sig_cache.last_h1_close_ms = latest_h1_ms
    else:
        signals = sig_cache.signals

    decision = evaluate_risk_and_targets(
        now_ms, equity, enriched, signals, risk_state, config.params, allow_new_entries=new_h1_bar
    )
    planned, next_seq = plan_orders(
        equity=equity,
        positions=enriched,
        target_weights=decision.target_weights,
        prices=prices,
        commit8=config.commit8,
        start_seq=seq,
        params=config.params,
        emergency_symbols=decision.emergency_symbols,
        open_order_symbols=open_order_symbols,
    )

    active_desc = ", ".join(
        f"{sym.split('-')[0]}:{w:+.2f}" for sym, w in sorted(decision.target_weights.items()) if abs(w) > 1e-4
    ) or "FLAT"
    print(
        f"[{_utc_now_str()}] eq=${equity:,.2f} day={decision.day_return:+.2%} "
        f"scale={decision.risk_scale:.2f} locked={decision.daily_locked} "
        f"targets=[{active_desc}] orders={len(planned)}"
    )

    failed_symbols: set[str] = set()
    for order in planned:
        if config.dry_run or client is None:
            print(
                f"[{_utc_now_str()}] DRY_RUN {order.action} {order.side} {order.qty} "
                f"{order.symbol} (~${order.est_notional:,.2f}) id={order.client_order_id}"
            )
            continue
        if order.symbol in failed_symbols:
            print(
                f"[{_utc_now_str()}] SKIP_SLICE {order.symbol} id={order.client_order_id} after prior error",
                file=sys.stderr,
            )
            continue
        try:
            accepted = client.submit_order(order)
            acc_o: dict[str, Any] = accepted.get("order") or {}
            acc_r: dict[str, Any] = accepted.get("receipt") or {}
            oid = acc_r.get("order_id") or acc_o.get("id") or ""
            print(
                f"[{_utc_now_str()}] LIVE {order.action} {order.side} {order.qty} "
                f"{order.symbol} (~${order.est_notional:,.2f}) id={order.client_order_id} "
                f"order={oid} status={acc_o.get('status') or 'accepted'}"
            )
        except Exception as exc:
            failed_symbols.add(order.symbol)
            print(f"[{_utc_now_str()}] ORDER_ERR {order.symbol} id={order.client_order_id}: {exc}", file=sys.stderr)

    if not config.dry_run:
        save_persisted_state(config.state_file, next_seq, risk_state)
    return next_seq


def main() -> int:
    config = load_runtime_config()
    seq, risk_state = load_persisted_state(config.state_file)
    feed = MarketDataFeed(config)
    sig_cache = SignalCache()
    client = None if config.dry_run else (PredictedClient(config.base_url, config.api_key) if config.api_key else None)
    mode = "DRY_RUN" if config.dry_run else "LIVE"
    print(
        f"Starting Cinderline Perps Desk ({mode}, commit8={config.commit8}, "
        f"symbols={len(config.symbols)}, poll={config.poll_interval_sec}s)"
    )
    while True:
        try:
            seq = run_cycle(config, feed, client, seq, risk_state, sig_cache)
        except Exception as exc:
            print(f"[{_utc_now_str()}] cycle error: {exc}", file=sys.stderr)
            if config.once:
                return 1
        if config.once:
            break
        time.sleep(config.poll_interval_sec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
