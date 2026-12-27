"""Safe predicted.gg REST client, precision rounding, slicing & order planner."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_DOWN
import json
import math
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from python.config import (
    ASSET_CLASS,
    COMMIT8_RE,
    InstrumentSpec,
    StrategyParams,
    TIME_IN_FORCE,
    USER_AGENT,
    get_instrument_spec,
)
from python.risk import PositionSnapshot


@dataclass(frozen=True)
class PlannedOrder:
    symbol: str
    side: str
    qty: str
    client_order_id: str
    action: str
    est_notional: float
    is_reducing: bool

    def to_request_body(self) -> dict[str, Any]:
        get_instrument_spec(self.symbol)
        return {
            "client_order_id": self.client_order_id,
            "symbol": self.symbol,
            "asset_class": ASSET_CLASS,
            "side": self.side,
            "type": "market",
            "qty": self.qty,
            "time_in_force": TIME_IN_FORCE,
        }


def quantize_qty(qty_float: float, spec: InstrumentSpec) -> Decimal:
    """Floor a positive quantity to the instrument's exact qty_increment."""
    if not math.isfinite(qty_float) or qty_float <= 0.0:
        return Decimal("0")
    steps = (Decimal(f"{qty_float:.12f}") / spec.qty_increment).to_integral_value(rounding=ROUND_DOWN)
    q = steps * spec.qty_increment
    return q if q >= spec.min_qty else Decimal("0")


def format_qty(qty_dec: Decimal, spec: InstrumentSpec) -> str:
    if qty_dec <= 0:
        return "0"
    return str(int(qty_dec)) if spec.qty_decimals == 0 else f"{qty_dec:.{spec.qty_decimals}f}"


def clean_exact_abs_qty(qty_text: str) -> str:
    """Normalize API position qty string to positive fixed-point decimal (never scientific)."""
    raw = qty_text.strip()
    if not raw:
        return "0"
    try:
        dec = Decimal(raw).copy_abs()
    except InvalidOperation:
        return "0"
    if not dec.is_finite() or dec <= 0:
        return "0"
    # Preserve exact precision while guaranteeing non-scientific fixed-point formatting
    return format(dec, "f")


def plan_orders(
    equity: float,
    positions: dict[str, PositionSnapshot],
    target_weights: dict[str, float],
    prices: dict[str, float],
    commit8: str,
    start_seq: int,
    params: StrategyParams,
    emergency_symbols: set[str] | None = None,
    open_order_symbols: set[str] | None = None,
) -> tuple[list[PlannedOrder], int]:
    """Plan strictly perp-only, close-before-flip, <=22% sliced, mf1-tagged orders."""
    if not COMMIT8_RE.match(commit8):
        raise ValueError(f"Invalid commit8: {commit8!r}")
    if not math.isfinite(equity) or equity <= 0.0:
        raise ValueError("Equity must be positive and finite")

    emerg = emergency_symbols or set()
    busy = open_order_symbols or set()
    max_slice_ntl = equity * params.max_order_equity_frac
    reducing_specs: list[tuple[str, str, str, str, float]] = []
    opening_specs: list[tuple[str, str, str, str, float]] = []

    for symbol in sorted(target_weights.keys()):
        spec = get_instrument_spec(symbol)
        if symbol in busy and symbol not in emerg:
            continue
        price = prices.get(symbol, 0.0)
        if not math.isfinite(price) or price <= 0.0:
            continue

        pos = positions.get(symbol, PositionSnapshot(symbol, 0.0, "0", price, price))
        cur_qty = pos.qty
        target_w = target_weights[symbol]
        target_ntl = target_w * equity
        cur_ntl = cur_qty * price

        # 1. Full close to flat OR safe close-before-flip (never cross zero in one order)
        is_flip = (cur_qty > 0.0 and target_w < 0.0) or (cur_qty < 0.0 and target_w > 0.0)
        if abs(target_w) <= 1e-9 or is_flip:
            if abs(cur_qty) > 0.0:
                close_str = clean_exact_abs_qty(pos.qty_text)
                if Decimal(close_str) > 0:
                    reducing_specs.append(
                        (symbol, "sell" if cur_qty > 0.0 else "buy", close_str, "close_for_flip" if is_flip else "close_flat", abs(cur_ntl))
                    )
            continue

        # 2. Same-side rebalance or opening from flat
        delta_ntl = target_ntl - cur_ntl
        is_opening = abs(cur_qty) <= 1e-12
        deadband = equity * (0.02 if (is_opening or symbol in emerg) else params.min_rebalance_delta_frac)
        if abs(delta_ntl) < deadband:
            continue

        is_reducing = abs(target_ntl) < abs(cur_ntl)
        order_side = "buy" if delta_ntl > 0.0 else "sell"

        if is_reducing:
            red_qty = min(abs(cur_qty), abs(delta_ntl) / price)
            rem_qty = abs(cur_qty) - red_qty
            if rem_qty < float(spec.min_qty) or rem_qty * price < 1.0:
                qty_str, est_ntl, action = clean_exact_abs_qty(pos.qty_text), abs(cur_ntl), "close_dust"
            else:
                q_dec = quantize_qty(red_qty, spec)
                if q_dec <= 0:
                    continue
                qty_str, est_ntl, action = format_qty(q_dec, spec), float(q_dec) * price, "reduce"
            reducing_specs.append((symbol, order_side, qty_str, action, est_ntl))
            continue

        # 3. Opening or adding: child-order slicing strictly <= 22% equity
        rem_ntl = abs(delta_ntl)
        while rem_ntl >= max(float(spec.min_qty) * price, 1.0):
            q_dec = quantize_qty(min(rem_ntl, max_slice_ntl) / price, spec)
            if q_dec <= 0:
                break
            act_ntl = float(q_dec) * price
            if act_ntl > max_slice_ntl + 1e-6:
                q_dec = quantize_qty((max_slice_ntl * 0.995) / price, spec)
                if q_dec <= 0:
                    break
                act_ntl = float(q_dec) * price
            opening_specs.append((symbol, order_side, format_qty(q_dec, spec), "open_slice" if is_opening else "add_slice", act_ntl))
            rem_ntl -= act_ntl
            if rem_ntl < equity * 0.03:
                break

    # Emit ALL reducing/closing orders BEFORE opening/adding orders with monotonic seq IDs
    seq = start_seq
    orders: list[PlannedOrder] = []
    for is_red, bucket in ((True, reducing_specs), (False, opening_specs)):
        for symbol, side, qty_str, action, est_ntl in bucket:
            seq += 1
            orders.append(PlannedOrder(symbol, side, qty_str, f"mf1.{commit8}.{seq}", action, est_ntl, is_red))
    return orders, seq


class PredictedClient:
    """Minimal stdlib REST client for predicted.gg paper trading API."""

    def __init__(self, base_url: str, api_key: str, timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = Request(
            f"{self.base_url}{path}",
            data=data,
            method="GET" if payload is None else "POST",
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_account(self) -> dict[str, Any]:
        return self._request("/v1/account")

    def get_positions(self) -> dict[str, PositionSnapshot]:
        out: dict[str, PositionSnapshot] = {}
        for item in self._request("/v1/positions").get("items", []):
            sym = str(item.get("symbol") or "")
            if not sym:
                continue
            qty_text = str(item.get("qty") or "0")
            avg = float(item.get("avg_cost") or 0.0)
            # Keep 0.0 when mark_price is absent so main.py falls back to live Hyperliquid price
            mark = float(item["mark_price"]) if item.get("mark_price") is not None else 0.0
            liq = float(item["liquidation_price"]) if item.get("liquidation_price") is not None else None
            out[sym] = PositionSnapshot(sym, float(qty_text), qty_text, avg, mark, liq)
        return out

    def get_open_order_symbols(self) -> set[str]:
        busy: set[str] = set()
        for item in self._request("/v1/orders?status=open&limit=100").get("items", []):
            if not str(item.get("client_order_id") or "").startswith("mf1:"):
                sym = str(item.get("symbol") or "")
                if sym:
                    busy.add(sym)
        return busy

    def submit_order(self, order: PlannedOrder, max_retries: int = 2) -> dict[str, Any]:
        body = order.to_request_body()
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                return self._request("/v1/orders", payload=body)
            except HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                if exc.code == 503 and attempt < max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    last_err = RuntimeError(f"HTTP 503 /v1/orders: {err_body[:300]}")
                    continue
                raise RuntimeError(f"HTTP {exc.code} /v1/orders: {err_body[:400]}") from exc
        assert last_err is not None
        raise last_err
