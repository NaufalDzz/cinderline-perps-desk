"""Live and offline market data ingestion for Hyperliquid perpetuals."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import sys
import time
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from python.config import HYPERLIQUID_INFO_URL, INSTRUMENT_SPECS, RuntimeConfig, USER_AGENT, get_instrument_spec


@dataclass(frozen=True)
class Candle:
    t_ms: int
    close_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class AssetContext:
    symbol: str
    coin: str
    mark_price: float
    mid_price: float
    funding_hourly: float = 0.0
    open_interest_usd: float = 0.0
    day_notional_volume: float = 0.0


@dataclass
class MarketSnapshot:
    as_of_ms: int
    contexts: dict[str, AssetContext] = field(default_factory=dict)
    candles_1h: dict[str, list[Candle]] = field(default_factory=dict)
    candles_15m: dict[str, list[Candle]] = field(default_factory=dict)


def http_json(url: str, payload: Any = None, timeout: int = 15) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(
        url,
        data=data,
        method="GET" if payload is None else "POST",
        headers={"Accept": "application/json", "Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_candle_row(row: dict[str, Any]) -> Candle | None:
    try:
        t_ms, close_ms = int(row["t"]), int(row.get("T", row["t"]))
        o, h, l, c = float(row["o"]), float(row["h"]), float(row["l"]), float(row["c"])
        v = float(row.get("v", 0.0))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(x) for x in (o, h, l, c, v)) or o <= 0.0 or h <= 0.0 or l <= 0.0 or c <= 0.0 or h < l:
        return None
    return Candle(t_ms, close_ms, o, h, l, c, max(0.0, v))


def normalize_closed_candles(rows: list[dict[str, Any]], now_ms: int) -> list[Candle]:
    """Deduplicate, sort ascending, and keep strictly closed candles (close_ms <= now_ms)."""
    by_t: dict[int, Candle] = {}
    for row in rows:
        candle = parse_candle_row(row)
        if candle is not None and candle.close_ms <= now_ms:
            by_t[candle.t_ms] = candle
    return [by_t[k] for k in sorted(by_t)]


def aggregate_4h_candles(candles_1h: list[Candle]) -> list[Candle]:
    """Causally aggregate completed 1h candles into 4h blocks anchored at the latest bar."""
    n = len(candles_1h)
    if n < 4:
        return []
    return [
        Candle(
            chunk[0].t_ms, chunk[-1].close_ms, chunk[0].open,
            max(c.high for c in chunk), min(c.low for c in chunk),
            chunk[-1].close, sum(c.volume for c in chunk),
        )
        for i in range(n % 4, n, 4)
        for chunk in (candles_1h[i : i + 4],)
    ]


def fetch_hyperliquid_mids(symbols: list[str]) -> dict[str, float]:
    raw = http_json(HYPERLIQUID_INFO_URL, {"type": "allMids"})
    if not isinstance(raw, dict):
        return {}
    prices: dict[str, float] = {}
    for sym in symbols:
        val = raw.get(get_instrument_spec(sym).coin)
        if val is not None:
            mid = float(val)
            if math.isfinite(mid) and mid > 0.0:
                prices[sym] = mid
    return prices


def fetch_hyperliquid_contexts(symbols: list[str]) -> dict[str, AssetContext]:
    """Fetch mark/mid prices, hourly funding, OI, and 24h volume via metaAndAssetCtxs."""
    payload = http_json(HYPERLIQUID_INFO_URL, {"type": "metaAndAssetCtxs"})
    if not isinstance(payload, list) or len(payload) < 2:
        raise RuntimeError("Unexpected metaAndAssetCtxs payload")
    by_coin = {
        meta["name"]: ctx
        for meta, ctx in zip(payload[0].get("universe", []), payload[1])
        if isinstance(meta, dict) and isinstance(meta.get("name"), str) and isinstance(ctx, dict)
    }
    mids_fb: dict[str, float] | None = None
    out: dict[str, AssetContext] = {}
    for sym in symbols:
        spec = get_instrument_spec(sym)
        ctx = by_coin.get(spec.coin)
        if ctx is None:
            if mids_fb is None:
                mids_fb = fetch_hyperliquid_mids(symbols)
            mid = mids_fb.get(sym)
            if mid:
                out[sym] = AssetContext(sym, spec.coin, mid, mid)
            continue
        mark = float(ctx.get("markPx") or 0.0)
        mid = float(ctx.get("midPx") or mark)
        mark = mark if (math.isfinite(mark) and mark > 0.0) else mid
        mid = mid if (math.isfinite(mid) and mid > 0.0) else mark
        if not (math.isfinite(mark) and mark > 0.0):
            continue
        funding = float(ctx.get("funding") or 0.0)
        oi_units = float(ctx.get("openInterest") or 0.0)
        vol_usd = float(ctx.get("dayNtlVlm") or 0.0)
        out[sym] = AssetContext(
            symbol=sym,
            coin=spec.coin,
            mark_price=mark,
            mid_price=mid,
            funding_hourly=funding if math.isfinite(funding) else 0.0,
            open_interest_usd=oi_units * mark if math.isfinite(oi_units) and oi_units > 0.0 else 0.0,
            day_notional_volume=vol_usd if math.isfinite(vol_usd) and vol_usd >= 0.0 else 0.0,
        )
    return out


def fetch_hyperliquid_candles(coin: str, interval: str, lookback_bars: int, now_ms: int) -> list[Candle]:
    step_ms = 900_000 if interval == "15m" else 3_600_000
    req = {"coin": coin, "interval": interval, "startTime": now_ms - (lookback_bars + 3) * step_ms, "endTime": now_ms}
    rows = http_json(HYPERLIQUID_INFO_URL, {"type": "candleSnapshot", "req": req})
    return normalize_closed_candles(rows, now_ms=now_ms) if isinstance(rows, list) else []


def _fetch_override_price(config: RuntimeConfig, symbol: str) -> float | None:
    if config.price_feed_url:
        doc = http_json(config.price_feed_url.replace("{symbol}", quote(symbol, safe="")))
        if isinstance(doc, dict):
            raw = doc.get(symbol) or doc.get("mid") or doc.get("last") or doc.get("price") or doc.get("bid")
            if raw is not None:
                val = float(raw)
                if math.isfinite(val) and val > 0.0:
                    return val
    return config.reference_prices.get(symbol, config.reference_price)


class MarketDataFeed:
    """Live market data manager with immediate Hyperliquid warm-up and candle caching."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._candles_1h: dict[str, list[Candle]] = {}
        self._candles_15m: dict[str, list[Candle]] = {}
        self._last_1h_bucket = -1
        self._last_15m_bucket = -1

    def fetch_snapshot(self, now_ms: int | None = None) -> MarketSnapshot:
        ts_ms = int(time.time() * 1000) if now_ms is None else now_ms
        contexts: dict[str, AssetContext] = {}
        if self.config.use_public_prices:
            try:
                contexts = fetch_hyperliquid_contexts(self.config.symbols)
            except Exception:
                for sym, mid in fetch_hyperliquid_mids(self.config.symbols).items():
                    contexts[sym] = AssetContext(sym, INSTRUMENT_SPECS[sym].coin, mid, mid)
            self._refresh_candles_if_due(ts_ms)
        else:
            for sym in self.config.symbols:
                price = _fetch_override_price(self.config, sym)
                if price is not None:
                    contexts[sym] = AssetContext(sym, INSTRUMENT_SPECS[sym].coin, price, price)
                    self._append_synthetic_bar(sym, price, ts_ms)
        return MarketSnapshot(
            as_of_ms=ts_ms,
            contexts=contexts,
            candles_1h={s: list(self._candles_1h.get(s, [])) for s in self.config.symbols},
            candles_15m={s: list(self._candles_15m.get(s, [])) for s in self.config.symbols},
        )

    def _refresh_candles_if_due(self, now_ms: int) -> None:
        for interval, step_ms, limit, store, attr in (
            ("1h", 3_600_000, 120, self._candles_1h, "_last_1h_bucket"),
            ("15m", 900_000, 96, self._candles_15m, "_last_15m_bucket"),
        ):
            bucket = now_ms // step_ms
            if bucket == getattr(self, attr) and len(store) >= len(self.config.symbols):
                continue
            expected_close_ms = bucket * step_ms - 1
            all_fresh = True
            for sym in self.config.symbols:
                cached = store.get(sym)
                if cached and cached[-1].close_ms >= expected_close_ms:
                    continue
                try:
                    bars = fetch_hyperliquid_candles(INSTRUMENT_SPECS[sym].coin, interval, limit, now_ms)
                    if bars:
                        store[sym] = bars[-limit:]
                except Exception as exc:
                    print(f"candleSnapshot warning ({sym} {interval}): {exc}", file=sys.stderr)
                cur = store.get(sym)
                if not cur or cur[-1].close_ms < expected_close_ms:
                    all_fresh = False
            if all_fresh:
                setattr(self, attr, bucket)

    def _append_synthetic_bar(self, symbol: str, price: float, now_ms: int) -> None:
        for store, step_ms in ((self._candles_15m, 900_000), (self._candles_1h, 3_600_000)):
            bars = store.setdefault(symbol, [])
            bucket = (now_ms // step_ms) * step_ms
            if bars and bars[-1].t_ms == bucket:
                p = bars[-1]
                bars[-1] = Candle(bucket, bucket + step_ms - 1, p.open, max(p.high, price), min(p.low, price), price, p.volume)
            else:
                bars.append(Candle(bucket, bucket + step_ms - 1, price, price, price, price, 0.0))
                if len(bars) > 120:
                    del bars[:-120]
