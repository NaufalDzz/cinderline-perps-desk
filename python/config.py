"""Configuration and instrument specifications for Cinderline Perps Desk."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re

ASSET_CLASS = "crypto"
TIME_IN_FORCE = "gtc"
USER_AGENT = "cinderline-perps-desk/1.0"
DEFAULT_API_URL = "https://api.predicted.gg"
HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$", re.IGNORECASE)


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    coin: str
    min_qty: Decimal
    qty_increment: Decimal
    qty_decimals: int


INSTRUMENT_SPECS: dict[str, InstrumentSpec] = {
    "BTC-PERP.HYPERLIQUID": InstrumentSpec(
        "BTC-PERP.HYPERLIQUID", "BTC", Decimal("0.00001"), Decimal("0.00001"), 5
    ),
    "ETH-PERP.HYPERLIQUID": InstrumentSpec(
        "ETH-PERP.HYPERLIQUID", "ETH", Decimal("0.0001"), Decimal("0.0001"), 4
    ),
    "SOL-PERP.HYPERLIQUID": InstrumentSpec(
        "SOL-PERP.HYPERLIQUID", "SOL", Decimal("0.01"), Decimal("0.01"), 2
    ),
    "ZEC-PERP.HYPERLIQUID": InstrumentSpec(
        "ZEC-PERP.HYPERLIQUID", "ZEC", Decimal("0.01"), Decimal("0.01"), 2
    ),
    "HYPE-PERP.HYPERLIQUID": InstrumentSpec(
        "HYPE-PERP.HYPERLIQUID", "HYPE", Decimal("0.01"), Decimal("0.01"), 2
    ),
    "XRP-PERP.HYPERLIQUID": InstrumentSpec(
        "XRP-PERP.HYPERLIQUID", "XRP", Decimal("1"), Decimal("1"), 0
    ),
    "NEAR-PERP.HYPERLIQUID": InstrumentSpec(
        "NEAR-PERP.HYPERLIQUID", "NEAR", Decimal("0.1"), Decimal("0.1"), 1
    ),
}

DEFAULT_SYMBOLS: tuple[str, ...] = tuple(INSTRUMENT_SPECS.keys())


@dataclass(frozen=True)
class StrategyParams:
    # Regime-Dual Signal: Persistent 4h/1h Macro Trend (high ER) + Range Stretch Reversal (low ER)
    macro_ema_fast_hours: int = 16                  # 4h EMA(4) equivalent
    macro_ema_slow_hours: int = 60                  # 4h EMA(15) equivalent
    macro_entry_z: float = 0.50                     # Entry ATR-normalized EMA spread
    macro_exit_z: float = -0.35                     # Patient macro reversal exit
    min_regime_4h_entry: float = 0.15               # 4h aggregated trend alignment gate
    efficiency_lookback_hours: int = 48             # Multi-day Kaufman ER regime classifier
    er_trend_min: float = 0.45                      # >3 sigma persistent trend threshold
    er_mr_max: float = 0.32                         # Choppy / range-bound regime threshold
    trend_max_chase_z: float = 2.00                 # Anti-overextension guard on trend entries
    mr_ema_hours: int = 24                          # Mean-reversion anchor EMA
    mr_entry_z: float = 1.44                        # Vol-normalized stretch entry threshold
    mr_max_z: float = 3.00                          # Upper waterfall cap (blocks falling knives)
    mr_exit_z: float = 0.05                         # Revert past anchor to exit
    mr_abort_er: float = 0.40                       # Breakout abort if chop turns directional
    mr_short_er_hours: int = 16                     # Short-horizon V-turn / breakout ER window
    mr_short_er_max: float = 0.62                   # V-reversal short-horizon breakout veto
    mr_max_against_macro: float = 2.20              # Anti-waterfall macro trend cap on TS-MR
    mr_cs_entry_z: float = 1.40                     # Cross-sectional relative stretch entry
    mr_cs_min_ts_z: float = 0.50                    # Minimum own-EMA stretch for CS-MR
    mr_cs_max_against_macro: float = 1.15           # Macro cap for CS peer-outlier fades
    fast_veto_z: float = 2.00                       # 15m sharp counter-move veto on trend entries
    incumbency_rank_bonus: float = 0.55             # Unified ranking priority for held positions
    max_positions: int = 4                          # Diversify across top <=4 high-conviction setups
    funding_penalty_start_hourly: float = 0.00010   # 0.01%/hr adverse funding penalty
    funding_max_vol_share: float = 0.24             # Allow 0.02%/hr BTC, block 0.03-0.05%/hr

    # MPPM(gamma=10) Vol-Targeted Risk & Sizing (tight correlated net cap)
    target_daily_vol: float = 0.0108                # ~1.1%/day vol target (wide ±20% plateau)
    max_symbol_weight: float = 0.35                 # <= 35% equity per symbol
    max_gross_leverage: float = 1.40                # Far from 5x liquidation
    max_net_leverage: float = 0.72                  # Bounds correlated systemic shocks
    min_rebalance_delta_frac: float = 0.22          # Low-turnover anti-churn deadband
    max_order_equity_frac: float = 0.22             # Strictly under predicted.gg 25% cap

    # Per-position vol-floored ATR stops + cooldown
    atr_initial_stop_mult: float = 4.4
    atr_trail_stop_mult: float = 4.4
    atr_tight_trail_mult: float = 3.2
    atr_tighten_profit_mult: float = 4.0
    stop_cooldown_sec: int = 4 * 3600

    # Smooth Continuous UTC-Day MPPM Shield (resets 00:00 UTC, zero magic constants)
    daily_soft_loss_start: float = -0.0065          # Linear risk taper starts at -0.65%
    daily_soft_loss_end: float = -0.0135            # Reaches soft scale smoothly at -1.35%
    daily_soft_loss_scale: float = 0.35             # Minimum scale before hard breaker
    daily_hard_loss_limit: float = -0.0145          # Flatten until 00:00 UTC on tail shock
    profit_lock_t1_peak: float = 0.0180             # >= +1.8% peak -> trail peak by 0.55%
    profit_lock_t1_trail: float = 0.0055
    profit_lock_t1_scale: float = 1.00
    profit_lock_t2_peak: float = 0.0280             # >= +2.8% peak -> trail 0.40% & scale 0.50x
    profit_lock_t2_trail: float = 0.0040
    profit_lock_t2_scale: float = 0.50

    # Liquidation proximity guard (25% buffer from mark to liquidation_price)
    liquidation_buffer_frac: float = 0.25


@dataclass
class RuntimeConfig:
    base_url: str
    api_key: str
    commit8: str
    symbols: list[str]
    poll_interval_sec: int = 60
    dry_run: bool = False
    once: bool = False
    state_file: Path = Path("cinderline_state.json")
    price_feed_url: str = ""
    reference_prices: dict[str, float] = field(default_factory=dict)
    reference_price: float | None = None
    use_public_prices: bool = True
    params: StrategyParams = field(default_factory=StrategyParams)


def is_allowed_perp(symbol: str) -> bool:
    return symbol in INSTRUMENT_SPECS


def get_instrument_spec(symbol: str) -> InstrumentSpec:
    spec = INSTRUMENT_SPECS.get(symbol)
    if spec is None:
        raise ValueError(f"Symbol {symbol!r} is not an allowed Hyperliquid perpetual")
    return spec


def load_api_key(require_key: bool = True) -> str:
    """Read CT_API_KEY from env or JSON file at CT_CREDENTIALS_FILE (api_key field)."""
    env_key = os.environ.get("CT_API_KEY", "").strip()
    if env_key:
        return env_key
    cred_path = os.environ.get("CT_CREDENTIALS_FILE", "").strip()
    if cred_path:
        doc = json.loads(Path(cred_path).read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise RuntimeError("CT_CREDENTIALS_FILE must contain a JSON object")
        key = str(doc.get("api_key") or "").strip()
        if key:
            return key
        raise RuntimeError("CT_CREDENTIALS_FILE is missing a non-empty 'api_key' field")
    if require_key:
        raise RuntimeError("Set CT_API_KEY or CT_CREDENTIALS_FILE to authenticate")
    return ""


def parse_reference_prices(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    text = raw.strip()
    if not text:
        return out
    if text.startswith("{"):
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            for key, val in parsed.items():
                num = float(val)
                if math.isfinite(num) and num > 0.0:
                    out[str(key).strip()] = num
        return out
    for pair in text.split(","):
        if "=" not in pair:
            continue
        sym, val = pair.split("=", 1)
        num = float(val.strip())
        if sym.strip() and math.isfinite(num) and num > 0.0:
            out[sym.strip()] = num
    return out


def load_runtime_config() -> RuntimeConfig:
    base_url = (
        os.environ.get("PREDICTED_API_URL", "").strip()
        or os.environ.get("CT_API_URL", "").strip()
        or DEFAULT_API_URL
    )
    dry_run = os.environ.get("DRY_RUN", "").strip() in {"1", "true", "TRUE", "yes"}
    once = os.environ.get("ONCE", "").strip() in {"1", "true", "TRUE", "yes"}
    api_key = load_api_key(require_key=not dry_run)

    commit8 = os.environ.get("RACE_COMMIT8", "").strip().lower()
    if not COMMIT8_RE.match(commit8):
        if dry_run and not commit8:
            commit8 = "00000000"
        else:
            raise RuntimeError("RACE_COMMIT8 must be exactly 8 hex characters")

    raw_syms = os.environ.get("TRADE_SYMBOLS", "").strip()
    symbols = [s.strip() for s in raw_syms.split(",") if s.strip()] if raw_syms else list(DEFAULT_SYMBOLS)
    for sym in symbols:
        get_instrument_spec(sym)

    poll_interval_sec = max(10, int(os.environ.get("POLL_INTERVAL_SEC", "60")))
    state_file = Path(os.environ.get("STATE_FILE", "cinderline_state.json"))
    price_feed_url = os.environ.get("PRICE_FEED_URL", "").strip()
    ref_raw = os.environ.get("REFERENCE_PRICES", "").strip()
    reference_prices = parse_reference_prices(ref_raw)
    ref_single_raw = os.environ.get("REFERENCE_PRICE", "").strip()
    reference_price = float(ref_single_raw) if ref_single_raw else None
    if reference_price is not None and (not math.isfinite(reference_price) or reference_price <= 0.0):
        raise RuntimeError("REFERENCE_PRICE must be a positive finite number")
    use_public_prices = not (price_feed_url or ref_raw or ref_single_raw)

    return RuntimeConfig(
        base_url=base_url,
        api_key=api_key,
        commit8=commit8,
        symbols=symbols,
        poll_interval_sec=poll_interval_sec,
        dry_run=dry_run,
        once=once,
        state_file=state_file,
        price_feed_url=price_feed_url,
        reference_prices=reference_prices,
        reference_price=reference_price,
        use_public_prices=use_public_prices,
    )
