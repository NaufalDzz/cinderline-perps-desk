"""12 deterministic blind synthetic multi-asset crypto regimes for stress testing."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from python.config import DEFAULT_SYMBOLS
from python.market_data import Candle

BASE_PRICES: dict[str, float] = {
    "BTC-PERP.HYPERLIQUID": 50000.0,
    "ETH-PERP.HYPERLIQUID": 1600.0,
    "SOL-PERP.HYPERLIQUID": 60.0,
    "ZEC-PERP.HYPERLIQUID": 750.0,
    "HYPE-PERP.HYPERLIQUID": 68.0,
    "XRP-PERP.HYPERLIQUID": 0.80,
    "NEAR-PERP.HYPERLIQUID": 2.30,
}

BASE_VOL_1H: dict[str, float] = {
    "BTC-PERP.HYPERLIQUID": 0.0060,
    "ETH-PERP.HYPERLIQUID": 0.0070,
    "SOL-PERP.HYPERLIQUID": 0.0080,
    "ZEC-PERP.HYPERLIQUID": 0.0130,
    "HYPE-PERP.HYPERLIQUID": 0.0085,
    "XRP-PERP.HYPERLIQUID": 0.0065,
    "NEAR-PERP.HYPERLIQUID": 0.0090,
}


@dataclass(frozen=True)
class SyntheticRegime:
    name: str
    candles_1h: dict[str, list[Candle]]
    funding_1h: dict[str, list[float]]
    score_start_idx: int


def _make_bar(t_ms: int, prev_close: float, ret: float, vol_1h: float, rng: random.Random) -> Candle:
    close = max(prev_close * math.exp(ret), 1e-6)
    wick_hi = abs(rng.gauss(0.0, vol_1h * 0.55))
    wick_lo = abs(rng.gauss(0.0, vol_1h * 0.55))
    high = max(prev_close, close) * (1.0 + wick_hi)
    low = max(1e-6, min(prev_close, close) * (1.0 - wick_lo))
    vol = 1000.0 * (1.0 + abs(ret) / max(vol_1h, 1e-4))
    return Candle(t_ms=t_ms, close_ms=t_ms + 3_599_999, open=prev_close, high=high, low=low, close=close, volume=vol)


def _generate_regime(name: str, seed: int, total_bars: int = 240, warmup: int = 72) -> SyntheticRegime:
    rng = random.Random(seed)
    start_ms = 1_798_000_000_000 - (1_798_000_000_000 % 3_600_000)
    candles: dict[str, list[Candle]] = {sym: [] for sym in DEFAULT_SYMBOLS}
    funding: dict[str, list[float]] = {sym: [] for sym in DEFAULT_SYMBOLS}
    prices = dict(BASE_PRICES)
    # Per-coin dispersion biases for dispersion/pairs regimes
    disp_bias = {
        "BTC-PERP.HYPERLIQUID": 0.0002,
        "ETH-PERP.HYPERLIQUID": 0.0003,
        "SOL-PERP.HYPERLIQUID": -0.0008,
        "ZEC-PERP.HYPERLIQUID": 0.0014,
        "HYPE-PERP.HYPERLIQUID": 0.0011,
        "XRP-PERP.HYPERLIQUID": -0.0002,
        "NEAR-PERP.HYPERLIQUID": -0.0013,
    }
    mkt_level = 0.0
    for idx in range(total_bars):
        t_ms = start_ms + idx * 3_600_000
        in_race = idx >= warmup
        race_i = idx - warmup
        race_n = max(1, total_bars - warmup)
        frac = race_i / race_n if in_race else 0.0

        z_mkt = rng.gauss(0.0, 1.0)
        mkt_drift = 0.0
        vol_mult = 1.0
        fund_base = 0.0000125

        if in_race:
            if name == "01_bull_trend":
                mkt_drift = 0.0013
                vol_mult = 0.90
                fund_base = 0.00002
            elif name == "02_bear_crash":
                mkt_drift = -0.0016
                vol_mult = 1.25
                fund_base = -0.00002
            elif name == "03_violent_chop":
                # Mean-reverting whipsaw: pulls sharply back toward zero every few hours
                mkt_drift = -0.28 * mkt_level
                vol_mult = 1.65
                fund_base = 0.00001
            elif name == "04_flash_crash":
                mkt_drift = 0.0006
                if race_i in (58, 59):
                    mkt_drift = -0.085
                    vol_mult = 2.8
                elif race_i in (60, 61, 62):
                    mkt_drift = 0.025
                    vol_mult = 1.8
            elif name == "05_v_reversal":
                mkt_drift = -0.0024 if frac < 0.42 else 0.0026
                vol_mult = 1.15
                fund_base = -0.00003 if frac < 0.42 else 0.00003
            elif name == "06_funding_squeeze":
                mkt_drift = 0.0009
                vol_mult = 0.95
                fund_base = 0.00032  # Extreme adverse funding against crowded longs
            elif name == "07_dispersion_pairs":
                mkt_drift = 0.0
                vol_mult = 0.95
            elif name == "08_slow_bleed":
                mkt_drift = -0.00075
                vol_mult = 0.75
                fund_base = -0.00001
            elif name == "09_vol_breakout":
                if frac < 0.45:
                    mkt_drift = -0.20 * mkt_level
                    vol_mult = 0.35
                else:
                    mkt_drift = 0.0022
                    vol_mult = 1.35
            elif name == "10_double_fakeout":
                cycle = (race_i % 48) / 48.0
                mkt_drift = 0.0030 if cycle < 0.25 else (-0.0032 if cycle < 0.55 else 0.0002)
                vol_mult = 1.20
            elif name == "11_regime_flip":
                mkt_drift = 0.0018 if frac < 0.50 else -0.0021
                vol_mult = 1.10
            elif name == "12_panic_cascade":
                if 36 <= race_i <= 64:
                    mkt_drift = -0.0055
                    vol_mult = 2.40
                    fund_base = -0.00030
                else:
                    mkt_drift = -0.0003
                    vol_mult = 1.30
                    fund_base = -0.00004
        else:
            # Neutral mild warm-up bars
            mkt_drift = 0.0001 * math.sin(idx / 12.0)

        mkt_ret = mkt_drift + 0.0045 * vol_mult * z_mkt
        mkt_level = 0.92 * mkt_level + mkt_ret

        for sym in DEFAULT_SYMBOLS:
            v1h = BASE_VOL_1H[sym] * vol_mult
            z_idio = rng.gauss(0.0, 1.0)
            beta = 0.85 if sym != "ZEC-PERP.HYPERLIQUID" else 0.70
            idio_drift = disp_bias[sym] if (in_race and name == "07_dispersion_pairs") else 0.0
            if in_race and name == "01_bull_trend":
                idio_drift = 0.3 * max(0.0, disp_bias[sym])
            ret = beta * mkt_ret + idio_drift + 0.55 * v1h * z_idio
            bar = _make_bar(t_ms, prices[sym], ret, v1h, rng)
            candles[sym].append(bar)
            prices[sym] = bar.close
            funding[sym].append(fund_base + rng.gauss(0.0, 0.000005))

    return SyntheticRegime(name=name, candles_1h=candles, funding_1h=funding, score_start_idx=warmup)


REGIME_NAMES: tuple[str, ...] = (
    "01_bull_trend",
    "02_bear_crash",
    "03_violent_chop",
    "04_flash_crash",
    "05_v_reversal",
    "06_funding_squeeze",
    "07_dispersion_pairs",
    "08_slow_bleed",
    "09_vol_breakout",
    "10_double_fakeout",
    "11_regime_flip",
    "12_panic_cascade",
)


def build_all_regimes(base_seed: int = 20261227) -> list[SyntheticRegime]:
    return [_generate_regime(name, seed=base_seed + idx * 97) for idx, name in enumerate(REGIME_NAMES)]
