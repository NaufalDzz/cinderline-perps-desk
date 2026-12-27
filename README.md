# Cinderline Perps Desk (`predicted-perps-week-01`)

[![make.fun · predicted-perps-week-01](https://make.fun/badge/predicted-perps-week-01.svg)](https://make.fun/bounty/predicted-perps-week-01?utm_source=github&utm_medium=readme&utm_campaign=predicted-perps-week-01)
[![rank](https://make.fun/badge/predicted-perps-week-01/NaufalDzz/cinderline-perps-desk/rank.svg)](https://make.fun/bounty/predicted-perps-week-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=predicted-perps-week-01)
[![reward](https://make.fun/badge/predicted-perps-week-01/NaufalDzz/cinderline-perps-desk/reward.svg)](https://make.fun/bounty/predicted-perps-week-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=predicted-perps-week-01)

Autonomous crypto perpetuals trading strategy built for **predicted-perps-week-01** (Witnessed Ghost League), engineered to maximize annualized **MPPM($\gamma = 10$)** (`365` periods/year) with tight drawdown control, broad parameter stability, organic fill coverage (`15–25` fills/7d), and zero liquidations. Pure Python 3.13 standard library only (zero third-party dependencies).

## Architecture

- [`main.py`](main.py): Offline deterministic sandbox entrypoint (`python3 -P -s /bot/main.py`) copying `/bot/PREDICTED.json` to `/output/PREDICTED.json` (2-run byte-identical, zero network, `env_secrets: false`).
- [`python/config.py`](python/config.py): Exact specs (`min_qty`, `qty_increment`) for all 7 Hyperliquid perpetuals (`BTC`, `ETH`, `SOL`, `ZEC`, `HYPE`, `XRP`, `NEAR`), all strategy/risk parameters (zero hardcoded magic constants), and credential loading via `CT_API_KEY` or `CT_CREDENTIALS_FILE`.
- [`python/market_data.py`](python/market_data.py): Immediate warm-up Hyperliquid feed (`metaAndAssetCtxs`, `allMids`, `candleSnapshot` for completed 1h & 15m bars) with per-symbol fault isolation, stale-bucket retry guard, strict OHLC sanity validation, and `PRICE_FEED_URL` / `REFERENCE_PRICES` overrides.
- [`python/signals.py`](python/signals.py): 100% causal **Regime-Dual Hysteresis Engine** on completed 1h/4h/15m bars (`c1h[-120:]`):
  - **Persistent Trend Sleeve (`ER_48h >= 0.45`)**: 4h/1h macro `EMA(16/60)` alignment + 72h cross-sectional relative strength + anti-chase guard (`< 2.0 sigma`) + 15m reversal veto.
  - **Range / Liquidation-Sweep Stretch Reversal Sleeve (`ER_48h <= 0.32`)**: Combines own-EMA stretch (`|z_e24| >= 1.44`) and cross-sectional peer stretch (`|cs_z24| >= 1.40` with minimum own stretch `>= 0.50`) holding with hysteresis until reversion across anchor, protected by upper waterfall cap (`mr_max_z = 3.0`), 16h V-reversal breakout veto (`mr_short_er_max = 0.62`), and anti-macro guard.
  - **Ambiguous Regime Dead-Zone (`0.32 < ER_48h < 0.45`)**: Stays flat to avoid fakeout chop; vol-normalized funding carry filter blocks toxic spikes (`> 24%` daily vol share) while passing normal `0.02%/hr` BTC carry; signal ATR separated from vol-floored stop ATR.
- [`python/risk.py`](python/risk.py): **MPPM($\gamma = 10$) Risk & Unified Sizing Engine**:
  - Unified candidate ranking across held and new setups using `incumbency_rank_bonus`, inverse-volatility sizing (`target_daily_vol=1.08%`, `<= 4` slots, `<= 35%` per symbol, `<= 1.40x` gross, `<= 0.72x` net directional cap).
  - Vol-floored ATR stops (`4.4 ATR`, tightening to `3.2 ATR` after `+4.0 ATR` profit) + 4h cooldown + 25% liquidation-proximity guard.
  - **Smooth Continuous UTC-Day MPPM Shield (`00:00 UTC` reset)**: Linearly tapers risk scale from `-0.65%` (`1.00x`) to `-1.35%` (`0.35x`, actively reducing held legs) with hard flatten at `-1.45%`, plus wide profit-lock ratchets at `+1.8%` (`0.55%` trail) and `+2.8%` (`0.40%` trail & `0.50x` scale).
- [`python/execution.py`](python/execution.py): Predicted.gg REST client (`User-Agent: cinderline-perps-desk/1.0`), strict `*-PERP.HYPERLIQUID` allowlist (`asset_class: "crypto"`), fixed-point `Decimal` rounding (no scientific notation), safe close-before-flip, reducing-first order priority (closes/reductions always emitted & numbered before opens/adds), child-order slicing `<= 22%` equity, pending-order guard, transient 503 idempotent retry, and 100% `mf1.<commit8>.<seq>` tagging.
- [`python/mppm.py`](python/mppm.py), [`python/regimes.py`](python/regimes.py), [`python/backtest.py`](python/backtest.py): Exact `MPPM(gamma=10)` / `MPPM(gamma=3)` / `max_drawdown` / `-100` liquidation-floor scorer, strict next-bar-open causal walk-forward backtester (1x = 6 bps/side & 2x = 12 bps/side), and 12 blind synthetic Monte Carlo regimes.
- [`python/bind.py`](python/bind.py) & [`python/main.py`](python/main.py): Bind helper and live runner (`DRY_RUN=1` uses synthetic flat `$100k` account with zero network/state writes; `ONCE=1` returns non-zero on error; filters stray non-perp positions; per-symbol slice error short-circuit).

## Walk-Forward & Stress Results (Strict Next-Bar-Open)

| Split / Suite | 1x (6 bps/side) MPPM10 | 2x (12 bps/side) MPPM10 | 1x Return | 1x MaxDD | Fills | Liqs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real 1h IS (d1–7) | `+0.747` | `+0.684` | `+1.25%` | `0.50%` | `15` | `0` |
| Real 1h OOS (d8–14) | `+0.879` | `+0.779` | `+2.03%` | `1.23%` | `25` | `0` |
| Real 1h ALL (14d) | `+0.886` | `+0.796` | `+3.30%` | `1.23%` | `40` | `0` |
| Real 15m OOS (7d) | `+0.925` | `+0.824` | `+2.14%` | `1.30%` | `25` | `0` |
| 12 Blind Synthetic Regimes (mean / median) | `+0.474` / `+0.707` (`9/12`) | `+0.298` / `+0.565` (`7/12`) | — | `5.06%` worst | — | `0` |

## Verification

```bash
python3 -P -s -m unittest discover -s tests -v
python3 -P -s python/backtest.py
DRY_RUN=1 ONCE=1 RACE_COMMIT8=00000000 python3 -P -s python/main.py
```

Live execution (reading key cleanly from JSON file):

```bash
CT_CREDENTIALS_FILE=/path/to/creds.json RACE_COMMIT8=<commit8> STATE_FILE=/path/to/state.json python3 -P -s python/main.py
```

## License

MIT License — see [`LICENSE`](LICENSE).
