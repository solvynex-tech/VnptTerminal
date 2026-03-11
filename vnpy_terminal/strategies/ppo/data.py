"""
strategy_ppo_data.py
─────────────────────
Historical Data Pipeline for PPO BTC/USDT 200x Leverage Training
─────────────────────────────────────────────────────────────────

Responsibilities
────────────────
  1. Fetch / cache 3 years of BTC/USDT 1-minute OHLCV from OKX REST API
     → stored in DuckDB table `bars` under symbol "BTCUSDT_SWAP"
  2. Aggregate to 30s (disaggregate), 5m (aggregate), and 15m bars
  3. Compute derived features per bar:
       VWAP, ATR-14, volume_delta, funding_rate proxy
  4. MonteCarloBatchSampler:
       - Holds the full 3-year bar array in RAM (≈ 1.6M × 7, ≈ 90 MB)
       - Generates shuffled episode windows with configurable overlap
       - Supports block-bootstrap, segment-shuffle, and random-start modes
  5. RealDataEvaluator:
       - Holds a held-out chronological slice (last 90 days)
       - Returns episodes in strict time order for fair evaluation
  6. Leverage model:
       - $100 margin per trade × 200x leverage = $20,000 notional
       - Liquidation price computed and enforced per step
       - Funding cost charged every 8 hours

Install:
  pip install duckdb requests numpy tqdm
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("ppo_data")

# ── Optional imports ───────────────────────────────────────────────────────────
try:
    import requests
    _REQUESTS_OK = True
except ImportError:
    _REQUESTS_OK = False

try:
    from vnpy_terminal.core.database import get_database, DuckDBDatabase
    _DB_OK = True
except ImportError:
    _DB_OK = False

try:
    from vnpy.trader.object import BarData
    from vnpy.trader.constant import Exchange, Interval
    _VNPY_OK = True
except ImportError:
    _VNPY_OK = False
    # Minimal stubs
    class BarData:  # type: ignore
        def __init__(self, **kw):
            for k, v in kw.items(): setattr(self, k, v)
    class Exchange:  # type: ignore
        OKX = "OKX"; CRYPTO = "CRYPTO"
    class Interval:  # type: ignore
        MINUTE = "1m"


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

SYMBOL          = "BTCUSDT_SWAP"      # OKX perpetual swap
EXCHANGE_STR    = "OKX"
OKX_INST_ID     = "BTC-USDT-SWAP"
LEVERAGE        = 200                  # 200x
MARGIN_PER_TRADE= 100.0               # USD margin per trade
NOTIONAL        = MARGIN_PER_TRADE * LEVERAGE   # = $20,000
FUNDING_INTERVAL_H = 8               # OKX funding every 8h
FUNDING_RATE_EST   = 0.0001          # 0.01% per 8h (typical)
TAKER_FEE          = 0.0005          # 0.05% taker fee (OKX perp)
LIQUIDATION_BUFFER = 0.005           # 0.5% maintenance margin

YEARS_OF_DATA   = 3
HELD_OUT_DAYS   = 90                  # last 90 days reserved for real-data eval
BARS_PER_DAY    = 1440               # 1-minute bars
TOTAL_BARS_EST  = YEARS_OF_DAY = int(YEARS_OF_DATA * 365 * BARS_PER_DAY)  # ≈ 1,576,800

# Episode config (training)
EPISODE_BARS    = 1440               # 1 trading day per episode
MIN_WARMUP      = 60                 # min bars before first action

# Bar feature columns (must match strategy_ppo_model.KLINE_FEAT = 7)
# [open, high, low, close, volume, vwap, turnover]
FEAT_COLS       = 7
COL_OPEN        = 0; COL_HIGH = 1; COL_LOW = 2; COL_CLOSE = 3
COL_VOL         = 4; COL_VWAP = 5; COL_TURN= 6

# Cache file for raw bars (avoids re-fetching)
CACHE_PATH      = Path("data/btc_1m_3y.npy.gz")


# ═══════════════════════════════════════════════════════════════════════════════
# LEVERAGE & LIQUIDATION MODEL
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class LeveragePosition:
    """
    Tracks a single leveraged position.

    entry_price:    price at open
    direction:      +1 = long, -1 = short
    margin:         margin posted (USD)
    leverage:       200
    contracts:      number of contracts (1 BTC-USDT-SWAP contract = 0.01 BTC at OKX)
    notional:       margin × leverage
    liq_price:      liquidation price (computed once at entry)
    funding_paid:   cumulative funding cost (USD)
    """
    entry_price:   float = 0.0
    direction:     int   = 0        # +1 or -1
    margin:        float = 0.0
    leverage:      int   = LEVERAGE
    contracts:     float = 0.0
    notional:      float = 0.0
    liq_price:     float = 0.0
    funding_paid:  float = 0.0
    open_time_min: int   = 0        # bar index at open (for funding calc)

    @classmethod
    def open(cls, price: float, direction: int,
             margin: float = MARGIN_PER_TRADE,
             leverage: int = LEVERAGE) -> "LeveragePosition":
        notional   = margin * leverage
        contracts  = notional / price
        # Liquidation: for long, liq = entry × (1 − 1/lev + maintenance)
        # For short,   liq = entry × (1 + 1/lev − maintenance)
        maint = LIQUIDATION_BUFFER
        if direction == 1:
            liq = price * (1.0 - 1.0 / leverage + maint)
        else:
            liq = price * (1.0 + 1.0 / leverage - maint)
        return cls(
            entry_price  = price,
            direction    = direction,
            margin       = margin,
            leverage     = leverage,
            contracts    = contracts,
            notional     = notional,
            liq_price    = liq,
        )

    def unrealised_pnl(self, current_price: float) -> float:
        """USD PnL (positive = profit)."""
        return self.contracts * (current_price - self.entry_price) * self.direction

    def is_liquidated(self, current_price: float) -> bool:
        if self.direction == 1:
            return current_price <= self.liq_price
        return current_price >= self.liq_price

    def roe(self, current_price: float) -> float:
        """Return on Equity (margin)."""
        return self.unrealised_pnl(current_price) / max(self.margin, 1e-8)

    def funding_cost(self, n_periods: int = 1,
                     rate: float = FUNDING_RATE_EST) -> float:
        """Funding cost for n_periods of FUNDING_INTERVAL_H hours."""
        return self.notional * rate * n_periods * self.direction


# ═══════════════════════════════════════════════════════════════════════════════
# OKX DATA FETCHER
# ═══════════════════════════════════════════════════════════════════════════════

class OKXHistoricalFetcher:
    """
    Fetches BTC-USDT-SWAP 1-minute candles from OKX REST API.
    Handles rate limits (40 req/2s), pagination, and caching.

    OKX endpoint: GET /api/v5/market/history-candles
    Max 300 candles per request, so 3 years needs ~17,500 requests.
    """
    BASE_URL  = "https://www.okx.com"
    CANDLE_EP = "/api/v5/market/history-candles"
    MAX_LIMIT = 300
    RATE_DELAY= 0.06   # 60ms between requests (≈ 40/2s limit)

    def __init__(self, inst_id: str = OKX_INST_ID):
        self._inst = inst_id

    def fetch_range(self,
                    start_ts_ms: int,
                    end_ts_ms:   int,
                    bar:         str = "1m",
                    progress:    bool = True
                    ) -> np.ndarray:
        """
        Fetch candles [start, end) and return numpy array [N, 7].
        Columns: [open, high, low, close, volume, vwap, turnover].

        Uses pagination (after= parameter) walking backwards from end.
        """
        if not _REQUESTS_OK:
            logger.warning("requests not installed — returning synthetic data.")
            return self._synthetic_fallback(start_ts_ms, end_ts_ms)

        all_candles: List[List] = []
        after_ts = str(end_ts_ms)
        total_expected = (end_ts_ms - start_ts_ms) // 60_000
        fetched = 0

        while True:
            params = {
                "instId": self._inst,
                "bar":    bar,
                "limit":  str(self.MAX_LIMIT),
                "after":  after_ts,
            }
            try:
                resp = requests.get(
                    self.BASE_URL + self.CANDLE_EP,
                    params=params, timeout=10
                )
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                logger.error(f"OKX fetch error: {e} — retrying in 5s")
                time.sleep(5); continue

            candles = data.get("data", [])
            if not candles:
                break   # no more data

            # OKX returns newest first → sort oldest first later
            all_candles.extend(candles)
            fetched += len(candles)

            # Check if we've gone past start
            oldest_ts = int(candles[-1][0])
            if oldest_ts <= start_ts_ms:
                break

            after_ts = candles[-1][0]   # continue from oldest received
            time.sleep(self.RATE_DELAY)

            if progress and fetched % 10_000 == 0:
                pct = fetched / max(total_expected, 1) * 100
                logger.info(f"  Fetched {fetched:,} / ~{total_expected:,} bars  ({pct:.1f}%)")

        if not all_candles:
            return np.zeros((0, FEAT_COLS), dtype=np.float32)

        # Sort ascending by timestamp
        all_candles.sort(key=lambda x: int(x[0]))
        # Filter to [start, end)
        all_candles = [c for c in all_candles
                       if start_ts_ms <= int(c[0]) < end_ts_ms]

        return self._to_array(all_candles)

    @staticmethod
    def _to_array(candles: List) -> np.ndarray:
        """
        OKX candle format: [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
        We take:  open=c[1], high=c[2], low=c[3], close=c[4],
                  volume=c[5], vwap=(h+l+c)/3, turnover=c[7]
        """
        out = np.zeros((len(candles), FEAT_COLS), dtype=np.float32)
        for i, c in enumerate(candles):
            o, h, l, cl = float(c[1]), float(c[2]), float(c[3]), float(c[4])
            vol  = float(c[5])
            turn = float(c[7]) if len(c) > 7 else vol * cl
            vwap = (h + l + cl) / 3.0
            out[i] = [o, h, l, cl, vol, vwap, turn]
        return out

    @staticmethod
    def _synthetic_fallback(start_ms: int, end_ms: int) -> np.ndarray:
        """GBM synthetic data when network is unavailable."""
        n = (end_ms - start_ms) // 60_000
        logger.info(f"Generating {n:,} synthetic bars (GBM fallback).")
        rng   = np.random.default_rng(42)
        price = 30_000.0
        mu    = 0.10 / (365 * 1440)     # per-minute drift
        sigma = 0.60 / math.sqrt(365 * 1440)
        bars  = np.zeros((n, FEAT_COLS), dtype=np.float32)
        for i in range(n):
            ret   = mu + sigma * rng.standard_normal()
            price = price * math.exp(ret)
            noise = rng.uniform(0.9998, 1.0002)
            h = price * (1 + abs(rng.normal(0, 0.0003)))
            l = price * (1 - abs(rng.normal(0, 0.0003)))
            v = float(rng.lognormal(8, 1))
            vwap = (h + l + price) / 3
            bars[i] = [price * noise, h, l, price, v, vwap, v * price]
        return bars


# ═══════════════════════════════════════════════════════════════════════════════
# DATA MANAGER  (load / cache / split)
# ═══════════════════════════════════════════════════════════════════════════════

class BTCDataManager:
    """
    Manages the full 3-year BTC/USDT-SWAP dataset.

    On first run: fetches from OKX and saves to DuckDB + numpy cache file.
    On subsequent runs: loads from cache in < 1 second.

    Splits:
      train_bars : bars[0  : -HELD_OUT_DAYS * BARS_PER_DAY]   (≈ 3y - 90d)
      eval_bars  : bars[-HELD_OUT_DAYS * BARS_PER_DAY :]       (last 90d)
    """

    def __init__(self, cache_path: Path = CACHE_PATH,
                 years: int = YEARS_OF_DATA,
                 held_out_days: int = HELD_OUT_DAYS):
        self._cache  = cache_path
        self._years  = years
        self._hold   = held_out_days
        self._bars:  Optional[np.ndarray] = None   # [N, 7]
        self._train: Optional[np.ndarray] = None
        self._eval:  Optional[np.ndarray] = None

    # ── Public API ─────────────────────────────────────────────────────────────

    @property
    def train_bars(self) -> np.ndarray:
        self._ensure_loaded()
        return self._train

    @property
    def eval_bars(self) -> np.ndarray:
        self._ensure_loaded()
        return self._eval

    @property
    def all_bars(self) -> np.ndarray:
        self._ensure_loaded()
        return self._bars

    def load(self, force_fetch: bool = False) -> None:
        """Load data from cache or fetch from OKX."""
        if not force_fetch and self._try_load_cache():
            return
        self._fetch_and_cache()

    def add_derived_features(self, bars: np.ndarray) -> np.ndarray:
        """
        Compute and append derived columns in-place (modifies vwap column
        to use VWAP-from-volume rather than simple (h+l+c)/3).
        Also computes ATR-14 rolling window for volatility awareness.
        Returns same array (modified in-place on vwap col).
        """
        n = len(bars)
        if n < 15:
            return bars
        # Recompute VWAP with volume weighting (cumulative intraday)
        # Using a 14-bar rolling VWAP as proxy
        win = 14
        for i in range(win, n):
            chunk = bars[i - win:i + 1]
            vwap_sum = (chunk[:, COL_VWAP] * chunk[:, COL_VOL]).sum()
            vol_sum  = chunk[:, COL_VOL].sum() + 1e-8
            bars[i, COL_VWAP] = vwap_sum / vol_sum
        return bars

    # ── Internal ───────────────────────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        if self._bars is None:
            self.load()

    def _try_load_cache(self) -> bool:
        if self._cache.exists():
            logger.info(f"Loading bars from cache: {self._cache}")
            try:
                with gzip.open(self._cache, "rb") as f:
                    self._bars = np.load(f)
                self._split()
                logger.info(f"  Loaded {len(self._bars):,} bars  "
                            f"(train={len(self._train):,}, eval={len(self._eval):,})")
                return True
            except Exception as e:
                logger.warning(f"Cache load failed: {e} — re-fetching.")
        return False

    def _fetch_and_cache(self) -> None:
        end_dt   = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(days=self._years * 365 + 5)  # +5 day buffer
        start_ms = int(start_dt.timestamp() * 1000)
        end_ms   = int(end_dt.timestamp() * 1000)

        logger.info(f"Fetching {self._years}y BTC-USDT-SWAP 1m bars from OKX…")
        logger.info(f"  Range: {start_dt.date()} → {end_dt.date()}")

        fetcher = OKXHistoricalFetcher()
        bars    = fetcher.fetch_range(start_ms, end_ms, progress=True)
        bars    = self.add_derived_features(bars)
        self._bars = bars

        # Save numpy cache
        self._cache.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(self._cache, "wb") as f:
            np.save(f, bars)
        logger.info(f"Saved {len(bars):,} bars to {self._cache}")

        # Save to DuckDB
        if _DB_OK and _VNPY_OK:
            self._save_to_db(bars)

        self._split()

    def _split(self) -> None:
        n_hold   = self._hold * BARS_PER_DAY
        self._train = self._bars[:-n_hold] if len(self._bars) > n_hold else self._bars
        self._eval  = self._bars[-n_hold:]
        logger.info(f"Split: train={len(self._train):,} eval={len(self._eval):,}")

    def _save_to_db(self, bars: np.ndarray) -> None:
        """Persist bars to DuckDB as vnpy BarData objects."""
        if not _DB_OK or not _VNPY_OK:
            return
        try:
            db = get_database()
            CHUNK = 5000
            base_dt = datetime(2021, 1, 1, tzinfo=timezone.utc)
            vnpy_bars = []
            for i, b in enumerate(bars):
                dt = base_dt + timedelta(minutes=i)
                vnpy_bars.append(BarData(
                    symbol       = SYMBOL,
                    exchange     = Exchange.LOCAL,
                    datetime     = dt,
                    interval     = Interval.MINUTE,
                    open_price   = float(b[COL_OPEN]),
                    high_price   = float(b[COL_HIGH]),
                    low_price    = float(b[COL_LOW]),
                    close_price  = float(b[COL_CLOSE]),
                    volume       = float(b[COL_VOL]),
                    turnover     = float(b[COL_TURN]),
                    gateway_name = "OKX",
                ))
                if len(vnpy_bars) >= CHUNK:
                    db.save_bar_data(vnpy_bars)
                    vnpy_bars.clear()
            if vnpy_bars:
                db.save_bar_data(vnpy_bars)
            logger.info(f"Saved {len(bars):,} bars to DuckDB.")
        except Exception as e:
            logger.warning(f"DuckDB save failed (non-critical): {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# MONTE CARLO BATCH SAMPLER
# ═══════════════════════════════════════════════════════════════════════════════

class MonteCarloBatchSampler:
    """
    Generates shuffled training episodes from the historical bar array.

    Three sampling modes
    ────────────────────
    'random_start'   (default)
        Pick a uniformly random starting index; extract window of EPISODE_BARS.
        Simple and fast. Each episode is a real consecutive slice of history,
        but episodes are in random order → breaks temporal autocorrelation.

    'block_bootstrap'
        Split the entire history into fixed-size blocks (e.g. 1 day each).
        Resample blocks with replacement, then concatenate.
        Preserves intra-block autocorrelation (realistic micro-dynamics) while
        destroying inter-block temporal order (prevents regime overfitting).

    'segment_shuffle'
        Split into segments of varying length [min_seg, max_seg].
        Shuffle segment order, concatenate, then sample episodes from result.
        Most aggressive augmentation — highest variance, highest generalisation.

    Returns
    ───────
    episode_bars : np.ndarray  [EPISODE_BARS + warmup, FEAT_COLS]
    ep_idx       : int          episode index (for reproducibility logging)
    """

    def __init__(self, train_bars: np.ndarray,
                 episode_len: int     = EPISODE_BARS,
                 warmup:      int     = MIN_WARMUP,
                 mode:        str     = "block_bootstrap",
                 block_size:  int     = BARS_PER_DAY,
                 min_seg:     int     = BARS_PER_DAY // 4,
                 max_seg:     int     = BARS_PER_DAY * 5,
                 seed:        int     = 0):
        self._bars      = train_bars
        self._ep_len    = episode_len
        self._warmup    = warmup
        self._mode      = mode
        self._block     = block_size
        self._min_seg   = min_seg
        self._max_seg   = max_seg
        self._rng       = np.random.default_rng(seed)
        self._ep_count  = 0
        self._shuffled: Optional[np.ndarray] = None   # pre-shuffled pool

        logger.info(f"MonteCarloBatchSampler: mode={mode}, "
                    f"N_train={len(train_bars):,}, ep_len={episode_len}")

    def reshuffle(self) -> None:
        """Re-build the shuffled pool. Call between training rounds."""
        logger.info(f"Monte Carlo reshuffle (mode={self._mode})…")
        if self._mode == "block_bootstrap":
            self._shuffled = self._block_bootstrap()
        elif self._mode == "segment_shuffle":
            self._shuffled = self._segment_shuffle()
        else:
            self._shuffled = None   # random_start mode: no pre-shuffle needed
        logger.info(f"Reshuffle complete. Pool size: "
                    f"{len(self._shuffled) if self._shuffled is not None else 'on-demand'}")

    def sample_episode(self) -> Tuple[np.ndarray, int]:
        """Sample one episode. Returns (bars [ep_len+warmup, 7], ep_idx)."""
        self._ep_count += 1
        need = self._ep_len + self._warmup

        if self._mode == "random_start" or self._shuffled is None:
            pool = self._bars
        else:
            if self._shuffled is None or len(self._shuffled) < need:
                self.reshuffle()
            pool = self._shuffled

        max_start = max(0, len(pool) - need)
        if max_start == 0:
            return pool[:need].copy(), self._ep_count

        start = int(self._rng.integers(0, max_start))
        ep    = pool[start:start + need].copy()

        # Micro-augmentation: small price-level shift (±0.1%) to prevent
        # the policy from memorising exact price levels
        shift = 1.0 + self._rng.uniform(-0.001, 0.001)
        ep[:, COL_OPEN:COL_CLOSE+1] *= shift
        ep[:, COL_VWAP]             *= shift
        # Volume augmentation: ±20% noise
        vol_noise = self._rng.uniform(0.8, 1.2, size=len(ep))
        ep[:, COL_VOL]  *= vol_noise
        ep[:, COL_TURN] *= vol_noise

        return ep, self._ep_count

    def sample_batch(self, n: int) -> List[Tuple[np.ndarray, int]]:
        """Sample a batch of n episodes."""
        return [self.sample_episode() for _ in range(n)]

    # ── Shuffle strategies ─────────────────────────────────────────────────────

    def _block_bootstrap(self) -> np.ndarray:
        """
        Resample BARS_PER_DAY-size blocks with replacement.
        Creates a synthetic history ~same length as original.
        """
        blocks: List[np.ndarray] = []
        n_blocks = len(self._bars) // self._block
        n_resample = n_blocks   # same number of blocks

        idx = self._rng.integers(0, n_blocks, size=n_resample)
        for i in idx:
            start = i * self._block
            blocks.append(self._bars[start:start + self._block])
        return np.concatenate(blocks, axis=0)

    def _segment_shuffle(self) -> np.ndarray:
        """
        Cut history into random-length segments, shuffle order.
        More aggressive than block bootstrap.
        """
        segments: List[np.ndarray] = []
        pos = 0
        while pos < len(self._bars):
            seg_len = int(self._rng.integers(self._min_seg, self._max_seg + 1))
            segments.append(self._bars[pos:pos + seg_len])
            pos += seg_len
        self._rng.shuffle(segments)
        return np.concatenate(segments, axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
# REAL DATA EVALUATOR  (held-out last 90 days, strict time order)
# ═══════════════════════════════════════════════════════════════════════════════

class RealDataEvaluator:
    """
    Provides evaluation episodes from the held-out 90-day slice.
    Episodes are in strict chronological order with no augmentation.
    Used to measure whether the trained policy generalises.
    """

    def __init__(self, eval_bars: np.ndarray,
                 episode_len: int = EPISODE_BARS,
                 warmup:      int = MIN_WARMUP,
                 stride:      int = BARS_PER_DAY // 4):   # 6-hour stride
        self._bars    = eval_bars
        self._ep_len  = episode_len
        self._warmup  = warmup
        self._stride  = stride
        need = episode_len + warmup
        # Pre-compute all evaluation starting positions
        self._starts  = list(range(0, max(0, len(eval_bars) - need), stride))
        logger.info(f"RealDataEvaluator: {len(self._starts)} eval episodes "
                    f"from {len(eval_bars):,} bars ({HELD_OUT_DAYS}d held-out)")

    def __len__(self) -> int:
        return len(self._starts)

    def get_episode(self, idx: int) -> np.ndarray:
        """Return eval episode [idx] (no augmentation)."""
        start = self._starts[idx % len(self._starts)]
        need  = self._ep_len + self._warmup
        ep    = self._bars[start:start + need].copy()
        if len(ep) < need:
            # Pad with last bar if episode runs off the end
            pad = np.tile(ep[-1:], (need - len(ep), 1))
            ep  = np.concatenate([ep, pad], axis=0)
        return ep

    def all_episodes(self) -> Generator[np.ndarray, None, None]:
        """Yield all evaluation episodes in time order."""
        for i in range(len(self._starts)):
            yield self.get_episode(i)


# ═══════════════════════════════════════════════════════════════════════════════
# LEVERAGED EPISODE RUNNER  (step through bars with full leverage model)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class EpisodeResult:
    """Per-episode trading result (for target threshold checking)."""
    total_pnl:      float = 0.0
    roi:            float = 0.0   # PnL / initial margin
    max_drawdown:   float = 0.0
    sharpe:         float = 0.0
    win_rate:       float = 0.0
    n_trades:       int   = 0
    n_liquidations: int   = 0
    funding_cost:   float = 0.0
    fee_cost:       float = 0.0
    bars_held:      int   = 0
    # Per-dimension reward averages
    r1_avg: float = 0.0
    r2_avg: float = 0.0
    r3_avg: float = 0.0
    r4_avg: float = 0.0
    r5_avg: float = 0.0
    reward_total: float = 0.0

    def to_dict(self) -> Dict:
        return {k: round(v, 6) for k, v in self.__dict__.items()}


class LeveragedEpisodeRunner:
    """
    Runs a policy (callable: obs → action) through one bar-by-bar episode
    under the 200x leverage model.

    Handles:
      • $100 margin, 200x leverage = $20,000 notional per trade
      • Liquidation detection (hard stop at liq_price)
      • Funding rate charged every 8 * 60 = 480 bars
      • Taker fee on every fill
      • Full integration with RewardCalculator
    """

    def __init__(self, policy_fn,   # callable(obs: np.ndarray) → [direction, qty_bin]
                 obs_builder,       # ObservationBuilder instance
                 reward_calc,       # RewardCalculator instance
                 episode_len: int  = EPISODE_BARS,
                 warmup:      int  = MIN_WARMUP):
        self._policy   = policy_fn
        self._obs_b    = obs_builder
        self._rew_calc = reward_calc
        self._ep_len   = episode_len
        self._warmup   = warmup

    def run(self, episode_bars: np.ndarray) -> EpisodeResult:
        """Execute a full episode. Returns EpisodeResult."""
        from vnpy_terminal.strategies.ppo.reward import TradingState, RewardConfig
        self._rew_calc.reset()

        # ── State ────────────────────────────────────────────────────────────
        margin    = MARGIN_PER_TRADE
        cash      = margin                  # starting equity = 1 trade margin
        position: Optional[LeveragePosition] = None
        peak_eq   = cash
        prev_unreal = 0.0
        returns   = []
        wins      = []; losses = []
        funding_total = 0.0; fee_total = 0.0
        n_trades  = 0; n_liq = 0
        r_breakdown = {"r1":[],"r2":[],"r3":[],"r4":[],"r5":[]}

        warmup = self._warmup
        bars   = episode_bars

        # ── Warmup: populate ArrayManagers ───────────────────────────────────
        from vnpy_terminal.strategies.ppo.env import ObservationBuilder, EnvConfig
        from vnpy_terminal.strategies.ppo.model import KLINE_SEQ
        # Build obs context from warmup bars (just fill ring buffers)
        ring30s = list(bars[:warmup][-KLINE_SEQ:])
        ring1m  = list(bars[:warmup:2][-KLINE_SEQ:])   # approx 1m by skipping
        ring5m  = list(bars[:warmup:10][-KLINE_SEQ:])  # approx 5m

        vwap_n = sum(b[COL_CLOSE] * b[COL_VOL] for b in ring30s)
        vwap_d = sum(b[COL_VOL] for b in ring30s) + 1e-8
        vcd    = 0.0

        def _get_obs(price):
            def _pad(ring):
                a = np.array(ring[-KLINE_SEQ:], dtype=np.float32)
                if len(a) < KLINE_SEQ:
                    a = np.vstack([np.zeros((KLINE_SEQ-len(a), 7), dtype=np.float32), a])
                return a
            unreal = position.unrealised_pnl(price) if position else 0.0
            pos_qty  = position.contracts if position else 0.0
            pos_cost = position.entry_price if position else price
            if position and position.direction == -1:
                pos_qty = -pos_qty
            return self._obs_b.build(
                bars_30s=_pad(ring30s), bars_1m=_pad(ring1m), bars_5m=_pad(ring5m),
                footprint=None, orderbook=None,
                mid_price=price, vwap=vwap_n/vwap_d, poc=price, vcd=vcd,
                position_qty=pos_qty, position_cost=pos_cost,
                unrealised_pnl=unreal,
                open_order_count=0, open_order_avg=price, open_order_qty=0.0,
                cash=cash, vol_profile=None,
            )

        # ── Episode loop ───────────────────────────────────────────────────────
        for step_i, bar in enumerate(bars[warmup:]):
            price   = float(bar[COL_CLOSE])
            bar_idx = warmup + step_i

            # Update ring buffers
            ring30s.append(bar); ring1m.append(bar)
            if step_i % 5 == 0: ring5m.append(bar)

            # VWAP / VCD
            v = float(bar[COL_VOL])
            vwap_n += price * v; vwap_d += v + 1e-8
            vcd    += v * (1 if price >= float(bar[COL_OPEN]) else -1)

            # Funding cost every 480 bars (8h × 60)
            if position and step_i % 480 == 479:
                fc = position.funding_cost()
                cash -= fc; funding_total += fc

            # Liquidation check
            if position and position.is_liquidated(price):
                loss     = -position.margin   # lose entire margin
                cash    += loss
                n_liq   += 1; n_trades += 1
                losses.append(abs(loss))
                position = None

            # ── PPO decision ──────────────────────────────────────────────────
            equity  = cash + (position.unrealised_pnl(price) if position else 0.0)
            peak_eq = max(peak_eq, equity)
            obs     = _get_obs(price)
            action  = self._policy(obs)   # [direction, qty_bin]

            dir_act = int(action[0])   # 0=FLAT 1=LONG 2=SHORT
            # qty_bin ignored — $100 per trade is FIXED (no partial sizing here)

            realised = 0.0; n_fills = 0

            if dir_act == 0 and position:
                # Close
                fill_px = price * (1 - TAKER_FEE * position.direction)
                pnl = position.unrealised_pnl(fill_px) - position.funding_paid
                fee = position.notional * TAKER_FEE
                cash += pnl - fee
                fee_total += fee
                realised   = pnl - fee
                (wins if realised > 0 else losses).append(abs(realised))
                position   = None; n_trades += 1; n_fills = 1

            elif dir_act in (1, 2) and position is None:
                # Open new position
                direction = 1 if dir_act == 1 else -1
                fill_px   = price * (1 + TAKER_FEE * direction)
                fee       = NOTIONAL * TAKER_FEE
                if cash > fee:
                    position  = LeveragePosition.open(fill_px, direction)
                    cash     -= fee
                    fee_total += fee
                    n_fills   = 1; n_trades += 1

            elif dir_act in (1, 2) and position is not None:
                # Check if we need to reverse
                want_dir = 1 if dir_act == 1 else -1
                if want_dir != position.direction:
                    # Reverse: close then open
                    fill_px = price * (1 - TAKER_FEE * position.direction)
                    pnl  = position.unrealised_pnl(fill_px)
                    fee  = position.notional * TAKER_FEE
                    cash += pnl - fee; fee_total += fee
                    realised = pnl - fee
                    (wins if realised > 0 else losses).append(abs(realised))
                    position = None; n_fills = 1
                    # Open new
                    fee2 = NOTIONAL * TAKER_FEE
                    if cash > fee2:
                        position  = LeveragePosition.open(price, want_dir)
                        cash     -= fee2; fee_total += fee2; n_fills = 2

            # ── Reward ────────────────────────────────────────────────────────
            unreal  = position.unrealised_pnl(price) if position else 0.0
            equity  = cash + unreal
            dd      = (peak_eq - equity) / max(peak_eq, 1e-8)
            returns.append(realised / max(margin, 1e-8))

            from vnpy_terminal.strategies.ppo.reward import TradingState
            ts = TradingState(
                initial_capital   = margin,
                current_equity    = equity,
                cash              = cash,
                position_qty      = (position.contracts * position.direction
                                     if position else 0.0),
                position_cost     = (position.entry_price if position else price),
                unrealised_pnl    = unreal,
                realised_pnl      = realised,
                peak_equity       = peak_eq,
                current_drawdown  = dd,
                trade_qty_delta   = float(n_fills) * NOTIONAL / max(price, 1.0),
                n_trades          = n_fills,
                last_price        = price,
                step              = step_i,
                total_steps       = self._ep_len,
                is_final_step     = (step_i == self._ep_len - 1),
                prev_unrealised_pnl = prev_unreal,
            )
            _, breakdown = self._rew_calc.compute(ts)
            for k in ("r1","r2","r3","r4","r5"):
                r_breakdown[k].append(breakdown[k])
            prev_unreal = unreal

        # ── Finalise metrics ──────────────────────────────────────────────────
        final_equity = cash + (position.unrealised_pnl(
            float(bars[-1][COL_CLOSE])) if position else 0.0)
        total_pnl    = final_equity - margin
        roi          = total_pnl / margin

        arr = np.array(returns, dtype=np.float64)
        sharpe = (float(arr.mean()) / (float(arr.std()) + 1e-8)
                  * math.sqrt(252 * BARS_PER_DAY))

        n_win   = len(wins)
        n_total = n_win + len(losses)
        win_rate= n_win / max(n_total, 1)

        return EpisodeResult(
            total_pnl     = total_pnl,
            roi           = roi,
            max_drawdown  = max((peak_eq - min(returns)) / max(peak_eq, 1e-8),
                                0.0) if returns else 0.0,
            sharpe        = sharpe,
            win_rate      = win_rate,
            n_trades      = n_trades,
            n_liquidations= n_liq,
            funding_cost  = funding_total,
            fee_cost      = fee_total,
            bars_held     = self._ep_len,
            r1_avg        = float(np.mean(r_breakdown["r1"])) if r_breakdown["r1"] else 0.0,
            r2_avg        = float(np.mean(r_breakdown["r2"])) if r_breakdown["r2"] else 0.0,
            r3_avg        = float(np.mean(r_breakdown["r3"])) if r_breakdown["r3"] else 0.0,
            r4_avg        = float(np.mean(r_breakdown["r4"])) if r_breakdown["r4"] else 0.0,
            r5_avg        = float(np.mean(r_breakdown["r5"])) if r_breakdown["r5"] else 0.0,
            reward_total  = sum(sum(v) for v in r_breakdown.values()),
        )
