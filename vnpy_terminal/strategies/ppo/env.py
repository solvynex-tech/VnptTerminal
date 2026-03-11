"""
strategy_ppo_env.py
───────────────────
RLlib / Gymnasium Trading Environment for AlphaTrader PPO
──────────────────────────────────────────────────────────

Observation space  →  flat numpy array of shape (OBS_DIM,)
                       composed from: 30s bars, 1m bars, 5m bars,
                       footprint, order book, market scalars,
                       account scalars, volume profile.

Action space       →  MultiDiscrete([3, 11])
                       [0]: direction  {0=FLAT, 1=LONG, 2=SHORT}
                       [1]: quantity   {0,1,...,10} = 0-100% of max_position

Data source        →  DuckDB (via trader_database.get_database())
                       Falls back to Brownian-motion simulation if DB empty.

Episode lifecycle  →
  reset() → picks a random historical window from DuckDB
           → loads multi-timeframe bars aligned to same timestamp
           → returns initial obs

  step(action) →
     1. Map action → target position
     2. Execute simulated fill (with slippage model)
     3. Mark-to-market equity
     4. Build new obs
     5. Compute 5-dim reward
     6. Check episode termination

Register with RLlib:
  from ray.rllib.algorithms.ppo import PPOConfig
  from vnpy_terminal.strategies.ppo.env import AlphaTraderEnv
  config = PPOConfig().environment(AlphaTraderEnv)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYM_AVAILABLE = True
except ImportError:
    try:
        import gym
        from gym import spaces
        _GYM_AVAILABLE = True
    except ImportError:
        _GYM_AVAILABLE = False

from vnpy_terminal.strategies.ppo.model import (
    OBS_DIM, OBS_SEGMENTS, DIR_DIM, QTY_BINS,
    KLINE_SEQ, KLINE_FEAT, FP_LEVELS, FP_STEPS, FP_CHANNELS,
    OB_LEVELS, OB_FEAT, SCALAR_MARKET_DIM, SCALAR_ACCT_DIM, VOL_PROFILE_DIM,
)
from vnpy_terminal.strategies.ppo.reward import (
    RewardCalculator, RewardConfig, AdaptiveWeightScheduler,
    TradingState, EpisodeStats,
)

try:
    from vnpy_terminal.core.database import get_database
    _DB_AVAILABLE = True
except ImportError:
    _DB_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENT CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class EnvConfig:
    """All tunable environment parameters."""
    # Episode
    episode_steps:     int   = 3600         # 1 trading hour at 1-second ticks
    max_episode_steps: int   = 7200         # hard cap (for long sessions)

    # Capital & position
    initial_capital:   float = 100_000.0
    max_position_frac: float = 0.80         # max 80% of capital in one direction
    lot_size:          float = 1.0          # minimum order quantity

    # Fill model
    slippage_bps:      float = 2.0          # 2 bps per side
    fee_rate:          float = 0.0003       # taker fee
    min_tick:          float = 0.01         # minimum price increment

    # Data
    symbol:            str   = "BTCUSDT_SWAP.OKX"
    intervals:         List[str] = field(default_factory=lambda: ["30s","1m","5m"])
    min_history_bars:  int   = KLINE_SEQ    # warmup bars before episode starts

    # Termination conditions
    max_drawdown_stop: float = 0.20         # stop episode if drawdown > 20%
    min_equity_frac:   float = 0.50         # stop if equity < 50% of initial

    # Reward
    reward_config:     Optional[RewardConfig] = None


# ═══════════════════════════════════════════════════════════════════════════════
# SLIPPAGE / FILL MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class FillModel:
    """
    Deterministic fill simulator with impact model.

    fill_price = mid ± slippage
    slippage = base_bps + impact_factor * sqrt(|qty| / avg_volume)

    This mimics square-root market impact for larger orders.
    """
    def __init__(self, slippage_bps: float = 2.0, fee_rate: float = 0.0003,
                 impact_factor: float = 5.0, min_tick: float = 0.01):
        self._slip   = slippage_bps / 10_000
        self._fee    = fee_rate
        self._impact = impact_factor
        self._tick   = min_tick

    def fill(self, direction: int,   # 1=buy, -1=sell
             qty:       float,
             mid:       float,
             avg_vol:   float = 1_000.0
             ) -> Tuple[float, float, float]:
        """
        Returns (fill_price, gross_pnl_change, commission)
        gross_pnl is the slippage cost embedded into fill price.
        """
        impact     = self._impact * math.sqrt(abs(qty) / max(avg_vol, 1.0))
        total_slip = (self._slip + impact / 10_000) * mid
        fill_px    = mid + direction * total_slip
        fill_px    = round(fill_px / self._tick) * self._tick   # snap to tick
        commission = abs(qty) * fill_px * self._fee
        return fill_px, -total_slip * abs(qty), commission   # pnl_change negative (cost)


# ═══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC DATA GENERATOR  (fallback when DuckDB has no data)
# ═══════════════════════════════════════════════════════════════════════════════

class SyntheticDataGenerator:
    """
    Geometric Brownian Motion + microstructure noise for testing.
    Produces multi-timeframe bar arrays compatible with the env.
    """
    def __init__(self, seed: int = 42,
                 initial_price: float = 40_000.0,
                 mu_annual: float = 0.10,
                 sigma_annual: float = 0.60):
        self._rng   = np.random.default_rng(seed)
        self._price = initial_price
        self._mu    = mu_annual / (252 * 6.5 * 3600)     # per-second drift
        self._sigma = sigma_annual / math.sqrt(252 * 6.5 * 3600)

    def next_bar(self, n_seconds: int = 30) -> np.ndarray:
        """Generate one synthetic bar: [open, high, low, close, volume, vwap, turnover]."""
        prices = [self._price]
        for _ in range(n_seconds):
            self._price *= math.exp(
                self._mu * 1 + self._sigma * self._rng.standard_normal()
            )
            prices.append(self._price)
        o = prices[0]; c = prices[-1]
        h = max(prices); l = min(prices)
        v = self._rng.lognormal(10, 1)   # synthetic volume
        vwap = (h + l + c) / 3.0
        return np.array([o, h, l, c, v, vwap, vwap * v], dtype=np.float32)

    def generate_episode(self, n_bars: int, n_seconds: int = 30) -> np.ndarray:
        """Returns [n_bars, 7]."""
        return np.stack([self.next_bar(n_seconds) for _ in range(n_bars)])


# ═══════════════════════════════════════════════════════════════════════════════
# OBSERVATION BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

class ObservationBuilder:
    """
    Assembles the flat observation vector from all data streams.
    Each segment is normalised independently.
    """

    def __init__(self, cfg: EnvConfig):
        self._cfg = cfg

    def build(self,
              bars_30s:  np.ndarray,       # [KLINE_SEQ, KLINE_FEAT]
              bars_1m:   np.ndarray,        # [KLINE_SEQ, KLINE_FEAT]
              bars_5m:   np.ndarray,        # [KLINE_SEQ, KLINE_FEAT]
              footprint: Optional[np.ndarray],  # [FP_LEVELS, FP_STEPS, FP_CHANNELS] or None
              orderbook: Optional[np.ndarray],  # [2, OB_LEVELS, OB_FEAT] or None
              mid_price: float,
              vwap:      float,
              poc:       float,
              vcd:       float,
              position_qty:    float,
              position_cost:   float,
              unrealised_pnl:  float,
              open_order_count:int,
              open_order_avg:  float,
              open_order_qty:  float,
              cash:            float,
              vol_profile:     Optional[np.ndarray],  # [VOL_PROFILE_DIM] or None
              ) -> np.ndarray:

        obs = np.zeros(OBS_DIM, dtype=np.float32)

        # ── K-line segments (normalised by close price of last bar) ────────────
        ref = mid_price or 1.0
        for key, bars in [("kline_30s", bars_30s),
                          ("kline_1m",  bars_1m),
                          ("kline_5m",  bars_5m)]:
            lo, hi = OBS_SEGMENTS[key]
            b = self._norm_bars(bars, ref)
            obs[lo:hi] = b.flatten()

        # ── Footprint ─────────────────────────────────────────────────────────
        lo, hi = OBS_SEGMENTS["footprint"]
        if footprint is not None:
            fp = footprint.astype(np.float32)
            # Normalise each channel by its max magnitude
            for ch in range(FP_CHANNELS):
                m = np.abs(fp[:, :, ch]).max()
                if m > 0: fp[:, :, ch] /= m
            obs[lo:hi] = fp.flatten()
        else:
            obs[lo:hi] = 0.0   # zero-pad if no footprint data

        # ── Order book ────────────────────────────────────────────────────────
        lo, hi = OBS_SEGMENTS["orderbook"]
        if orderbook is not None:
            ob = orderbook.astype(np.float32).copy()
            # Normalise prices by mid, volumes by sum
            ob[0, :, 0] = (ob[0, :, 0] - ref) / max(ref, 1.0)  # bid price delta
            ob[1, :, 0] = (ob[1, :, 0] - ref) / max(ref, 1.0)  # ask price delta
            total_vol = ob[:, :, 1].sum() + 1e-8
            ob[:, :, 1] /= total_vol
            ob[:, :, 2] /= (ob[:, :, 2].sum() + 1e-8)   # order counts
            obs[lo:hi] = ob.flatten()
        else:
            obs[lo:hi] = 0.0

        # ── Market scalars ────────────────────────────────────────────────────
        lo, hi = OBS_SEGMENTS["mkt_scalar"]
        obs[lo]   = (vwap  - ref) / max(ref, 1.0)
        obs[lo+1] = (poc   - ref) / max(ref, 1.0)
        obs[lo+2] = np.tanh(vcd / max(abs(vcd), 1e-8) * 2)   # bounded

        # ── Account scalars ───────────────────────────────────────────────────
        lo, hi = OBS_SEGMENTS["acct_scalar"]
        cap = self._cfg.initial_capital
        obs[lo]   = position_qty * ref / max(cap, 1.0)         # position value frac
        obs[lo+1] = (position_cost - ref) / max(ref, 1.0)      # cost vs current
        obs[lo+2] = unrealised_pnl / max(cap, 1.0)
        obs[lo+3] = min(open_order_count / 10.0, 1.0)          # normalised count
        obs[lo+4] = (open_order_avg - ref) / max(ref, 1.0)
        obs[lo+5] = open_order_qty * ref / max(cap, 1.0)
        obs[lo+6] = cash / max(cap, 1.0)

        # ── Volume profile ────────────────────────────────────────────────────
        lo, hi = OBS_SEGMENTS["vol_profile"]
        if vol_profile is not None:
            vp = vol_profile.astype(np.float32)
            vp_sum = vp.sum() + 1e-8
            obs[lo:hi] = vp / vp_sum
        else:
            obs[lo:hi] = 1.0 / VOL_PROFILE_DIM   # uniform prior

        return obs

    @staticmethod
    def _norm_bars(bars: np.ndarray, ref: float) -> np.ndarray:
        """Normalise OHLCV bars: price fields by ref, volume by mean."""
        b = bars.copy().astype(np.float32)
        if b.shape[0] == 0:
            return np.zeros((KLINE_SEQ, KLINE_FEAT), dtype=np.float32)
        # OHLC (cols 0-3): relative to reference price
        b[:, 0:4] = (b[:, 0:4] - ref) / max(ref, 1.0)
        # Volume (col 4): normalise by max volume
        v_max = b[:, 4].max() + 1e-8
        b[:, 4] /= v_max
        # VWAP (col 5): same as price
        b[:, 5] = (b[:, 5] - ref) / max(ref, 1.0)
        # Turnover (col 6): normalise by max
        t_max = b[:, 6].max() + 1e-8
        b[:, 6] /= t_max
        return b


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════════════

if _GYM_AVAILABLE:

    class AlphaTraderEnv(gym.Env):
        """
        Multi-timeframe trading environment for RLlib PPO.

        Inherits from gym.Env (works with both gym and gymnasium).
        """
        metadata = {"render_modes": ["human", "ansi"]}

        def __init__(self, env_config: Dict[str, Any] = None):
            super().__init__()
            cfg_dict = env_config or {}
            self._cfg = EnvConfig(**{k: v for k, v in cfg_dict.items()
                                    if hasattr(EnvConfig, k)})
            self._reward_cfg = cfg_dict.get("reward_config", RewardConfig())
            self._reward_calc= RewardCalculator(self._reward_cfg)
            self._fill_model  = FillModel(self._cfg.slippage_bps, self._cfg.fee_rate)
            self._obs_builder = ObservationBuilder(self._cfg)
            self._synth_gen   = SyntheticDataGenerator()
            self._stats       = EpisodeStats()

            # Gym spaces
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(OBS_DIM,), dtype=np.float32
            )
            self.action_space = spaces.MultiDiscrete([DIR_DIM, QTY_BINS])

            # Episode state (initialised in reset)
            self._bars_30s:    List[np.ndarray] = []
            self._bars_1m:     List[np.ndarray] = []
            self._bars_5m:     List[np.ndarray] = []
            self._position_qty:   float = 0.0
            self._position_cost:  float = 0.0
            self._cash:           float = self._cfg.initial_capital
            self._equity:         float = self._cfg.initial_capital
            self._peak_equity:    float = self._cfg.initial_capital
            self._current_step:   int   = 0
            self._last_price:     float = 40_000.0
            self._prev_unrealised:float = 0.0
            self._vcd:            float = 0.0    # cumulative volume delta
            self._vwap_num:       float = 0.0
            self._vwap_den:       float = 0.0
            self._vol_profile     = np.ones(VOL_PROFILE_DIM) / VOL_PROFILE_DIM

        # ── Reset ─────────────────────────────────────────────────────────────

        def reset(self, *, seed=None, options=None):
            if seed is not None:
                np.random.seed(seed)
                random.seed(seed)

            self._reward_calc.reset()
            self._stats.reset()
            self._position_qty    = 0.0
            self._position_cost   = 0.0
            self._cash            = self._cfg.initial_capital
            self._equity          = self._cfg.initial_capital
            self._peak_equity     = self._cfg.initial_capital
            self._current_step    = 0
            self._prev_unrealised = 0.0
            self._vcd             = 0.0
            self._vwap_num        = 0.0
            self._vwap_den        = 0.0

            # Load or generate historical bars
            self._load_bars()

            obs = self._build_obs()
            info = {}
            return (obs, info) if _is_gymnasium() else obs

        # ── Step ──────────────────────────────────────────────────────────────

        def step(self, action: np.ndarray):
            dir_action = int(action[0])   # 0=FLAT,1=LONG,2=SHORT
            qty_action = int(action[1])   # 0..10

            price = self._last_price

            # ── 1. Compute target position ─────────────────────────────────
            qty_frac    = qty_action / (QTY_BINS - 1)    # 0.0 .. 1.0
            max_qty     = (self._cash * self._cfg.max_position_frac) / max(price, 1.0)
            target_qty  = {0: 0.0, 1: max_qty * qty_frac, 2: -max_qty * qty_frac
                          }[dir_action]
            delta_qty   = target_qty - self._position_qty

            # ── 2. Execute fill ──────────────────────────────────────────────
            realised_pnl = 0.0
            n_trades     = 0
            commission   = 0.0

            if abs(delta_qty) >= self._cfg.lot_size:
                direction  = 1 if delta_qty > 0 else -1
                fill_px, slip_cost, comm = self._fill_model.fill(
                    direction, abs(delta_qty), price,
                    avg_vol=self._bars_30s[-1][4] if self._bars_30s else 1000.0
                )
                # Update position (FIFO simplified)
                if self._position_qty == 0:
                    self._position_cost = fill_px
                elif direction * self._position_qty > 0:
                    # Adding to position → weighted avg cost
                    total = self._position_qty + delta_qty
                    self._position_cost = (
                        self._position_cost * self._position_qty + fill_px * delta_qty
                    ) / max(abs(total), 1e-8)
                else:
                    # Reducing / reversing → realise PnL on closed portion
                    closed = min(abs(delta_qty), abs(self._position_qty))
                    realised_pnl = (fill_px - self._position_cost) * closed * \
                                   (1 if self._position_qty > 0 else -1)
                self._position_qty   = target_qty
                self._cash          -= delta_qty * fill_px + comm + slip_cost
                commission           = comm
                n_trades             = 1
                realised_pnl        -= commission

            # ── 3. Advance market data ────────────────────────────────────────
            self._advance_bars()
            price       = self._last_price
            unreal      = (price - self._position_cost) * self._position_qty
            self._equity= self._cash + abs(self._position_qty) * price

            # Update trackers
            self._peak_equity = max(self._peak_equity, self._equity)
            drawdown          = (self._peak_equity - self._equity) / max(self._peak_equity, 1.0)
            self._vcd        += self._bars_30s[-1][4] * (1 if price >= self._bars_30s[-1][0] else -1)

            # VWAP
            self._vwap_num   += price * self._bars_30s[-1][4]
            self._vwap_den   += self._bars_30s[-1][4] + 1e-8
            vwap = self._vwap_num / self._vwap_den

            self._current_step += 1
            is_final = (self._current_step >= self._cfg.episode_steps or
                        drawdown >= self._cfg.max_drawdown_stop or
                        self._equity < self._cfg.initial_capital * self._cfg.min_equity_frac)

            # ── 4. Build obs ──────────────────────────────────────────────────
            obs = self._build_obs()

            # ── 5. Compute reward ─────────────────────────────────────────────
            state = TradingState(
                initial_capital   = self._cfg.initial_capital,
                current_equity    = self._equity,
                cash              = self._cash,
                position_qty      = self._position_qty,
                position_cost     = self._position_cost,
                unrealised_pnl    = unreal,
                realised_pnl      = realised_pnl,
                peak_equity       = self._peak_equity,
                current_drawdown  = drawdown,
                trade_qty_delta   = delta_qty,
                n_trades          = n_trades,
                last_price        = price,
                step              = self._current_step,
                total_steps       = self._cfg.episode_steps,
                is_final_step     = is_final,
                prev_unrealised_pnl = self._prev_unrealised,
            )
            reward, breakdown = self._reward_calc.compute(state)
            self._stats.update(reward, breakdown, state)
            self._prev_unrealised = unreal

            info = dict(
                breakdown = breakdown,
                equity    = self._equity,
                drawdown  = drawdown,
                position  = self._position_qty,
                vwap      = vwap,
                stats     = self._stats.summary() if is_final else {},
            )
            terminated = is_final
            truncated  = False

            if _is_gymnasium():
                return obs, reward, terminated, truncated, info
            return obs, reward, terminated, info

        def render(self, mode="human"):
            pos_side = "LONG" if self._position_qty > 0 else ("SHORT" if self._position_qty < 0 else "FLAT")
            print(f"Step {self._current_step:5d} | Price {self._last_price:10.2f} | "
                  f"Pos {pos_side} {abs(self._position_qty):.3f} | "
                  f"Equity {self._equity:12.2f} | "
                  f"Cash {self._cash:12.2f}")

        # ── Internal helpers ──────────────────────────────────────────────────

        def _load_bars(self) -> None:
            """Load multi-TF bars from DuckDB or fall back to synthetic."""
            n = KLINE_SEQ + self._cfg.episode_steps + 10
            if _DB_AVAILABLE:
                try:
                    db = get_database()
                    sym = self._cfg.symbol.split(".")[0]
                    exc = self._cfg.symbol.split(".")[-1] if "." in self._cfg.symbol else "OKX"
                    from vnpy.trader.constant import Exchange, Interval
                    try:
                        exc_obj = Exchange(exc)
                    except ValueError:
                        exc_obj = Exchange.LOCAL

                    rows = db.load_bar_data(sym, exc_obj, Interval.MINUTE, limit=n)
                    if len(rows) >= KLINE_SEQ:
                        base = np.array([[r.open_price, r.high_price, r.low_price,
                                          r.close_price, r.volume,
                                          r.vwap if hasattr(r, "vwap") else (r.open_price+r.close_price)/2,
                                          r.turnover if hasattr(r, "turnover") else r.volume * r.close_price]
                                         for r in rows], dtype=np.float32)
                        self._full_bars_1m = base
                        # Aggregate to 5m
                        self._full_bars_5m = self._aggregate_bars(base, 5)
                        # Sub-sample to 30s (interpolate; approximate)
                        self._full_bars_30s = self._disaggregate_bars(base)
                        self._last_price    = float(base[-1, 3])
                        self._bars_1m       = list(base[-KLINE_SEQ:])
                        self._bars_5m       = list(self._full_bars_5m[-KLINE_SEQ:])
                        self._bars_30s      = list(self._full_bars_30s[-KLINE_SEQ:])
                        return
                except Exception:
                    pass
            # Fallback: synthetic data
            self._synth_gen = SyntheticDataGenerator(seed=random.randint(0, 99999))
            base = self._synth_gen.generate_episode(n, 60)
            self._full_bars_1m  = base
            self._full_bars_5m  = self._aggregate_bars(base, 5)
            self._full_bars_30s = self._disaggregate_bars(base)
            self._last_price    = float(base[-1, 3])
            self._bars_1m       = list(base[-KLINE_SEQ:])
            self._bars_5m       = list(self._full_bars_5m[-KLINE_SEQ:])
            self._bars_30s      = list(self._full_bars_30s[-KLINE_SEQ:])
            self._ep_bars_ptr   = len(base) - KLINE_SEQ

        def _advance_bars(self) -> None:
            """Pop next bar from episode buffer onto bar queues."""
            if hasattr(self, "_ep_bars_ptr"):
                ptr = self._ep_bars_ptr
                if ptr < len(self._full_bars_1m):
                    self._bars_1m.append(self._full_bars_1m[ptr])
                    if len(self._bars_1m) > KLINE_SEQ:
                        self._bars_1m.pop(0)
                    # 30s: use last 30s row
                    if ptr < len(self._full_bars_30s):
                        self._bars_30s.append(self._full_bars_30s[ptr * 2 % len(self._full_bars_30s)])
                        if len(self._bars_30s) > KLINE_SEQ:
                            self._bars_30s.pop(0)
                    # 5m: every 5 bars
                    if ptr % 5 == 4 and ptr // 5 < len(self._full_bars_5m):
                        self._bars_5m.append(self._full_bars_5m[ptr // 5])
                        if len(self._bars_5m) > KLINE_SEQ:
                            self._bars_5m.pop(0)
                    self._last_price = float(self._full_bars_1m[ptr][3])
                    self._ep_bars_ptr += 1
            else:
                # Synthetic on-the-fly
                new_bar = self._synth_gen.next_bar(60)
                self._bars_1m.append(new_bar)
                if len(self._bars_1m) > KLINE_SEQ: self._bars_1m.pop(0)
                self._bars_30s.append(new_bar)
                if len(self._bars_30s) > KLINE_SEQ: self._bars_30s.pop(0)
                self._last_price = float(new_bar[3])
                if self._current_step % 5 == 0:
                    self._bars_5m.append(new_bar)
                    if len(self._bars_5m) > KLINE_SEQ: self._bars_5m.pop(0)

        def _build_obs(self) -> np.ndarray:
            def _pad(bars, n=KLINE_SEQ, f=KLINE_FEAT):
                a = np.array(bars[-n:], dtype=np.float32) if bars else np.zeros((0, f), dtype=np.float32)
                if len(a) < n:
                    a = np.vstack([np.zeros((n - len(a), f), dtype=np.float32), a])
                return a

            b30 = _pad(self._bars_30s)
            b1m = _pad(self._bars_1m)
            b5m = _pad(self._bars_5m)
            price = self._last_price

            unreal = (price - self._position_cost) * self._position_qty
            vwap   = self._vwap_num / max(self._vwap_den, 1.0)
            poc    = price   # simplified: use current price as POC proxy

            return self._obs_builder.build(
                bars_30s=b30, bars_1m=b1m, bars_5m=b5m,
                footprint=None, orderbook=None,
                mid_price=price, vwap=vwap, poc=poc, vcd=self._vcd,
                position_qty=self._position_qty,
                position_cost=self._position_cost if self._position_qty else price,
                unrealised_pnl=unreal,
                open_order_count=0, open_order_avg=price, open_order_qty=0.0,
                cash=self._cash,
                vol_profile=self._vol_profile,
            )

        @staticmethod
        def _aggregate_bars(bars: np.ndarray, factor: int) -> np.ndarray:
            """Aggregate 1m bars into 5m bars (OHLCV)."""
            n_out = len(bars) // factor
            out   = np.zeros((n_out, bars.shape[1]), dtype=np.float32)
            for i in range(n_out):
                chunk   = bars[i*factor:(i+1)*factor]
                out[i, 0] = chunk[0, 0]          # open
                out[i, 1] = chunk[:, 1].max()    # high
                out[i, 2] = chunk[:, 2].min()    # low
                out[i, 3] = chunk[-1, 3]         # close
                out[i, 4] = chunk[:, 4].sum()    # volume
                out[i, 5] = (chunk[:, 5] * chunk[:, 4]).sum() / max(chunk[:, 4].sum(), 1e-8)  # vwap
                out[i, 6] = chunk[:, 6].sum()    # turnover
            return out

        @staticmethod
        def _disaggregate_bars(bars: np.ndarray) -> np.ndarray:
            """Approximate 30s bars from 1m bars (simple split, shared OHLCV)."""
            out = []
            for bar in bars:
                h1, h2 = bar.copy(), bar.copy()
                mid = (bar[0] + bar[3]) / 2.0
                h1[3] = mid; h2[0] = mid          # first half closes at mid
                h1[4] /= 2; h2[4] /= 2
                h1[6] /= 2; h2[6] /= 2
                out.extend([h1, h2])
            return np.array(out, dtype=np.float32)

    def _is_gymnasium() -> bool:
        try:
            import gymnasium
            return True
        except ImportError:
            return False

else:
    # Stub if gymnasium/gym not available
    class AlphaTraderEnv:  # type: ignore
        def __init__(self, *a, **kw): pass
