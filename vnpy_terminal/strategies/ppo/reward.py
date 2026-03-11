"""
strategy_ppo_reward.py
──────────────────────
Five-Dimension Risk-Adjusted Reward for PPO Trading Strategy
─────────────────────────────────────────────────────────────

Reward engineering is the core of any RL trading system.
A naive 'R = profit' reward causes the model to:
  • Hold massive positions without stops (chases raw PnL)
  • Learn 'small profit, big loss' patterns (asymmetric risk)
  • Overfit to historical noise instead of generalising

This module implements five orthogonal reward dimensions and
combines them into a single scalar R_t with adaptive weights.

────────────────────────────────────────────────────────────
DIMENSION 1 — Risk-Adjusted Return (Drawdown Penalised)
────────────────────────────────────────────────────────────
  R1 = step_pnl / initial_capital
       - λ1 * max(0, current_drawdown - drawdown_threshold)²

  Quadratic penalty (not linear) so that large drawdowns receive
  disproportionately heavy punishment.

────────────────────────────────────────────────────────────
DIMENSION 2 — Sliding-Window Sharpe Ratio
────────────────────────────────────────────────────────────
  R2 = μ_w / (σ_w + ε) - λ2 * turnover_t

  Computed over a rolling window of W steps.
  Rewards 'steady profit' and penalises 'churn'.
  λ2 * turnover adds a synthetic transaction-cost term even if
  the environment doesn't charge commissions explicitly.

────────────────────────────────────────────────────────────
DIMENSION 3 — Potential-Based Shaping (Credit Assignment)
────────────────────────────────────────────────────────────
  Trading PnL is delayed: a buy at step 10 is rewarded at step 20.
  Potential-based shaping adds an intermediate reward proportional
  to *unrealised* PnL progress without breaking the optimal-policy
  equivalence guarantee (Ng et al. 1999):

  R3 = γ * Φ(s') - Φ(s)
  Φ(s) = unrealised_pnl_ratio (position value / cost basis)

  This gives early positive signal when price moves in the
  position's favour, guiding the agent toward profitable holds.

────────────────────────────────────────────────────────────
DIMENSION 4 — Transaction Cost & Slippage Penalty
────────────────────────────────────────────────────────────
  R4 = -λ3 * |Δposition| * (fee_rate + spread_estimate)
       -λ4 * trade_count_penalty   (penalises over-trading)

  Prevents the agent from 'click spamming' tiny trades and helps
  it learn to hold positions through normal noise.

────────────────────────────────────────────────────────────
DIMENSION 5 — Inventory & Risk Limit Penalties
────────────────────────────────────────────────────────────
  R5 = -λ5 * max(0, |position| - pos_limit)         # hard limit breach
       -λ6 * position_concentration_penalty          # all-in penalty
       +λ7 * flat_bonus_if_end_of_session            # encourages flat EOD

────────────────────────────────────────────────────────────
COMPOSITE REWARD
────────────────────────────────────────────────────────────
  R_total = w1*R1 + w2*R2 + w3*R3 + w4*R4 + w5*R5

  Weights are normalised so the composite stays in [-1, +1].
  An adaptive weight schedule (AdaptiveWeightScheduler) increases
  the Sharpe weight and decreases the raw-PnL weight as training
  progresses, mirroring curriculum learning.
"""

from __future__ import annotations

import math
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════════════════════════════
# TRADING STATE  (all values needed by the reward calculator)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TradingState:
    """
    Snapshot of the trading environment at time t.
    Passed to RewardCalculator.compute() each step.
    """
    # Capital & position
    initial_capital:   float = 100_000.0
    current_equity:    float = 100_000.0    # cash + mark-to-market positions
    cash:              float = 100_000.0
    position_qty:      float = 0.0          # signed: + = long, - = short
    position_cost:     float = 0.0          # average entry price
    unrealised_pnl:    float = 0.0
    realised_pnl:      float = 0.0          # step's realised PnL (from fills)

    # Risk metrics
    peak_equity:       float = 100_000.0    # rolling maximum equity
    current_drawdown:  float = 0.0          # (peak - current) / peak

    # Trade activity this step
    trade_qty_delta:   float = 0.0          # change in position size this step
    n_trades:          int   = 0            # number of fills this step
    last_price:        float = 0.0

    # Session info
    step:              int   = 0
    total_steps:       int   = 3600         # steps per episode (e.g. 1 trading day)
    is_final_step:     bool  = False

    # Previous state (for potential shaping)
    prev_unrealised_pnl: float = 0.0

    def equity_return(self) -> float:
        """Single-step return as fraction of initial capital."""
        return (self.current_equity - self.initial_capital) / max(self.initial_capital, 1.0)

    def step_pnl_frac(self) -> float:
        """PnL this step as fraction of initial capital."""
        return self.realised_pnl / max(self.initial_capital, 1.0)

    def position_fraction(self) -> float:
        """|position value| / initial_capital (concentration)."""
        pos_value = abs(self.position_qty) * self.last_price
        return pos_value / max(self.initial_capital, 1.0)


# ═══════════════════════════════════════════════════════════════════════════════
# REWARD CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RewardConfig:
    """All hyperparameters controlling the reward function."""

    # ── Dimension weights ─────────────────────────────────────────────────────
    w1_pnl:        float = 1.0    # weight on R1 (risk-adjusted PnL)
    w2_sharpe:     float = 0.5    # weight on R2 (sliding-window Sharpe)
    w3_potential:  float = 0.3    # weight on R3 (potential shaping)
    w4_cost:       float = 0.2    # weight on R4 (transaction cost)
    w5_inventory:  float = 0.4    # weight on R5 (inventory / risk limits)

    # ── Dimension 1 params ────────────────────────────────────────────────────
    drawdown_threshold:    float = 0.02    # 2 % drawdown trigger
    drawdown_penalty_coef: float = 50.0   # λ1 (quadratic scale)

    # ── Dimension 2 params ────────────────────────────────────────────────────
    sharpe_window:    int   = 60           # W steps
    sharpe_eps:       float = 1e-6         # ε (avoid div-by-zero)
    turnover_penalty: float = 0.01         # λ2

    # ── Dimension 3 params ────────────────────────────────────────────────────
    gamma:            float = 0.99         # discount factor for shaping

    # ── Dimension 4 params ────────────────────────────────────────────────────
    fee_rate:         float = 0.0003       # 0.03% taker fee
    spread_estimate:  float = 0.0002       # estimated half-spread
    trade_count_penalty: float = 0.002     # per-trade penalty (discourages churn)
    max_trades_per_step: int  = 3          # trades above this get extra penalty

    # ── Dimension 5 params ────────────────────────────────────────────────────
    max_position_frac:     float = 0.80    # 80% of capital → breach penalty
    position_breach_coef:  float = 10.0   # λ5
    concentration_coef:    float = 2.0    # λ6 (quadratic concentration term)
    eod_flat_bonus:        float = 0.02   # λ7 (end-of-day flat reward)
    eod_hold_penalty:      float = 0.05   # penalty for holding into session end

    # ── Normalisation ─────────────────────────────────────────────────────────
    reward_clip:      float = 3.0          # clip |R_total| to this value
    scale_factor:     float = 10.0         # multiply before clipping for sensitivity


# ═══════════════════════════════════════════════════════════════════════════════
# ADAPTIVE WEIGHT SCHEDULER
# ═══════════════════════════════════════════════════════════════════════════════

class AdaptiveWeightScheduler:
    """
    Curriculum: gradually shift reward emphasis from raw PnL to Sharpe.

    Iteration 0    → (w1=1.0, w2=0.1) — agent learns basics via PnL signal
    Iteration N/2  → (w1=0.7, w2=0.5) — balance PnL and stability
    Iteration N    → (w1=0.4, w2=1.0) — prioritise Sharpe/risk management

    Smooth interpolation using a logistic schedule.
    """
    def __init__(self, config: RewardConfig,
                 total_iterations: int = 200_000, warmup: int = 10_000):
        self._cfg   = config
        self._total = total_iterations
        self._warm  = warmup
        # Store initial weights
        self._init_w1 = config.w1_pnl
        self._init_w2 = config.w2_sharpe
        self._final_w1 = 0.4
        self._final_w2 = 1.0

    def update(self, iteration: int) -> None:
        """Call this once per training iteration to update config weights."""
        if iteration < self._warm:
            t = 0.0
        else:
            t = (iteration - self._warm) / max(self._total - self._warm, 1)
            t = min(t, 1.0)
        # Logistic schedule for smooth transition
        sigmoid_t = 1.0 / (1.0 + math.exp(-10 * (t - 0.5)))
        self._cfg.w1_pnl    = self._init_w1  + sigmoid_t * (self._final_w1 - self._init_w1)
        self._cfg.w2_sharpe = self._init_w2  + sigmoid_t * (self._final_w2 - self._init_w2)


# ═══════════════════════════════════════════════════════════════════════════════
# REWARD CALCULATOR
# ═══════════════════════════════════════════════════════════════════════════════

class RewardCalculator:
    """
    Stateful reward calculator.  One instance per episode.

    Call reset() at episode start, then compute(state) each step.

    Returns (total_reward, breakdown_dict) where breakdown_dict
    lets the UI display per-dimension contribution for diagnostics.
    """

    def __init__(self, config: Optional[RewardConfig] = None):
        self._cfg    = config or RewardConfig()
        self._window: Deque[float] = deque(maxlen=self._cfg.sharpe_window)
        self._prev_sharpe  = 0.0
        self._episode_pnl  = 0.0          # cumulative realised PnL this episode
        self._step_count   = 0

    def reset(self) -> None:
        self._window.clear()
        self._prev_sharpe = 0.0
        self._episode_pnl = 0.0
        self._step_count  = 0

    # ── Per-step compute ──────────────────────────────────────────────────────

    def compute(self, s: TradingState) -> Tuple[float, Dict[str, float]]:
        """
        Main entry point.  Returns (R_total, breakdown).

        breakdown keys: r1, r2, r3, r4, r5, raw, clipped
        """
        self._step_count  += 1
        self._episode_pnl += s.realised_pnl

        r1 = self._dim1_risk_adjusted(s)
        r2 = self._dim2_sharpe(s)
        r3 = self._dim3_potential(s)
        r4 = self._dim4_cost(s)
        r5 = self._dim5_inventory(s)

        cfg = self._cfg
        raw = (cfg.w1_pnl       * r1 +
               cfg.w2_sharpe    * r2 +
               cfg.w3_potential * r3 +
               cfg.w4_cost      * r4 +
               cfg.w5_inventory * r5)

        raw_scaled = raw * cfg.scale_factor
        clipped    = float(np.clip(raw_scaled, -cfg.reward_clip, cfg.reward_clip))

        return clipped, dict(r1=r1, r2=r2, r3=r3, r4=r4, r5=r5,
                             raw=raw, scaled=raw_scaled, clipped=clipped)

    # ── Dimension 1 — Risk-adjusted PnL ──────────────────────────────────────

    def _dim1_risk_adjusted(self, s: TradingState) -> float:
        """
        R1 = step_pnl_fraction
             - λ1 * max(0, drawdown - threshold)²

        The quadratic term creates a steep 'cliff' when drawdown exceeds
        the threshold, forcing the agent to avoid deep losses.
        """
        pnl_frac   = s.step_pnl_frac()
        dd_excess  = max(0.0, s.current_drawdown - self._cfg.drawdown_threshold)
        dd_penalty = self._cfg.drawdown_penalty_coef * dd_excess ** 2

        # Additional penalty if drawdown is catastrophic (> 10%)
        if s.current_drawdown > 0.10:
            dd_penalty *= 3.0

        return pnl_frac - dd_penalty

    # ── Dimension 2 — Sliding-window Sharpe ──────────────────────────────────

    def _dim2_sharpe(self, s: TradingState) -> float:
        """
        Maintains a rolling window of step returns.
        R2 = sharpe_delta - turnover_penalty

        sharpe_delta = Sharpe_t - Sharpe_{t-1}
        The delta form rewards *improvement* in Sharpe, not the raw level,
        which keeps the gradient signal meaningful throughout training.
        """
        cfg = self._cfg
        self._window.append(s.step_pnl_frac())

        if len(self._window) < 2:
            return 0.0

        arr     = np.array(self._window, dtype=np.float64)
        mu      = arr.mean()
        sigma   = arr.std() + cfg.sharpe_eps
        sharpe  = float(mu / sigma)

        delta   = sharpe - self._prev_sharpe
        self._prev_sharpe = sharpe

        # Turnover penalty: fraction of capital traded this step
        notional      = abs(s.trade_qty_delta) * s.last_price
        turnover_frac = notional / max(s.initial_capital, 1.0)
        turnover_pen  = cfg.turnover_penalty * turnover_frac

        return delta - turnover_pen

    # ── Dimension 3 — Potential-based shaping ────────────────────────────────

    def _dim3_potential(self, s: TradingState) -> float:
        """
        R3 = γ * Φ(s') - Φ(s)

        Φ(s) = unrealised_pnl / initial_capital  (positive for winning positions)

        This satisfies Ng et al.'s potential-based shaping condition and does NOT
        change the optimal policy while providing dense intermediate gradients
        proportional to how much the position has moved in our favour.
        """
        phi_now  = s.unrealised_pnl  / max(s.initial_capital, 1.0)
        phi_prev = s.prev_unrealised_pnl / max(s.initial_capital, 1.0)
        return self._cfg.gamma * phi_now - phi_prev

    # ── Dimension 4 — Transaction cost & slippage ─────────────────────────────

    def _dim4_cost(self, s: TradingState) -> float:
        """
        R4 = -(fee_rate + spread) * notional / capital
             - trade_count_penalty per extra fill
        """
        cfg = self._cfg
        notional     = abs(s.trade_qty_delta) * s.last_price
        cost_frac    = notional * (cfg.fee_rate + cfg.spread_estimate) / max(s.initial_capital, 1.0)

        # Extra penalty for over-trading within a single step
        extra_trades = max(0, s.n_trades - cfg.max_trades_per_step)
        churn_pen    = extra_trades * cfg.trade_count_penalty

        return -(cost_frac + churn_pen)

    # ── Dimension 5 — Inventory & risk limits ─────────────────────────────────

    def _dim5_inventory(self, s: TradingState) -> float:
        """
        R5 = -breach_penalty (if position > limit)
             -concentration_penalty (quadratic in position size)
             +eod_bonus (if flat at session end)
             -eod_hold_penalty (if holding into session end)
        """
        cfg = self._cfg
        pos_frac   = s.position_fraction()
        breach     = max(0.0, pos_frac - cfg.max_position_frac)
        breach_pen = cfg.position_breach_coef * breach ** 2

        # Quadratic concentration: penalise going all-in (but mild for normal positions)
        conc_pen   = cfg.concentration_coef * (pos_frac ** 2) * 0.01

        eod_bonus  = 0.0
        if s.is_final_step:
            if abs(s.position_qty) < 1e-6:
                eod_bonus = cfg.eod_flat_bonus         # reward for clean close
            else:
                eod_bonus = -cfg.eod_hold_penalty      # penalise overnight risk

        return -(breach_pen + conc_pen) + eod_bonus


# ═══════════════════════════════════════════════════════════════════════════════
# EPISODE STATISTICS TRACKER  (for logging / UI display)
# ═══════════════════════════════════════════════════════════════════════════════

class EpisodeStats:
    """
    Accumulates reward components and trading statistics over an episode.
    Passed to DuckDB at episode end via save_scalp_signal / save_strategy_state.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.total_reward    = 0.0
        self.total_pnl       = 0.0
        self.n_trades        = 0
        self.peak_equity     = 0.0
        self.min_equity      = float("inf")
        self.max_drawdown    = 0.0
        self.r1_sum          = 0.0
        self.r2_sum          = 0.0
        self.r3_sum          = 0.0
        self.r4_sum          = 0.0
        self.r5_sum          = 0.0
        self.steps           = 0
        self._returns: List[float] = []

    def update(self, reward: float, breakdown: Dict[str, float], state: TradingState):
        self.steps        += 1
        self.total_reward += reward
        self.total_pnl    += state.realised_pnl
        self.n_trades     += state.n_trades
        self.peak_equity   = max(self.peak_equity,  state.current_equity)
        self.min_equity    = min(self.min_equity,   state.current_equity)
        self.max_drawdown  = max(self.max_drawdown, state.current_drawdown)
        self.r1_sum       += breakdown["r1"]
        self.r2_sum       += breakdown["r2"]
        self.r3_sum       += breakdown["r3"]
        self.r4_sum       += breakdown["r4"]
        self.r5_sum       += breakdown["r5"]
        self._returns.append(state.step_pnl_frac())

    def summary(self) -> Dict[str, float]:
        arr = np.array(self._returns, dtype=np.float64)
        sharpe = float(arr.mean() / (arr.std() + 1e-8)) * math.sqrt(252 * 6.5 * 60)
        return dict(
            total_reward  = round(self.total_reward, 4),
            total_pnl     = round(self.total_pnl,    2),
            n_trades      = self.n_trades,
            max_drawdown  = round(self.max_drawdown, 4),
            annualised_sharpe = round(sharpe, 3),
            r1_avg        = round(self.r1_sum / max(self.steps, 1), 6),
            r2_avg        = round(self.r2_sum / max(self.steps, 1), 6),
            r3_avg        = round(self.r3_sum / max(self.steps, 1), 6),
            r4_avg        = round(self.r4_sum / max(self.steps, 1), 6),
            r5_avg        = round(self.r5_sum / max(self.steps, 1), 6),
        )
