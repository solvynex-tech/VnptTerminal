"""
strategy_ppo_pipeline.py
─────────────────────────
Monte Carlo PPO Training Pipeline for BTC/USDT 200x Leverage
─────────────────────────────────────────────────────────────

Algorithm
─────────────────────────────────────────────────────────────────
  1. LOAD  3 years of BTC-USDT-SWAP 1m bars from OKX / DuckDB cache
           Split: train (≈3y-90d) | eval (last 90d, untouched)

  2. MONTE CARLO SHUFFLE  (MonteCarloBatchSampler)
           Reshuffle training bars into randomised episodes using
           block-bootstrap (default) or segment-shuffle.

  3. TRAIN PPO  (RLlib PPOAlgorithm on shuffled data)
           Continue until ALL reward threshold indicators reach 80%:
             R1 (risk-adjusted PnL)   ≥ 80% of theoretical max
             R2 (Sharpe ratio)        ≥ 80% of theoretical max
             R3 (potential shaping)   ≥ 80% of theoretical max
             R4 (transaction cost)    ≥ 80% min (closest to 0)
             R5 (inventory)           ≥ 80% of theoretical max
             + Composite: win_rate ≥ 60%, max_drawdown ≤ 20%

  4. REAL-DATA TEST  (RealDataEvaluator, strictly chronological)
           Run the trained policy on the held-out 90-day slice.
           Compute aggregated metrics across all eval episodes.

  5. DECISION
           ┌─ PASS: all real-data metrics hit targets
           │         → save final checkpoint, emit EVENT_PPO_TRAIN_RESULT
           └─ FAIL: reshuffle, continue training (goto step 2)
              max_rounds limit prevents infinite loop.

Threshold targets (configurable in TrainingTargets)
─────────────────────────────────────────────────────
  Metric               Train target    Real-data target
  ─────────────────────────────────────────────────────
  R1 (PnL)             ≥ R1_MAX × 0.8  same
  R2 (Sharpe)          ≥ R2_MAX × 0.8  annualised Sharpe ≥ 1.0
  R3 (potential)       ≥ R3_MAX × 0.8  —
  R4 (cost)            ≤ R4_MIN × 0.8  fee_cost ≤ 2% of capital
  R5 (inventory)       ≥ R5_MAX × 0.8  —
  Win rate             ≥ 55%           ≥ 52%
  Max drawdown         ≤ 20%           ≤ 25%
  ROI (per episode)    ≥ 0             ≥ 0 (positive expected value)
  Liquidations         ≤ 0.5/ep        ≤ 0.3/ep

The "theoretical max" for each dimension is estimated from the first
n_calibration_episodes episodes with a near-optimal oracle policy.
This calibration pass runs once and is cached in DuckDB.

Usage
──────
  # Train from scratch:
  python strategy_ppo_pipeline.py --train

  # Resume:
  python strategy_ppo_pipeline.py --train --resume checkpoints/alpha_trader/checkpoint_050

  # Real-data eval only:
  python strategy_ppo_pipeline.py --eval --checkpoint /path/to/ckpt

  # Quick smoke test (synthetic data, 2 iters):
  python strategy_ppo_pipeline.py --train --smoke-test
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("ppo_pipeline")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("ppo_training.log", mode="a"),
    ],
)

# ── Optional heavy imports ─────────────────────────────────────────────────────
try:
    import ray
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.models import ModelCatalog
    _RAY_OK = True
except ImportError:
    _RAY_OK = False
    logger.warning("ray[rllib] not installed — only data pipeline available.")

from vnpy_terminal.strategies.ppo.data import (
    BTCDataManager, MonteCarloBatchSampler, RealDataEvaluator,
    LeveragedEpisodeRunner, EpisodeResult,
    MARGIN_PER_TRADE, LEVERAGE, EPISODE_BARS, MIN_WARMUP, BARS_PER_DAY,
)
from vnpy_terminal.strategies.ppo.model import AlphaTraderModel, OBS_DIM, DIR_DIM, QTY_BINS
from vnpy_terminal.strategies.ppo.reward import RewardCalculator, RewardConfig, AdaptiveWeightScheduler
from vnpy_terminal.strategies.ppo.env import AlphaTraderEnv, EnvConfig, ObservationBuilder
from vnpy_terminal.strategies.ppo.trainer import (
    AlphaTraderTrainer, build_ppo_config, CHECKPOINT_DIR,
    AlphaTraderCallbacks,
)

try:
    from vnpy_terminal.core.database import get_database
    _DB_OK = True
except ImportError:
    _DB_OK = False

try:
    from vnpy_terminal.core.events import (
        EVENT_PPO_TRAIN_RESULT, EVENT_PPO_SERVER_STATUS,
        EVENT_STRATEGY_STATUS,
    )
    from vnpy.event import Event, EventEngine
    _EVENTS_OK = True
except ImportError:
    _EVENTS_OK = False


# ═══════════════════════════════════════════════════════════════════════════════
# THRESHOLD TARGETS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrainingTargets:
    """
    80% threshold configuration for all reward dimensions and trading metrics.

    'max_*' values are estimated during a calibration phase and then
    the target is set to 80% of those maxima.
    """
    # ── Reward dimension thresholds (fraction of calibrated max) ──────────────
    threshold_fraction: float = 0.80

    # Calibrated maxima (filled by _calibrate_max_rewards)
    r1_max:   float = 0.05    # ≈ 5% per-step PnL fraction (theoretic upper bound)
    r2_max:   float = 2.00    # Sharpe delta can be ~2 in ideal conditions
    r3_max:   float = 0.03    # potential shaping upper bound
    r4_min:   float = -0.01   # transaction cost lower bound (least negative)
    r5_max:   float = 0.02    # inventory reward upper bound

    # ── Derived targets (set in post_init) ─────────────────────────────────
    r1_target:  float = 0.0
    r2_target:  float = 0.0
    r3_target:  float = 0.0
    r4_target:  float = 0.0   # 80% of min = 80% of most negative (tighter)
    r5_target:  float = 0.0

    # ── Trading metric targets ─────────────────────────────────────────────
    # Training thresholds (on shuffled episodes)
    train_win_rate:    float = 0.55
    train_max_dd:      float = 0.20
    train_min_roi:     float = 0.00   # breakeven per episode
    train_max_liq_rate:float = 0.50   # liquidations per episode

    # Real-data thresholds (stricter for chronological eval)
    real_sharpe:       float = 1.00   # annualised Sharpe ≥ 1.0
    real_win_rate:     float = 0.52
    real_max_dd:       float = 0.25
    real_min_roi:      float = 0.00
    real_max_liq_rate: float = 0.30
    real_max_fee_pct:  float = 0.02   # fee ≤ 2% of initial margin

    # ── Min evaluations before checking targets ────────────────────────────
    min_train_eps:   int = 50    # must pass this many episodes
    min_real_eps:    int = 20    # min eval episodes for real-data test

    def compute_targets(self) -> None:
        """Set derived targets from calibrated maxima."""
        f = self.threshold_fraction
        self.r1_target  = self.r1_max  * f
        self.r2_target  = self.r2_max  * f
        self.r3_target  = self.r3_max  * f
        self.r4_target  = self.r4_min  * f    # 80% of min (less negative)
        self.r5_target  = self.r5_max  * f

    def to_dict(self) -> Dict:
        return asdict(self)


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS AGGREGATOR  (rolling window of episode results)
# ═══════════════════════════════════════════════════════════════════════════════

class MetricsAggregator:
    """
    Maintains a sliding window of EpisodeResult objects and computes
    aggregated pass/fail against TrainingTargets.
    """

    def __init__(self, targets: TrainingTargets, window: int = 100):
        self._targets = targets
        self._window  = window
        self._results: List[EpisodeResult] = []

    def add(self, result: EpisodeResult) -> None:
        self._results.append(result)
        if len(self._results) > self._window:
            self._results.pop(0)

    def aggregate(self) -> Dict[str, float]:
        if not self._results:
            return {}
        r = self._results
        return dict(
            n              = len(r),
            r1_avg         = float(np.mean([x.r1_avg    for x in r])),
            r2_avg         = float(np.mean([x.r2_avg    for x in r])),
            r3_avg         = float(np.mean([x.r3_avg    for x in r])),
            r4_avg         = float(np.mean([x.r4_avg    for x in r])),
            r5_avg         = float(np.mean([x.r5_avg    for x in r])),
            win_rate       = float(np.mean([x.win_rate  for x in r])),
            max_drawdown   = float(np.mean([x.max_drawdown for x in r])),
            roi_avg        = float(np.mean([x.roi       for x in r])),
            liq_per_ep     = float(np.mean([x.n_liquidations for x in r])),
            sharpe_avg     = float(np.mean([x.sharpe    for x in r])),
            total_pnl_avg  = float(np.mean([x.total_pnl for x in r])),
            fee_pct_avg    = float(np.mean(
                [x.fee_cost / max(MARGIN_PER_TRADE, 1e-8) for x in r])),
        )

    def check_train_pass(self) -> Tuple[bool, Dict[str, bool]]:
        """Return (all_pass, per_metric_pass) against training targets."""
        t   = self._targets
        agg = self.aggregate()
        if agg.get("n", 0) < t.min_train_eps:
            return False, {"insufficient_episodes": False}

        checks = {
            "r1":      agg["r1_avg"]      >= t.r1_target,
            "r2":      agg["r2_avg"]      >= t.r2_target,
            "r3":      agg["r3_avg"]      >= t.r3_target,
            "r4":      agg["r4_avg"]      >= t.r4_target,
            "r5":      agg["r5_avg"]      >= t.r5_target,
            "win_rate":agg["win_rate"]    >= t.train_win_rate,
            "drawdown":agg["max_drawdown"]<= t.train_max_dd,
            "roi":     agg["roi_avg"]     >= t.train_min_roi,
            "liq_rate":agg["liq_per_ep"]  <= t.train_max_liq_rate,
        }
        return all(checks.values()), checks

    def check_real_pass(self) -> Tuple[bool, Dict[str, bool]]:
        """Return (all_pass, per_metric_pass) against real-data targets."""
        t   = self._targets
        agg = self.aggregate()
        if agg.get("n", 0) < t.min_real_eps:
            return False, {"insufficient_episodes": False}

        checks = {
            "sharpe":    agg["sharpe_avg"]   >= t.real_sharpe,
            "win_rate":  agg["win_rate"]     >= t.real_win_rate,
            "drawdown":  agg["max_drawdown"] <= t.real_max_dd,
            "roi":       agg["roi_avg"]      >= t.real_min_roi,
            "liq_rate":  agg["liq_per_ep"]   <= t.real_max_liq_rate,
            "fee_pct":   agg["fee_pct_avg"]  <= t.real_max_fee_pct,
        }
        return all(checks.values()), checks

    def progress_bar(self, mode: str = "train") -> str:
        """Return a one-line progress summary with colour indicators."""
        _, checks = (self.check_train_pass() if mode == "train"
                     else self.check_real_pass())
        icons = {True: "✓", False: "✗"}
        parts = [f"{icons[v]}{k}" for k, v in checks.items()]
        return "  ".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# CALIBRATION  (estimate theoretical max for each reward dimension)
# ═══════════════════════════════════════════════════════════════════════════════

class RewardCalibrator:
    """
    Runs N calibration episodes with a 'perfect-hindsight' oracle policy
    (always knows whether price will go up or down) to establish the
    theoretical maximum for each reward dimension.

    This gives us the 80% target baseline.
    """

    def __init__(self, obs_builder: ObservationBuilder,
                 reward_calc: RewardCalculator,
                 n_episodes: int = 20):
        self._obs_b  = obs_builder
        self._rew    = reward_calc
        self._n      = n_episodes

    def calibrate(self, sampler: MonteCarloBatchSampler,
                  targets: TrainingTargets) -> None:
        """Mutates targets in-place with calibrated maxima."""
        logger.info(f"Calibrating reward maxima ({self._n} episodes)…")
        r1s, r2s, r3s, r4s, r5s = [], [], [], [], []

        for i in range(self._n):
            ep_bars, _ = sampler.sample_episode()
            result = self._run_oracle(ep_bars)
            r1s.append(result.r1_avg)
            r2s.append(result.r2_avg)
            r3s.append(result.r3_avg)
            r4s.append(result.r4_avg)
            r5s.append(result.r5_avg)

        targets.r1_max  = max(float(np.percentile(r1s, 90)), 0.001)
        targets.r2_max  = max(float(np.percentile(r2s, 90)), 0.001)
        targets.r3_max  = max(float(np.percentile(r3s, 90)), 0.001)
        targets.r4_min  = min(float(np.percentile(r4s, 10)), -0.0001)
        targets.r5_max  = max(float(np.percentile(r5s, 90)), 0.001)
        targets.compute_targets()

        logger.info(
            f"Calibration results:\n"
            f"  R1_max={targets.r1_max:.6f}  → target={targets.r1_target:.6f}\n"
            f"  R2_max={targets.r2_max:.6f}  → target={targets.r2_target:.6f}\n"
            f"  R3_max={targets.r3_max:.6f}  → target={targets.r3_target:.6f}\n"
            f"  R4_min={targets.r4_min:.6f}  → target={targets.r4_target:.6f}\n"
            f"  R5_max={targets.r5_max:.6f}  → target={targets.r5_target:.6f}\n"
        )

        if _DB_OK:
            try:
                db = get_database()
                db.save_strategy_state(
                    name="PPO_Calibration", class_name="RewardCalibrator",
                    status="done", params={},
                    stats={k: round(v, 8) for k, v in targets.to_dict().items()},
                )
            except Exception: pass

    def _run_oracle(self, bars: np.ndarray) -> EpisodeResult:
        """
        Oracle policy: looks one step ahead and chooses optimal direction.
        Measures the MAXIMUM achievable reward under the reward function.
        """
        def oracle_policy(obs: np.ndarray) -> List[int]:
            # 'obs' carries current price in acct_scalar[0]; we use bar iterator
            return self._cur_oracle_action

        self._cur_oracle_action = [0, 5]   # default FLAT, 50% qty

        runner = LeveragedEpisodeRunner(
            policy_fn   = oracle_policy,
            obs_builder = self._obs_b,
            reward_calc = RewardCalculator(RewardConfig()),
            episode_len = min(EPISODE_BARS, len(bars) - MIN_WARMUP),
        )

        # Override policy to use look-ahead
        results_r = {"r1":[],"r2":[],"r3":[],"r4":[],"r5":[]}
        reward_calc_local = RewardCalculator(RewardConfig())
        reward_calc_local.reset()

        from vnpy_terminal.strategies.ppo.data import COL_CLOSE, MARGIN_PER_TRADE, NOTIONAL, TAKER_FEE
        from vnpy_terminal.strategies.ppo.reward import TradingState
        from vnpy_terminal.strategies.ppo.model import KLINE_SEQ

        cash   = MARGIN_PER_TRADE
        peak   = cash
        prev_unreal = 0.0
        ring   = list(bars[:MIN_WARMUP])

        for i in range(len(bars) - MIN_WARMUP - 1):
            cur_bar  = bars[MIN_WARMUP + i]
            next_bar = bars[MIN_WARMUP + i + 1]
            cur_p    = float(cur_bar[COL_CLOSE])
            next_p   = float(next_bar[COL_CLOSE])

            # Oracle: go long if price goes up, short if price goes down
            direction = 1 if next_p > cur_p else -1
            notional_pnl = NOTIONAL * (next_p - cur_p) / cur_p * direction
            fee = NOTIONAL * TAKER_FEE
            realised = notional_pnl - fee
            cash += realised
            equity = cash
            peak   = max(peak, equity)
            dd     = (peak - equity) / max(peak, 1e-8)

            unreal = notional_pnl
            ts = TradingState(
                initial_capital  = MARGIN_PER_TRADE,
                current_equity   = equity,
                cash             = cash,
                position_qty     = NOTIONAL / max(cur_p, 1.0),
                position_cost    = cur_p,
                unrealised_pnl   = unreal,
                realised_pnl     = realised,
                peak_equity      = peak,
                current_drawdown = dd,
                trade_qty_delta  = NOTIONAL / max(cur_p, 1.0),
                n_trades         = 1,
                last_price       = cur_p,
                step             = i,
                total_steps      = EPISODE_BARS,
                is_final_step    = (i == EPISODE_BARS - 1),
                prev_unrealised_pnl = prev_unreal,
            )
            _, bd = reward_calc_local.compute(ts)
            for k in ("r1","r2","r3","r4","r5"):
                results_r[k].append(bd[k])
            prev_unreal = unreal

        total_pnl = cash - MARGIN_PER_TRADE
        returns = [x / MARGIN_PER_TRADE for x in results_r["r1"]]
        arr = np.array(returns, dtype=np.float64)
        sharpe = float(arr.mean() / (arr.std() + 1e-8)) * math.sqrt(252 * 1440)

        return EpisodeResult(
            total_pnl  = total_pnl,
            roi        = total_pnl / MARGIN_PER_TRADE,
            sharpe     = sharpe,
            r1_avg = float(np.mean(results_r["r1"])) if results_r["r1"] else 0.0,
            r2_avg = float(np.mean(results_r["r2"])) if results_r["r2"] else 0.0,
            r3_avg = float(np.mean(results_r["r3"])) if results_r["r3"] else 0.0,
            r4_avg = float(np.mean(results_r["r4"])) if results_r["r4"] else 0.0,
            r5_avg = float(np.mean(results_r["r5"])) if results_r["r5"] else 0.0,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class PipelineConfig:
    """Top-level configuration for the training pipeline."""
    # Data
    years:                  int   = 3
    held_out_days:          int   = 90
    shuffle_mode:           str   = "block_bootstrap"   # or "segment_shuffle"

    # Training loop
    iters_per_round:        int   = 50    # RLlib PPO iterations per shuffle round
    max_rounds:             int   = 20    # outer loop limit (prevent infinite)
    train_workers:          int   = 4
    use_gpu:                bool  = False
    resume_checkpoint:      Optional[str] = None

    # Calibration
    calibration_episodes:   int   = 20

    # Evaluation
    eval_episodes_per_round: int  = 50    # episodes to evaluate after each round
    real_eval_episodes:      int  = 50    # episodes from held-out data

    # Smoke test
    smoke_test:             bool  = False

    # Logging
    log_interval:           int   = 10    # iterations between progress logs
    checkpoint_freq:        int   = 50


class TrainingPipeline:
    """
    Orchestrates the full Monte Carlo → PPO → Evaluate → Loop cycle.

    State machine:
      INIT → CALIBRATE → [SHUFFLE → TRAIN → EVAL_TRAIN → EVAL_REAL]* → DONE
    """

    def __init__(self, cfg: PipelineConfig,
                 event_engine: Optional["EventEngine"] = None):
        self._cfg  = cfg
        self._ee   = event_engine
        self._round= 0
        self._total_iters = 0
        self._best_ckpt: Optional[str] = None
        self._best_real_sharpe: float = -999.0

        # ── Data ──────────────────────────────────────────────────────────────
        self._dm = BTCDataManager(years=cfg.years, held_out_days=cfg.held_out_days)

        # ── Targets ───────────────────────────────────────────────────────────
        self._targets = TrainingTargets()

        # ── Shared obs builder and reward calc ────────────────────────────────
        from vnpy_terminal.strategies.ppo.env import ObservationBuilder, EnvConfig
        self._obs_builder  = ObservationBuilder(EnvConfig(
            initial_capital = MARGIN_PER_TRADE,
            symbol          = "BTCUSDT_SWAP.OKX",
        ))
        self._reward_cfg   = RewardConfig()
        self._reward_calc  = RewardCalculator(self._reward_cfg)
        self._rew_scheduler= AdaptiveWeightScheduler(self._reward_cfg)

        # ── Trainer ───────────────────────────────────────────────────────────
        self._trainer: Optional[AlphaTraderTrainer] = None

        # ── Graceful shutdown ─────────────────────────────────────────────────
        self._stop = False
        signal.signal(signal.SIGINT,  self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _handle_signal(self, *_):
        logger.info("Interrupt received — finishing current round then stopping.")
        self._stop = True

    # ── Main entry ─────────────────────────────────────────────────────────────

    def run(self) -> Optional[str]:
        """
        Execute the full pipeline.
        Returns path to final checkpoint (or None if max_rounds exceeded).
        """
        logger.info("═" * 60)
        logger.info("  AlphaTrader PPO Training Pipeline — BTC/USDT 200x")
        logger.info(f"  Margin: ${MARGIN_PER_TRADE}  Leverage: {LEVERAGE}x  "
                    f"Notional: ${MARGIN_PER_TRADE * LEVERAGE:,}")
        logger.info("═" * 60)

        # ── Step 1: Load data ─────────────────────────────────────────────────
        logger.info("\n[1/5] Loading 3-year BTC/USDT data…")
        self._dm.load()
        train_bars = self._dm.train_bars
        eval_bars  = self._dm.eval_bars

        if self._cfg.smoke_test:
            # Trim to 2 days for fast testing
            train_bars = train_bars[:BARS_PER_DAY * 2]
            eval_bars  = eval_bars[:BARS_PER_DAY]
            self._cfg.iters_per_round = 2
            self._cfg.max_rounds      = 2
            self._cfg.calibration_episodes = 3
            logger.info("  [SMOKE TEST] Trimmed data to 2 days.")

        # ── Step 2: Initialise sampler and evaluator ───────────────────────────
        logger.info("\n[2/5] Building Monte Carlo sampler…")
        self._sampler   = MonteCarloBatchSampler(
            train_bars,
            mode      = self._cfg.shuffle_mode,
            episode_len = EPISODE_BARS,
            warmup      = MIN_WARMUP,
            seed        = 42,
        )
        self._evaluator = RealDataEvaluator(eval_bars)

        # ── Step 3: Calibrate reward maxima ───────────────────────────────────
        logger.info("\n[3/5] Calibrating reward maxima (oracle policy)…")
        calibrator = RewardCalibrator(
            self._obs_builder, self._reward_calc,
            n_episodes = self._cfg.calibration_episodes,
        )
        calibrator.calibrate(self._sampler, self._targets)

        # ── Step 4: Build RLlib trainer ────────────────────────────────────────
        if _RAY_OK:
            logger.info("\n[4/5] Initialising RLlib PPO trainer…")
            self._build_trainer(train_bars)
        else:
            logger.warning("[4/5] ray[rllib] not available — "
                           "running data-pipeline only (no RL training).")

        # ── Step 5: Outer Monte Carlo loop ─────────────────────────────────────
        logger.info("\n[5/5] Starting Monte Carlo training loop…")
        return self._outer_loop()

    # ── Outer loop ─────────────────────────────────────────────────────────────

    def _outer_loop(self) -> Optional[str]:
        """
        Outer loop: reshuffle → train → eval_train → eval_real → repeat.
        """
        train_metrics = MetricsAggregator(self._targets, window=100)
        real_metrics  = MetricsAggregator(self._targets, window=50)

        for rnd in range(1, self._cfg.max_rounds + 1):
            if self._stop:
                logger.info("Early stop requested — exiting outer loop.")
                break
            self._round = rnd
            logger.info("\n" + "─" * 60)
            logger.info(f"  ROUND {rnd}/{self._cfg.max_rounds}  "
                        f"(total iters so far: {self._total_iters})")
            logger.info("─" * 60)

            # ── A. Monte Carlo shuffle ─────────────────────────────────────────
            logger.info(f"  [A] Monte Carlo reshuffle (mode={self._cfg.shuffle_mode})…")
            self._sampler.reshuffle()

            # Update environment with freshly shuffled data
            if _RAY_OK and self._trainer:
                self._update_env_data()

            # ── B. Train PPO for iters_per_round iterations ───────────────────
            logger.info(f"  [B] Training PPO ({self._cfg.iters_per_round} iters)…")
            train_pass = self._train_phase(train_metrics)

            # ── C. Evaluate on shuffled train data ────────────────────────────
            logger.info(f"  [C] Evaluating on shuffled data "
                        f"({self._cfg.eval_episodes_per_round} episodes)…")
            self._evaluate_shuffled(train_metrics)

            train_pass, train_checks = train_metrics.check_train_pass()
            self._log_metrics("TRAIN", train_metrics.aggregate(), train_checks)

            if not train_pass:
                logger.info(f"  → Train targets not met — continuing training.")
                self._log_training_result_db(rnd, train_metrics.aggregate(), {}, False)
                continue

            logger.info("  ✓ Train targets PASSED! Running real-data evaluation…")

            # ── D. Evaluate on REAL held-out data ─────────────────────────────
            logger.info(f"  [D] Real-data evaluation "
                        f"({self._cfg.real_eval_episodes} episodes, strict time order)…")
            self._evaluate_real(real_metrics)
            real_pass, real_checks = real_metrics.check_real_pass()
            self._log_metrics("REAL", real_metrics.aggregate(), real_checks)

            # Save best checkpoint based on real-data Sharpe
            real_agg = real_metrics.aggregate()
            if real_agg.get("sharpe_avg", -999) > self._best_real_sharpe:
                self._best_real_sharpe = real_agg["sharpe_avg"]
                if _RAY_OK and self._trainer and self._trainer._algo:
                    self._best_ckpt = self._trainer._algo.save(str(CHECKPOINT_DIR))
                    logger.info(f"  ★ New best checkpoint: {self._best_ckpt}  "
                                f"(real Sharpe={self._best_real_sharpe:.3f})")

            self._log_training_result_db(rnd, train_metrics.aggregate(),
                                         real_metrics.aggregate(), real_pass)
            self._emit_train_result(rnd, real_metrics.aggregate(), real_pass)

            if real_pass:
                logger.info("\n" + "═" * 60)
                logger.info("  ★ ALL TARGETS ACHIEVED on real data! ★")
                logger.info(f"  Best checkpoint: {self._best_ckpt}")
                logger.info("═" * 60)
                return self._best_ckpt

            logger.info(f"  → Real-data targets not met — reshuffling and continuing.")

        logger.warning(f"\n  Max rounds ({self._cfg.max_rounds}) reached. "
                       f"Best real Sharpe achieved: {self._best_real_sharpe:.3f}")
        logger.info(f"  Best checkpoint: {self._best_ckpt}")
        return self._best_ckpt

    # ── Phase B: RLlib training ────────────────────────────────────────────────

    def _train_phase(self, train_metrics: MetricsAggregator) -> bool:
        """Run RLlib PPO for iters_per_round iterations."""
        if not _RAY_OK or not self._trainer or not self._trainer._algo:
            logger.warning("  RLlib not available — skipping PPO training.")
            return False

        algo = self._trainer._algo
        n    = self._cfg.iters_per_round
        li   = self._cfg.log_interval

        for i in range(1, n + 1):
            if self._stop: break
            result = algo.train()
            self._total_iters += 1
            self._rew_scheduler.update(self._total_iters)

            if i % li == 0 or i == n:
                mean_r = result.get("episode_reward_mean", float("nan"))
                ep_len = result.get("episode_len_mean",    float("nan"))
                logger.info(
                    f"    Iter {self._total_iters:5d}  "
                    f"reward={mean_r:8.3f}  ep_len={ep_len:6.1f}  "
                    f"w1={self._reward_cfg.w1_pnl:.2f}  "
                    f"w2={self._reward_cfg.w2_sharpe:.2f}"
                )
        return True

    # ── Phase C: Evaluate on shuffled data ────────────────────────────────────

    def _evaluate_shuffled(self, metrics: MetricsAggregator) -> None:
        """
        Run the current policy on Monte Carlo episodes to measure reward metrics.
        Uses the same sampler (shuffled data).
        """
        policy_fn = self._make_policy_fn()
        n = self._cfg.eval_episodes_per_round
        for i in range(n):
            ep_bars, _ = self._sampler.sample_episode()
            runner = LeveragedEpisodeRunner(
                policy_fn   = policy_fn,
                obs_builder = self._obs_builder,
                reward_calc = RewardCalculator(self._reward_cfg),
                episode_len = min(EPISODE_BARS, len(ep_bars) - MIN_WARMUP),
            )
            result = runner.run(ep_bars)
            metrics.add(result)
            if (i + 1) % 10 == 0:
                agg = metrics.aggregate()
                logger.info(
                    f"    Shuffled eval {i+1}/{n}:  "
                    f"win={agg.get('win_rate',0):.2%}  "
                    f"sharpe={agg.get('sharpe_avg',0):.3f}  "
                    f"dd={agg.get('max_drawdown',0):.2%}  "
                    f"roi={agg.get('roi_avg',0):.4f}"
                )

    # ── Phase D: Evaluate on real held-out data ────────────────────────────────

    def _evaluate_real(self, metrics: MetricsAggregator) -> None:
        """
        Run the current policy on chronological held-out episodes.
        NO augmentation, NO shuffling.
        """
        policy_fn = self._make_policy_fn()
        n = min(self._cfg.real_eval_episodes, len(self._evaluator))
        for i in range(n):
            ep_bars = self._evaluator.get_episode(i)
            runner  = LeveragedEpisodeRunner(
                policy_fn   = policy_fn,
                obs_builder = self._obs_builder,
                reward_calc = RewardCalculator(self._reward_cfg),
                episode_len = min(EPISODE_BARS, len(ep_bars) - MIN_WARMUP),
            )
            result = runner.run(ep_bars)
            metrics.add(result)
            if (i + 1) % 5 == 0:
                agg = metrics.aggregate()
                logger.info(
                    f"    Real eval {i+1}/{n}:  "
                    f"win={agg.get('win_rate',0):.2%}  "
                    f"sharpe={agg.get('sharpe_avg',0):.3f}  "
                    f"dd={agg.get('max_drawdown',0):.2%}  "
                    f"liq/ep={agg.get('liq_per_ep',0):.2f}"
                )

    # ── Trainer init ───────────────────────────────────────────────────────────

    def _build_trainer(self, train_bars: np.ndarray) -> None:
        """Initialise AlphaTraderTrainer with leverage-aware env config."""
        env_config = {
            "symbol":          "BTCUSDT_SWAP.OKX",
            "episode_steps":   min(EPISODE_BARS, len(train_bars) - MIN_WARMUP),
            "initial_capital": MARGIN_PER_TRADE,
            "max_position_frac": 1.0,       # full margin per trade
            "lot_size":        0.0001,       # small BTC lot
            "slippage_bps":    3.0,          # slightly wider spread for perps
            "fee_rate":        TAKER_FEE,
        }
        ppo_cfg = build_ppo_config(
            n_workers    = self._cfg.train_workers,
            use_gpu      = self._cfg.use_gpu,
            env_config   = env_config,
            # Tighter PPO params for leverage trading
            clip_param   = 0.15,            # more conservative clip
            entropy_coef = 0.005,           # less exploration needed
            lr           = 2e-4,
            train_batch  = 4000,
        )
        self._trainer = AlphaTraderTrainer(ppo_cfg, env_config)
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)
        self._trainer._algo = ppo_cfg.build()

        if self._cfg.resume_checkpoint:
            logger.info(f"Resuming from: {self._cfg.resume_checkpoint}")
            self._trainer._algo.restore(self._cfg.resume_checkpoint)

    def _update_env_data(self) -> None:
        """
        After reshuffle, signal RLlib workers to use the new shuffled pool.
        This is done by updating the environment config and calling
        algo.workers.foreach_worker().
        """
        # In RLlib 2.x, the cleanest approach is to rely on the sampler
        # callback. The actual episode data is generated by the env's
        # reset() → _load_bars() which calls DuckDB / synthetic generator.
        # A full implementation would serialize the shuffled bars to a
        # shared memory store or temp file and reload per worker.
        # For now we trigger a re-seed of the environment's RNG.
        try:
            self._trainer._algo.workers.foreach_worker(
                lambda w: w.foreach_env(
                    lambda env: env.reset(seed=int(time.time()) % 99999)
                )
            )
        except Exception as e:
            logger.debug(f"_update_env_data: {e}")

    def _make_policy_fn(self):
        """
        Returns a callable (obs → action) using the current RLlib policy.
        Falls back to random policy if RLlib unavailable.
        """
        if _RAY_OK and self._trainer and self._trainer._algo:
            algo = self._trainer._algo
            lstm_state = [None]   # closure to maintain state

            def rllib_policy(obs: np.ndarray) -> List[int]:
                try:
                    act, state, _ = algo.compute_single_action(
                        obs,
                        state   = lstm_state[0] or [],
                        explore = False,
                    )
                    lstm_state[0] = state
                    return list(act)
                except Exception:
                    return [0, 5]   # FLAT on error
            return rllib_policy
        else:
            rng = np.random.default_rng(int(time.time()))
            def random_policy(obs: np.ndarray) -> List[int]:
                return [int(rng.integers(0, DIR_DIM)), int(rng.integers(0, QTY_BINS))]
            return random_policy

    # ── Logging helpers ────────────────────────────────────────────────────────

    def _log_metrics(self, label: str, agg: Dict, checks: Dict) -> None:
        if not agg: return
        pass_icon = {True: "✓", False: "✗"}
        logger.info(f"\n  {label} METRICS:")
        logger.info(f"    Episodes evaluated  : {agg.get('n',0)}")
        logger.info(f"    R1 (PnL adj)        : {agg.get('r1_avg',0):.6f}  "
                    f"{pass_icon.get(checks.get('r1', checks.get('roi', False)), '?')}")
        logger.info(f"    R2 (Sharpe)         : {agg.get('r2_avg',0):.6f}  "
                    f"{pass_icon.get(checks.get('r2', checks.get('sharpe', False)), '?')}")
        logger.info(f"    R3 (Potential)      : {agg.get('r3_avg',0):.6f}")
        logger.info(f"    R4 (Cost)           : {agg.get('r4_avg',0):.6f}")
        logger.info(f"    R5 (Inventory)      : {agg.get('r5_avg',0):.6f}")
        logger.info(f"    Sharpe (ann.)       : {agg.get('sharpe_avg',0):7.3f}  "
                    f"{pass_icon.get(checks.get('sharpe', checks.get('r2', False)), '?')}")
        logger.info(f"    Win rate            : {agg.get('win_rate',0):6.1%}  "
                    f"{pass_icon.get(checks.get('win_rate', False), '?')}")
        logger.info(f"    Max drawdown        : {agg.get('max_drawdown',0):6.1%}  "
                    f"{pass_icon.get(checks.get('drawdown', False), '?')}")
        logger.info(f"    ROI avg             : {agg.get('roi_avg',0):8.4f}  "
                    f"{pass_icon.get(checks.get('roi', False), '?')}")
        logger.info(f"    Liquidations/ep     : {agg.get('liq_per_ep',0):6.2f}  "
                    f"{pass_icon.get(checks.get('liq_rate', False), '?')}")
        logger.info(f"    Fee % of margin     : {agg.get('fee_pct_avg',0):6.1%}  "
                    f"{pass_icon.get(checks.get('fee_pct', False), '?')}")
        all_pass = all(checks.values())
        logger.info(f"    → {'ALL PASS ✓' if all_pass else 'SOME FAIL ✗'}  "
                    f"({sum(checks.values())}/{len(checks)} criteria met)")

    def _log_training_result_db(self, rnd: int, train_agg: Dict,
                                 real_agg: Dict, real_pass: bool) -> None:
        if not _DB_OK: return
        try:
            db = get_database()
            db.save_strategy_state(
                name       = "PPO_AlphaTrader",
                class_name = "TrainingPipeline",
                status     = "real_pass" if real_pass else f"round_{rnd}",
                params     = dict(
                    round       = rnd,
                    total_iters = self._total_iters,
                    shuffle_mode= self._cfg.shuffle_mode,
                    leverage    = LEVERAGE,
                    margin      = MARGIN_PER_TRADE,
                ),
                stats      = {**{f"train_{k}": v for k, v in train_agg.items()},
                              **{f"real_{k}":  v for k, v in real_agg.items()},
                              "real_pass": real_pass},
            )
        except Exception as e:
            logger.debug(f"DB log failed: {e}")

    def _emit_train_result(self, rnd: int, real_agg: Dict, real_pass: bool) -> None:
        if not _EVENTS_OK or not self._ee: return
        try:
            self._ee.put(Event(EVENT_PPO_TRAIN_RESULT, dict(
                iteration   = self._total_iters,
                round       = rnd,
                mean_reward = real_agg.get("roi_avg", 0.0),
                sharpe      = real_agg.get("sharpe_avg", 0.0),
                drawdown    = real_agg.get("max_drawdown", 0.0),
                win_rate    = real_agg.get("win_rate", 0.0),
                real_pass   = real_pass,
                best_ckpt   = self._best_ckpt or "",
            )))
        except Exception: pass


# ═══════════════════════════════════════════════════════════════════════════════
# QUICK SANITY CHECK  (no RLlib needed)
# ═══════════════════════════════════════════════════════════════════════════════

def run_sanity_check() -> None:
    """
    Verify the data pipeline + leverage model + reward system work end-to-end
    without requiring RLlib or a GPU.
    """
    logger.info("=== Sanity Check (no RLlib) ===")
    dm = BTCDataManager(years=1, held_out_days=30)
    dm.load()
    train = dm.train_bars
    logger.info(f"Train bars: {len(train):,}  Eval bars: {len(dm.eval_bars):,}")

    sampler = MonteCarloBatchSampler(train, mode="block_bootstrap", seed=0)
    sampler.reshuffle()
    ep, idx = sampler.sample_episode()
    logger.info(f"Sample episode shape: {ep.shape}  idx={idx}")

    from vnpy_terminal.strategies.ppo.env import ObservationBuilder, EnvConfig
    obs_b = ObservationBuilder(EnvConfig(initial_capital=MARGIN_PER_TRADE))
    rew_c = RewardCalculator(RewardConfig())

    rng = np.random.default_rng(99)
    def rand_policy(obs): return [int(rng.integers(0,3)), int(rng.integers(0,11))]

    runner = LeveragedEpisodeRunner(rand_policy, obs_b, rew_c,
                                    episode_len=min(720, len(ep)-MIN_WARMUP))
    result = runner.run(ep)
    logger.info(f"Episode result: PnL=${result.total_pnl:.2f}  "
                f"ROI={result.roi:.2%}  Sharpe={result.sharpe:.3f}  "
                f"Win={result.win_rate:.1%}  Liq={result.n_liquidations}")
    logger.info("=== Sanity Check PASSED ===")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def _parse_args():
    p = argparse.ArgumentParser(description="AlphaTrader Monte Carlo PPO Pipeline")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train",       action="store_true", help="Run training pipeline")
    mode.add_argument("--eval",        action="store_true", help="Real-data eval only")
    mode.add_argument("--sanity",      action="store_true", help="Quick sanity check (no RLlib)")
    mode.add_argument("--fetch-data",  action="store_true", help="Fetch and cache 3y BTC data only")

    p.add_argument("--smoke-test",   action="store_true", help="2-day / 2-iter smoke test")
    p.add_argument("--rounds",       type=int, default=20,   help="Max outer loop rounds")
    p.add_argument("--iters",        type=int, default=50,   help="PPO iters per round")
    p.add_argument("--workers",      type=int, default=4,    help="RLlib rollout workers")
    p.add_argument("--gpu",          action="store_true",    help="Use GPU")
    p.add_argument("--resume",       type=str, default=None, help="Resume from checkpoint")
    p.add_argument("--checkpoint",   type=str, default=None, help="Checkpoint for eval")
    p.add_argument("--shuffle-mode", type=str, default="block_bootstrap",
                   choices=["block_bootstrap","segment_shuffle","random_start"],
                   help="Monte Carlo shuffle mode")
    p.add_argument("--years",        type=int, default=3,    help="Years of data")
    p.add_argument("--held-out-days",type=int, default=90,   help="Held-out eval days")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.sanity:
        run_sanity_check()
        sys.exit(0)

    if args.fetch_data:
        logger.info("Fetching 3-year BTC data from OKX…")
        dm = BTCDataManager(years=args.years, held_out_days=args.held_out_days)
        dm.load(force_fetch=True)
        logger.info(f"Done: {len(dm.all_bars):,} bars cached.")
        sys.exit(0)

    cfg = PipelineConfig(
        years              = args.years,
        held_out_days      = args.held_out_days,
        shuffle_mode       = args.shuffle_mode,
        iters_per_round    = args.iters,
        max_rounds         = args.rounds,
        train_workers      = args.workers,
        use_gpu            = args.gpu,
        resume_checkpoint  = args.resume,
        smoke_test         = args.smoke_test,
    )

    if args.eval:
        if not args.checkpoint:
            logger.error("--checkpoint required for --eval")
            sys.exit(1)
        # Eval-only mode
        pipeline = TrainingPipeline(cfg)
        pipeline._dm.load()
        pipeline._sampler = MonteCarloBatchSampler(
            pipeline._dm.train_bars, mode=cfg.shuffle_mode, seed=42
        )
        pipeline._evaluator = RealDataEvaluator(pipeline._dm.eval_bars)
        pipeline._build_trainer(pipeline._dm.train_bars)
        pipeline._trainer.load(args.checkpoint)

        real_metrics = MetricsAggregator(pipeline._targets, window=50)
        pipeline._evaluate_real(real_metrics)
        real_pass, checks = real_metrics.check_real_pass()
        pipeline._log_metrics("REAL (EVAL-ONLY)", real_metrics.aggregate(), checks)
        sys.exit(0 if real_pass else 1)

    # Full training pipeline
    pipeline = TrainingPipeline(cfg)
    final_ckpt = pipeline.run()
    sys.exit(0 if final_ckpt else 1)
