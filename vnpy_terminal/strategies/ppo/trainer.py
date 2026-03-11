"""
strategy_ppo_trainer.py
────────────────────────
RLlib PPO Training Driver for AlphaTrader
──────────────────────────────────────────

This module handles:
  1. RLlib PPO Algorithm configuration (tuned for trading)
  2. Custom training callbacks (reward curriculum, metrics logging)
  3. Training loop with DuckDB checkpoint logging
  4. Model serialisation / loading
  5. Inference server (ZMQ PUSH/PULL) used by the live vnpy strategy

Architecture
────────────
  Training:   rllib_train.py  →  AlphaTraderTrainer.train()
                                    ↓ saves checkpoints
              DuckDB  ←  episode stats written each eval

  Inference:  InferenceServer (ZMQ REP on tcp://localhost:5557)
                  ← AlphaTraderVnpyStrategy sends obs
                  → returns (direction, qty) action

Usage (training)
────────────────
  python strategy_ppo_trainer.py --train --iters 500

Usage (inference server)
────────────────────────
  python strategy_ppo_trainer.py --serve --checkpoint /path/to/checkpoint

Install
───────
  pip install ray[rllib] torch pyzmq duckdb gymnasium
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

logger = logging.getLogger("ppo_trainer")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s")

try:
    import ray
    from ray import tune
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.models import ModelCatalog
    from ray.rllib.algorithms.callbacks import DefaultCallbacks
    from ray.rllib.env import EnvContext
    from ray.rllib.evaluation import Episode, RolloutWorker
    from ray.rllib.policy import Policy
    from ray.rllib.utils.typing import PolicyID
    _RAY_AVAILABLE = True
except ImportError:
    _RAY_AVAILABLE = False
    logger.warning("ray[rllib] not available — training disabled; inference-only mode.")

try:
    import zmq
    _ZMQ_AVAILABLE = True
except ImportError:
    _ZMQ_AVAILABLE = False

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

from vnpy_terminal.strategies.ppo.model import AlphaTraderModel, OBS_DIM, DIR_DIM, QTY_BINS
from vnpy_terminal.strategies.ppo.reward import (
    RewardConfig, AdaptiveWeightScheduler, EpisodeStats
)
from vnpy_terminal.strategies.ppo.env import AlphaTraderEnv, EnvConfig

try:
    from vnpy_terminal.core.database import get_database
    _DB_AVAILABLE = True
except ImportError:
    _DB_AVAILABLE = False

# ── Paths ──────────────────────────────────────────────────────────────────────
CHECKPOINT_DIR = Path("checkpoints/alpha_trader")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

INFERENCE_ZMQ_ADDR = "tcp://127.0.0.1:5557"

# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING CALLBACKS
# ═══════════════════════════════════════════════════════════════════════════════

if _RAY_AVAILABLE:

    class AlphaTraderCallbacks(DefaultCallbacks):
        """
        RLlib callbacks for:
          • Adaptive reward weight curriculum
          • Per-episode metric logging to DuckDB
          • Custom eval metric: annualised Sharpe ratio
        """
        def __init__(self):
            super().__init__()
            self._reward_cfg    = RewardConfig()
            self._scheduler     = AdaptiveWeightScheduler(self._reward_cfg)
            self._iter          = 0

        # Called once per training iteration
        def on_train_result(self, *, algorithm, result: dict, **kw) -> None:
            self._iter += 1
            # Update curriculum weights
            self._scheduler.update(self._iter)
            # Log custom metrics
            custom = result.setdefault("custom_metrics", {})
            custom["reward_w1_pnl"]    = self._reward_cfg.w1_pnl
            custom["reward_w2_sharpe"] = self._reward_cfg.w2_sharpe

            # Log to DuckDB every 10 iters
            if _DB_AVAILABLE and self._iter % 10 == 0:
                try:
                    db = get_database()
                    db.save_strategy_state(
                        name       = "PPO_AlphaTrader",
                        class_name = "AlphaTraderModel",
                        status     = "training",
                        params     = {"iteration": self._iter},
                        stats      = {
                            "mean_reward": result.get("episode_reward_mean", 0.0),
                            "w1": self._reward_cfg.w1_pnl,
                            "w2": self._reward_cfg.w2_sharpe,
                        },
                    )
                except Exception as e:
                    logger.debug(f"DuckDB log failed: {e}")

        # Called at end of every episode
        def on_episode_end(self, *,
                           worker: "RolloutWorker",
                           base_env,
                           policies: Dict["PolicyID", "Policy"],
                           episode: "Episode",
                           **kw) -> None:
            # Extract trading stats stored in episode's last info
            info = episode.last_info_for() or {}
            stats = info.get("stats", {})
            if stats:
                for k, v in stats.items():
                    episode.custom_metrics[k] = v


# ═══════════════════════════════════════════════════════════════════════════════
# PPO CONFIG BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

def build_ppo_config(
    n_workers:      int   = 4,
    n_envs_per:     int   = 2,
    rollout_frag:   int   = 200,
    train_batch:    int   = 4000,
    sgd_minibatch:  int   = 512,
    n_sgd_iters:    int   = 10,
    lr:             float = 3e-4,
    clip_param:     float = 0.2,
    entropy_coef:   float = 0.01,
    vf_coef:        float = 0.5,
    max_grad_norm:  float = 0.5,
    gamma:          float = 0.99,
    gae_lambda:     float = 0.95,
    use_gpu:        bool  = False,
    env_config:     Dict  = None,
) -> "PPOConfig":
    """
    Build a RLlib PPOConfig tuned for trading.

    Key choices vs default RLlib PPO:
      • LSTM recurrent policy (state_seq_len=16)
      • Separate policy and value networks (vf_share_layers=False)
      • Larger minibatch for gradient stability (512)
      • Lower entropy coef (0.01) — trading needs more exploitation
      • KL early stopping disabled (use clip_param only)
      • Gradient clipping (max_grad_norm=0.5)
    """
    if not _RAY_AVAILABLE:
        raise RuntimeError("ray[rllib] is not installed.")

    if env_config is None:
        env_config = {}

    ModelCatalog.register_custom_model("alpha_trader", AlphaTraderModel)

    config = (
        PPOConfig()
        .environment(
            env          = AlphaTraderEnv,
            env_config   = env_config,
            disable_env_checking = True,
        )
        .framework("torch")
        .rollouts(
            num_rollout_workers          = n_workers,
            num_envs_per_worker          = n_envs_per,
            rollout_fragment_length      = rollout_frag,
            batch_mode                   = "truncate_episodes",
        )
        .training(
            model = {
                "custom_model": "alpha_trader",
                "custom_model_config": {
                    "kline_lstm_hidden": 256,
                    "kline_out_dim":     512,
                    "fp_base_ch":         64,
                    "fp_out_dim":        512,
                    "ob_embed_dim":      256,
                    "ob_out_dim":        512,
                    "scalar_hidden":     256,
                    "scalar_out_dim":    256,
                    "cross_attn_embed":  512,
                    "cross_attn_out":   1024,
                    "gate_out_dim":     2048,
                    "core_hidden":      1024,
                    "core_layers":         3,
                    "policy_hidden":     512,
                },
                "use_lstm":        True,
                "lstm_cell_size":  1024,
                "max_seq_len":     16,
                "lstm_use_prev_action":  True,
                "lstm_use_prev_reward":  True,
                "vf_share_layers": False,   # separate policy + critic networks
            },
            lr                       = lr,
            train_batch_size         = train_batch,
            sgd_minibatch_size       = sgd_minibatch,
            num_sgd_iter             = n_sgd_iters,
            clip_param               = clip_param,
            entropy_coeff            = entropy_coef,
            vf_loss_coeff            = vf_coef,
            grad_clip                = max_grad_norm,
            gamma                    = gamma,
            lambda_                  = gae_lambda,
            use_gae                  = True,
            use_critic               = True,
            kl_coeff                 = 0.0,    # disable KL penalty; use clip only
            kl_target                = 0.01,
            # Learning rate schedule: linear warmup then cosine decay
            lr_schedule = [
                [0,                 lr * 0.1],   # warmup start
                [train_batch * 5,   lr],         # warmup end
                [train_batch * 500, lr * 0.01],  # decay end
            ],
        )
        .evaluation(
            evaluation_interval          = 20,
            evaluation_num_workers       = 1,
            evaluation_duration          = 5,
            evaluation_duration_unit     = "episodes",
        )
        .resources(
            num_gpus = 1 if use_gpu else 0,
        )
        .callbacks(AlphaTraderCallbacks if _RAY_AVAILABLE else None)
    )
    return config


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINER
# ═══════════════════════════════════════════════════════════════════════════════

class AlphaTraderTrainer:
    """High-level training loop with checkpoint management."""

    def __init__(self, config: "PPOConfig" = None, env_config: Dict = None):
        self._env_cfg = env_config or {}
        self._algo    = None
        self._config  = config or build_ppo_config(env_config=self._env_cfg)

    def train(self, n_iterations: int = 500,
              checkpoint_freq: int = 50,
              resume_from: Optional[str] = None) -> str:
        """
        Run training loop.
        Returns path to final checkpoint.
        """
        if not _RAY_AVAILABLE:
            raise RuntimeError("ray[rllib] required for training.")

        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

        self._algo = self._config.build()

        if resume_from:
            logger.info(f"Resuming from checkpoint: {resume_from}")
            self._algo.restore(resume_from)

        best_reward = -float("inf")
        best_ckpt   = None

        for i in range(1, n_iterations + 1):
            result = self._algo.train()
            mean_r = result.get("episode_reward_mean", 0.0)
            ep_len = result.get("episode_len_mean",    0.0)
            logger.info(f"[Iter {i:4d}/{n_iterations}]  "
                        f"reward_mean={mean_r:8.3f}  ep_len={ep_len:6.1f}")

            if i % checkpoint_freq == 0 or i == n_iterations:
                ckpt = self._algo.save(str(CHECKPOINT_DIR))
                logger.info(f"  → Checkpoint saved: {ckpt}")
                if mean_r > best_reward:
                    best_reward = mean_r
                    best_ckpt   = ckpt

        logger.info(f"Training complete. Best checkpoint: {best_ckpt}")
        return best_ckpt or str(CHECKPOINT_DIR)

    def load(self, checkpoint_path: str) -> None:
        """Load a previously saved checkpoint for inference."""
        if not _RAY_AVAILABLE:
            raise RuntimeError("ray[rllib] required.")
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)
        self._algo = self._config.build()
        self._algo.restore(checkpoint_path)
        logger.info(f"Checkpoint loaded: {checkpoint_path}")

    def compute_action(self, obs: np.ndarray,
                       state: Optional[List] = None,
                       prev_action: Optional[np.ndarray] = None,
                       prev_reward: float = 0.0
                       ) -> Tuple[np.ndarray, List, Dict]:
        """Single-step inference. Returns (action, new_state, info)."""
        if self._algo is None:
            raise RuntimeError("Call load() or train() first.")
        result = self._algo.compute_single_action(
            obs,
            state         = state or [],
            prev_action   = prev_action,
            prev_reward   = prev_reward,
            explore       = False,
        )
        # result is (action, state, info) for recurrent policies
        if isinstance(result, tuple) and len(result) == 3:
            return result
        return result, [], {}


# ═══════════════════════════════════════════════════════════════════════════════
# ZMQ INFERENCE SERVER  (used by live vnpy strategy)
# ═══════════════════════════════════════════════════════════════════════════════

class InferenceServer:
    """
    Runs PPO inference in a background thread, serving vnpy strategies via ZMQ.

    Protocol  (REQ/REP pattern):
      REQUEST  (vnpy → server):
        JSON { "obs": [float...], "state": [[float...], ...],
               "prev_action": [int, int], "prev_reward": float }

      RESPONSE (server → vnpy):
        JSON { "action": [int, int],           # [direction, qty]
               "state":  [[float...], ...],    # new LSTM state
               "value":  float }               # critic estimate

    Thread-safe: the ZMQ REP socket is only accessed by the server thread.
    """

    def __init__(self, checkpoint_path: str,
                 env_config: Dict = None,
                 addr: str = INFERENCE_ZMQ_ADDR):
        self._ckpt    = checkpoint_path
        self._env_cfg = env_config or {}
        self._addr    = addr
        self._trainer = AlphaTraderTrainer(env_config=self._env_cfg)
        self._thread: Optional[threading.Thread] = None
        self._stop    = threading.Event()

    def start(self) -> None:
        """Load model and start serving in background thread."""
        logger.info(f"Loading model from {self._ckpt}...")
        self._trainer.load(self._ckpt)
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        logger.info(f"Inference server running on {self._addr}")

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _serve(self) -> None:
        if not _ZMQ_AVAILABLE:
            logger.error("pyzmq not installed — inference server unavailable.")
            return
        ctx    = zmq.Context()
        socket = ctx.socket(zmq.REP)
        socket.bind(self._addr)
        socket.setsockopt(zmq.RCVTIMEO, 500)   # 500ms timeout for stop check

        lstm_state  = None   # maintained per connected client (single-client mode)

        while not self._stop.is_set():
            try:
                msg = socket.recv_json()
            except zmq.Again:
                continue
            except Exception as e:
                logger.error(f"ZMQ recv error: {e}")
                continue

            try:
                obs         = np.array(msg["obs"], dtype=np.float32)
                state_in    = msg.get("state", None)
                prev_action = np.array(msg.get("prev_action", [0, 0]), dtype=np.int64)
                prev_reward = float(msg.get("prev_reward", 0.0))

                action, state_out, info = self._trainer.compute_action(
                    obs, state=state_in, prev_action=prev_action, prev_reward=prev_reward
                )
                # Serialise state (list of numpy arrays → list of lists)
                state_serial = [s.tolist() if hasattr(s, "tolist") else s
                                for s in (state_out or [])]
                response = {
                    "action": action.tolist() if hasattr(action, "tolist") else list(action),
                    "state":  state_serial,
                    "value":  float(info.get("vf_preds", [0.0])[-1]
                                    if hasattr(info.get("vf_preds", 0), "__len__")
                                    else info.get("vf_preds", 0.0)),
                }
            except Exception as e:
                logger.error(f"Inference error: {e}")
                response = {"action": [0, 0], "state": [], "value": 0.0, "error": str(e)}

            socket.send_json(response)

        socket.close(); ctx.term()
        logger.info("Inference server stopped.")


# ═══════════════════════════════════════════════════════════════════════════════
# ZMQ CLIENT  (used by vnpy strategy — see strategy_ppo_vnpy.py)
# ═══════════════════════════════════════════════════════════════════════════════

class InferenceClient:
    """
    Thread-safe ZMQ client for the InferenceServer.
    Used by the live vnpy strategy to query PPO actions.
    """

    def __init__(self, addr: str = INFERENCE_ZMQ_ADDR, timeout_ms: int = 2000):
        self._addr    = addr
        self._timeout = timeout_ms
        self._lock    = threading.Lock()
        self._ctx: Optional["zmq.Context"] = None
        self._sock: Optional["zmq.Socket"] = None

    def connect(self) -> None:
        if not _ZMQ_AVAILABLE:
            return
        self._ctx  = zmq.Context()
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.RCVTIMEO, self._timeout)
        self._sock.connect(self._addr)
        logger.info(f"InferenceClient connected to {self._addr}")

    def close(self) -> None:
        if self._sock: self._sock.close()
        if self._ctx:  self._ctx.term()

    def query(self, obs: np.ndarray, state: Optional[List] = None,
              prev_action: Optional[List[int]] = None,
              prev_reward: float = 0.0
              ) -> Tuple[List[int], List, float]:
        """
        Send observation, receive (action, new_state, value).
        Falls back to [0, 0] (FLAT, 0 qty) on timeout.
        """
        if not _ZMQ_AVAILABLE or self._sock is None:
            return [0, 0], [], 0.0
        msg = {
            "obs":        obs.tolist(),
            "state":      state or [],
            "prev_action": prev_action or [0, 0],
            "prev_reward": prev_reward,
        }
        with self._lock:
            try:
                self._sock.send_json(msg)
                resp = self._sock.recv_json()
                return resp["action"], resp["state"], resp["value"]
            except zmq.Again:
                logger.warning("PPO inference timeout — using FLAT action.")
                # Must re-create socket after timeout in REQ/REP
                self._sock.close()
                self._sock = self._ctx.socket(zmq.REQ)
                self._sock.setsockopt(zmq.RCVTIMEO, self._timeout)
                self._sock.connect(self._addr)
                return [0, 0], state or [], 0.0
            except Exception as e:
                logger.error(f"InferenceClient query error: {e}")
                return [0, 0], state or [], 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def _make_env_config() -> Dict:
    return {
        "symbol":          "BTCUSDT_SWAP.OKX",
        "episode_steps":   3600,
        "initial_capital": 100_000.0,
        "slippage_bps":    2.0,
        "fee_rate":        0.0003,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AlphaTrader PPO trainer / inference server")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train",    action="store_true", help="Run training loop")
    mode.add_argument("--serve",    action="store_true", help="Start ZMQ inference server")
    mode.add_argument("--summary",  action="store_true", help="Print model parameter summary")

    parser.add_argument("--iters",      type=int,  default=200,             help="Training iterations")
    parser.add_argument("--workers",    type=int,  default=4,               help="RLlib rollout workers")
    parser.add_argument("--gpu",        action="store_true",                help="Use GPU")
    parser.add_argument("--checkpoint", type=str,  default=None,           help="Checkpoint path")
    parser.add_argument("--addr",       type=str,  default=INFERENCE_ZMQ_ADDR, help="ZMQ address")
    args = parser.parse_args()

    if args.summary:
        from vnpy_terminal.strategies.ppo.model import print_model_summary
        total = print_model_summary()
        print(f"OBS_DIM = {OBS_DIM}")
        sys.exit(0)

    env_config = _make_env_config()

    if args.train:
        cfg = build_ppo_config(n_workers=args.workers, use_gpu=args.gpu,
                               env_config=env_config)
        trainer = AlphaTraderTrainer(cfg, env_config)
        ckpt = trainer.train(n_iterations=args.iters,
                             resume_from=args.checkpoint)
        logger.info(f"Final checkpoint: {ckpt}")

    elif args.serve:
        if not args.checkpoint:
            parser.error("--checkpoint is required for --serve")
        server = InferenceServer(args.checkpoint, env_config, addr=args.addr)
        server.start()
        logger.info("Press Ctrl-C to stop.")
        try:
            while True: time.sleep(1)
        except KeyboardInterrupt:
            server.stop()
