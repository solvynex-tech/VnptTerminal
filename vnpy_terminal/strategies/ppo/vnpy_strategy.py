"""
strategy_ppo_vnpy.py
─────────────────────
PPO AlphaTrader → vnpy CTA Strategy Bridge
────────────────────────────────────────────

This strategy plugs into vnpy's CtaEngine and:
  1. Subscribes to 30s / 1m / 5m bars via ArrayManager per timeframe
  2. Subscribes to order book depth (Futu L2 / OKX WS)
  3. Builds the flat observation vector every bar
  4. Sends obs to the PPO InferenceServer via ZMQ
  5. Translates (direction, qty) action → vnpy orders
  6. Logs trade decisions + reward components to DuckDB

Communication flow
──────────────────

  ┌──────────────────────┐       ZMQ REQ         ┌──────────────────────┐
  │  AlphaTraderVnpy     │ ─────────────────────► │  InferenceServer     │
  │  (CtaTemplate)       │                        │  (strategy_ppo_      │
  │  on_bar() → build    │ ◄───────────────────── │   trainer.py)        │
  │  obs → send → recv   │       ZMQ REP          │                      │
  │  action → orders     │  (action, state, value)│  AlphaTraderModel    │
  └──────────────────────┘                        │  (torch, rllib)      │
          │                                       └──────────────────────┘
          ▼
  ┌──────────────────────┐
  │  vnpy MainEngine     │
  │  EventEngine         │
  │  FutuGateway /       │
  │  OKXGateway /        │
  │  TQSDKGateway        │
  └──────────────────────┘

Run InferenceServer first:
  python strategy_ppo_trainer.py --serve --checkpoint /path/to/ckpt

Then add this strategy in the UI or via CtaEngine:
  engine.add_strategy(AlphaTraderVnpyStrategy, "PPO_BTC", "BTCUSDT_SWAP.OKX", {})
  engine.init_strategy("PPO_BTC")
  engine.start_strategy("PPO_BTC")

Supports:
  • OKX  (BTCUSDT_SWAP.OKX, ETHUSDT_SWAP.OKX, …)
  • FUTU (00700.HKEX, TSLA.NASDAQ, …)
  • TQSDK (rb2405.SHFE, IF2406.CFFEX, …)
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from vnpy.trader.constant import Direction, Exchange, Interval, Offset, OrderType, Status
from vnpy.trader.object import (
    BarData, OrderData, TickData, TradeData,
    OrderRequest, SubscribeRequest,
)

try:
    from vnpy_ctastrategy import CtaTemplate, StopOrder
    from vnpy_ctastrategy.base import EngineType
    from vnpy_ctastrategy.utility import ArrayManager
    _CTA_AVAILABLE = True
except ImportError:
    # Minimal stubs
    class ArrayManager:  # type: ignore
        def __init__(self, size=100):
            self.size = size; self.count = 0; self.inited = False
            self.open_array = np.zeros(size); self.high_array = np.zeros(size)
            self.low_array  = np.zeros(size); self.close_array= np.zeros(size)
            self.volume_array= np.zeros(size)
        def update_bar(self, bar: "BarData") -> None:
            self.open_array[:-1]  = self.open_array[1:]
            self.high_array[:-1]  = self.high_array[1:]
            self.low_array[:-1]   = self.low_array[1:]
            self.close_array[:-1] = self.close_array[1:]
            self.volume_array[:-1]= self.volume_array[1:]
            self.open_array[-1]   = bar.open_price
            self.high_array[-1]   = bar.high_price
            self.low_array[-1]    = bar.low_price
            self.close_array[-1]  = bar.close_price
            self.volume_array[-1] = bar.volume
            self.count += 1; self.inited = self.count >= self.size

    class CtaTemplate:  # type: ignore
        author = "AlphaTrader-PPO"; parameters = []; variables = []
        def __init__(self, cta_engine, name, vt_symbol, setting):
            self.cta_engine = cta_engine; self.strategy_name = name
            self.vt_symbol = vt_symbol; self.setting = setting
        def write_log(self, msg): print(f"[{self.strategy_name}] {msg}")
        def buy(self, price, volume, stop=False, lock=False, net=False): return []
        def sell(self, price, volume, stop=False, lock=False, net=False): return []
        def short(self, price, volume, stop=False, lock=False, net=False): return []
        def cover(self, price, volume, stop=False, lock=False, net=False): return []
        def cancel_order(self, vt_orderid): pass
        def cancel_all(self): pass
        def get_engine_type(self): return None
        def put_event(self): pass
    class StopOrder: pass  # type: ignore
    class EngineType:  # type: ignore
        LIVE = "live"; BACKTESTING = "backtesting"
    _CTA_AVAILABLE = False

from vnpy_terminal.strategies.ppo.model import (
    OBS_DIM, OBS_SEGMENTS, DIR_DIM, QTY_BINS,
    KLINE_SEQ, KLINE_FEAT,
    FP_LEVELS, FP_STEPS, FP_CHANNELS,
    OB_LEVELS, OB_FEAT,
    SCALAR_MARKET_DIM, SCALAR_ACCT_DIM, VOL_PROFILE_DIM,
)
from vnpy_terminal.strategies.ppo.env import ObservationBuilder, EnvConfig
from vnpy_terminal.strategies.ppo.reward import RewardCalculator, RewardConfig, TradingState, EpisodeStats
from vnpy_terminal.strategies.ppo.trainer import InferenceClient, INFERENCE_ZMQ_ADDR

try:
    from vnpy_terminal.core.database import get_database
    _DB_AVAILABLE = True
except ImportError:
    _DB_AVAILABLE = False

try:
    from vnpy_terminal.core.events import EVENT_STRATEGY_STATUS, EVENT_STRATEGY_SIGNAL
    from vnpy.event import Event
    _EVENTS_AVAILABLE = True
except ImportError:
    _EVENTS_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-TIMEFRAME BAR GENERATOR  (30s / 1m / 5m)
# ═══════════════════════════════════════════════════════════════════════════════

class MultiTfBarGenerator:
    """
    Aggregates tick / 30s bars into 1m and 5m bars.

    Callbacks are fired whenever a bar of that timeframe completes.
    """
    def __init__(self,
                 on_bar_30s=None,
                 on_bar_1m=None,
                 on_bar_5m=None):
        self._on_30s = on_bar_30s
        self._on_1m  = on_bar_1m
        self._on_5m  = on_bar_5m
        self._bar_30s: Optional[BarData] = None
        self._bar_1m:  Optional[BarData] = None
        self._bar_5m:  Optional[BarData] = None
        self._last_30s_min: int = -1
        self._last_1m_min:  int = -1
        self._last_5m_block: int = -1

    def update_tick(self, tick: TickData) -> None:
        dt  = tick.datetime
        secs = dt.second + dt.minute * 60 + dt.hour * 3600
        block_30s  = secs // 30
        block_1m   = secs // 60
        block_5m   = secs // 300

        if block_30s != self._last_30s_min:
            if self._bar_30s and self._on_30s:
                self._on_30s(self._bar_30s)
            self._bar_30s = BarData(
                symbol=tick.symbol, exchange=tick.exchange,
                datetime=dt, interval=Interval.MINUTE,
                open_price=tick.last_price, high_price=tick.last_price,
                low_price=tick.last_price, close_price=tick.last_price,
                volume=0.0, turnover=0.0, gateway_name=tick.gateway_name,
            )
            self._last_30s_min = block_30s

        if self._bar_30s:
            b = self._bar_30s
            b.high_price  = max(b.high_price, tick.last_price)
            b.low_price   = min(b.low_price,  tick.last_price)
            b.close_price = tick.last_price
            b.volume     += tick.volume or 0
            b.turnover   += tick.turnover or 0

        if block_1m != self._last_1m_min:
            if self._bar_1m and self._on_1m:
                self._on_1m(self._bar_1m)
            self._bar_1m = BarData(
                symbol=tick.symbol, exchange=tick.exchange,
                datetime=dt, interval=Interval.MINUTE,
                open_price=tick.last_price, high_price=tick.last_price,
                low_price=tick.last_price, close_price=tick.last_price,
                volume=0.0, turnover=0.0, gateway_name=tick.gateway_name,
            )
            self._last_1m_min = block_1m

        if self._bar_1m:
            b = self._bar_1m
            b.high_price  = max(b.high_price, tick.last_price)
            b.low_price   = min(b.low_price,  tick.last_price)
            b.close_price = tick.last_price
            b.volume     += tick.volume or 0
            b.turnover   += tick.turnover or 0

        if block_5m != self._last_5m_block:
            if self._bar_5m and self._on_5m:
                self._on_5m(self._bar_5m)
            self._bar_5m = BarData(
                symbol=tick.symbol, exchange=tick.exchange,
                datetime=dt, interval=Interval.MINUTE,
                open_price=tick.last_price, high_price=tick.last_price,
                low_price=tick.last_price, close_price=tick.last_price,
                volume=0.0, turnover=0.0, gateway_name=tick.gateway_name,
            )
            self._last_5m_block = block_5m

        if self._bar_5m:
            b = self._bar_5m
            b.high_price  = max(b.high_price, tick.last_price)
            b.low_price   = min(b.low_price,  tick.last_price)
            b.close_price = tick.last_price
            b.volume     += tick.volume or 0
            b.turnover   += tick.turnover or 0


# ═══════════════════════════════════════════════════════════════════════════════
# FOOTPRINT & ORDER BOOK STATE
# ═══════════════════════════════════════════════════════════════════════════════

class FootprintBuilder:
    """
    Maintains a rolling FP_STEPS × FP_LEVELS footprint from tick data.
    Each time slot (30s) records: bid_vol, ask_vol, trade_vol, delta, cum_delta.
    """
    def __init__(self, n_levels=FP_LEVELS, n_steps=FP_STEPS, tick_size=0.5):
        self._nl   = n_levels
        self._ns   = n_steps
        self._tick = tick_size
        # [n_steps, n_levels, 5]
        self._data = np.zeros((n_steps, n_levels, FP_CHANNELS), dtype=np.float32)
        self._cur_step_idx = 0
        self._cum_delta    = 0.0
        self._ref_price    = 0.0

    def update_tick(self, tick: TickData) -> None:
        mid = tick.last_price
        if self._ref_price == 0.0:
            self._ref_price = mid
        level_idx = int((mid - self._ref_price) / self._tick) + self._nl // 2
        level_idx = max(0, min(level_idx, self._nl - 1))

        s = self._cur_step_idx
        bid_vol  = tick.bid_volume_1 or 0.0
        ask_vol  = tick.ask_volume_1 or 0.0
        trade_vol= tick.volume or 0.0
        delta    = bid_vol - ask_vol

        self._data[s, level_idx, 0] += bid_vol
        self._data[s, level_idx, 1] += ask_vol
        self._data[s, level_idx, 2] += trade_vol
        self._data[s, level_idx, 3]  = delta
        self._cum_delta += delta
        self._data[s, level_idx, 4]  = self._cum_delta

    def next_step(self, new_ref: float) -> None:
        """Advance to the next 30-second footprint column."""
        self._cur_step_idx = (self._cur_step_idx + 1) % self._ns
        self._data[self._cur_step_idx, :, :] = 0.0
        self._ref_price = new_ref

    def get_footprint(self) -> np.ndarray:
        """Return [FP_LEVELS, FP_STEPS, FP_CHANNELS] aligned to current step."""
        idx = self._cur_step_idx
        ordered = np.concatenate(
            [self._data[idx+1:], self._data[:idx+1]], axis=0
        )  # [FP_STEPS, FP_LEVELS, FP_CHANNELS]
        return ordered.transpose(1, 0, 2)  # [FP_LEVELS, FP_STEPS, FP_CHANNELS]


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN STRATEGY  (vnpy CtaTemplate)
# ═══════════════════════════════════════════════════════════════════════════════

class AlphaTraderVnpyStrategy(CtaTemplate):
    """
    PPO-driven trading strategy that communicates with the InferenceServer.

    Parameters (settable via vnpy UI / JSON):
        inference_addr  : str   ZMQ address of InferenceServer
        initial_capital : float used to normalise observations
        max_position    : float maximum position value (fraction of capital)
        action_interval : int   minimum ticks between consecutive actions
        lot_size        : float minimum order size
        stop_loss_pct   : float position-level stop loss (e.g. 0.03 = 3%)
    """
    author = "AlphaTrader PPO"

    # ── Strategy parameters ────────────────────────────────────────────────────
    inference_addr  = INFERENCE_ZMQ_ADDR
    initial_capital = 100_000.0
    max_position    = 0.80       # fraction of capital
    action_interval = 5          # ticks between PPO decisions
    lot_size        = 0.001      # BTC minimum lot
    stop_loss_pct   = 0.03       # 3% hard stop

    parameters = [
        "inference_addr", "initial_capital", "max_position",
        "action_interval", "lot_size", "stop_loss_pct",
    ]

    # ── Runtime variables (displayed in UI) ───────────────────────────────────
    pos_qty     = 0.0
    pos_cost    = 0.0
    session_pnl = 0.0
    last_dir    = 0     # 0=FLAT, 1=LONG, 2=SHORT
    last_qty    = 0
    n_trades    = 0
    connected   = False

    variables = [
        "pos_qty", "pos_cost", "session_pnl",
        "last_dir", "last_qty", "n_trades", "connected",
    ]

    def __init__(self, cta_engine, strategy_name, vt_symbol, setting):
        super().__init__(cta_engine, strategy_name, vt_symbol, setting)

        # ── ArrayManagers per timeframe ──────────────────────────────────────
        sz = KLINE_SEQ + 10
        self._am_30s = ArrayManager(size=sz)
        self._am_1m  = ArrayManager(size=sz)
        self._am_5m  = ArrayManager(size=sz)

        # ── Multi-TF bar generator ────────────────────────────────────────────
        self._bar_gen = MultiTfBarGenerator(
            on_bar_30s = self._on_bar_30s,
            on_bar_1m  = self._on_bar_1m,
            on_bar_5m  = self._on_bar_5m,
        )

        # ── Footprint ─────────────────────────────────────────────────────────
        self._footprint = FootprintBuilder()

        # ── Order book snapshot (latest depth) ────────────────────────────────
        self._orderbook: Optional[np.ndarray] = None   # [2, OB_LEVELS, OB_FEAT]

        # ── State & context ───────────────────────────────────────────────────
        self._last_price  = 0.0
        self._last_action = [0, 0]
        self._lstm_state: Optional[List] = None
        self._prev_reward = 0.0
        self._obs_builder = ObservationBuilder(
            EnvConfig(initial_capital=self.initial_capital)
        )
        self._reward_calc = RewardCalculator(RewardConfig())
        self._stats       = EpisodeStats()

        # VWAP state
        self._vwap_num = 0.0; self._vwap_den = 0.0
        self._vcd      = 0.0
        self._vol_profile = np.ones(VOL_PROFILE_DIM) / VOL_PROFILE_DIM

        # ── ZMQ client ─────────────────────────────────────────────────────────
        self._client    = InferenceClient(self.inference_addr)
        self._tick_count= 0
        self._open_ids: List[str] = []   # vt_orderids of open orders

        # ── DuckDB ────────────────────────────────────────────────────────────
        self._db = get_database() if _DB_AVAILABLE else None

        # ── Position tracking (mirrors vnpy position + local PnL calc) ────────
        self._peak_equity = self.initial_capital
        self._equity      = self.initial_capital
        self._cash        = self.initial_capital
        self._pos_unrealised = 0.0
        self._pos_realised   = 0.0

        # ── Bar ready flags ───────────────────────────────────────────────────
        self._bar_30s_ready = False
        self._bar_1m_ready  = False
        self._bar_5m_ready  = False
        self._pending_action= False   # True = waiting for decision tick

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def on_init(self):
        self.write_log("AlphaTraderVnpyStrategy initialising…")
        self._client.connect()
        self.connected = bool(self._client._sock)
        self.write_log(f"PPO InferenceServer connected: {self.connected}")
        self._reward_calc.reset(); self._stats.reset()

    def on_start(self):
        self.write_log("AlphaTraderVnpyStrategy started.")
        self._emit_status("running")

    def on_stop(self):
        self.write_log("AlphaTraderVnpyStrategy stopping. Cancelling all orders.")
        self.cancel_all()
        self._close_position("stop signal")
        summary = self._stats.summary()
        self.write_log(f"Session summary: {json.dumps(summary, indent=2)}")
        if self._db:
            try:
                self._db.save_strategy_state(
                    name=self.strategy_name, class_name="AlphaTraderVnpyStrategy",
                    status="stopped", params={p: getattr(self, p) for p in self.parameters},
                    stats=summary,
                )
            except Exception: pass
        self._client.close()
        self._emit_status("stopped")

    # ── Data callbacks ────────────────────────────────────────────────────────

    def on_tick(self, tick: TickData):
        self._last_price = tick.last_price
        self._tick_count += 1

        # Update VWAP
        self._vwap_num += tick.last_price * (tick.volume or 0)
        self._vwap_den += (tick.volume or 0) + 1e-8

        # Update VCD
        self._vcd += (tick.volume or 0) * (
            1.0 if tick.last_price >= (tick.bid_price_1 or tick.last_price) else -1.0
        )

        # Update footprint
        self._footprint.update_tick(tick)

        # Update order book snapshot
        self._update_ob_from_tick(tick)

        # Generate bars
        self._bar_gen.update_tick(tick)

        # Mark-to-market equity
        self._update_equity(tick.last_price)

        # Hard stop-loss check
        if self._check_stop_loss(tick.last_price):
            return

        # Throttle PPO decisions
        if self._tick_count % self.action_interval == 0 and self._all_bars_ready():
            self._request_action(tick.last_price)

    def _on_bar_30s(self, bar: BarData):
        self._am_30s.update_bar(bar)
        self._footprint.next_step(bar.close_price)
        self._bar_30s_ready = self._am_30s.inited

    def _on_bar_1m(self, bar: BarData):
        self._am_1m.update_bar(bar)
        self._bar_1m_ready = self._am_1m.inited
        # Save to DuckDB
        if self._db:
            try:
                self._db.save_bar_data([bar])
            except Exception: pass

    def _on_bar_5m(self, bar: BarData):
        self._am_5m.update_bar(bar)
        self._bar_5m_ready = self._am_5m.inited

    def on_order(self, order: OrderData):
        if order.status in (Status.CANCELLED, Status.REJECTED):
            if order.vt_orderid in self._open_ids:
                self._open_ids.remove(order.vt_orderid)

    def on_trade(self, trade: TradeData):
        self.n_trades += 1
        # Accumulate realised PnL
        if trade.direction == Direction.LONG:
            self._pos_realised -= trade.price * trade.volume
        else:
            self._pos_realised += trade.price * trade.volume
        if trade.vt_orderid in self._open_ids:
            self._open_ids.remove(trade.vt_orderid)
        self.put_event()

    def on_stop_order(self, stop_order: "StopOrder"):
        pass

    # ── Depth / L2 data (called by DataProvider via event handler) ────────────

    def update_depth(self, depth_payload: dict) -> None:
        """
        Called by the DataProvider when EVENT_FUTU_DEPTH / OKX depth arrives.
        payload: {rows: [(bvol,bid_px,ask_px,avol,bpct,apct), ...]}
        """
        rows = depth_payload.get("rows", [])
        if not rows: return
        n = min(len(rows), OB_LEVELS)
        ob = np.zeros((2, OB_LEVELS, OB_FEAT), dtype=np.float32)
        for i, (bv, bid_px, ask_px, av, _, _) in enumerate(rows[:n]):
            try:
                bid_f = float(str(bid_px).replace("$","").replace("HK$","").replace(",",""))
                ask_f = float(str(ask_px).replace("$","").replace("HK$","").replace(",",""))
            except ValueError:
                continue
            ob[0, i] = [bid_f, bv, 1.0]
            ob[1, i] = [ask_f, av, 1.0]
        self._orderbook = ob

    # ── PPO decision ──────────────────────────────────────────────────────────

    def _all_bars_ready(self) -> bool:
        return self._bar_30s_ready and self._bar_1m_ready and self._bar_5m_ready

    def _request_action(self, price: float) -> None:
        """Build obs, query PPO, execute action."""
        obs = self._build_obs(price)
        action, new_state, value = self._client.query(
            obs,
            state        = self._lstm_state,
            prev_action  = self._last_action,
            prev_reward  = self._prev_reward,
        )
        self._lstm_state  = new_state
        self._last_action = action
        self._execute_action(action, price)

        # Compute reward for next step
        state = self._make_trading_state(price)
        reward, breakdown = self._reward_calc.compute(state)
        self._stats.update(reward, breakdown, state)
        self._prev_reward  = reward
        self._pos_unrealised = state.unrealised_pnl

        # Emit signal event for UI
        self._emit_signal(action, breakdown, value)

        self.put_event()

    def _execute_action(self, action: List[int], price: float) -> None:
        """Translate [direction, qty_bin] → vnpy orders."""
        dir_act = int(action[0])   # 0=FLAT, 1=LONG, 2=SHORT
        qty_act = int(action[1])   # 0..10

        if dir_act == 0:
            self._close_position("PPO FLAT")
            return

        qty_frac  = qty_act / (QTY_BINS - 1)
        cap       = self.initial_capital
        max_qty   = (cap * self.max_position) / max(price, 1.0)
        target_qty = max_qty * qty_frac

        if target_qty < self.lot_size:
            return   # too small → ignore

        current_sign = 1 if self.pos_qty > 0 else (-1 if self.pos_qty < 0 else 0)
        target_sign  = 1 if dir_act == 1 else -1

        if current_sign == target_sign:
            # Same side: adjust size
            delta = target_qty - abs(self.pos_qty)
            if delta > self.lot_size:
                self._add_position(dir_act, delta, price)
            elif delta < -self.lot_size:
                self._reduce_position(abs(delta), price)
        else:
            # Reverse: close then open
            self._close_position("PPO reverse")
            self._add_position(dir_act, target_qty, price)

    def _add_position(self, direction: int, qty: float, price: float) -> None:
        qty = round(qty / self.lot_size) * self.lot_size
        if qty < self.lot_size: return
        slippage = price * 0.0002
        if direction == 1:   # LONG
            ids = self.buy(price + slippage, qty)
        else:                 # SHORT
            ids = self.short(price - slippage, qty)
        if ids:
            self._open_ids.extend(ids)
            self.pos_cost  = price
            self.last_dir  = direction
            self.last_qty  = int(qty)
            self.write_log(f"{'BUY' if direction==1 else 'SHORT'} {qty:.4f} @ {price:.2f}")

    def _reduce_position(self, qty: float, price: float) -> None:
        qty = round(qty / self.lot_size) * self.lot_size
        if qty < self.lot_size: return
        slippage = price * 0.0002
        if self.pos_qty > 0:
            ids = self.sell(price - slippage, min(qty, self.pos_qty))
        elif self.pos_qty < 0:
            ids = self.cover(price + slippage, min(qty, abs(self.pos_qty)))
        else:
            return
        if ids: self._open_ids.extend(ids)

    def _close_position(self, reason: str = "") -> None:
        self.cancel_all()
        if self.pos_qty > 1e-6:
            slippage = self._last_price * 0.0002
            ids = self.sell(self._last_price - slippage, self.pos_qty)
            if ids: self._open_ids.extend(ids)
        elif self.pos_qty < -1e-6:
            slippage = self._last_price * 0.0002
            ids = self.cover(self._last_price + slippage, abs(self.pos_qty))
            if ids: self._open_ids.extend(ids)
        if reason:
            self.write_log(f"Close position: {reason}")

    def _check_stop_loss(self, price: float) -> bool:
        """Hard stop if position moves against us by stop_loss_pct."""
        if abs(self.pos_qty) < self.lot_size or self.pos_cost <= 0:
            return False
        if self.pos_qty > 0:
            loss_pct = (self.pos_cost - price) / self.pos_cost
        else:
            loss_pct = (price - self.pos_cost) / self.pos_cost
        if loss_pct > self.stop_loss_pct:
            self.write_log(f"STOP LOSS triggered: loss={loss_pct:.2%} > {self.stop_loss_pct:.2%}")
            self._close_position(f"stop loss @ {price}")
            return True
        return False

    # ── Observation construction ──────────────────────────────────────────────

    def _build_obs(self, price: float) -> np.ndarray:
        def _am_to_array(am: ArrayManager) -> np.ndarray:
            n = KLINE_SEQ
            o = am.open_array[-n:]
            h = am.high_array[-n:]
            l = am.low_array[-n:]
            c = am.close_array[-n:]
            v = am.volume_array[-n:]
            vwap = (h + l + c) / 3.0
            turn = v * vwap
            return np.stack([o, h, l, c, v, vwap, turn], axis=1).astype(np.float32)

        vwap = self._vwap_num / max(self._vwap_den, 1.0)
        poc  = price   # proxy: use POC = current price if no dedicated calculation

        unreal = (price - self.pos_cost) * self.pos_qty if self.pos_cost > 0 else 0.0
        n_open = len(self._open_ids)

        return self._obs_builder.build(
            bars_30s  = _am_to_array(self._am_30s),
            bars_1m   = _am_to_array(self._am_1m),
            bars_5m   = _am_to_array(self._am_5m),
            footprint = self._footprint.get_footprint(),
            orderbook = self._orderbook,
            mid_price = price,
            vwap      = vwap,
            poc       = poc,
            vcd       = self._vcd,
            position_qty     = self.pos_qty,
            position_cost    = self.pos_cost,
            unrealised_pnl   = unreal,
            open_order_count = n_open,
            open_order_avg   = price,
            open_order_qty   = n_open * self.lot_size,
            cash             = self._cash,
            vol_profile      = self._vol_profile,
        )

    def _make_trading_state(self, price: float) -> TradingState:
        unreal   = (price - self.pos_cost) * self.pos_qty if self.pos_cost > 0 else 0.0
        self._equity = self._cash + abs(self.pos_qty) * price
        self._peak_equity = max(self._peak_equity, self._equity)
        drawdown = (self._peak_equity - self._equity) / max(self._peak_equity, 1.0)
        return TradingState(
            initial_capital     = self.initial_capital,
            current_equity      = self._equity,
            cash                = self._cash,
            position_qty        = self.pos_qty,
            position_cost       = self.pos_cost,
            unrealised_pnl      = unreal,
            realised_pnl        = self._pos_realised,
            peak_equity         = self._peak_equity,
            current_drawdown    = drawdown,
            trade_qty_delta     = 0.0,
            n_trades            = 0,
            last_price          = price,
            prev_unrealised_pnl = self._pos_unrealised,
        )

    def _update_equity(self, price: float) -> None:
        unreal    = (price - self.pos_cost) * self.pos_qty if self.pos_cost > 0 else 0.0
        self._equity = self._cash + abs(self.pos_qty) * price
        self.session_pnl = self._equity - self.initial_capital
        self._pos_realised = 0.0   # reset per-tick realised (cumulated in on_trade)

    def _update_ob_from_tick(self, tick: TickData) -> None:
        """Build synthetic order book from tick bid/ask."""
        ob = np.zeros((2, OB_LEVELS, OB_FEAT), dtype=np.float32)
        bid = tick.bid_price_1 or tick.last_price
        ask = tick.ask_price_1 or tick.last_price
        bv  = tick.bid_volume_1 or 0
        av  = tick.ask_volume_1 or 0
        tick_size = self._last_price * 0.0001 or 0.01
        for i in range(OB_LEVELS):
            ob[0, i] = [bid - tick_size * i, bv * (0.9 ** i), 1]
            ob[1, i] = [ask + tick_size * i, av * (0.9 ** i), 1]
        self._orderbook = ob

    # ── Event emitters ────────────────────────────────────────────────────────

    def _emit_status(self, status: str) -> None:
        if not _EVENTS_AVAILABLE: return
        try:
            ee = self.cta_engine.main_engine.event_engine
            ee.put(Event(EVENT_STRATEGY_STATUS, dict(
                strategy  = self.strategy_name,
                status    = status,
                params    = {p: getattr(self, p) for p in self.parameters},
                stats     = self._stats.summary(),
            )))
        except Exception: pass

    def _emit_signal(self, action: List[int], breakdown: Dict, value: float) -> None:
        if not _EVENTS_AVAILABLE: return
        try:
            dir_names = {0: "FLAT", 1: "LONG", 2: "SHORT"}
            ee = self.cta_engine.main_engine.event_engine
            ee.put(Event(EVENT_STRATEGY_SIGNAL, dict(
                strategy  = self.strategy_name,
                signal    = dir_names.get(action[0], "?"),
                code      = self.vt_symbol,
                qty_bin   = action[1],
                reward    = breakdown.get("clipped", 0.0),
                r1        = breakdown.get("r1", 0.0),
                r2        = breakdown.get("r2", 0.0),
                r3        = breakdown.get("r3", 0.0),
                value     = value,
            )))
        except Exception: pass
