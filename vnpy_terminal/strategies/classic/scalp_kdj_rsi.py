"""
strategy_scalp_kdj_rsi.py
─────────────────────────
KDJ + RSI Scalping Strategy  (OKX crypto + TQSDK futures)
──────────────────────────────────────────────────────────
Signal logic
────────────
  LONG  entry:  K crosses above D  AND  J < 20  AND  RSI < 35
                (oversold momentum reversal, confirmed by stochastic hook)
  SHORT entry:  K crosses below D  AND  J > 80  AND  RSI > 65
                (overbought momentum reversal)
  EXIT  long :  K crosses below D  OR  RSI > 60  OR  stop-loss hit
  EXIT  short:  K crosses above D  OR  RSI < 40  OR  stop-loss hit

KDJ (Stochastic KDJ)
────────────────────
  RSV_n = (close - lowest_low_n) / (highest_high_n - lowest_low_n) × 100
  K_n   = 2/3 × K_{n-1}  +  1/3 × RSV_n       (default period = 9)
  D_n   = 2/3 × D_{n-1}  +  1/3 × K_n         (3-period smooth)
  J_n   = 3K_n − 2D_n

RSI (Wilder's RSI)
──────────────────
  Default period = 14  (on the same bar close)

Compatible gateways
───────────────────
  OKX   – BTCUSDT_SWAP.OKX, ETHUSDT_SWAP.OKX, …  (any perp swap)
  TQSDK – rb2405.SHFE, m2401.DCE, …  (any futures symbol)

Parameters
──────────
  kdj_period     : int   = 9
  k_smooth       : float = 3.0   (EMA periods for K, maps to α=1/k_smooth)
  d_smooth       : float = 3.0
  rsi_period     : int   = 14
  long_j_max     : float = 20.0  (J must be below this for long entry)
  short_j_min    : float = 80.0
  long_rsi_max   : float = 35.0
  short_rsi_min  : float = 65.0
  exit_rsi_long  : float = 60.0
  exit_rsi_short : float = 40.0
  stop_loss_pct  : float = 0.005  (0.5 % stop-loss)
  volume_per_trade: float = 1.0   (contracts / coins per signal)
  max_position   : float = 3.0   (max open lots)
  cooldown_bars  : int   = 3     (bars to wait after trade before next)

State is persisted to DuckDB (strategy_state + scalp_signals tables).
"""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Deque, Optional

from vnpy.trader.constant import Direction, Exchange, Offset, OrderType, Status
from vnpy.trader.object import BarData, OrderData, TickData, TradeData

try:
    from vnpy_ctastrategy import CtaTemplate, StopOrder
    from vnpy_ctastrategy.base import EngineType
except ImportError:
    class CtaTemplate:   # type: ignore
        author = ""; parameters = []; variables = []
        def __init__(self, e, n, v, s): pass
        def write_log(self, m): print(f"[LOG] {m}")
        def buy(self, p, v, **kw): return []
        def sell(self, p, v, **kw): return []
        def short(self, p, v, **kw): return []
        def cover(self, p, v, **kw): return []
        def cancel_order(self, o): pass
        def cancel_all(self): pass
        def put_event(self): pass
        def load_bar(self, n): pass
        def sync_data(self): pass
    class StopOrder: pass   # type: ignore
    class EngineType:       # type: ignore
        LIVE = "live"; BACKTESTING = "backtesting"

from vnpy_terminal.core.database import get_database
from vnpy_terminal.core.events import EVENT_STRATEGY_SIGNAL, EVENT_STRATEGY_STATUS


# ═══════════════════════════════════════════════════════════════════════════════
# INDICATOR ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

class _IndicatorEngine:
    """
    Incremental KDJ + RSI calculator.
    Feed bars one at a time; read .k / .d / .j / .rsi after each update.
    All values in [0, 100] except J which can go outside.
    """

    def __init__(self, kdj_period: int = 9,
                 k_smooth: float = 3.0, d_smooth: float = 3.0,
                 rsi_period: int = 14):
        self._n     = kdj_period
        self._ks    = 1.0 / k_smooth     # EMA alpha for K
        self._ds    = 1.0 / d_smooth     # EMA alpha for D
        self._rp    = rsi_period

        # Price windows
        self._highs: Deque[float] = deque(maxlen=kdj_period)
        self._lows:  Deque[float] = deque(maxlen=kdj_period)
        self._closes: Deque[float] = deque(maxlen=rsi_period + 1)

        # KDJ state
        self.k   = 50.0
        self.d   = 50.0
        self.j   = 50.0
        self.k_prev = 50.0   # K value on the previous bar
        self.d_prev = 50.0

        # RSI state (Wilder's smoothed avg gain/loss)
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self.rsi = 50.0

        self._bar_count = 0

    def update(self, bar: BarData) -> bool:
        """Feed one bar. Returns True when enough data to trade."""
        self._bar_count += 1
        self._highs.append(bar.high_price)
        self._lows.append(bar.low_price)
        self._closes.append(bar.close_price)

        # ── KDJ ─────────────────────────────────────────────────────────────
        if len(self._highs) >= self._n:
            hh  = max(self._highs)
            ll  = min(self._lows)
            denom = hh - ll
            rsv = ((bar.close_price - ll) / denom * 100) if denom > 1e-10 else 50.0
            self.k_prev = self.k
            self.d_prev = self.d
            self.k = (1 - self._ks) * self.k + self._ks * rsv
            self.d = (1 - self._ds) * self.d + self._ds * self.k
            self.j = 3 * self.k - 2 * self.d

        # ── RSI ─────────────────────────────────────────────────────────────
        if len(self._closes) >= 2:
            change = self._closes[-1] - self._closes[-2]
            gain   = max(change, 0.0)
            loss   = max(-change, 0.0)
            if self._bar_count <= self._rp + 1:
                # Seed phase: simple average
                self._avg_gain = (self._avg_gain * (self._bar_count - 2) + gain) \
                                 / (self._bar_count - 1) if self._bar_count > 2 else gain
                self._avg_loss = (self._avg_loss * (self._bar_count - 2) + loss) \
                                 / (self._bar_count - 1) if self._bar_count > 2 else loss
            else:
                # Wilder smoothing
                self._avg_gain = (self._avg_gain * (self._rp - 1) + gain) / self._rp
                self._avg_loss = (self._avg_loss * (self._rp - 1) + loss) / self._rp
            if self._avg_loss < 1e-10:
                self.rsi = 100.0
            else:
                rs = self._avg_gain / self._avg_loss
                self.rsi = 100.0 - 100.0 / (1.0 + rs)

        return self._bar_count >= max(self._n, self._rp) + 2

    @property
    def k_crossed_above_d(self) -> bool:
        """K crossed above D on this bar (K was below D on previous bar)."""
        return self.k_prev < self.d_prev and self.k > self.d

    @property
    def k_crossed_below_d(self) -> bool:
        """K crossed below D on this bar."""
        return self.k_prev > self.d_prev and self.k < self.d


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY
# ═══════════════════════════════════════════════════════════════════════════════

class ScalpKdjRsiStrategy(CtaTemplate):
    """
    KDJ + RSI Scalping Strategy.
    Compatible with OKX (crypto perp) and TQSDK (Chinese futures).

    Set vt_symbol to the target instrument, e.g.:
      "BTCUSDT_SWAP.OKX"  or  "rb2405.SHFE"
    """

    author = "VN.PY Pro Trader"

    # ── Parameters ────────────────────────────────────────────────────────────
    kdj_period      = 9
    k_smooth        = 3.0
    d_smooth        = 3.0
    rsi_period      = 14
    long_j_max      = 20.0
    short_j_min     = 80.0
    long_rsi_max    = 35.0
    short_rsi_min   = 65.0
    exit_rsi_long   = 60.0
    exit_rsi_short  = 40.0
    stop_loss_pct   = 0.005
    volume_per_trade= 1.0
    max_position    = 3.0
    cooldown_bars   = 3

    parameters = [
        "kdj_period", "k_smooth", "d_smooth", "rsi_period",
        "long_j_max", "short_j_min", "long_rsi_max", "short_rsi_min",
        "exit_rsi_long", "exit_rsi_short",
        "stop_loss_pct", "volume_per_trade", "max_position", "cooldown_bars",
    ]

    # ── Runtime variables ─────────────────────────────────────────────────────
    k_val        = 50.0
    d_val        = 50.0
    j_val        = 50.0
    rsi_val      = 50.0
    pos          = 0.0
    open_price   = 0.0
    trade_count  = 0
    win_count    = 0
    loss_count   = 0
    total_pnl    = 0.0

    variables = [
        "k_val", "d_val", "j_val", "rsi_val",
        "pos", "open_price", "trade_count",
        "win_count", "loss_count", "total_pnl",
    ]

    def __init__(self, cta_engine, strategy_name: str,
                 vt_symbol: str, setting: dict):
        super().__init__(cta_engine, strategy_name, vt_symbol, setting)
        self._ind       = _IndicatorEngine(
            kdj_period=self.kdj_period,
            k_smooth=self.k_smooth,
            d_smooth=self.d_smooth,
            rsi_period=self.rsi_period,
        )
        self._db           = get_database()
        self._pending: dict = {}        # vt_orderid → "long_entry"|"short_entry"|…
        self._stop_oid:   Optional[str] = None
        self._cooldown    = 0           # bars remaining in cooldown
        self._last_bar:   Optional[BarData] = None
        self._ready       = False       # indicators warmed up

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def on_init(self) -> None:
        self.write_log(f"KDJ-RSI 剥头皮策略初始化  {self.vt_symbol}")
        saved = self._db.load_strategy_state(self.strategy_name)
        if saved:
            stats = saved.get("stats", {})
            self.pos         = stats.get("pos",         0.0)
            self.open_price  = stats.get("open_price",  0.0)
            self.trade_count = stats.get("trade_count", 0)
            self.win_count   = stats.get("win_count",   0)
            self.loss_count  = stats.get("loss_count",  0)
            self.total_pnl   = stats.get("total_pnl",   0.0)
            self.write_log(f"从DuckDB恢复: pos={self.pos}  trades={self.trade_count}")
        # Warm up indicator with historical bars
        self.load_bar(max(self.kdj_period, self.rsi_period) + 5)

    def on_start(self) -> None:
        self.write_log("KDJ-RSI 剥头皮策略启动")
        self._save_state("running")
        self.put_event()

    def on_stop(self) -> None:
        self.write_log("KDJ-RSI 剥头皮策略停止")
        self._save_state("stopped")
        self.put_event()

    # ── Bar handler — all logic here ──────────────────────────────────────────

    def on_bar(self, bar: BarData) -> None:
        self._last_bar = bar
        # Cancel any live stop orders from last bar
        if self._stop_oid:
            self.cancel_order(self._stop_oid)
            self._stop_oid = None

        # Update indicators
        self._ready = self._ind.update(bar)
        if not self._ready:
            return

        # Read indicator values into variables (shown in UI)
        self.k_val  = round(self._ind.k, 2)
        self.d_val  = round(self._ind.d, 2)
        self.j_val  = round(self._ind.j, 2)
        self.rsi_val= round(self._ind.rsi, 2)

        # Cooldown counter
        if self._cooldown > 0:
            self._cooldown -= 1
            self.put_event()
            return

        # ── Exit checks (always first) ────────────────────────────────────────
        if self.pos > 0:
            self._check_long_exit(bar)
        elif self.pos < 0:
            self._check_short_exit(bar)

        # ── Entry checks (only when flat or adding) ───────────────────────────
        if abs(self.pos) < self.max_position:
            self._check_long_entry(bar)
            self._check_short_entry(bar)

        self.put_event()

    def on_tick(self, tick: TickData) -> None:
        """Used only for real-time stop-loss monitoring between bars."""
        if not self.pos or not self.open_price:
            return
        px  = tick.last_price
        pct = abs(px - self.open_price) / max(self.open_price, 1e-10)
        # Hard stop-loss triggered intra-bar
        if self.pos > 0 and px < self.open_price * (1 - self.stop_loss_pct):
            self.write_log(f"止损触发 多头 @ {px:.4f}")
            self._close_long(px, "stop_loss")
        elif self.pos < 0 and px > self.open_price * (1 + self.stop_loss_pct):
            self.write_log(f"止损触发 空头 @ {px:.4f}")
            self._close_short(px, "stop_loss")

    # ── Entry / exit helpers ──────────────────────────────────────────────────

    def _check_long_entry(self, bar: BarData) -> None:
        """Buy when KDJ + RSI give oversold momentum-reversal signal."""
        if not (self._ind.k_crossed_above_d
                and self._ind.j < self.long_j_max
                and self._ind.rsi < self.long_rsi_max):
            return
        qty = self.volume_per_trade
        ids = self.buy(bar.close_price * 1.001, qty)
        for oid in ids:
            self._pending[oid] = "long_entry"
        self.open_price = bar.close_price
        self._log_signal("LONG_ENTRY", bar)

    def _check_short_entry(self, bar: BarData) -> None:
        """Sell short when KDJ + RSI give overbought momentum-reversal signal."""
        if not (self._ind.k_crossed_below_d
                and self._ind.j > self.short_j_min
                and self._ind.rsi > self.short_rsi_min):
            return
        qty = self.volume_per_trade
        ids = self.short(bar.close_price * 0.999, qty)
        for oid in ids:
            self._pending[oid] = "short_entry"
        self.open_price = bar.close_price
        self._log_signal("SHORT_ENTRY", bar)

    def _check_long_exit(self, bar: BarData) -> None:
        """Exit long on K-cross-below or RSI overbought."""
        if self._ind.k_crossed_below_d or self._ind.rsi > self.exit_rsi_long:
            self._close_long(bar.close_price, "signal_exit")

    def _check_short_exit(self, bar: BarData) -> None:
        """Exit short on K-cross-above or RSI oversold."""
        if self._ind.k_crossed_above_d or self._ind.rsi < self.exit_rsi_short:
            self._close_short(bar.close_price, "signal_exit")

    def _close_long(self, price: float, reason: str) -> None:
        if self.pos <= 0:
            return
        ids = self.sell(price * 0.999, abs(self.pos))
        for oid in ids:
            self._pending[oid] = f"long_exit_{reason}"
        pnl = (price - self.open_price) * abs(self.pos)
        self._on_close_pnl(pnl)
        self._log_signal(f"LONG_EXIT_{reason.upper()}", self._last_bar)

    def _close_short(self, price: float, reason: str) -> None:
        if self.pos >= 0:
            return
        ids = self.cover(price * 1.001, abs(self.pos))
        for oid in ids:
            self._pending[oid] = f"short_exit_{reason}"
        pnl = (self.open_price - price) * abs(self.pos)
        self._on_close_pnl(pnl)
        self._log_signal(f"SHORT_EXIT_{reason.upper()}", self._last_bar)

    def _on_close_pnl(self, pnl: float) -> None:
        self.total_pnl += pnl
        if pnl >= 0:
            self.win_count += 1
        else:
            self.loss_count += 1
        self._cooldown = self.cooldown_bars
        self.open_price = 0.0

    # ── Order / trade callbacks ───────────────────────────────────────────────

    def on_order(self, order: OrderData) -> None:
        if order.status in (Status.ALLTRADED, Status.CANCELLED, Status.REJECTED):
            tag = self._pending.pop(order.vt_orderid, "")
            if tag:
                self.write_log(f"订单完成: {tag}  {order.status.value}")

    def on_trade(self, trade: TradeData) -> None:
        self.trade_count += 1
        tag = self._pending.get(trade.vt_orderid, "")
        if "long_entry" in tag:
            self.pos += trade.volume
        elif "short_entry" in tag:
            self.pos -= trade.volume
        elif "long_exit" in tag:
            self.pos -= trade.volume
        elif "short_exit" in tag:
            self.pos += trade.volume
        self.pos = round(self.pos, 8)   # floating-point safety
        self._db.save_trade(trade)
        self._save_state("running")
        self.put_event()

    # ── DB + event helpers ────────────────────────────────────────────────────

    def _log_signal(self, signal: str, bar: Optional[BarData]) -> None:
        price = bar.close_price if bar else 0.0
        self.write_log(
            f"[信号] {signal}  K={self.k_val}  D={self.d_val}  "
            f"J={self.j_val}  RSI={self.rsi_val}  @ {price}"
        )
        # Persist to scalp_signals table
        self._db.log_scalp_signal(
            strategy = self.strategy_name,
            symbol   = self.vt_symbol,
            signal   = signal,
            k        = self.k_val,
            d        = self.d_val,
            j        = self.j_val,
            rsi      = self.rsi_val,
            price    = price,
        )
        # Emit strategy signal event for UI
        self._emit_signal(signal, price)

    def _emit_signal(self, signal: str, price: float) -> None:
        try:
            self.cta_engine.main_engine.event_engine.put(
                __import__("vnpy.event", fromlist=["Event"]).Event(
                    EVENT_STRATEGY_SIGNAL,
                    dict(
                        strategy = self.strategy_name,
                        signal   = signal,
                        code     = self.vt_symbol,
                        k        = self.k_val,
                        d        = self.d_val,
                        j        = self.j_val,
                        rsi      = self.rsi_val,
                        price    = price,
                    )
                )
            )
        except Exception:
            pass

    def _save_state(self, status: str) -> None:
        win_rate = (self.win_count / max(self.win_count + self.loss_count, 1)) * 100
        self._db.save_strategy_state(
            name       = self.strategy_name,
            class_name = self.__class__.__name__,
            status     = status,
            params     = {p: getattr(self, p, None) for p in self.parameters},
            stats      = dict(
                pos         = self.pos,
                open_price  = self.open_price,
                trade_count = self.trade_count,
                win_count   = self.win_count,
                loss_count  = self.loss_count,
                win_rate    = round(win_rate, 1),
                total_pnl   = round(self.total_pnl, 4),
                k           = self.k_val,
                d           = self.d_val,
                j           = self.j_val,
                rsi         = self.rsi_val,
            ),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE FACTORY  – pre-configured instances for OKX and TQSDK
# ═══════════════════════════════════════════════════════════════════════════════

OKX_SCALP_SETTING: dict = {
    "kdj_period":       9,
    "k_smooth":         3.0,
    "d_smooth":         3.0,
    "rsi_period":       14,
    "long_j_max":       20.0,
    "short_j_min":      80.0,
    "long_rsi_max":     35.0,
    "short_rsi_min":    65.0,
    "exit_rsi_long":    60.0,
    "exit_rsi_short":   40.0,
    "stop_loss_pct":    0.005,   # 0.5 % – tighter for crypto
    "volume_per_trade": 0.01,    # 0.01 BTC per signal
    "max_position":     0.03,
    "cooldown_bars":    2,
}

TQSDK_SCALP_SETTING: dict = {
    "kdj_period":       9,
    "k_smooth":         3.0,
    "d_smooth":         3.0,
    "rsi_period":       14,
    "long_j_max":       25.0,    # slightly looser for futures noise
    "short_j_min":      75.0,
    "long_rsi_max":     38.0,
    "short_rsi_min":    62.0,
    "exit_rsi_long":    58.0,
    "exit_rsi_short":   42.0,
    "stop_loss_pct":    0.008,   # 0.8 % – futures tick-size friendly
    "volume_per_trade": 1.0,     # 1 lot per signal
    "max_position":     3.0,
    "cooldown_bars":    3,
}
