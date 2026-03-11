"""
strategy_etf_grid.py
────────────────────
CoreWave ETF Long-Short Grid Strategy
──────────────────────────────────────
Trades a PAIRED ETF set: one "bull" ETF (tracks index positively) and
one "bear" ETF (tracks index inversely).  The strategy:

  1. Divides the index range into N equally-spaced grid levels.
  2. At each grid level, holds a LONG position in the BULL ETF and a
     matching SHORT (via BEAR ETF purchase) as a hedge.
  3. When index falls to grid level i:
       – Buy more BULL ETF (cheap on dip)
       – Buy BEAR ETF (hedge profits as index falls)
  4. When index rises to grid level i+1:
       – Sell BULL ETF (lock in profit)
       – Sell BEAR ETF (hedge no longer needed at that level)
  5. Each level holds a fixed capital slice (capital / N).

Default instrument pair
───────────────────────
  Bull:   510300  沪深300ETF      (SSE)
  Bear:   159655  沪深300反向ETF   (SZSE)
  Signal: IF9999  沪深300期货连续  (CFFEX) – used as the price reference

Compatible gateways: TQSDK (futures), FUTU (ETF quotes)

Parameters
──────────
  bull_symbol    : str   = "510300.SSE"
  bear_symbol    : str   = "159655.SZSE"
  signal_symbol  : str   = "510300.SSE"  # price reference (same as bull for simplicity)
  grid_count     : int   = 10            # number of grid levels
  grid_step      : float = 0.02          # 2 % price step per level
  unit_capital   : float = 10000.0       # capital per level (CNY)
  min_grid_gap   : float = 0.005         # min 0.5 % before re-entry at same level
  rebalance_hour : int   = 14            # daily rebalance at 14:00

State is persisted in DuckDB (grid_state table) so it survives restarts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from vnpy.trader.constant import Direction, Exchange, Offset, OrderType, Status
from vnpy.trader.object import BarData, OrderData, TickData, TradeData

try:
    from vnpy_ctastrategy import CtaTemplate, StopOrder
    from vnpy_ctastrategy.base import EngineType
except ImportError:
    # Minimal stub so file can be imported without vnpy_ctastrategy installed
    class CtaTemplate:   # type: ignore
        author       = ""
        parameters   = []
        variables    = []
        def __init__(self, cta_engine, strategy_name, vt_symbol, setting): pass
        def write_log(self, msg): print(f"[LOG] {msg}")
        def buy(self, price, volume, stop=False, lock=False, net=False): return []
        def sell(self, price, volume, stop=False, lock=False, net=False): return []
        def short(self, price, volume, stop=False, lock=False, net=False): return []
        def cover(self, price, volume, stop=False, lock=False, net=False): return []
        def cancel_order(self, vt_orderid): pass
        def cancel_all(self): pass
        def get_engine_type(self): return None
        def put_event(self): pass
        def send_email(self, msg): pass
    class StopOrder: pass   # type: ignore
    class EngineType:        # type: ignore
        LIVE = "live"
        BACKTESTING = "backtesting"

from vnpy_terminal.core.database import get_database
from vnpy_terminal.core.events import EVENT_STRATEGY_GRID_HIT, EVENT_STRATEGY_STATUS


# ═══════════════════════════════════════════════════════════════════════════════
# GRID LEVEL
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class GridLevel:
    """One level in the price grid."""
    level:         int     = 0
    grid_low:      float   = 0.0    # lower price boundary
    grid_high:     float   = 0.0    # upper price boundary
    bull_qty:      int     = 0      # shares of bull ETF held
    bear_qty:      int     = 0      # shares of bear ETF held
    bull_cost:     float   = 0.0
    bear_cost:     float   = 0.0
    status:        str     = "idle" # idle | long_open | long_close | filled
    last_trade_at: Optional[datetime] = None

    @property
    def midpoint(self) -> float:
        return (self.grid_low + self.grid_high) / 2

    @property
    def pnl(self) -> float:
        return 0.0   # computed externally with current prices


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY
# ═══════════════════════════════════════════════════════════════════════════════

class EtfGridStrategy(CtaTemplate):
    """
    CoreWave ETF Long-Short Grid Strategy.

    vt_symbol  should be set to the BULL ETF (e.g. "510300.SSE").
    The bear ETF is subscribed and traded as a second leg.
    """

    author = "VN.PY Pro Trader"

    # ── Configurable parameters ───────────────────────────────────────────────
    bear_symbol   = "159655.SZSE"  # bear / inverse ETF
    grid_count    = 10             # number of levels
    grid_step     = 0.02           # price step per level (2 %)
    unit_capital  = 10_000.0       # CNY per grid level
    min_grid_gap  = 0.005          # min 0.5 % before re-entry
    rebalance_hour= 14             # daily rebalance hour

    parameters = [
        "bear_symbol", "grid_count", "grid_step",
        "unit_capital", "min_grid_gap", "rebalance_hour",
    ]

    # ── Runtime variables (also displayed in UI) ──────────────────────────────
    bull_pos      = 0
    bear_pos      = 0
    current_level = 0
    grid_base     = 0.0       # price at last grid construction
    total_pnl     = 0.0
    today_pnl     = 0.0
    trade_count   = 0

    variables = [
        "bull_pos", "bear_pos", "current_level",
        "grid_base", "total_pnl", "today_pnl", "trade_count",
    ]

    def __init__(self, cta_engine, strategy_name: str,
                 vt_symbol: str, setting: dict):
        super().__init__(cta_engine, strategy_name, vt_symbol, setting)
        self._bull_symbol  = vt_symbol
        self._bear_symbol  = self.bear_symbol
        self._db           = get_database()
        self._levels:  List[GridLevel]      = []
        self._pending: Dict[str, str]       = {}   # vt_orderid → "bull_buy"|"bear_buy"|…
        self._bull_price   = 0.0
        self._bear_price   = 0.0
        self._last_rebal   = None

    # ── CtaTemplate lifecycle ─────────────────────────────────────────────────

    def on_init(self) -> None:
        self.write_log("ETF网格策略初始化")
        # Restore grid from DB
        saved = self._db.load_grid_state(self.strategy_name)
        if saved:
            self._restore_from_db(saved)
            self.write_log(f"从DuckDB恢复网格: {len(self._levels)} 层")
        self.load_bar(10)    # warm up with 10 bars

    def on_start(self) -> None:
        self.write_log("ETF网格策略启动")
        self._save_strategy_state("running")
        self.put_event()

    def on_stop(self) -> None:
        self.write_log("ETF网格策略停止")
        self._save_strategy_state("stopped")
        self.put_event()

    # ── Price feed handlers ───────────────────────────────────────────────────

    def on_tick(self, tick: TickData) -> None:
        if tick.vt_symbol == self._bull_symbol:
            self._bull_price = tick.last_price
            if not self._levels:
                self._build_grid(tick.last_price)
            self._check_grid()
        elif tick.vt_symbol == self._bear_symbol:
            self._bear_price = tick.last_price

    def on_bar(self, bar: BarData) -> None:
        """Daily bar: check rebalance."""
        if bar.datetime.hour >= self.rebalance_hour and \
           self._last_rebal != bar.datetime.date():
            self._last_rebal = bar.datetime.date()
            self._rebalance()

    # ── Order / trade callbacks ───────────────────────────────────────────────

    def on_order(self, order: OrderData) -> None:
        if order.status not in (Status.ALLTRADED, Status.CANCELLED, Status.REJECTED):
            return
        tag = self._pending.pop(order.vt_orderid, "")
        if not tag:
            return
        self.write_log(f"订单完成: {tag}  {order.status.value}")
        self.put_event()

    def on_trade(self, trade: TradeData) -> None:
        self.trade_count += 1
        # Update position counts
        if "bull_buy" in self._pending.get(trade.vt_orderid, ""):
            self.bull_pos += int(trade.volume)
        elif "bear_buy" in self._pending.get(trade.vt_orderid, ""):
            self.bear_pos += int(trade.volume)
        elif "bull_sell" in self._pending.get(trade.vt_orderid, ""):
            self.bull_pos -= int(trade.volume)
        elif "bear_sell" in self._pending.get(trade.vt_orderid, ""):
            self.bear_pos -= int(trade.volume)
        # Persist to DB
        self._db.save_trade(trade)
        self._save_grid_to_db()
        self.put_event()

    # ═══════════════════════════════════════════════════════════════════════════
    # GRID LOGIC
    # ═══════════════════════════════════════════════════════════════════════════

    def _build_grid(self, base_price: float) -> None:
        """Construct grid levels centred around base_price."""
        self._levels = []
        self.grid_base = base_price
        half = self.grid_count // 2
        step = base_price * self.grid_step

        for i in range(self.grid_count):
            offset = (i - half) * step
            low    = base_price + offset
            high   = low + step
            self._levels.append(GridLevel(
                level     = i,
                grid_low  = round(low,  3),
                grid_high = round(high, 3),
            ))
        self.write_log(f"网格构建完成: base={base_price:.3f}  "
                       f"range=[{self._levels[0].grid_low:.3f}, "
                       f"{self._levels[-1].grid_high:.3f}]")
        self._save_grid_to_db()

    def _check_grid(self) -> None:
        """Scan grid levels and fire orders on price crossing."""
        if not self._levels or not self._bull_price:
            return
        for lv in self._levels:
            self._check_level(lv)

    def _check_level(self, lv: GridLevel) -> None:
        px = self._bull_price

        # ── Price dropped into this level: BUY bull + BUY bear (long hedge) ──
        if lv.status == "idle" and lv.grid_low <= px <= lv.grid_high:
            unit  = self.unit_capital
            qty_b = max(1, int(unit / px / 100) * 100)       # nearest 100 shares
            qty_e = max(1, int(unit / max(self._bear_price, 0.01) / 100) * 100)

            ids_bull = self.buy(self._bull_price * 1.001, qty_b)
            ids_bear = self.buy(self._bear_price * 1.001, qty_e)   # buy bear ETF too

            for oid in ids_bull:
                self._pending[oid] = f"bull_buy_L{lv.level}"
            for oid in ids_bear:
                self._pending[oid] = f"bear_buy_L{lv.level}"

            lv.bull_qty   = qty_b
            lv.bear_qty   = qty_e
            lv.bull_cost  = self._bull_price
            lv.bear_cost  = self._bear_price
            lv.status     = "long_open"
            lv.last_trade_at = datetime.now()
            self.current_level = lv.level
            self._emit_grid_hit(lv, "open")
            self.write_log(f"网格 L{lv.level} 开仓: 买入 {qty_b}份 牛ETF + {qty_e}份 熊ETF @ {px:.3f}")

        # ── Price rose above this level: SELL bull + SELL bear (take profit) ──
        elif lv.status == "long_open" and px >= lv.grid_high * (1 + self.min_grid_gap):
            if lv.bull_qty > 0:
                ids = self.sell(self._bull_price * 0.999, lv.bull_qty)
                for oid in ids:
                    self._pending[oid] = f"bull_sell_L{lv.level}"
            if lv.bear_qty > 0:
                ids = self.sell(self._bear_price * 0.999, lv.bear_qty)
                for oid in ids:
                    self._pending[oid] = f"bear_sell_L{lv.level}"
            lv.status = "long_close"
            self._emit_grid_hit(lv, "close")
            self.write_log(f"网格 L{lv.level} 平仓: 卖出 {lv.bull_qty}份 牛ETF + {lv.bear_qty}份 熊ETF @ {px:.3f}")

        elif lv.status == "long_close":
            # Reset level once orders clear
            if lv.vt_orderid not in self._pending if hasattr(lv, 'vt_orderid') else True:
                pnl = (self._bull_price - lv.bull_cost) * lv.bull_qty + \
                      (self._bear_price - lv.bear_cost) * lv.bear_qty
                self.total_pnl += pnl
                lv.bull_qty = 0; lv.bear_qty = 0
                lv.status   = "idle"
                self._save_grid_to_db()

    def _rebalance(self) -> None:
        """Daily P&L calculation and grid re-centring if price drifted far."""
        if not self._bull_price:
            return
        drift = abs(self._bull_price - self.grid_base) / max(self.grid_base, 0.01)
        if drift > self.grid_step * self.grid_count * 0.5:
            self.write_log(f"价格偏移 {drift:.1%}，重建网格")
            self.cancel_all()
            self._build_grid(self._bull_price)
        # Snapshot today P&L
        self.today_pnl = sum(
            (self._bull_price - lv.bull_cost) * lv.bull_qty +
            (self._bear_price - lv.bear_cost) * lv.bear_qty
            for lv in self._levels if lv.status == "long_open"
        )
        self._save_strategy_state("running")
        self.put_event()

    # ── DB persistence helpers ────────────────────────────────────────────────

    def _save_grid_to_db(self) -> None:
        rows = [dict(
            level=lv.level, bull_symbol=self._bull_symbol,
            bear_symbol=self._bear_symbol,
            bull_qty=lv.bull_qty, bear_qty=lv.bear_qty,
            bull_cost=lv.bull_cost, bear_cost=lv.bear_cost,
            grid_low=lv.grid_low, grid_high=lv.grid_high,
            status=lv.status, last_trade_at=lv.last_trade_at,
        ) for lv in self._levels]
        self._db.save_grid_state(self.strategy_name, rows)

    def _restore_from_db(self, saved: List[dict]) -> None:
        self._levels = [GridLevel(
            level        = r["level"],
            grid_low     = r["grid_low"],
            grid_high    = r["grid_high"],
            bull_qty     = r["bull_qty"],
            bear_qty     = r["bear_qty"],
            bull_cost    = r["bull_cost"],
            bear_cost    = r["bear_cost"],
            status       = r["status"],
            last_trade_at= r.get("last_trade_at"),
        ) for r in saved]
        if self._levels:
            self.grid_base = self._levels[len(self._levels)//2].midpoint

    def _save_strategy_state(self, status: str) -> None:
        self._db.save_strategy_state(
            name       = self.strategy_name,
            class_name = self.__class__.__name__,
            status     = status,
            params     = {p: getattr(self, p, None) for p in self.parameters},
            stats      = dict(
                bull_pos=self.bull_pos, bear_pos=self.bear_pos,
                total_pnl=round(self.total_pnl, 2),
                today_pnl=round(self.today_pnl, 2),
                trade_count=self.trade_count,
            ),
        )

    def _emit_grid_hit(self, lv: GridLevel, direction: str) -> None:
        try:
            self.cta_engine.main_engine.event_engine.put(
                __import__("vnpy.event", fromlist=["Event"]).Event(
                    EVENT_STRATEGY_GRID_HIT,
                    dict(
                        strategy  = self.strategy_name,
                        level     = lv.level,
                        direction = direction,
                        price     = self._bull_price,
                        symbol    = self._bull_symbol,
                    )
                )
            )
        except Exception:
            pass   # non-critical notification
