"""
strategy_warrant_ls.py
──────────────────────
Long-Short Warrant (权证) Delta-Hedging Strategy
──────────────────────────────────────────────────
Implements a classic warrant delta-neutral position:

  LONG  call/put warrant  (long vega, long gamma, short theta)
  SHORT underlying stock or inverse ETF (delta hedge)

The hedge ratio (number of underlying shares to short) tracks the
warrant's Black-Scholes delta, which changes continuously with price.
The strategy rebalances the hedge whenever delta drifts beyond a
configurable threshold.

Supported warrant types
───────────────────────
  "CALL"  – long call warrant + short underlying
  "PUT"   – long put warrant + long underlying (delta > 0 for put)
  "BULL"  – Hong Kong bull (牛)证 (knock-in/knock-out)
  "BEAR"  – Hong Kong bear (熊)证

Demo mode
─────────
When running without a live gateway the strategy operates in "demo mode"
using synthetic warrant data injected via the DataProvider, allowing the
UI warrant panel to display live P&L and Greek values.

State is persisted in DuckDB (warrant_state table).

Parameters
──────────
  warrant_symbol    : str   = "13680.HKEX"  # Tencent call warrant
  underlying_symbol : str   = "00700.HKEX"  # Tencent H-share
  warrant_type      : str   = "CALL"        # CALL | PUT | BULL | BEAR
  warrant_ratio     : float = 10.0          # shares per warrant (entitlement)
  target_delta      : float = 0.5           # initial target delta
  delta_threshold   : float = 0.05          # rebalance when Δdelta > 5%
  unit_warrants     : int   = 10000         # number of warrants to hold
  stop_loss_pct     : float = 0.30          # stop-loss at 30% of premium paid
  take_profit_pct   : float = 1.00          # take-profit at 100% gain
  iv_floor          : float = 0.10          # min implied vol (safety floor)
"""

from __future__ import annotations

import math
from datetime import datetime, date
from typing import Optional

from vnpy.trader.constant import Direction, Exchange, Offset, OrderType, Status
from vnpy.trader.object import BarData, OrderData, TickData, TradeData

try:
    from vnpy_ctastrategy import CtaTemplate, StopOrder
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
    class StopOrder: pass  # type: ignore

from vnpy_terminal.core.database import get_database
from vnpy_terminal.core.events import EVENT_STRATEGY_DELTA, EVENT_STRATEGY_STATUS


# ═══════════════════════════════════════════════════════════════════════════════
# BLACK-SCHOLES HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _norm_cdf(x: float) -> float:
    """Standard normal CDF (Abramowitz & Stegun approximation)."""
    a = abs(x)
    t = 1.0 / (1.0 + 0.2316419 * a)
    p = t * (0.319381530
             + t * (-0.356563782
                    + t * (1.781477937
                           + t * (-1.821255978
                                  + t * 1.330274429))))
    cdf = 1.0 - (1.0 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * a * a) * p
    return cdf if x >= 0 else 1.0 - cdf

def bs_delta(S: float, K: float, T: float, r: float,
             sigma: float, opt_type: str) -> float:
    """Black-Scholes delta for European call/put."""
    if T <= 0 or S <= 0 or sigma <= 0:
        return 1.0 if opt_type == "CALL" else -1.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    if opt_type == "CALL":
        return _norm_cdf(d1)
    else:   # PUT
        return _norm_cdf(d1) - 1.0

def bs_gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes gamma."""
    if T <= 0 or S <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    return math.exp(-0.5 * d1 ** 2) / (S * sigma * math.sqrt(2 * math.pi * T))

def bs_price(S: float, K: float, T: float, r: float,
             sigma: float, opt_type: str) -> float:
    """Black-Scholes option price."""
    if T <= 0:
        intrinsic = max(0, S - K) if opt_type == "CALL" else max(0, K - S)
        return intrinsic
    if S <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    df = math.exp(-r * T)
    if opt_type == "CALL":
        return S * _norm_cdf(d1) - K * df * _norm_cdf(d2)
    else:
        return K * df * _norm_cdf(-d2) - S * _norm_cdf(-d1)


# ═══════════════════════════════════════════════════════════════════════════════
# WARRANT STATE  (UI-friendly snapshot)
# ═══════════════════════════════════════════════════════════════════════════════

class WarrantSnapshot:
    """Computed warrant metrics for one moment in time."""
    __slots__ = [
        "warrant_px", "underlying_px", "bs_fair_value",
        "delta", "gamma", "theta", "iv",
        "warrant_qty", "hedge_qty",
        "warrant_pnl", "hedge_pnl", "total_pnl",
        "days_to_expiry",
    ]
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY
# ═══════════════════════════════════════════════════════════════════════════════

class WarrantLsStrategy(CtaTemplate):
    """
    Long-Short Warrant delta-hedging strategy.

    vt_symbol  should be set to the warrant code (e.g. "13680.HKEX").
    underlying_symbol is the stock / ETF to short as delta hedge.
    """

    author = "VN.PY Pro Trader"

    # ── Parameters ────────────────────────────────────────────────────────────
    underlying_symbol = "00700.HKEX"
    warrant_type      = "CALL"       # CALL | PUT | BULL | BEAR
    warrant_ratio     = 10.0         # entitlement: shares of underlying per warrant
    target_delta      = 0.5
    delta_threshold   = 0.05         # rebalance trigger
    unit_warrants     = 10_000       # warrants to hold
    stop_loss_pct     = 0.30
    take_profit_pct   = 1.00
    iv_floor          = 0.10
    strike_price      = 0.0          # 0 = auto-set to ATM on first tick
    days_to_expiry    = 30           # calendar days to expiry

    parameters = [
        "underlying_symbol", "warrant_type", "warrant_ratio",
        "target_delta", "delta_threshold", "unit_warrants",
        "stop_loss_pct", "take_profit_pct", "iv_floor",
        "strike_price", "days_to_expiry",
    ]

    # ── Variables (displayed in UI) ───────────────────────────────────────────
    warrant_pos   = 0
    hedge_pos     = 0
    current_delta = 0.0
    iv_estimate   = 0.30
    warrant_cost  = 0.0
    hedge_cost    = 0.0
    total_pnl     = 0.0
    trade_count   = 0

    variables = [
        "warrant_pos", "hedge_pos", "current_delta", "iv_estimate",
        "warrant_cost", "hedge_cost", "total_pnl", "trade_count",
    ]

    def __init__(self, cta_engine, strategy_name: str,
                 vt_symbol: str, setting: dict):
        super().__init__(cta_engine, strategy_name, vt_symbol, setting)
        self._warrant_symbol   = vt_symbol
        self._underlying_symbol= self.underlying_symbol
        self._db               = get_database()
        self._warrant_px: float = 0.0
        self._underlying_px: float = 0.0
        self._pending: dict    = {}    # vt_orderid → tag
        self._strike: float    = self.strike_price
        self._expiry_date: Optional[date] = None
        self._opened: bool     = False
        self._last_rebal_px: float = 0.0

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def on_init(self) -> None:
        self.write_log("权证多空策略初始化")
        saved = self._db.load_warrant_state(self.strategy_name)
        if saved:
            self.warrant_pos   = saved["warrant_qty"]
            self.hedge_pos     = saved["hedge_qty"]
            self.warrant_cost  = saved["warrant_cost"]
            self.hedge_cost    = saved["hedge_cost"]
            self.current_delta = saved["current_delta"]
            self._opened       = (self.warrant_pos > 0)
            self.write_log(f"从DuckDB恢复: 权证={self.warrant_pos}  对冲={self.hedge_pos}")
        self.load_bar(20)

    def on_start(self) -> None:
        self.write_log("权证多空策略启动")
        self._save_state("running")
        self.put_event()

    def on_stop(self) -> None:
        self.write_log("权证多空策略停止")
        self._save_state("stopped")
        self.put_event()

    # ── Price handlers ────────────────────────────────────────────────────────

    def on_tick(self, tick: TickData) -> None:
        if tick.vt_symbol == self._warrant_symbol:
            self._warrant_px = tick.last_price
        elif tick.vt_symbol == self._underlying_symbol:
            self._underlying_px = tick.last_price

        if not self._warrant_px or not self._underlying_px:
            return

        # Auto-set strike on first tick
        if self._strike <= 0:
            self._strike = round(self._underlying_px * 1.0, 2)   # ATM
            self.write_log(f"行权价设为: {self._strike}")

        self._update_greeks()
        self._check_open()
        self._check_rebalance()
        self._check_stop()

    def on_bar(self, bar: BarData) -> None:
        self.put_event()

    def on_order(self, order: OrderData) -> None:
        if order.status not in (Status.ALLTRADED, Status.CANCELLED, Status.REJECTED):
            return
        tag = self._pending.pop(order.vt_orderid, "")
        self.write_log(f"权证订单完成: {tag} {order.status.value}")
        self.put_event()

    def on_trade(self, trade: TradeData) -> None:
        self.trade_count += 1
        tag = self._pending.get(trade.vt_orderid, "")
        if "warrant_buy" in tag:
            self.warrant_pos  += int(trade.volume)
            self.warrant_cost  = trade.price
        elif "hedge_short" in tag:
            self.hedge_pos    += int(trade.volume)
            self.hedge_cost    = trade.price
        elif "warrant_sell" in tag:
            self.warrant_pos  -= int(trade.volume)
        elif "hedge_cover" in tag:
            self.hedge_pos    -= int(trade.volume)
        self._db.save_trade(trade)
        self._save_state("running")
        self.put_event()

    # ═══════════════════════════════════════════════════════════════════════════
    # CORE LOGIC
    # ═══════════════════════════════════════════════════════════════════════════

    def _update_greeks(self) -> None:
        """Recalculate Black-Scholes delta using current market data."""
        T     = max(self.days_to_expiry, 1) / 365.0
        S     = self._underlying_px
        K     = self._strike
        r     = 0.03    # risk-free rate proxy
        sigma = max(self.iv_estimate, self.iv_floor)

        if self.warrant_type in ("CALL", "BULL"):
            self.current_delta = bs_delta(S, K, T, r, sigma, "CALL")
        else:
            self.current_delta = bs_delta(S, K, T, r, sigma, "PUT")

        # Snapshot for UI
        snap = WarrantSnapshot(
            warrant_px    = self._warrant_px,
            underlying_px = self._underlying_px,
            bs_fair_value = bs_price(S, K, T, r, sigma, self.warrant_type),
            delta         = self.current_delta,
            gamma         = bs_gamma(S, K, T, r, sigma),
            theta         = -bs_price(S, K, max(T-1/365,0.001), r, sigma, self.warrant_type) + bs_price(S, K, T, r, sigma, self.warrant_type),
            iv            = sigma,
            warrant_qty   = self.warrant_pos,
            hedge_qty     = self.hedge_pos,
            warrant_pnl   = (self._warrant_px - self.warrant_cost) * self.warrant_pos,
            hedge_pnl     = (self.hedge_cost  - self._underlying_px) * self.hedge_pos,
            total_pnl     = ((self._warrant_px - self.warrant_cost) * self.warrant_pos
                             + (self.hedge_cost - self._underlying_px) * self.hedge_pos),
            days_to_expiry= self.days_to_expiry,
        )
        self.total_pnl = round(snap.total_pnl, 2)
        self._emit_delta(snap)

    def _check_open(self) -> None:
        """Initial position: buy warrants + short underlying hedge."""
        if self._opened or self.warrant_pos > 0:
            return
        # Buy warrants
        ids = self.buy(self._warrant_px * 1.002, self.unit_warrants)
        for oid in ids:
            self._pending[oid] = "warrant_buy"
        # Short underlying (delta-weighted shares)
        hedge_qty = round(
            self.unit_warrants * abs(self.current_delta) / self.warrant_ratio
        )
        hedge_qty = max(100, (hedge_qty // 100) * 100)   # round to lot size
        if self.warrant_type in ("CALL", "BULL"):
            ids = self.short(self._underlying_px * 0.999, hedge_qty)
        else:
            ids = self.buy(self._underlying_px * 1.001, hedge_qty)
        for oid in ids:
            self._pending[oid] = "hedge_short"
        self._opened      = True
        self._last_rebal_px = self._underlying_px
        self.write_log(f"权证建仓: 买入{self.unit_warrants}份权证 对冲{hedge_qty}股底层")

    def _check_rebalance(self) -> None:
        """Rebalance hedge when delta drifts beyond threshold."""
        if not self._opened or self.warrant_pos <= 0:
            return
        target_hedge = round(
            self.warrant_pos * abs(self.current_delta) / self.warrant_ratio
        )
        target_hedge = max(0, (target_hedge // 100) * 100)
        diff         = target_hedge - self.hedge_pos

        if abs(self.current_delta - (self.hedge_pos * self.warrant_ratio / max(self.warrant_pos, 1))) \
                < self.delta_threshold:
            return

        if abs(diff) < 100:
            return   # too small to bother

        if diff > 0:
            if self.warrant_type in ("CALL", "BULL"):
                ids = self.short(self._underlying_px * 0.999, diff)
                tag = "hedge_short"
            else:
                ids = self.buy(self._underlying_px * 1.001, diff)
                tag = "hedge_short"
        else:
            if self.warrant_type in ("CALL", "BULL"):
                ids = self.cover(self._underlying_px * 1.001, -diff)
                tag = "hedge_cover"
            else:
                ids = self.sell(self._underlying_px * 0.999, -diff)
                tag = "hedge_cover"

        for oid in ids:
            self._pending[oid] = tag
        self._last_rebal_px = self._underlying_px
        self.write_log(f"Delta再平衡: Δ={self.current_delta:.3f}  对冲调整{diff:+d}股")

    def _check_stop(self) -> None:
        """Check stop-loss / take-profit conditions."""
        if not self._opened or self.warrant_pos <= 0 or self.warrant_cost <= 0:
            return
        premium_pnl_pct = (self._warrant_px - self.warrant_cost) / self.warrant_cost
        if premium_pnl_pct <= -self.stop_loss_pct:
            self.write_log(f"触发止损: 亏损{premium_pnl_pct:.1%}  平仓中...")
            self._close_all()
        elif premium_pnl_pct >= self.take_profit_pct:
            self.write_log(f"触发止盈: 盈利{premium_pnl_pct:.1%}  平仓中...")
            self._close_all()

    def _close_all(self) -> None:
        self.cancel_all()
        if self.warrant_pos > 0:
            ids = self.sell(self._warrant_px * 0.999, self.warrant_pos)
            for oid in ids:
                self._pending[oid] = "warrant_sell"
        if self.hedge_pos > 0:
            if self.warrant_type in ("CALL", "BULL"):
                ids = self.cover(self._underlying_px * 1.001, self.hedge_pos)
            else:
                ids = self.sell(self._underlying_px * 0.999, self.hedge_pos)
            for oid in ids:
                self._pending[oid] = "hedge_cover"
        self._opened = False

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_state(self, status: str) -> None:
        self._db.save_warrant_state(self.strategy_name, dict(
            warrant_code    = self._warrant_symbol,
            underlying_code = self._underlying_symbol,
            warrant_qty     = self.warrant_pos,
            hedge_qty       = self.hedge_pos,
            warrant_cost    = self.warrant_cost,
            hedge_cost      = self.hedge_cost,
            current_delta   = self.current_delta,
            target_delta    = self.target_delta,
            last_rebalance  = datetime.now(),
            status          = status,
        ))
        self._db.save_strategy_state(
            name       = self.strategy_name,
            class_name = self.__class__.__name__,
            status     = status,
            params     = {p: getattr(self, p, None) for p in self.parameters},
            stats      = dict(
                warrant_pos=self.warrant_pos, hedge_pos=self.hedge_pos,
                current_delta=round(self.current_delta, 4),
                total_pnl=round(self.total_pnl, 2),
                trade_count=self.trade_count,
            ),
        )

    def _emit_delta(self, snap: WarrantSnapshot) -> None:
        try:
            self.cta_engine.main_engine.event_engine.put(
                __import__("vnpy.event", fromlist=["Event"]).Event(
                    EVENT_STRATEGY_DELTA,
                    dict(
                        strategy     = self.strategy_name,
                        delta        = self.current_delta,
                        hedge_qty    = self.hedge_pos,
                        warrant_code = self._warrant_symbol,
                        warrant_px   = snap.warrant_px,
                        underlying_px= snap.underlying_px,
                        bs_fair      = snap.bs_fair_value,
                        gamma        = snap.gamma,
                        theta        = snap.theta,
                        iv           = snap.iv,
                        pnl          = snap.total_pnl,
                    )
                )
            )
        except Exception:
            pass
