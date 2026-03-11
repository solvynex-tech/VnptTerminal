"""
trader_data.py
──────────────
DataProvider bridges vnpy's MainEngine ↔ the UI event layer.

Architecture
────────────
                    ┌──────────────┐
    FutuGateway ───▶│              │───▶ EVENT_TICK / EVENT_ORDER / …
    (worker thread) │  EventEngine │
                    │  (worker thr)│◀─── EVENT_UI_*  (from widgets)
                    └──────┬───────┘
                           │  handler() called on EventEngine thread
                           ▼
                    ┌──────────────┐
                    │ DataProvider │  (QObject – lives on Qt main thread)
                    │              │  Internal Signals marshal EE→Qt thread
                    │  state cache │  QTimer drives demo-mode ticker
                    └──────┬───────┘
                           │  event_engine.put(Event(EVENT_DATA_*, dict))
                           ▼
                    ┌──────────────┐
                    │  EventEngine │
                    │  worker thr  │  calls lambda e: widget_sig.emit(e.data)
                    └──────┬───────┘
                           │  PySide6 auto-queues cross-thread signal
                           ▼
                    ┌──────────────┐
                    │  Qt widgets  │  update themselves on main thread
                    └──────────────┘

Thread-safety
─────────────
All state mutations in DataProvider happen on the Qt main thread via
internal Signal marshaling.  The EventEngine callbacks (EE thread) only
call internal Signals; the connected slots run on the Qt main thread.
The only shared state between threads is the queue inside vnpy's
EventEngine, which is itself thread-safe.

Demo mode
─────────
When no gateway is connected DataProvider runs a QTimer-based sim ticker
using static _DEMO_STOCKS data.  As soon as real TickData arrives the demo
ticker is suppressed for that symbol.
"""

from __future__ import annotations

import math
import random
import threading
from datetime import datetime
from typing import Dict, List, Optional

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from vnpy.event import Event, EventEngine
from vnpy.trader.constant import Direction, Exchange, Offset, OrderType, Status
from vnpy.trader.engine import MainEngine
from vnpy.trader.object import (
    CancelRequest, ContractData, OrderData, OrderRequest,
    PositionData, SubscribeRequest, TickData, TradeData, AccountData,
)

from vnpy_terminal.core.events import (
    # Standard vnpy
    EVENT_TICK, EVENT_ORDER, EVENT_TRADE, EVENT_POSITION,
    EVENT_ACCOUNT, EVENT_CONTRACT, EVENT_LOG,
    # Futu custom
    EVENT_FUTU_DEPTH, EVENT_FUTU_STATUS,
    # OKX custom
    EVENT_OKX_STATUS, EVENT_OKX_LIQUIDATION,
    # TQSDK custom
    EVENT_TQSDK_STATUS,
    # Strategy layer
    EVENT_STRATEGY_STATUS, EVENT_STRATEGY_GRID_HIT,
    EVENT_STRATEGY_DELTA, EVENT_STRATEGY_SIGNAL,
    # UI → DataProvider
    EVENT_UI_STOCK_SELECT, EVENT_UI_WL_TAB, EVENT_UI_WL_REFRESH,
    EVENT_UI_NEWS_TAB, EVENT_UI_ORDER_SUBMIT, EVENT_UI_ORDER_CANCEL,
    EVENT_UI_SUBSCRIBE, EVENT_UI_SOURCE_SWITCH,
    EVENT_UI_CONNECT_GW, EVENT_UI_DISCONNECT_GW,
    # DataProvider → UI
    EVENT_DATA_SNAPSHOT, EVENT_DATA_WL_ROWS, EVENT_DATA_CHART,
    EVENT_DATA_DEPTH, EVENT_DATA_NEWS, EVENT_DATA_POSITIONS,
    EVENT_DATA_ORDERS, EVENT_DATA_ACCOUNT, EVENT_DATA_ORDER_DONE,
    EVENT_DATA_TOAST, EVENT_DATA_TICK, EVENT_DATA_GW_STATUS,
)
from vnpy_terminal.gateways.futu import (
    FutuDepthData, display_code_to_vt, vt_to_futu_code,
)
from vnpy_terminal.core.database import get_database

# ═══════════════════════════════════════════════════════════════════════════════
# STATIC DEMO DATA  (shown when no gateway is connected)
# ═══════════════════════════════════════════════════════════════════════════════

_DEMO_STOCKS: Dict[str, dict] = {
    "00700.HK": dict(name="腾讯控股",  px=298.20, chg=3.00,  pct=1.02,  o=295.00, h=300.50, l=293.80, pc=295.20, vol="12.5M", amt="3.72B", mc="2.85T",  pe=15.2,  h52=368.40, sym="HK$", tp="hk"),
    "09988.HK": dict(name="阿里巴巴",  px=85.10,  chg=-0.46, pct=-0.54, o=86.00,  h=87.20,  l=84.80,  pc=85.56,  vol="28.2M", amt="2.41B", mc="1.82T",  pe=18.4,  h52=108.70, sym="HK$", tp="hk"),
    "TSLA":     dict(name="Tesla Inc", px=180.50, chg=4.19,  pct=2.32,  o=178.20, h=182.30, l=177.50, pc=175.88, vol="45.2M", amt="8.15B", mc="572.8B", pe=45.2,  h52=299.29, sym="$",   tp="us"),
    "NVDA":     dict(name="NVIDIA",    px=450.20, chg=8.20,  pct=1.85,  o=444.00, h=452.80, l=443.20, pc=442.00, vol="32.1M", amt="14.4B", mc="1.11T",  pe=58.3,  h52=502.66, sym="$",   tp="us"),
    "AAPL":     dict(name="Apple Inc", px=175.50, chg=1.44,  pct=0.82,  o=174.20, h=176.80, l=173.90, pc=174.06, vol="55.8M", amt="9.8B",  mc="2.73T",  pe=28.9,  h52=198.23, sym="$",   tp="us"),
    "03690.HK": dict(name="美团",      px=142.50, chg=3.00,  pct=2.15,  o=139.80, h=143.60, l=139.20, pc=139.50, vol="18.5M", amt="2.62B", mc="862B",   pe=22.1,  h52=168.90, sym="HK$", tp="hk"),
    "BTCUSDT":  dict(name="Bitcoin",   px=42350,  chg=1250,  pct=3.04,  o=41800,  h=43100,  l=41200,  pc=41100,  vol="12.5K", amt="$525M", mc="$830B",  pe="--",  h52=52000,  sym="$",   tp="crypto"),
}

_WL_FAV:    List[str]   = ["00700.HK", "09988.HK", "TSLA", "NVDA", "AAPL"]
_WL_STRAT:  List[tuple] = [
    ("低估值高增长 (23只)", ["00700.HK", "09988.HK", "03690.HK"]),
    ("突破形态 (15只)",     ["TSLA", "NVDA"]),
    ("AI推荐 (8只)",        ["AAPL", "BTCUSDT"]),
]
_WL_SECTOR: List[tuple] = [
    ("港股互联网", ["00700.HK", "09988.HK", "03690.HK"]),
    ("美股科技",   ["TSLA", "NVDA", "AAPL"]),
    ("加密货币",   ["BTCUSDT"]),
]
_DEMO_POSITIONS = [
    dict(code="00700.HK", name="腾讯控股",  qty=1000, cost=295.20),
    dict(code="09988.HK", name="阿里巴巴",  qty=500,  cost=88.30),
    dict(code="TSLA",     name="Tesla Inc", qty=100,  cost=172.40),
    dict(code="NVDA",     name="NVIDIA",    qty=200,  cost=430.00),
]
_DEMO_ORDERS = [
    dict(t="10:30:15", code="00700.HK", name="腾讯控股",  dir="买入", px=295.50, qty=1000, st="已成交",  vt_orderid=""),
    dict(t="09:45:38", code="03690.HK", name="美团",      dir="卖出", px=138.50, qty=1000, st="已成交",  vt_orderid=""),
    dict(t="10:02:55", code="BTCUSDT",  name="Bitcoin",   dir="买入", px=41200,  qty=0.5,  st="部分成交", vt_orderid=""),
]
_DEMO_NEWS: Dict[str, List[dict]] = {
    "rel": [
        dict(t="腾讯Q3净利润同比增长33%，超市场预期",    m="10:30 · 公告"),
        dict(t="港股通净流入超20亿，互联网板块领涨",       m="10:15 · 财经"),
    ],
    "ann": [
        dict(t="【公告】腾讯控股(00700)拟回购股份30亿港元", m="11:00 · 公告"),
        dict(t="【公告】TSLA Q3电动车交付量创新高",        m="08:30 · 公告"),
    ],
    "rep": [
        dict(t="【高盛】腾讯目标价上调至370港元",          m="09:00 · 研报"),
        dict(t="【摩根】NVDA：AI算力需求持续超预期",        m="08:00 · 研报"),
    ],
}

# ── Settings & source catalogue (read-once by SettingsPage) ───────────────────
SETTINGS: dict = {
    "auto_connect_data":  False,
    "auto_connect_acct":  False,
    "order_confirm":      True,
    "sound_alert":        True,
    "dark_mode":          True,
    "price_flash":        True,
    "default_data_src":   "FUTU",
    "default_account":    "富途模拟",
    "default_tf":         "1h",
    "language":           "中文简体",
    "max_position_pct":   80,
    "max_order_amount":   100_000,
    "max_daily_loss":     50_000,
    "max_single_pct":     20,
    "risk_stop_on_loss":  True,
    "risk_block_over":    True,
    "risk_double_confirm":True,
    "notify_wechat":      "",
    "notify_tg_token":    "",
    "notify_tg_chat":     "",
    "notify_email":       "",
    "notify_fill":        True,
    "notify_signal":      True,
    "notify_strat_stop":  True,
    "notify_risk":        True,
    "notify_disconnect":  False,
}

SOURCES: dict = {
    "datasrc": [
        dict(icon="📊", name="FUTU OpenD",  meta="港美股实盘 · 未连接",  enabled=False, gw="FUTU"),
        dict(icon="🔶", name="OKX",          meta="加密货币 · 未连接",   enabled=False, gw="OKX"),
        dict(icon="🟡", name="天勤TQSDK",    meta="期货/商品 · 未连接",  enabled=False, gw="TQSDK"),
        dict(icon="🌐", name="IBKR",          meta="全球市场 · 未连接",   enabled=False, gw="IB"),
    ],
    "account": [
        dict(icon="💼", name="富途模拟账号",  meta="模拟账号 · 未连接",   enabled=False),
        dict(icon="💰", name="富途实盘账号",  meta="实盘账号 · 未连接",   enabled=False),
        dict(icon="🔶", name="OKX模拟账号",   meta="OKX模拟 · 未连接",   enabled=False),
        dict(icon="🟡", name="天勤模拟账号",  meta="天勤仿真 · 未连接",   enabled=False),
    ],
    "news": [
        dict(icon="📰", name="东方财富",     meta="财经媒体 · 已启用",    enabled=True),
        dict(icon="📰", name="新浪财经",     meta="财经媒体 · 已启用",    enabled=True),
        dict(icon="🌐", name="Bloomberg",   meta="国际财经 · 未启用",    enabled=False),
    ],
}

# Default Futu gateway settings (can be overridden in Settings page)
FUTU_DEFAULT_SETTING = {
    "host":   "127.0.0.1",
    "port":   11111,
    "market": "HK",
    "env":    "SIMULATE",
    "acc_id": 0,
}

# Default OKX gateway settings
OKX_DEFAULT_SETTING = {
    "api_key":    "",
    "secret_key": "",
    "passphrase": "",
    "testnet":    True,
    "leverage":   5,
    "td_mode":    "cross",
}

# Default TQSDK gateway settings
TQSDK_DEFAULT_SETTING = {
    "username":   "",
    "password":   "",
    "broker_id":  "9999",
    "td_address": "tcp://180.168.146.187:10101",
    "md_address": "tcp://180.168.146.187:10110",
    "simulate":   True,
    "auth_code":  "",
    "app_id":     "",
}


# ═══════════════════════════════════════════════════════════════════════════════
# VNPY STATUS → UI STRING
# ═══════════════════════════════════════════════════════════════════════════════

_STATUS_CN: Dict[Status, str] = {
    Status.SUBMITTING: "已报",
    Status.NOTTRADED:  "未成交",
    Status.PARTTRADED: "部分成交",
    Status.ALLTRADED:  "已成交",
    Status.CANCELLED:  "已撤",
    Status.REJECTED:   "已拒绝",
}
_DIR_CN: Dict[Direction, str] = {
    Direction.LONG:  "买入",
    Direction.SHORT: "卖出",
    Direction.NET:   "净",
}


# ═══════════════════════════════════════════════════════════════════════════════
# DATA PROVIDER
# ═══════════════════════════════════════════════════════════════════════════════

class DataProvider(QObject):
    """
    The single source of truth between MainEngine and all UI widgets.

    • Subscribes to vnpy EventEngine for standard and Futu-custom events.
    • Internal Signals (prefixed _sig_) marshal cross-thread calls safely
      onto the Qt main thread before mutating any state.
    • Emits EVENT_DATA_* events back onto the EventEngine so widgets can
      subscribe uniformly via EventEngine.register().
    • Maintains a mutable copy of _DEMO_STOCKS; real gateway ticks overlay
      demo prices symbol by symbol.
    """

    # ── Internal Signals (EventEngine thread → Qt main thread) ────────────────
    # Each raw EventEngine callback emits one of these; the connected slot
    # runs on the Qt main thread via PySide6's automatic queued delivery.
    _sig_tick        = Signal(object)   # TickData
    _sig_order       = Signal(object)   # OrderData
    _sig_trade       = Signal(object)   # TradeData
    _sig_position    = Signal(object)   # PositionData
    _sig_account     = Signal(object)   # AccountData
    _sig_contract    = Signal(object)   # ContractData
    _sig_depth       = Signal(object)   # FutuDepthData (keyed by vt_symbol prefix)
    _sig_gw_status   = Signal(object)   # dict {gateway, connected, msg}
    _sig_strat_status= Signal(object)   # dict strategy status
    _sig_strat_signal= Signal(object)   # dict KDJ/RSI signal
    _sig_strat_delta = Signal(object)   # dict warrant delta
    _sig_strat_grid  = Signal(object)   # dict grid level hit
    _sig_liquidation = Signal(object)   # dict OKX liquidation warning
    # UI events (also delivered via EE, also need main-thread dispatch)
    _sig_ui_select   = Signal(object)   # str  code
    _sig_ui_wl_tab   = Signal(object)   # str  tab
    _sig_ui_refresh  = Signal(object)   # None
    _sig_ui_news     = Signal(object)   # str  tab
    _sig_ui_submit   = Signal(object)   # dict
    _sig_ui_cancel   = Signal(object)   # str  vt_orderid
    _sig_ui_source   = Signal(object)   # dict
    _sig_ui_connect  = Signal(object)   # dict {gateway, setting}
    _sig_ui_discon   = Signal(object)   # str  gateway_name
    _sig_ui_subscribe= Signal(object)   # str  vt_symbol

    def __init__(self, main_engine: MainEngine, event_engine: EventEngine):
        super().__init__()
        self._me = main_engine
        self._ee = event_engine

        # ── DuckDB storage ────────────────────────────────────────────────────
        self._db = get_database()

        # ── Application state (all accessed from Qt main thread only) ─────────
        self._stocks: Dict[str, dict] = {k: dict(v) for k, v in _DEMO_STOCKS.items()}
        self._cur: str = "TSLA"
        self._wl_tab: str = "fav"
        self._news_tab: str = "rel"

        # Caches built from real gateway events; keyed by vt_symbol or vt_orderid
        self._tick_cache: Dict[str, TickData]     = {}
        self._order_cache: Dict[str, dict]        = {}   # vt_orderid → row dict
        self._position_cache: Dict[str, dict]     = {}   # vt_positionid → row dict
        self._account_cache: Dict[str, dict]      = {}   # vt_accountid → row dict
        self._contract_cache: Dict[str, ContractData] = {}

        # Demo positions & orders (replaced by real data once connected)
        self._demo_positions = [dict(p) for p in _DEMO_POSITIONS]
        self._demo_orders    = [dict(o) for o in _DEMO_ORDERS]

        # Connected gateways
        self._connected_gws: set = set()

        # ── Connect internal signals → main-thread slots ──────────────────────
        self._sig_tick.connect(self._on_tick)
        self._sig_order.connect(self._on_order)
        self._sig_trade.connect(self._on_trade)
        self._sig_position.connect(self._on_position)
        self._sig_account.connect(self._on_account)
        self._sig_contract.connect(self._on_contract)
        self._sig_depth.connect(self._on_depth)
        self._sig_gw_status.connect(self._on_gw_status)
        self._sig_strat_status.connect(self._on_strat_status)
        self._sig_strat_signal.connect(self._on_strat_signal)
        self._sig_strat_delta.connect(self._on_strat_delta)
        self._sig_strat_grid.connect(self._on_strat_grid)
        self._sig_liquidation.connect(self._on_liquidation)
        self._sig_ui_select.connect(self._on_ui_select)
        self._sig_ui_wl_tab.connect(self._on_ui_wl_tab)
        self._sig_ui_refresh.connect(self._on_ui_refresh)
        self._sig_ui_news.connect(self._on_ui_news)
        self._sig_ui_submit.connect(self._on_ui_submit)
        self._sig_ui_cancel.connect(self._on_ui_cancel)
        self._sig_ui_source.connect(self._on_ui_source)
        self._sig_ui_connect.connect(self._on_ui_connect)
        self._sig_ui_discon.connect(self._on_ui_discon)
        self._sig_ui_subscribe.connect(self._on_ui_subscribe)

        # ── Register on EventEngine (each lambda runs on EE thread) ──────────
        ee = event_engine
        ee.register(EVENT_TICK,             lambda e: self._sig_tick.emit(e.data))
        ee.register(EVENT_ORDER,            lambda e: self._sig_order.emit(e.data))
        ee.register(EVENT_TRADE,            lambda e: self._sig_trade.emit(e.data))
        ee.register(EVENT_POSITION,         lambda e: self._sig_position.emit(e.data))
        ee.register(EVENT_ACCOUNT,          lambda e: self._sig_account.emit(e.data))
        ee.register(EVENT_CONTRACT,         lambda e: self._sig_contract.emit(e.data))
        ee.register(EVENT_FUTU_STATUS,      lambda e: self._sig_gw_status.emit(e.data))
        ee.register(EVENT_OKX_STATUS,       lambda e: self._sig_gw_status.emit(e.data))
        ee.register(EVENT_TQSDK_STATUS,     lambda e: self._sig_gw_status.emit(e.data))
        ee.register(EVENT_OKX_LIQUIDATION,  lambda e: self._sig_liquidation.emit(e.data))
        # Futu depth: event type includes vt_symbol suffix; match prefix only
        ee.register(EVENT_FUTU_DEPTH,       lambda e: self._sig_depth.emit(e.data))
        # Strategy layer events
        ee.register(EVENT_STRATEGY_STATUS,  lambda e: self._sig_strat_status.emit(e.data))
        ee.register(EVENT_STRATEGY_SIGNAL,  lambda e: self._sig_strat_signal.emit(e.data))
        ee.register(EVENT_STRATEGY_DELTA,   lambda e: self._sig_strat_delta.emit(e.data))
        ee.register(EVENT_STRATEGY_GRID_HIT,lambda e: self._sig_strat_grid.emit(e.data))
        # UI events
        ee.register(EVENT_UI_STOCK_SELECT,  lambda e: self._sig_ui_select.emit(e.data))
        ee.register(EVENT_UI_WL_TAB,        lambda e: self._sig_ui_wl_tab.emit(e.data))
        ee.register(EVENT_UI_WL_REFRESH,    lambda e: self._sig_ui_refresh.emit(e.data))
        ee.register(EVENT_UI_NEWS_TAB,      lambda e: self._sig_ui_news.emit(e.data))
        ee.register(EVENT_UI_ORDER_SUBMIT,  lambda e: self._sig_ui_submit.emit(e.data))
        ee.register(EVENT_UI_ORDER_CANCEL,  lambda e: self._sig_ui_cancel.emit(e.data))
        ee.register(EVENT_UI_SOURCE_SWITCH, lambda e: self._sig_ui_source.emit(e.data))
        ee.register(EVENT_UI_CONNECT_GW,    lambda e: self._sig_ui_connect.emit(e.data))
        ee.register(EVENT_UI_DISCONNECT_GW, lambda e: self._sig_ui_discon.emit(e.data))
        ee.register(EVENT_UI_SUBSCRIBE,     lambda e: self._sig_ui_subscribe.emit(e.data))

        # ── Demo-mode ticker  (fires on Qt main thread) ───────────────────────
        self._demo_timer = QTimer(self)
        self._demo_timer.setInterval(2500)
        self._demo_timer.timeout.connect(self._demo_tick)
        self._demo_timer.start()

    # ── Public bootstrap ──────────────────────────────────────────────────────

    def bootstrap(self) -> None:
        """Push the full initial UI state once all widgets are created."""
        self._emit_wl()
        self._emit_snapshot(self._cur)
        self._emit_chart(self._cur)
        self._emit_depth_demo(self._cur)
        self._emit_news(self._news_tab)
        self._emit_positions()
        self._emit_orders()

    # ═══════════════════════════════════════════════════════════════════════════
    # vnpy EVENT HANDLERS  (Qt main thread via internal Signals)
    # ═══════════════════════════════════════════════════════════════════════════

    @Slot(object)
    def _on_tick(self, tick: TickData) -> None:
        """Real-time price update from any connected gateway."""
        code = _vt_to_display(tick.symbol, tick.exchange)
        self._tick_cache[tick.vt_symbol] = tick
        self._db.save_tick_data([tick])

        # Add to stocks cache if not exists (real data from gateway)
        if code not in self._stocks:
            self._stocks[code] = dict(
                name=code, px=tick.last_price or 0, chg=0, pct=0,
                o=tick.open_price or 0, h=tick.high_price or 0, l=tick.low_price or 0,
                pc=tick.pre_close or tick.last_price or 0,
                vol="0", amt="0", mc="--", pe="--", h52="--",
                sym="HK$" if "HK" in code else "$", tp="live"
            )

        # Update local cache with real data
        s = self._stocks[code]
        if tick.last_price:
            s["px"] = tick.last_price
        if tick.pre_close:
            s["pc"] = tick.pre_close
            s["chg"] = round(tick.last_price - tick.pre_close, 4) if tick.last_price else 0
            s["pct"] = round((tick.last_price - tick.pre_close) / max(tick.pre_close, 0.001) * 100, 2) if tick.last_price else 0
        if tick.open_price:  s["o"] = tick.open_price
        if tick.high_price:  s["h"] = tick.high_price
        if tick.low_price:   s["l"] = tick.low_price
        s["vol"] = _fmt_vol(tick.volume)
        s["amt"] = _fmt_amt(tick.turnover)
        s["tp"] = "live"

        if code == self._cur:
            self._put(EVENT_DATA_TICK, dict(
                code=code, px=s["px"], chg=s["chg"], pct=s["pct"], sym=s["sym"]
            ))
            self._emit_snapshot(code)
            self._emit_wl()

    @Slot(object)
    def _on_order(self, order: OrderData) -> None:
        """Order status update (SUBMITTING → ALLTRADED etc.)."""
        code = _vt_to_display(order.symbol, order.exchange)
        row = dict(
            t           = order.datetime.strftime("%H:%M:%S") if order.datetime else "--",
            code        = code,
            name        = self._stocks.get(code, {}).get("name", code),
            dir         = _DIR_CN.get(order.direction, ""),
            px          = order.price,
            qty         = order.volume,
            st          = _STATUS_CN.get(order.status, str(order.status)),
            vt_orderid  = order.vt_orderid,
        )
        self._order_cache[order.vt_orderid] = row
        self._emit_orders()

    @Slot(object)
    def _on_trade(self, trade: TradeData) -> None:
        """A fill arrived; trigger a toast and positions refresh."""
        code    = _vt_to_display(trade.symbol, trade.exchange)
        dir_cn  = _DIR_CN.get(trade.direction, "")
        sym     = self._stocks.get(code, {}).get("sym", "")
        msg     = f"✓ 成交: {dir_cn} {code}  {trade.volume}股 @ {sym}{trade.price}"
        self._put(EVENT_DATA_TOAST,    dict(msg=msg, ms=2800))
        self._put(EVENT_DATA_ORDER_DONE, dict(
            order   = dict(code=code, dir=dir_cn, qty=trade.volume, px=trade.price),
            message = msg,
            ms      = 2800,
        ))
        # Persist fill to DuckDB
        self._db.save_trade(trade)
        # Re-query positions (real gateway call)
        for gw in self._connected_gws:
            gw_obj = self._me.get_gateway(gw)
            if gw_obj:
                gw_obj.query_position()

    @Slot(object)
    def _on_position(self, pos: PositionData) -> None:
        """Rebuild the positions panel from all received PositionData objects."""
        code = _vt_to_display(pos.symbol, pos.exchange)
        self._position_cache[pos.vt_positionid] = dict(
            code    = code,
            name    = self._stocks.get(code, {}).get("name", code),
            qty     = pos.volume,
            cost    = pos.price,
            sym     = self._stocks.get(code, {}).get("sym", ""),
        )
        self._emit_positions()

    @Slot(object)
    def _on_account(self, acc: AccountData) -> None:
        """Account cash update."""
        self._account_cache[acc.vt_accountid] = dict(
            currency  = acc.gateway_name,
            balance   = acc.balance,
            available = acc.available,
            frozen    = acc.frozen,
            pnl       = acc.balance - acc.available - acc.frozen,
        )
        self._emit_account()

    @Slot(object)
    def _on_contract(self, contract: ContractData) -> None:
        self._contract_cache[contract.vt_symbol] = contract

    @Slot(object)
    def _on_depth(self, depth: FutuDepthData) -> None:
        """Level-2 order book from FutuGateway → reformatted depth rows."""
        code = _vt_to_display(depth.symbol, depth.exchange)
        if code != self._cur:
            return  # Only render depth for the currently selected symbol
        max_bvol = max((b[1] for b in depth.bids), default=1) or 1
        max_avol = max((a[1] for a in depth.asks), default=1) or 1
        rows = []
        n = min(len(depth.bids), len(depth.asks), 5)
        s = self._stocks.get(code, {})
        sym = s.get("sym", "")
        for i in range(n):
            bv, bp, _bo = (depth.bids[i] + (1,))[:3]
            av, ap, _ao = (depth.asks[i] + (1,))[:3]
            rows.append((
                int(bv), f"{sym}{bp}", f"{sym}{ap}", int(av),
                bv / max_bvol, av / max_avol,
            ))
        is_up = s.get("pct", 0) >= 0
        self._put(EVENT_DATA_DEPTH, dict(
            rows  = rows,
            mid   = f"{sym}{s.get('px', 0)}",
            is_up = is_up,
        ))

    @Slot(object)
    def _on_gw_status(self, status: dict) -> None:
        """Gateway connect / disconnect notification."""
        gw        = status.get("gateway", "")
        connected = status.get("connected", False)
        msg       = status.get("msg", "")
        if connected:
            self._connected_gws.add(gw)
            self._demo_timer.stop()
        else:
            self._connected_gws.discard(gw)
            if not self._connected_gws:
                self._demo_timer.start()
        for src in SOURCES.get("datasrc", []):
            if src.get("gw") == gw:
                src["enabled"] = connected
                src["meta"] = src["meta"].split("·")[0] + f"· {'已连接' if connected else '未连接'}"
        for src in SOURCES.get("account", []):
            if gw in src.get("name", ""):
                src["enabled"] = connected
                src["meta"] = src["meta"].split("·")[0] + f"· {'已连接' if connected else '未连接'}"
        self._put(EVENT_DATA_GW_STATUS, status)
        toast_msg = f"{'✓ 已连接' if connected else '✗ 已断开'}: {gw}  {msg}"
        self._put(EVENT_DATA_TOAST, dict(msg=toast_msg, ms=2000))

    # ═══════════════════════════════════════════════════════════════════════════
    # STRATEGY & RISK EVENT HANDLERS
    # ═══════════════════════════════════════════════════════════════════════════

    @Slot(object)
    def _on_strat_status(self, payload: dict) -> None:
        """Strategy started / stopped / error."""
        name   = payload.get("strategy", "")
        status = payload.get("status",   "")
        self._put(EVENT_DATA_TOAST, dict(
            msg=f"策略 [{name}]: {status}", ms=2000
        ))

    @Slot(object)
    def _on_strat_signal(self, payload: dict) -> None:
        """KDJ/RSI scalp signal fired — forward as toast."""
        sig   = payload.get("signal", "")
        code  = payload.get("code",   "")
        k, d, j = payload.get("k",0), payload.get("d",0), payload.get("j",0)
        rsi   = payload.get("rsi", 0)
        price = payload.get("price", 0)
        dir_icon = "🟢" if "LONG" in sig else "🔴"
        msg = (f"{dir_icon} 信号: {sig}  {code} @ {price}  "
               f"K={k:.1f} D={d:.1f} J={j:.1f} RSI={rsi:.1f}")
        self._put(EVENT_DATA_TOAST, dict(msg=msg, ms=3000))

    @Slot(object)
    def _on_strat_delta(self, payload: dict) -> None:
        """Warrant delta update — forward as toast when delta rebalances."""
        delta = payload.get("delta", 0)
        hedge = payload.get("hedge_qty", 0)
        code  = payload.get("warrant_code", "")
        msg   = f"⚖️ 权证对冲: {code}  Δ={delta:.3f}  对冲={hedge}股"
        self._put(EVENT_DATA_TOAST, dict(msg=msg, ms=2200))

    @Slot(object)
    def _on_strat_grid(self, payload: dict) -> None:
        """ETF grid level hit notification."""
        lv  = payload.get("level", 0)
        dr  = payload.get("direction", "")
        px  = payload.get("price", 0)
        sym = payload.get("symbol", "")
        icon = "📈" if dr == "open" else "📉"
        msg = f"{icon} 网格 L{lv} {dr}: {sym} @ {px}"
        self._put(EVENT_DATA_TOAST, dict(msg=msg, ms=2500))

    @Slot(object)
    def _on_liquidation(self, payload: dict) -> None:
        """OKX liquidation risk warning."""
        ratio = payload.get("marginRatio", 0)
        level = payload.get("risk_level", "warn")
        icon  = "🚨" if level == "critical" else "⚠️"
        msg   = f"{icon} OKX保证金警告: 保证金率={ratio:.1%}  风险={level}"
        self._put(EVENT_DATA_TOAST, dict(msg=msg, ms=5000))

    # ═══════════════════════════════════════════════════════════════════════════
    # UI EVENT HANDLERS  (Qt main thread via internal Signals)
    # ═══════════════════════════════════════════════════════════════════════════

    @Slot(object)
    def _on_ui_select(self, code: str) -> None:
        # If not in stocks and connected, create placeholder for live data
        if code not in self._stocks:
            if self._connected_gws:
                self._stocks[code] = dict(
                    name=code, px=0, chg=0, pct=0, o=0, h=0, l=0, pc=0,
                    vol="--", amt="--", mc="--", pe="--", h52="--",
                    sym="HK$" if "HK" in code else "$", tp="live"
                )
            else:
                self._put(EVENT_DATA_TOAST, dict(msg=f"未知代码: {code}", ms=1500))
                return
        self._cur = code
        self._emit_snapshot(code)
        self._emit_chart(code)
        self._emit_depth_demo(code)
        self._emit_wl()
        # Request live subscription from any connected gateway
        vt = display_code_to_vt(code)
        self._put(EVENT_UI_SUBSCRIBE, vt)

    @Slot(object)
    def _on_ui_wl_tab(self, tab: str) -> None:
        self._wl_tab = tab
        self._emit_wl()

    @Slot(object)
    def _on_ui_refresh(self, _) -> None:
        if not self._connected_gws:
            # Demo mode: jitter all prices
            for s in self._stocks.values():
                d = s["px"] * (random.random() - 0.5) * 0.003
                s["px"]  = round(s["px"] + d, 0 if s["tp"] == "crypto" else 2)
                s["chg"] = round(s["px"] - s["pc"], 2)
                s["pct"] = round((s["px"] - s["pc"]) / max(s["pc"], 0.001) * 100, 2)
        self._emit_wl()
        self._emit_snapshot(self._cur)
        self._put(EVENT_DATA_TOAST, dict(msg="Watchlist 已刷新", ms=1400))

    @Slot(object)
    def _on_ui_news(self, tab: str) -> None:
        self._news_tab = tab
        self._emit_news(tab)

    @Slot(object)
    def _on_ui_submit(self, payload: dict) -> None:
        """User confirmed an order.  Route to MainEngine or demo."""
        code       = payload["code"]
        side       = payload["side"]        # "buy" | "sell"
        px         = float(payload["px"])
        qty        = float(payload["qty"])
        order_type = payload.get("order_type", "限价")

        # Map UI order type → vnpy OrderType
        vn_order_type = {
            "限价": OrderType.LIMIT,
            "市价": OrderType.MARKET,
            "条件单": OrderType.STOP,
        }.get(order_type, OrderType.LIMIT)

        dir_cn = "买入" if side == "buy" else "卖出"
        s      = self._stocks.get(code, {})
        name   = s.get("name", code)
        sym    = s.get("sym", "")

        if self._connected_gws:
            # Send real order via MainEngine
            vt_symbol = display_code_to_vt(code)
            contract  = self._contract_cache.get(vt_symbol)
            exchange  = contract.exchange if contract else Exchange.SEHK
            req = OrderRequest(
                symbol    = code.split(".")[0],
                exchange  = exchange,
                direction = Direction.LONG if side == "buy" else Direction.SHORT,
                type      = vn_order_type,
                volume    = qty,
                price     = px,
                offset    = Offset.NONE,
                reference = "ProTrader",
            )
            gw_name   = next(iter(self._connected_gws))
            vt_oid    = self._me.send_order(req, gw_name)
            if not vt_oid:
                self._put(EVENT_DATA_TOAST, dict(msg=f"✗ 下单失败: {code}", ms=2000))
                return
            # Optimistic local order row
            row = dict(
                t=datetime.now().strftime("%H:%M:%S"), code=code, name=name,
                dir=dir_cn, px=px, qty=qty, st="已报", vt_orderid=vt_oid,
            )
            self._order_cache[vt_oid] = row
        else:
            # Demo mode: simulate order acceptance
            row = dict(
                t=datetime.now().strftime("%H:%M:%S"), code=code, name=name,
                dir=dir_cn, px=px, qty=qty, st="已成交", vt_orderid="DEMO",
            )
            self._demo_orders.insert(0, row)

        self._emit_orders()
        msg = f"✓ 委托成功: {dir_cn} {code}  {qty}股 @ {sym}{px}"
        self._put(EVENT_DATA_ORDER_DONE, dict(order=row, message=msg, ms=2500))
        self._put(EVENT_DATA_TOAST,      dict(msg=msg,              ms=2500))

    @Slot(object)
    def _on_ui_cancel(self, vt_orderid: str) -> None:
        if self._connected_gws:
            row = self._order_cache.get(vt_orderid, {})
            if not row:
                return
            req = CancelRequest(
                orderid  = vt_orderid.split(".")[-1],
                symbol   = row.get("code", ""),
                exchange = Exchange.SEHK,
            )
            gw = next(iter(self._connected_gws))
            self._me.cancel_order(req, gw)
        else:
            # Demo: mark cancelled
            for o in self._demo_orders:
                if o.get("vt_orderid") == vt_orderid:
                    o["st"] = "已撤"
            self._emit_orders()

    @Slot(object)
    def _on_ui_source(self, payload: dict) -> None:
        grp = payload["grp"]; val = payload["val"]
        labels = {"datasrc": "数据源", "account": "账号", "news": "新闻源"}
        self._put(EVENT_DATA_TOAST, dict(msg=f"切换{labels.get(grp, grp)}: {val}", ms=1600))

    @Slot(object)
    def _on_ui_connect(self, payload: dict) -> None:
        """Settings page → connect a gateway."""
        gw_name = payload["gateway"]
        # Pick the right default setting per gateway type
        defaults = {
            "FUTU":  FUTU_DEFAULT_SETTING,
            "OKX":   OKX_DEFAULT_SETTING,
            "TQSDK": TQSDK_DEFAULT_SETTING,
        }
        setting = payload.get("setting") or defaults.get(gw_name, FUTU_DEFAULT_SETTING)
        self._me.connect(setting, gw_name)

    @Slot(object)
    def _on_ui_discon(self, gw_name: str) -> None:
        gw = self._me.get_gateway(gw_name)
        if gw:
            gw.close()

    @Slot(object)
    def _on_ui_subscribe(self, vt_symbol: str) -> None:
        """Subscribe to live quotes for the selected symbol via connected gateway."""
        if not self._connected_gws:
            return
        gw_name = next(iter(self._connected_gws))
        gw = self._me.get_gateway(gw_name)
        if not gw:
            return
        contract = self._contract_cache.get(vt_symbol)
        if contract:
            req = SubscribeRequest(symbol=contract.symbol, exchange=contract.exchange)
            gw.subscribe(req)
        else:
            symbol, exchange_str = vt_symbol.rsplit(".", 1) if "." in vt_symbol else (vt_symbol, "SEHK")
            from vnpy.trader.constant import Exchange
            try:
                exchange = Exchange(exchange_str)
            except ValueError:
                exchange = Exchange.SEHK
            req = SubscribeRequest(symbol=symbol, exchange=exchange)
            gw.subscribe(req)

    # ═══════════════════════════════════════════════════════════════════════════
    # DEMO TICKER  (Qt main thread, QTimer)
    # ═══════════════════════════════════════════════════════════════════════════

    def _demo_tick(self) -> None:
        """Jitter current symbol's demo price, emit DATA_TICK + DATA_SNAPSHOT."""
        s = self._stocks.get(self._cur)
        if not s:
            return
        d       = s["px"] * (random.random() - 0.5) * 0.002
        s["px"] = round(s["px"] + d, 0 if s["tp"] == "crypto" else 2)
        s["chg"]= round(s["px"] - s["pc"], 2)
        s["pct"]= round((s["px"] - s["pc"]) / max(s["pc"], 0.001) * 100, 2)
        self._put(EVENT_DATA_TICK, dict(
            code=self._cur, px=s["px"], chg=s["chg"], pct=s["pct"], sym=s["sym"]
        ))
        self._emit_snapshot(self._cur)

    # ═══════════════════════════════════════════════════════════════════════════
    # PRIVATE EMIT HELPERS  (all called from Qt main thread)
    # ═══════════════════════════════════════════════════════════════════════════

    def _emit_snapshot(self, code: str) -> None:
        s = self._stocks.get(code)
        if not s:
            return
        self._put(EVENT_DATA_SNAPSHOT, dict(
            code=code, name=s["name"],
            px=s["px"], chg=s["chg"], pct=s["pct"], sym=s["sym"],
            o=s["o"], h=s["h"], l=s["l"], pc=s["pc"],
            vol=s["vol"], amt=s["amt"], mc=s["mc"], pe=s["pe"], h52=s["h52"],
            live=bool(self._connected_gws),
        ))

    def _emit_wl(self) -> None:
        rows: List[dict] = []

        def _row(code: str) -> dict:
            s = self._stocks.get(code, {})
            return dict(type="stock", code=code, name=s.get("name",""),
                        px=s.get("px",0), pct=s.get("pct",0),
                        selected=(code == self._cur))

        tab = self._wl_tab
        if tab == "fav":
            rows = [_row(c) for c in _WL_FAV if c in self._stocks]
        elif tab == "strat":
            for grp, codes in _WL_STRAT:
                rows.append(dict(type="group", label=grp))
                rows += [_row(c) for c in codes if c in self._stocks]
        else:
            for grp, codes in _WL_SECTOR:
                rows.append(dict(type="group", label=grp))
                rows += [_row(c) for c in codes if c in self._stocks]
        self._put(EVENT_DATA_WL_ROWS, rows)

    def _emit_chart(self, code: str) -> None:
        s = self._stocks.get(code)
        if not s:
            return
        seed = ord(code[0]) * 17 + len(code) * 31
        self._put(EVENT_DATA_CHART, dict(
            code=code, is_up=(s["pct"] >= 0),
            seed=seed, sym=s["sym"], px=s["px"],
            bars=[],   # [] triggers random-seed demo mode in ChartWidget
        ))

    def _emit_depth_demo(self, code: str) -> None:
        """Generate synthetic depth when no real L2 data is available."""
        s = self._stocks.get(code)
        if not s:
            return
        mid = s["px"]
        sp  = 50 if s["tp"] == "crypto" else 0.05
        sym = s["sym"]
        rows = []
        for i in range(5, 0, -1):
            bv = random.randint(50, 230)
            av = random.randint(50, 230)
            bp = round(mid - sp * i, 0 if s["tp"] == "crypto" else 2)
            ap = round(mid + sp * i, 0 if s["tp"] == "crypto" else 2)
            rows.append((bv, f"{sym}{bp}", f"{sym}{ap}", av, bv/230, av/230))
        self._put(EVENT_DATA_DEPTH, dict(
            rows=rows, mid=f"{sym}{mid}", is_up=(s["pct"] >= 0)
        ))

    def _emit_news(self, tab: str) -> None:
        self._put(EVENT_DATA_NEWS, dict(tab=tab, items=_DEMO_NEWS.get(tab, [])))

    def _emit_positions(self) -> None:
        if self._position_cache:
            rows = []
            for row in self._position_cache.values():
                code = row["code"]
                s    = self._stocks.get(code, {"px": row["cost"], "sym": ""})
                px   = s.get("px", row["cost"])
                pnl  = (px - row["cost"]) * row["qty"]
                pct  = (px - row["cost"]) / max(row["cost"], 0.001) * 100
                rows.append(dict(**row, px=px, pnl=pnl, pct=pct))
        else:
            rows = []
            for p in self._demo_positions:
                s   = self._stocks.get(p["code"], {"px": p["cost"], "sym": ""})
                px  = s.get("px", p["cost"])
                pnl = (px - p["cost"]) * p["qty"]
                pct = (px - p["cost"]) / max(p["cost"], 0.001) * 100
                rows.append(dict(**p, px=px, sym=s.get("sym",""), pnl=pnl, pct=pct))
        self._put(EVENT_DATA_POSITIONS, rows)

    def _emit_orders(self) -> None:
        if self._order_cache:
            rows = sorted(self._order_cache.values(),
                          key=lambda r: r["t"], reverse=True)
        else:
            rows = list(self._demo_orders)
        self._put(EVENT_DATA_ORDERS, rows)

    def _emit_account(self) -> None:
        rows = list(self._account_cache.values())
        self._put(EVENT_DATA_ACCOUNT, rows)

    def _put(self, event_type: str, data) -> None:
        """Thread-safe: put a DATA_* event onto the EventEngine."""
        self._ee.put(Event(event_type, data))


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def _vt_to_display(symbol: str, exchange: Exchange) -> str:
    """Convert vnpy symbol+exchange back to the UI display code."""
    exc = exchange.value
    if exc == "HKEX":
        return f"{symbol}.HK"
    if exc == "CRYPTO":
        return symbol          # BTCUSDT, ETHUSDT, …
    return symbol              # TSLA, NVDA, AAPL, …


def _fmt_vol(vol: int) -> str:
    if vol >= 1_000_000_000:
        return f"{vol/1_000_000_000:.1f}B"
    if vol >= 1_000_000:
        return f"{vol/1_000_000:.1f}M"
    if vol >= 1_000:
        return f"{vol/1_000:.1f}K"
    return str(vol)


def _fmt_amt(amt: float) -> str:
    if amt >= 1_000_000_000:
        return f"{amt/1_000_000_000:.2f}B"
    if amt >= 1_000_000:
        return f"{amt/1_000_000:.2f}M"
    return f"{amt:.0f}"
