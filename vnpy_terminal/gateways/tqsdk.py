"""
trader_gateway_tqsdk.py
───────────────────────
VN.PY gateway for TianQin SDK (天勤量化, 期货/商品/A股期权).

Bridges TianQin's own async event loop into vnpy's thread-based
EventEngine.  TianQin runs in a dedicated thread; its updates are
forwarded to vnpy via a thread-safe queue.

Emits standard vnpy events PLUS TQSDK-specific events:
  • EVENT_TQSDK_DOMINANT  – dominant contract change (主力合约切换)
  • EVENT_TQSDK_QUOTE     – native TQ quote (open_interest, settlement, etc.)
  • EVENT_TQSDK_STATUS    – gateway connect / disconnect / error

Symbol conventions
──────────────────
  TQSDK symbol          → vnpy vt_symbol
  SHFE.rb2405           → rb2405.SHFE
  DCE.m2401             → m2401.DCE
  CZCE.MA401            → MA401.CZCE
  KQ.m@SHFE.rb          → rb_dominant.SHFE  (dominant contract)
  SSE.510300            → 510300.SSE         (ETF)
  SZSE.159915           → 159915.SZSE        (ETF)

Prerequisites
─────────────
  pip install tqsdk
  # TianQin account: https://www.tqsdk.com/
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from vnpy.event import Event, EventEngine
from vnpy.trader.constant import (
    Direction, Exchange, Interval, Offset, OrderType, Product, Status
)
from vnpy.trader.gateway import BaseGateway
from vnpy.trader.object import (
    AccountData, BarData, CancelRequest, ContractData,
    LogData, OrderData, OrderRequest, PositionData,
    SubscribeRequest, TickData, TradeData,
)

from vnpy_terminal.core.events import (
    EVENT_TQSDK_DOMINANT, EVENT_TQSDK_QUOTE, EVENT_TQSDK_STATUS,
    EVENT_TICK, EVENT_ORDER, EVENT_TRADE, EVENT_POSITION,
    EVENT_ACCOUNT, EVENT_CONTRACT, EVENT_LOG,
)

try:
    from tqsdk import TqApi, TqAuth, TqSim, TqAccount
    from tqsdk.objs import Quote, Order, Trade, Position, Account
    _TQSDK_AVAILABLE = True
except ImportError:
    _TQSDK_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════════
# TQSDK-SPECIFIC DATA OBJECTS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TqQuoteData:
    """Native TianQin quote — carries open_interest & settlement price."""
    symbol:          str
    exchange:        Exchange
    gateway_name:    str
    last_price:      float = 0.0
    open_price:      float = 0.0
    high_price:      float = 0.0
    low_price:       float = 0.0
    pre_close:       float = 0.0
    pre_settlement:  float = 0.0
    settlement:      float = 0.0
    open_interest:   int   = 0
    volume:          int   = 0
    amount:          float = 0.0
    upper_limit:     float = 0.0
    lower_limit:     float = 0.0
    datetime:        Optional[datetime] = None

    @property
    def vt_symbol(self) -> str:
        return f"{self.symbol}.{self.exchange.value}"


# ═══════════════════════════════════════════════════════════════════════════════
# SYMBOL / EXCHANGE MAPPING
# ═══════════════════════════════════════════════════════════════════════════════

_EXCHANGE_MAP: Dict[str, Exchange] = {
    "SHFE":  Exchange.SHFE,
    "DCE":   Exchange.DCE,
    "CZCE":  Exchange.CZCE,
    "CFFEX": Exchange.CFFEX,
    "INE":   Exchange.INE,
    "GFEX":  Exchange.GFEX if hasattr(Exchange, "GFEX") else Exchange.SHFE,
    "SSE":   Exchange.SSE,
    "SZSE":  Exchange.SZSE,
}

def tq_to_vt(tq_symbol: str) -> tuple[str, Exchange]:
    """
    Convert TianQin symbol → (symbol, exchange).
    "SHFE.rb2405" → ("rb2405", Exchange.SHFE)
    "KQ.m@SHFE.rb" → ("rb_dominant", Exchange.SHFE)
    """
    if tq_symbol.startswith("KQ.m@"):
        # Dominant contract: KQ.m@SHFE.rb
        rest = tq_symbol[5:]         # "SHFE.rb"
        exc_str, sym = rest.split(".", 1)
        exc = _EXCHANGE_MAP.get(exc_str.upper(), Exchange.SHFE)
        return f"{sym}_dominant", exc
    if "." not in tq_symbol:
        return tq_symbol, Exchange.SHFE
    exc_str, sym = tq_symbol.split(".", 1)
    exc = _EXCHANGE_MAP.get(exc_str.upper(), Exchange.SHFE)
    return sym, exc

def vt_to_tq(vt_symbol: str) -> str:
    """
    Convert vt_symbol → TianQin symbol.
    "rb2405.SHFE" → "SHFE.rb2405"
    "rb_dominant.SHFE" → "KQ.m@SHFE.rb"
    """
    if "." not in vt_symbol:
        return vt_symbol
    symbol, exc_str = vt_symbol.rsplit(".", 1)
    exc_str = exc_str.upper()
    if symbol.endswith("_dominant"):
        base = symbol[:-9]
        return f"KQ.m@{exc_str}.{base}"
    # ETF
    if exc_str in ("SSE", "SZSE"):
        return f"{exc_str}.{symbol}"
    return f"{exc_str}.{symbol}"

_STATUS_MAP: Dict[str, Status] = {
    "ALIVE":     Status.NOTTRADED,
    "PART_TRAD": Status.PARTTRADED,
    "ALL_TRAD":  Status.ALLTRADED,
    "FINISHED":  Status.ALLTRADED,
    "CANCELLED": Status.CANCELLED,
    "ERROR":     Status.REJECTED,
}
_DIR_MAP: Dict[str, Direction] = {
    "BUY":  Direction.LONG,
    "SELL": Direction.SHORT,
}
_OFFSET_MAP: Dict[str, Offset] = {
    "OPEN":          Offset.OPEN,
    "CLOSE":         Offset.CLOSE,
    "CLOSETODAY":    Offset.CLOSETODAY,
    "CLOSEYESTERDAY":Offset.CLOSEYESTERDAY,
}

_INTERVAL_MAP: Dict[str, Interval] = {
    "1m":  Interval.MINUTE,
    "5m":  Interval.MINUTE,
    "15m": Interval.MINUTE,
    "1h":  Interval.HOUR,
    "1d":  Interval.DAILY,
}


# ═══════════════════════════════════════════════════════════════════════════════
# TQSDK GATEWAY
# ═══════════════════════════════════════════════════════════════════════════════

class TqsdkGateway(BaseGateway):
    """
    TianQin SDK gateway for Chinese futures, commodities, and A-share ETFs.

    TianQin uses its own async event loop; we run it in a daemon thread
    and forward all updates to vnpy's EventEngine via a thread-safe queue.
    """

    default_name: str = "TQSDK"
    default_setting: Dict[str, Any] = {
        "username": "",        # TianQin account username
        "password": "",        # TianQin account password
        "broker_id": "",       # CTP Broker ID (e.g. "9999" for SimNow)
        "td_address": "tcp://180.168.146.187:10101",   # CTP trade address
        "md_address": "tcp://180.168.146.187:10110",   # CTP market address
        "simulate":  True,     # True = TqSim (内置模拟)
        "auth_code": "",       # AppID+AuthCode for CTP production
        "app_id":    "",
    }
    exchanges: List[Exchange] = [
        Exchange.SHFE, Exchange.DCE, Exchange.CZCE,
        Exchange.CFFEX, Exchange.INE, Exchange.SSE, Exchange.SZSE,
    ]

    def __init__(self, event_engine: EventEngine, gateway_name: str = "TQSDK"):
        super().__init__(event_engine, gateway_name)
        self._api:        Optional[Any]   = None   # TqApi instance
        self._thread:     Optional[threading.Thread] = None
        self._q:          queue.Queue     = queue.Queue()
        self._running:    bool            = False
        self._subscribed: set             = set()
        self._quotes:     Dict[str, Any]  = {}    # tq_symbol → Quote proxy
        self._order_refs: Dict[str, str]  = {}    # order_id → vt_orderid
        self._simulate:   bool            = True
        self._lock = threading.Lock()

        # Start a dispatcher that forwards queue items to EventEngine
        threading.Thread(target=self._dispatch_loop,
                         daemon=True, name="TqDispatch").start()

    # ── BaseGateway interface ─────────────────────────────────────────────────

    def connect(self, setting: dict) -> None:
        if not _TQSDK_AVAILABLE:
            self.write_log(
                "tqsdk 未安装。请运行: pip install tqsdk\n"
                "然后重新启动应用。"
            )
            return

        self._simulate = bool(setting.get("simulate", True))
        username = setting.get("username", "")
        password = setting.get("password", "")

        self._running = True
        self._thread = threading.Thread(
            target=self._tqsdk_loop,
            args=(setting,),
            daemon=True,
            name="TqsdkLoop",
        )
        self._thread.start()
        self.write_log(f"TQSDK 网关启动  simulate={self._simulate}")

    def close(self) -> None:
        self._running = False
        if self._api:
            try: self._api.close()
            except: pass
            self._api = None
        self._emit_status(False, "已断开")
        self.write_log("TQSDK 网关已关闭")

    def subscribe(self, req: SubscribeRequest) -> None:
        tq_sym = vt_to_tq(req.vt_symbol)
        if tq_sym in self._subscribed:
            return
        self._subscribed.add(tq_sym)
        # If API is running, subscribe immediately; otherwise queued for connect
        if self._api:
            try:
                quote = self._api.get_quote(tq_sym)
                self._quotes[tq_sym] = quote
                self._api.register_update_notify(
                    quote,
                    lambda: self._q.put(("quote", tq_sym, quote))
                )
            except Exception as e:
                self.write_log(f"订阅失败 {tq_sym}: {e}")

    def send_order(self, req: OrderRequest) -> str:
        if not self._api:
            self.write_log("API 未就绪，无法下单")
            return ""
        tq_sym = vt_to_tq(req.vt_symbol)
        direction = "BUY" if req.direction == Direction.LONG else "SELL"
        offset_map = {
            Offset.OPEN:         "OPEN",
            Offset.CLOSE:        "CLOSE",
            Offset.CLOSETODAY:   "CLOSETODAY",
            Offset.CLOSEYESTERDAY:"CLOSEYESTERDAY",
        }
        offset = offset_map.get(req.offset, "OPEN")
        try:
            order = self._api.insert_order(
                symbol    = tq_sym,
                direction = direction,
                offset    = offset,
                volume    = int(req.volume),
                limit_price = req.price if req.type == OrderType.LIMIT else None,
            )
            vt_oid = f"{self.gateway_name}.{order.order_id}"
            with self._lock:
                self._order_refs[order.order_id] = vt_oid
            # Register update callback
            self._api.register_update_notify(
                order,
                lambda o=order: self._q.put(("order", o))
            )
            return vt_oid
        except Exception as e:
            self.write_log(f"下单失败: {e}")
            return ""

    def cancel_order(self, req: CancelRequest) -> None:
        if not self._api:
            return
        try:
            self._api.cancel_order(req.orderid)
        except Exception as e:
            self.write_log(f"撤单失败: {e}")

    def query_account(self) -> None:
        if not self._api:
            return
        try:
            acc = self._api.get_account()
            self._q.put(("account", acc))
        except Exception as e:
            self.write_log(f"账号查询失败: {e}")

    def query_position(self) -> None:
        if not self._api:
            return
        try:
            pos_dict = self._api.get_position()
            for sym, pos in pos_dict.items():
                self._q.put(("position", sym, pos))
        except Exception as e:
            self.write_log(f"持仓查询失败: {e}")

    # ── TQSDK event loop (daemon thread) ──────────────────────────────────────

    def _tqsdk_loop(self, setting: dict) -> None:
        """Runs TianQin event loop.  Everything is blocking in this thread."""
        try:
            if self._simulate:
                auth = TqAuth(setting.get("username",""), setting.get("password","")) \
                       if setting.get("username") else None
                if auth:
                    api = TqApi(TqSim(), auth=auth)
                else:
                    api = TqApi(TqSim())
            else:
                account = TqAccount(
                    setting.get("broker_id", ""),
                    setting.get("username",  ""),
                    setting.get("password",  ""),
                )
                api = TqApi(account, auth=TqAuth(
                    setting.get("username",""), setting.get("password","")
                ))

            self._api = api
            self._emit_status(True, f"{'模拟' if self._simulate else '实盘'} 已连接")

            # Subscribe to any pending symbols
            for tq_sym in list(self._subscribed):
                try:
                    quote = api.get_quote(tq_sym)
                    self._quotes[tq_sym] = quote
                    api.register_update_notify(
                        quote,
                        lambda s=tq_sym, q=quote: self._q.put(("quote", s, q))
                    )
                except Exception as e:
                    self.write_log(f"订阅 {tq_sym} 失败: {e}")

            # Register account & position
            try:
                acc = api.get_account()
                api.register_update_notify(acc, lambda a=acc: self._q.put(("account", a)))
                pos = api.get_position()
                api.register_update_notify(pos, lambda p=pos: self._q.put(("position_all", p)))
            except: pass

            # Main TianQin loop
            while self._running:
                api.wait_update()

        except Exception as e:
            self.write_log(f"TQSDK 错误: {e}")
            self._emit_status(False, str(e))
        finally:
            if self._api:
                try: self._api.close()
                except: pass
            self._api = None

    # ── Dispatch loop (re-uses same daemon thread context) ────────────────────

    def _dispatch_loop(self) -> None:
        """Forward items from queue → EventEngine callbacks."""
        while True:
            try:
                item = self._q.get(timeout=1)
            except queue.Empty:
                continue
            try:
                kind = item[0]
                if kind == "quote":
                    _, tq_sym, quote = item
                    self._process_quote(tq_sym, quote)
                elif kind == "order":
                    self._process_order(item[1])
                elif kind == "account":
                    self._process_account(item[1])
                elif kind == "position":
                    _, tq_sym, pos = item
                    self._process_position(tq_sym, pos)
                elif kind == "position_all":
                    for sym, pos in (item[1] or {}).items():
                        self._process_position(sym, pos)
                elif kind == "dominant":
                    self._process_dominant(item[1])
            except Exception as e:
                self.write_log(f"Dispatch 错误: {e}")

    # ── Data processors ───────────────────────────────────────────────────────

    def _process_quote(self, tq_sym: str, quote) -> None:
        symbol, exchange = tq_to_vt(tq_sym)
        now = datetime.now()

        # Emit TQ-specific quote (with open_interest & settlement)
        tq_q = TqQuoteData(
            symbol         = symbol,
            exchange       = exchange,
            gateway_name   = self.gateway_name,
            last_price     = float(getattr(quote, "last_price",     0) or 0),
            open_price     = float(getattr(quote, "open",           0) or 0),
            high_price     = float(getattr(quote, "highest",        0) or 0),
            low_price      = float(getattr(quote, "lowest",         0) or 0),
            pre_close      = float(getattr(quote, "pre_close_price",0) or 0),
            pre_settlement = float(getattr(quote, "pre_settlement_price",0) or 0),
            settlement     = float(getattr(quote, "settlement_price",0) or 0),
            open_interest  = int(getattr(quote,  "open_interest",   0) or 0),
            volume         = int(getattr(quote,  "volume",          0) or 0),
            amount         = float(getattr(quote, "amount",         0) or 0),
            upper_limit    = float(getattr(quote, "upper_limit",    0) or 0),
            lower_limit    = float(getattr(quote, "lower_limit",    0) or 0),
            datetime       = now,
        )
        self.on_event(EVENT_TQSDK_QUOTE + tq_q.vt_symbol, tq_q)

        # Also emit standard TickData for strategies and DataProvider
        tick = TickData(
            symbol       = symbol,
            exchange     = exchange,
            gateway_name = self.gateway_name,
            datetime     = now,
            last_price   = tq_q.last_price,
            open_price   = tq_q.open_price,
            high_price   = tq_q.high_price,
            low_price    = tq_q.low_price,
            pre_close    = tq_q.pre_close,
            volume       = tq_q.volume,
            turnover     = tq_q.amount,
            bid_price_1  = float(getattr(quote, "bid_price1", 0) or 0),
            ask_price_1  = float(getattr(quote, "ask_price1", 0) or 0),
            bid_volume_1 = int(getattr(quote,   "bid_volume1",0) or 0),
            ask_volume_1 = int(getattr(quote,   "ask_volume1",0) or 0),
        )
        self.on_event(EVENT_TICK, tick)

    def _process_order(self, order) -> None:
        if order is None:
            return
        tq_sym = getattr(order, "instrument_id", "") or ""
        if not tq_sym and hasattr(order, "symbol"):
            tq_sym = order.symbol
        symbol, exchange = tq_to_vt(tq_sym) if tq_sym else ("", Exchange.SHFE)
        status = _STATUS_MAP.get(
            str(getattr(order, "status", "ALIVE")).upper(), Status.NOTTRADED
        )
        direction = _DIR_MAP.get(
            str(getattr(order, "direction", "BUY")).upper(), Direction.LONG
        )
        offset = _OFFSET_MAP.get(
            str(getattr(order, "offset", "OPEN")).upper(), Offset.OPEN
        )
        o = OrderData(
            symbol       = symbol,
            exchange     = exchange,
            orderid      = str(getattr(order, "order_id", "")),
            gateway_name = self.gateway_name,
            direction    = direction,
            offset       = offset,
            type         = OrderType.LIMIT,
            price        = float(getattr(order, "limit_price",      0) or 0),
            volume       = float(getattr(order, "volume_orign",      0) or 0),
            traded       = float(getattr(order, "volume_left",       0) or 0),
            status       = status,
            datetime     = datetime.now(),
        )
        self.on_event(EVENT_ORDER, o)

    def _process_account(self, acc) -> None:
        if acc is None:
            return
        a = AccountData(
            accountid    = f"{self.gateway_name}",
            gateway_name = self.gateway_name,
            balance      = float(getattr(acc, "balance",        0) or 0),
            frozen       = float(getattr(acc, "frozen_margin",  0) or 0),
        )
        self.on_event(EVENT_ACCOUNT, a)

    def _process_position(self, tq_sym: str, pos) -> None:
        if pos is None:
            return
        symbol, exchange = tq_to_vt(tq_sym)
        # Long position
        long_vol = int(getattr(pos, "pos_long",       0) or 0)
        if long_vol:
            p = PositionData(
                symbol       = symbol,
                exchange     = exchange,
                direction    = Direction.LONG,
                volume       = long_vol,
                frozen       = int(getattr(pos, "pos_long_frozen", 0) or 0),
                price        = float(getattr(pos, "open_price_long", 0) or 0),
                pnl          = float(getattr(pos, "float_profit_long", 0) or 0),
                gateway_name = self.gateway_name,
                yd_volume    = int(getattr(pos, "pos_long_his", 0) or 0),
            )
            self.on_event(EVENT_POSITION, p)
        # Short position
        short_vol = int(getattr(pos, "pos_short", 0) or 0)
        if short_vol:
            p = PositionData(
                symbol       = symbol,
                exchange     = exchange,
                direction    = Direction.SHORT,
                volume       = short_vol,
                frozen       = int(getattr(pos, "pos_short_frozen", 0) or 0),
                price        = float(getattr(pos, "open_price_short", 0) or 0),
                pnl          = float(getattr(pos, "float_profit_short", 0) or 0),
                gateway_name = self.gateway_name,
                yd_volume    = int(getattr(pos, "pos_short_his", 0) or 0),
            )
            self.on_event(EVENT_POSITION, p)

    def _process_dominant(self, data: dict) -> None:
        self.on_event(EVENT_TQSDK_DOMINANT + data.get("underlying",""), data)

    # ── Utility ───────────────────────────────────────────────────────────────

    def _emit_status(self, connected: bool, msg: str) -> None:
        self.on_event(EVENT_TQSDK_STATUS, {
            "gateway":   self.gateway_name,
            "connected": connected,
            "msg":       msg,
        })

    def write_log(self, msg: str) -> None:
        log = LogData(msg=msg, gateway_name=self.gateway_name)
        self.on_event(EVENT_LOG, log)

    # ── Historical bar query (for strategy initialization) ────────────────────

    def query_history(self, req) -> List[BarData]:
        """Query historical K-line bars from TianQin."""
        if not self._api:
            return []
        tq_sym   = vt_to_tq(req.vt_symbol)
        interval = req.interval
        duration_map = {
            Interval.MINUTE: 60,
            Interval.HOUR:   3600,
            Interval.DAILY:  86400,
        }
        dur = duration_map.get(interval, 60)
        try:
            klines = self._api.get_kline_serial(
                tq_sym, duration_seconds=dur, data_length=500
            )
            bars = []
            for i in range(len(klines)):
                row = klines.iloc[i]
                bar = BarData(
                    symbol       = req.symbol,
                    exchange     = req.exchange,
                    gateway_name = self.gateway_name,
                    datetime     = datetime.fromtimestamp(row["datetime"] / 1e9),
                    interval     = interval,
                    open_price   = float(row.get("open",  0)),
                    high_price   = float(row.get("high",  0)),
                    low_price    = float(row.get("low",   0)),
                    close_price  = float(row.get("close", 0)),
                    volume       = float(row.get("volume",0)),
                    turnover     = float(row.get("amount",0)),
                )
                bars.append(bar)
            return bars
        except Exception as e:
            self.write_log(f"历史K线查询失败: {e}")
            return []
