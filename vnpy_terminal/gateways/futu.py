"""
trader_gateway_futu.py
──────────────────────
VN.PY gateway for Futu OpenD (富途牛牛 OpenAPI).

Implements BaseGateway in full and additionally emits the Futu-specific
events defined in trader_events.py that have no equivalent in vnpy's
standard object model:

  • EVENT_FUTU_DEPTH        – Level-2 10-bid × 10-ask order book
  • EVENT_FUTU_OPTION_CHAIN – Snapshot options chain for one underlying
  • EVENT_FUTU_WARRANT      – Single warrant quote push
  • EVENT_FUTU_CAPITAL_FLOW – 资金流向 bar
  • EVENT_FUTU_RT_DATA      – 分时 tick-by-tick
  • EVENT_FUTU_KLINE        – Intraday K-line pushed by OpenD
  • EVENT_FUTU_STATUS       – Gateway connect / disconnect status

Prerequisites
─────────────
  pip install futu-api
  # Also requires OpenD daemon running locally:
  # https://openapi.futunn.com/futu-api-doc/

Symbol conventions
──────────────────
  Futu code  →  vnpy vt_symbol
  HK.00700   →  00700.HKEX
  US.TSLA    →  TSLA.NASDAQ
  US.NVDA    →  NVDA.NASDAQ
  CC.BTCUSDT →  BTCUSDT.CRYPTO
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from vnpy.event import EventEngine, Event
from vnpy.trader.event import EVENT_TICK
from vnpy.trader.constant import (
    Direction, Exchange, Offset, OrderType, Product, Status
)
from vnpy.trader.gateway import BaseGateway
from vnpy.trader.object import (
    AccountData, BarData, CancelRequest, ContractData,
    LogData, OrderData, OrderRequest, PositionData,
    SubscribeRequest, TickData, TradeData
)

from vnpy_terminal.core.events import (
    EVENT_LOG,
    EVENT_FUTU_DEPTH, EVENT_FUTU_OPTION_CHAIN, EVENT_FUTU_WARRANT,
    EVENT_FUTU_CAPITAL_FLOW, EVENT_FUTU_RT_DATA, EVENT_FUTU_KLINE,
    EVENT_FUTU_STATUS,
)

# Optional import – gateway degrades gracefully if futu-api is absent
try:
    import futu
    from futu import (
        OpenQuoteContext, OpenHKTradeContext, OpenUSTradeContext,
        RET_OK, SubType, AuType, KLType, TrdEnv, TrdSide, TrdMarket,
        OrderType as FutuOrderType,
        StockQuoteHandlerBase, OrderBookHandlerBase,
        TradeOrderHandlerBase, TradeDealHandlerBase,
        RTDataHandlerBase, CurKlineHandlerBase,
        TickerHandlerBase,
    )
    _FUTU_AVAILABLE = True
except ImportError:  # pragma: no cover
    _FUTU_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════════
# FUTU-SPECIFIC DATA OBJECTS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class FutuDepthData:
    """Level-2 order book for one symbol (10 levels)."""
    symbol:       str
    exchange:     Exchange
    gateway_name: str
    bids:         List[tuple] = field(default_factory=list)   # [(price, vol, orders), …]
    asks:         List[tuple] = field(default_factory=list)
    datetime:     Optional[datetime] = None

    @property
    def vt_symbol(self) -> str:
        return f"{self.symbol}.{self.exchange.value}"


@dataclass
class FutuOptionData:
    """One leg in an options chain snapshot."""
    symbol:       str
    exchange:     Exchange
    gateway_name: str
    strike:       float = 0.0
    opt_type:     str   = ""   # "C" | "P"
    expiry:       str   = ""
    last_price:   float = 0.0
    bid:          float = 0.0
    ask:          float = 0.0
    volume:       int   = 0
    open_interest:int   = 0
    iv:           float = 0.0
    delta:        float = 0.0
    gamma:        float = 0.0
    theta:        float = 0.0
    vega:         float = 0.0


@dataclass
class FutuOptionChainData:
    """Full snapshot of a chain for one underlying × expiry."""
    underlying:   str
    expiry:       str
    gateway_name: str
    options:      List[FutuOptionData] = field(default_factory=list)
    datetime:     Optional[datetime]   = None


@dataclass
class FutuWarrantData:
    """Single warrant quote."""
    symbol:       str
    exchange:     Exchange
    gateway_name: str
    name:         str   = ""
    wrt_type:     str   = ""   # "CALL"|"PUT"|"BULL"|"BEAR"
    last_price:   float = 0.0
    bid:          float = 0.0
    ask:          float = 0.0
    leverage:     float = 0.0
    expiry:       str   = ""
    implied_vol:  float = 0.0
    premium:      float = 0.0
    delta:        float = 0.0
    datetime:     Optional[datetime] = None


@dataclass
class FutuCapitalFlowData:
    """Capital-flow bar (资金流向)."""
    symbol:       str
    exchange:     Exchange
    gateway_name: str
    in_flow:      float = 0.0   # 主力流入
    out_flow:     float = 0.0   # 主力流出
    super_in:     float = 0.0   # 超大单流入
    super_out:    float = 0.0
    large_in:     float = 0.0
    large_out:    float = 0.0
    medium_in:    float = 0.0
    medium_out:   float = 0.0
    small_in:     float = 0.0
    small_out:    float = 0.0
    datetime:     Optional[datetime] = None


@dataclass
class FutuRtData:
    """One 分时 point."""
    symbol:       str
    exchange:     Exchange
    gateway_name: str
    price:        float = 0.0
    volume:       int   = 0
    turnover:     float = 0.0
    datetime:     Optional[datetime] = None


@dataclass
class FutuKlineData:
    """Intraday K-line pushed by OpenD subscription."""
    symbol:       str
    exchange:     Exchange
    gateway_name: str
    open:         float = 0.0
    high:         float = 0.0
    low:          float = 0.0
    close:        float = 0.0
    volume:       int   = 0
    turnover:     float = 0.0
    kl_type:      str   = "K_1M"
    datetime:     Optional[datetime] = None


# ═══════════════════════════════════════════════════════════════════════════════
# SYMBOL / EXCHANGE MAPPING UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

# Maps Futu market prefix → vnpy Exchange
_FUTU_EXCHANGE_MAP: Dict[str, Exchange] = {
    "HK":  Exchange.SEHK,
    "US":  Exchange.NASDAQ,
    "SH":  Exchange.SSE,
    "SZ":  Exchange.SZSE,
    "SG":  Exchange.SGX,
    "JP":  Exchange.TSE,
}

# NYSE-listed symbols (prefix rule won't distinguish; extend as needed)
_NYSE_SYMBOLS = {
    "BRK.A","BRK.B","BAC","JPM","WFC","GS","MS","C","T","VZ",
    "XOM","CVX","KO","PG","JNJ","WMT","DIS","GM","F","GE",
}

# Futu K-line type ↔ string used in UI
_KTYPE_MAP = {
    "1m":  "K_1M",  "5m":  "K_5M",  "15m": "K_15M",
    "30m": "K_30M", "1h":  "K_60M", "4h":  "K_240M",
    "1d":  "K_DAY", "1w":  "K_WEEK","1M":  "K_MON",
}
_KTYPE_REV = {v: k for k, v in _KTYPE_MAP.items()}


def futu_code_to_vt(futu_code: str) -> tuple[str, Exchange]:
    """Convert "HK.00700" → ("00700", Exchange.SEHK)."""
    parts = futu_code.split(".", 1)
    if len(parts) != 2:
        return futu_code, Exchange.SEHK
    prefix, symbol = parts
    exchange = _FUTU_EXCHANGE_MAP.get(prefix.upper(), Exchange.SEHK)
    if prefix.upper() == "US" and symbol in _NYSE_SYMBOLS:
        exchange = Exchange.NYSE
    return symbol, exchange


def vt_to_futu_code(vt_symbol: str) -> str:
    """Convert "00700.HKEX" → "HK.00700"."""
    if "." not in vt_symbol:
        return vt_symbol
    symbol, exc_str = vt_symbol.rsplit(".", 1)
    rev = {v: k for k, v in _FUTU_EXCHANGE_MAP.items()}
    prefix = rev.get(Exchange(exc_str), "HK")
    return f"{prefix}.{symbol}"


def display_code_to_vt(code: str) -> str:
    """
    Convert the UI display code ("00700.HK", "TSLA", "BTCUSDT") to
    vt_symbol ("00700.HKEX", "TSLA.NASDAQ", "BTCUSDT.CRYPTO").
    """
    if code.endswith(".HK"):
        return code.replace(".HK", ".HKEX")
    if code in {"BTCUSDT", "ETHUSDT", "BNBUSDT"}:
        return f"{code}.CRYPTO"
    return f"{code}.NASDAQ"   # default US stocks to NASDAQ


# ═══════════════════════════════════════════════════════════════════════════════
# QUOTE HANDLERS  (called from futu-api internal thread)
# ═══════════════════════════════════════════════════════════════════════════════

if _FUTU_AVAILABLE:

    class _QuoteHandler(StockQuoteHandlerBase):
        """Converts Futu real-time quote push → vnpy TickData → EVENT_TICK."""
        def __init__(self, gateway: "FutuGateway"):
            super().__init__()
            self._gw = gateway

        def on_recv_rsp(self, rsp_pb):
            ret, data = super().on_recv_rsp(rsp_pb)
            if ret != RET_OK or data is None:
                return ret, data
            for _, row in data.iterrows():
                symbol, exchange = futu_code_to_vt(row["code"])
                tick = TickData(
                    symbol         = symbol,
                    exchange       = exchange,
                    gateway_name   = self._gw.gateway_name,
                    datetime       = datetime.now(),
                    name           = row.get("name", symbol),
                    last_price     = float(row.get("last_price", 0)),
                    open_price     = float(row.get("open_price", 0)),
                    high_price     = float(row.get("high_price", 0)),
                    low_price      = float(row.get("low_price", 0)),
                    pre_close      = float(row.get("prev_close_price", 0)),
                    volume         = int(row.get("volume", 0)),
                    turnover       = float(row.get("turnover", 0)),
                    bid_price_1    = float(row.get("bid_price", 0)),
                    ask_price_1    = float(row.get("ask_price", 0)),
                    bid_volume_1   = int(row.get("bid_vol", 0)),
                    ask_volume_1   = int(row.get("ask_vol", 0)),
                )
                self._gw.on_tick(tick)
            return ret, data


    class _OrderBookHandler(OrderBookHandlerBase):
        """Converts Futu L2 order book push → FutuDepthData → EVENT_FUTU_DEPTH."""
        def __init__(self, gateway: "FutuGateway"):
            super().__init__()
            self._gw = gateway

        def on_recv_rsp(self, rsp_pb):
            ret, data = super().on_recv_rsp(rsp_pb)
            if ret != RET_OK or data is None:
                return ret, data
            # data is a dict: {"code": "HK.00700", "Bid": [...], "Ask": [...]}
            symbol, exchange = futu_code_to_vt(data.get("code", ""))
            bids = [(float(b[0]), int(b[1]), int(b[2]) if len(b) > 2 else 1)
                    for b in data.get("Bid", [])]
            asks = [(float(a[0]), int(a[1]), int(a[2]) if len(a) > 2 else 1)
                    for a in data.get("Ask", [])]
            depth = FutuDepthData(
                symbol       = symbol,
                exchange     = exchange,
                gateway_name = self._gw.gateway_name,
                bids         = bids[:10],
                asks         = asks[:10],
                datetime     = datetime.now(),
            )
            self._gw.on_depth(depth)
            return ret, data


    class _RTDataHandler(RTDataHandlerBase):
        """Converts 分时 data push → FutuRtData → EVENT_FUTU_RT_DATA."""
        def __init__(self, gateway: "FutuGateway"):
            super().__init__()
            self._gw = gateway

        def on_recv_rsp(self, rsp_pb):
            ret, data = super().on_recv_rsp(rsp_pb)
            if ret != RET_OK or data is None:
                return ret, data
            for _, row in data.iterrows():
                symbol, exchange = futu_code_to_vt(row["code"])
                rt = FutuRtData(
                    symbol       = symbol,
                    exchange     = exchange,
                    gateway_name = self._gw.gateway_name,
                    price        = float(row.get("cur_price", 0)),
                    volume       = int(row.get("last_vol", 0)),
                    turnover     = float(row.get("last_turnover", 0)),
                    datetime     = datetime.now(),
                )
                self._gw.on_rt_data(rt)
            return ret, data


    class _KlineHandler(CurKlineHandlerBase):
        """Converts pushed K-line bar → FutuKlineData → EVENT_FUTU_KLINE."""
        def __init__(self, gateway: "FutuGateway"):
            super().__init__()
            self._gw = gateway

        def on_recv_rsp(self, rsp_pb):
            ret, data = super().on_recv_rsp(rsp_pb)
            if ret != RET_OK or data is None:
                return ret, data
            for _, row in data.iterrows():
                symbol, exchange = futu_code_to_vt(row["code"])
                kline = FutuKlineData(
                    symbol       = symbol,
                    exchange     = exchange,
                    gateway_name = self._gw.gateway_name,
                    open         = float(row.get("open", 0)),
                    high         = float(row.get("high", 0)),
                    low          = float(row.get("low", 0)),
                    close        = float(row.get("close", 0)),
                    volume       = int(row.get("volume", 0)),
                    turnover     = float(row.get("turnover", 0)),
                    kl_type      = str(row.get("k_type", "K_1M")),
                    datetime     = datetime.now(),
                )
                self._gw.on_kline(kline)
            return ret, data


    class _TradeOrderHandler(TradeOrderHandlerBase):
        """Converts Futu order update → vnpy OrderData → EVENT_ORDER."""
        def __init__(self, gateway: "FutuGateway"):
            super().__init__()
            self._gw = gateway

        def on_recv_rsp(self, rsp_pb):
            ret, data = super().on_recv_rsp(rsp_pb)
            if ret != RET_OK or data is None:
                return ret, data
            for _, row in data.iterrows():
                self._gw._process_order_row(row)
            return ret, data


    class _TradeDealHandler(TradeDealHandlerBase):
        """Converts Futu deal (fill) → vnpy TradeData → EVENT_TRADE."""
        def __init__(self, gateway: "FutuGateway"):
            super().__init__()
            self._gw = gateway

        def on_recv_rsp(self, rsp_pb):
            ret, data = super().on_recv_rsp(rsp_pb)
            if ret != RET_OK or data is None:
                return ret, data
            for _, row in data.iterrows():
                self._gw._process_trade_row(row)
            return ret, data


# ═══════════════════════════════════════════════════════════════════════════════
# FUTU GATEWAY
# ═══════════════════════════════════════════════════════════════════════════════

_STATUS_MAP = {
    "NONE":              Status.SUBMITTING,
    "UNSUBMITTED":       Status.SUBMITTING,
    "WAITING_SUBMIT":    Status.SUBMITTING,
    "SUBMITTING":        Status.SUBMITTING,
    "SUBMITTED":         Status.NOTTRADED,
    "FILLED_PART":       Status.PARTTRADED,
    "FILLED_ALL":        Status.ALLTRADED,
    "CANCELLING_PART":   Status.CANCELLED,
    "CANCELLING_ALL":    Status.CANCELLED,
    "CANCELLED_PART":    Status.CANCELLED,
    "CANCELLED_ALL":     Status.CANCELLED,
    "FAILED":            Status.REJECTED,
    "DISABLED":          Status.CANCELLED,
    "DELETED":           Status.CANCELLED,
}

_SIDE_MAP = {
    "BUY":  Direction.LONG,
    "SELL": Direction.SHORT,
}


class FutuGateway(BaseGateway):
    """
    Futu OpenD gateway for VN.PY Pro Trader.

    Emits all standard vnpy events PLUS the Futu-specific events listed
    in trader_events.py.  Set gateway_name = "FUTU" in MainEngine.add_gateway().
    """

    default_name: str = "FUTU"
    default_setting: Dict[str, Any] = {
        "host":     "127.0.0.1",   # OpenD host
        "port":     11111,          # OpenD port
        "market":   "HK",           # primary market: HK | US | A
        "env":      "SIMULATE",     # SIMULATE | REAL
        "acc_id":   0,              # 0 = auto-detect first account
    }
    exchanges: List[Exchange] = [
        Exchange.SEHK, Exchange.NYSE, Exchange.NASDAQ,
        Exchange.SSE,  Exchange.SZSE, Exchange.LOCAL,
    ]

    def __init__(self, event_engine: EventEngine, gateway_name: str = "FUTU"):
        super().__init__(event_engine, gateway_name)
        self._quote_ctx  = None
        self._trade_ctx  = None
        self._host: str  = "127.0.0.1"
        self._port: int  = 11111
        self._market: str= "HK"
        self._env        = None      # TrdEnv.SIMULATE | TrdEnv.REAL
        self._acc_id: int= 0
        self._order_map: Dict[str, str] = {}  # vt_orderid → futu order_id
        self._subscribed: set = set()
        self._lock = threading.Lock()

    # ── BaseGateway interface ─────────────────────────────────────────────────

    def connect(self, setting: dict) -> None:
        """Connect to OpenD.  Called from the Qt main thread."""
        if not _FUTU_AVAILABLE:
            self.write_log(
                "futu-api not installed.  Run:  pip install futu-api\n"
                "Also start the OpenD daemon before connecting."
            )
            return

        self._host   = setting.get("host",   "127.0.0.1")
        self._port   = int(setting.get("port", 11111))
        self._market = setting.get("market", "HK").upper()
        env_str      = setting.get("env",    "SIMULATE").upper()
        self._env    = TrdEnv.REAL if env_str == "REAL" else TrdEnv.SIMULATE
        self._acc_id = int(setting.get("acc_id", 0))

        # Quote context
        try:
            self._quote_ctx = OpenQuoteContext(host=self._host, port=self._port)
            self._quote_ctx.set_handler(_QuoteHandler(self))
            self._quote_ctx.set_handler(_OrderBookHandler(self))
            self._quote_ctx.set_handler(_RTDataHandler(self))
            self._quote_ctx.set_handler(_KlineHandler(self))
            self.write_log(f"行情连接成功 [{self._host}:{self._port}]")
        except Exception as e:
            self.write_log(f"行情连接失败: {e}")
            self._emit_status(False, str(e))
            return

        # Trade context
        ctx_cls = OpenHKTradeContext if self._market == "HK" else OpenUSTradeContext
        try:
            self._trade_ctx = ctx_cls(
                host=self._host,
                port=self._port,
            )
            self._trade_ctx.set_handler(_TradeOrderHandler(self))
            self._trade_ctx.set_handler(_TradeDealHandler(self))
            self.write_log(f"交易连接成功  [{env_str} / {self._market}]")
        except Exception as e:
            self.write_log(f"交易连接失败: {e}")
            self._emit_status(False, str(e))
            return

        self._emit_status(True, "已连接")
        # Seed initial data
        self.query_account()
        self.query_position()
        self._query_open_orders()

    def close(self) -> None:
        if self._quote_ctx:
            self._quote_ctx.close()
            self._quote_ctx = None
        if self._trade_ctx:
            self._trade_ctx.close()
            self._trade_ctx = None
        self._emit_status(False, "已断开")
        self.write_log("Futu 网关已关闭")

    def subscribe(self, req: SubscribeRequest) -> None:
        """Subscribe to real-time Level-1 + Level-2 data for one symbol."""
        if not self._quote_ctx:
            self.write_log("尚未连接，无法订阅行情")
            return
        futu_code = vt_to_futu_code(req.vt_symbol)
        if futu_code in self._subscribed:
            return
        sub_types = [
            SubType.QUOTE,
            SubType.ORDER_BOOK,
            SubType.RT_DATA,
            SubType.TICKER,
        ]
        # Add intraday K-line subscription
        sub_types.append(SubType.K_1M)
        ret, data = self._quote_ctx.subscribe([futu_code], sub_types, subscribe_push=True)
        if ret == RET_OK:
            self._subscribed.add(futu_code)
            self.write_log(f"订阅成功: {futu_code}")
        else:
            self.write_log(f"订阅失败: {futu_code}  err={data}")

    def send_order(self, req: OrderRequest) -> str:
        """Place an order.  Returns vt_orderid or empty string on failure."""
        if not self._trade_ctx:
            self.write_log("交易上下文未就绪")
            return ""
        futu_code = vt_to_futu_code(req.vt_symbol)
        trd_side  = TrdSide.BUY if req.direction == Direction.LONG else TrdSide.SELL
        # Map vnpy OrderType → Futu OrderType
        f_order_type = FutuOrderType.NORMAL  # limit
        if req.type == OrderType.MARKET:
            f_order_type = FutuOrderType.MARKET
        elif req.type == OrderType.STOP:
            f_order_type = FutuOrderType.STOP

        ret, data = self._trade_ctx.place_order(
            price      = req.price,
            qty        = req.volume,
            code       = futu_code,
            trd_side   = trd_side,
            order_type = f_order_type,
            trd_env    = self._env,
        )
        if ret != RET_OK:
            self.write_log(f"下单失败: {data}")
            return ""
        futu_oid  = str(data["order_id"].values[0])
        vt_oid    = f"{self.gateway_name}.{futu_oid}"
        with self._lock:
            self._order_map[vt_oid] = futu_oid
        # Emit an immediate SUBMITTING order object
        order = OrderData(
            symbol       = req.symbol,
            exchange     = req.exchange,
            orderid      = futu_oid,
            gateway_name = self.gateway_name,
            type         = req.type,
            direction    = req.direction,
            offset       = req.offset,
            price        = req.price,
            volume       = req.volume,
            status       = Status.SUBMITTING,
            datetime     = datetime.now(),
        )
        self.on_order(order)
        return vt_oid

    def cancel_order(self, req: CancelRequest) -> None:
        if not self._trade_ctx:
            return
        with self._lock:
            futu_oid = self._order_map.get(req.vt_orderid, "")
        if not futu_oid:
            self.write_log(f"找不到委托: {req.vt_orderid}")
            return
        ret, data = self._trade_ctx.modify_order(
            modify_order_op="CANCEL",
            order_id=futu_oid,
            qty=0,
            price=0,
            trd_env=self._env,
        )
        if ret != RET_OK:
            self.write_log(f"撤单失败: {data}")

    def query_account(self) -> None:
        if not self._trade_ctx:
            return
        ret, data = self._trade_ctx.accinfo_query(trd_env=self._env)
        if ret != RET_OK:
            return
        for _, row in data.iterrows():
            acc = AccountData(
                accountid    = str(row.get("trd_env", "SIM")),
                gateway_name = self.gateway_name,
                balance      = float(row.get("total_assets", 0)),
                frozen       = float(row.get("frozen_cash", 0)),
            )
            self.on_account(acc)

    def query_position(self) -> None:
        if not self._trade_ctx:
            return
        ret, data = self._trade_ctx.position_list_query(trd_env=self._env)
        if ret != RET_OK:
            return
        for _, row in data.iterrows():
            symbol, exchange = futu_code_to_vt(row["code"])
            pos = PositionData(
                symbol       = symbol,
                exchange     = exchange,
                gateway_name = self.gateway_name,
                direction    = Direction.LONG,
                volume       = int(row.get("qty", 0)),
                frozen       = int(row.get("frozen_qty", 0)),
                price        = float(row.get("cost_price", 0)),
                pnl          = float(row.get("pl_ratio", 0)),
                yd_volume    = 0,
            )
            self.on_position(pos)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _query_open_orders(self) -> None:
        if not self._trade_ctx:
            return
        ret, data = self._trade_ctx.order_list_query(trd_env=self._env)
        if ret != RET_OK:
            return
        for _, row in data.iterrows():
            self._process_order_row(row)

    def _process_order_row(self, row) -> None:
        symbol, exchange = futu_code_to_vt(str(row.get("code", "")))
        status_str = str(row.get("order_status", "NONE")).upper()
        status = _STATUS_MAP.get(status_str, Status.SUBMITTING)
        side   = str(row.get("trd_side", "BUY")).upper()
        order  = OrderData(
            symbol       = symbol,
            exchange     = exchange,
            orderid      = str(row.get("order_id", "")),
            gateway_name = self.gateway_name,
            direction    = _SIDE_MAP.get(side, Direction.LONG),
            offset       = Offset.NONE,
            price        = float(row.get("price", 0)),
            volume       = float(row.get("qty", 0)),
            traded       = float(row.get("dealt_qty", 0)),
            status       = status,
            datetime     = datetime.now(),
        )
        self.on_order(order)

    def _process_trade_row(self, row) -> None:
        symbol, exchange = futu_code_to_vt(str(row.get("code", "")))
        side   = str(row.get("trd_side", "BUY")).upper()
        trade  = TradeData(
            symbol       = symbol,
            exchange     = exchange,
            orderid      = str(row.get("order_id", "")),
            tradeid      = str(row.get("deal_id",  "")),
            gateway_name = self.gateway_name,
            direction    = _SIDE_MAP.get(side, Direction.LONG),
            offset       = Offset.NONE,
            price        = float(row.get("price", 0)),
            volume       = float(row.get("qty", 0)),
            datetime     = datetime.now(),
        )
        self.on_trade(trade)

    # ── on_* wrappers: put custom Futu events onto the engine ─────────────────

    def on_tick(self, tick: TickData) -> None:
        self.on_event(EVENT_TICK, tick)

    def on_depth(self, depth: FutuDepthData) -> None:
        self.on_event(EVENT_FUTU_DEPTH + depth.vt_symbol, depth)

    def on_rt_data(self, rt: FutuRtData) -> None:
        vt = f"{rt.symbol}.{rt.exchange.value}"
        self.on_event(EVENT_FUTU_RT_DATA + vt, rt)

    def on_kline(self, kline: FutuKlineData) -> None:
        vt = f"{kline.symbol}.{kline.exchange.value}"
        self.on_event(EVENT_FUTU_KLINE + vt, kline)

    # ── Public helpers for querying options / warrants on demand ─────────────

    def query_option_chain(self, underlying_vt: str, expiry: str = "") -> None:
        """
        Query full options chain for *underlying_vt* and push
        EVENT_FUTU_OPTION_CHAIN onto the event engine.
        """
        if not self._quote_ctx or not _FUTU_AVAILABLE:
            return
        futu_code = vt_to_futu_code(underlying_vt)
        ret, data = self._quote_ctx.get_option_chain(
            code=futu_code,
            start=expiry or None,
            end=expiry or None,
            option_cond_type=futu.OptionCondType.ALL,
        )
        if ret != RET_OK:
            self.write_log(f"期权链查询失败: {data}")
            return
        symbol, exchange = futu_code_to_vt(futu_code)
        opts: List[FutuOptionData] = []
        for _, row in data.iterrows():
            opt_symbol, opt_exchange = futu_code_to_vt(str(row.get("code", "")))
            opt = FutuOptionData(
                symbol        = opt_symbol,
                exchange      = opt_exchange,
                gateway_name  = self.gateway_name,
                strike        = float(row.get("strike_price", 0)),
                opt_type      = "C" if "CALL" in str(row.get("option_type","")).upper() else "P",
                expiry        = str(row.get("strike_time", expiry)),
                last_price    = float(row.get("last_price", 0)),
                bid           = float(row.get("bid_price", 0)),
                ask           = float(row.get("ask_price", 0)),
                volume        = int(row.get("volume", 0)),
                open_interest = int(row.get("open_interest", 0)),
                iv            = float(row.get("implied_volatility", 0)),
                delta         = float(row.get("delta", 0)),
                gamma         = float(row.get("gamma", 0)),
                theta         = float(row.get("theta", 0)),
                vega          = float(row.get("vega",  0)),
            )
            opts.append(opt)
        chain = FutuOptionChainData(
            underlying   = underlying_vt,
            expiry       = expiry,
            gateway_name = self.gateway_name,
            options      = opts,
            datetime     = datetime.now(),
        )
        self.on_event(EVENT_FUTU_OPTION_CHAIN + underlying_vt, chain)

    def query_warrants(self, underlying_vt: str) -> None:
        """
        Query warrants for *underlying_vt* and push EVENT_FUTU_WARRANT
        for each one.
        """
        if not self._quote_ctx or not _FUTU_AVAILABLE:
            return
        futu_code = vt_to_futu_code(underlying_vt)
        ret, data = self._quote_ctx.get_warrant(
            stock_owner=futu_code,
            sort_field=futu.SortField.CODE,
            ascend=True,
        )
        if ret != RET_OK:
            self.write_log(f"权证查询失败: {data}")
            return
        for _, row in data.iterrows():
            wrt_symbol, wrt_exchange = futu_code_to_vt(str(row.get("code", "")))
            wrt = FutuWarrantData(
                symbol       = wrt_symbol,
                exchange     = wrt_exchange,
                gateway_name = self.gateway_name,
                name         = str(row.get("stock_name", "")),
                wrt_type     = str(row.get("type", "")),
                last_price   = float(row.get("last_price", 0)),
                bid          = float(row.get("bid_price", 0)),
                ask          = float(row.get("ask_price", 0)),
                leverage     = float(row.get("effective_leverage", 0)),
                expiry       = str(row.get("maturity_time", "")),
                implied_vol  = float(row.get("implied_volatility", 0)),
                premium      = float(row.get("premium", 0)),
                delta        = float(row.get("delta", 0)),
                datetime     = datetime.now(),
            )
            self.on_event(EVENT_FUTU_WARRANT + underlying_vt, wrt)

    # ── Utility ───────────────────────────────────────────────────────────────

    def _emit_status(self, connected: bool, msg: str) -> None:
        self.on_event(EVENT_FUTU_STATUS, {
            "gateway":   self.gateway_name,
            "connected": connected,
            "msg":       msg,
        })

    def write_log(self, msg: str) -> None:
        log = LogData(msg=msg, gateway_name=self.gateway_name)
        self.on_event(EVENT_LOG, log)

    # ── Market Snapshot Query ───────────────────────────────────────────────

    def get_market_snapshot(self, code_list: List[str]):
        """
        Query market snapshot for given codes.
        
        Args:
            code_list: List of futu codes (e.g. ['HK.00001'])
            
        Returns:
            DataFrame with snapshot data or None on failure
        """
        if not self._quote_ctx or not _FUTU_AVAILABLE:
            return None
            
        ret, data = self._quote_ctx.get_market_snapshot(code_list)
        if ret != RET_OK:
            self.write_log(f"行情快照查询失败: {data}")
            return None
        return data

