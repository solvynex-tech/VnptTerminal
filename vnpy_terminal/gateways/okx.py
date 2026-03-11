"""
trader_gateway_okx.py
─────────────────────
VN.PY gateway for OKX (欧易) cryptocurrency exchange.

Implements BaseGateway in full and additionally emits OKX-specific events
that have no equivalent in vnpy's standard object model:

  • EVENT_OKX_FUNDING     – perpetual funding rate (every 8 h)
  • EVENT_OKX_MARK_PRICE  – mark price vs last price (for liquidation calc)
  • EVENT_OKX_LIQUIDATION – account margin near liquidation threshold
  • EVENT_OKX_STATUS      – gateway connect / disconnect / error

Symbol conventions
──────────────────
  OKX instId        → vnpy vt_symbol
  BTC-USDT          → BTCUSDT.OKX         (spot)
  BTC-USDT-SWAP     → BTCUSDT_SWAP.OKX    (perp)
  BTC-USDT-231229   → BTCUSDT_231229.OKX  (dated future)
  BTC-USDT-231229-C-30000 → BTCUSDT_C30000_231229.OKX (option)

Prerequisites
─────────────
  pip install python-okx websocket-client
  # OKX API keys with read + trade permissions
"""

from __future__ import annotations

import hashlib
import hmac
import json
import queue
import threading
import time
from base64 import b64encode
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode
from urllib.request import urlopen, Request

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
    EVENT_OKX_FUNDING, EVENT_OKX_MARK_PRICE,
    EVENT_OKX_LIQUIDATION, EVENT_OKX_STATUS,
    EVENT_TICK, EVENT_ORDER, EVENT_TRADE, EVENT_POSITION,
    EVENT_ACCOUNT, EVENT_CONTRACT, EVENT_LOG,
)

try:
    import websocket
    _WS_AVAILABLE = True
except ImportError:
    _WS_AVAILABLE = False

try:
    import okx.Trade as OkxTrade
    import okx.Account as OkxAccount
    import okx.MarketData as OkxMarket
    import okx.PublicData as OkxPublic
    _OKX_SDK_AVAILABLE = True
except ImportError:
    _OKX_SDK_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════════
# OKX-SPECIFIC DATA OBJECTS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class OkxFundingData:
    """Perpetual swap funding rate."""
    inst_id:          str
    gateway_name:     str
    funding_rate:     float = 0.0     # current period rate  (e.g. 0.0001 = 0.01%)
    next_rate:        float = 0.0     # forecast for next period
    funding_time:     Optional[datetime] = None   # next settlement timestamp
    datetime:         Optional[datetime] = None

    @property
    def annual_rate(self) -> float:
        return self.funding_rate * 3 * 365   # 3 settlements/day


@dataclass
class OkxMarkData:
    """Mark price separate from last traded price."""
    inst_id:      str
    gateway_name: str
    mark_px:      float = 0.0
    index_px:     float = 0.0    # underlying index price
    datetime:     Optional[datetime] = None


# ═══════════════════════════════════════════════════════════════════════════════
# SYMBOL / EXCHANGE MAPPING
# ═══════════════════════════════════════════════════════════════════════════════

_EXCHANGE = Exchange.LOCAL

def inst_to_vt(inst_id: str) -> tuple[str, Exchange]:
    """
    Convert OKX instId → (symbol, exchange).
    BTC-USDT-SWAP → ("BTCUSDT_SWAP", OKX)
    BTC-USDT      → ("BTCUSDT",      OKX)
    """
    symbol = inst_id.replace("-", "")   # simple flatten
    return symbol, _EXCHANGE

def vt_to_inst(vt_symbol: str) -> str:
    """Best-effort reverse mapping (works for spot & SWAP)."""
    symbol = vt_symbol.split(".")[0]
    if symbol.endswith("SWAP"):
        base = symbol[:-4]
        return f"{base[:-4]}-{base[-4:]}-SWAP" if len(base) > 4 else symbol
    # spot: BTCUSDT → BTC-USDT
    if symbol.endswith("USDT"):
        return f"{symbol[:-4]}-USDT"
    if symbol.endswith("USDC"):
        return f"{symbol[:-4]}-USDC"
    return symbol

_DIRECTION_MAP: Dict[str, Direction] = {
    "buy":  Direction.LONG,
    "sell": Direction.SHORT,
}
_ORDER_TYPE_MAP: Dict[OrderType, str] = {
    OrderType.LIMIT:  "limit",
    OrderType.MARKET: "market",
    OrderType.STOP:   "oco",
}
_STATUS_MAP: Dict[str, Status] = {
    "live":          Status.NOTTRADED,
    "partially_filled": Status.PARTTRADED,
    "filled":        Status.ALLTRADED,
    "canceled":      Status.CANCELLED,
    "mmp_canceled":  Status.CANCELLED,
}


# ═══════════════════════════════════════════════════════════════════════════════
# REST CLIENT  (lightweight, no external dependency)
# ═══════════════════════════════════════════════════════════════════════════════

class _OkxRest:
    """Minimal OKX REST client (used as fallback when python-okx not installed)."""
    BASE = "https://www.okx.com"
    _DEMO_BASE = "https://www.okx.com"   # OKX demo uses same base with x-simulated-trading header

    def __init__(self, api_key: str, secret: str, passphrase: str, testnet: bool = False):
        self._key        = api_key
        self._secret     = secret.encode()
        self._passphrase = passphrase
        self._testnet    = testnet

    def _sign(self, ts: str, method: str, path: str, body: str = "") -> str:
        msg = f"{ts}{method.upper()}{path}{body}".encode()
        return b64encode(hmac.new(self._secret, msg, hashlib.sha256).digest()).decode()

    def _headers(self, method: str, path: str, body: str = "") -> dict:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        h = {
            "Content-Type": "application/json",
            "OK-ACCESS-KEY": self._key,
            "OK-ACCESS-SIGN": self._sign(ts, method, path, body),
            "OK-ACCESS-TIMESTAMP": ts,
            "OK-ACCESS-PASSPHRASE": self._passphrase,
        }
        if self._testnet:
            h["x-simulated-trading"] = "1"
        return h

    def get(self, path: str, params: dict = None) -> dict:
        qs   = ("?" + urlencode(params)) if params else ""
        url  = self.BASE + path + qs
        req  = Request(url, headers=self._headers("GET", path + qs))
        try:
            with urlopen(req, timeout=10) as resp:
                return json.loads(resp.read())
        except Exception as e:
            return {"code": "-1", "msg": str(e), "data": []}

    def post(self, path: str, body: dict) -> dict:
        raw  = json.dumps(body)
        url  = self.BASE + path
        req  = Request(url, data=raw.encode(), headers=self._headers("POST", path, raw))
        try:
            with urlopen(req, timeout=10) as resp:
                return json.loads(resp.read())
        except Exception as e:
            return {"code": "-1", "msg": str(e), "data": []}


# ═══════════════════════════════════════════════════════════════════════════════
# WEBSOCKET HANDLER
# ═══════════════════════════════════════════════════════════════════════════════

class _OkxWsHandler:
    """
    Manages a single authenticated WebSocket connection to OKX.
    Runs in its own thread; delivers messages via callback.
    """
    WS_PUBLIC  = "wss://ws.okx.com:8443/ws/v5/public"
    WS_PRIVATE = "wss://ws.okx.com:8443/ws/v5/private"
    WS_PUB_SIM = "wss://wspap.okx.com:8443/ws/v5/public?brokerId=9999"
    WS_PRV_SIM = "wss://wspap.okx.com:8443/ws/v5/private?brokerId=9999"

    def __init__(self, gateway: "OkxGateway", testnet: bool = False):
        self._gw      = gateway
        self._testnet = testnet
        self._ws_pub: Optional[Any]  = None
        self._ws_prv: Optional[Any]  = None
        self._pub_subs: List[dict]   = []
        self._prv_subs: List[dict]   = []
        self._running  = False

    def start(self) -> None:
        if not _WS_AVAILABLE:
            self._gw.write_log("websocket-client not installed; WS streams disabled")
            return
        self._running = True
        threading.Thread(target=self._run_public,  daemon=True, name="OkxWsPub").start()
        threading.Thread(target=self._run_private, daemon=True, name="OkxWsPrv").start()

    def stop(self) -> None:
        self._running = False
        if self._ws_pub:
            try: self._ws_pub.close()
            except: pass
        if self._ws_prv:
            try: self._ws_prv.close()
            except: pass

    def subscribe_public(self, channel: str, inst_id: str) -> None:
        arg = {"channel": channel, "instId": inst_id}
        self._pub_subs.append(arg)
        if self._ws_pub:
            self._ws_pub.send(json.dumps({"op": "subscribe", "args": [arg]}))

    def subscribe_private(self, channel: str, inst_type: str = "SPOT") -> None:
        arg = {"channel": channel, "instType": inst_type}
        self._prv_subs.append(arg)
        if self._ws_prv:
            self._ws_prv.send(json.dumps({"op": "subscribe", "args": [arg]}))

    # ── WebSocket runners ────────────────────────────────────────────────────

    def _run_public(self) -> None:
        url = self.WS_PUB_SIM if self._testnet else self.WS_PUBLIC
        while self._running:
            try:
                ws = websocket.WebSocketApp(
                    url,
                    on_message=self._on_public_msg,
                    on_error=lambda ws, e: self._gw.write_log(f"WS公共错误: {e}"),
                    on_close=lambda ws, c, m: None,
                    on_open=self._on_public_open,
                )
                self._ws_pub = ws
                ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as e:
                self._gw.write_log(f"WS公共重连: {e}")
            if self._running:
                time.sleep(3)

    def _run_private(self) -> None:
        url = self.WS_PRV_SIM if self._testnet else self.WS_PRIVATE
        while self._running:
            try:
                ws = websocket.WebSocketApp(
                    url,
                    on_message=self._on_private_msg,
                    on_error=lambda ws, e: self._gw.write_log(f"WS私有错误: {e}"),
                    on_close=lambda ws, c, m: None,
                    on_open=self._on_private_open,
                )
                self._ws_prv = ws
                ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as e:
                self._gw.write_log(f"WS私有重连: {e}")
            if self._running:
                time.sleep(3)

    def _on_public_open(self, ws) -> None:
        # Re-subscribe to all public channels
        if self._pub_subs:
            ws.send(json.dumps({"op": "subscribe", "args": self._pub_subs}))

    def _on_private_open(self, ws) -> None:
        # Authenticate
        ts   = str(int(time.time()))
        rest = self._gw._rest
        if rest:
            sign = rest._sign(ts, "GET", "/users/self/verify")
            ws.send(json.dumps({
                "op": "login",
                "args": [{"apiKey": rest._key, "passphrase": rest._passphrase,
                           "timestamp": ts, "sign": sign}]
            }))
        # Re-subscribe
        if self._prv_subs:
            ws.send(json.dumps({"op": "subscribe", "args": self._prv_subs}))

    def _on_public_msg(self, ws, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except Exception:
            return
        if "event" in msg:
            return
        ch = msg.get("arg", {}).get("channel", "")
        data = msg.get("data", [])
        if ch == "tickers" and data:
            self._gw._handle_ticker(data[0])
        elif ch == "funding-rate" and data:
            self._gw._handle_funding(data[0])
        elif ch == "mark-price" and data:
            self._gw._handle_mark(data[0])
        elif ch == "books5" and data:
            self._gw._handle_book(data[0])

    def _on_private_msg(self, ws, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except Exception:
            return
        if msg.get("event") == "login":
            if msg.get("code") == "0":
                self._gw.write_log("WS私有频道登录成功")
                # Subscribe to private channels
                ws.send(json.dumps({"op": "subscribe", "args": [
                    {"channel": "orders",    "instType": "ANY"},
                    {"channel": "positions", "instType": "ANY"},
                    {"channel": "account",   "ccy": "USDT"},
                ]}))
            return
        ch = msg.get("arg", {}).get("channel", "")
        data = msg.get("data", [])
        if ch == "orders" and data:
            for d in data: self._gw._handle_order(d)
        elif ch == "positions" and data:
            for d in data: self._gw._handle_position(d)
        elif ch == "account" and data:
            self._gw._handle_account(data[0])


# ═══════════════════════════════════════════════════════════════════════════════
# OKX GATEWAY
# ═══════════════════════════════════════════════════════════════════════════════

class OkxGateway(BaseGateway):
    """
    OKX cryptocurrency exchange gateway.

    Emits all standard vnpy events PLUS OKX-specific events:
      EVENT_OKX_FUNDING, EVENT_OKX_MARK_PRICE, EVENT_OKX_LIQUIDATION,
      EVENT_OKX_STATUS.

    Set gateway_name = "OKX" in MainEngine.add_gateway().
    """

    default_name: str = "OKX"
    default_setting: Dict[str, Any] = {
        "api_key":    "",
        "secret_key": "",
        "passphrase": "",
        "testnet":    True,    # True = simulated trading
        "leverage":   5,
        "td_mode":    "cross",  # "cross" | "isolated" | "cash"
    }
    exchanges: List[Exchange] = [_EXCHANGE]

    def __init__(self, event_engine: EventEngine, gateway_name: str = "OKX"):
        super().__init__(event_engine, gateway_name)
        self._rest:       Optional[_OkxRest]    = None
        self._ws:         Optional[_OkxWsHandler] = None
        self._subscribed: set                   = set()
        self._order_map:  Dict[str, str]        = {}   # cl_ord_id → vt_orderid
        self._lock = threading.Lock()
        self._testnet: bool = True
        self._td_mode: str  = "cross"
        self._leverage: int = 5

    # ── BaseGateway interface ─────────────────────────────────────────────────

    def connect(self, setting: dict) -> None:
        api_key    = setting.get("api_key", "")
        secret_key = setting.get("secret_key", "")
        passphrase = setting.get("passphrase", "")
        self._testnet  = bool(setting.get("testnet", True))
        self._td_mode  = setting.get("td_mode", "cross")
        self._leverage = int(setting.get("leverage", 5))

        if not api_key:
            self.write_log("API Key 未填写，仅启用公共频道")

        self._rest = _OkxRest(api_key, secret_key, passphrase, self._testnet)
        self._ws   = _OkxWsHandler(self, self._testnet)
        self._ws.start()

        self._emit_status(True, f"{'模拟盘' if self._testnet else '实盘'} 已连接")
        self.write_log(f"OKX 网关启动  testnet={self._testnet}")

        if api_key:
            # Initial REST queries
            threading.Thread(target=self._init_rest, daemon=True).start()

    def _init_rest(self) -> None:
        """Run initial REST queries in background thread."""
        time.sleep(1)   # let WebSocket connect first
        self.query_account()
        self.query_position()
        self._query_contracts()

    def close(self) -> None:
        if self._ws:
            self._ws.stop()
            self._ws = None
        self._emit_status(False, "已断开")
        self.write_log("OKX 网关已关闭")

    def subscribe(self, req: SubscribeRequest) -> None:
        inst_id = vt_to_inst(req.vt_symbol)
        if inst_id in self._subscribed:
            return
        self._subscribed.add(inst_id)
        if self._ws:
            self._ws.subscribe_public("tickers",   inst_id)
            self._ws.subscribe_public("books5",    inst_id)
            # For SWAP instruments also subscribe to funding rate and mark price
            if "SWAP" in inst_id:
                self._ws.subscribe_public("funding-rate", inst_id)
                self._ws.subscribe_public("mark-price",   inst_id)
        self.write_log(f"订阅: {inst_id}")

    def send_order(self, req: OrderRequest) -> str:
        if not self._rest or not self._rest._key:
            self.write_log("API Key未配置，无法下单")
            return ""
        inst_id  = vt_to_inst(req.vt_symbol)
        side     = "buy" if req.direction == Direction.LONG else "sell"
        ord_type = _ORDER_TYPE_MAP.get(req.type, "limit")
        cl_id    = f"PT{int(time.time()*1000)}"

        body: Dict[str, Any] = {
            "instId":  inst_id,
            "tdMode":  self._td_mode,
            "side":    side,
            "ordType": ord_type,
            "sz":      str(req.volume),
            "clOrdId": cl_id,
        }
        if ord_type == "limit":
            body["px"] = str(req.price)

        if _OKX_SDK_AVAILABLE and self._rest._key:
            try:
                import okx.Trade as T
                flag = "1" if self._testnet else "0"
                tradeAPI = T.TradeAPI(self._rest._key,
                                      self._rest._secret.decode(),
                                      self._rest._passphrase,
                                      flag=flag)
                result = tradeAPI.place_order(**body)
            except Exception as e:
                result = {"code": "-1", "data": [], "msg": str(e)}
        else:
            result = self._rest.post("/api/v5/trade/order", body)

        if result.get("code") != "0":
            self.write_log(f"下单失败: {result.get('msg','')}")
            return ""

        ord_id   = result["data"][0].get("ordId", "")
        vt_oid   = f"{self.gateway_name}.{ord_id}"
        with self._lock:
            self._order_map[cl_id] = vt_oid
        # Emit SUBMITTING order
        symbol, exchange = inst_to_vt(inst_id)
        order = OrderData(
            symbol       = symbol,
            exchange     = exchange,
            orderid      = ord_id,
            gateway_name = self.gateway_name,
            direction    = req.direction,
            offset       = req.offset,
            type         = req.type,
            price        = req.price,
            volume       = req.volume,
            status       = Status.SUBMITTING,
            datetime     = datetime.now(),
        )
        self.on_order(order)
        return vt_oid

    def cancel_order(self, req: CancelRequest) -> None:
        if not self._rest or not self._rest._key:
            return
        inst_id = vt_to_inst(req.vt_symbol)
        body = {"instId": inst_id, "ordId": req.orderid}
        result = self._rest.post("/api/v5/trade/cancel-order", body)
        if result.get("code") != "0":
            self.write_log(f"撤单失败: {result.get('msg','')}")

    def query_account(self) -> None:
        if not self._rest or not self._rest._key:
            return
        result = self._rest.get("/api/v5/account/balance", {"ccy": "USDT"})
        for item in result.get("data", [{}]):
            for detail in item.get("details", []):
                self._handle_account_detail(detail)

    def query_position(self) -> None:
        if not self._rest or not self._rest._key:
            return
        result = self._rest.get("/api/v5/account/positions")
        for item in result.get("data", []):
            self._handle_position(item)

    def _query_contracts(self) -> None:
        """Fetch SWAP instruments and emit ContractData."""
        result = self._rest.get("/api/v5/public/instruments",
                                {"instType": "SWAP"})
        for d in result.get("data", []):
            symbol, exchange = inst_to_vt(d.get("instId", ""))
            ct = ContractData(
                symbol        = symbol,
                exchange      = exchange,
                name          = d.get("instId", ""),
                product       = Product.CRYPTO,
                gateway_name  = self.gateway_name,
                size          = float(d.get("ctMult", 1)),
                pricetick     = float(d.get("tickSz", 0.01)),
                min_volume    = float(d.get("minSz", 1)),
            )
            self.on_event(EVENT_CONTRACT, ct)

    # ── WebSocket message handlers ────────────────────────────────────────────

    def _handle_ticker(self, d: dict) -> None:
        inst_id = d.get("instId", "")
        symbol, exchange = inst_to_vt(inst_id)
        last = float(d.get("last", 0) or 0)
        prev = float(d.get("open24h", 0) or 0)
        tick = TickData(
            symbol       = symbol,
            exchange     = exchange,
            gateway_name = self.gateway_name,
            datetime     = datetime.fromtimestamp(int(d.get("ts", "0")) / 1000),
            last_price   = last,
            open_price   = float(d.get("sodUtc0", 0) or 0),
            high_price   = float(d.get("high24h", 0) or 0),
            low_price    = float(d.get("low24h", 0) or 0),
            pre_close    = prev,
            volume       = float(d.get("vol24h", 0) or 0),
            turnover     = float(d.get("volCcy24h", 0) or 0),
            bid_price_1  = float(d.get("bidPx", 0) or 0),
            ask_price_1  = float(d.get("askPx", 0) or 0),
            bid_volume_1 = float(d.get("bidSz", 0) or 0),
            ask_volume_1 = float(d.get("askSz", 0) or 0),
        )
        self.on_tick(tick)

    def _handle_funding(self, d: dict) -> None:
        inst_id = d.get("instId", "")
        fd = OkxFundingData(
            inst_id      = inst_id,
            gateway_name = self.gateway_name,
            funding_rate = float(d.get("fundingRate", 0) or 0),
            next_rate    = float(d.get("nextFundingRate", 0) or 0),
            funding_time = datetime.fromtimestamp(int(d.get("nextFundingTime", "0")) / 1000),
            datetime     = datetime.now(),
        )
        self.on_event(EVENT_OKX_FUNDING + inst_id, fd)

    def _handle_mark(self, d: dict) -> None:
        inst_id = d.get("instId", "")
        mk = OkxMarkData(
            inst_id      = inst_id,
            gateway_name = self.gateway_name,
            mark_px      = float(d.get("markPx", 0) or 0),
            index_px     = float(d.get("idxPx", 0) or 0),
            datetime     = datetime.now(),
        )
        self.on_event(EVENT_OKX_MARK_PRICE + inst_id, mk)

    def _handle_book(self, d: dict) -> None:
        """Top-5 order book for depth display (passed through as tick bid/ask levels)."""
        pass   # depth panel handled by DataProvider via tick data for OKX

    def _handle_order(self, d: dict) -> None:
        inst_id = d.get("instId", "")
        symbol, exchange = inst_to_vt(inst_id)
        status = _STATUS_MAP.get(d.get("state", ""), Status.SUBMITTING)
        order = OrderData(
            symbol       = symbol,
            exchange     = exchange,
            orderid      = d.get("ordId", ""),
            gateway_name = self.gateway_name,
            direction    = _DIRECTION_MAP.get(d.get("side", "buy"), Direction.LONG),
            offset       = Offset.NONE,
            type         = OrderType.LIMIT,
            price        = float(d.get("px", 0) or 0),
            volume       = float(d.get("sz", 0) or 0),
            traded       = float(d.get("fillSz", 0) or 0),
            status       = status,
            datetime     = datetime.fromtimestamp(int(d.get("uTime","0"))//1000 or time.time()),
        )
        self.on_order(order)
        if status == Status.ALLTRADED:
            trade = TradeData(
                symbol       = symbol,
                exchange     = exchange,
                orderid      = order.orderid,
                tradeid      = d.get("tradeId", order.orderid),
                gateway_name = self.gateway_name,
                direction    = order.direction,
                offset       = Offset.NONE,
                price        = float(d.get("avgPx", order.price) or order.price),
                volume       = float(d.get("fillSz", order.volume) or order.volume),
                datetime     = order.datetime,
            )
            self.on_trade(trade)

    def _handle_position(self, d: dict) -> None:
        inst_id = d.get("instId", "")
        if not inst_id:
            return
        symbol, exchange = inst_to_vt(inst_id)
        pos_side = d.get("posSide", "net")
        direction = Direction.LONG if d.get("pos", "0") >= "0" else Direction.SHORT
        pos = PositionData(
            symbol       = symbol,
            exchange     = exchange,
            direction    = direction,
            volume       = abs(float(d.get("pos", 0) or 0)),
            frozen       = 0.0,
            price        = float(d.get("avgPx", 0) or 0),
            pnl          = float(d.get("upl", 0) or 0),
            gateway_name = self.gateway_name,
            yd_volume    = 0.0,
        )
        self.on_position(pos)

    def _handle_account(self, d: dict) -> None:
        for detail in d.get("details", []):
            self._handle_account_detail(detail)

    def _handle_account_detail(self, detail: dict) -> None:
        ccy = detail.get("ccy", "USDT")
        acc = AccountData(
            accountid    = f"{self.gateway_name}_{ccy}",
            gateway_name = self.gateway_name,
            balance      = float(detail.get("eq", 0) or 0),
            frozen       = float(detail.get("frozenBal", 0) or 0),
        )
        self.on_account(acc)
        # Check margin ratio
        imr = float(detail.get("imr", 0) or 0)
        mmr = float(detail.get("mmr", 0) or 0)
        eq  = float(detail.get("eq", 1) or 1)
        if mmr > 0 and eq > 0:
            ratio = imr / eq
            if ratio > 0.80:
                level = "critical" if ratio > 0.90 else "warn"
                self.on_event(EVENT_OKX_LIQUIDATION, {
                    "account":     acc.accountid,
                    "marginRatio": ratio,
                    "risk_level":  level,
                })

    # ── Standard vnpy on_* wrappers ──────────────────────────────────────────

    def on_tick(self, tick: TickData) -> None:
        self.on_event(EVENT_TICK, tick)

    def on_order(self, order: OrderData) -> None:
        self.on_event(EVENT_ORDER, order)

    def on_trade(self, trade: TradeData) -> None:
        self.on_event(EVENT_TRADE, trade)

    def on_position(self, pos: PositionData) -> None:
        self.on_event(EVENT_POSITION, pos)

    def on_account(self, acc: AccountData) -> None:
        self.on_event(EVENT_ACCOUNT, acc)

    def _emit_status(self, connected: bool, msg: str) -> None:
        self.on_event(EVENT_OKX_STATUS, {
            "gateway":   self.gateway_name,
            "connected": connected,
            "msg":       msg,
        })

    def write_log(self, msg: str) -> None:
        log = LogData(msg=msg, gateway_name=self.gateway_name)
        self.on_event(EVENT_LOG, log)
