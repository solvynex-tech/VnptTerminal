"""
base_grid_strategy.py - 网格对冲策略基类

一个策略实例只交易一个标的物（一对多空）对应一个网格。
多个标的物需要创建多个策略实例。

继承 vnpy AlphaStrategy 接口风格, 在实盘模式下通过 MainEngine 路由。

核心逻辑:
  - 监控标的价格，涨1%买多方，跌1%买空方 (3.1)
  - 手数计算 (多空金额平衡)
  - 盈利保护 (利润回撤 70% 强制平仓)
  - 订单跟踪
"""

import json
import logging
import math
import sys
import time
from abc import abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Event as ThreadEvent
from typing import Dict, List, Optional, Tuple

from vnpy.event import Event, EventEngine
from vnpy.trader.constant import Direction, Exchange, Offset, OrderType, Status
from vnpy.trader.engine import MainEngine
from vnpy.trader.event import EVENT_TICK, EVENT_ORDER, EVENT_TRADE
from vnpy.trader.object import (
    BarData,
    OrderData,
    OrderRequest,
    SubscribeRequest,
    TickData,
    TradeData,
)

from vnpy.alpha.strategy.template import AlphaStrategy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logger = logging.getLogger("GridStrategy")

GATEWAY_NAME = "FUTU"

OPEN_FEE = 20.0
CLOSE_FEE = 20.0
TOTAL_FEE_PER_ROUND = OPEN_FEE + CLOSE_FEE
MIN_GRID_NOTIONAL = 1000.0
MAX_GRID_NOTIONAL = 1500.0
GRID_STEP_PCT = 0.02
PROFIT_PROTECT_RATIO = 0.70


@dataclass
class TradingPair:
    """一对多空交易标的"""
    underlying_code: str
    long_code: str
    long_name: str
    short_code: str
    short_name: str
    hedge_ratio: float = 1.0
    long_lot_size: int = 1
    short_lot_size: int = 1
    long_price: float = 0.0
    short_price: float = 0.0
    long_lots: int = 0
    short_lots: int = 0
    active: bool = True


@dataclass
class GridState:
    """网格状态"""
    anchor_price: float = 0.0
    grid_level: int = 0
    max_up_level: int = 0
    max_down_level: int = 0
    trigger_count: int = 0
    max_profit: Optional[float] = None
    long_total_notional: float = 0.0
    short_total_notional: float = 0.0
    long_filled_qty: float = 0.0
    short_filled_qty: float = 0.0
    order_count: int = 0
    active_orders: Dict[str, OrderData] = field(default_factory=dict)
    ready: bool = False


class _LiveStrategyEngine:
    """将 MainEngine 适配为 AlphaStrategy 所需的 strategy_engine 接口"""

    def __init__(self, main_engine: MainEngine, gateway_name: str):
        self.main_engine = main_engine
        self.gateway_name = gateway_name

    def send_order(
        self,
        strategy: "AlphaStrategy",
        vt_symbol: str,
        direction: Direction,
        offset: Offset,
        price: float,
        volume: float,
    ) -> list[str]:
        parts = vt_symbol.split(".")
        if len(parts) < 2:
            return []
        symbol = parts[0]
        exchange_str = parts[1]
        exchange_map = {"SEHK": Exchange.SEHK, "SMART": Exchange.SMART, "HKFE": Exchange.HKFE}
        exchange = exchange_map.get(exchange_str)
        if not exchange:
            return []

        req = OrderRequest(
            symbol=symbol,
            exchange=exchange,
            direction=direction,
            type=OrderType.LIMIT,
            volume=float(volume),
            price=price,
            offset=offset,
        )
        vt_orderid = self.main_engine.send_order(req, self.gateway_name)
        return [vt_orderid] if vt_orderid else []

    def cancel_order(self, strategy: "AlphaStrategy", vt_orderid: str) -> None:
        order = strategy.orders.get(vt_orderid)
        if order and order.is_active():
            cancel_req = order.create_cancel_request()
            self.main_engine.cancel_order(cancel_req, self.gateway_name)

    def write_log(self, msg: str, strategy: "AlphaStrategy" = None) -> None:
        logger.info(msg)

    def get_signal(self):
        return None

    def get_cash_available(self) -> float:
        return 0.0

    def get_holding_value(self) -> float:
        return 0.0


class BaseGridStrategy(AlphaStrategy):
    """
    网格对冲策略基类 — 一个实例只交易一个标的物

    继承 vnpy AlphaStrategy, 复用其标准接口:
      on_init / on_trade / buy / sell /
      send_order / cancel_order / cancel_all / write_log /
      update_order / update_trade
    底层通过 _LiveStrategyEngine 适配到实盘 MainEngine。
    """

    strategy_name: str = "BaseGrid"

    def __init__(
        self,
        main_engine: MainEngine,
        event_engine: EventEngine,
        pair: TradingPair,
    ):
        live_engine = _LiveStrategyEngine(main_engine, GATEWAY_NAME)
        instance_name = f"{self.strategy_name}_{pair.underlying_code}"
        super().__init__(
            strategy_engine=live_engine,
            strategy_name=instance_name,
            vt_symbols=[],
            setting={},
        )

        self.main_engine = main_engine
        self.event_engine = event_engine
        self.gateway = main_engine.gateways.get(GATEWAY_NAME)

        self.pair: TradingPair = pair
        self.grid_state: GridState = GridState()
        self.tick_cache: Dict[str, TickData] = {}

        self._stop_event = ThreadEvent()
        self._order_map: Dict[str, str] = {}

        self._long_vt = self._code_to_vt_symbol(pair.long_code)
        self._short_vt = self._code_to_vt_symbol(pair.short_code)
        self._underlying_vt = self._code_to_vt_symbol(pair.underlying_code)

        self._register_events()

    # ======================== AlphaStrategy 抽象方法实现 ========================

    def on_init(self) -> None:
        self.write_log(f"{self.strategy_name} 初始化完成")

    def on_bars(self, bars: dict[str, BarData]) -> None:
        pass

    def on_trade(self, trade: TradeData) -> None:
        self.write_log(
            f"成交回报: {trade.vt_symbol} {trade.direction.value} "
            f"{trade.volume}@{trade.price:.4f}"
        )

    # ======================== 事件注册 ========================

    def _register_events(self):
        self.event_engine.register(EVENT_TICK, self._process_tick_event)
        self.event_engine.register(EVENT_ORDER, self._process_order_event)
        self.event_engine.register(EVENT_TRADE, self._process_trade_event)

    def _unregister_events(self):
        self.event_engine.unregister(EVENT_TICK, self._process_tick_event)
        self.event_engine.unregister(EVENT_ORDER, self._process_order_event)
        self.event_engine.unregister(EVENT_TRADE, self._process_trade_event)

    def stop(self):
        self._stop_event.set()
        self._unregister_events()
        self.write_log(f"[{self.pair.underlying_code}] 策略已停止")

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    # ======================== 交易时段 ========================

    def is_trading_hours(self) -> bool:
        """港股交易时段 (09:30-12:00, 13:00-16:00)，子类可覆盖"""
        now = datetime.now()
        t = now.hour * 60 + now.minute
        morning_open = 9 * 60 + 30
        morning_close = 12 * 60
        afternoon_open = 13 * 60
        afternoon_close = 16 * 60
        return (morning_open <= t < morning_close) or (afternoon_open <= t < afternoon_close)

    def wait_for_trading_hours(self):
        """阻塞等待直到开盘"""
        while not self.stopped and not self.is_trading_hours():
            self.write_log(f"[{self.pair.underlying_code}] 非交易时段，等待开盘...")
            time.sleep(30.0)

    # ======================== 手数对齐 ========================

    @staticmethod
    def _round_to_lot_size(qty: float, lot_size: int) -> int:
        """将数量向上取整到 lot_size 的整数倍"""
        if lot_size <= 0:
            lot_size = 1
        lots = max(1, math.ceil(qty / lot_size))
        return lots * lot_size

    # ======================== 手数计算 ========================

    def calc_initial_lots(self) -> Tuple[int, int]:
        """
        计算多空初始手数:
        1. 金额大方如果小于 MIN_GRID_NOTIONAL，提升手数
        2. 大金额 / 小金额 四舍五入得到小方手数
        3. 两边金额均 >= MIN_GRID_NOTIONAL 且接近
        """
        pair = self.pair
        long_price = pair.long_price
        short_price = pair.short_price
        long_lot_size = pair.long_lot_size or 1
        short_lot_size = pair.short_lot_size or 1

        if long_price <= 0 or short_price <= 0:
            return 1, 1

        long_per_lot = long_price * long_lot_size
        short_per_lot = short_price * short_lot_size

        long_lots = 1
        short_lots = 1

        long_notional = long_per_lot * long_lots
        short_notional = short_per_lot * short_lots

        bigger_is_long = long_notional >= short_notional

        if bigger_is_long:
            while long_per_lot * long_lots < MIN_GRID_NOTIONAL:
                long_lots += 1
            long_notional = long_per_lot * long_lots
            short_lots = max(1, round(long_notional / short_per_lot))
        else:
            while short_per_lot * short_lots < MIN_GRID_NOTIONAL:
                short_lots += 1
            short_notional = short_per_lot * short_lots
            long_lots = max(1, round(short_notional / long_per_lot))

        final_long = long_per_lot * long_lots
        final_short = short_per_lot * short_lots

        self.write_log(
            f"[{pair.underlying_code}] 手数计算: "
            f"多方{long_lots}手(¥{final_long:.0f}) "
            f"空方{short_lots}手(¥{final_short:.0f})"
        )

        return long_lots, short_lots

    # ======================== 网格逻辑 ========================

    def init_grid(self, underlying_price: float):
        self.grid_state = GridState(anchor_price=underlying_price, ready=True)
        self.write_log(
            f"[{self.pair.underlying_code}] 网格初始化: 锚点={underlying_price:.4f}"
        )

    def level_price(self, level: int) -> float:
        return self.grid_state.anchor_price * (1.0 + GRID_STEP_PCT * level)

    def check_grid_trigger(self, current_price: float):
        """
        监控标的价格，按交易逻辑.md执行：
        - 涨2% → 买入熊证 (做空波动/回调)
        - 跌2% → 买入牛证 (做多波动/反弹)
        """
        state = self.grid_state
        pair = self.pair
        if not state.ready or not pair.active:
            return

        if state.active_orders:
            return

        next_up = state.max_up_level + 1
        next_down = state.max_down_level - 1
        up_price = self.level_price(next_up)
        down_price = self.level_price(next_down)

        if current_price >= up_price:
            self.write_log(
                f"[{pair.underlying_code}] 网格上行触发(涨2%): "
                f"price={current_price:.4f} >= {up_price:.4f}, "
                f"买入熊证对冲"
            )

            raw_qty = self._calc_grid_qty(is_long=False)
            qty = self._round_to_lot_size(raw_qty, pair.short_lot_size or 1)
            if qty > 0:
                tick = self.tick_cache.get(pair.short_code)
                price = (tick.ask_price_1 if tick and tick.ask_price_1 > 0
                         else tick.last_price if tick else 0)
                if price > 0:
                    self.buy(self._short_vt, price, qty)
                    state.max_up_level = next_up
                    state.grid_level = next_up
                    state.trigger_count += 1

        elif current_price <= down_price:
            self.write_log(
                f"[{pair.underlying_code}] 网格下行触发(跌2%): "
                f"price={current_price:.4f} <= {down_price:.4f}, "
                f"买入牛证对冲"
            )

            raw_qty = self._calc_grid_qty(is_long=True)
            qty = self._round_to_lot_size(raw_qty, pair.long_lot_size or 1)
            if qty > 0:
                tick = self.tick_cache.get(pair.long_code)
                price = (tick.ask_price_1 if tick and tick.ask_price_1 > 0
                         else tick.last_price if tick else 0)
                if price > 0:
                    self.buy(self._long_vt, price, qty)
                    state.max_down_level = next_down
                    state.grid_level = next_down
                    state.trigger_count += 1

    def _calc_grid_qty(self, is_long: bool) -> int:
        """
        计算网格下单数量，以 bid 估值。
        如果对方总金额 > 本方总金额 + MIN_GRID_NOTIONAL，
        则下单金额 = (对方金额 - 本方金额 + MIN_GRID_NOTIONAL) / 单价。
        """
        pair = self.pair
        state = self.grid_state
        if is_long:
            tick = self.tick_cache.get(pair.long_code)
            lot_size = pair.long_lot_size or 1
            base_lots = pair.long_lots
            my_notional = state.long_total_notional
            other_notional = state.short_total_notional
        else:
            tick = self.tick_cache.get(pair.short_code)
            lot_size = pair.short_lot_size or 1
            base_lots = pair.short_lots
            my_notional = state.short_total_notional
            other_notional = state.long_total_notional

        bid = tick.bid_price_1 if tick and tick.bid_price_1 > 0 else None
        price = bid if bid else (tick.last_price if tick else 0)
        if price <= 0:
            return base_lots * lot_size

        per_lot = price * lot_size

        if other_notional > my_notional + MIN_GRID_NOTIONAL and per_lot > 0:
            target_notional = other_notional - my_notional + MIN_GRID_NOTIONAL
            lots = max(1, math.ceil(target_notional / per_lot))
        else:
            lots = base_lots

        return lots * lot_size

    # ======================== 盈利保护 ========================

    def check_profit_protection(self):
        state = self.grid_state
        if not state.ready or state.trigger_count <= 0:
            return

        profit = self._calc_net_profit()

        if profit > 0 and (state.max_profit is None or profit > state.max_profit):
            state.max_profit = profit

        if state.max_profit is None or state.max_profit <= 0:
            return

        threshold = state.max_profit * PROFIT_PROTECT_RATIO
        if profit <= threshold:
            self.write_log(
                f"[{self.pair.underlying_code}] 盈利保护触发: "
                f"profit={profit:.2f} <= threshold={threshold:.2f} "
                f"(max_profit={state.max_profit:.2f})"
            )
            self.force_close()

    def _calc_net_profit(self) -> float:
        """
        净利润 = 多方浮盈 + 空方浮盈 - 总手续费

        浮盈 = (当前bid - 平均成本) * 持仓量
        手续费 = 开仓费(20) * 已成交订单数 + 预估平仓费(20) * 持仓笔数
        """
        pair = self.pair
        state = self.grid_state
        total_pnl = 0.0

        for code, filled_qty, total_cost in [
            (pair.long_code, state.long_filled_qty, state.long_total_notional),
            (pair.short_code, state.short_filled_qty, state.short_total_notional),
        ]:
            if filled_qty <= 0:
                continue
            tick = self.tick_cache.get(code)
            if not tick:
                continue
            bid = tick.bid_price_1 if tick.bid_price_1 > 0 else tick.last_price
            if bid <= 0:
                continue
            market_value = bid * filled_qty
            total_pnl += market_value - total_cost

        open_fee = OPEN_FEE * state.order_count
        positions_to_close = 0
        if state.long_filled_qty > 0:
            positions_to_close += 1
        if state.short_filled_qty > 0:
            positions_to_close += 1
        close_fee = CLOSE_FEE * positions_to_close

        return total_pnl - open_fee - close_fee

    # ======================== 平仓 ========================

    def force_close(self):
        """强制平仓，平仓数量对齐到 lot_size"""
        self.cancel_all()
        time.sleep(1.0)

        pair = self.pair
        state = self.grid_state

        if state.long_filled_qty > 0:
            lot_size = pair.long_lot_size or 1
            close_qty = int(state.long_filled_qty // lot_size) * lot_size
            if close_qty > 0:
                tick = self.tick_cache.get(pair.long_code)
                price = (tick.bid_price_1 if tick and tick.bid_price_1 > 0
                         else tick.last_price if tick else 0)
                if price > 0:
                    self.sell(self._long_vt, price, close_qty)

        if state.short_filled_qty > 0:
            lot_size = pair.short_lot_size or 1
            close_qty = int(state.short_filled_qty // lot_size) * lot_size
            if close_qty > 0:
                tick = self.tick_cache.get(pair.short_code)
                price = (tick.bid_price_1 if tick and tick.bid_price_1 > 0
                         else tick.last_price if tick else 0)
                if price > 0:
                    self.sell(self._short_vt, price, close_qty)

        pair.active = False
        state.ready = False
        self.write_log(f"[{pair.underlying_code}] 已强制平仓")

    # ======================== 事件处理 ========================

    def _process_tick_event(self, event: Event):
        tick: TickData = event.data
        vt_symbol = tick.vt_symbol

        if vt_symbol == self._long_vt:
            self.tick_cache[self.pair.long_code] = tick
        elif vt_symbol == self._short_vt:
            self.tick_cache[self.pair.short_code] = tick
        elif vt_symbol == self._underlying_vt:
            self.tick_cache[self.pair.underlying_code] = tick
            self.check_grid_trigger(tick.last_price)
            self.check_profit_protection()

    def _process_order_event(self, event: Event):
        order: OrderData = event.data
        self.update_order(order)

        vt_orderid = order.vt_orderid
        futu_code = self._order_map.get(vt_orderid)
        if not futu_code:
            return

        state = self.grid_state
        if order.is_active():
            state.active_orders[vt_orderid] = order
        else:
            state.active_orders.pop(vt_orderid, None)

    def _process_trade_event(self, event: Event):
        trade: TradeData = event.data
        self.update_trade(trade)

        vt_orderid = trade.vt_orderid
        futu_code = self._order_map.get(vt_orderid)
        if not futu_code:
            return

        pair = self.pair
        state = self.grid_state

        if futu_code == pair.long_code:
            if trade.direction == Direction.LONG:
                state.long_filled_qty += trade.volume
                state.long_total_notional += trade.price * trade.volume
            else:
                state.long_filled_qty -= trade.volume

        elif futu_code == pair.short_code:
            if trade.direction == Direction.LONG:
                state.short_filled_qty += trade.volume
                state.short_total_notional += trade.price * trade.volume
            else:
                state.short_filled_qty -= trade.volume

    # ======================== 覆盖 send_order 以跟踪 ========================

    def send_order(
        self,
        vt_symbol: str,
        direction: Direction,
        offset: Offset,
        price: float,
        volume: float,
    ) -> list[str]:
        vt_orderids = super().send_order(vt_symbol, direction, offset, price, volume)

        futu_code = self._vt_symbol_to_code(vt_symbol)
        for vt_orderid in vt_orderids:
            self._order_map[vt_orderid] = futu_code
            self.grid_state.order_count += 1
            self.write_log(
                f"下单: {futu_code} {direction.value} {volume}@{price:.4f} -> {vt_orderid}"
            )

        return vt_orderids

    # ======================== 辅助方法 ========================

    @staticmethod
    def _code_to_vt_symbol(futu_code: str) -> str:
        """HK.00700 -> 00700.SEHK"""
        parts = futu_code.split(".")
        if len(parts) < 2:
            return futu_code
        futu_exchange = parts[0]
        symbol = ".".join(parts[1:])
        exchange_map = {"HK": "SEHK", "US": "SMART"}
        vt_exchange = exchange_map.get(futu_exchange, futu_exchange)
        return f"{symbol}.{vt_exchange}"

    @staticmethod
    def _vt_symbol_to_code(vt_symbol: str) -> str:
        """00700.SEHK -> HK.00700"""
        parts = vt_symbol.rsplit(".", 1)
        if len(parts) < 2:
            return vt_symbol
        symbol, vt_exchange = parts
        exchange_map = {"SEHK": "HK", "SMART": "US"}
        futu_exchange = exchange_map.get(vt_exchange, vt_exchange)
        return f"{futu_exchange}.{symbol}"

    def _subscribe_code(self, futu_code: str):
        parts = futu_code.split(".")
        if len(parts) < 2:
            return
        futu_exchange = parts[0]
        symbol = ".".join(parts[1:])
        exchange_map = {"HK": Exchange.SEHK, "US": Exchange.SMART}
        exchange = exchange_map.get(futu_exchange)
        if exchange:
            req = SubscribeRequest(symbol=symbol, exchange=exchange)
            self.main_engine.subscribe(req, GATEWAY_NAME)
            self.write_log(f"订阅行情: {futu_code}")

    def _get_lot_size(self, futu_code: str) -> int:
        """获取每手股数，优先从合约缓存取，fallback 用 get_market_snapshot"""
        vt_symbol = self._code_to_vt_symbol(futu_code)
        if hasattr(self.main_engine, "get_contract"):
            contract = self.main_engine.get_contract(vt_symbol)
            if contract and contract.min_volume > 0:
                return int(contract.min_volume)

        if self.gateway:
            snapshot = self.gateway.get_market_snapshot([futu_code])
            if snapshot is not None and not snapshot.empty:
                row = snapshot.iloc[0]
                ls = int(row.get("lot_size", 0))
                if ls > 0:
                    self.write_log(f"  {futu_code} lot_size={ls} (via snapshot)")
                    return ls

        self.write_log(f"  {futu_code} lot_size 未知, 默认 1")
        return 1

    def _get_latest_price(self, futu_code: str) -> float:
        parts = futu_code.split(".")
        if len(parts) < 2:
            return 0.0
        futu_exchange = parts[0]
        symbol = ".".join(parts[1:])
        exchange_map = {"HK": Exchange.SEHK, "US": Exchange.SMART}
        exchange = exchange_map.get(futu_exchange)
        if not exchange or not self.gateway:
            return 0.0
        price = self.gateway.get_latest_price(symbol, exchange)
        return price if price else 0.0

    # ======================== 子类必须实现 ========================

    @abstractmethod
    def should_force_close(self) -> bool:
        """是否应强制平仓 (涡轮: 收盘前; 牛熊证: 回收价检测)"""
        ...

    # ======================== 主循环 ========================

    def run(self):
        """单个网格的运行循环"""
        pair = self.pair
        self.on_init()

        self.wait_for_trading_hours()
        if self.stopped:
            return

        pair.long_lot_size = self._get_lot_size(pair.long_code)
        pair.short_lot_size = self._get_lot_size(pair.short_code)
        pair.long_price = self._get_latest_price(pair.long_code)
        pair.short_price = self._get_latest_price(pair.short_code)

        if pair.long_price <= 0 or pair.short_price <= 0:
            self.write_log(f"[{pair.underlying_code}] 无法获取标的价格, 策略退出")
            return

        long_lots, short_lots = self.calc_initial_lots()
        pair.long_lots = long_lots
        pair.short_lots = short_lots

        self.vt_symbols = [self._underlying_vt, self._long_vt, self._short_vt]

        self._subscribe_code(pair.underlying_code)
        self._subscribe_code(pair.long_code)
        self._subscribe_code(pair.short_code)
        time.sleep(3.0)

        underlying_price = self._get_latest_price(pair.underlying_code)
        if underlying_price <= 0:
            tick = self.tick_cache.get(pair.underlying_code)
            if tick:
                underlying_price = tick.last_price
        if underlying_price <= 0:
            self.write_log(f"[{pair.underlying_code}] 无法获取底层标的价格, 策略退出")
            return

        self.init_grid(underlying_price)
        self.write_log(
            f"[{pair.underlying_code}] 等待价格触发网格: "
            f"涨{GRID_STEP_PCT*100:.0f}%->买多({pair.long_code}), "
            f"跌{GRID_STEP_PCT*100:.0f}%->买空({pair.short_code})"
        )

        while not self.stopped:
            if not pair.active:
                self.write_log(f"[{pair.underlying_code}] 交易对已关闭, 策略退出")
                break

            if self.should_force_close():
                self.write_log(f"[{pair.underlying_code}] 触发强制平仓条件")
                self.force_close()
                break

            time.sleep(1.0)

        self.write_log(f"[{pair.underlying_code}] 策略主循环退出")


# ======================== 选股 + 启动辅助 ========================

def load_observation_pool(pool_file: str) -> List[dict]:
    path = Path(pool_file)
    if not path.exists():
        logger.warning(f"观察池文件不存在: {pool_file}")
        return []
    with open(path, "r", encoding="utf-8") as f:
        pool = json.load(f)
    logger.info(f"加载观察池: {len(pool)} 只标的")
    return pool


def read_trading_pool(trading_pool_file: str) -> List[dict]:
    """读取波动率监控进程输出的交易池文件"""
    path = Path(trading_pool_file)
    if not path.exists():
        logger.warning(f"交易池文件不存在: {trading_pool_file}")
        return []
    with open(path, "r", encoding="utf-8") as f:
        pool = json.load(f)
    if pool:
        logger.info(
            f"读取交易池 ({path.name}): "
            + ", ".join(f"{s['code']}({s.get('volatility', 0):.4f})" for s in pool)
        )
    return pool


def check_grid_notional(pair: TradingPair, gateway) -> bool:
    """
    检查单个网格的金额是否在合理范围内。
    price * lot_size 超过 MAX_GRID_NOTIONAL 则不适合交易。
    同时填充 pair 的 lot_size 和 price 字段。
    返回 True 表示通过检查。
    """
    for side in ("long", "short"):
        code = pair.long_code if side == "long" else pair.short_code

        lot_size = 1
        price = 0.0

        if gateway:
            snapshot = gateway.get_market_snapshot([code])
            if snapshot is not None and not snapshot.empty:
                row = snapshot.iloc[0]
                lot_size = int(row.get("lot_size", 1)) or 1
                price = float(row.get("last_price", 0))

        if side == "long":
            pair.long_lot_size = lot_size
            pair.long_price = price
        else:
            pair.short_lot_size = lot_size
            pair.short_price = price

        notional = price * lot_size
        if notional > MAX_GRID_NOTIONAL:
            logger.info(
                f"[{pair.underlying_code}] {code} 单网格金额 "
                f"{notional:.0f} > {MAX_GRID_NOTIONAL:.0f}, 跳过"
            )
            return False

    logger.info(
        f"[{pair.underlying_code}] 网格金额检查通过: "
        f"多方={pair.long_price:.4f}×{pair.long_lot_size}="
        f"{pair.long_price * pair.long_lot_size:.0f}, "
        f"空方={pair.short_price:.4f}×{pair.short_lot_size}="
        f"{pair.short_price * pair.short_lot_size:.0f}"
    )
    return True
