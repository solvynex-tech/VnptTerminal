"""
运行牛熊证网格对冲策略实例

Usage:
    python run_instance.py

功能:
    1. 初始化vnpy MainEngine和FutuGateway
    2. 从warrant_pool.json读取股票池
    3. 匹配牛熊证对冲配对
    4. 创建并运行多个策略实例
"""

import json
import logging
import os
import sys
import time
from pathlib import Path
from threading import Event as ThreadEvent

# protobuf兼容性问题解决方案
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

# 设置路径 - 将项目根目录添加到Python路径
# PROJECT_ROOT = D:\PROJECT\VnpyTerminal (项目根目录)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
vnpy_terminal_PATH = PROJECT_ROOT / "vnpy_terminal"

# 添加到sys.path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(vnpy_terminal_PATH) not in sys.path:
    sys.path.insert(0, str(vnpy_terminal_PATH))

# 调试: 打印sys.path
print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"vnpy_terminal_PATH: {vnpy_terminal_PATH}")
print(f"sys.path: {sys.path[:5]}...")

# 设置工作目录
os.chdir(PROJECT_ROOT)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("CBBCInstance")


# 导入vnpy核心组件
from vnpy.event import EventEngine
from vnpy.trader.engine import MainEngine
from vnpy.trader.object import SubscribeRequest

# 导入futu gateway
from vnpy_terminal.gateways.futu import FutuGateway

# 导入策略组件
from vnpy_terminal.strategies.classic.warrant.cbbc_grid_strategy import (
    CBBCGridStrategy,
    create_cbbc_strategies,
    GATEWAY_NAME,
)
from vnpy_terminal.strategies.classic.warrant.MatchWarrant import (
    connect_futu,
    _get_underlying_price,
)


# futu gateway配置
# 可通过环境变量 TRADING_ENV 选择: SIMULATE(模拟) 或 REAL(实盘)
TRADING_ENV = os.environ.get("TRADING_ENV", "SIMULATE").upper()

FUTU_SETTING = {
    "host": "127.0.0.1",
    "port": 11111,
    "market": "HK",
    "env": TRADING_ENV,  # SIMULATE(模拟) 或 REAL(实盘)
    "acc_id": 14669017,  # 使用模拟账户 14669017
}

logger.info(f"交易环境: {'模拟盘' if TRADING_ENV == 'SIMULATE' else '实盘'}")

# 交易池文件
WARRANT_POOL_FILE = PROJECT_ROOT / "instance" / "warrant" / "warrant_pool.json"

# 最大同时运行的策略实例数
MAX_STRATEGY_INSTANCES = 5


def load_warrant_pool() -> list:
    """加载牛熊证股票池"""
    if not WARRANT_POOL_FILE.exists():
        logger.warning(f"股票池文件不存在: {WARRANT_POOL_FILE}")
        return []

    with open(WARRANT_POOL_FILE, "r", encoding="utf-8") as f:
        pool = json.load(f)

    logger.info(f"已加载股票池，共 {len(pool)} 只标的")
    return pool


def wait_for_gateway_connected(main_engine: MainEngine, timeout: int = 30) -> bool:
    """等待Gateway连接成功"""
    logger.info("等待Futu Gateway连接...")
    start_time = time.time()

    while time.time() - start_time < timeout:
        gateway = main_engine.gateways.get(GATEWAY_NAME)
        if gateway and hasattr(gateway, '_quote_ctx') and gateway._quote_ctx:
            logger.info("Gateway已连接")
            return True
        time.sleep(1)

    logger.error("Gateway连接超时")
    return False


def subscribe_symbols(main_engine: MainEngine, symbols: list):
    """订阅标的行情"""
    gateway = main_engine.gateways.get(GATEWAY_NAME)
    if not gateway:
        logger.error("Gateway未初始化")
        return

    from vnpy.trader.constant import Exchange

    for symbol in symbols:
        # 订阅港股正股
        req = SubscribeRequest(
            symbol=symbol,
            exchange=Exchange.SEHK
        )
        gateway.subscribe(req)
        logger.info(f"已订阅: {symbol}.SEHK")
        time.sleep(0.1)


class StrategyRunner:
    """策略运行器"""

    def __init__(self, main_engine: MainEngine, event_engine: EventEngine):
        self.main_engine = main_engine
        self.event_engine = event_engine
        self.strategies: list[CBBCGridStrategy] = []
        self._stop_event = ThreadEvent()

    def start(self):
        """启动策略"""
        pool = load_warrant_pool()
        if not pool:
            logger.error("股票池为空，无法启动策略")
            return

        # 等待Gateway连接
        if not wait_for_gateway_connected(self.main_engine):
            logger.error("Gateway未连接，无法启动策略")
            return

        # 创建策略实例
        logger.info(f"开始创建策略实例 (最多 {MAX_STRATEGY_INSTANCES} 个)...")
        self.strategies = create_cbbc_strategies(
            main_engine=self.main_engine,
            event_engine=self.event_engine,
            max_pairs=MAX_STRATEGY_INSTANCES,
        )

        if not self.strategies:
            logger.warning("未能创建任何策略实例")
            return

        # 订阅标的行情
        symbols_to_subscribe = []
        for strategy in self.strategies:
            pair = strategy.pair
            symbols_to_subscribe.append(pair.underlying_code.replace("HK.", ""))
            symbols_to_subscribe.append(pair.long_code.replace("HK.", ""))
            symbols_to_subscribe.append(pair.short_code.replace("HK.", ""))

        # 去重订阅
        symbols_to_subscribe = list(set(symbols_to_subscribe))
        subscribe_symbols(self.main_engine, symbols_to_subscribe)

        # 初始化网格
        self._init_grids()

        logger.info(f"已创建 {len(self.strategies)} 个策略实例")

        # 运行主循环
        self._run_loop()

    def _init_grids(self):
        """初始化网格"""
        gateway = self.main_engine.gateways.get(GATEWAY_NAME)
        if not gateway or not gateway._quote_ctx:
            logger.error("Gateway未就绪")
            return

        quote_ctx = gateway._quote_ctx

        for strategy in self.strategies:
            pair = strategy.pair
            try:
                # 获取正股当前价格
                stock_code = pair.underlying_code  # HK.00700 格式
                cur_price = _get_underlying_price(quote_ctx, stock_code)

                if cur_price > 0:
                    strategy.init_grid(cur_price)
                    logger.info(f"[{pair.underlying_code}] 网格已初始化，锚点价格: {cur_price}")
                else:
                    logger.warning(f"[{pair.underlying_code}] 无法获取正股价格")

            except Exception as e:
                logger.error(f"[{pair.underlying_code}] 网格初始化失败: {e}")

    def _run_loop(self):
        """主循环"""
        logger.info("策略运行中，按Ctrl+C停止...")

        while not self._stop_event.is_set():
            try:
                # 检查是否需要停止
                for strategy in self.strategies:
                    if strategy.stopped:
                        logger.info(f"[{strategy.pair.underlying_code}] 策略已停止")

                # 每60秒检查一次
                self._stop_event.wait(60)

            except KeyboardInterrupt:
                logger.info("收到停止信号")
                break
            except Exception as e:
                logger.error(f"主循环异常: {e}")
                time.sleep(5)

        self.stop()

    def stop(self):
        """停止所有策略"""
        logger.info("正在停止所有策略...")

        for strategy in self.strategies:
            try:
                strategy.stop()
                logger.info(f"[{strategy.pair.underlying_code}] 策略已停止")
            except Exception as e:
                logger.error(f"停止策略异常: {e}")

        logger.info("所有策略已停止")


def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("牛熊证网格对冲策略实例启动")
    logger.info("=" * 60)

    # 初始化事件引擎
    logger.info("初始化EventEngine...")
    event_engine = EventEngine()

    # 初始化主引擎
    logger.info("初始化MainEngine...")
    main_engine = MainEngine(event_engine)

    # 添加Futu Gateway
    logger.info("添加Futu Gateway...")
    main_engine.add_gateway(FutuGateway)

    # 连接Gateway
    logger.info(f"连接Futu Gateway: {FUTU_SETTING}")
    main_engine.connect(FUTU_SETTING, GATEWAY_NAME)

    # 创建策略运行器
    runner = StrategyRunner(main_engine, event_engine)

    try:
        # 启动策略
        runner.start()
    except KeyboardInterrupt:
        logger.info("收到Ctrl+C信号，正在停止...")
    finally:
        # 清理
        logger.info("清理资源...")
        runner.stop()
        main_engine.close()
        event_engine.stop()
        logger.info("程序已退出")


if __name__ == "__main__":
    main()
