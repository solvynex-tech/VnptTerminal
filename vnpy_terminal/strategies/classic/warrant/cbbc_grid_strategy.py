"""
cbbc_grid_strategy.py - 牛熊证跨日网格对冲策略

一个 CBBCGridStrategy 实例只交易一个标的物。
通过 create_cbbc_strategies() 批量创建多个实例。

特点:
  - 使用 bull + bear 牛熊证做多空双开
  - 可跨日持仓，不强制日内平仓
  - 选择交易池时排除离回收价太近的标的
  - 通过 MatchWarrant 匹配最佳 bull+bear 对冲配对
"""

import sys
import time
from pathlib import Path
from typing import List, Optional

from futu import WrtType

from vnpy.event import EventEngine
from vnpy.trader.engine import MainEngine

# 修复导入路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from vnpy_terminal.strategies.classic.warrant.MatchWarrant import (
    connect_futu,
    fetch_warrants,
    score_dataframe,
    find_best_pairs_cbbc,
    _get_underlying_price,
    _safe_float,
)

from vnpy_terminal.strategies.classic.warrant.base_grid_strategy import (
    BaseGridStrategy,
    TradingPair,
    GATEWAY_NAME,
    read_trading_pool,
    check_grid_notional,
    logger,
)

CBBC_TRADING_POOL_FILE = str(
    Path(__file__).resolve().parent.parent.parent / "cbbc_trading_pool.json"
)

RECOVERY_PRICE_MIN_DISTANCE_PCT = 0.10
STREET_RATIO_MAX = 0.30


class CBBCGridStrategy(BaseGridStrategy):
    """牛熊证跨日网格策略 — 一个实例交易一个标的物"""

    strategy_name = "CBBCGrid"

    def __init__(
        self,
        main_engine: MainEngine,
        event_engine: EventEngine,
        pair: TradingPair,
    ):
        super().__init__(
            main_engine=main_engine,
            event_engine=event_engine,
            pair=pair,
        )

    def should_force_close(self) -> bool:
        """
        牛熊证不需要日内强制平仓，但需要检测是否触及回收价。
        如果牛证/熊证价格接近零则可能被回收。
        """
        pair = self.pair
        long_tick = self.tick_cache.get(pair.long_code)
        short_tick = self.tick_cache.get(pair.short_code)

        if long_tick and long_tick.last_price <= 0.001:
            self.write_log(f"[{pair.underlying_code}] 牛证价格接近零，可能被回收")
            return True

        if short_tick and short_tick.last_price <= 0.001:
            self.write_log(f"[{pair.underlying_code}] 熊证价格接近零，可能被回收")
            return True

        return False


def _filter_recovery_price(df, cur_price: float, is_bull: bool):
    """排除离回收价太近的牛熊证"""
    if df.empty or "recovery_price" not in df.columns:
        return df

    filtered = df.copy()
    min_dist = cur_price * RECOVERY_PRICE_MIN_DISTANCE_PCT

    if is_bull:
        filtered = filtered[
            filtered["recovery_price"].apply(
                lambda rp: abs(cur_price - _safe_float(rp)) >= min_dist
            )
        ]
    else:
        filtered = filtered[
            filtered["recovery_price"].apply(
                lambda rp: abs(_safe_float(rp) - cur_price) >= min_dist
            )
        ]

    removed = len(df) - len(filtered)
    if removed > 0:
        logger.info(f"  过滤回收价过近: 移除 {removed} 只, 剩余 {len(filtered)} 只")

    return filtered


def _filter_street_ratio(df):
    """排除街货比过高的牛熊证"""
    if df.empty:
        return df

    filtered = df.copy()

    possible_ratio_cols = ["outstanding_ratio", "implied_ratio", "ratio", "outstanding_pct"]
    ratio_col = None
    for col in possible_ratio_cols:
        if col in filtered.columns:
            ratio_col = col
            break

    if ratio_col is None:
        logger.info("  街货比字段未找到，跳过过滤")
        return filtered

    def safe_ratio(val):
        if val is None or (isinstance(val, str) and val.strip() == ""):
            return 0.0
        try:
            return float(val)
        except (ValueError, TypeError):
            return 0.0

    filtered = filtered[filtered[ratio_col].apply(lambda x: safe_ratio(x) <= STREET_RATIO_MAX)]

    removed = len(df) - len(filtered)
    if removed > 0:
        logger.info(f"  过滤街货比过高: 移除 {removed} 只, 剩余 {len(filtered)} 只")

    return filtered


def match_cbbc_pair(stock_code: str) -> Optional[TradingPair]:
    """为一只股票匹配最佳 bull+bear 牛熊证"""
    quote_ctx = connect_futu()
    try:
        logger.info(f"[{stock_code}] 查询牛证...")
        bulls_df = fetch_warrants(quote_ctx, stock_code, WrtType.BULL, max_count=200)
        time.sleep(1.0)

        logger.info(f"[{stock_code}] 查询熊证...")
        bears_df = fetch_warrants(quote_ctx, stock_code, WrtType.BEAR, max_count=200)
        time.sleep(1.0)

        if bulls_df.empty or bears_df.empty:
            logger.info(f"[{stock_code}] 牛证或熊证为空")
            return None

        cur_price = _get_underlying_price(quote_ctx, stock_code)
        if cur_price <= 0:
            logger.info(f"[{stock_code}] 无法获取标的价格")
            return None

        bulls_df = _filter_recovery_price(bulls_df, cur_price, is_bull=True)
        bears_df = _filter_recovery_price(bears_df, cur_price, is_bull=False)

        if bulls_df.empty or bears_df.empty:
            logger.info(f"[{stock_code}] 过滤回收价后无可用标的")
            return None

        bulls_df = _filter_street_ratio(bulls_df)
        bears_df = _filter_street_ratio(bears_df)

        if bulls_df.empty or bears_df.empty:
            logger.info(f"[{stock_code}] 过滤街货比后无可用标的")
            return None

        bulls_df = score_dataframe(bulls_df, WrtType.BULL)
        bears_df = score_dataframe(bears_df, WrtType.BEAR)

        pairs = find_best_pairs_cbbc(bulls_df, bears_df, cur_price, top_n=5)

        if not pairs:
            logger.info(f"[{stock_code}] 未找到合适的牛熊证配对")
            return None

        best = pairs[0]
        logger.info(
            f"[{stock_code}] 最佳配对: "
            f"bull={best['bull_code']} bear={best['bear_code']} "
            f"对冲比=1:{best['hedge_ratio']} 配对分={best['pair_score']}"
        )

        return TradingPair(
            underlying_code=stock_code,
            long_code=best["bull_code"],
            long_name=best.get("bull_name", ""),
            short_code=best["bear_code"],
            short_name=best.get("bear_name", ""),
            hedge_ratio=best["hedge_ratio"],
        )
    finally:
        quote_ctx.close()


def create_cbbc_strategies(
    main_engine: MainEngine,
    event_engine: EventEngine,
    max_pairs: int = 2,
) -> List[CBBCGridStrategy]:
    """
    读取交易池 -> 配对 -> 检查网格金额 -> 创建策略实例。
    按波动率从高到低遍历，单网格金额超限的跳过取下一个。
    """
    selected = read_trading_pool(CBBC_TRADING_POOL_FILE)
    if not selected:
        logger.info("牛熊证: 交易池为空，等待波动率监控写入")
        return []

    gateway = main_engine.gateways.get(GATEWAY_NAME)
    strategies = []
    for stock_info in selected:
        if len(strategies) >= max_pairs:
            break

        code = stock_info["code"]
        pair = match_cbbc_pair(code)
        if not pair:
            continue

        if not check_grid_notional(pair, gateway):
            continue

        strategy = CBBCGridStrategy(
            main_engine=main_engine,
            event_engine=event_engine,
            pair=pair,
        )
        strategies.append(strategy)
        logger.info(
            f"牛熊证策略已创建: [{code}] "
            f"多={pair.long_code} 空={pair.short_code}"
        )

    return strategies
