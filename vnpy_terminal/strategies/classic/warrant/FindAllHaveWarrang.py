"""
FindAllHaveWarrang.py - 扫描港股找出同时拥有多空涡轮或牛熊证的股票

特性:
  - 增量保存: 每发现一只合格股票立即写入 JSON，中断后可续扫
  - 无限重试: 连接 OpenD 和所有 API 调用均带重试，直到成功
  - 跳过已扫: 恢复运行时自动跳过已在 JSON 中的股票

输出:
  - warrant_pool.json: 有 call+put 涡轮的股票列表
  - cbbc_pool.json:    有 bull+bear 牛熊证的股票列表
"""

import json
import time
from pathlib import Path

from futu import (
    Market,
    OpenQuoteContext,
    RET_OK,
    SecurityType,
    SortField,
    WarrantRequest,
    WarrantStatus,
    WrtType,
)

POOL_DIR = Path(__file__).parent
WARRANT_POOL_FILE = POOL_DIR / "warrant_pool.json"
CBBC_POOL_FILE = POOL_DIR / "cbbc_pool.json"

REQUEST_INTERVAL = 1.0
CONNECT_RETRY_INTERVAL = 10.0


def connect_with_retry(host="127.0.0.1", port=11111):
    """无限重试连接 OpenD，直到成功"""
    attempt = 0
    while True:
        attempt += 1
        try:
            ctx = OpenQuoteContext(host=host, port=port)
            ret, data = ctx.get_global_state()
            if ret == RET_OK:
                print(f"  OpenD 连接成功 (第 {attempt} 次尝试)")
                return ctx
            else:
                print(f"  [第 {attempt} 次] 连接后状态检查失败: {data}")
                try:
                    ctx.close()
                except Exception:
                    pass
        except Exception as e:
            print(f"  [第 {attempt} 次] 连接异常: {e}")

        wait = min(CONNECT_RETRY_INTERVAL, 30.0)
        print(f"  等待 {wait:.0f}s 后重试...")
        time.sleep(wait)


def _call_with_retry(func, *args, **kwargs):
    """无限重试 API 调用，直到获取到数据"""
    attempt = 0
    while True:
        attempt += 1
        try:
            result = func(*args, **kwargs)
            if isinstance(result, tuple) and len(result) >= 2:
                ret = result[0]
                if ret == RET_OK:
                    return result
                err_msg = str(result[1])
                if "limit" in err_msg.lower() or "freq" in err_msg.lower() or "exceed" in err_msg.lower():
                    wait = REQUEST_INTERVAL * min(attempt, 30)
                    print(f"    [限流] 第 {attempt} 次, 等待 {wait:.1f}s: {err_msg[:80]}")
                    time.sleep(wait)
                    continue
                print(f"    [重试] 第 {attempt} 次: {err_msg[:80]}")
            else:
                print(f"    [重试] 第 {attempt} 次: 返回值格式异常")
        except Exception as e:
            print(f"    [异常] 第 {attempt} 次: {e}")

        time.sleep(REQUEST_INTERVAL * min(attempt, 10))


def get_hk_stocks(quote_ctx, stock_type=SecurityType.STOCK):
    ret, data = _call_with_retry(quote_ctx.get_stock_basicinfo, Market.HK, stock_type)
    codes = data["code"].tolist()
    print(f"  获取到 {len(codes)} 只 {stock_type} 标的")
    return codes


def _has_warrant_type(quote_ctx, stock_code, wrt_type, min_count=1):
    req = WarrantRequest()
    req.sort_field = SortField.TURNOVER
    req.ascend = False
    req.type_list = [wrt_type]
    req.status = WarrantStatus.NORMAL
    req.num = min_count
    req.begin = 0

    ret, ls = _call_with_retry(quote_ctx.get_warrant, stock_code, req)
    warrant_data_list, _, all_count = ls
    if warrant_data_list is not None and len(warrant_data_list) >= min_count:
        return True, all_count
    return False, 0


def load_pool(filepath):
    if filepath.exists():
        with open(filepath, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []
    return []


def save_pool(pool, filepath):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(pool, f, ensure_ascii=False, indent=2)


def append_and_save(pool, item, filepath):
    """追加一条记录并立即写盘"""
    pool.append(item)
    save_pool(pool, filepath)


def scan_warrant_pool(quote_ctx, stock_codes, existing_pool, pool_file):
    """找出同时拥有 call 和 put 涡轮的股票（增量）"""
    existing_codes = {item["code"] for item in existing_pool}
    pool = list(existing_pool)
    total = len(stock_codes)

    for i, code in enumerate(stock_codes):
        if code in existing_codes:
            continue

        if (i + 1) % 50 == 0 or i == 0:
            print(f"  涡轮扫描进度: {i + 1}/{total} (已发现 {len(pool)} 只)")

        has_call, call_count = _has_warrant_type(quote_ctx, code, WrtType.CALL)
        time.sleep(REQUEST_INTERVAL)

        if not has_call:
            continue

        has_put, put_count = _has_warrant_type(quote_ctx, code, WrtType.PUT)
        time.sleep(REQUEST_INTERVAL)

        if has_put:
            item = {
                "code": code,
                "call_count": call_count,
                "put_count": put_count,
            }
            append_and_save(pool, item, pool_file)
            print(f"  [WARRANT] {code}: call={call_count}, put={put_count} (已保存, 共 {len(pool)} 只)")

    return pool


def scan_cbbc_pool(quote_ctx, stock_codes, existing_pool, pool_file):
    """找出同时拥有 bull 和 bear 牛熊证的股票（增量）"""
    existing_codes = {item["code"] for item in existing_pool}
    pool = list(existing_pool)
    total = len(stock_codes)

    for i, code in enumerate(stock_codes):
        if code in existing_codes:
            continue

        if (i + 1) % 50 == 0 or i == 0:
            print(f"  牛熊证扫描进度: {i + 1}/{total} (已发现 {len(pool)} 只)")

        has_bull, bull_count = _has_warrant_type(quote_ctx, code, WrtType.BULL)
        time.sleep(REQUEST_INTERVAL)

        if not has_bull:
            continue

        has_bear, bear_count = _has_warrant_type(quote_ctx, code, WrtType.BEAR)
        time.sleep(REQUEST_INTERVAL)

        if has_bear:
            item = {
                "code": code,
                "bull_count": bull_count,
                "bear_count": bear_count,
            }
            append_and_save(pool, item, pool_file)
            print(f"  [CBBC] {code}: bull={bull_count}, bear={bear_count} (已保存, 共 {len(pool)} 只)")

    return pool


def main():
    print("=" * 60)
    print("  扫描港股 — 查找有多空涡轮/牛熊证的股票")
    print("=" * 60)

    print("\n[0/4] 连接 OpenD (无限重试)...")
    quote_ctx = connect_with_retry()

    try:
        print("\n[1/4] 获取港股股票列表...")
        stock_codes = get_hk_stocks(quote_ctx, SecurityType.STOCK)
        if not stock_codes:
            print("未获取到港股股票列表，退出。")
            return

        existing_warrant = load_pool(WARRANT_POOL_FILE)
        existing_cbbc = load_pool(CBBC_POOL_FILE)
        print(f"  已有涡轮池: {len(existing_warrant)} 只, 牛熊证池: {len(existing_cbbc)} 只")

        print(f"\n[2/4] 扫描涡轮观察池 (call+put)... 共 {len(stock_codes)} 只待扫")
        warrant_pool = scan_warrant_pool(quote_ctx, stock_codes, existing_warrant, WARRANT_POOL_FILE)

        print(f"\n[3/4] 扫描牛熊证观察池 (bull+bear)... 共 {len(stock_codes)} 只待扫")
        cbbc_pool = scan_cbbc_pool(quote_ctx, stock_codes, existing_cbbc, CBBC_POOL_FILE)

        print(f"\n[4/4] 扫描完成")
        print(f"  涡轮观察池: {len(warrant_pool)} 只股票")
        print(f"  牛熊证观察池: {len(cbbc_pool)} 只股票")

    finally:
        quote_ctx.close()


if __name__ == "__main__":
    main()
