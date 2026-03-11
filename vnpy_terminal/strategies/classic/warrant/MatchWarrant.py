"""
MatchWarrant.py — 对冲轮证/牛熊证匹配脚本 (v2)

评分体系:
  单腿评分 — Delta稳定性(含Gamma惩罚) + 杠杆 + 溢价 + 流动性(含spread) + 到期日
  配对评分 — 单腿均分 × 配对一致性修正(到期日差距 + 行权价偏离 + 对冲成本)

通过 Futu OpenD 接口，输入港股代码，自动找出最佳对冲配对。
"""

import math
import time
from datetime import datetime

from futu import (
    OpenQuoteContext,
    RET_OK,
    SortField,
    WarrantRequest,
    WarrantStatus,
    WrtType,
)

# ===== 单腿评分权重 =====
W_DELTA = 0.25
W_GAMMA_PENALTY = 0.10
W_LEVERAGE = 0.15
W_PREMIUM = 0.15
W_LIQUIDITY = 0.10
W_SPREAD = 0.10
W_MATURITY = 0.15

# ===== 配对修正权重 =====
PW_MATURITY_MATCH = 0.30
PW_STRIKE_MATCH = 0.25
PW_DELTA_MATCH = 0.15
PW_COST_PENALTY = 0.10
PW_MIN_LEG = 0.20

TOP_N = 10
PAIR_OUTPUT_COUNT = 10


# ===== 连接与数据获取 =====

def connect_futu(host="127.0.0.1", port=11111):
    return OpenQuoteContext(host=host, port=port)


def fetch_warrants(quote_ctx, stock_code, wrt_type, max_count=200):
    import pandas as pd

    req = WarrantRequest()
    req.sort_field = SortField.TURNOVER
    req.ascend = False
    req.type_list = [wrt_type]
    req.status = WarrantStatus.NORMAL
    req.num = min(max_count, 200)
    req.begin = 0

    all_rows = 0
    all_data = []

    while all_rows < max_count:
        req.begin = all_rows
        req.num = min(200, max_count - all_rows)

        ret, ls = quote_ctx.get_warrant(stock_code, req)
        if ret != RET_OK:
            print(f"  [WARN] get_warrant({stock_code}, {wrt_type}) failed: {ls}")
            break

        warrant_data_list, last_page, all_count = ls
        if warrant_data_list is not None and len(warrant_data_list) > 0:
            all_data.append(warrant_data_list)
            all_rows += len(warrant_data_list)

        if last_page or warrant_data_list is None or len(warrant_data_list) == 0:
            break

        time.sleep(0.6)

    if not all_data:
        return pd.DataFrame()

    df = pd.concat(all_data, ignore_index=True)
    df = df.drop_duplicates(subset=["stock"], keep="first")
    df = df[df["volume"] > 0]
    return df


def _safe_float(val, default=0.0):
    if val is None:
        return default
    try:
        f = float(val)
        return default if math.isnan(f) else f
    except (ValueError, TypeError):
        return default


def _days_to_maturity(maturity_str):
    if not maturity_str or maturity_str == "N/A":
        return 0
    try:
        exp = datetime.strptime(str(maturity_str)[:10], "%Y-%m-%d")
        return max(0, (exp - datetime.now()).days)
    except Exception:
        return 0


# ===== 单腿评分 =====

def _score_delta(delta_val, wrt_type):
    """|delta| 接近 0.5 最优 (对冲效率)。牛熊证给中性分。"""
    if wrt_type in (WrtType.BULL, WrtType.BEAR):
        return 0.5
    d = _safe_float(delta_val)
    if d == 0:
        return 0.0
    return 1.0 - abs(abs(d) - 0.5) * 2


def _score_gamma_penalty(delta_val, ipop_val, wrt_type):
    """Gamma/曲率惩罚：深度价内或深度价外的轮证 Delta 不稳定。
    用 ipop (in/out percentage) 作为 moneyness 近似。
    |ipop| < 5% 为 ATM 区间(Delta 最稳定)，越远越不稳定。"""
    if wrt_type in (WrtType.BULL, WrtType.BEAR):
        ipop = _safe_float(ipop_val)
        return max(0.0, 1.0 - abs(ipop) / 20.0)
    ipop = _safe_float(ipop_val)
    if abs(ipop) <= 5:
        return 1.0
    if abs(ipop) <= 15:
        return 1.0 - (abs(ipop) - 5) / 10.0 * 0.5
    return max(0.0, 0.5 - (abs(ipop) - 15) / 30.0 * 0.5)


def _score_leverage(leverage_val):
    """3~10 倍最优。"""
    lev = _safe_float(leverage_val)
    if lev <= 0:
        return 0.0
    if 3 <= lev <= 10:
        return 1.0
    if lev < 3:
        return lev / 3.0
    return max(0.0, 1.0 - (lev - 10) / 20.0)


def _score_premium(premium_val):
    """溢价率越低越好。"""
    p = _safe_float(premium_val)
    if p <= 0:
        return 1.0
    if p <= 5:
        return 1.0 - p / 5.0 * 0.3
    if p <= 20:
        return 0.7 - (p - 5) / 15.0 * 0.5
    return max(0.0, 0.2 - (p - 20) / 50.0 * 0.2)


def _score_liquidity(turnover_val, max_turnover):
    """成交额比例。"""
    t = _safe_float(turnover_val)
    if max_turnover <= 0:
        return 0.0
    return min(1.0, t / max_turnover)


def _score_spread(bid_price, ask_price, cur_price):
    """买卖价差评分：spread 越小越好。
    mid 优先用 (bid+ask)/2，回退到 cur_price。
    bid/ask 缺失时给中性分 0.5（不过度惩罚无报价品种）。"""
    bid = _safe_float(bid_price)
    ask = _safe_float(ask_price)
    if bid <= 0 or ask <= 0:
        return 0.5
    mid = (bid + ask) / 2.0
    if mid <= 0:
        mid = _safe_float(cur_price)
    if mid <= 0:
        return 0.5
    spread_pct = (ask - bid) / mid * 100
    if spread_pct <= 0.5:
        return 1.0
    if spread_pct <= 2:
        return 1.0 - (spread_pct - 0.5) / 1.5 * 0.4
    if spread_pct <= 5:
        return 0.6 - (spread_pct - 2) / 3.0 * 0.4
    return max(0.0, 0.2 - (spread_pct - 5) / 10.0 * 0.2)


def _score_maturity(maturity_str):
    """30~180 天最优。"""
    days = _days_to_maturity(maturity_str)
    if days <= 0:
        return 0.0
    if 30 <= days <= 180:
        return 1.0
    if days < 30:
        return days / 30.0
    return max(0.0, 1.0 - (days - 180) / 365.0)


def calc_leg_score(row, wrt_type, max_turnover):
    """单腿综合评分 (0~100)。
    牛熊证杠杆优先用 effective_leverage，与配对对冲比计算口径一致。"""
    if wrt_type in (WrtType.BULL, WrtType.BEAR):
        lev = _safe_float(row.get("effective_leverage")) or _safe_float(row.get("leverage"))
    else:
        lev = _safe_float(row.get("leverage"))
    s = (
        W_DELTA * _score_delta(row.get("delta"), wrt_type)
        + W_GAMMA_PENALTY * _score_gamma_penalty(row.get("delta"), row.get("ipop"), wrt_type)
        + W_LEVERAGE * _score_leverage(lev)
        + W_PREMIUM * _score_premium(row.get("premium"))
        + W_LIQUIDITY * _score_liquidity(row.get("turnover", 0), max_turnover)
        + W_SPREAD * _score_spread(row.get("bid_price"), row.get("ask_price"), row.get("cur_price"))
        + W_MATURITY * _score_maturity(row.get("maturity_time", ""))
    )
    return round(s * 100, 2)


def score_dataframe(df, wrt_type):
    if df.empty:
        return df
    max_turnover = max(df["turnover"].max(), 1.0) if "turnover" in df.columns else 1.0
    df = df.copy()
    df["hedge_score"] = df.apply(lambda r: calc_leg_score(r, wrt_type, max_turnover), axis=1)
    df = df.sort_values("hedge_score", ascending=False).reset_index(drop=True)
    return df


# ===== 配对评分 (一致性修正) =====

def _pair_maturity_match(mat_a, mat_b):
    """到期日匹配度：差距越小越好。0天差=1.0，30天差=0.5，90天差=0。"""
    days_a = _days_to_maturity(mat_a)
    days_b = _days_to_maturity(mat_b)
    if days_a <= 0 or days_b <= 0:
        return 0.5
    diff = abs(days_a - days_b)
    if diff <= 0:
        return 1.0
    if diff <= 30:
        return 1.0 - diff / 30.0 * 0.5
    if diff <= 90:
        return 0.5 - (diff - 30) / 60.0 * 0.5
    return 0.0


def _pair_strike_match(strike_a, strike_b, cur_price):
    """行权价相对标的价格的对称性：两腿行权价到标的价格的偏离应相近。
    标的价取不到时，用两腿行权价均值做近似参考点。"""
    sa = _safe_float(strike_a)
    sb = _safe_float(strike_b)
    cp = _safe_float(cur_price)
    if sa <= 0 or sb <= 0:
        return 0.5
    if cp <= 0:
        cp = (sa + sb) / 2.0 if (sa > 0 and sb > 0) else 0.0
    if cp <= 0:
        return 0.5
    dev_a = abs(sa - cp) / cp
    dev_b = abs(sb - cp) / cp
    asymmetry = abs(dev_a - dev_b)
    if asymmetry <= 0.02:
        return 1.0
    if asymmetry <= 0.10:
        return 1.0 - (asymmetry - 0.02) / 0.08 * 0.5
    return max(0.0, 0.5 - (asymmetry - 0.10) / 0.20 * 0.5)


def _pair_delta_match(delta_a, delta_b):
    da = abs(_safe_float(delta_a))
    db = abs(_safe_float(delta_b))
    if da <= 0 or db <= 0:
        return 0.5
    diff = abs(da - db)
    if diff <= 0.05:
        return 1.0
    if diff <= 0.20:
        return 1.0 - (diff - 0.05) / 0.15 * 0.5
    return max(0.0, 0.5 - (diff - 0.20) / 0.30 * 0.5)


def _pair_cost_score(ratio, price_a, price_b, conv_a, conv_b):
    """对冲成本评分：按对冲份数×价格估算总成本，成本越低越好。
    归一化到 0~1（相对于两腿价格之和）。"""
    pa = _safe_float(price_a)
    pb = _safe_float(price_b)
    ca = _safe_float(conv_a, 1)
    cb = _safe_float(conv_b, 1)
    if ca <= 0:
        ca = 1
    if cb <= 0:
        cb = 1
    cost_a = pa * ca
    cost_b = pb * cb * _safe_float(ratio, 1)
    total = cost_a + cost_b
    if total <= 0:
        return 0.5
    balance = 1.0 - abs(cost_a - cost_b) / total
    return max(0.0, balance)


def _pair_min_leg_score(score_a, score_b):
    """短板惩罚：取两腿中较差一腿的分数（而非均值），避免一条腿极差被掩盖。"""
    return min(score_a, score_b) / 100.0


def calc_pair_score(leg_score_a, leg_score_b, mat_a, mat_b,
                    strike_a, strike_b, cur_price,
                    hedge_ratio, price_a, price_b, conv_a, conv_b,
                    delta_a=None, delta_b=None):
    """配对综合评分 = 单腿均分 × 配对一致性修正系数。"""
    avg_leg = (leg_score_a + leg_score_b) / 2.0

    maturity_m = _pair_maturity_match(mat_a, mat_b)
    strike_m = _pair_strike_match(strike_a, strike_b, cur_price)
    delta_m = _pair_delta_match(delta_a, delta_b)
    cost_s = _pair_cost_score(hedge_ratio, price_a, price_b, conv_a, conv_b)
    min_leg = _pair_min_leg_score(leg_score_a, leg_score_b)

    modifier = (
        PW_MATURITY_MATCH * maturity_m
        + PW_STRIKE_MATCH * strike_m
        + PW_DELTA_MATCH * delta_m
        + PW_COST_PENALTY * cost_s
        + PW_MIN_LEG * min_leg
    )

    return round(avg_leg * modifier, 2)


# ===== 对冲比 =====

def calc_hedge_ratio_warrant(call_row, put_row):
    """Call+Put 对冲比 (基于 delta 和换股比率)。"""
    cd = abs(_safe_float(call_row.get("delta"), 0.5))
    pd_ = abs(_safe_float(put_row.get("delta"), 0.5))
    cc = _safe_float(call_row.get("conversion_ratio"), 1) or 1
    pc = _safe_float(put_row.get("conversion_ratio"), 1) or 1
    if pd_ * cc <= 0:
        return 1.0
    return round((cd * pc) / (pd_ * cc), 3)


def calc_hedge_ratio_cbbc(bull_row, bear_row):
    """牛+熊 对冲比 (基于杠杆和换股比率)。"""
    bl = _safe_float(bull_row.get("effective_leverage")) or _safe_float(bull_row.get("leverage"), 1) or 1
    brl = _safe_float(bear_row.get("effective_leverage")) or _safe_float(bear_row.get("leverage"), 1) or 1
    bc = _safe_float(bull_row.get("conversion_ratio"), 1) or 1
    brc = _safe_float(bear_row.get("conversion_ratio"), 1) or 1
    if brl * bc <= 0:
        return 1.0
    return round((bl * brc) / (brl * bc), 3)


# ===== 配对搜索 =====

def _get_underlying_price(quote_ctx, stock_code):
    """获取标的当前价格，用于行权价偏离计算。"""
    try:
        ret, data = quote_ctx.get_market_snapshot([stock_code])
        if ret == RET_OK and data is not None and len(data) > 0:
            return _safe_float(data["last_price"].iloc[0])
    except Exception:
        pass
    return 0.0


def find_best_pairs_warrant(calls_df, puts_df, cur_price, top_n=TOP_N):
    if calls_df.empty or puts_df.empty:
        return []
    top_c = calls_df.head(top_n)
    top_p = puts_df.head(top_n)
    pairs = []
    for _, c in top_c.iterrows():
        for _, p in top_p.iterrows():
            ratio = calc_hedge_ratio_warrant(c, p)
            ps = calc_pair_score(
                c["hedge_score"], p["hedge_score"],
                c.get("maturity_time", ""), p.get("maturity_time", ""),
                c.get("strike_price", 0), p.get("strike_price", 0), cur_price,
                ratio,
                c.get("cur_price", 0), p.get("cur_price", 0),
                c.get("conversion_ratio", 1), p.get("conversion_ratio", 1),
                c.get("delta", None), p.get("delta", None),
            )
            pairs.append({
                "call_code": c["stock"], "call_name": c.get("name", ""),
                "call_strike": c.get("strike_price", ""),
                "call_maturity": str(c.get("maturity_time", ""))[:10],
                "call_delta": c.get("delta", "N/A"),
                "call_ipop": c.get("ipop", "N/A"),
                "call_spread_pct": _fmt_spread(c),
                "call_leg_score": c["hedge_score"],
                "put_code": p["stock"], "put_name": p.get("name", ""),
                "put_strike": p.get("strike_price", ""),
                "put_maturity": str(p.get("maturity_time", ""))[:10],
                "put_delta": p.get("delta", "N/A"),
                "put_ipop": p.get("ipop", "N/A"),
                "put_spread_pct": _fmt_spread(p),
                "put_leg_score": p["hedge_score"],
                "hedge_ratio": ratio,
                "pair_score": ps,
            })
    pairs.sort(key=lambda x: x["pair_score"], reverse=True)
    return pairs


def find_best_pairs_cbbc(bulls_df, bears_df, cur_price, top_n=TOP_N):
    if bulls_df.empty or bears_df.empty:
        return []
    top_b = bulls_df.head(top_n)
    top_br = bears_df.head(top_n)
    pairs = []
    for _, b in top_b.iterrows():
        for _, br in top_br.iterrows():
            ratio = calc_hedge_ratio_cbbc(b, br)
            ps = calc_pair_score(
                b["hedge_score"], br["hedge_score"],
                b.get("maturity_time", ""), br.get("maturity_time", ""),
                b.get("strike_price", 0), br.get("strike_price", 0), cur_price,
                ratio,
                b.get("cur_price", 0), br.get("cur_price", 0),
                b.get("conversion_ratio", 1), br.get("conversion_ratio", 1),
                None, None,
            )
            pairs.append({
                "bull_code": b["stock"], "bull_name": b.get("name", ""),
                "bull_strike": b.get("strike_price", ""),
                "bull_recovery": b.get("recovery_price", "N/A"),
                "bull_maturity": str(b.get("maturity_time", ""))[:10],
                "bull_leverage": b.get("effective_leverage") or b.get("leverage", "N/A"),
                "bull_spread_pct": _fmt_spread(b),
                "bull_leg_score": b["hedge_score"],
                "bear_code": br["stock"], "bear_name": br.get("name", ""),
                "bear_strike": br.get("strike_price", ""),
                "bear_recovery": br.get("recovery_price", "N/A"),
                "bear_maturity": str(br.get("maturity_time", ""))[:10],
                "bear_leverage": br.get("effective_leverage") or br.get("leverage", "N/A"),
                "bear_spread_pct": _fmt_spread(br),
                "bear_leg_score": br["hedge_score"],
                "hedge_ratio": ratio,
                "pair_score": ps,
            })
    pairs.sort(key=lambda x: x["pair_score"], reverse=True)
    return pairs


# ===== 输出 =====

def _fmt_spread(row):
    bid = _safe_float(row.get("bid_price"))
    ask = _safe_float(row.get("ask_price"))
    if bid <= 0 or ask <= 0:
        return "N/A"
    mid = (bid + ask) / 2.0
    if mid <= 0:
        return "N/A"
    return f"{(ask - bid) / mid * 100:.2f}%"


def _fmt_delta(val):
    if isinstance(val, float) and not math.isnan(val):
        return f"{val:.3f}"
    return "N/A"


def print_warrant_pairs(pairs, stock_code, count=PAIR_OUTPUT_COUNT):
    if not pairs:
        print("\n  [无认购证+认沽证配对结果]")
        return
    print(f"\n--- {stock_code} 认购证(Call) + 认沽证(Put) 对冲配对 (Top {min(count, len(pairs))}) ---")
    print(f"{'#':<3} {'Call':<13} {'行权':>7} {'到期':<11} {'Delta':>6} {'Spread':>7} {'腿分':>5}"
          f" | {'Put':<13} {'行权':>7} {'到期':<11} {'Delta':>6} {'Spread':>7} {'腿分':>5}"
          f" | {'对冲比':>7} {'配对分':>6}")
    print("-" * 140)
    for i, p in enumerate(pairs[:count], 1):
        print(f"{i:<3} {p['call_code']:<13} {p['call_strike']:>7} {p['call_maturity']:<11} {_fmt_delta(p['call_delta']):>6} {p['call_spread_pct']:>7} {p['call_leg_score']:>5}"
              f" | {p['put_code']:<13} {p['put_strike']:>7} {p['put_maturity']:<11} {_fmt_delta(p['put_delta']):>6} {p['put_spread_pct']:>7} {p['put_leg_score']:>5}"
              f" | 1:{p['hedge_ratio']:<5} {p['pair_score']:>6}")


def print_cbbc_pairs(pairs, stock_code, count=PAIR_OUTPUT_COUNT):
    if not pairs:
        print("\n  [无牛证+熊证配对结果]")
        return
    print(f"\n--- {stock_code} 牛证(Bull) + 熊证(Bear) 对冲配对 (Top {min(count, len(pairs))}) ---")
    print(f"{'#':<3} {'牛证':<13} {'行权':>7} {'收回':>7} {'到期':<11} {'杠杆':>5} {'Spd':>7} {'腿分':>5}"
          f" | {'熊证':<13} {'行权':>7} {'收回':>7} {'到期':<11} {'杠杆':>5} {'Spd':>7} {'腿分':>5}"
          f" | {'对冲比':>7} {'配对分':>6}")
    print("-" * 160)
    for i, p in enumerate(pairs[:count], 1):
        bl = f"{p['bull_leverage']:.1f}" if isinstance(p["bull_leverage"], float) else str(p["bull_leverage"])
        brl = f"{p['bear_leverage']:.1f}" if isinstance(p["bear_leverage"], float) else str(p["bear_leverage"])
        br_ = f"{p['bull_recovery']}" if p["bull_recovery"] != "N/A" else "N/A"
        brr = f"{p['bear_recovery']}" if p["bear_recovery"] != "N/A" else "N/A"
        print(f"{i:<3} {p['bull_code']:<13} {p['bull_strike']:>7} {br_:>7} {p['bull_maturity']:<11} {bl:>5} {p['bull_spread_pct']:>7} {p['bull_leg_score']:>5}"
              f" | {p['bear_code']:<13} {p['bear_strike']:>7} {brr:>7} {p['bear_maturity']:<11} {brl:>5} {p['bear_spread_pct']:>7} {p['bear_leg_score']:>5}"
              f" | 1:{p['hedge_ratio']:<5} {p['pair_score']:>6}")


def print_top_singles(df, label, count=5):
    if df.empty:
        print(f"\n  [{label}] 无符合条件的品种")
        return
    print(f"\n  [{label}] Top {min(count, len(df))} (共 {len(df)} 只)")
    for i, (_, r) in enumerate(df.head(count).iterrows(), 1):
        d = _fmt_delta(r.get("delta", None))
        lev = f"{r['leverage']:.1f}x" if _safe_float(r.get("leverage")) > 0 else ""
        spd = _fmt_spread(r)
        ipop = f"ipop={r['ipop']:.1f}%" if _safe_float(r.get("ipop")) != 0 else ""
        print(f"    {i}. {r['stock']:<14} 价格={r.get('cur_price', 'N/A'):>7}  "
              f"行权={r.get('strike_price', 'N/A'):>8}  溢价={r.get('premium', 'N/A'):>6}%  "
              f"delta={d:>6}  {lev:>6}  spread={spd:>7}  {ipop:>12}  "
              f"到期={str(r.get('maturity_time', ''))[:10]}  评分={r['hedge_score']}")


# ===== 主入口 =====

def main():
    stock_code = input("请输入港股代码 (如 HK.00700): ").strip()
    if not stock_code:
        print("未输入代码，退出。")
        return
    if not stock_code.startswith("HK."):
        stock_code = "HK." + stock_code

    print(f"\n{'=' * 60}")
    print(f"  对冲轮证/牛熊证匹配 v2 — {stock_code}")
    print(f"{'=' * 60}")

    quote_ctx = connect_futu()

    try:
        cur_price = _get_underlying_price(quote_ctx, stock_code)
        if cur_price > 0:
            print(f"\n  标的当前价格: {cur_price}")
        else:
            print(f"\n  [WARN] 无法获取标的价格，行权价偏离评分将使用默认值")

        type_map = {
            "认购证(Call)": WrtType.CALL,
            "认沽证(Put)": WrtType.PUT,
            "牛证(Bull)": WrtType.BULL,
            "熊证(Bear)": WrtType.BEAR,
        }

        results = {}
        any_found = False
        type_items = list(type_map.items())
        for idx, (label, wrt_type) in enumerate(type_items):
            print(f"\n正在查询 {label} ...")
            df = fetch_warrants(quote_ctx, stock_code, wrt_type)
            if not df.empty:
                df = score_dataframe(df, wrt_type)
                any_found = True
            results[label] = (df, wrt_type)
            print(f"  找到 {len(df)} 只 {label}")
            if idx < len(type_items) - 1:
                time.sleep(1)

        if not any_found:
            print(f"\n{stock_code} 没有找到任何轮证或牛熊证，退出。")
            return

        print(f"\n{'=' * 60}")
        print("  各类别 Top 品种概览")
        print(f"{'=' * 60}")
        for label, (df, _) in results.items():
            print_top_singles(df, label)

        calls_df = results["认购证(Call)"][0]
        puts_df = results["认沽证(Put)"][0]
        bulls_df = results["牛证(Bull)"][0]
        bears_df = results["熊证(Bear)"][0]

        print(f"\n{'=' * 60}")
        print("  最佳对冲配对")
        print(f"{'=' * 60}")

        warrant_pairs = find_best_pairs_warrant(calls_df, puts_df, cur_price)
        print_warrant_pairs(warrant_pairs, stock_code)

        cbbc_pairs = find_best_pairs_cbbc(bulls_df, bears_df, cur_price)
        print_cbbc_pairs(cbbc_pairs, stock_code)

        print(f"\n{'=' * 60}")
        print("  评分体系说明")
        print(f"{'=' * 60}")
        print("  单腿评分 (100分制):")
        print(f"    Delta稳定性={W_DELTA*100:.0f}%  Gamma惩罚={W_GAMMA_PENALTY*100:.0f}%  杠杆={W_LEVERAGE*100:.0f}%")
        print(f"    溢价率={W_PREMIUM*100:.0f}%  成交额={W_LIQUIDITY*100:.0f}%  买卖价差={W_SPREAD*100:.0f}%  到期日={W_MATURITY*100:.0f}%")
        print("  配对修正系数:")
        print(f"    到期日匹配={PW_MATURITY_MATCH*100:.0f}%  行权价对称={PW_STRIKE_MATCH*100:.0f}%  对冲成本={PW_COST_PENALTY*100:.0f}%  短板惩罚={PW_MIN_LEG*100:.0f}%")
        print("  配对分 = 单腿均分 × 配对修正系数")
        print("  对冲比 1:X 表示每买 1 份多方，需配 X 份空方达到 Delta 中性。")

    finally:
        quote_ctx.close()


if __name__ == "__main__":
    main()
