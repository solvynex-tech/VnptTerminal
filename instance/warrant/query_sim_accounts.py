"""
查询Futu模拟账户列表和资金余额

Usage:
    python query_sim_accounts.py

说明:
    该脚本连接到本地Futu OpenD，获取模拟账户列表及资金信息
"""

import os
import sys
from pathlib import Path

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from futu import (
    OpenSecTradeContext,
    TrdEnv,
    TrdMarket,
    SecurityFirm,
    RET_OK,
)

HOST = "127.0.0.1"
PORT = 11111


def query_sim_accounts():
    """查询所有模拟账户及其资金"""
    print("=" * 60)
    print("Futu 模拟账户查询")
    print("=" * 60)

    trd_ctx = OpenSecTradeContext(
        filter_trdmarket=TrdMarket.HK,
        host=HOST,
        port=PORT,
        security_firm=SecurityFirm.FUTUSECURITIES
    )

    try:
        # 获取账户列表
        ret, data = trd_ctx.get_acc_list()
        if ret != RET_OK:
            print(f"获取账户列表失败: {data}")
            return

        print("\n【账户列表】")
        print("-" * 60)

        # 遍历所有账户
        for idx, row in data.iterrows():
            acc_id = row['acc_id']
            trd_env = row['trd_env']
            acc_type = row['acc_type']
            sim_acc_type = row.get('sim_acc_type', 'N/A')
            trdmarket_auth = row.get('trdmarket_auth', [])

            env_name = "实盘" if trd_env == "REAL" else "模拟"

            print(f"\n账户 {idx + 1}:")
            print(f"  账户ID: {acc_id}")
            print(f"  环境: {env_name}")
            print(f"  类型: {acc_type}")
            print(f"  模拟账户类型: {sim_acc_type}")
            print(f"  市场权限: {trdmarket_auth}")

            # 如果是模拟账户，查询资金
            if trd_env == "SIMULATE":
                print(f"\n  【资金信息】")
                ret_funds, funds_data = trd_ctx.accinfo_query(
                    trd_env=TrdEnv.SIMULATE,
                    acc_id=acc_id
                )

                if ret_funds == RET_OK and not funds_data.empty:
                    fund = funds_data.iloc[0]

                    def safe_float(val, default=0.0):
                        try:
                            return float(val) if val not in [None, '', 'N/A'] else default
                        except (ValueError, TypeError):
                            return default

                    print(f"    总资产净值: {safe_float(fund.get('total_assets')):,.2f} HKD")
                    print(f"    证券市值: {safe_float(fund.get('market_val')):,.2f} HKD")
                    print(f"    现金: {safe_float(fund.get('cash')):,.2f} HKD")
                    print(f"    购买力: {safe_float(fund.get('power')):,.2f} HKD")
                    print(f"    港元现金: {safe_float(fund.get('hk_cash')):,.2f} HKD")
                    print(f"    港元可提: {safe_float(fund.get('hk_avl_withdrawal_cash')):,.2f} HKD")
                    print(f"    美元现金: {safe_float(fund.get('us_cash')):,.2f} USD")
                    print(f"    人民币现金: {safe_float(fund.get('cn_cash')):,.2f} CNY")
                else:
                    print(f"    获取资金信息失败: {funds_data}")

        print("\n" + "=" * 60)

    finally:
        trd_ctx.close()


if __name__ == "__main__":
    query_sim_accounts()
