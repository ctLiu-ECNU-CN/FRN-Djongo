import pandas as pd
import numpy as np
from django.db import connection

def calculate_risk_score(stock_code, window="all"):
    """
    计算股票的风险评分
    :param stock_code: 股票代码
    :param window: "all" 或者 整数(天数)，如 30/90/180
    :return: 风险评分 (0-100)
    """
    # 从数据库读取数据
    query = f"""
        SELECT trade_date, open_price, close_price, high_price, low_price, turnover_rate
        FROM stock_history
        WHERE stock_code = '{stock_code}'
        ORDER BY trade_date ASC
    """
    df = pd.read_sql(query, connection)

    if df.empty:
        return None

    # 如果选择了最近 N 天
    if window != "all":
        df = df.tail(int(window))

    # 计算日收益率
    df["return"] = df["close_price"].pct_change()

    # ---- 1. 波动率 (Volatility) ----
    volatility = df["return"].std() * np.sqrt(252)  # 年化波动率

    # ---- 2. 最大回撤 (MDD) ----
    cummax = df["close_price"].cummax()
    drawdown = (df["close_price"] - cummax) / cummax
    mdd = drawdown.min()

    # ---- 3. 平均换手率 (Liquidity) ----
    avg_turnover = df["turnover_rate"].mean()

    # ---- 指标归一化到 [0,1] ----
    vol_score = min(volatility / 0.5, 1.0)   # 假设 50% 波动率对应满分风险
    mdd_score = min(abs(mdd) / 0.6, 1.0)     # 假设 60% 回撤对应满分风险
    liq_score = min(avg_turnover / 5.0, 1.0) # 假设 5% 平均换手率对应满分风险

    # ---- 组合风险评分 ----
    risk_score = (0.5 * vol_score + 0.3 * mdd_score + 0.2 * liq_score) * 100

    return round(risk_score, 2)


# ===== 使用示例 =====
if __name__ == "__main__":
    # 全历史
    print("全历史风险评分:", calculate_risk_score("600519", "all"))

    # 最近30天
    print("最近30天风险评分:", calculate_risk_score("600519", 30))

    # 最近90天
    print("最近90天风险评分:", calculate_risk_score("600519", 90))
