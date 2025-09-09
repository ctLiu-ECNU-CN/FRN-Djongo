# riskapp/analysis.py
import akshare as ak
import pandas as pd
import numpy as np
from statsmodels.regression.quantile_regression import QuantReg

def run_risk_analysis(stock_code="600519", index_code="sh000300"):
    # 获取数据
    stock_df = ak.stock_zh_a_hist(symbol=stock_code, period="daily", adjust="qfq")
    stock_df = stock_df[["日期", "收盘"]].rename(columns={"日期": "date", "收盘": "stock_close"})
    stock_df["date"] = pd.to_datetime(stock_df["date"])

    index_df = ak.stock_zh_index_daily(symbol=index_code)
    index_df = index_df.reset_index()[["date", "close"]].rename(columns={"close": "index_close"})
    index_df["date"] = pd.to_datetime(index_df["date"])

    df = pd.merge(stock_df, index_df, on="date", how="inner").sort_values("date")
    df["stock_ret"] = df["stock_close"].pct_change()
    df["index_ret"] = df["index_close"].pct_change()
    df = df.dropna()

    # VaR
    var_95 = np.percentile(df["stock_ret"].dropna(), 5)

    # MES
    threshold = np.percentile(df["index_ret"], 5)
    mes = df.loc[df["index_ret"] <= threshold, "stock_ret"].mean()

    # 清理 NaN 和 inf
    clean_df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["stock_ret", "index_ret"])

    # ΔCoVaR 分位回归
    if not clean_df.empty:
        model = QuantReg(clean_df["index_ret"], clean_df[["stock_ret"]])  # 注意这里用二维 exog
        res = model.fit(q=0.05)
        delta_cov = res.params["stock_ret"]
    else:
        delta_cov = None

    return {
        "VaR_95": float(var_95),
        "MES_95": float(mes),
        "Delta_CoVaR": None if delta_cov is None else float(delta_cov)
    }

