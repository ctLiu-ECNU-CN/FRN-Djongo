from datetime import datetime, timedelta

from django.test import RequestFactory

from .dto import StockHistory
from types import SimpleNamespace

from django.views.decorators.csrf import csrf_exempt
import json

from .service.predict_csv import predict_csv, save_preds_aligned_move_last_to_pos

import os
import json
import torch
import pandas as pd
import numpy as np
import akshare as ak
from django.http import JsonResponse
from statsmodels.regression.quantile_regression import QuantReg

from .exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from .data_provider.data_factory import data_provider

import pandas as pd
import numpy as np



# views.py
from django.http import JsonResponse
from django.db.models import Q
from .dto import StockBase
from django.core.paginator import Paginator
#启动方法: python manage.py runserver 0.0.0.0:8000

# 整合后的信息输出,包含历史值和预测值

@csrf_exempt
def unified_risk_view(request):
    if request.method != "POST":
        return JsonResponse({"error": "Only POST allowed"}, status=405)

    try:
        body = json.loads(request.body)
        stock_code = body.get("stock_code")
        model_name = body.get("model_name", "TimesNet")
    except Exception:
        return JsonResponse({"error": "Invalid JSON body"}, status=400)

    if not stock_code:
        return JsonResponse({"error": "stock_code is required"}, status=400)

    # -----------------------
    # 1. 历史风险
    # -----------------------
    end_date = datetime.today().date()
    start_date = end_date - timedelta(days=365)

    qs = (
        StockHistory.objects
        .filter(symbol=stock_code, date__gte=start_date.strftime("%Y%m%d"), date__lte=end_date.strftime("%Y%m%d"))
        .order_by("date")
    )

    if not qs.exists():
        return JsonResponse({"error": f"No historical data found for {stock_code}"}, status=404)

    hist_df = pd.DataFrame(list(qs.values(
        "date", "open", "high", "low", "close", "volume", "amount", "turnover"
    )))

    hist_df = hist_df.dropna(subset=['date'])
    hist_df = hist_df[hist_df['date'].str.match(r'^\d{8}$')]
    if hist_df.empty:
        return JsonResponse({"error": "Historical data date column cannot be parsed"}, status=400)

    hist_df['date'] = pd.to_datetime(hist_df['date'], format='%Y%m%d')
    historical_risk = financial_macro_risk(hist_df)

    # -----------------------
    # 2. 调用 predict_view 获取预测 risk2
    # -----------------------
    # 使用 RequestFactory 构造一个内部 POST 请求
    factory = RequestFactory()
    internal_request = factory.post(
        '/predict_view/',
        data=json.dumps({"stock_code": stock_code, "model_name": model_name}),
        content_type='application/json'
    )
    response = predict_view(internal_request)
    response_data = json.loads(response.content)

    # 只保留 risk2，保证格式与 historical_risk 一致
    future_risk = response_data.get("risk2", [])

    # -----------------------
    # 3. 返回统一 JSON
    # -----------------------
    return JsonResponse({
        "stock_code": stock_code,
        "model_name": model_name,
        "historical_risk": historical_risk,
        "future_risk": future_risk
    }, json_dumps_params={"ensure_ascii": False})

# 查询历史值接口
def historical_macro_risk_view(request):
    if request.method != "GET":
        return JsonResponse({"error": "Only GET allowed"}, status=405)

    stock_code = request.GET.get("stock_code", "").strip()
    if not stock_code:
        return JsonResponse({"error": "stock_code parameter is required"}, status=400)

    # 1. 获取最近一年数据
    end_date = datetime.today().date()
    start_date = end_date - timedelta(days=365)

    qs = (
        StockHistory.objects
        .filter(symbol=stock_code, date__gte=start_date.strftime("%Y%m%d"), date__lte=end_date.strftime("%Y%m%d"))
        .order_by("date")
    )

    if not qs.exists():
        return JsonResponse({"error": f"No historical data found for {stock_code}"}, status=404)

    df = pd.DataFrame(list(qs.values("date", "open", "high", "low", "close", "volume", "amount", "turnover")))
    if df.empty:
        return JsonResponse({"error": f"No historical data available for {stock_code}"}, status=404)

    # 格式化日期
    df['date'] = pd.to_datetime(df['date'], format="%Y%m%d").dt.strftime("%Y-%m-%d")

    # 2. 调用宏观风险计算函数
    risk_list = financial_macro_risk(df)

    return JsonResponse({
        "stock_code": stock_code,
        "risk_history": risk_list
    })


# 查询股票列表
def stock_base_view(request):
    """
    股票基础信息查询接口
    GET 参数:
    - query: 模糊查询关键字，可匹配 symbol 或 name
    - page: 页码（可选）
    - page_size: 每页条数（可选，默认500）
    """
    if request.method != "GET":
        return JsonResponse({"error": "Only GET allowed"}, status=405)

    query = request.GET.get("query", "").strip()

    if query:
        qs = StockBase.objects.filter(
            Q(symbol__icontains=query) | Q(name__icontains=query)
        ).order_by("symbol")
    else:
        qs = StockBase.objects.all().order_by("symbol")


    # 构造 JSON
    results = list(qs.values("symbol", "code", "name", "sector_label", "last_date"))

    return JsonResponse({"count": len(results), "results": results})





def financial_macro_risk(pred_df: pd.DataFrame, market_df: pd.DataFrame = None) -> list:
    """
    基于预测数据计算每日宏观风险指数
    输入:
        pred_df: 预测数据, DataFrame, 包含 ['date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'turnover']
        market_df: 可选, 市场指数数据, DataFrame, 包含 ['date', 'close']
    输出:
        每日风险指标列表, 每个元素包含 {"date": ..., "macro_risk": ..., "beta": ..., "crowding": ..., "liquidity": ...}
    """

    results = []

    # 计算每日收益率
    pred_df = pred_df.copy()
    pred_df['ret'] = pred_df['close'].pct_change().fillna(0.0)

    # 如果提供了市场数据, 计算系统性风险 β
    if market_df is not None:
        market_df = market_df.set_index('date')
        market_df['market_ret'] = market_df['close'].pct_change().fillna(0.0)
        # 对齐日期
        merged = pd.merge(pred_df, market_df[['market_ret']], left_on='date', right_index=True, how='left')
        merged['market_ret'] = merged['market_ret'].fillna(0.0)
    else:
        # 没有市场数据, 用 rolling 估算 beta 为 1
        merged = pred_df.copy()
        merged['market_ret'] = merged['ret']

    # 逐日计算风险指标
    window = 5  # 5日滚动窗口计算
    for i in range(len(merged)):
        row = merged.iloc[i]

        # 系统性风险 beta
        start = max(0, i - window + 1)
        y = merged['ret'].iloc[start:i+1].values
        x = merged['market_ret'].iloc[start:i+1].values
        if np.std(x) > 1e-6:
            beta = np.cov(y, x)[0,1] / np.var(x)
        else:
            beta = 1.0

        # 资金拥挤度: 当日成交量与过去窗口平均成交量的比值
        avg_vol = merged['volume'].iloc[start:i+1].mean()
        crowding = row['volume'] / (avg_vol + 1e-6)

        # 流动性风险: 当日成交额 / 成交量 (price impact proxy)
        liquidity = row['amount'] / (row['volume'] + 1e-6)

        # 综合宏观风险指数 (权重可调)
        macro_risk = 0.4 * abs(beta) + 0.3 * crowding + 0.3 * liquidity

        results.append({
            "date": row['date'],
            "macro_risk": round(float(macro_risk), 4), # 宏观风险指数：将三者加权合成，权重可根据实际需求调整。
            "beta": round(float(beta), 4), # 系统性风险 β：用预测股票收益与市场指数收益的滚动窗口协方差除以市场方差估算，体现股票随市场波动的敏感性。
            "crowding": round(float(crowding), 4),# 资金拥挤度：用当日成交量 / 最近 N 日平均成交量，反映市场资金流集中度。
            "liquidity": round(float(liquidity), 4)# 流动性风险：成交额 / 成交量，成交额大但量小可能意味着价格易受冲击
        })

    return results

# 宏观层面的分析(风险指数计算)
def macro_risk_analysis(pred_df: pd.DataFrame) -> list:
    """
    基于预测数据的逐日宏观风险分析
    输入:
        pred_df: 包含日期, open, high, low, close, volume, amount, turnover 的DataFrame
    输出:
        每日风险指标列表, 每个元素包含 {"date": ..., "macro_risk": ...}
    """

    results = []

    # 简单的逐日风险计算: 使用价格波动 + 成交量变化来估计风险
    for i in range(len(pred_df)):
        row = pred_df.iloc[i]

        # 价格波动率 (当日 high-low 与收盘价的比值)
        price_volatility = (row["high"] - row["low"]) / (row["close"] + 1e-6)

        # 资金流动性风险 (volume / amount 的波动率)
        capital_flow_risk = (row["volume"] / (row["amount"] + 1e-6))

        # 成交率风险 (直接用 turnover)
        turnover_risk = row["turnover"]

        # 宏观风险综合 (你可以调整权重)
        macro_risk = (
            0.4 * price_volatility +
            0.3 * capital_flow_risk +
            0.3 * turnover_risk
        )

        results.append({
            "date": row["date"],
            "macro_risk": round(float(macro_risk), 4)
        })

    return results
def run_risk_analysis_on_preds(df_pred, stock_col="stock_close", index_code="sh000300"):
    """对预测结果做风险分析"""
    df = df_pred.copy()
    df["stock_ret"] = df[stock_col].pct_change()
    df = df.dropna()

    # 获取指数数据（对齐预测区间）
    index_df = ak.stock_zh_index_daily(symbol=index_code).reset_index()
    index_df["date"] = pd.to_datetime(index_df["date"])
    mask = (index_df["date"] >= df["date"].min()) & (index_df["date"] <= df["date"].max())
    index_df = index_df.loc[mask, ["date", "close"]].rename(columns={"close": "index_close"})

    merged = pd.merge(df, index_df, on="date", how="inner")
    merged["index_ret"] = merged["index_close"].pct_change()
    merged = merged.dropna()

    results = []
    for _, row in merged.iterrows():
        sub_df = merged.loc[:row.name]

        # VaR
        var_95 = np.percentile(sub_df["stock_ret"], 5)

        # MES
        threshold = np.percentile(sub_df["index_ret"], 5)
        mes = sub_df.loc[sub_df["index_ret"] <= threshold, "stock_ret"].mean()

        # ΔCoVaR
        clean_df = sub_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["stock_ret", "index_ret"])
        if not clean_df.empty:
            model = QuantReg(clean_df["index_ret"], clean_df[["stock_ret"]])
            res = model.fit(q=0.05)
            delta_cov = res.params["stock_ret"]
        else:
            delta_cov = None

        results.append({
            "date": row["date"].strftime("%Y-%m-%d"),
            "VaR_95": float(var_95),
            "MES_95": float(mes),
            "Delta_CoVaR": None if delta_cov is None else float(delta_cov)
        })

    return results

def make_args(tmp_csv, model_name):
    """构造完整的 args 对象，兼容 predict_csv"""
    return SimpleNamespace(
        # basic config
        task_name='long_term_forecast',
        is_training=0,
        model_id='test',
        model=model_name,

        # data loader
        data='custom',
        root_path=os.path.dirname(tmp_csv),
        data_path=os.path.basename(tmp_csv),
        features='M',
        target='close',
        freq='h',
        checkpoints='./checkpoints/',

        # forecasting task
        seq_len=24,
        label_len=12,
        pred_len=24,
        seasonal_patterns='Monthly',
        inverse=False,

        # inputation / anomaly / model define / optimization
        mask_rate=0.25,
        anomaly_ratio=0.25,
        expand=2,
        d_conv=4,
        top_k=5,
        num_kernels=6,
        enc_in=7,
        dec_in=7,
        c_out=7,
        d_model=128,
        n_heads=8,
        e_layers=2,
        d_layers=1,
        d_ff=1024,
        moving_avg=25,
        factor=1,
        distil=True,
        dropout=0.1,
        embed='timeF',
        activation='gelu',
        channel_independence=1,
        decomp_method='moving_avg',
        use_norm=1,
        down_sampling_layers=0,
        down_sampling_window=1,
        down_sampling_method=None,
        seg_len=96,
        num_workers=0,
        itr=1,
        train_epochs=10,
        batch_size=16,
        patience=3,
        learning_rate=0.0001,
        des='test',
        loss='MSE',
        lradj='type1',
        use_amp=False,
        use_gpu=True,
        gpu=0,
        gpu_type='cuda',
        use_multi_gpu=False,
        devices='0',
        p_hidden_dims=[128,128],
        p_hidden_layers=2,
        use_dtw=False,
        augmentation_ratio=0,
        seed=2,
        jitter=False,
        scaling=False,
        permutation=False,
        randompermutation=False,
        magwarp=False,
        timewarp=False,
        windowslice=False,
        windowwarp=False,
        rotation=False,
        spawner=False,
        dtwwarp=False,
        shapedtwwarp=False,
        wdba=False,
        discdtw=False,
        discsdtw=False,
        extra_tag='',
        patch_len=16,
    )


@csrf_exempt
def predict_view(request):
    if request.method != "POST":
        return JsonResponse({"error": "Only POST allowed"}, status=405)

    try:
        data = json.loads(request.body.decode("utf-8"))
        stock_code = data.get("stock_code")
        model_name = data.get("model_name", "TimesNet")

        if not stock_code:
            return JsonResponse({"error": "stock_code is required"}, status=400)

        # 1. 获取最近一年数据
        end_date = datetime.today().date()
        start_date = end_date - timedelta(days=365)

        qs = (
            StockHistory.objects
            .filter(symbol=stock_code, date__gte=start_date.strftime("%Y%m%d"), date__lte=end_date.strftime("%Y%m%d"))
            .order_by("date")
        )

        if not qs.exists():
            return JsonResponse({"error": f"No data found for {stock_code}"}, status=404)

        df = pd.DataFrame(list(qs.values(
            "date", "open", "high", "low", "close", "volume", "amount", "turnover"
        )))
        if df.empty:
            return JsonResponse({"error": f"No data available in the date range for {stock_code}"}, status=404)

        df = df.sort_values("date")

        # 保存临时 CSV 文件
        app_dir = os.path.dirname(os.path.abspath(__file__))
        tmp_csv = os.path.join(app_dir, f"tmp_{stock_code}.csv")
        os.makedirs(os.path.dirname(tmp_csv) or ".", exist_ok=True)
        df.to_csv(tmp_csv, index=False)

        # 2. 模型 checkpoint 和结果路径
        checkpoint = os.path.join(app_dir, "checkpoints", model_name, "checkpoint.pth")
        save_npy = os.path.join(app_dir, "results", f"{stock_code}_preds.npy")
        save_csv = os.path.join(app_dir, "results", f"{stock_code}_preds_aligned.csv")

        # 构造 args
        args = make_args(tmp_csv, model_name)

        # 3. 调用预测
        preds, dataset = predict_csv(args, tmp_csv, checkpoint_path=checkpoint, save_npy_path=save_npy)

        # 4. 保存 CSV（最后一个时间点预测 + 调整列顺序）
        save_preds_aligned_move_last_to_pos(preds, tmp_csv, save_csv)

        # 5. 返回 JSON
        pred_df = pd.read_csv(save_csv)
        # 风险分析1 (主体风险)
        risk_results = macro_risk_analysis(pred_df)

        # 风险分析2 (β风险,流动性风险,...)
        risk2_results = financial_macro_risk(pred_df)

        return JsonResponse({
            "stock_code": stock_code,
            "model": model_name,
            "predictions": pred_df.to_dict(orient="records"),
            "risk": risk_results,
            "risk2": risk2_results,
        })


    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)