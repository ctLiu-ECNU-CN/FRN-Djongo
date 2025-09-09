import akshare as ak
from datetime import datetime, timedelta
from dataloader.models import StockBase, StockHistory

import time
import random

def fetch_and_update_history(symbol: str):
    """
    根据 stock_base 的 last_date 抓取股票历史数据，并更新数据库
    """
    try:
        stock = StockBase.objects.get(symbol=symbol)
    except StockBase.DoesNotExist:
        print(f"[ERROR] {symbol} 不存在 stock_base")
        return

    # 处理起始日期
    if stock.last_date:
        start_date = (datetime.strptime(stock.last_date, "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d")
    else:
        start_date = "20000101"

    end_date = datetime.today().strftime("%Y%m%d")

    if start_date > end_date:
        print(f"[INFO] {symbol} 已是最新数据，无需更新")
        return

    print(f"[INFO] 获取 {symbol} 数据: {start_date} -> {end_date}")

    # 调用 akshare
    try:
        df = ak.stock_zh_a_daily(symbol=symbol, start_date=start_date, end_date=end_date, adjust="qfq")
    except Exception as e:
        print(f"[ERROR] {symbol} 获取失败: {e}")
        return

    if df.empty:
        print(f"[INFO] {symbol} 在 {start_date} ~ {end_date} 无数据")
        return

    # 插入数据库
    records = []
    for _, row in df.iterrows():
        record = StockHistory(
            symbol=symbol,
            date=row["date"].strftime("%Y%m%d"),  # 转换日期
            open=row["open"],
            high=row["high"],
            low=row["low"],
            close=row["close"],
            volume=row["volume"],
            amount=row["amount"],
            outstanding_share=row.get("outstanding_share", None),
            turnover=row.get("turnover", None)
        )
        records.append(record)

    StockHistory.objects.bulk_create(records, ignore_conflicts=True)

    # 更新 stock_base.last_date
    max_date = df["date"].max().strftime("%Y%m%d")
    stock.last_date = max_date
    stock.save()

    print(f"[SUCCESS] {symbol} 数据更新到 {max_date}")

    # 🔹 随机休眠，避免请求过快
    sleep_time = random.uniform(1.0, 1.2)  # 1~1.2 秒随机
    print(f"[INFO] 等待 {sleep_time:.2f} 秒后继续下一个请求")
    time.sleep(sleep_time)
