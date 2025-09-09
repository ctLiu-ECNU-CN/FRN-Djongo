from django.core.management.base import BaseCommand
from dataloader.models import StockBase, StockHistory
import akshare as ak
from datetime import datetime

class Command(BaseCommand):
    help = "测试抓取一个股票的历史行情并更新数据库"

    def handle(self, *args, **options):
        # 选一只股票
        stock = StockBase.objects.first()
        if not stock:
            self.stdout.write(self.style.ERROR("⚠️ StockBase 里还没有股票，请先插入一条数据"))
            return

        self.stdout.write(self.style.SUCCESS(f"开始抓取 {stock.symbol} 的数据..."))

        # 确定时间范围
        start_date = stock.last_date or "20000101"
        start_date = str(int(start_date) + 1) if stock.last_date else start_date
        end_date = datetime.today().strftime("%Y%m%d")

        # 抓取数据
        df = ak.stock_zh_a_daily(
            symbol=stock.symbol,
            start_date=start_date,
            end_date=end_date,
            adjust="qfq"
        )

        if df.empty:
            self.stdout.write(self.style.WARNING("没有新数据"))
            return

        # 写入数据库
        new_records = 0
        for _, row in df.iterrows():
            obj, created = StockHistory.objects.get_or_create(
                symbol=stock.symbol,
                date=row["date"].strftime("%Y%m%d"),
                defaults={
                    "open": row["open"],
                    "high": row["high"],
                    "low": row["low"],
                    "close": row["close"],
                    "volume": row["volume"],
                    "amount": row["amount"],
                    "outstanding_share": row.get("outstanding_share"),
                    "turnover": row.get("turnover"),
                },
            )
            if created:
                new_records += 1

        # 更新 last_date
        stock.last_date = end_date
        stock.save()

        self.stdout.write(self.style.SUCCESS(f"✅ 更新完成: 新增 {new_records} 条数据, 已更新 last_date={end_date}"))
