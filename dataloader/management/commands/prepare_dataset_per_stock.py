# dataloader/management/commands/prepare_dataset_per_stock.py
import os
from datetime import datetime, timedelta
import pandas as pd
from django.core.management.base import BaseCommand
from django.db.models import Value
from django.db import transaction

from dataloader.models import StockHistory, StockBase  # 确保你的 app 和模型路径正确

DEFAULT_SYMBOLS = [
    "sh600519",  # 贵州茅台
    "sh600036",  # 招商银行
    "sh601318",  # 中国平安
    "sh600030",  # 中信证券
    "sz000100",  # TCL 科技
    "sz002415",  # 海康威视
    "sz002594",  # 比亚迪
    "sz000768",  # 中航西飞
    "sz000651",  # 格力电器
    "sh600276",  # 恒瑞医药
]

class Command(BaseCommand):
    help = (
        "为每只股票导出一个 CSV（最近 N 天，默认 365 天）。"
        "列顺序：date,open,high,low,close,volume,amount,turnover；文件名：{symbol}.csv"
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--symbols",
            type=str,
            default="",
            help="逗号分隔的股票代码列表，如 600519,600036；留空则使用默认的 10 只或 --use-all",
        )
        parser.add_argument(
            "--use-all",
            action="store_true",
            help="使用数据库中所有有历史数据的股票",
        )
        parser.add_argument(
            "--days",
            type=int,
            default=365,
            help="导出最近 N 天的数据，默认 365",
        )
        parser.add_argument(
            "--outdir",
            type=str,
            default="data/tslib",
            help="输出目录，默认 data/tslib",
        )
        parser.add_argument(
            "--overwrite",
            action="store_true",
            help="若目标文件已存在则覆盖（默认不覆盖，跳过）",
        )

    @transaction.atomic
    def handle(self, *args, **options):
        days = options["days"]
        outdir = options["outdir"]
        overwrite = options["overwrite"]

        # 解析股票集合
        if options["use_all"]:
            symbols = (
                StockHistory.objects.values_list("symbol", flat=True)
                .distinct()
                .order_by("symbol")
            )
            symbols = list(symbols)
            if not symbols:
                self.stdout.write(self.style.ERROR("数据库中未找到任何历史数据的股票"))
                return
            self.stdout.write(self.style.WARNING(f"使用数据库全部股票，共 {len(symbols)} 只"))
        else:
            if options["symbols"].strip():
                symbols = [s.strip() for s in options["symbols"].split(",") if s.strip()]
            else:
                symbols = DEFAULT_SYMBOLS
                self.stdout.write(self.style.WARNING(f"使用默认股票列表：{symbols}"))

        # 时间范围
        end_date = datetime.today().date()
        start_date = end_date - timedelta(days=days)
        start_key = start_date.strftime("%Y%m%d")
        end_key = end_date.strftime("%Y%m%d")

        # 输出目录
        os.makedirs(outdir, exist_ok=True)

        # 导出每只股票
        exported, skipped, empty = 0, 0, 0
        for sym in symbols:
            outfile = os.path.join(outdir, f"{sym}.csv")
            if os.path.exists(outfile) and not overwrite:
                skipped += 1
                self.stdout.write(self.style.NOTICE(f"[SKIP] {sym} 已存在 {outfile}"))
                continue

            qs = (
                StockHistory.objects.filter(
                    symbol=sym,
                    date__gte=start_key,
                    date__lte=end_key,
                )
                .order_by("date")
                .values(
                    "date",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "amount",
                    "turnover",
                )
            )
            df = pd.DataFrame(list(qs))
            if df.empty:
                empty += 1
                self.stdout.write(self.style.WARNING(f"[WARN] {sym} 最近 {days} 天无数据"))
                continue

            # 转换日期 -> date(YYYY-MM-DD)
            df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
            df.drop(columns=["date"], inplace=True)

            # 确保列顺序和命名
            # 有些库/表字段可能缺失 amount/turnover，使用 reindex 保证列存在
            wanted_cols = ["date", "open", "high", "low", "close", "volume", "amount", "turnover"]
            df = df.reindex(columns=wanted_cols)

            # 排序以防万一
            df = df.sort_values("date")

            # 保存
            df.to_csv(outfile, index=False, encoding="utf-8")
            exported += 1
            self.stdout.write(self.style.SUCCESS(f"[OK] {sym} -> {outfile} ({len(df)} 行)"))

        self.stdout.write(self.style.SUCCESS(
            f"完成：导出 {exported} 只，已存在跳过 {skipped} 只，无数据 {empty} 只；目录：{outdir}"
        ))
