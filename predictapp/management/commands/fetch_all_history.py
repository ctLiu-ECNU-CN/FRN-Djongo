from django.core.management.base import BaseCommand
from dataloader.models import StockBase
from dataloader.services.fetch_history import fetch_and_update_history


class Command(BaseCommand):
    help = "抓取所有股票的历史行情数据"

    def handle(self, *args, **options):
        stocks = StockBase.objects.all()
        for stock in stocks:
            fetch_and_update_history(stock.symbol)
