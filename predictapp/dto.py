from django.db import models

# Create your models here.
from django.db import models


class StockBase(models.Model):
    symbol = models.CharField(max_length=20, primary_key=True)
    code = models.BigIntegerField(null=True, blank=True)
    name = models.CharField(max_length=50, null=True, blank=True)
    sector_label = models.CharField(max_length=50, null=True, blank=True)
    last_date = models.CharField(max_length=20, null=True, blank=True)  # YYYYMMDD
    class Meta:
        db_table = "stock_base"  # 指定真实的数据库表名

    def __str__(self):
        return f"{self.symbol} - {self.name}"


class StockHistory(models.Model):
    symbol = models.CharField(max_length=20)
    date = models.CharField(max_length=20)  # YYYYMMDD
    open = models.FloatField()
    high = models.FloatField()
    low = models.FloatField()
    close = models.FloatField()
    volume = models.FloatField()
    amount = models.FloatField()
    outstanding_share = models.FloatField(null=True, blank=True)
    turnover = models.FloatField(null=True, blank=True)

    class Meta:
        db_table = "stock_history"
        unique_together = ("symbol", "date")  # 防止重复写入
