from django.urls import path
from .views import predict_view, stock_base_view, historical_macro_risk_view, unified_risk_view

urlpatterns = [
    path('predict/', predict_view, name='predict'),
    path('stock_base/', stock_base_view, name='stock_base'),
    path('unified_risk/',unified_risk_view, name='unified_risk'),
    path('historical_macro_risk/', historical_macro_risk_view, name='historical_macro_risk'),
]
