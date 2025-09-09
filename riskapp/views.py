# Create your views here.
from django.http import JsonResponse
from riskapp.services.analysis import run_risk_analysis

def risk_view(request):
    result = run_risk_analysis("600519", "sh000300")
    return JsonResponse(result)
