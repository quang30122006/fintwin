from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Union, Dict, Any
import numpy as np
import pandas as pd     
import io
from prophet import Prophet
from datetime import datetime, timedelta
import httpx
import asyncio
import os
import json
import re
import logging # Thêm thư viện logging
import math

import time
import threading
import hashlib

# Cấu hình logging tiêu chuẩn
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("backend_fintwin")

app = FastAPI()

@app.api_route("/", methods=["GET", "HEAD"])
async def serve_frontend():
    # Phục vụ giao diện web tại trang chủ
    return FileResponse("test1.html")

@app.api_route("/healthz", methods=["GET", "HEAD"])
@app.api_route("/health", methods=["GET", "HEAD"])
async def health_check():
    return {"status": "ok"}


# Cấu hình CORS để Frontend gọi được API
# FIX: allow_origins=["*"] kết hợp allow_credentials=True là cấu hình KHÔNG AN TOÀN —
# theo spec CORS, khi origin là "*" thì trình duyệt/Starlette sẽ phản chiếu (reflect)
# lại đúng Origin header của request kèm credentials, tức là thực chất cho phép MỌI
# origin gửi kèm cookie/credentials. App này xác thực bằng password/API key trong body
# (không dùng cookie phiên), nên không cần allow_credentials.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================================
# 0. API CHỈ SỐ VĨ MÔ / NGOẠI HỐI (Proxy phía Server)
# =====================================================================
# TRƯỚC ĐÂY: frontend gọi thẳng World Bank API qua 2 CORS proxy công cộng
# miễn phí (corsproxy.io, allorigins.win). Hai proxy này thường xuyên bị
# rate-limit/chặn vì bị lạm dụng quá nhiều -> chỉ số World Bank hay bị rơi
# về mặc định dù bản thân World Bank API và mạng của người dùng đều ổn.
#
# SỬA: để chính backend của mình gọi World Bank API (server gọi server thì
# không bị CORS chi phối — CORS chỉ áp dụng cho trình duyệt), rồi trả kết
# quả gộp cho frontend. Không cần proxy công cộng nào nữa, đáng tin cậy hơn
# hẳn vì mình toàn quyền kiểm soát, dễ debug khi lỗi (log ngay trên server).
# =====================================================================
async def _fetch_worldbank(client: httpx.AsyncClient, indicator: str, country: str = "VN"):
    url = f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}?format=json&mrnev=1"
    try:
        res = await client.get(url, timeout=8.0)
        res.raise_for_status()
        j = res.json()
        if j and len(j) > 1 and j[1] and j[1][0] and j[1][0].get("value") is not None:
            return j[1][0]
    except Exception as e:
        # Thay print bằng logger
        logger.warning(f"World Bank API lỗi ({indicator}/{country}): {e}")
    return None

@app.get("/api/macro_indicators")
async def get_macro_indicators():
    async with httpx.AsyncClient() as client:
        cpi, lend, dep, us_cpi = None, None, None, None
        try:
            cpi, lend, dep, us_cpi = await asyncio.gather(
                _fetch_worldbank(client, "FP.CPI.TOTL.ZG", "VN"),
                _fetch_worldbank(client, "FR.INR.LEND", "VN"),
                _fetch_worldbank(client, "FR.INR.DPST", "VN"),
                _fetch_worldbank(client, "FP.CPI.TOTL.ZG", "US"),
            )
        except Exception as e:
            logger.error(f"Lỗi khi lấy dữ liệu World Bank: {e}", exc_info=True)

        forex_data = None
        try:
            forex_res = await client.get("https://open.er-api.com/v6/latest/USD", timeout=8.0)
            forex_res.raise_for_status()
            forex_data = forex_res.json()
        except Exception as e:
            logger.error(f"Lỗi API ngoại hối (ExRate): {e}", exc_info=True)

    live = {
        "inflation": cpi is not None,
        "lendingRate": lend is not None,
        "depositRate": dep is not None,
        "usInflation": us_cpi is not None,
        "forex": bool(forex_data and forex_data.get("rates")),
    }
    # ... (Giữ nguyên phần return bên dưới)
    return {
        "inflation": round(cpi["value"], 2) if cpi else None,
        "lendingRate": round(lend["value"], 2) if lend else None,
        "depositRate": round(dep["value"], 2) if dep else None,
        "usInflation": round(us_cpi["value"], 2) if us_cpi else None,
        "usdToVnd": round(forex_data["rates"]["VND"]) if live["forex"] and "VND" in forex_data["rates"] else None,
        "eurToUsd": round((1 / forex_data["rates"]["EUR"]) * 10000) / 10000 if live["forex"] and "EUR" in forex_data["rates"] else None,
        "year": cpi["date"] if cpi else None,
        "liveFields": live,
        "anyLive": any(live.values()),
    }

# =====================================================================
# 1. API DỰ BÁO DÒNG TIỀN
# =====================================================================
# THIẾT KẾ LẠI: Trước đây API này tự sinh 24 tháng "lịch sử" bằng nhiễu
# ngẫu nhiên quanh income/expense hiện tại rồi fit Prophet lên đó. Prophet
# học pattern (trend/seasonality) từ dữ liệu quá khứ THẬT — fit nó lên dữ
# liệu tự bịa sẽ cho ra trend/seasonality giả, kèm khoảng tin cậy trông rất
# "khoa học" nhưng vô nghĩa vì dựa trên số ngẫu nhiên do chính server tạo ra.
#
# Cách xử lý đúng:
#   - Nếu người dùng có đủ lịch sử giao dịch THẬT (>= MIN_MONTHS_FOR_TREND
#     tháng) -> dùng Prophet trên dữ liệu thật đó. Chỉ bật yearly_seasonality
#     khi có >= 12 tháng dữ liệu (chưa đủ 1 chu kỳ năm thì không có cơ sở
#     khẳng định có mùa vụ).
#   - Nếu KHÔNG đủ dữ liệu thật (đúng tình trạng hiện tại của app, vì
#     frontend chưa lưu lịch sử giao dịch theo tháng) -> KHÔNG dùng Prophet.
#     Thay bằng chiếu tuyến tính minh bạch dựa trên giả định người dùng có
#     thể chỉnh (tăng trưởng thu nhập kỳ vọng, lạm phát) + khoảng bất định
#     nới rộng dần theo thời gian một cách trung thực, không giả vờ là suy ra
#     từ dữ liệu lịch sử.
#   - Response luôn trả kèm "method" và "note" để frontend hiển thị đúng độ
#     tin cậy của con số cho người dùng, tránh gây cảm giác tin cậy sai.
# =====================================================================

MIN_MONTHS_FOR_TREND = 6     # Dưới mức này: không đủ cơ sở để suy ra xu hướng, dùng chiếu tuyến tính
MIN_MONTHS_FOR_SEASONALITY = 12  # Dưới 1 năm dữ liệu: không bật yearly_seasonality

class MonthlyHistoryPoint(BaseModel):
    date: str      # định dạng "YYYY-MM", ví dụ "2026-03"
    income: float
    expense: float

class ForecastInput(BaseModel):
    income: float
    expense: float
    months_to_forecast: int = Field(default=12, ge=1, le=36)  # Tối đa 3 năm dự báo — ngăn vòng lặp Prophet quá nặng
    historical_data: Optional[List[MonthlyHistoryPoint]] = None
    # Giả định dùng khi KHÔNG có đủ lịch sử thật (chiếu tuyến tính minh bạch)
    expected_annual_income_growth: float = 0.0   # người dùng tự ước tính, ví dụ tăng lương kỳ vọng
    annual_inflation_rate: float = 0.04           # mặc định khớp lạm phát VN hiện hành

@app.post("/api/forecast")
def forecast_cashflow(data: ForecastInput):
    has_real_history = data.historical_data is not None and len(data.historical_data) >= MIN_MONTHS_FOR_TREND

    if has_real_history:
        # ---- Nhánh 1: đủ dữ liệu thật -> dùng Prophet trên dữ liệu thật ----
        records = sorted(data.historical_data, key=lambda h: h.date)
        df = pd.DataFrame({
            "ds": [pd.to_datetime(h.date) for h in records],
            "y": [h.income - h.expense for h in records],
        })

        use_seasonality = len(df) >= MIN_MONTHS_FOR_SEASONALITY
        m = Prophet(yearly_seasonality=use_seasonality, weekly_seasonality=False, daily_seasonality=False)
        m.fit(df)

        future = m.make_future_dataframe(periods=data.months_to_forecast, freq='MS')
        forecast = m.predict(future)
        future_forecast = forecast.tail(data.months_to_forecast)

        result = []
        for _, row in future_forecast.iterrows():
            result.append({
                "month": row['ds'].strftime("T%m/%Y"),
                "predicted_cashflow": round(row['yhat'], 0),
                "lower_bound": round(row['yhat_lower'], 0),
                "upper_bound": round(row['yhat_upper'], 0)
            })

        return {
            "forecast": result,
            "method": "prophet_historical",
            "months_of_history_used": len(df),
            "note": f"Dự báo dựa trên {len(df)} tháng lịch sử giao dịch thật của bạn."
        }

    # ---- Nhánh 2: chưa đủ dữ liệu thật -> chiếu tuyến tính minh bạch ----
    today = datetime.today()
    months = np.arange(1, data.months_to_forecast + 1)

    income_growth_monthly = data.expected_annual_income_growth / 12
    expense_growth_monthly = data.annual_inflation_rate / 12

    projected_income = data.income * (1 + income_growth_monthly) ** months
    projected_expense = data.expense * (1 + expense_growth_monthly) ** months
    base_cashflow = projected_income - projected_expense

    # Khoảng bất định nới rộng dần theo thời gian (căn cứ vào chính quy mô thu/chi,
    # KHÔNG dựa trên "phương sai" suy ra từ dữ liệu bịa như bản cũ)
    uncertainty_pct = 0.05 + 0.015 * months  # +1.5%/tháng, phản ánh dự báo càng xa càng kém chắc chắn
    band_width = uncertainty_pct * (projected_income + projected_expense) / 2

    result = []
    for i in range(data.months_to_forecast):
        month_date = today + timedelta(days=30 * (i + 1))
        result.append({
            "month": month_date.strftime("T%m/%Y"),
            "predicted_cashflow": round(base_cashflow[i], 0),
            "lower_bound": round(base_cashflow[i] - band_width[i], 0),
            "upper_bound": round(base_cashflow[i] + band_width[i], 0)
        })

    return {
        "forecast": result,
        "method": "simple_projection",
        "months_of_history_used": 0,
        "note": (
            "Chưa có đủ lịch sử giao dịch thật (cần tối thiểu "
            f"{MIN_MONTHS_FOR_TREND} tháng) nên đây là ước tính dựa trên giả định "
            "tăng trưởng thu nhập và lạm phát, không phải dự báo AI học từ dữ liệu của bạn."
        )
    }


# =====================================================================
# 2. API MÔ PHỎNG ĐA DỤNG (MONTE CARLO VECTOR HÓA)
# =====================================================================
class BaseProfile(BaseModel):
    current_income: float
    current_expense: float
    current_debt_payment: float = 0.0
    emergency_fund: float
    current_networth: float

class ScenarioParams(BaseModel):
    upfront_cost: float = 0.0
    new_debt_amount: float = 0.0
    debt_interest_rate: float = 0.0
    debt_years: int = 0
    monthly_income_change: float = 0.0
    monthly_expense_change: float = 0.0
    expected_investment_return: float = 0.0
    income_loss_months: int = 0

class MacroSettings(BaseModel):
    duration_months: int = Field(default=60, ge=1, le=240)  # Tối đa 20 năm — ngăn vòng lặp NumPy 5000×N quá nặng
    inflation_rate: float = 0.04
    simulate_market_crash: bool = False
    income_volatility: float = 0.08    # Độ bất định thu nhập hàng năm (mất việc, thưởng thay đổi, freelance...)
    expense_volatility: float = 0.06   # Độ bất định chi tiêu hàng năm (chi phí phát sinh, y tế, sửa chữa...)

class UniversalScenarioInput(BaseModel):
    base_profile: BaseProfile
    scenario_params: ScenarioParams
    macro_settings: MacroSettings

@app.post("/api/simulate_universal")
def simulate_universal_scenario(data: UniversalScenarioInput):
    bp = data.base_profile
    sp = data.scenario_params
    ms = data.macro_settings
    
    num_simulations = 5000
    months = ms.duration_months if ms.duration_months > 0 else 60

    # Khởi tạo thông số vĩ mô
    inflation_monthly = ms.inflation_rate / 12
    income_growth_monthly = 0.05 / 12  
    
    time_index = np.arange(months)
    income_multiplier = (1 + income_growth_monthly) ** time_index
    expense_multiplier = (1 + inflation_monthly) ** time_index

    base_income = bp.current_income + sp.monthly_income_change
    base_expense = bp.current_expense + sp.monthly_expense_change
    
    projected_income = base_income * income_multiplier
    projected_expense = base_expense * expense_multiplier

    # ---------------------------------------------------------
    # MONTE CARLO THẬT: mỗi trong 5000 kịch bản phải khác nhau.
    # Trước đây dùng np.tile() nên toàn bộ 5000 hàng giống hệt
    # nhau -> default_rate chỉ có thể ra 0% hoặc 100%.
    # Ở đây thêm nhiễu ngẫu nhiên (log-normal, tránh giá trị âm)
    # cho từng tháng, từng kịch bản, quanh đường xu hướng cơ sở.
    # ---------------------------------------------------------
    income_vol_monthly = ms.income_volatility / np.sqrt(12)
    expense_vol_monthly = ms.expense_volatility / np.sqrt(12)

    income_shocks = np.random.normal(1.0, income_vol_monthly, (num_simulations, months))
    income_shocks = np.clip(income_shocks, 0.0, 2.5)  # thu nhập không âm, chặn trên hợp lý

    expense_shocks = np.random.normal(1.0, expense_vol_monthly, (num_simulations, months))
    expense_shocks = np.clip(expense_shocks, 0.5, 2.0)  # chi tiêu khó giảm quá sâu, có thể tăng vọt (sự cố)

    # Nếu bật mô phỏng khủng hoảng thị trường: thêm xác suất nhỏ
    # mỗi tháng xảy ra cú sốc mạnh (mất thu nhập tạm thời/chi phí đột biến)
    if ms.simulate_market_crash:
        crash_hits = np.random.random((num_simulations, months)) < 0.02  # ~2%/tháng
        income_shocks = np.where(crash_hits, income_shocks * 0.3, income_shocks)
        expense_shocks = np.where(crash_hits, expense_shocks * 1.4, expense_shocks)

    income_matrix = projected_income * income_shocks
    expense_matrix = projected_expense * expense_shocks

    # Xử lý sự kiện mất thu nhập (áp dụng sau shock, override toàn bộ giai đoạn)
    if sp.income_loss_months > 0:
        loss_months = min(sp.income_loss_months, months)
        income_matrix[:, :loss_months] = 0.0  

    # Tính toán nợ mới (xử lý riêng trường hợp lãi suất 0% — vay 0% vẫn phải
    # trả gốc đều hàng tháng, trước đây bị bỏ qua hoàn toàn nên coi như "cho không")
    new_debt_pmt = 0
    if sp.new_debt_amount > 0 and sp.debt_years > 0:
        n_months = sp.debt_years * 12
        if sp.debt_interest_rate > 0:
            r_monthly = sp.debt_interest_rate / 12
            new_debt_pmt = (sp.new_debt_amount * r_monthly) / (1 - (1 + r_monthly)**(-n_months))
        else:
            new_debt_pmt = sp.new_debt_amount / n_months

    total_debt_payment = bp.current_debt_payment + new_debt_pmt

    # Dòng tiền ròng hàng tháng (trước khi tính lời/lỗ đầu tư)
    net_cashflow_matrix = income_matrix - expense_matrix - total_debt_payment

    # ---------------------------------------------------------
    # VÁ BUG: expected_investment_return được nhận vào từ frontend nhưng
    # TRƯỚC ĐÂY chưa hề được dùng ở đâu trong công thức — dù người dùng nhập
    # kỳ vọng lợi nhuận đầu tư bao nhiêu, phần thặng dư vẫn chỉ cộng dồn bằng
    # np.cumsum() (nằm im, không sinh lời), y hệt như để trong tủ.
    #
    # Sửa: phần thặng dư hàng tháng (net_cashflow) được coi là số tiền đưa
    # vào đầu tư, cộng dồn có lãi kép (compounding) theo expected_investment_return
    # mỗi tháng. Quỹ dự phòng ban đầu (emergency_fund) KHÔNG bị đưa vào đầu tư —
    # đúng nguyên tắc tài chính cá nhân, quỹ dự phòng cần thanh khoản cao, không
    # nên đem đi đầu tư sinh lời rủi ro.
    #
    # Khi số dư đang âm (đang thâm hụt/nợ), KHÔNG áp lãi kép lên phần âm đó —
    # vì đó là thâm hụt cần bù đắp, không phải vốn đang sinh lời.
    # ---------------------------------------------------------
    r_monthly_invest = sp.expected_investment_return / 12
    invested_balance = np.zeros((num_simulations, months))
    running_balance = np.zeros(num_simulations)
    for t in range(months):
        # Chỉ phần dương mới được tính lãi kép của tháng trước
        running_balance = np.where(running_balance > 0, running_balance * (1 + r_monthly_invest), running_balance)
        running_balance = running_balance + net_cashflow_matrix[:, t]
        invested_balance[:, t] = running_balance

    cumulative_cashflow = invested_balance  # giữ tên biến cũ để phần code bên dưới không cần đổi
    # Giữ nguyên Quỹ dự phòng làm bệ phóng, trừ chi phí trả trước (nếu có), cộng thêm phần thặng dư đã sinh lời qua đầu tư
    reserve_funds = bp.emergency_fund - sp.upfront_cost + cumulative_cashflow

    # Đánh giá rủi ro vỡ nợ
    default_scenarios = np.any(reserve_funds < 0, axis=1)
    default_rate = (np.sum(default_scenarios) / num_simulations) * 100
    success_prob = 100 - default_rate

    # Dự phóng tài sản ròng
    # ---------------------------------------------------------
    # 4. ĐỊNH GIÁ TÀI SẢN RÒNG TƯƠNG LAI (PROJECTED NET WORTH)
    # ---------------------------------------------------------
    # Tính trung vị quỹ dự phòng tại MỖI THÁNG (trục 0 là các kịch bản)
    median_reserves_over_time = np.median(reserve_funds, axis=0)
    
    # ---------------------------------------------------------
    # Dư nợ còn lại theo từng tháng (liability), để trừ ra khỏi net worth.
    # TRƯỚC ĐÂY: cộng thẳng new_debt_amount vào net worth vĩnh viễn, coi khoản
    # vay như tài sản ròng tăng thêm mà không trừ nợ phải trả -> net worth ảo,
    # bị thổi phồng đúng bằng số tiền vay trong suốt vòng đời khoản vay.
    # Ở đây: net worth chỉ tăng theo phần GỐC đã trả (vốn chủ sở hữu tích lũy),
    # không tăng theo toàn bộ khoản vay.
    # ---------------------------------------------------------
    remaining_balance = np.zeros(months)
    if sp.new_debt_amount > 0 and sp.debt_years > 0:
        n_months = sp.debt_years * 12
        t = np.arange(1, months + 1)
        if sp.debt_interest_rate > 0:
            r_monthly = sp.debt_interest_rate / 12
            factor_n = (1 + r_monthly) ** n_months
            factor_t = (1 + r_monthly) ** np.minimum(t, n_months)
            remaining_balance = sp.new_debt_amount * (factor_n - factor_t) / (factor_n - 1)
        else:
            remaining_balance = sp.new_debt_amount - new_debt_pmt * np.minimum(t, n_months)
        remaining_balance = np.clip(remaining_balance, 0, None)
        # Sau khi trả hết nợ (t > n_months), dư nợ = 0
        remaining_balance[n_months:] = 0

    equity_paid_down = sp.new_debt_amount - remaining_balance  # vốn chủ sở hữu tích lũy qua trả gốc

    # Tạo quỹ đạo (mảng) tài sản ròng qua từng tháng
    # Tài sản ròng = Tài sản ròng cũ + Vốn gốc đã trả (equity tích lũy dần) + Thặng dư dòng tiền
    # (Đã bỏ cộng sp.upfront_cost và bp.emergency_fund vì chúng đã nằm trong bp.current_networth, tránh double-counting)
    cumulative_cashflow_median = np.median(cumulative_cashflow, axis=0)
    nw_trajectory = bp.current_networth + equity_paid_down + cumulative_cashflow_median
    
    # Tài sản ròng cuối kỳ: lấy điểm cuối của quỹ đạo đã tính ở trên để nhất
    # quán với trajectory (trước đây tính riêng bằng mean(), không khớp với
    # trajectory dùng median() và không cộng upfront_cost/equity_paid_down)
    projected_nw = nw_trajectory[-1]

    # Đóng gói trả về Frontend (thêm mảng trajectory)
    return {
        "analysis": {
            "projected_networth": round(projected_nw, 0),
            "trajectory": nw_trajectory.tolist() # Chuyển mảng NumPy thành mảng Python cơ bản
        },
        "simulation_results": {
            "success_probability": round(success_prob, 1)
        }
    }
# =====================================================================
# 3. API MÔ PHỎNG DOANH NGHIỆP NHỎ (SME TWIN)
# =====================================================================
class SmeBaseProfile(BaseModel):
    cash_reserve: float
    monthly_revenue: float
    cogs_percentage: float
    monthly_opex: float
    current_debt_payment: float = 0.0
    corporate_tax_rate: float = 0.20

class SmeScenarioParams(BaseModel):
    expansion_capex: float = 0.0
    new_loan_amount: float = 0.0
    loan_interest_rate: float = 0.0
    loan_years: int = 0
    expected_revenue_growth: float = 0.0
    expected_opex_increase: float = 0.0

class SmeMacroSettings(BaseModel):
    duration_months: int = Field(default=60, ge=1, le=240)  # Tối đa 20 năm
    market_volatility: float = 0.15
    inflation_rate: float = 0.04

class SmeScenarioInput(BaseModel):
    base_profile: SmeBaseProfile
    scenario_params: SmeScenarioParams
    macro_settings: SmeMacroSettings

@app.post("/api/simulate_sme")
def simulate_sme_scenario(data: SmeScenarioInput):
    bp = data.base_profile
    sp = data.scenario_params
    ms = data.macro_settings
    
    num_simulations = 5000
    months = ms.duration_months if ms.duration_months > 0 else 60

    inflation_monthly = ms.inflation_rate / 12
    volatility_monthly = ms.market_volatility / np.sqrt(12) 
    
    time_index = np.arange(months)
    
    # FIX: expected_revenue_growth là mức tăng TUYỆT ĐỐI MỖI THÁNG (xem suggested_scenario_params
    # ở /api/upload_sme_excel — tính từ avg_abs_revenue_growth, tức độ dốc/tháng của dữ liệu thật).
    # TRƯỚC ĐÂY: cộng đúng 1 lần vào base_revenue rồi giữ PHẲNG suốt toàn bộ kỳ mô phỏng (base_revenue
    # là scalar, không nhân với time_index) — trong khi OPEX bên dưới vẫn tăng đều theo lạm phát mỗi
    # tháng. Kết quả: xác suất phá sản bị thổi phồng sai cho các công ty đang tăng trưởng thật, vì chi
    # phí tăng nhưng doanh thu bị đóng băng giả tạo. SỬA: nhân growth với time_index để doanh thu tăng
    # tuyến tính theo từng tháng, đúng với ý nghĩa "tăng tuyệt đối MỖI THÁNG" đã document.
    base_revenue_matrix = bp.monthly_revenue + sp.expected_revenue_growth * time_index
    
    # Mô phỏng cú sốc thị trường bằng phân phối chuẩn
    market_shocks = np.random.normal(1.0, volatility_monthly, (num_simulations, months))
    market_shocks = np.clip(market_shocks, 0.3, 2.0) 
    revenue_matrix = np.outer(np.ones(num_simulations), base_revenue_matrix) * market_shocks
    
    # Giá vốn hàng bán (Biến phí)
    cogs_matrix = revenue_matrix * bp.cogs_percentage
    
    # Chi phí vận hành (Định phí chịu tác động lạm phát)
    base_opex = bp.monthly_opex + sp.expected_opex_increase
    opex_multiplier = (1 + inflation_monthly) ** time_index
    # OPEX cũng có biến động ngẫu nhiên (~3%/năm) — chi phí thực tế không bao giờ cố định hoàn toàn
    # (phát sinh, sửa chữa bất ngờ, điều chỉnh lương). np.tile() cũ cho 5000 hàng giống hệt nhau.
    opex_vol_monthly = 0.03 / np.sqrt(12)
    opex_shocks = np.random.normal(1.0, opex_vol_monthly, (num_simulations, months))
    opex_shocks = np.clip(opex_shocks, 0.85, 1.50)  # chi phí không giảm >15% hoặc tăng >50%
    opex_matrix = np.outer(np.ones(num_simulations), base_opex * opex_multiplier) * opex_shocks

    new_debt_pmt = 0
    if sp.new_loan_amount > 0 and sp.loan_years > 0:
        n_months = sp.loan_years * 12
        if sp.loan_interest_rate > 0:
            r_monthly = sp.loan_interest_rate / 12
            new_debt_pmt = (sp.new_loan_amount * r_monthly) / (1 - (1 + r_monthly)**(-n_months))
        else:
            new_debt_pmt = sp.new_loan_amount / n_months

    total_debt_pmt = bp.current_debt_payment + new_debt_pmt

    ebt_matrix = revenue_matrix - cogs_matrix - opex_matrix
    
    # Thuế TNDN (Lá chắn thuế: Không đóng khi Lợi nhuận < 0)
    tax_matrix = np.maximum(0, ebt_matrix) * bp.corporate_tax_rate

    # Dòng tiền ròng (Net Cash Flow)
    ncf_matrix = ebt_matrix - tax_matrix - total_debt_pmt
    
    cumulative_ncf = np.cumsum(ncf_matrix, axis=1)
    cash_reserves = bp.cash_reserve + sp.new_loan_amount - sp.expansion_capex + cumulative_ncf
    
    bankruptcy_scenarios = np.any(cash_reserves < 0, axis=1)
    bankruptcy_rate = (np.sum(bankruptcy_scenarios) / num_simulations) * 100
    success_prob = 100 - bankruptcy_rate

    median_cash_reserves = np.median(cash_reserves, axis=0)

    return {
        "analysis": {
            "projected_cash_reserve": round(median_cash_reserves[-1], 0),
            "trajectory": median_cash_reserves.tolist()
        },
        "simulation_results": {
            "success_probability": round(success_prob, 1),
            "bankruptcy_probability": round(bankruptcy_rate, 1)
        }
    }
# =====================================================================
# 4. API MÔ PHỎNG STARTUP (STARTUP TWIN)
# =====================================================================
class StartupBaseProfile(BaseModel):
    current_cash: float
    monthly_mrr: float
    monthly_burn_rate: float

class StartupScenarioParams(BaseModel):
    expected_mrr_growth: float = 0.10  # Tăng trưởng 10%/tháng
    months_to_next_round: int = 12     # Cố gắng sống sót 12 tháng để gọi vốn

class StartupMacroSettings(BaseModel):
    duration_months: int = Field(default=36, ge=1, le=120)  # Tối đa 10 năm cho startup
    market_volatility: float = 0.40    # Rủi ro biến động cực cao (40%)

class StartupScenarioInput(BaseModel):
    base_profile: StartupBaseProfile
    scenario_params: StartupScenarioParams
    macro_settings: StartupMacroSettings

@app.post("/api/simulate_startup")
def simulate_startup_scenario(data: StartupScenarioInput):
    bp = data.base_profile
    sp = data.scenario_params
    ms = data.macro_settings
    
    num_simulations = 5000
    months = ms.duration_months if ms.duration_months > 0 else 36
    # FIX: nếu mốc gọi vốn tiếp theo (months_to_next_round) xa hơn khoảng thời gian mô phỏng, phải
    # nới rộng "months" cho đủ — nếu không, cash_reserves bị cắt cụt trước khi tới mốc đó, khiến
    # runway_months bị trần tại "months" và công ty luôn bị báo "không sống sót" dù thực tế không hề
    # cạn tiền, chỉ đơn giản là mô phỏng chưa chạy đủ xa để biết.
    if sp.months_to_next_round > months:
        months = sp.months_to_next_round

    volatility_monthly = ms.market_volatility / np.sqrt(12)
    time_index = np.arange(months)
    
    # Mô phỏng tăng trưởng MRR (Có tính lũy kế và rủi ro)
    base_mrr_matrix = bp.monthly_mrr * ((1 + sp.expected_mrr_growth) ** time_index)
    
    # Cú sốc thị trường (Biên độ từ chia 10 lần đến nhân 3 lần)
    market_shocks = np.random.normal(1.0, volatility_monthly, (num_simulations, months))
    market_shocks = np.clip(market_shocks, 0.1, 3.0) 
    
    mrr_matrix = base_mrr_matrix * market_shocks
    
    # Tốc độ đốt tiền (Burn Rate) - Thường tăng nhẹ 2%/tháng khi scale
    # FIX: trước đây dùng np.tile() nên cả 5000 kịch bản có burn rate GIỐNG HỆT NHAU tuyệt đối,
    # không có nhiễu ngẫu nhiên nào — toàn bộ rủi ro Monte Carlo chỉ đến từ phía MRR, còn chi phí
    # đốt tiền coi như "biết trước 100%", làm khoảng phân phối kết quả bị bó hẹp sai lệch (đây là
    # đúng bug đã ghi nhận và fix cho OPEX bên SME, nhưng trước đó chưa áp dụng sang Startup).
    # SỬA: thêm burn_shocks tương tự cách làm với opex_shocks bên SME.
    burn_vol_monthly = 0.05 / np.sqrt(12)  # chi phí đốt tiền thực tế dao động ~5%/năm quanh kế hoạch
    burn_shocks = np.random.normal(1.0, burn_vol_monthly, (num_simulations, months))
    burn_shocks = np.clip(burn_shocks, 0.85, 1.30)  # burn không giảm >15% hoặc tăng >30% so với kế hoạch
    burn_matrix = np.outer(np.ones(num_simulations), bp.monthly_burn_rate * ((1 + 0.02) ** time_index)) * burn_shocks

    # Dòng tiền ròng & Quỹ đạo tiền mặt
    ncf_matrix = mrr_matrix - burn_matrix
    cumulative_ncf = np.cumsum(ncf_matrix, axis=1)
    cash_reserves = bp.current_cash + cumulative_ncf
    
    # Tính toán Runway (Tháng cạn tiền)
    is_bankrupt = cash_reserves < 0
    runway_months = np.where(is_bankrupt.any(axis=1), is_bankrupt.argmax(axis=1), months)
    
    # Sống sót đến vòng gọi vốn tiếp theo không?
    survival_scenarios = runway_months >= sp.months_to_next_round
    survival_rate = (np.sum(survival_scenarios) / num_simulations) * 100
    
    median_cash_reserves = np.median(cash_reserves, axis=0)
    median_runway = np.median(runway_months)

    return {
        "analysis": {
            "median_runway_months": float(median_runway),
            "projected_cash_reserve": round(median_cash_reserves[-1], 0),
            "trajectory": median_cash_reserves.tolist()
        },
        "simulation_results": {
            "survival_probability": round(survival_rate, 1)
        }
    }



# =====================================================================
# 6. API BẢNG LÃI SUẤT THAM KHẢO (Tiết kiệm ngân hàng, Trái phiếu CP)
# =====================================================================
# Đã kiểm tra World Bank, ExRate API, và Yahoo Finance — KHÔNG nguồn nào có
# API công khai miễn phí cho lãi suất tiết kiệm theo kỳ hạn hoặc lợi suất
# trái phiếu chính phủ VN. Số liệu tổng hợp THỦ CÔNG từ khảo sát biểu lãi
# suất niêm yết trực tuyến của các ngân hàng và lợi suất trái phiếu chính
# phủ 10 năm trên thị trường liên ngân hàng.
#
# TRƯỚC ĐÂY: số liệu hardcode thẳng trong file .py — mỗi lần cập nhật hàng
# tháng phải sửa code + restart server. GIỜ: lưu ra file JSON riêng
# (reference_rates_data.json), có endpoint PUT (bảo vệ bằng mật khẩu quản
# trị) để cập nhật ngay từ giao diện web, không cần đụng vào code.
# =====================================================================
REFERENCE_RATES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_rates_data.json")

# ĐỔI MẬT KHẨU NÀY trước khi triển khai cho người khác dùng — có thể đặt qua
# biến môi trường FINTWIN_ADMIN_PASSWORD thay vì sửa code.
ADMIN_PASSWORD = os.environ.get("FINTWIN_ADMIN_PASSWORD", "fintwin_admin_2026")

# FIX: khoá ghi file — tránh 2 request PUT chạy song song cùng đọc/ghi file JSON
# dẫn đến mất dữ liệu (lost update) hoặc file JSON bị hỏng nửa chừng.
_reference_rates_lock = threading.Lock()

# FIX: chống brute-force mật khẩu admin — giới hạn số lần thử sai theo IP.
# Lưu trong bộ nhớ (đủ dùng cho 1 tiến trình server; nếu chạy nhiều worker/
# instance thì cần chuyển sang Redis hoặc cơ chế chia sẻ trạng thái khác).
_ADMIN_MAX_ATTEMPTS = 5          # số lần sai tối đa trước khi khoá
_ADMIN_LOCKOUT_SECONDS = 300     # khoá 5 phút sau khi sai quá số lần cho phép
_admin_login_attempts: dict[str, dict] = {}  # {ip: {"count": int, "locked_until": float}}
_admin_login_attempts_lock = threading.Lock()

def _check_admin_rate_limit(client_ip: str):
    """Chặn request nếu IP này đang bị khoá tạm thời do nhập sai mật khẩu quá nhiều lần."""
    with _admin_login_attempts_lock:
        entry = _admin_login_attempts.get(client_ip)
        if entry and entry["locked_until"] > time.time():
            remaining = int(entry["locked_until"] - time.time())
            raise HTTPException(
                status_code=429,
                detail=f"Nhập sai mật khẩu quá {_ADMIN_MAX_ATTEMPTS} lần. Vui lòng thử lại sau {remaining} giây."
            )

def _record_admin_attempt(client_ip: str, success: bool):
    """Ghi nhận kết quả 1 lần thử mật khẩu admin; khoá IP nếu sai quá ngưỡng."""
    with _admin_login_attempts_lock:
        if success:
            _admin_login_attempts.pop(client_ip, None)
            return
        entry = _admin_login_attempts.setdefault(client_ip, {"count": 0, "locked_until": 0.0})
        entry["count"] += 1
        if entry["count"] >= _ADMIN_MAX_ATTEMPTS:
            entry["locked_until"] = time.time() + _ADMIN_LOCKOUT_SECONDS
            entry["count"] = 0
            logger.warning(f"[admin] IP {client_ip} bị khoá {_ADMIN_LOCKOUT_SECONDS}s do nhập sai mật khẩu quá nhiều lần.")

_DEFAULT_REFERENCE_RATES = {
    "updated_at": "2026-08-08",
    "note": "Số liệu tổng hợp thủ công từ khảo sát biểu lãi suất niêm yết trực tuyến của các ngân hàng, không phải dữ liệu live. Cần người quản trị cập nhật định kỳ.",
    "bank_deposit_rates": {
        "unit": "%/năm",
        "groups": [
            {"group": "Big4 (Vietcombank, BIDV, VietinBank, Agribank)", "term_3m": 4.75, "term_6m": 6.6, "term_12m": 6.8},
            {"group": "Trung bình thị trường (~30 NH khảo sát)", "term_3m": 4.9, "term_6m": 6.2, "term_12m": 6.4},
            {"group": "Cao nhất thị trường (vd: ACB)", "term_3m": 4.75, "term_6m": 7.6, "term_12m": 7.8},
            {"group": "Thấp nhất thị trường (vd: SCB)", "term_3m": 3.5, "term_6m": 4.0, "term_12m": 3.7},
        ]
    },
    "government_bond_yield": {
        "unit": "%/năm",
        "tenor_10y": 4.53,
        "as_of": "2026-07-09",
        "source": "Lợi suất trái phiếu Chính phủ VN kỳ hạn 10 năm, thị trường liên ngân hàng OTC"
    },
    "long_term_stock_return_reference": {
        "unit": "%/năm",
        "vn_index_historical_avg": 10.0,
        "note": "Ước tính tham khảo trung bình dài hạn, KHÔNG phải cam kết lợi nhuận — cổ phiếu biến động mạnh theo từng giai đoạn, có thể lỗ."
    }
}

def _load_reference_rates():
    if os.path.exists(REFERENCE_RATES_FILE):
        try:
            with open(REFERENCE_RATES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Lỗi đọc {REFERENCE_RATES_FILE}, dùng giá trị mặc định: {e}", exc_info=True)
    return dict(_DEFAULT_REFERENCE_RATES)

def _save_reference_rates(data: dict):
    # FIX: dùng lock để tránh 2 request ghi đè lẫn nhau, và ghi ra file tạm
    # rồi os.replace (atomic trên hầu hết hệ điều hành) để tránh file JSON
    # bị hỏng nửa chừng nếu tiến trình bị dừng đột ngột khi đang ghi.
    with _reference_rates_lock:
        tmp_path = REFERENCE_RATES_FILE + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, REFERENCE_RATES_FILE)

REFERENCE_RATES = _load_reference_rates()

@app.get("/api/reference_rates")
def get_reference_rates():
    # Luôn đọc từ file để phản ánh cập nhật mới nhất và tránh race condition với global mutable
    return _load_reference_rates()

class BankRateGroup(BaseModel):
    group: str
    term_3m: float
    term_6m: float
    term_12m: float

class ReferenceRatesUpdate(BaseModel):
    admin_password: str
    bank_deposit_groups: List[BankRateGroup]
    bond_yield_10y: float
    stock_return_reference: float

@app.put("/api/reference_rates")
def update_reference_rates(update: ReferenceRatesUpdate, request: Request):
    client_ip = request.client.host if request.client else "unknown"
    _check_admin_rate_limit(client_ip)

    if update.admin_password != ADMIN_PASSWORD:
        _record_admin_attempt(client_ip, success=False)
        raise HTTPException(status_code=401, detail="Sai mật khẩu quản trị.")
    _record_admin_attempt(client_ip, success=True)

    if not update.bank_deposit_groups:
        raise HTTPException(status_code=400, detail="Cần ít nhất 1 nhóm ngân hàng.")

    # Đọc trạng thái hiện tại từ file (thread-safe hơn dùng global mutable)
    current = _load_reference_rates()
    today = datetime.now().strftime("%Y-%m-%d")
    new_data = {
        "updated_at": today,
        "note": current.get("note", _DEFAULT_REFERENCE_RATES["note"]),
        "bank_deposit_rates": {
            "unit": "%/năm",
            "groups": [g.model_dump() for g in update.bank_deposit_groups]
        },
        "government_bond_yield": {
            "unit": "%/năm",
            "tenor_10y": update.bond_yield_10y,
            "as_of": today,
            "source": current.get("government_bond_yield", {}).get("source", _DEFAULT_REFERENCE_RATES["government_bond_yield"]["source"])
        },
        "long_term_stock_return_reference": {
            "unit": "%/năm",
            "vn_index_historical_avg": update.stock_return_reference,
            "note": current.get("long_term_stock_return_reference", {}).get("note", _DEFAULT_REFERENCE_RATES["long_term_stock_return_reference"]["note"])
        }
    }
    _save_reference_rates(new_data)
    logger.info(f"Đã cập nhật REFERENCE_RATES qua API quản trị lúc {today}")
    return {"success": True, "reference_rates": new_data}

# =====================================================================
# 7. API THỊ TRƯỜNG CỔ PHIẾU / ETF VIỆT NAM (Yahoo Finance, phía Server)
# =====================================================================
# Gọi Yahoo Finance từ BACKEND (không phải từ trình duyệt) để tránh lặp lại
# vấn đề CORS/proxy công cộng không ổn định như đã gặp ở /api/macro_indicators.
VN_MARKET_SYMBOLS = [
    {"symbol": "%5EVNINDEX.VN", "name": "VN-Index"},
    {"symbol": "VCB.VN", "name": "Vietcombank"},
    {"symbol": "VIC.VN", "name": "Vingroup"},
    {"symbol": "VHM.VN", "name": "Vinhomes"},
    {"symbol": "HPG.VN", "name": "Hòa Phát"},
    {"symbol": "FPT.VN", "name": "FPT Corp"},
    {"symbol": "VNM", "name": "VanEck Vietnam ETF (VNM)"},
]

# API TÌM KIẾM MÃ CỔ PHIẾU BẤT KỲ
# TRƯỚC ĐÂY: đoán hậu tố sàn cố định là ".HM" cho mọi mã 3 ký tự — hậu tố này
# KHÔNG tồn tại trên Yahoo Finance (đã kiểm tra trực tiếp: hậu tố thật luôn là
# ".VN", ví dụ VCB.VN, VHM.VN), nên mọi tìm kiếm đều thất bại. Ngoài ra cách đoán
# cứng cũng không tìm được theo TÊN công ty (chỉ theo đúng mã 3 ký tự).
# SỬA: dùng chính API tìm kiếm của Yahoo Finance để tự tìm đúng mã + hậu tố sàn
# thật, hỗ trợ tìm theo tên công ty (VD: "Techcombank") lẫn theo mã ngắn (VD: "TCB").
@app.get("/api/stock_search")
async def search_stock(symbol: str):
    query = symbol.strip()
    if not query:
        return {"live": False, "error": "Vui lòng nhập mã hoặc tên công ty"}

    search_url = "https://query1.finance.yahoo.com/v1/finance/search"
    search_params = {"q": query, "quotesCount": 8, "newsCount": 0}
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}

    async with httpx.AsyncClient() as client:
        try:
            res = await client.get(search_url, params=search_params, headers=headers, timeout=8.0)
            res.raise_for_status()
            candidates = res.json().get("quotes", [])
        except Exception as e:
            logger.error(f"[stock_search] Lỗi tìm kiếm '{query}': {e}", exc_info=True)
            return {"live": False, "error": "Không tìm kiếm được — kiểm tra kết nối mạng của backend"}

        if not candidates:
            return {"live": False, "error": f'Không tìm thấy mã nào khớp với "{query}"'}

        # Ưu tiên mã Việt Nam (đuôi .VN thật) lên đầu danh sách ứng viên
        candidates.sort(key=lambda c: not str(c.get("symbol", "")).endswith(".VN"))
        best = candidates[0]
        best_symbol = best.get("symbol")
        best_name = best.get("shortname") or best.get("longname") or best_symbol

        data = await _fetch_yahoo_chart(client, best_symbol)

    if data:
        return {"symbol": best_symbol, "name": best_name, "live": True, **data}
    return {"symbol": best_symbol, "name": best_name, "live": False, "error": "Tìm thấy mã nhưng không lấy được dữ liệu giá"}

async def _fetch_yahoo_chart(client: httpx.AsyncClient, symbol: str):
    # range tăng lên 6mo (thay vì 3mo) để có đủ dư điểm dữ liệu sau khi lọc bỏ
    # các phiên null — một số mã/chỉ số trả về khá nhiều giá trị null xen kẽ.
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=6mo&interval=1d"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}
    try:
        res = await client.get(url, headers=headers, timeout=8.0)
        res.raise_for_status()
        j = res.json()
        result = j["chart"]["result"][0]
        meta = result["meta"]
        price = meta.get("regularMarketPrice")
        prev_close = meta.get("chartPreviousClose") or meta.get("previousClose")
        change_pct = ((price - prev_close) / prev_close * 100) if (price is not None and prev_close) else None

        timestamps = result.get("timestamp", []) or []
        quote0 = (result.get("indicators", {}).get("quote") or [{}])[0]
        closes = quote0.get("close", []) or []

        # Dự phòng: một số mã (đặc biệt là chỉ số như VN-Index) có thể trả về
        # "close" toàn null nhưng vẫn có "adjclose" — đây chính là nguyên nhân
        # khiến biểu đồ trước đây chỉ có 1 điểm/không vẽ được đường.
        if not any(c is not None for c in closes):
            adjclose_arr = result.get("indicators", {}).get("adjclose") or [{}]
            closes = adjclose_arr[0].get("adjclose", []) or []

        history = []
        for ts, c in zip(timestamps, closes):
            if c is not None:
                history.append({"date": datetime.fromtimestamp(ts).strftime("%d/%m"), "close": round(c, 2)})

        if len(history) < 2:
            logger.warning(f"[vn_market] Cảnh báo: {symbol} chỉ có {len(history)} điểm dữ liệu lịch sử.")

        return {
            "price": round(price, 2) if price is not None else None,
            "change_pct": round(change_pct, 2) if change_pct is not None else None,
            "currency": meta.get("currency"),
            "history": history[-40:],
            "history_count": len(history),
        }
    except Exception as e:
        logger.error(f"[vn_market] Lỗi lấy dữ liệu {symbol}: {e}", exc_info=True)
        return None

@app.get("/api/vn_market")
async def get_vn_market():
    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(*[_fetch_yahoo_chart(client, s["symbol"]) for s in VN_MARKET_SYMBOLS])

    quotes = []
    for sym_info, r in zip(VN_MARKET_SYMBOLS, results):
        if r:
            quotes.append({"symbol": sym_info["symbol"], "name": sym_info["name"], "live": True, **r})
        else:
            quotes.append({"symbol": sym_info["symbol"], "name": sym_info["name"], "live": False})

    return {
        "quotes": quotes,
        "fetched_at": datetime.now().isoformat(),
        "any_live": any(q["live"] for q in quotes)
    }

# =====================================================================
# 7b. API THỊ TRƯỜNG CRYPTO (CoinGecko — miễn phí, không cần API key)
# =====================================================================
# Dùng CoinGecko public API (v3) thay vì Yahoo Finance vì Yahoo Finance
# không hỗ trợ crypto tốt (thiếu lịch sử, cần tài khoản). CoinGecko
# public free tier cho phép ~30 req/phút từ server — đủ dùng.
# =====================================================================

DEFAULT_CRYPTO_IDS = [
    {"id": "bitcoin",       "symbol": "BTC", "name": "Bitcoin"},
    {"id": "ethereum",      "symbol": "ETH", "name": "Ethereum"},
    {"id": "binancecoin",   "symbol": "BNB", "name": "BNB"},
    {"id": "solana",        "symbol": "SOL", "name": "Solana"},
    {"id": "ripple",        "symbol": "XRP", "name": "XRP"},
    {"id": "cardano",       "symbol": "ADA", "name": "Cardano"},
    {"id": "avalanche-2",   "symbol": "AVAX","name": "Avalanche"},
    {"id": "polkadot",      "symbol": "DOT", "name": "Polkadot"},
]

COINGECKO_BASE = "https://api.coingecko.com/api/v3"
COINGECKO_HEADERS = {
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0 (FinTwin/2.0)",
}

async def _fetch_crypto_price(client: httpx.AsyncClient, coin_ids: list[str]) -> dict:
    """Lấy giá hiện tại, % thay đổi 24h, market cap, volume cho list coin_id."""
    ids_str = ",".join(coin_ids)
    url = (
        f"{COINGECKO_BASE}/simple/price"
        f"?ids={ids_str}&vs_currencies=usd"
        f"&include_24hr_change=true&include_market_cap=true&include_24hr_vol=true"
    )
    try:
        res = await client.get(url, headers=COINGECKO_HEADERS, timeout=10.0)
        res.raise_for_status()
        return res.json()
    except Exception as e:
        logger.warning(f"[crypto] Lỗi lấy giá: {e}")
        return {}

async def _fetch_crypto_history(client: httpx.AsyncClient, coin_id: str, days: int = 30) -> list:
    """Lấy lịch sử giá đóng cửa hàng ngày trong `days` ngày qua."""
    url = f"{COINGECKO_BASE}/coins/{coin_id}/market_chart?vs_currency=usd&days={days}&interval=daily"
    try:
        res = await client.get(url, headers=COINGECKO_HEADERS, timeout=10.0)
        res.raise_for_status()
        data = res.json()
        prices = data.get("prices", [])  # [[timestamp_ms, price], ...]
        history = []
        for ts_ms, price in prices:
            dt = datetime.fromtimestamp(ts_ms / 1000)
            history.append({"date": dt.strftime("%d/%m"), "close": round(price, 4)})
        return history
    except Exception as e:
        logger.warning(f"[crypto] Lỗi lấy lịch sử {coin_id}: {e}")
        return []

@app.get("/api/crypto")
async def get_crypto_market():
    """Trả về giá + lịch sử 30 ngày của các coin mặc định."""
    coin_ids = [c["id"] for c in DEFAULT_CRYPTO_IDS]
    async with httpx.AsyncClient() as client:
        prices_data, *histories = await asyncio.gather(
            _fetch_crypto_price(client, coin_ids),
            *[_fetch_crypto_history(client, cid) for cid in coin_ids]
        )

    quotes = []
    for info, history in zip(DEFAULT_CRYPTO_IDS, histories):
        raw = prices_data.get(info["id"], {})
        price = raw.get("usd")
        change_pct = raw.get("usd_24h_change")
        market_cap = raw.get("usd_market_cap")
        volume_24h = raw.get("usd_24h_vol")
        live = price is not None
        quotes.append({
            "id": info["id"],
            "symbol": info["symbol"],
            "name": info["name"],
            "live": live,
            "price": round(price, 4) if price else None,
            "change_pct": round(change_pct, 2) if change_pct is not None else None,
            "market_cap": round(market_cap, 0) if market_cap else None,
            "volume_24h": round(volume_24h, 0) if volume_24h else None,
            "currency": "USD",
            "history": history,
        })

    return {
        "quotes": quotes,
        "fetched_at": datetime.now().isoformat(),
        "any_live": any(q["live"] for q in quotes),
    }

@app.get("/api/crypto_search")
async def search_crypto(query: str):
    """Tìm kiếm coin theo tên/symbol, trả về giá + lịch sử 30 ngày."""
    q = query.strip().lower()
    if not q:
        return {"live": False, "error": "Vui lòng nhập tên hoặc ký hiệu coin"}

    search_url = f"{COINGECKO_BASE}/search"
    search_params = {"query": q}
    async with httpx.AsyncClient() as client:
        try:
            res = await client.get(search_url, params=search_params, headers=COINGECKO_HEADERS, timeout=8.0)
            res.raise_for_status()
            coins = res.json().get("coins", [])
        except Exception as e:
            logger.error(f"[crypto_search] Lỗi tìm '{q}': {e}")
            return {"live": False, "error": "Không thể kết nối CoinGecko — kiểm tra mạng backend"}

        if not coins:
            return {"live": False, "error": f'Không tìm thấy coin nào khớp với "{query}"'}

        best = coins[0]
        coin_id   = best.get("id")
        coin_sym  = best.get("symbol", "").upper()
        coin_name = best.get("name", coin_id)

        prices_data, history = await asyncio.gather(
            _fetch_crypto_price(client, [coin_id]),
            _fetch_crypto_history(client, coin_id, days=30),
        )

    raw = prices_data.get(coin_id, {})
    price      = raw.get("usd")
    change_pct = raw.get("usd_24h_change")
    market_cap = raw.get("usd_market_cap")
    volume_24h = raw.get("usd_24h_vol")

    if price is None:
        return {"live": False, "error": f'Tìm thấy "{coin_name}" nhưng không lấy được giá'}

    return {
        "id": coin_id,
        "symbol": coin_sym,
        "name": coin_name,
        "live": True,
        "price": round(price, 4),
        "change_pct": round(change_pct, 2) if change_pct is not None else None,
        "market_cap": round(market_cap, 0) if market_cap else None,
        "volume_24h": round(volume_24h, 0) if volume_24h else None,
        "currency": "USD",
        "history": history,
    }

# =====================================================================
# 8. API ĐỌC FILE EXCEL DOANH NGHIỆP (SME) / STARTUP
# =====================================================================
# Đọc file Excel theo đúng mẫu (tên sheet cố định) mà người dùng cung cấp,
# trích xuất số liệu thô để hiển thị, VÀ tự suy ra bộ hồ sơ tài chính cơ sở
# (base_profile) để tự động điền vào form mô phỏng Monte Carlo — người dùng
# không phải gõ tay lại số liệu đã có sẵn trong file.
def _kv_sheet_to_dict(df: pd.DataFrame) -> dict:
    """Chuyển sheet 2 cột dạng Field/Value (hoặc Item/Value, Metric/Value) thành dict."""
    if df.shape[1] < 2:
        return {}
    d = {}
    for _, row in df.iterrows():
        key = str(row.iloc[0]).strip()
        val = row.iloc[1]
        
        # [FIX]: Xử lý triệt để lỗi NaN / Infinity không serialize được sang JSON
        if pd.isna(val) or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            val = 0.0
            
        if key and key.lower() != "nan":
            d[key] = val
    return d

def _safe_float(v, default=0.0):
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return default
        return float(v)
    except (TypeError, ValueError):
        return default

# =====================================================================
# HELPER MỚI: khai thác dữ liệu chuỗi thời gian (nhiều tháng) và các trường
# dạng phần trăm/quý trong file Excel — trước đây các sheet nhiều dòng
# (Income Statement, Revenue, User Growth, Cash Flow, Operations...) chỉ bị
# lấy đúng 1 dòng cuối rồi bỏ hết phần còn lại, nên bỏ phí toàn bộ xu hướng
# tăng trưởng/biến động thật đã có sẵn trong file.
# =====================================================================
def _extract_percent(v, default=0.0):
    """Chuyển '20%' (chuỗi) hoặc số nguyên phần trăm (20) hoặc số thập phân
    (0.2) đều về dạng fraction 0.2. Trả về default nếu không parse được."""
    if v is None:
        return default
    if isinstance(v, str):
        v = v.strip().replace("%", "")
        if not v:
            return default
        try:
            num = float(v)
        except ValueError:
            return default
    else:
        try:
            num = float(v)
        except (TypeError, ValueError):
            return default
        if pd.isna(num):
            return default
    # Số > 1 hiểu là đang ghi theo thang phần trăm (vd 20 nghĩa là 20%)
    return num / 100.0 if abs(num) > 1 else num

def _cagr_monthly(first, last, n_periods):
    """Tốc độ tăng trưởng kép trung bình mỗi kỳ giữa 2 mốc đầu/cuối của
    chuỗi thời gian. n_periods là số khoảng cách giữa các mốc (số tháng - 1).
    Trả về None nếu không đủ dữ liệu hoặc mốc đầu <= 0 (không có cơ sở)."""
    if n_periods is None or n_periods <= 0 or first is None or last is None or first <= 0:
        return None
    try:
        return (last / first) ** (1.0 / n_periods) - 1.0
    except (ValueError, ZeroDivisionError):
        return None

def _parse_quarter_to_months_ahead(quarter_str, today=None):
    """Nhận chuỗi kiểu 'Q2-2027' hoặc '2027-Q2' (không phân biệt thứ tự viết),
    trả về số tháng còn lại từ hiện tại đến ĐẦU quý đó. Trả về None nếu
    không tìm được cả năm lẫn quý trong chuỗi."""
    if not quarter_str or not isinstance(quarter_str, str):
        return None
    year_match = re.search(r"(20\d{2})", quarter_str)
    quarter_match = re.search(r"[Qq]([1-4])", quarter_str)
    if not year_match or not quarter_match:
        return None
    year = int(year_match.group(1))
    quarter = int(quarter_match.group(1))
    target_month = (quarter - 1) * 3 + 1
    today = today or datetime.today()
    months_ahead = (year - today.year) * 12 + (target_month - today.month)
    return max(months_ahead, 1)

@app.post("/api/upload_sme_excel")
async def upload_sme_excel(file: UploadFile = File(...)):
    try:
        content = await file.read()
        if len(content) > 5 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Kích thước file vượt quá giới hạn 5MB.")
        xls = pd.ExcelFile(io.BytesIO(content))
        logger.info(f"Đã đọc file Excel SME thành công: {file.filename}")
    except Exception as e:
        logger.error(f"Lỗi đọc file Excel SME ({file.filename}): {e}", exc_info=True)
        # Sử dụng HTTPException để trả về mã lỗi 400 Bad Request
        raise HTTPException(status_code=400, detail=f"Không đọc được định dạng file: {str(e)}")
        
    # ... (Giữ nguyên phần parse sheet bên dưới)[cite: 1]

    sheets = xls.sheet_names
    result = {"success": True, "sheets_found": sheets, "warnings": []}

    # Phát hiện tải NHẦM FILE STARTUP vào tab SME — cảnh báo rõ thay vì để người
    # dùng tự đoán tại sao các trường không được điền đúng như mong đợi.
    if "01_Startup_Profile" in sheets and "01_Company_Profile" not in sheets:
        result["warnings"].append(
            "⚠️ File này có vẻ là mẫu STARTUP TWIN (phát hiện sheet 01_Startup_Profile), không phải mẫu SME. "
            "Vui lòng chuyển sang tab \"Startup Twin\" và tải file này ở đó."
        )

    profile = {}
    if "01_Company_Profile" in sheets:
        profile = _kv_sheet_to_dict(pd.read_excel(xls, "01_Company_Profile"))
    else:
        result["warnings"].append("Thiếu sheet 01_Company_Profile.")
    result["company_profile"] = profile

    income_df = None
    if "02_Income_Statement" in sheets:
        income_df = pd.read_excel(xls, "02_Income_Statement")
        result["income_statement"] = income_df.fillna(0).to_dict(orient="records")
    else:
        result["warnings"].append("Thiếu sheet 02_Income_Statement — không suy ra được doanh thu/COGS/OPEX.")
        result["income_statement"] = []

    balance = {}
    if "03_Balance_Sheet" in sheets:
        balance = _kv_sheet_to_dict(pd.read_excel(xls, "03_Balance_Sheet"))
    else:
        result["warnings"].append("Thiếu sheet 03_Balance_Sheet — không suy ra được vốn lưu động.")
    result["balance_sheet"] = balance

    cash_flow_df = None
    if "04_Cash_Flow" in sheets:
        cash_flow_df = pd.read_excel(xls, "04_Cash_Flow")
        result["cash_flow"] = cash_flow_df.fillna(0).to_dict(orient="records")
    else:
        result["cash_flow"] = []

    operations_df = None
    if "05_Operations" in sheets:
        operations_df = pd.read_excel(xls, "05_Operations")
        result["operations"] = operations_df.fillna(0).to_dict(orient="records")
    else:
        result["operations"] = []

    goals_df = None
    if "06_Goals" in sheets:
        goals_df = pd.read_excel(xls, "06_Goals")
        result["goals"] = goals_df.fillna("").to_dict(orient="records")
    else:
        result["goals"] = []

    # ---- Suy ra base_profile để tự điền form mô phỏng SME ----
    suggested = {}
    cash = _safe_float(balance.get("Cash"))
    bank = _safe_float(balance.get("Bank"))
    suggested["cash_reserve"] = cash + bank

    if income_df is not None and len(income_df) > 0:
        income_sorted = income_df.sort_values("Month") if "Month" in income_df.columns else income_df
        latest = income_sorted.iloc[-1]  # Tháng gần nhất trong sheet
        revenue = _safe_float(latest.get("Revenue"))
        cogs = _safe_float(latest.get("COGS"))
        suggested["monthly_revenue"] = revenue
        suggested["cogs_percentage"] = round(cogs / revenue, 4) if revenue else 0.0
        suggested["monthly_opex"] = _safe_float(latest.get("Selling Exp.")) + _safe_float(latest.get("Admin Exp."))

    # File mẫu KHÔNG có khoản trả nợ hàng tháng cụ thể — chỉ có số dư nợ gốc
    # (Bank Loan) trong Bảng cân đối. KHÔNG tự bịa số trả nợ/tháng vì không có
    # cơ sở (thiếu lãi suất & kỳ hạn vay) — để mặc định 0 và cảnh báo rõ.
    suggested["current_debt_payment"] = 0.0
    suggested["corporate_tax_rate"] = 0.20  # Mặc định thuế TNDN VN phổ thông — file không có số liệu này

    bank_loan = _safe_float(balance.get("Bank Loan"))
    if bank_loan > 0:
        result["warnings"].append(
            f"Phát hiện Bank Loan {bank_loan:,.0f} ₫ trong Balance Sheet nhưng file không có khoản trả nợ hàng tháng cụ thể — 'Nợ ngân hàng đang trả/tháng' đang để 0, vui lòng tự nhập nếu muốn tính đúng."
        )

    result["suggested_base_profile"] = suggested

    # ---------------------------------------------------------------
    # XU HƯỚNG NHIỀU THÁNG (trước đây các sheet dạng chuỗi thời gian chỉ bị
    # lấy đúng 1 dòng cuối). Với >= 2 tháng dữ liệu thật, tính tốc độ tăng
    # trưởng để gợi ý cho scenario_params.expected_revenue_growth — vẫn để
    # người dùng tự xác nhận/chỉnh sửa trên form, không tự ý áp đặt.
    # ---------------------------------------------------------------
    historical_trends = {}
    suggested_scenario = {}
    if income_df is not None and len(income_df) >= 2:
        income_sorted = income_df.sort_values("Month") if "Month" in income_df.columns else income_df
        rev_series = income_sorted["Revenue"].astype(float)
        opex_series = income_sorted["Selling Exp."].astype(float) + income_sorted["Admin Exp."].astype(float)
        n_periods = len(income_sorted) - 1

        avg_abs_revenue_growth = round((rev_series.iloc[-1] - rev_series.iloc[0]) / n_periods, 0)
        pct_revenue_growth = _cagr_monthly(rev_series.iloc[0], rev_series.iloc[-1], n_periods)
        avg_abs_opex_growth = round((opex_series.iloc[-1] - opex_series.iloc[0]) / n_periods, 0)
        pct_opex_growth = _cagr_monthly(opex_series.iloc[0], opex_series.iloc[-1], n_periods)

        historical_trends["revenue"] = {
            "months_used": len(income_sorted),
            "avg_monthly_growth_abs": avg_abs_revenue_growth,
            "avg_monthly_growth_pct": round(pct_revenue_growth * 100, 2) if pct_revenue_growth is not None else None,
        }
        historical_trends["opex"] = {
            "months_used": len(income_sorted),
            "avg_monthly_growth_abs": avg_abs_opex_growth,
            "avg_monthly_growth_pct": round(pct_opex_growth * 100, 2) if pct_opex_growth is not None else None,
        }

        # expected_revenue_growth trong ScenarioParams là mức TĂNG TUYỆT ĐỐI
        # mỗi tháng so với hiện tại (không phải %/năm) — dùng đúng đơn vị đó.
        suggested_scenario["expected_revenue_growth"] = avg_abs_revenue_growth
        if len(income_sorted) < 3:
            result["warnings"].append(
                f"Xu hướng tăng trưởng doanh thu chỉ tính được từ {len(income_sorted)} tháng dữ liệu — "
                "độ tin cậy thấp, nên coi là tham khảo và tự điều chỉnh."
            )
    else:
        result["warnings"].append(
            "Cần tối thiểu 2 tháng dữ liệu trong 02_Income_Statement để tính xu hướng tăng trưởng — "
            "hiện chưa đủ nên 'Tăng trưởng doanh thu kỳ vọng' để mặc định 0."
        )

    # ---------------------------------------------------------------
    # BẢNG CÂN ĐỐI KẾ TOÁN: trước đây chỉ lấy Cash/Bank, các mục Vốn lưu
    # động (AR/AP), Tài sản cố định, Vốn chủ sở hữu không được dùng ở đâu.
    # Đây là số liệu tham khảo (chưa có field tương ứng trong model mô
    # phỏng) nên trả về dạng tóm tắt để hiển thị/cảnh báo, không tự nhét
    # vào công thức mô phỏng.
    # ---------------------------------------------------------------
    if balance:
        ar = _safe_float(balance.get("Accounts Receivable"))
        ap = _safe_float(balance.get("Accounts Payable"))
        equipment = _safe_float(balance.get("Equipment"))
        furniture = _safe_float(balance.get("Furniture"))
        inventory = _safe_float(balance.get("Inventory"))
        owner_equity = _safe_float(balance.get("Owner Equity"))
        working_capital = ar - ap
        total_assets = cash + bank + inventory + equipment + furniture + ar

        balance_summary = {
            "working_capital": round(working_capital, 0),
            "total_assets": round(total_assets, 0),
            "debt_to_equity": round(bank_loan / owner_equity, 2) if owner_equity else None,
        }
        result["balance_sheet_summary"] = balance_summary

        if working_capital < 0:
            result["warnings"].append(
                f"Vốn lưu động âm ({working_capital:,.0f} ₫): Phải thu (AR) nhỏ hơn Phải trả (AP) — "
                "có thể là rủi ro thanh khoản ngắn hạn."
            )

    # ---------------------------------------------------------------
    # DÒNG TIỀN HOẠT ĐỘNG: dùng để tham khảo độ biến động dòng tiền thực tế
    # thay vì chỉ để mặc định 15% trong macro_settings.market_volatility.
    # Mẫu số liệu thường quá ít (2-3 tháng) nên chỉ coi là gợi ý sơ bộ.
    # ---------------------------------------------------------------
    if cash_flow_df is not None and "Operating CF" in cash_flow_df.columns and len(cash_flow_df) >= 2:
        ocf = cash_flow_df["Operating CF"].astype(float)
        avg_ocf = ocf.mean()
        historical_trends["operating_cash_flow"] = {
            "months_used": len(ocf),
            "avg_monthly": round(avg_ocf, 0),
        }
        if len(ocf) >= 3 and avg_ocf > 0:
            volatility_pct = float(ocf.std() / avg_ocf)
            historical_trends["operating_cash_flow"]["volatility_pct_rough"] = round(volatility_pct * 100, 1)
            result["warnings"].append(
                "Độ biến động dòng tiền hoạt động (operating_cash_flow.volatility_pct_rough) chỉ mang tính "
                "tham khảo vì mẫu dữ liệu còn quá ít tháng."
            )

    # ---------------------------------------------------------------
    # VẬN HÀNH (Orders/Customers/Marketing Cost): nguồn thứ hai để đối
    # chiếu tăng trưởng doanh thu — trả về dạng thông tin, không ghi đè lên
    # suggested_scenario_params (tránh 2 nguồn xung đột nhau).
    # ---------------------------------------------------------------
    if operations_df is not None and len(operations_df) >= 2:
        ops_sorted = operations_df.sort_values("Month") if "Month" in operations_df.columns else operations_df
        n_periods_ops = len(ops_sorted) - 1
        customers = ops_sorted["Customers"].astype(float)
        marketing = ops_sorted["Marketing Cost"].astype(float)
        customer_growth_pct = _cagr_monthly(customers.iloc[0], customers.iloc[-1], n_periods_ops)
        historical_trends["operations"] = {
            "months_used": len(ops_sorted),
            "customer_monthly_growth_pct": round(customer_growth_pct * 100, 2) if customer_growth_pct is not None else None,
            "avg_marketing_cost": round(marketing.mean(), 0),
        }

    if historical_trends:
        result["historical_trends"] = historical_trends
    if suggested_scenario:
        result["suggested_scenario_params"] = suggested_scenario

    # ---------------------------------------------------------------
    # MỤC TIÊU (Goals): mỗi mục tiêu có Budget + Expected Revenue Increase +
    # Target Date — gần như là input sẵn có cho expansion_capex /
    # expected_revenue_growth của một kịch bản mô phỏng cụ thể. Trả về
    # dạng danh sách gợi ý để người dùng CHỌN mục tiêu muốn mô phỏng, thay
    # vì tự động áp 1 mục tiêu vào scenario (nhiều mục tiêu cùng lúc thì
    # không rõ nên ưu tiên cái nào).
    # ---------------------------------------------------------------
    if goals_df is not None and len(goals_df) > 0:
        goal_suggestions = []
        for _, g in goals_df.iterrows():
            budget = _safe_float(g.get("Budget"))
            goal_suggestions.append({
                "goal": str(g.get("Goal", "")),
                "priority": str(g.get("Priority", "")),
                "target_date": str(g.get("Target Date", "")),
                "months_ahead": _parse_quarter_to_months_ahead(str(g.get("Target Date", ""))),
                "suggested_expansion_capex": budget,
                "suggested_expected_revenue_growth_pct": round(_extract_percent(g.get("Expected Revenue Increase")) * 100, 2),
            })
        result["goal_suggestions"] = goal_suggestions

    return result

@app.post("/api/upload_startup_excel")
async def upload_startup_excel(file: UploadFile = File(...)):
    try:
        content = await file.read()
        if len(content) > 5 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Kích thước file vượt quá giới hạn 5MB.")
        xls = pd.ExcelFile(io.BytesIO(content))
        logger.info(f"Đã đọc file Excel Startup thành công: {file.filename}")
    except Exception as e:
        logger.error(f"Lỗi đọc file Excel Startup ({file.filename}): {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=f"Không đọc được định dạng file: {str(e)}")

    sheets = xls.sheet_names
    result = {"success": True, "sheets_found": sheets, "warnings": []}

    # Phát hiện tải NHẦM FILE SME vào tab Startup — cảnh báo rõ, tương tự chiều ngược lại.
    if "01_Company_Profile" in sheets and "01_Startup_Profile" not in sheets:
        result["warnings"].append(
            "⚠️ File này có vẻ là mẫu SME DOANH NGHIỆP (phát hiện sheet 01_Company_Profile), không phải mẫu Startup Twin. "
            "Vui lòng chuyển sang tab \"SME Doanh nghiệp\" và tải file này ở đó."
        )

    profile = {}
    if "01_Startup_Profile" in sheets:
        profile = _kv_sheet_to_dict(pd.read_excel(xls, "01_Startup_Profile"))
    else:
        result["warnings"].append("Thiếu sheet 01_Startup_Profile.")
    result["startup_profile"] = profile

    founders_df = pd.read_excel(xls, "02_Founders") if "02_Founders" in sheets else None
    result["founders"] = founders_df.fillna(0).to_dict(orient="records") if founders_df is not None else []

    user_growth_df = pd.read_excel(xls, "03_User_Growth") if "03_User_Growth" in sheets else None
    result["user_growth"] = user_growth_df.fillna(0).to_dict(orient="records") if user_growth_df is not None else []

    revenue_df = None
    if "04_Revenue" in sheets:
        revenue_df = pd.read_excel(xls, "04_Revenue")
        result["revenue"] = revenue_df.fillna(0).to_dict(orient="records")
    else:
        result["revenue"] = []
        result["warnings"].append("Thiếu sheet 04_Revenue — không suy ra được MRR.")

    expenses_df = None
    if "05_Expenses" in sheets:
        expenses_df = pd.read_excel(xls, "05_Expenses")
        result["expenses"] = expenses_df.fillna(0).to_dict(orient="records")
    else:
        result["expenses"] = []

    funding_df = pd.read_excel(xls, "06_Funding") if "06_Funding" in sheets else None
    result["funding"] = funding_df.fillna(0).to_dict(orient="records") if funding_df is not None else []

    kpis = {}
    if "07_KPIs" in sheets:
        kpis = _kv_sheet_to_dict(pd.read_excel(xls, "07_KPIs"))
    else:
        result["warnings"].append("Thiếu sheet 07_KPIs — sẽ ước tính Burn Rate/Tiền mặt từ các sheet khác nếu có thể.")
    result["kpis"] = kpis

    roadmap_df = pd.read_excel(xls, "08_Roadmap") if "08_Roadmap" in sheets else None
    result["roadmap"] = roadmap_df.fillna("").to_dict(orient="records") if roadmap_df is not None else []

    # ---- Suy ra base_profile để tự điền form mô phỏng Startup ----
    suggested = {}

    if "Cash Balance" in kpis:
        suggested["current_cash"] = _safe_float(kpis.get("Cash Balance"))
    else:
        result["warnings"].append("Không có 'Cash Balance' trong KPIs — vui lòng tự nhập Tiền mặt hiện tại.")

    if "Burn Rate" in kpis:
        suggested["monthly_burn_rate"] = _safe_float(kpis.get("Burn Rate"))
    elif expenses_df is not None and "Monthly Cost" in expenses_df.columns:
        total_expenses = _safe_float(expenses_df["Monthly Cost"].sum())
        suggested["monthly_burn_rate"] = total_expenses
        result["warnings"].append("Không có 'Burn Rate' trong KPIs — dùng tổng chi phí hàng tháng từ sheet 05_Expenses thay thế (có thể chưa trừ doanh thu).")

    if revenue_df is not None and len(revenue_df) > 0 and "MRR" in revenue_df.columns:
        revenue_sorted = revenue_df.sort_values("Month") if "Month" in revenue_df.columns else revenue_df
        suggested["monthly_mrr"] = _safe_float(revenue_sorted.iloc[-1].get("MRR"))  # Tháng gần nhất

    result["suggested_base_profile"] = suggested

    # ---------------------------------------------------------------
    # MRR nhiều tháng: expected_mrr_growth trong ScenarioParams là một TỶ LỆ
    # tăng trưởng kép (dùng dạng (1+r)^t), khác với SME. Trước đây luôn mặc
    # định cứng 10%/tháng dù file có sẵn dữ liệu MRR thật 3 tháng liên tiếp
    # để tính đúng tốc độ tăng trưởng — số mặc định lệch khá xa (demo này
    # tăng trưởng thật ~26%/tháng).
    # ---------------------------------------------------------------
    historical_trends = {}
    suggested_scenario = {}
    if revenue_df is not None and len(revenue_df) >= 2 and "MRR" in revenue_df.columns:
        revenue_sorted = revenue_df.sort_values("Month") if "Month" in revenue_df.columns else revenue_df
        mrr_series = revenue_sorted["MRR"].astype(float)
        n_periods = len(revenue_sorted) - 1
        mrr_growth = _cagr_monthly(mrr_series.iloc[0], mrr_series.iloc[-1], n_periods)
        historical_trends["mrr"] = {
            "months_used": len(revenue_sorted),
            "avg_monthly_growth_pct": round(mrr_growth * 100, 2) if mrr_growth is not None else None,
        }
        if mrr_growth is not None:
            suggested_scenario["expected_mrr_growth"] = round(mrr_growth, 4)
        if "Gross Margin %" in revenue_sorted.columns:
            historical_trends["mrr"]["avg_gross_margin_pct"] = round(revenue_sorted["Gross Margin %"].astype(float).mean(), 2)
        if len(revenue_sorted) < 3:
            result["warnings"].append(
                f"Tốc độ tăng trưởng MRR chỉ tính được từ {len(revenue_sorted)} tháng dữ liệu — "
                "độ tin cậy thấp, nên coi là tham khảo và tự điều chỉnh."
            )
    else:
        result["warnings"].append(
            "Cần tối thiểu 2 tháng dữ liệu MRR trong 04_Revenue để tính tốc độ tăng trưởng thật — "
            "hiện chưa đủ nên 'Tăng trưởng MRR kỳ vọng' giữ mặc định 10%/tháng."
        )

    # ---------------------------------------------------------------
    # TĂNG TRƯỞNG NGƯỜI DÙNG: nguồn đối chiếu thứ hai cho tăng trưởng MRR,
    # cộng thêm xu hướng Retention/Churn — trả về dạng thông tin, không ghi
    # đè lên suggested_scenario_params (tránh 2 nguồn xung đột nhau).
    # ---------------------------------------------------------------
    if user_growth_df is not None and len(user_growth_df) >= 2:
        ug_sorted = user_growth_df.sort_values("Month") if "Month" in user_growth_df.columns else user_growth_df
        n_periods_ug = len(ug_sorted) - 1
        paid_users = ug_sorted["Paid Users"].astype(float)
        paid_user_growth = _cagr_monthly(paid_users.iloc[0], paid_users.iloc[-1], n_periods_ug)
        historical_trends["user_growth"] = {
            "months_used": len(ug_sorted),
            "paid_user_monthly_growth_pct": round(paid_user_growth * 100, 2) if paid_user_growth is not None else None,
            "retention_pct_latest": _safe_float(ug_sorted["Retention %"].iloc[-1]) if "Retention %" in ug_sorted.columns else None,
            "churn_pct_trend": (
                round(_safe_float(ug_sorted["Churn %"].iloc[-1]) - _safe_float(ug_sorted["Churn %"].iloc[0]), 2)
                if "Churn %" in ug_sorted.columns else None
            ),
        }

    # ---------------------------------------------------------------
    # CƠ CẤU CHI PHÍ theo category (trước đây chỉ cộng tổng cho Burn Rate
    # dự phòng, bỏ mất cơ cấu từng khoản).
    # ---------------------------------------------------------------
    if expenses_df is not None and {"Category", "Monthly Cost"}.issubset(expenses_df.columns):
        total_cost = expenses_df["Monthly Cost"].astype(float).sum()
        result["expense_breakdown"] = [
            {
                "category": str(row["Category"]),
                "monthly_cost": _safe_float(row["Monthly Cost"]),
                "pct_of_total": round(_safe_float(row["Monthly Cost"]) / total_cost * 100, 1) if total_cost else 0.0,
            }
            for _, row in expenses_df.iterrows()
        ]

    # ---------------------------------------------------------------
    # ĐỘI SÁNG LẬP: kiểm tra tổng equity có khớp 100% không — cảnh báo sớm
    # nếu file bị nhập sai/thiếu founder.
    # ---------------------------------------------------------------
    if founders_df is not None and "Equity" in founders_df.columns:
        total_equity = founders_df["Equity"].astype(float).sum()
        result["team_summary"] = {
            "founder_count": len(founders_df),
            "total_equity_pct": round(total_equity, 1),
        }
        if abs(total_equity - 100) > 1:
            result["warnings"].append(
                f"Tổng % Equity của các nhà sáng lập là {total_equity:.1f}%, không khớp 100% — kiểm tra lại sheet 02_Founders."
            )

    # ---------------------------------------------------------------
    # VỐN ĐÃ GỌI: đối chiếu tổng vốn đã gọi với Cash Balance trong KPIs để
    # người dùng thấy nhanh phần vốn đã "đốt" tới thời điểm hiện tại.
    # ---------------------------------------------------------------
    if funding_df is not None and "Amount" in funding_df.columns:
        total_raised = funding_df["Amount"].astype(float).sum()
        cash_balance = _safe_float(kpis.get("Cash Balance"))
        result["funding_summary"] = {
            "total_raised": round(total_raised, 0),
            "cash_balance": cash_balance,
            "burned_so_far": round(total_raised - cash_balance, 0) if total_raised else None,
        }

    # ---------------------------------------------------------------
    # KPI: trước đây chỉ lấy Cash Balance/Burn Rate, các chỉ số sức khỏe
    # startup quan trọng khác (CAC, LTV, LTV/CAC, ARPU, Runway) bị bỏ qua
    # hoàn toàn dù đã có sẵn trong sheet 07_KPIs. Đối chiếu luôn Runway khai
    # báo với Runway tính ra từ Cash Balance / Burn Rate để phát hiện lệch.
    # ---------------------------------------------------------------
    if kpis:
        kpi_summary = {k: _safe_float(v) for k, v in kpis.items() if k not in ("Cash Balance", "Burn Rate")}
        result["startup_kpis_summary"] = kpi_summary
        cash_balance = _safe_float(kpis.get("Cash Balance"))
        burn_rate = _safe_float(kpis.get("Burn Rate"))
        if "Runway (months)" in kpis and burn_rate > 0:
            computed_runway = cash_balance / burn_rate
            declared_runway = _safe_float(kpis.get("Runway (months)"))
            if declared_runway > 0 and abs(computed_runway - declared_runway) / declared_runway > 0.15:
                result["warnings"].append(
                    f"Runway khai báo trong KPIs ({declared_runway:.1f} tháng) lệch khá nhiều so với "
                    f"Cash Balance/Burn Rate tính ra ({computed_runway:.1f} tháng) — nên kiểm tra lại số liệu."
                )

    if historical_trends:
        result["historical_trends"] = historical_trends
    if suggested_scenario:
        result["suggested_scenario_params"] = suggested_scenario

    # ---------------------------------------------------------------
    # ROADMAP: tự tìm mốc gọi vốn tiếp theo (chứa từ "round", không phân
    # biệt hoa/thường — vd "Seed Round") để gợi ý months_to_next_round thay
    # vì luôn mặc định cứng 12 tháng.
    # ---------------------------------------------------------------
    if roadmap_df is not None and {"Quarter", "Milestone"}.issubset(roadmap_df.columns):
        funding_rows = roadmap_df[roadmap_df["Milestone"].astype(str).str.contains("round", case=False, na=False)]
        if len(funding_rows) > 0:
            next_round = funding_rows.iloc[0]
            months_ahead = _parse_quarter_to_months_ahead(str(next_round.get("Quarter", "")))
            if months_ahead is not None:
                suggested_scenario["months_to_next_round"] = months_ahead
                result["suggested_scenario_params"] = suggested_scenario
                result["roadmap_next_funding_round"] = {
                    "milestone": str(next_round.get("Milestone", "")),
                    "quarter": str(next_round.get("Quarter", "")),
                    "months_ahead": months_ahead,
                }

    return result

# =====================================================================
# 9. API MÔ PHỎNG MỤC TIÊU TÀI CHÍNH (Monte Carlo) — thay công thức FV đơn
# =====================================================================
# TRƯỚC ĐÂY (phía frontend): dùng 1 công thức lãi kép cố định (Future Value)
# cho ra ĐÚNG 1 con số duy nhất — không phản ánh được rủi ro biến động thị
# trường (lợi nhuận đầu tư không cố định qua từng tháng). SME/Startup Twin đã
# dùng Monte Carlo 5000 kịch bản thật; giờ đồng bộ Mục tiêu theo cùng cách
# tiếp cận — trả về XÁC SUẤT đạt mục tiêu thay vì khẳng định chắc nịch.
class GoalSimulationInput(BaseModel):
    initial_capital: float = 0.0
    monthly_saving: float = 0.0
    years: float = Field(..., gt=0, le=50)  # 1 tháng - 50 năm; ngăn vòng lặp NumPy 5000xN*12 quá nặng
    expected_annual_return: float = 0.08
    return_volatility: float = 0.15  # Độ biến động lợi nhuận/năm (tiết kiệm ~1-2%, trái phiếu ~5%, cổ phiếu ~15-25%)
    target_amount: float
    annual_inflation_rate: float = 0.04
    num_simulations: int = Field(default=5000, ge=100, le=20000)
    
    # Các biến dành cho vay đòn bẩy
    is_leverage: bool = False
    loan_amount: float = 0.0
    loan_interest_rate: float = 0.0
    loan_term_years: float = 0.0

@app.post("/api/simulate_goal")
def simulate_goal(data: GoalSimulationInput):
    months = max(1, round(data.years * 12))
    n = max(100, min(20000, data.num_simulations))  # chặn biên hợp lý, tránh lạm dụng tài nguyên server

    monthly_return_mean = data.expected_annual_return / 12
    monthly_vol = data.return_volatility / np.sqrt(12)

    # Mỗi tháng, mỗi kịch bản có 1 hệ số tăng trưởng ngẫu nhiên quanh lợi nhuận kỳ vọng
    growth_factors = np.random.normal(1 + monthly_return_mean, monthly_vol, (n, months))
    growth_factors = np.clip(growth_factors, 0.5, 2.0)  # chặn biên độ, tránh giá trị phi thực tế

    if data.is_leverage:
        # Tính trả góp gốc lãi đều hàng tháng (PMT)
        monthly_pmt = 0.0
        if data.loan_term_years > 0 and data.loan_interest_rate > 0:
            monthly_loan_rate = data.loan_interest_rate / 12
            total_payments = round(data.loan_term_years * 12)
            monthly_pmt = data.loan_amount * (monthly_loan_rate * (1 + monthly_loan_rate)**total_payments) / ((1 + monthly_loan_rate)**total_payments - 1)
        
        asset_value = np.full(n, data.target_amount, dtype=float)
        remaining_loan = data.loan_amount
        
        trajectory_median = np.zeros(months)
        for t in range(months):
            asset_value = asset_value * growth_factors[:, t]
            
            if remaining_loan > 0:
                interest = remaining_loan * (data.loan_interest_rate / 12)
                principal = monthly_pmt - interest
                if principal > remaining_loan:
                    principal = remaining_loan
                remaining_loan -= principal
                
            trajectory_median[t] = np.median(asset_value) - remaining_loan
            
        total_contributed = data.initial_capital + (monthly_pmt * min(months, round(data.loan_term_years * 12)))
        inflated_target = total_contributed * ((1 + data.annual_inflation_rate) ** data.years)
        
        final_net_equity = asset_value - remaining_loan
        prob_success = float(np.mean(final_net_equity >= inflated_target) * 100)
        
        median_fv = float(np.median(final_net_equity))
        p10 = float(np.percentile(final_net_equity, 10))
        p90 = float(np.percentile(final_net_equity, 90))
        
        return {
            "probability_success": round(prob_success, 1),
            "inflated_target": round(inflated_target, 0),
            "median_future_value": round(median_fv, 0),
            "p10_future_value": round(p10, 0),
            "p90_future_value": round(p90, 0),
            "total_contributed": round(total_contributed, 0),
            "trajectory": [round(float(x), 0) for x in trajectory_median.tolist()],
        }
    else:
        balance = np.full(n, data.initial_capital, dtype=float)
        trajectory_median = np.zeros(months)
        for t in range(months):
            balance = balance * growth_factors[:, t] + data.monthly_saving
            trajectory_median[t] = np.median(balance)

        inflated_target = data.target_amount * ((1 + data.annual_inflation_rate) ** data.years)
        prob_success = float(np.mean(balance >= inflated_target) * 100)

        total_contributed = data.initial_capital + data.monthly_saving * months
        median_fv = float(np.median(balance))
        p10 = float(np.percentile(balance, 10))
        p90 = float(np.percentile(balance, 90))

        return {
            "probability_success": round(prob_success, 1),
            "inflated_target": round(inflated_target, 0),
            "median_future_value": round(median_fv, 0),
            "p10_future_value": round(p10, 0),
            "p90_future_value": round(p90, 0),
            "total_contributed": round(total_contributed, 0),
            "trajectory": [round(float(x), 0) for x in trajectory_median.tolist()],
        }

# =====================================================================
# 9b. API MÔ PHỎNG ĐÁNH ĐỔI & CÂN BẰNG TẢI ĐA MỤC TIÊU (Ý TƯỞNG 2)
# =====================================================================
class MultiGoalItem(BaseModel):
    id: Optional[Union[str, int]] = None
    name: str
    amount: float
    deadline: int  # Năm hoàn thành (ví dụ: 2028, 2033)
    expected_return: float = 0.08
    is_leverage: bool = False
    equity: float = 0.0
    loan_rate: float = 0.0
    loan_term: float = 0.0
    priority: int = 1  # 1: Cao, 2: Trung bình, 3: Thấp

class MultiGoalTradeoffInput(BaseModel):
    current_income: float
    current_expense: float
    current_investments: float = 0.0
    emergency_fund: float = 0.0
    goals: List[MultiGoalItem]
    annual_inflation_rate: float = 0.04
    num_simulations: int = Field(default=3000, ge=500, le=10000)

@app.post("/api/simulate_multi_goal_tradeoff")
def simulate_multi_goal_tradeoff(data: MultiGoalTradeoffInput):
    if not data.goals:
        raise HTTPException(status_code=400, detail="Cần ít nhất 1 mục tiêu để phân tích.")
    
    current_year = datetime.now().year
    n_sims = data.num_simulations
    inf_rate = data.annual_inflation_rate
    monthly_surplus = max(0.0, data.current_income - data.current_expense)
    num_goals = len(data.goals)

    # Chuẩn bị thông tin từng mục tiêu
    goal_metas = []
    max_months = 12
    for g in data.goals:
        years = max(1, g.deadline - current_year)
        months = years * 12
        if months > max_months:
            max_months = months
        inflated_target = g.amount * ((1 + inf_rate) ** years) if not g.is_leverage else g.amount
        
        # Tính PMT trả góp nếu có vay
        monthly_pmt = 0.0
        loan_amt = max(0.0, g.amount - g.equity) if g.is_leverage else 0.0
        if g.is_leverage and g.loan_term > 0 and g.loan_rate > 0 and loan_amt > 0:
            r = (g.loan_rate / 100.0) / 12.0
            n_pmt = round(g.loan_term * 12)
            monthly_pmt = loan_amt * (r * (1 + r)**n_pmt) / ((1 + r)**n_pmt - 1)
        elif g.is_leverage and g.loan_term > 0 and loan_amt > 0:
            monthly_pmt = loan_amt / round(g.loan_term * 12)

        goal_metas.append({
            "goal": g,
            "years": years,
            "months": months,
            "inflated_target": inflated_target,
            "monthly_pmt": monthly_pmt,
            "loan_amount": loan_amt
        })

    # Giới hạn max_months tối đa 30 năm (360 tháng) để tối ưu bộ nhớ
    max_months = min(360, max_months)

    # Định nghĩa 3 chiến lược: Waterfall (Tuần tự), Proportional (Chia đều tỷ trọng), Balanced (Cân bằng lãi kép)
    strategies = ["waterfall", "proportional", "balanced"]
    strategy_results = {}

    for strat in strategies:
        goal_stats = []
        total_final_equity = 0.0

        for idx, gm in enumerate(goal_metas):
            g = gm["goal"]
            months = gm["months"]
            years = gm["years"]
            inflated_tgt = gm["inflated_target"]
            ret_mean = g.expected_return / 12.0
            ret_vol = min(0.25, max(0.03, g.expected_return * 1.3)) / np.sqrt(12)

            # Sốc thị trường ngẫu nhiên
            growth_shocks = np.random.normal(1.0 + ret_mean, ret_vol, (n_sims, months))
            growth_shocks = np.clip(growth_shocks, 0.6, 1.8)

            if g.is_leverage:
                # Mục tiêu vay mua tài sản (Đòn bẩy)
                init_cap = min(g.equity, data.current_investments / num_goals)
                asset_val = np.full(n_sims, g.amount, dtype=float)
                rem_loan = gm["loan_amount"]
                pmt = gm["monthly_pmt"]
                
                for t in range(months):
                    asset_val = asset_val * growth_shocks[:, t]
                    if rem_loan > 0 and pmt > 0:
                        interest = rem_loan * ((g.loan_rate / 100.0) / 12.0)
                        principal = pmt - interest
                        if principal > rem_loan:
                            principal = rem_loan
                        rem_loan -= principal

                total_paid = g.equity + (pmt * min(months, round(g.loan_term * 12)))
                inflated_benchmark = total_paid * ((1 + inf_rate) ** years)
                final_equity = asset_val - max(0.0, rem_loan)
                prob_success = float(np.mean(final_equity >= inflated_benchmark) * 100)
                median_fv = float(np.median(final_equity))
                shortfall = max(0.0, float(inflated_benchmark - median_fv))

                goal_stats.append({
                    "name": g.name,
                    "deadline": g.deadline,
                    "is_leverage": True,
                    "target_amount": g.amount,
                    "inflated_target": round(inflated_benchmark, 0),
                    "median_future_value": round(median_fv, 0),
                    "probability_success": round(prob_success, 1),
                    "shortfall": round(shortfall, 0),
                    "status": "feasible" if prob_success >= 75 else ("moderate" if prob_success >= 45 else "risk")
                })
                total_final_equity += median_fv
            else:
                # Mục tiêu tích lũy thông thường
                # Phân bổ dòng tiền thặng dư theo chiến lược
                if strat == "waterfall":
                    # Tuần tự: Ưu tiên mục tiêu có hạn gần nhất (idx == 0 hưởng tỷ trọng cao)
                    weight = 0.85 if idx == 0 else (0.15 / max(1, num_goals - 1))
                    init_cap = data.current_investments if idx == 0 else 0.0
                elif strat == "proportional":
                    # Chia đều theo tỷ trọng giá trị mục tiêu
                    total_all_amounts = sum(item["goal"].amount for item in goal_metas) or 1.0
                    weight = g.amount / total_all_amounts
                    init_cap = data.current_investments * weight
                else: # balanced
                    # Cân bằng: Ưu tiên lợi suất cao & kỳ hạn dài để tối đa lãi kép
                    weight = 1.0 / num_goals
                    if g.expected_return >= 0.10:
                        weight *= 1.3
                    init_cap = data.current_investments / num_goals

                allocated_monthly_saving = monthly_surplus * weight
                balance = np.full(n_sims, init_cap, dtype=float)

                for t in range(months):
                    balance = balance * growth_shocks[:, t] + allocated_monthly_saving

                prob_success = float(np.mean(balance >= inflated_tgt) * 100)
                median_fv = float(np.median(balance))
                shortfall = max(0.0, float(inflated_tgt - median_fv))

                goal_stats.append({
                    "name": g.name,
                    "deadline": g.deadline,
                    "is_leverage": False,
                    "target_amount": g.amount,
                    "inflated_target": round(inflated_tgt, 0),
                    "median_future_value": round(median_fv, 0),
                    "allocated_monthly_saving": round(allocated_monthly_saving, 0),
                    "probability_success": round(prob_success, 1),
                    "shortfall": round(shortfall, 0),
                    "status": "feasible" if prob_success >= 75 else ("moderate" if prob_success >= 45 else "risk")
                })
                total_final_equity += median_fv

        avg_prob = sum(gs["probability_success"] for gs in goal_stats) / max(1, len(goal_stats))
        strategy_results[strat] = {
            "goals": goal_stats,
            "average_probability": round(avg_prob, 1),
            "total_projected_equity": round(total_final_equity, 0)
        }

    # Lựa chọn chiến lược tối ưu nhất
    best_strat = max(strategies, key=lambda s: strategy_results[s]["average_probability"] * 0.7 + (strategy_results[s]["total_projected_equity"] / 1e9) * 0.3)
    
    # Tạo lời khuyên AI Rationale
    rationales = {
        "waterfall": "Chiến lược Tuần tự (Waterfall) dồn 85% thặng dư cho mục tiêu gần nhất giúp bạn nhanh chóng hoàn thành mục tiêu ngắn hạn, sau đó giải phóng 100% dòng tiền dồn cho mục tiêu lớn tiếp theo.",
        "proportional": "Chiến lược Chia đều theo Tỷ trọng (Proportional) giúp các mục tiêu tăng trưởng song song, đảm bảo không có mục tiêu nào bị bỏ rơi hoàn toàn.",
        "balanced": "Chiến lược Cân bằng (Balanced) tối ưu hóa lãi kép bằng cách ưu tiên phân bổ vào các tài sản có lợi suất cao, giúp tổng tài sản ròng cuối kỳ đạt mức lớn nhất."
    }

    return {
        "monthly_surplus": round(monthly_surplus, 0),
        "total_investments_used": round(data.current_investments, 0),
        "strategies": strategy_results,
        "recommended_strategy": best_strat,
        "ai_recommendation": rationales.get(best_strat, rationales["waterfall"])
    }

# =====================================================================
# 10. AI CHAT PROXY (Gemini 3.6 Flash với Function / Tool Calling)
# =====================================================================
class AiChatMessage(BaseModel):
    role: str   # "user" | "assistant" | "system"
    content: str

class AiChatInput(BaseModel):
    messages: List[AiChatMessage]
    user_api_key: Optional[str] = None
    model: Optional[str] = "gemini-3.6-flash"
    max_tokens: int = Field(default=500, ge=50, le=2000)
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)

@app.post("/api/ai_chat")
async def ai_chat(data: AiChatInput):
    api_key = data.user_api_key if data.user_api_key else os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise HTTPException(
            status_code=400, 
            detail="Chưa cấu hình GEMINI_API_KEY trên server hoặc qua giao diện cài đặt Co-pilot."
        )

    # Convert tools to Gemini format
    gemini_tools = [{
        "function_declarations": [
            {
                "name": "search_stock",
                "description": "Lấy giá và thông tin cơ bản của một mã cổ phiếu Việt Nam (ví dụ: FPT, HPG, VCB). Bắt buộc dùng hàm này nếu người dùng hỏi giá cổ phiếu mà không có sẵn trong context.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "symbol": {"type": "STRING", "description": "Mã cổ phiếu cần tra cứu (VD: FPT)"}
                    },
                    "required": ["symbol"]
                }
            },
            {
                "name": "search_crypto",
                "description": "Lấy giá và thông tin cơ bản của một đồng tiền mã hoá (Crypto). Bắt buộc dùng hàm này nếu người dùng hỏi giá coin mà không có sẵn trong context.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "query": {"type": "STRING", "description": "Tên hoặc mã của đồng tiền mã hoá (VD: bitcoin, btc, solana)"}
                    },
                    "required": ["query"]
                }
            }
        ]
    }]

    # Parse messages
    system_instruction = ""
    gemini_contents = []
    
    for msg in data.messages:
        # Nếu msg là dict thì dùng get, nếu là object (Pydantic) thì .model_dump()
        msg_dict = msg if isinstance(msg, dict) else msg.model_dump()
        role = msg_dict.get("role", "user")
        content = msg_dict.get("content", "")
        
        if role == "system":
            system_instruction = content
        else:
            g_role = "model" if role == "assistant" else "user"
            gemini_contents.append({
                "role": g_role,
                "parts": [{"text": content}]
            })

    payload = {
        "contents": gemini_contents,
        "tools": gemini_tools
    }
    if system_instruction:
        payload["system_instruction"] = {"parts": [{"text": system_instruction}]}
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        max_tool_loops = 3
        loops_count = 0
        
        while loops_count < max_tool_loops:
            loops_count += 1
            
            try:
                res = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent?key={api_key}",
                    json=payload
                )
                res.raise_for_status()
                result = res.json()
            except httpx.HTTPStatusError as e:
                logger.error(f"[gemini_ai_chat] HTTP Lỗi: {e.response.text}")
                if e.response.status_code == 401:
                    raise HTTPException(status_code=401, detail="API Key không hợp lệ hoặc đã hết hạn. Vui lòng nhập API Key cá nhân trong mục Cài đặt.")
                elif e.response.status_code == 429:
                    raise HTTPException(status_code=429, detail="Đã hết lượt sử dụng API (Quota Exceeded). Vui lòng cấu hình API Key cá nhân.")
                raise HTTPException(status_code=500, detail="Lỗi khi gọi Gemini API.")
            except Exception as e:
                logger.error(f"[gemini_ai_chat] Lỗi: {e}")
                raise HTTPException(status_code=500, detail="Lỗi khi gọi Gemini API.")

            candidates = result.get("candidates", [])
            if not candidates:
                return {"answer": "Không có phản hồi từ AI."}
                
            first_candidate = candidates[0]
            parts = first_candidate.get("content", {}).get("parts", [])
            
            # Kiểm tra xem có functionCall không
            function_calls = [p.get("functionCall") for p in parts if "functionCall" in p]
            
            if function_calls:
                # Thêm response của model vào mảng lịch sử
                payload["contents"].append(first_candidate.get("content"))
                
                # Thực hiện tool calls và gom kết quả
                function_responses = []
                for fcall in function_calls:
                    fn_name = fcall.get("name")
                    fn_args = fcall.get("args", {})
                    
                    tool_result_dict = {}
                    if fn_name == "search_stock":
                        try:
                            tool_result_dict = await search_stock(fn_args.get("symbol", ""))
                        except Exception as e:
                            tool_result_dict = {"error": str(e)}
                    elif fn_name == "search_crypto":
                        try:
                            tool_result_dict = await search_crypto(fn_args.get("query", ""))
                        except Exception as e:
                            tool_result_dict = {"error": str(e)}
                            
                    function_responses.append({
                        "functionResponse": {
                            "name": fn_name,
                            "response": tool_result_dict
                        }
                    })
                
                # Append phần functionResponse với role="user"
                payload["contents"].append({
                    "role": "user",
                    "parts": function_responses
                })
                
                continue  # Vòng lặp tiếp theo (gọi lại API)
            
            else:
                # Không có function calls -> trả về text
                text = ""
                for p in parts:
                    if "text" in p:
                        text += p["text"]
                return {"answer": text.strip(), "model_used": "gemini-3.6-flash"}

        raise HTTPException(status_code=500, detail="AI mắc kẹt vào vòng lặp gọi tool.")


# =====================================================================
# 8. API GEMINI: AI EXECUTIVE SUMMARY & CO-PILOT
# =====================================================================
class GeminiSummaryInput(BaseModel):
    simulation_type: str
    context_data: dict
    user_api_key: Optional[str] = None

@app.post("/api/generate_summary")
async def generate_summary(data: GeminiSummaryInput):
    api_key = data.user_api_key if data.user_api_key else os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return {
            "summary": f"**[Chưa cấu hình API Key]** Báo cáo mô phỏng cho {data.simulation_type}. Để nhận phân tích chuyên sâu từ AI, vui lòng nhập Gemini API Key trong menu Co-pilot hoặc cấu hình GEMINI_API_KEY trên server."
        }
    
    sim_type = data.simulation_type.lower()
    base_persona = "Bạn là một chuyên gia tài chính cao cấp (CFO/Financial Advisor)."
    format_req = "Viết một Executive Summary ngắn gọn (khoảng 150-200 chữ), nêu bật rủi ro cốt lõi và cơ hội/lời khuyên hành động. Trình bày bằng Markdown (dùng danh sách, in đậm) chuyên nghiệp, dễ đọc."
    
    if "startup" in sim_type:
        prompt = (
            f"{base_persona} Phân tích kết quả mô phỏng Monte Carlo của một Startup.\n"
            f"Tập trung đánh giá: Tốc độ đốt tiền (Burn rate), Tháng cạn tiền (Runway trung vị), "
            f"và Xác suất sống sót (Survival probability) đến vòng gọi vốn tiếp theo. Đưa ra cảnh báo sớm nếu runway quá ngắn.\n"
            f"{format_req}\n\nDữ liệu: {json.dumps(data.context_data, ensure_ascii=False)}"
        )
    elif "sme" in sim_type or "doanh nghiệp" in sim_type:
        prompt = (
            f"{base_persona} Phân tích kết quả mô phỏng Monte Carlo của một Doanh nghiệp vừa và nhỏ (SME).\n"
            f"Tập trung đánh giá: Quỹ dự phòng (Cash reserves), "
            f"và Xác suất phá sản/thanh khoản âm (Bankruptcy probability). Gợi ý hướng tối ưu dòng tiền.\n"
            f"{format_req}\n\nDữ liệu: {json.dumps(data.context_data, ensure_ascii=False)}"
        )
    elif "mục tiêu" in sim_type or "goal" in sim_type:
        prompt = (
            f"{base_persona} Phân tích kết quả mô phỏng tích luỹ tài sản/mục tiêu tài chính.\n"
            f"Tập trung đánh giá: Xác suất đạt mục tiêu (Success probability), mức độ ảnh hưởng của lạm phát làm tăng giá trị mục tiêu thực tế (Inflated Target), "
            f"và so sánh rủi ro biến động thị trường.\n"
            f"{format_req}\n\nDữ liệu: {json.dumps(data.context_data, ensure_ascii=False)}"
        )
    else:
        prompt = (
            f"{base_persona} Phân tích kết quả mô phỏng tài chính cá nhân.\n"
            f"Tập trung đánh giá: Tài sản ròng tương lai, xác suất thành công.\n"
            f"{format_req}\n\nDữ liệu: {json.dumps(data.context_data, ensure_ascii=False)}"
        )

    async with httpx.AsyncClient() as client:
        try:
            res = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent?key={api_key}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}]
                },
                timeout=20.0
            )
            res.raise_for_status()
            result = res.json()
            text = result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
            return {"summary": text.strip()}
        except httpx.HTTPStatusError as e:
            logger.error(f"[gemini_summary] HTTP Lỗi: {e.response.text}")
            if e.response.status_code == 401:
                raise HTTPException(status_code=401, detail="API Key không hợp lệ hoặc đã hết hạn. Vui lòng nhập API Key cá nhân trong menu Co-pilot.")
            elif e.response.status_code == 429:
                raise HTTPException(status_code=429, detail="Đã hết lượt sử dụng API (Quota Exceeded). Vui lòng cấu hình API Key cá nhân.")
            raise HTTPException(status_code=500, detail="Lỗi khi gọi Gemini API.")
        except Exception as e:
            logger.error(f"[gemini_summary] Lỗi: {e}")
            raise HTTPException(status_code=500, detail="Lỗi khi gọi Gemini API.")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)