import sys
import os
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional
from contextlib import asynccontextmanager

# Windows cp1254 konsol encoding sorununu coz
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# -- Logging ------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("FAZ5_API")

# -- Proje kok dizini ayarla (import'lar icin) ---------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # kredi_xai_projesi/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.xai_engine import XAIEngine
from backend.core.llm_service import LLMService


# =============================================================================
#  PYDANTIC MODELLERI - Girdi / Cikti Validasyonu
# =============================================================================

class CustomerInput(BaseModel):
    """
    Musteri kredi basvuru verisi.
    Tum degerler FAZ 1'deki on isleme sonrasi formatta beklenir.
    Kategorik alanlar ordinal encoded (int), numerik alanlar scaled (float).
    """
    checking_account_status: float = Field(
        ..., description="Vadesiz hesap durumu (0-3, ordinal encoded)"
    )
    duration_months: float = Field(
        ..., description="Kredi suresi - ay (StandardScaler ile olceklenmis)"
    )
    credit_history: float = Field(
        ..., description="Kredi gecmisi (0-4, ordinal encoded)"
    )
    purpose: float = Field(
        ..., description="Kredi amaci (0-10, ordinal encoded)"
    )
    credit_amount: float = Field(
        ..., description="Kredi miktari (StandardScaler ile olceklenmis)"
    )
    savings_account: float = Field(
        ..., description="Birikim hesabi (0-4, ordinal encoded)"
    )
    employment_since: float = Field(
        ..., description="Mevcut is suresi (0-4, ordinal encoded)"
    )
    installment_rate: float = Field(
        ..., description="Taksit orani (StandardScaler ile olceklenmis)"
    )
    personal_status_sex: float = Field(
        ..., description="Kisisel durum/cinsiyet (0-4, ordinal encoded)"
    )
    other_debtors: float = Field(
        ..., description="Diger borclular (0-2, ordinal encoded)"
    )
    residence_since: float = Field(
        ..., description="Ikamet suresi (StandardScaler ile olceklenmis)"
    )
    property: float = Field(
        ..., description="Mulk durumu (0-3, ordinal encoded)"
    )
    age: float = Field(
        ..., description="Yas (StandardScaler ile olceklenmis)"
    )
    other_installment_plans: float = Field(
        ..., description="Diger taksit planlari (0-2, ordinal encoded)"
    )
    housing: float = Field(
        ..., description="Konut durumu (0-2, ordinal encoded)"
    )
    existing_credits: float = Field(
        ..., description="Mevcut kredi sayisi (StandardScaler ile olceklenmis)"
    )
    job: float = Field(
        ..., description="Meslek (0-3, ordinal encoded)"
    )
    num_dependents: float = Field(
        ..., description="Bakmakla yukumlu kisi sayisi (StandardScaler ile olceklenmis)"
    )
    telephone: float = Field(
        ..., description="Telefon (0-1, ordinal encoded)"
    )
    foreign_worker: float = Field(
        ..., description="Yabanci isci (0-1, ordinal encoded)"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "checking_account_status": 0,
                    "duration_months": 2.25,
                    "credit_history": 0,
                    "purpose": 9,
                    "credit_amount": 2.50,
                    "savings_account": 0,
                    "employment_since": 0,
                    "installment_rate": 0.92,
                    "personal_status_sex": 1,
                    "other_debtors": 0,
                    "residence_since": -0.77,
                    "property": 0,
                    "age": -1.19,
                    "other_installment_plans": 0,
                    "housing": 0,
                    "existing_credits": 1.03,
                    "job": 1,
                    "num_dependents": 2.33,
                    "telephone": 0,
                    "foreign_worker": 1,
                }
            ]
        }
    }


class CustomerRawInput(BaseModel):
    """
    Musteri kredi basvuru verisi (ham/dogal formatta).
    Kategorik alanlar string kodlar (e.g. 'A11', 'A32'), numerik alanlar normal sayilar (e.g. yas, kredi miktari).
    """
    checking_account_status: str = Field(..., description="Vadesiz hesap durumu (A11, A12, A13, A14)")
    duration_months: float = Field(..., description="Kredi suresi - ay (e.g. 24)")
    credit_history: str = Field(..., description="Kredi gecmisi (A30, A31, A32, A33, A34)")
    purpose: str = Field(..., description="Kredi amaci (A40, A41, ...)")
    credit_amount: float = Field(..., description="Kredi miktari (DM)")
    savings_account: str = Field(..., description="Birikim hesabi (A61, A62, A63, A64, A65)")
    employment_since: str = Field(..., description="Mevcut is suresi (A71, A72, A73, A74, A75)")
    installment_rate: float = Field(..., description="Taksit orani (% harcanabilir gelir)")
    personal_status_sex: str = Field(..., description="Kisisel durum/cinsiyet (A91, A92, A93, A94, A95)")
    other_debtors: str = Field(..., description="Diger borclular (A101, A102, A103)")
    residence_since: float = Field(..., description="Ikamet suresi (yil)")
    property: str = Field(..., description="Mulk durumu (A121, A122, A123, A124)")
    age: float = Field(..., description="Yas")
    other_installment_plans: str = Field(..., description="Diger taksit planlari (A141, A142, A143)")
    housing: str = Field(..., description="Konut durumu (A151, A152, A153)")
    existing_credits: float = Field(..., description="Mevcut kredi sayisi")
    job: str = Field(..., description="Meslek (A171, A172, A173, A174)")
    num_dependents: float = Field(..., description="Bakmakla yukumlu kisi sayisi")
    telephone: str = Field(..., description="Telefon (A191, A192)")
    foreign_worker: str = Field(..., description="Yabanci isci (A201, A202)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "checking_account_status": "A11",
                    "duration_months": 24.0,
                    "credit_history": "A32",
                    "purpose": "A43",
                    "credit_amount": 3000.0,
                    "savings_account": "A61",
                    "employment_since": "A73",
                    "installment_rate": 3.0,
                    "personal_status_sex": "A93",
                    "other_debtors": "A101",
                    "residence_since": 2.0,
                    "property": "A121",
                    "age": 35.0,
                    "other_installment_plans": "A143",
                    "housing": "A152",
                    "existing_credits": 1.0,
                    "job": "A173",
                    "num_dependents": 1.0,
                    "telephone": "A191",
                    "foreign_worker": "A201"
                }
            ]
        }
    }


class PredictionResult(BaseModel):

    """Tahmin sonucu."""
    label: str = Field(..., description="Risk etiketi: 'Dusuk Risk' veya 'Yuksek Risk'")
    label_binary: int = Field(..., description="Ikili etiket: 0=dusuk, 1=yuksek")
    risk_score_percent: float = Field(..., description="Risk skoru (yuzde)")
    probability: dict = Field(..., description="Sinif olasılıklari")


class FeatureContribution(BaseModel):
    """Tek bir ozelligin XAI katkisi."""
    feature: str
    feature_tr: str
    combined_importance: float
    shap_value: float
    direction: str


class LLMReport(BaseModel):
    """LLM rapor ciktisi."""
    report_text: str
    model_used: str
    tokens_used: dict
    generation_status: str
    error_message: Optional[str] = None


class ScoreResponse(BaseModel):
    """
    /api/v1/score endpoint'inin tam cikti modeli.
    """
    status: str = Field(default="success")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    processing_time_ms: float = Field(..., description="Toplam islem suresi (ms)")
    prediction: PredictionResult
    xai_analysis: dict = Field(..., description="SHAP + LIME birlesik analiz")
    llm_report: LLMReport
    model_info: dict


class HealthResponse(BaseModel):
    """Saglik kontrolu ciktisi."""
    status: str
    timestamp: str
    model_loaded: bool
    model_name: str
    xai_engine_ready: bool
    llm_service_ready: bool


# =============================================================================
#  UYGULAMA YASAM DONGUSU - Startup/Shutdown
# =============================================================================

# Global motor nesneleri
xai_engine: Optional[XAIEngine] = None
llm_service: Optional[LLMService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Uygulama baslatildiginda XAI Engine ve LLM Service'i yukler.
    Kapandiginda temizlik yapar.
    """
    global xai_engine, llm_service

    logger.info("=" * 55)
    logger.info("FastAPI servisi baslatiliyor...")
    logger.info("=" * 55)

    # XAI Engine'i baslat (model, scaler, SHAP, LIME yukle)
    try:
        xai_engine = XAIEngine()
        logger.info("[OK] XAI Engine hazir.")
    except Exception as e:
        logger.error(f"[HATA] XAI Engine baslatilamadi: {e}")
        raise

    # LLM Service'i baslat (Groq API)
    try:
        llm_service = LLMService()
        logger.info("[OK] LLM Service hazir.")
    except Exception as e:
        logger.warning(f"[UYARI] LLM Service baslatilamadi: {e}")
        logger.warning("  API fallback modu aktif - yerel sablon kullanilacak.")
        llm_service = None

    logger.info("=" * 55)
    logger.info("Tum servisler hazir. API istekleri kabul ediliyor.")
    logger.info("=" * 55)

    yield  # Uygulama calisirken burada bekler

    # Shutdown
    logger.info("FastAPI servisi kapatiliyor...")
    xai_engine = None
    llm_service = None
    logger.info("Temizlik tamamlandi.")


# =============================================================================
#  FASTAPI UYGULAMASI
# =============================================================================

app = FastAPI(
    title="XAI Kredi Skorlama API",
    description=(
        "Aciklanabilir Yapay Zeka (XAI) ve Buyuk Dil Modelleri (LLM) destekli "
        "kredi risk degerlendirme sistemi. SHAP ve LIME tabanli aciklamalar "
        "ile KVKK uyumlu Turkce raporlar uretir."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# -- CORS Middleware -----------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Gelistirme icin acik; prod'da kisitlanmali
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -- Static Files Mounting -----------------------------------------------------
frontend_dir = PROJECT_ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/frontend", StaticFiles(directory=str(frontend_dir)), name="frontend")
    logger.info(f"Frontend static files mounted at /frontend")
else:
    logger.warning(f"Frontend static folder not found at: {frontend_dir}")


# =============================================================================
#  ENDPOINT'LER
# =============================================================================

@app.get("/", tags=["UI"], response_class=HTMLResponse)
async def serve_ui():
    """Kullanici Arayuzu (Dashboard) sayfasini doner."""
    index_path = PROJECT_ROOT / "frontend" / "index.html"
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    else:
        return HTMLResponse(
            content="<h1>Frontend UI Bulunamadi</h1><p>frontend/index.html dosyasi mevcut degil.</p>",
            status_code=404
        )


@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Sistem saglik kontrolu.
    Tum katmanlarin (model, XAI, LLM) durumunu raporlar.
    """
    return HealthResponse(
        status="healthy" if xai_engine else "degraded",
        timestamp=datetime.now().isoformat(),
        model_loaded=xai_engine is not None,
        model_name=xai_engine.model_name if xai_engine else "N/A",
        xai_engine_ready=xai_engine is not None,
        llm_service_ready=llm_service is not None,
    )


@app.post("/api/v1/score", response_model=ScoreResponse, tags=["Scoring"])
async def score_credit(customer: CustomerInput):
    """
    # Kredi Risk Skorlama Endpoint'i

    Musteri verilerini alir ve su islemleri sirayla gerceklestirir:

    1. **ML Tahmin**: XGBoost modeli ile risk tahmini
    2. **SHAP Analizi**: Global ozellik onem siralaması
    3. **LIME Analizi**: Lokal/bireysel aciklama
    4. **LLM Raporu**: Turkce dogal dil aciklamasi (Groq API)

    Tum sonuclar tek bir JSON yanitinda dondurulur.
    """
    if xai_engine is None:
        raise HTTPException(
            status_code=503,
            detail="XAI Engine henuz hazir degil. Lutfen birkac saniye bekleyin."
        )

    start_time = time.time()

    try:
        # -- Adim 1: Musteri verisini dict'e cevir ---------------------------
        customer_data = customer.model_dump()
        logger.info(f"Yeni skor istegi alindi.")

        # -- Adim 2: XAI Aciklama (ML + SHAP + LIME) ------------------------
        logger.info("  XAI analizi baslatiliyor...")
        xai_output = xai_engine.explain(customer_data)

        # -- Adim 3: LLM Rapor Uretimi --------------------------------------
        logger.info("  LLM raporu uretiliyor...")
        if llm_service:
            llm_result = llm_service.generate_report(xai_output)
        else:
            # Fallback: LLM servisi yoksa yerel sablon
            llm_result = {
                "report_text": "LLM servisi aktif degil. Lutfen GROQ_API_KEY ayarlayin.",
                "model_used": "fallback",
                "tokens_used": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "generation_status": "llm_unavailable",
                "error_message": "LLM servisi baslatilamadi.",
            }

        # -- Adim 4: Yanit olustur -------------------------------------------
        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        response = ScoreResponse(
            status="success",
            timestamp=datetime.now().isoformat(),
            processing_time_ms=elapsed_ms,
            prediction=PredictionResult(
                label=xai_output["prediction"]["label"],
                label_binary=xai_output["prediction"]["label_binary"],
                risk_score_percent=xai_output["prediction"]["risk_score_percent"],
                probability=xai_output["prediction"]["probability"],
            ),
            xai_analysis={
                "shap_top_features": xai_output["shap_explanation"]["top_features"],
                "lime_top_features": xai_output["lime_explanation"]["top_features"],
                "combined_top_features": xai_output["combined_top_features"],
            },
            llm_report=LLMReport(
                report_text=llm_result["report_text"],
                model_used=llm_result["model_used"],
                tokens_used=llm_result["tokens_used"],
                generation_status=llm_result["generation_status"],
                error_message=llm_result.get("error_message"),
            ),
            model_info=xai_output["model_info"],
        )

        logger.info(f"  [OK] Skor istegi tamamlandi ({elapsed_ms} ms)")
        logger.info(f"  Sonuc: {xai_output['prediction']['label']} "
                     f"(%{xai_output['prediction']['risk_score_percent']})")

        return response

    except Exception as e:
        elapsed_ms = round((time.time() - start_time) * 1000, 2)
        logger.error(f"  [HATA] Skor islemi basarisiz ({elapsed_ms} ms): {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Kredi skorlama islemi sirasinda bir hata olustu.",
                "detail": str(e),
                "processing_time_ms": elapsed_ms,
            }
        )


@app.post("/api/v1/score_raw", response_model=ScoreResponse, tags=["Scoring"])
async def score_credit_raw(customer_raw: CustomerRawInput):
    """
    # Ham Veri Kredi Risk Skorlama Endpoint'i

    Musteri ham verilerini alir (A11, 24 ay, 3000 DM vb.) ve su islemleri sirayla gerceklestirir:

    1. **Preprocess**: Ordinal encoding ve scaling islemlerini on-the-fly yapar.
    2. **ML Tahmin**: XGBoost modeli ile risk tahmini
    3. **SHAP Analizi**: Global ozellik onem siralamasi
    4. **LIME Analizi**: Lokal/bireysel aciklama
    5. **LLM Raporu**: Turkce dogal dil aciklamasi (Groq API)

    Tum sonuclar tek bir JSON yanitinda dondurulur.
    """
    if xai_engine is None:
        raise HTTPException(
            status_code=503,
            detail="XAI Engine henuz hazir degil. Lutfen birkac saniye bekleyin."
        )

    start_time = time.time()

    try:
        # -- Adim 1: Musteri verisini dict'e cevir ---------------------------
        raw_data = customer_raw.model_dump()
        logger.info(f"Yeni ham skor istegi alindi.")

        # -- Adim 2: XAI Aciklama (ML + SHAP + LIME) ------------------------
        logger.info("  Ham verilerle XAI analizi baslatiliyor...")
        xai_output = xai_engine.explain_raw(raw_data)

        # -- Adim 3: LLM Rapor Uretimi --------------------------------------
        logger.info("  LLM raporu uretiliyor...")
        if llm_service:
            llm_result = llm_service.generate_report(xai_output)
        else:
            # Fallback
            llm_result = {
                "report_text": "LLM servisi aktif degil. Lutfen GROQ_API_KEY ayarlayin.",
                "model_used": "fallback",
                "tokens_used": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "generation_status": "llm_unavailable",
                "error_message": "LLM servisi baslatilamadi.",
            }

        # -- Adim 4: Yanit olustur -------------------------------------------
        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        response = ScoreResponse(
            status="success",
            timestamp=datetime.now().isoformat(),
            processing_time_ms=elapsed_ms,
            prediction=PredictionResult(
                label=xai_output["prediction"]["label"],
                label_binary=xai_output["prediction"]["label_binary"],
                risk_score_percent=xai_output["prediction"]["risk_score_percent"],
                probability=xai_output["prediction"]["probability"],
            ),
            xai_analysis={
                "shap_top_features": xai_output["shap_explanation"]["top_features"],
                "lime_top_features": xai_output["lime_explanation"]["top_features"],
                "combined_top_features": xai_output["combined_top_features"],
            },
            llm_report=LLMReport(
                report_text=llm_result["report_text"],
                model_used=llm_result["model_used"],
                tokens_used=llm_result["tokens_used"],
                generation_status=llm_result["generation_status"],
                error_message=llm_result.get("error_message"),
            ),
            model_info=xai_output["model_info"],
        )

        logger.info(f"  [OK] Ham skor istegi tamamlandi ({elapsed_ms} ms)")
        logger.info(f"  Sonuc: {xai_output['prediction']['label']} "
                     f"(%{xai_output['prediction']['risk_score_percent']})")

        return response

    except Exception as e:
        elapsed_ms = round((time.time() - start_time) * 1000, 2)
        logger.error(f"  [HATA] Ham skor islemi basarisiz ({elapsed_ms} ms): {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Kredi skorlama islemi sirasinda bir hata olustu.",
                "detail": str(e),
                "processing_time_ms": elapsed_ms,
            }
        )


# =============================================================================
#  CLI GIRIS NOKTASI
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    logger.info("Uvicorn ile sunucu baslatiliyor...")
    uvicorn.run(
        "backend.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
