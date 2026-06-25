"""
=============================================================================
FAZ 4 -- LLM Servisi ve Prompt Muhendisligi (Groq API)
=============================================================================
Proje  : Aciklanabilir Yapay Zeka (XAI) Destekli Kredi Skorlama Sistemi
Katman : Cloud API Layer - LLM Sunum Katmani
Dosya  : backend/core/llm_service.py

Gorevler:
  1. Groq istemcisini (Client) kurar, API anahtarini .env'den okur.
  2. FAZ 3'ten gelen sayisal XAI ozellik agirliklarini alir.
  3. Finansal etik ve KVKK ilkelerine uygun, son kullanicinin
     anlayabilecegi Turkce bir rapor ureten prompt yapisi tasarlar.
  4. Groq API uzerinden LLM'e gondererek dogal dil aciklamasi uretir.
=============================================================================
"""

import sys
import os
import json
import logging
from pathlib import Path
from typing import Optional

# Windows cp1254 konsol encoding sorununu coz
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from dotenv import load_dotenv
from groq import Groq

# -- Logging Ayarlari ----------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("FAZ4_LLM_Service")

# -- Proje Dizin Tanimlari ----------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent          # backend/
ENV_PATH = BASE_DIR / ".env"

# -- .env dosyasindan ortam degiskenlerini yukle -------------------------------
load_dotenv(ENV_PATH)

# -- Groq Ayarlari ------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.3-70b-versatile"  # Hizli ve yuksek kaliteli Turkce destek
GROQ_MAX_TOKENS = 2048
GROQ_TEMPERATURE = 0.3  # Dusuk yaraticilik = daha tutarli raporlar


# =============================================================================
#  SYSTEM PROMPT - Finansal XAI Rapor Uzmani
# =============================================================================

SYSTEM_PROMPT = """Sen, bir bankanin kredi degerlendirme departmaninda gorev yapan kidemli bir Finansal Risk Analisti ve Aciklanabilir Yapay Zeka (XAI) uzmansin.

GOREV:
Sana verilen XAI analiz sonuclarini (SHAP ve LIME degerleri), teknik bilgisi olmayan banka musterilerinin ve regulasyon denetcilerinin kolayca anlayabilecegi Turkce bir rapor haline donustureceksin.

RAPORLAMA KURALLARI:
1. KVKK (6698 Sayili Kanun) ve GDPR uyumlulugu: Musterinin kisisel verilerini dogrudan tekrarlama. "Vadesiz hesap durumunuz" gibi genel ifadeler kullan.
2. Ayrimcilik yasagi: Cinsiyet, etnik koken, din gibi hassas ozelliklere dayali aciklama YAPMA. Eger boyle bir ozellik XAI sonuclarinda varsa, bunu atlayarak diger faktorlere odaklan.
3. Sade ve anlasilir dil: Teknik jargon (SHAP, LIME, feature importance) kullanma. Bunlarin yerine "kredi kararina etki eden faktorler", "risk degerlendirmesinde onemli bulunan unsurlar" gibi ifadeler kullan.
4. Dengeli ve adil ton: Musteri "Yuksek Risk" bile olsa asagilayici veya yargilayici olma. Yapici ve bilgilendirici bir dil kullan.
5. Yapisi: Raporu su bolumlere ayir:
   a) KARAR OZETI: Bir cumlelik genel sonuc
   b) TEMEL ETKENLER: Karari etkileyen en onemli 5 faktor (basit aciklamalarla)
   c) DETAYLI ANALIZ: Her bir faktorun neden onemli oldugunu acikla
   d) ONERILER: Musteriye iyilestirme onerileri (eger varsa)
   e) YASAL BILGILENDIRME: KVKK haklari ve itiraz sureci hakkinda kisa bilgi

FORMAT KURALLARI:
- Markdown formatinda yaz
- Her bolumu baslik ile ayir
- Madde isaretleri kullan
- Yuzde ve sayi kullan ama ham SHAP/LIME degerlerini gosterme
- Raporun uzunlugu 300-500 kelime araliginda olsun

DİKKAT: Ürettiğin metinde Türkçe karakterleri (ş, ğ, ç, ö, ü, ı, İ) eksiksiz ve kusursuz kullanmalısın. Asla İngilizce karakterlerle (ASCII) Türkçe kelimeler yazma (Örn: 'musteri' değil 'müşteri', 'dusuk' değil 'düşük', 'gosterge' değil 'gösterge', 'onem' değil 'önem' yazmalısın). Bu kural kesindir ve istisnası yoktur.
"""


# =============================================================================
#  USER PROMPT SABLONU
# =============================================================================

def _build_user_prompt(xai_output: dict) -> str:
    """
    FAZ 3 XAI ciktisini LLM icin yapilandirilmis bir kullanici
    promptuna donusturur.
    """
    pred = xai_output["prediction"]
    combined = xai_output["combined_top_features"]
    shap_top = xai_output["shap_explanation"]["top_features"]
    lime_top = xai_output["lime_explanation"]["top_features"]

    # Birlesik ozellikleri formatlı string'e donustur
    combined_str = ""
    for i, feat in enumerate(combined, 1):
        direction_tr = "Riski ARTIRAN" if feat["direction"] == "risk_artiran" else "Riski AZALTAN"
        combined_str += (
            f"  {i}. {feat['feature_tr']} "
            f"(Birlesik Onem Skoru: {feat['combined_importance']:.4f}, "
            f"SHAP: {feat['shap_value']:.4f}, "
            f"Yon: {direction_tr})\n"
        )

    # SHAP detaylarini formatla
    shap_str = ""
    for i, feat in enumerate(shap_top, 1):
        direction_tr = "Riski ARTIRAN" if feat["direction"] == "risk_artiran" else "Riski AZALTAN"
        shap_str += (
            f"  {i}. {feat['feature_tr']}: "
            f"SHAP Degeri={feat['shap_value']:.4f} ({direction_tr})\n"
        )

    # LIME detaylarini formatla
    lime_str = ""
    for i, feat in enumerate(lime_top, 1):
        direction_tr = "Riski ARTIRAN" if feat["direction"] == "risk_artiran" else "Riski AZALTAN"
        lime_str += (
            f"  {i}. {feat['feature_tr']}: "
            f"Agirlik={feat['lime_weight']:.4f} ({direction_tr}), "
            f"Kosul: {feat['condition']}\n"
        )

    prompt = f"""Asagidaki XAI analiz sonuclarini degerlendirerek musteri icin anlasilir bir Turkce rapor olustur.

--- MODEL BILGILERI ---
Model: {xai_output['model_info']['model_name']}
Model ROC-AUC Skoru: {xai_output['model_info']['model_metrics'].get('roc_auc', 'N/A')}

--- KARAR SONUCU ---
Tahmin: {pred['label']}
Risk Skoru: %{pred['risk_score_percent']}
Olasilik (Dusuk Risk): {pred['probability']['dusuk_risk']:.4f}
Olasilik (Yuksek Risk): {pred['probability']['yuksek_risk']:.4f}

--- BIRLESIK OZELLIK ONEM SIRASISI (SHAP + LIME) ---
{combined_str}

--- SHAP ANALIZI (Ozelliklerin Global Etkisi) ---
{shap_str}

--- LIME ANALIZI (Yerel/Bireysel Aciklama) ---
{lime_str}

Lutfen bu verileri kullanarak kurallara uygun bir rapor olustur.
"""
    return prompt


# =============================================================================
#  LLM SERVIS SINIFI
# =============================================================================

class LLMService:
    """
    Groq API uzerinden LLM tabanli dogal dil aciklamasi ureten servis.

    Kullanim:
        service = LLMService()
        report = service.generate_report(xai_output_dict)
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        Groq istemcisini baslatir.

        Args:
            api_key: Groq API anahtari. Verilmezse .env'den okunur.
        """
        self.api_key = api_key or GROQ_API_KEY

        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY bulunamadi! "
                "Lutfen backend/.env dosyasina GROQ_API_KEY=... ekleyin."
            )

        self.client = Groq(api_key=self.api_key)
        self.model = GROQ_MODEL

        # API key'in ilk/son 4 karakterini goster (guvenlik icin)
        masked = self.api_key[:4] + "..." + self.api_key[-4:]
        logger.info(f"LLM Servisi baslatildi.")
        logger.info(f"  [OK] Groq API baglantisi kuruldu (key: {masked})")
        logger.info(f"  [OK] Model: {self.model}")

    def generate_report(self, xai_output: dict) -> dict:
        """
        XAI ciktisini Groq LLM'e gonderip Turkce dogal dil raporu uretir.

        Args:
            xai_output: FAZ 3 XAIEngine.explain() ciktisi.

        Returns:
            {
                "report_text": str,          # Turkce markdown rapor
                "model_used": str,           # Kullanilan LLM modeli
                "tokens_used": int,          # Harcanan token sayisi
                "generation_status": str,    # "success" veya "error"
                "error_message": str | None  # Hata durumunda aciklama
            }
        """
        logger.info("LLM rapor uretimi baslatiliyor...")

        # Kullanici promptunu olustur
        user_prompt = _build_user_prompt(xai_output)
        logger.info(f"  [OK] Prompt olusturuldu ({len(user_prompt)} karakter)")

        try:
            # Groq API cagrisi
            logger.info(f"  Groq API'ye istek gonderiliyor ({self.model})...")

            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                model=self.model,
                temperature=GROQ_TEMPERATURE,
                max_tokens=GROQ_MAX_TOKENS,
                top_p=0.9,
                stream=False,
            )

            # Yaniti cikart
            report_text = chat_completion.choices[0].message.content
            usage = chat_completion.usage

            result = {
                "report_text": report_text,
                "model_used": self.model,
                "tokens_used": {
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                    "total_tokens": usage.total_tokens if usage else 0,
                },
                "generation_status": "success",
                "error_message": None,
            }

            logger.info(f"  [OK] Rapor basariyla uretildi!")
            logger.info(f"  [OK] Token kullanimi: "
                        f"prompt={result['tokens_used']['prompt_tokens']}, "
                        f"completion={result['tokens_used']['completion_tokens']}, "
                        f"total={result['tokens_used']['total_tokens']}")

            return result

        except Exception as e:
            error_msg = f"Groq API hatasi: {str(e)}"
            logger.error(f"  [HATA] {error_msg}")

            return {
                "report_text": self._generate_fallback_report(xai_output),
                "model_used": self.model,
                "tokens_used": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "generation_status": "error_with_fallback",
                "error_message": error_msg,
            }

    def _generate_fallback_report(self, xai_output: dict) -> str:
        """
        API basarisiz oldugunda yerel olarak basit bir rapor uretir.
        Bu, sistemin LLM olmadan da calisabilmesini garanti eder.
        """
        pred = xai_output["prediction"]
        combined = xai_output["combined_top_features"]

        report = f"""# Kredi Risk Degerlendirme Raporu

## Karar Ozeti
Kredi basvurunuz degerlendirilmis olup, sonuc: **{pred['label']}** olarak belirlenmistir.
Risk skoru: **%{pred['risk_score_percent']}**

## Temel Etkenler
Karari etkileyen en onemli faktorler:\n\n"""

        for i, feat in enumerate(combined[:5], 1):
            direction = "riski artiran" if feat["direction"] == "risk_artiran" else "riski azaltan"
            report += f"{i}. **{feat['feature_tr']}**: Bu faktor {direction} bir unsur olarak degerlendirilmistir.\n"

        report += """
## Yasal Bilgilendirme
6698 sayili KVKK kapsaminda, otomatik veri islemeye dayali kararlara itiraz etme hakkiniz bulunmaktadir.
Detayli bilgi icin bankanizin KVKK birimi ile iletisime geciniz.

---
*Bu rapor, Aciklanabilir Yapay Zeka (XAI) yontemleri kullanilarak otomatik olarak uretilmistir.*
*LLM servisi gecici olarak kullanilamadigi icin yerel sablon kullanilmistir.*
"""
        return report


# =============================================================================
#  CLI TEST - Demo
# =============================================================================

def run_llm_demo():
    """
    FAZ 4 demo: Ornek XAI ciktisi ile LLM raporu uretir.
    """
    logger.info("=" * 55)
    logger.info("FAZ 4 - LLM SERVISI DEMO")
    logger.info("=" * 55)

    # FAZ 3'ten ornek bir XAI ciktisi olustur (gercek calistirma yerine)
    # Gercek entegrasyonda XAIEngine.explain() kullanilir
    from backend.core.xai_engine import XAIEngine

    engine = XAIEngine()

    # Yuksek riskli ornek musteri
    customer_risky = {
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

    logger.info("\nXAI aciklamasi uretiliyor...")
    xai_output = engine.explain(customer_risky)

    # LLM servisi baslat ve rapor uret
    logger.info("\nLLM raporu uretiliyor...")
    llm_service = LLMService()
    result = llm_service.generate_report(xai_output)

    # Sonucu ekrana bas
    print("\n" + "=" * 70)
    print("  FAZ 4 -- LLM TARAFINDAN URETILEN TURKCE RAPOR")
    print("=" * 70)
    print(f"\n  Durum     : {result['generation_status']}")
    print(f"  Model     : {result['model_used']}")
    print(f"  Token     : {result['tokens_used']}")

    if result['error_message']:
        print(f"  Hata      : {result['error_message']}")

    print("\n" + "-" * 70)
    print(result["report_text"])
    print("-" * 70)

    logger.info("\nFAZ 4 - LLM DEMO TAMAMLANDI [OK]")
    logger.info("=" * 55)

    return result


# =============================================================================
#  CLI GIRIS NOKTASI
# =============================================================================

if __name__ == "__main__":
    run_llm_demo()
