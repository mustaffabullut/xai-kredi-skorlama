"""
=============================================================================
FAZ 3 -- XAI Aciklanabilirlik Motoru (SHAP & LIME)
=============================================================================
Proje  : Aciklanabilir Yapay Zeka (XAI) Destekli Kredi Skorlama Sistemi
Katman : Local Layer 3 - XAI Aciklanabilirlik Katmani
Dosya  : backend/core/xai_engine.py

Gorevler:
  1. FAZ 2'de kaydedilen en basarili modeli (XGBoost) yukler.
  2. Yeni bir musteri verisi geldigne SHAP (TreeExplainer) calistirir.
  3. Ayni veri icin LIME (tabular) aciklamasi uretir.
  4. Her iki yontemin sonuclarini birlestirerek, karara etki eden
     en kritik ozellikleri matematiksel olarak cikarir.
  5. FAZ 4 (LLM servisi) icin yapilandirilmis bir sozluk dondurur.
=============================================================================
"""

import sys
import json
import logging
import warnings
from pathlib import Path
from typing import Optional

# Windows cp1254 konsol encoding sorununu coz
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
import joblib
import shap
import lime
import lime.lime_tabular

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# -- Logging Ayarlari ----------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("FAZ3_XAI_Engine")

# -- Proje Dizin Tanimlari ----------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent          # backend/
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# -- Ozellik Isimleri (Turkce Karsiliklari) ------------------------------------
# XAI ciktisinin okunabilirligini artirmak icin Turkce aciklamalar
FEATURE_DESCRIPTIONS_TR = {
    "checking_account_status": "Vadesiz Hesap Durumu",
    "duration_months": "Kredi Süresi (Ay)",
    "credit_history": "Kredi Geçmişi",
    "purpose": "Kredi Amacı",
    "credit_amount": "Kredi Miktarı (TL)",
    "savings_account": "Birikim Hesabı",
    "employment_since": "Mevcut İş Süresi",
    "installment_rate": "Taksit Oranı (%)",
    "personal_status_sex": "Kişisel Durum/Cinsiyet",
    "other_debtors": "Diğer Borçlular/Garantörler",
    "residence_since": "İkamet Süresi (Yıl)",
    "property": "Mülk Durumu",
    "age": "Yaş",
    "other_installment_plans": "Diğer Taksit Planları",
    "housing": "Konut Durumu",
    "existing_credits": "Mevcut Kredi Sayısı",
    "job": "Meslek",
    "num_dependents": "Bakmakla Yükümlü Kişi",
    "telephone": "Telefon",
    "foreign_worker": "Yabancı İşçi",
}


# =============================================================================
#  MODEL ve VERI YUKLEME
# =============================================================================

class XAIEngine:
    """
    SHAP ve LIME tabanli aciklanabilirlik motoru.

    Kullanim:
        engine = XAIEngine()
        result = engine.explain(customer_data_dict)
    """

    def __init__(self):
        """Modeli, scaler'i ve egitim verisini yukler."""
        logger.info("XAI Engine baslatiliyor...")

        # Model yukle
        model_path = MODELS_DIR / "best_model.pkl"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model dosyasi bulunamadi: {model_path}. "
                "Once FAZ 2'yi calistirin."
            )
        self.model = joblib.load(model_path)
        logger.info(f"  [OK] Model yuklendi: {model_path.name}")

        # Model bilgisi
        info_path = MODELS_DIR / "best_model_info.json"
        with open(info_path, "r", encoding="utf-8") as f:
            self.model_info = json.load(f)
        self.model_name = self.model_info["model_name"]
        logger.info(f"  [OK] Model tipi: {self.model_name}")

        # Scaler yukle
        scaler_path = PROCESSED_DIR / "scaler.pkl"
        self.scaler = joblib.load(scaler_path)
        logger.info(f"  [OK] Scaler yuklendi.")

        # Ozellik isimleri
        columns_path = PROCESSED_DIR / "feature_columns.txt"
        with open(columns_path, "r", encoding="utf-8") as f:
            self.feature_names = [line.strip() for line in f if line.strip()]
        logger.info(f"  [OK] Ozellik sayisi: {len(self.feature_names)}")

        # Egitim verisini yukle (LIME background icin gerekli)
        features_path = PROCESSED_DIR / "features.csv"
        self.X_train = pd.read_csv(features_path)
        logger.info(f"  [OK] Egitim verisi yuklendi: {self.X_train.shape}")

        # SHAP Explainer olustur
        # Not: XGBoost 3.x ile TreeExplainer uyumsuzlugu nedeniyle
        # background data ile shap.Explainer kullaniyoruz.
        logger.info("  SHAP Explainer olusturuluyor...")
        background_sample = shap.sample(self.X_train, min(15, len(self.X_train)))
        self.shap_explainer = shap.Explainer(
            self.model.predict_proba, background_sample
        )
        logger.info("  [OK] SHAP Explainer hazir.")

        # LIME Explainer olustur
        logger.info("  LIME TabularExplainer olusturuluyor...")

        # Kategorik ozellik indekslerini belirle
        from backend.core.preprocess import NUMERIC_COLS
        self.categorical_indices = [
            i for i, col in enumerate(self.feature_names)
            if col not in NUMERIC_COLS
        ]
        self.numeric_indices = [
            i for i, col in enumerate(self.feature_names)
            if col in NUMERIC_COLS
        ]

        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=self.X_train.values,
            feature_names=self.feature_names,
            class_names=["Dusuk Risk", "Yuksek Risk"],
            categorical_features=self.categorical_indices,
            mode="classification",
            random_state=42,
        )
        logger.info("  [OK] LIME TabularExplainer hazir.")
        logger.info("XAI Engine basariyla baslatildi.\n")

    # =========================================================================
    #  SHAP ACIKLAMASI
    # =========================================================================

    def _explain_shap(self, X_input: np.ndarray) -> dict:
        """
        Tek bir musteri icin SHAP degerlerini hesaplar.

        Returns:
            {
                "base_value": float,
                "shap_values": [...],
                "feature_contributions": [...]
            }
        """
        logger.info("  SHAP aciklamasi hesaplaniyor...")

        explanation = self.shap_explainer(X_input)

        # shap.Explainer(predict_proba, ...) -> shape (1, n_features, 2)
        # Class 1 (Yuksek Risk) icin SHAP degerlerini al
        if len(explanation.values.shape) == 3:
            # (n_samples, n_features, n_classes)
            sv = explanation.values[0, :, 1]  # class_1 = risk
            base_value = float(explanation.base_values[0, 1])
        elif len(explanation.values.shape) == 2:
            sv = explanation.values[0]
            bv = explanation.base_values
            if isinstance(bv, np.ndarray) and bv.ndim > 0:
                base_value = float(bv[0])
            else:
                base_value = float(bv)
        else:
            sv = explanation.values
            base_value = float(explanation.base_values)

        # Ozellik katkilerini sirala (mutlak deger buyuklugune gore)
        contributions = []
        for i, (feat_name, shap_val) in enumerate(zip(self.feature_names, sv)):
            contributions.append({
                "feature": feat_name,
                "feature_tr": FEATURE_DESCRIPTIONS_TR.get(feat_name, feat_name),
                "shap_value": round(float(shap_val), 6),
                "abs_shap": round(abs(float(shap_val)), 6),
                "direction": "risk_artiran" if float(shap_val) > 0 else "risk_azaltan",
                "raw_value": round(float(X_input[0][i]), 4),
            })

        # Mutlak SHAP degerine gore buyukten kucuge sirala
        contributions.sort(key=lambda x: x["abs_shap"], reverse=True)

        result = {
            "base_value": round(base_value, 6),
            "shap_values": [round(float(v), 6) for v in sv],
            "feature_contributions": contributions,
            "top_5_features": contributions[:5],
        }

        logger.info(f"  [OK] SHAP tamamlandi. En etkili ozellik: "
                     f"{contributions[0]['feature_tr']} "
                     f"(SHAP={contributions[0]['shap_value']:.4f})")

        return result

    # =========================================================================
    #  LIME ACIKLAMASI
    # =========================================================================

    def _explain_lime(self, X_input: np.ndarray, num_features: int = 10) -> dict:
        """
        Tek bir musteri icin LIME aciklamasi uretir.

        Returns:
            {
                "prediction_proba": [p_good, p_bad],
                "lime_contributions": [
                    {"feature": str, "feature_tr": str, "lime_weight": float,
                     "direction": str, "condition": str},
                    ...
                ]
            }
        """
        logger.info("  LIME aciklamasi hesaplaniyor...")

        explanation = self.lime_explainer.explain_instance(
            data_row=X_input[0],
            predict_fn=self.model.predict_proba,
            num_features=num_features,
            num_samples=1000,
        )

        # Tahmin olasiliklari
        pred_proba = self.model.predict_proba(X_input)[0]

        # LIME ozellik katkilerini cikart
        lime_list = explanation.as_list()  # [(condition_str, weight), ...]

        contributions = []
        for condition_str, weight in lime_list:
            # Kosul stringinden ozellik adini cikar
            feat_name = self._extract_feature_from_lime_condition(condition_str)
            feat_name_tr = FEATURE_DESCRIPTIONS_TR.get(feat_name, feat_name)
            
            # Kosul metnindeki Ingilizce ozellik adini Turkcesiyle degistir
            condition_str_tr = condition_str.replace(feat_name, feat_name_tr)

            contributions.append({
                "feature": feat_name,
                "feature_tr": feat_name_tr,
                "lime_weight": round(float(weight), 6),
                "abs_weight": round(abs(float(weight)), 6),
                "direction": "risk_artiran" if float(weight) > 0 else "risk_azaltan",
                "condition": condition_str_tr,
            })

        # Mutlak agirliga gore sirala
        contributions.sort(key=lambda x: x["abs_weight"], reverse=True)

        result = {
            "prediction_proba": {
                "dusuk_risk": round(float(pred_proba[0]), 4),
                "yuksek_risk": round(float(pred_proba[1]), 4),
            },
            "lime_contributions": contributions,
            "top_5_features": contributions[:5],
        }

        logger.info(f"  [OK] LIME tamamlandi. En etkili ozellik: "
                     f"{contributions[0]['feature_tr']} "
                     f"(weight={contributions[0]['lime_weight']:.4f})")

        return result

    def _extract_feature_from_lime_condition(self, condition: str) -> str:
        """
        LIME kosul stringinden ozellik adini cikarir.
        Ornek: '0.50 < duration_months <= 1.20' -> 'duration_months'
        """
        for feat_name in self.feature_names:
            if feat_name in condition:
                return feat_name
        return condition  # Bulunamazsa kosulun kendisini dondur

    # =========================================================================
    #  BIRLESIK ACIKLAMA
    # =========================================================================

    def explain(self, customer_data: dict, top_n: int = 7) -> dict:
        """
        Tek bir musteri icin SHAP + LIME aciklamalarini birlestirir.

        Args:
            customer_data: Ozellik adi -> deger eslesmesi (dict).
                           Ornek: {"checking_account_status": 0, "duration_months": 24, ...}
            top_n: Raporda gosterilecek en onemli ozellik sayisi.

        Returns:
            Yapilandirilmis XAI sonuc sozlugu (FAZ 4 LLM icin girdi).
        """
        logger.info("=" * 55)
        logger.info("XAI Aciklama sureci baslatiliyor...")
        logger.info("=" * 55)

        # -- Girdiyi DataFrame'e cevir ve siralamayi garanti et ----------------
        input_df = pd.DataFrame([customer_data], columns=self.feature_names)
        X_input = input_df.values

        # -- Model tahmini -----------------------------------------------------
        prediction = int(self.model.predict(X_input)[0])
        prediction_proba = self.model.predict_proba(X_input)[0]
        risk_label = "Yuksek Risk" if prediction == 1 else "Dusuk Risk"
        risk_score = round(float(prediction_proba[1]) * 100, 2)  # % olarak

        logger.info(f"  Model tahmini: {risk_label} (skor: %{risk_score})")

        # -- SHAP Aciklamasi ---------------------------------------------------
        shap_result = self._explain_shap(X_input)

        # -- LIME Aciklamasi ---------------------------------------------------
        lime_result = self._explain_lime(X_input, num_features=top_n)

        # -- Birlestirme: Ortak en onemli ozellikler ---------------------------
        combined_importance = self._combine_explanations(
            shap_result, lime_result, top_n
        )

        # -- Sonuc sozlugu (FAZ 4 LLM icin yapilandirilmis cikti) -------------
        xai_output = {
            "model_info": {
                "model_name": self.model_name,
                "model_metrics": self.model_info.get("metrics", {}),
            },
            "prediction": {
                "label": risk_label,
                "label_binary": prediction,
                "risk_score_percent": risk_score,
                "probability": {
                    "dusuk_risk": round(float(prediction_proba[0]), 4),
                    "yuksek_risk": round(float(prediction_proba[1]), 4),
                },
            },
            "shap_explanation": {
                "base_value": shap_result["base_value"],
                "top_features": shap_result["top_5_features"],
            },
            "lime_explanation": {
                "top_features": lime_result["top_5_features"],
            },
            "combined_top_features": combined_importance,
            "customer_input": customer_data,
        }

        logger.info(f"\n  [OK] XAI aciklama tamamlandi.")
        logger.info(f"  Tahmin       : {risk_label}")
        logger.info(f"  Risk Skoru   : %{risk_score}")
        logger.info(f"  Top Ozellik  : {combined_importance[0]['feature_tr']}")
        logger.info("=" * 55)

        return xai_output

    def preprocess_raw_data(self, raw_data: dict) -> dict:
        """
        Ham musteri verilerini ordinal encoding ve StandardScaler ile islenmis formata donusturur.
        """
        from backend.core.preprocess import CATEGORICAL_MAPS, NUMERIC_COLS
        
        processed_data = {}
        
        # 1. Kategorik verileri donustur
        for col, mapping in CATEGORICAL_MAPS.items():
            val = raw_data.get(col)
            if val in mapping:
                processed_data[col] = float(mapping[val])
            elif isinstance(val, (int, float)):
                processed_data[col] = float(val)
            else:
                processed_data[col] = 0.0
                
        # 2. Numerik verileri donustur
        means = self.scaler.mean_
        scales = self.scaler.scale_
        
        for i, col in enumerate(NUMERIC_COLS):
            val = raw_data.get(col)
            if val is not None:
                try:
                    val_float = float(val)
                    scaled_val = (val_float - means[i]) / scales[i]
                    processed_data[col] = float(scaled_val)
                except (ValueError, TypeError):
                    processed_data[col] = 0.0
            else:
                processed_data[col] = 0.0
                
        return processed_data

    def explain_raw(self, raw_data: dict, top_n: int = 7) -> dict:
        """
        Ham musteri verilerini alip, oncelikle isleme sokar, ardindan
        tahmin ve XAI aciklamalarini (SHAP & LIME) uretir.
        """
        logger.info("Ham veri preprocess ediliyor...")
        processed_data = self.preprocess_raw_data(raw_data)
        
        # explain metotunu cagir
        result = self.explain(processed_data, top_n=top_n)
        
        # Ciktinin icine ham verileri de ekle
        result["customer_input_raw"] = raw_data
        return result

    def _combine_explanations(
        self, shap_result: dict, lime_result: dict, top_n: int
    ) -> list:
        """
        SHAP ve LIME sonuclarini birlestirerek normalize edilmis
        ortak bir onem siralamasiffi olusturur.

        Yontem:
          - Her iki yontemde de ozelliklerin mutlak degerlerini
            [0, 1] araligina normalize et (min-max).
          - Normalize degerlerinin ortalamasini al.
          - Ortalamaya gore sirala.
        """
        # SHAP skorlarini topla
        shap_scores = {}
        for item in shap_result["feature_contributions"]:
            shap_scores[item["feature"]] = item["abs_shap"]

        # LIME skorlarini topla
        lime_scores = {}
        for item in lime_result["lime_contributions"]:
            feat = item["feature"]
            lime_scores[feat] = item["abs_weight"]

        # Min-Max normalizasyon
        def normalize(scores: dict) -> dict:
            if not scores:
                return {}
            vals = list(scores.values())
            min_v, max_v = min(vals), max(vals)
            rng = max_v - min_v if max_v != min_v else 1.0
            return {k: (v - min_v) / rng for k, v in scores.items()}

        shap_norm = normalize(shap_scores)
        lime_norm = normalize(lime_scores)

        # Birlestirme: ortalama skor
        all_features = set(shap_norm.keys()) | set(lime_norm.keys())
        combined = []

        for feat in all_features:
            s_score = shap_norm.get(feat, 0.0)
            l_score = lime_norm.get(feat, 0.0)
            avg_score = (s_score + l_score) / 2.0

            # SHAP yonunu kullan (daha guvenilir)
            shap_item = next(
                (x for x in shap_result["feature_contributions"]
                 if x["feature"] == feat), None
            )
            direction = shap_item["direction"] if shap_item else "belirsiz"
            raw_value = shap_item["raw_value"] if shap_item else None
            shap_val = shap_item["shap_value"] if shap_item else 0.0

            combined.append({
                "feature": feat,
                "feature_tr": FEATURE_DESCRIPTIONS_TR.get(feat, feat),
                "combined_importance": round(avg_score, 4),
                "shap_value": round(shap_val, 6),
                "shap_normalized": round(s_score, 4),
                "lime_normalized": round(l_score, 4),
                "direction": direction,
                "raw_value": raw_value,
            })

        combined.sort(key=lambda x: x["combined_importance"], reverse=True)
        return combined[:top_n]


# =============================================================================
#  CLI TEST - Ornek musteri ile aciklama
# =============================================================================

def run_xai_demo():
    """
    FAZ 3 demo: Ornek bir musteri profili ile XAI aciklama uretir.
    """
    logger.info("=" * 55)
    logger.info("FAZ 3 - XAI ACIKLANABILIRLIK MOTORU DEMO")
    logger.info("=" * 55)

    # XAI Engine baslat
    engine = XAIEngine()

    # -- Ornek Musteri 1: Dusuk riskli profil (iyi profil) ---------------------
    customer_good = {
        "checking_account_status": 3,   # Hesap yok
        "duration_months": -0.74,       # Kisa sureli kredi (olcekli)
        "credit_history": 4,            # Kritik hesap / baska bankalarda kredi
        "purpose": 3,                   # Radyo/TV
        "credit_amount": -0.34,         # Orta miktar (olcekli)
        "savings_account": 2,           # 500-1000 DM
        "employment_since": 4,          # >= 7 yil
        "installment_rate": 0.02,       # Dusuk taksit orani (olcekli)
        "personal_status_sex": 2,       # Erkek - bekar
        "other_debtors": 0,             # Yok
        "residence_since": 1.05,        # Uzun suredir ikamet (olcekli)
        "property": 3,                  # Gayrimenkul
        "age": 0.83,                    # Orta yas (olcekli)
        "other_installment_plans": 2,   # Diger taksit yok
        "housing": 1,                   # Ev sahibi
        "existing_credits": -0.70,      # Az mevcut kredi (olcekli)
        "job": 2,                       # Nitelikli calisan
        "num_dependents": -0.43,        # Az bakmakla yukumlu (olcekli)
        "telephone": 1,                 # Kayitli
        "foreign_worker": 1,            # Evet
    }

    print("\n" + "=" * 60)
    print("  ORNEK MUSTERI 1: Beklenti -> Dusuk Risk")
    print("=" * 60)

    result1 = engine.explain(customer_good)
    _print_xai_result(result1)

    # -- Ornek Musteri 2: Yuksek riskli profil ---------------------------------
    customer_risky = {
        "checking_account_status": 0,   # < 0 DM (negatif bakiye)
        "duration_months": 2.25,        # Uzun sureli kredi (olcekli)
        "credit_history": 0,            # Hic kredi alinmamis
        "purpose": 9,                   # Is/ticaret
        "credit_amount": 2.50,          # Yuksek miktar (olcekli)
        "savings_account": 0,           # < 100 DM
        "employment_since": 0,          # Issiz
        "installment_rate": 0.92,       # Yuksek taksit orani (olcekli)
        "personal_status_sex": 1,       # Kadin - bosanmis/evli
        "other_debtors": 0,             # Yok
        "residence_since": -0.77,       # Kisa suredir ikamet (olcekli)
        "property": 0,                  # Mulk yok
        "age": -1.19,                   # Genc (olcekli)
        "other_installment_plans": 0,   # Banka
        "housing": 0,                   # Kiraci
        "existing_credits": 1.03,       # Cok mevcut kredi (olcekli)
        "job": 1,                       # Vasifsiz
        "num_dependents": 2.33,         # Cok bakmakla yukumlu (olcekli)
        "telephone": 0,                 # Yok
        "foreign_worker": 1,            # Evet
    }

    print("\n" + "=" * 60)
    print("  ORNEK MUSTERI 2: Beklenti -> Yuksek Risk")
    print("=" * 60)

    result2 = engine.explain(customer_risky)
    _print_xai_result(result2)

    logger.info("\nFAZ 3 - XAI DEMO TAMAMLANDI [OK]")
    logger.info("=" * 55)

    return result1, result2


def _print_xai_result(result: dict):
    """XAI sonucunu okunabilir formatta ekrana basar."""
    pred = result["prediction"]

    print(f"\n  Tahmin       : {pred['label']}")
    print(f"  Risk Skoru   : %{pred['risk_score_percent']}")
    print(f"  Olasilik     : Dusuk={pred['probability']['dusuk_risk']:.4f}, "
          f"Yuksek={pred['probability']['yuksek_risk']:.4f}")

    print(f"\n  --- SHAP Top 5 ---")
    for i, feat in enumerate(result["shap_explanation"]["top_features"], 1):
        arrow = "(+) RISK ARTIRAN" if feat["direction"] == "risk_artiran" else "(-) risk azaltan"
        print(f"    {i}. {feat['feature_tr']:<30} "
              f"SHAP={feat['shap_value']:>8.4f}  {arrow}")

    print(f"\n  --- LIME Top 5 ---")
    for i, feat in enumerate(result["lime_explanation"]["top_features"], 1):
        arrow = "(+) RISK ARTIRAN" if feat["direction"] == "risk_artiran" else "(-) risk azaltan"
        print(f"    {i}. {feat['feature_tr']:<30} "
              f"W={feat['lime_weight']:>8.4f}  [{feat['condition']}]  {arrow}")

    print(f"\n  --- Birlesik Onem Sirasi (SHAP + LIME) ---")
    for i, feat in enumerate(result["combined_top_features"], 1):
        arrow = "(+) RISK ARTIRAN" if feat["direction"] == "risk_artiran" else "(-) risk azaltan"
        print(f"    {i}. {feat['feature_tr']:<30} "
              f"Skor={feat['combined_importance']:.4f}  {arrow}")

    print()


# =============================================================================
#  CLI GIRIS NOKTASI
# =============================================================================

if __name__ == "__main__":
    run_xai_demo()
