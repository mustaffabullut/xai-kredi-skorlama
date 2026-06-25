"""
=============================================================================
FAZ 2 — Model Eğitimi, Karşılaştırma ve Serialize Edilmesi
=============================================================================
Proje  : Açıklanabilir Yapay Zeka (XAI) Destekli Kredi Skorlama Sistemi
Katman : Local Layer 2 – Makine Öğrenmesi Tahmin Motoru
Dosya  : backend/core/train.py

Görevler:
  1. FAZ 1'den üretilen işlenmiş veriyi (features.csv, target.csv) yükler.
  2. Strateji tabanlı Train/Test ayrımı yapar (%80/%20, stratified).
  3. Dört farklı modeli eğitir:
       - Logistic Regression (baseline – yorumlanabilir)
       - Random Forest (ensemble – bagging)
       - XGBoost (gradient boosting – performans odaklı)
       - LightGBM (gradient boosting – hız odaklı)
  4. Beş metrikle karşılaştırmalı değerlendirme yapar:
       Accuracy, Precision, Recall, F1-Score, ROC-AUC
  5. En başarılı modeli seçer, backend/models/ altına serialize eder.
  6. Eğitim meta verilerini (metrikler, parametreler) JSON olarak kaydeder.
=============================================================================
"""

import os
import sys
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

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

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

import xgboost as xgb
import lightgbm as lgb

# Gereksiz uyarıları sustur
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# -- Logging Ayarlari ----------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("FAZ2_Training")

# ── Proje Dizin Tanımları ────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent          # backend/
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

# ── Sabitler ─────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


# ═══════════════════════════════════════════════════════════════════════════════
#  VERİ YÜKLEME
# ═══════════════════════════════════════════════════════════════════════════════

def load_processed_data() -> tuple[pd.DataFrame, pd.Series]:
    """
    FAZ 1'den üretilen işlenmiş özellik matrisini ve hedef vektörünü yükler.
    """
    features_path = PROCESSED_DIR / "features.csv"
    target_path = PROCESSED_DIR / "target.csv"

    if not features_path.exists() or not target_path.exists():
        logger.error("İşlenmiş veri bulunamadı. Önce FAZ 1'i çalıştırın.")
        logger.error(f"  Beklenen: {features_path}")
        logger.error(f"  Beklenen: {target_path}")
        sys.exit(1)

    X = pd.read_csv(features_path)
    y = pd.read_csv(target_path).squeeze()  # Series'e çevir

    logger.info(f"Islenmis veri yuklendi: X={X.shape}, y={y.shape}")
    logger.info(f"  > Sinif dagilimi: 0={int((y == 0).sum())}, 1={int((y == 1).sum())}")

    return X, y


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL TANIMLARI
# ═══════════════════════════════════════════════════════════════════════════════

def get_models() -> dict:
    """
    Eğitilecek modelleri ve hiperparametrelerini tanımlar.
    Sınıf dengesizliğini ele almak için class_weight / scale_pos_weight kullanılır.
    """
    # Sınıf dengesizliği oranı: 700 iyi / 300 kötü ≈ 2.33
    scale_pos = 700 / 300

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            solver="lbfgs",
            C=1.0,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            use_label_encoder=False,
            verbosity=0,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            random_state=RANDOM_STATE,
            verbose=-1,
            force_col_wise=True,
        ),
    }

    return models


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL DEĞERLENDİRME
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict:
    """
    Eğitilmiş bir modeli test seti üzerinde 5 metrikle değerlendirir.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    return metrics


def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
) -> float:
    """
    Stratified K-Fold cross-validation ile modelin genel performansını ölçer.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    mean_score = round(scores.mean(), 4)
    std_score = round(scores.std(), 4)

    logger.info(f"  > CV ROC-AUC ({CV_FOLDS}-Fold): {mean_score} +/- {std_score}")
    return mean_score


# ═══════════════════════════════════════════════════════════════════════════════
#  KARŞILAŞTIRMALI RAPOR
# ═══════════════════════════════════════════════════════════════════════════════

def print_comparison_report(results: dict) -> str:
    """
    Tüm modellerin karşılaştırmalı metrik tablosunu ekrana basar.
    En iyi modeli belirler ve adını döndürür.
    """
    print("\n" + "=" * 90)
    print("  FAZ 2 -- MODEL KARSILASTIRMA RAPORU")
    print("=" * 90)

    # Tablo basligi
    header = f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'ROC-AUC':>10} {'CV-AUC':>10}"
    print(f"\n  {header}")
    print("  " + "-" * 85)

    best_model_name = None
    best_roc_auc = -1.0

    for name, data in results.items():
        m = data["test_metrics"]
        cv = data["cv_roc_auc"]

        row = (
            f"  {name:<25} "
            f"{m['accuracy']:>10.4f} "
            f"{m['precision']:>10.4f} "
            f"{m['recall']:>10.4f} "
            f"{m['f1_score']:>10.4f} "
            f"{m['roc_auc']:>10.4f} "
            f"{cv:>10.4f}"
        )
        print(row)

        # Secim kriteri: ROC-AUC (test seti) oncelikli
        if m["roc_auc"] > best_roc_auc:
            best_roc_auc = m["roc_auc"]
            best_model_name = name

    print("  " + "-" * 85)
    print(f"\n  [*] En Basarili Model: {best_model_name} (ROC-AUC: {best_roc_auc:.4f})")

    # Confusion Matrix detayi
    print(f"\n  [+] {best_model_name} -- Confusion Matrix:")
    cm = results[best_model_name]["test_metrics"]["confusion_matrix"]
    print(f"                    Tahmin: 0    Tahmin: 1")
    print(f"    Gercek: 0        {cm[0][0]:>5}        {cm[0][1]:>5}")
    print(f"    Gercek: 1        {cm[1][0]:>5}        {cm[1][1]:>5}")

    # Siniflandirma raporu
    print(f"\n  [+] {best_model_name} -- Siniflandirma Raporu:")
    best_data = results[best_model_name]
    report = classification_report(
        best_data["y_test"],
        best_data["y_pred"],
        target_names=["Low Risk (0)", "High Risk (1)"],
    )
    for line in report.split("\n"):
        print(f"    {line}")

    print("=" * 90 + "\n")

    return best_model_name


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL KAYDETME
# ═══════════════════════════════════════════════════════════════════════════════

def save_best_model(
    model,
    model_name: str,
    results: dict,
    feature_names: list,
) -> None:
    """
    En başarılı modeli ve eğitim meta verilerini kaydeder.

    Kaydedilen dosyalar:
      - best_model.pkl          → Serialize edilmiş model nesnesi
      - training_metadata.json  → Tüm metriklerin ve parametrelerin JSON kaydı
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Model Serialize ──────────────────────────────────────────────────────
    # XGBoost modeli kendi native formatında da kaydedilir
    if model_name == "XGBoost":
        model_json_path = MODELS_DIR / "best_model.json"
        model.get_booster().save_model(str(model_json_path))
        logger.info(f"  [OK] XGBoost native model kaydedildi: {model_json_path}")

    if model_name == "LightGBM":
        model_txt_path = MODELS_DIR / "best_model_lgbm.txt"
        model.booster_.save_model(str(model_txt_path))
        logger.info(f"  [OK] LightGBM native model kaydedildi: {model_txt_path}")

    # Tüm modeller için evrensel pkl formatı
    pkl_path = MODELS_DIR / "best_model.pkl"
    joblib.dump(model, pkl_path)
    logger.info(f"  [OK] Scikit-learn uyumlu model kaydedildi: {pkl_path}")

    # ── Eğitim Meta Verisi ───────────────────────────────────────────────────
    metadata = {
        "project": "XAI Kredi Skorlama Sistemi",
        "phase": "FAZ 2 – Model Eğitimi",
        "timestamp": datetime.now().isoformat(),
        "selected_model": model_name,
        "selection_criteria": "ROC-AUC (Test Seti)",
        "data_split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
        "cross_validation": {
            "method": "StratifiedKFold",
            "folds": CV_FOLDS,
        },
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "all_model_results": {},
    }

    for name, data in results.items():
        model_info = {
            "test_metrics": data["test_metrics"],
            "cv_roc_auc": data["cv_roc_auc"],
            "hyperparameters": data["hyperparameters"],
        }
        metadata["all_model_results"][name] = model_info

    metadata_path = MODELS_DIR / "training_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    logger.info(f"  [OK] Egitim meta verisi kaydedildi: {metadata_path}")

    # ── Best Model Bilgisi (hızlı erişim) ────────────────────────────────────
    best_info = {
        "model_name": model_name,
        "model_file": "best_model.pkl",
        "metrics": results[model_name]["test_metrics"],
        "cv_roc_auc": results[model_name]["cv_roc_auc"],
    }
    best_info_path = MODELS_DIR / "best_model_info.json"
    with open(best_info_path, "w", encoding="utf-8") as f:
        json.dump(best_info, f, ensure_ascii=False, indent=2)
    logger.info(f"  [OK] En iyi model bilgisi kaydedildi: {best_info_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  ANA PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_training_pipeline() -> tuple:
    """
    FAZ 2 eğitim pipeline'ını sırayla çalıştırır.

    Returns:
        (best_model, best_model_name, results_dict)
    """
    logger.info("=" * 60)
    logger.info("FAZ 2 - MODEL EGITIMI PIPELINE BASLATILIYOR")
    logger.info("=" * 60)

    # ── Adım 1: Veri Yükleme ─────────────────────────────────────────────────
    X, y = load_processed_data()
    feature_names = X.columns.tolist()

    # ── Adım 2: Train/Test Ayrımı ────────────────────────────────────────────
    logger.info(f"Train/Test ayrimi yapiliyor (test={TEST_SIZE}, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    logger.info(f"  > Egitim seti : {X_train.shape[0]} ornek")
    logger.info(f"  > Test seti   : {X_test.shape[0]} ornek")
    logger.info(f"  > Egitim dagilimi: 0={int((y_train == 0).sum())}, 1={int((y_train == 1).sum())}")
    logger.info(f"  > Test dagilimi  : 0={int((y_test == 0).sum())}, 1={int((y_test == 1).sum())}")

    # ── Adım 3: Model Eğitimi ve Değerlendirme ───────────────────────────────
    models = get_models()
    results = {}

    for name, model in models.items():
        logger.info(f"\n{'-' * 50}")
        logger.info(f"Model egitiliyor: {name}")
        logger.info(f"{'-' * 50}")

        # Eğitim
        model.fit(X_train, y_train)
        logger.info(f"  [OK] Egitim tamamlandi.")

        # Test seti değerlendirme
        metrics = evaluate_model(model, X_test, y_test, name)
        logger.info(f"  > Test Accuracy : {metrics['accuracy']}")
        logger.info(f"  > Test Precision: {metrics['precision']}")
        logger.info(f"  > Test Recall   : {metrics['recall']}")
        logger.info(f"  > Test F1-Score : {metrics['f1_score']}")
        logger.info(f"  > Test ROC-AUC  : {metrics['roc_auc']}")

        # Cross-Validation
        cv_auc = cross_validate_model(model, X, y, name)

        # Sonuçları sakla
        y_pred = model.predict(X_test)
        results[name] = {
            "model": model,
            "test_metrics": metrics,
            "cv_roc_auc": cv_auc,
            "y_test": y_test.tolist(),
            "y_pred": y_pred.tolist(),
            "hyperparameters": {
                k: str(v) for k, v in model.get_params().items()
            },
        }

    # ── Adım 4: Karşılaştırmalı Rapor ────────────────────────────────────────
    best_model_name = print_comparison_report(results)
    best_model = results[best_model_name]["model"]

    # ── Adım 5: En İyi Modeli Kaydet ─────────────────────────────────────────
    logger.info(f"\nEn basarili model kaydediliyor: {best_model_name}")
    save_best_model(best_model, best_model_name, results, feature_names)

    logger.info("\n" + "=" * 60)
    logger.info("FAZ 2 - MODEL EGITIMI TAMAMLANDI [OK]")
    logger.info("=" * 60)

    return best_model, best_model_name, results


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI GİRİŞ NOKTASI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_training_pipeline()
