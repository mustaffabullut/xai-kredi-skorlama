"""
=============================================================================
FAZ 1 — Veri Ön İşleme ve Özellik Mühendisliği
=============================================================================
Proje  : Açıklanabilir Yapay Zeka (XAI) Destekli Kredi Skorlama Sistemi
Katman : Local Layer 1 – Veri Ön İşleme
Dosya  : backend/core/preprocess.py

Görevler:
  1. german.data dosyasını okur, german.txt referansıyla sütun adlarını atar.
  2. Kategorik sütunları Türkçe/İngilizce etiketlere çevirir (Ordinal Mapping).
  3. Hedef değişkeni 0/1 ikili formata dönüştürür (1→0 İyi, 2→1 Kötü).
  4. Numerik sütunları StandardScaler ile ölçekler.
  5. İşlenmiş veriyi backend/data/processed/ altına CSV olarak kaydeder.
=============================================================================
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from pathlib import Path

# ── Logging Ayarları ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("FAZ1_Preprocessing")

# ── Proje Kök Dizin Tespiti ──────────────────────────────────────────────────
# Bu dosya: backend/core/preprocess.py  →  proje kökü 2 seviye yukarı
BASE_DIR = Path(__file__).resolve().parent.parent          # backend/
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# ── Sütun Tanımları (german.txt referansıyla) ────────────────────────────────
COLUMN_NAMES = [
    "checking_account_status",   # Attr 1  – Mevcut hesap durumu
    "duration_months",           # Attr 2  – Kredi süresi (ay)
    "credit_history",            # Attr 3  – Kredi geçmişi
    "purpose",                   # Attr 4  – Kredi amacı
    "credit_amount",             # Attr 5  – Kredi miktarı (DM)
    "savings_account",           # Attr 6  – Tasarruf hesabı / tahviller
    "employment_since",          # Attr 7  – Mevcut iş süresi
    "installment_rate",          # Attr 8  – Taksit oranı (% harcanabilir gelir)
    "personal_status_sex",       # Attr 9  – Kişisel durum ve cinsiyet
    "other_debtors",             # Attr 10 – Diğer borçlular / garantörler
    "residence_since",           # Attr 11 – İkamet süresi (yıl)
    "property",                  # Attr 12 – Mülk türü
    "age",                       # Attr 13 – Yaş
    "other_installment_plans",   # Attr 14 – Diğer taksit planları
    "housing",                   # Attr 15 – Konut durumu
    "existing_credits",          # Attr 16 – Mevcut kredi sayısı
    "job",                       # Attr 17 – Meslek
    "num_dependents",            # Attr 18 – Bakmakla yükümlü kişi sayısı
    "telephone",                 # Attr 19 – Telefon
    "foreign_worker",            # Attr 20 – Yabancı işçi
    "credit_risk",               # Target  – Kredi riski (1=iyi, 2=kötü)
]

# ── Kategorik Değişken Haritaları (Ordinal Encoding) ─────────────────────────
# german.txt'den alınan kod → anlamlı etiket eşlemeleri

CATEGORICAL_MAPS = {
    "checking_account_status": {
        "A11": 0,  # < 0 DM (negatif bakiye)
        "A12": 1,  # 0 <= ... < 200 DM
        "A13": 2,  # >= 200 DM / maaş ataması >= 1 yıl
        "A14": 3,  # Hesap yok
    },
    "credit_history": {
        "A30": 0,  # Kredi alınmadı / tümü ödendi
        "A31": 1,  # Bu bankadaki krediler ödendi
        "A32": 2,  # Mevcut krediler düzenli ödeniyor
        "A33": 3,  # Geçmişte gecikme var
        "A34": 4,  # Kritik hesap / başka bankalarda kredi
    },
    "purpose": {
        "A40": 0,   # Yeni araç
        "A41": 1,   # Kullanılmış araç
        "A42": 2,   # Mobilya/ev eşyası
        "A43": 3,   # Radyo/televizyon
        "A44": 4,   # Ev aletleri
        "A45": 5,   # Tamir
        "A46": 6,   # Eğitim
        "A47": 7,   # Tatil
        "A48": 8,   # Yeniden eğitim
        "A49": 9,   # İş/ticaret
        "A410": 10, # Diğer
    },
    "savings_account": {
        "A61": 0,  # < 100 DM
        "A62": 1,  # 100–500 DM
        "A63": 2,  # 500–1000 DM
        "A64": 3,  # >= 1000 DM
        "A65": 4,  # Bilinmiyor / hesap yok
    },
    "employment_since": {
        "A71": 0,  # İşsiz
        "A72": 1,  # < 1 yıl
        "A73": 2,  # 1–4 yıl
        "A74": 3,  # 4–7 yıl
        "A75": 4,  # >= 7 yıl
    },
    "personal_status_sex": {
        "A91": 0,  # Erkek – boşanmış/ayrı
        "A92": 1,  # Kadın – boşanmış/ayrı/evli
        "A93": 2,  # Erkek – bekar
        "A94": 3,  # Erkek – evli/dul
        "A95": 4,  # Kadın – bekar
    },
    "other_debtors": {
        "A101": 0,  # Yok
        "A102": 1,  # Ortak başvuran
        "A103": 2,  # Garantör
    },
    "property": {
        "A121": 3,  # Gayrimenkul
        "A122": 2,  # Yapı kooperatifi / hayat sigortası
        "A123": 1,  # Araba veya diğer
        "A124": 0,  # Bilinmiyor / mülk yok
    },
    "other_installment_plans": {
        "A141": 0,  # Banka
        "A142": 1,  # Mağaza
        "A143": 2,  # Yok
    },
    "housing": {
        "A151": 0,  # Kiracı
        "A152": 1,  # Ev sahibi
        "A153": 2,  # Ücretsiz
    },
    "job": {
        "A171": 0,  # İşsiz / vasıfsız – yerleşik değil
        "A172": 1,  # Vasıfsız – yerleşik
        "A173": 2,  # Nitelikli çalışan / memur
        "A174": 3,  # Yönetici / serbest meslek / yüksek nitelikli
    },
    "telephone": {
        "A191": 0,  # Yok
        "A192": 1,  # Kayıtlı
    },
    "foreign_worker": {
        "A201": 1,  # Evet
        "A202": 0,  # Hayır
    },
}

# Numerik ve kategorik sütun listeleri
NUMERIC_COLS = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]

CATEGORICAL_COLS = list(CATEGORICAL_MAPS.keys())


# ═══════════════════════════════════════════════════════════════════════════════
#  ANA FONKSİYONLAR
# ═══════════════════════════════════════════════════════════════════════════════

def load_raw_data() -> pd.DataFrame:
    """
    german.data dosyasını okur ve sütun isimleri atar.
    Dosya boşlukla ayrılmıştır (space-delimited), başlık satırı yoktur.
    """
    data_path = RAW_DIR / "german.data"

    if not data_path.exists():
        logger.error(f"Veri dosyası bulunamadı: {data_path}")
        sys.exit(1)

    logger.info(f"Ham veri okunuyor: {data_path}")
    df = pd.read_csv(data_path, sep=r"\s+", header=None, names=COLUMN_NAMES)

    # -- 2026 Türkiye ekonomisine ölçekleme --
    # Orijinal veri DM (Deutsche Mark) cinsinden parasal değerler içeriyor.
    # credit_amount sütununu 100 ile çarparak güncel TL değerlerine dönüştürüyoruz.
    # Örn: 1500 DM → 150.000 TL
    df["credit_amount"] = df["credit_amount"] * 100
    logger.info(f"  → credit_amount 100x ile TL'ye ölçeklendi (ort: {df['credit_amount'].mean():.0f} TL)")

    logger.info(f"  → Boyut: {df.shape[0]} satır × {df.shape[1]} sütun")
    return df


def validate_data(df: pd.DataFrame) -> None:
    """
    Temel veri bütünlüğü kontrolleri.
    """
    logger.info("Veri doğrulama çalıştırılıyor...")

    # Eksik değer kontrolü
    missing = df.isnull().sum().sum()
    logger.info(f"  → Eksik değer sayısı: {missing}")

    # Duplike kontrolü
    duplicates = df.duplicated().sum()
    logger.info(f"  → Tekrar eden satır sayısı: {duplicates}")

    # Hedef dağılımı
    target_dist = df["credit_risk"].value_counts().to_dict()
    logger.info(f"  → Hedef değişken dağılımı (ham): {target_dist}")

    # Satır sayısı kontrolü
    assert df.shape[0] == 1000, f"Beklenen 1000 satır, bulunan: {df.shape[0]}"
    assert df.shape[1] == 21, f"Beklenen 21 sütun, bulunan: {df.shape[1]}"

    logger.info("  ✓ Doğrulama başarılı.")


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tüm kategorik sütunları german.txt'den türetilmiş ordinal haritayla
    sayısal değerlere dönüştürür.
    """
    logger.info("Kategorik değişkenler encode ediliyor (Ordinal Mapping)...")
    df_encoded = df.copy()

    for col, mapping in CATEGORICAL_MAPS.items():
        if col in df_encoded.columns:
            unmapped = set(df_encoded[col].unique()) - set(mapping.keys())
            if unmapped:
                logger.warning(f"  ⚠ '{col}' sütununda haritada olmayan değerler: {unmapped}")

            df_encoded[col] = df_encoded[col].map(mapping)

            null_count = df_encoded[col].isnull().sum()
            if null_count > 0:
                logger.warning(f"  ⚠ '{col}' sütununda {null_count} adet NULL (haritalanmamış)")
            else:
                logger.info(f"  ✓ {col}: {len(mapping)} kategori → sayısal")

    return df_encoded


def transform_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hedef değişkeni ikili formata çevirir:
      1 (Good) → 0 (Düşük Risk)
      2 (Bad)  → 1 (Yüksek Risk)
    """
    logger.info("Hedef değişken dönüştürülüyor (1→0, 2→1)...")
    df_transformed = df.copy()
    df_transformed["credit_risk"] = df_transformed["credit_risk"].map({1: 0, 2: 1})

    dist = df_transformed["credit_risk"].value_counts().to_dict()
    logger.info(f"  → Yeni dağılım: 0 (iyi)={dist.get(0, 0)}, 1 (kötü)={dist.get(1, 0)}")
    return df_transformed


def scale_numerics(df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Numerik sütunları StandardScaler (z-score normalizasyonu) ile ölçekler.
    Scaler nesnesini de döndürür (inference zamanı yeniden kullanmak için).
    """
    logger.info("Numerik sütunlar StandardScaler ile ölçekleniyor...")
    df_scaled = df.copy()
    scaler = StandardScaler()

    df_scaled[NUMERIC_COLS] = scaler.fit_transform(df_scaled[NUMERIC_COLS])

    for col in NUMERIC_COLS:
        mean_val = df_scaled[col].mean()
        std_val = df_scaled[col].std()
        logger.info(f"  → {col}: μ={mean_val:.4f}, σ={std_val:.4f}")

    return df_scaled, scaler


def save_processed_data(df: pd.DataFrame, scaler: StandardScaler) -> None:
    """
    İşlenmiş veriyi ve scaler nesnesini backend/data/processed/ altına kaydeder.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Ana işlenmiş veri
    processed_path = PROCESSED_DIR / "german_credit_processed.csv"
    df.to_csv(processed_path, index=False)
    logger.info(f"  ✓ İşlenmiş veri kaydedildi: {processed_path}")

    # Özellik–hedef ayrımı
    X = df.drop(columns=["credit_risk"])
    y = df["credit_risk"]

    features_path = PROCESSED_DIR / "features.csv"
    target_path = PROCESSED_DIR / "target.csv"
    X.to_csv(features_path, index=False)
    y.to_csv(target_path, index=False)
    logger.info(f"  ✓ Özellik matrisi kaydedildi: {features_path} ({X.shape})")
    logger.info(f"  ✓ Hedef vektörü kaydedildi : {target_path} ({y.shape})")

    # Scaler nesnesini pickle olarak kaydet
    import joblib
    scaler_path = PROCESSED_DIR / "scaler.pkl"
    joblib.dump(scaler, scaler_path)
    logger.info(f"  ✓ StandardScaler kaydedildi: {scaler_path}")

    # Sütun listesini kaydet (inference sıralaması için)
    columns_path = PROCESSED_DIR / "feature_columns.txt"
    with open(columns_path, "w", encoding="utf-8") as f:
        for col in X.columns:
            f.write(col + "\n")
    logger.info(f"  ✓ Özellik sütun listesi kaydedildi: {columns_path}")


def print_summary(df: pd.DataFrame) -> None:
    """
    İşlenmiş verinin özet istatistiklerini ekrana basar.
    """
    print("\n" + "=" * 70)
    print("  FAZ 1 — VERİ ÖN İŞLEME ÖZET RAPORU")
    print("=" * 70)
    print(f"\n  Toplam Satır      : {df.shape[0]}")
    print(f"  Toplam Sütun      : {df.shape[1]}")
    print(f"  Özellik Sayısı    : {df.shape[1] - 1}")
    print(f"  Numerik Özellik   : {len(NUMERIC_COLS)}")
    print(f"  Kategorik Özellik : {len(CATEGORICAL_COLS)}")

    risk_counts = df["credit_risk"].value_counts()
    print(f"\n  Hedef Dağılımı:")
    print(f"    0 (Düşük Risk)  : {risk_counts.get(0, 0)} "
          f"({risk_counts.get(0, 0) / len(df) * 100:.1f}%)")
    print(f"    1 (Yüksek Risk) : {risk_counts.get(1, 0)} "
          f"({risk_counts.get(1, 0) / len(df) * 100:.1f}%)")

    print(f"\n  Eksik Değer       : {df.isnull().sum().sum()}")
    print(f"  Veri Tipleri      : {dict(df.dtypes.value_counts())}")

    print("\n  İlk 5 Satır:")
    print(df.head().to_string(index=False))
    print("\n  Tanımlayıcı İstatistikler:")
    print(df.describe().round(3).to_string())
    print("=" * 70 + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  ANA PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_preprocessing_pipeline() -> pd.DataFrame:
    """
    FAZ 1 ön işleme pipeline'ını sırayla çalıştırır.
    Adımlar:
      1. Ham veri yükleme
      2. Veri doğrulama
      3. Kategorik encoding
      4. Hedef dönüşümü
      5. Numerik ölçekleme
      6. Kaydetme
    """
    logger.info("=" * 60)
    logger.info("FAZ 1 – VERİ ÖN İŞLEME PIPELINE BAŞLATILIYOR")
    logger.info("=" * 60)

    # Adım 1: Yükleme
    df = load_raw_data()

    # Adım 2: Doğrulama
    validate_data(df)

    # Adım 3: Kategorik Encoding
    df = encode_categoricals(df)

    # Adım 4: Hedef Dönüşümü
    df = transform_target(df)

    # Adım 5: Numerik Ölçekleme
    df, scaler = scale_numerics(df)

    # Adım 6: Kaydetme
    save_processed_data(df, scaler)

    # Adım 7: Özet Rapor
    print_summary(df)

    logger.info("FAZ 1 – VERİ ÖN İŞLEME TAMAMLANDI ✓")
    logger.info("=" * 60)

    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI GİRİŞ NOKTASI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_preprocessing_pipeline()
