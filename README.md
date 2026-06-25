# Açıklanabilir Yapay Zeka (XAI) ve Büyük Dil Modelleri Destekli Kredi Skorlama Sistemi

## 📌 Proje Tanımı
Bankacılık ve finans sektöründe kredi skorlama süreçlerinde karşılaşılan temel sorunlardan biri olan "Kara Kutu" (Black Box) problemini çözmeyi hedefleyen, şeffaf, güvenilir ve KVKK (Kişisel Verilerin Korunması Kanunu) / GDPR uyumlu bir yapay zeka sistemidir. Bu proje, tahmine dayalı makine öğrenmesi modellerinin kararlarını açıklanabilir yapay zeka (XAI) teknikleri ve Büyük Dil Modelleri (LLM) ile anlamlandırarak hem finansal kuruluşlar hem de son kullanıcılar için adil ve anlaşılır bir değerlendirme mekanizması sunmaktadır.

## 🏗️ Sistem Mimarisi
Proje, yüksek performans ve veri güvenliği sağlamak amacıyla 4 lokal (On-Premise) ve 1 bulut (Cloud) bileşeninden oluşan hibrit ve katmanlı bir mimari üzerine inşa edilmiştir:

*   **Veri İşleme Katmanı (Local):** Ham müşteri verilerinin temizlenmesi, dönüştürülmesi ve modele uygun formata getirilmesi.
*   **Tahmin Katmanı (Local):** XGBoost algoritması kullanılarak yüksek doğruluklu kredi risk skorunun hesaplanması.
*   **Açıklanabilirlik (XAI) Katmanı (Local):** SHAP (SHapley Additive exPlanations) ve LIME (Local Interpretable Model-agnostic Explanations) algoritmaları kullanılarak model kararlarının matematiksel olarak analiz edilmesi.
*   **Backend Servis Katmanı (Local):** FastAPI ve Uvicorn altyapısıyla geliştirilen, düşük gecikmeli ve asenkron RESTful API mimarisi.
*   **LLM Yorumlama Katmanı (Cloud API):** Groq API üzerinden Llama-3 modeli entegrasyonu. Matematiksel XAI çıktılarını son kullanıcının ve analistlerin anlayabileceği, doğal dilde, adil ve ayrımcı olmayan finansal raporlara dönüştürür.

## ✨ Temel Özellikler
*   **Şeffaf Karar Mekanizması:** SHAP (Global model davranışı) ve LIME (Lokal/bireysel karar davranışı) entegrasyonu ile modelin hangi değişkene neden ağırlık verdiğinin net bir şekilde tespit edilmesi.
*   **LLM Destekli Anlamlandırma:** Kompleks XAI çıktılarının sadece veri bilimciler için değil, sıradan kullanıcılar için de Llama-3 modeli ile anlamlı metinlere ve tavsiyelere dönüştürülmesi.
*   **Yüksek Performans:** Ortalama 50 milisaniyenin altında çalışacak şekilde optimize edilmiş XAI analiz süreci.
*   **Gerçek Zamanlı Dashboard:** Glassmorphism UI tasarım diline sahip, HTML/CSS/JS ile geliştirilmiş, kullanıcı dostu ve interaktif arayüz üzerinden anlık analiz sonuçlarının görselleştirilmesi.
*   **Etik ve Adil Skorlama:** Karar süreçlerinde algoritmik önyargıyı görünür kılan ve engelleyen, ayrımcı olmayan şeffaf finansal raporlama altyapısı.

## 🛠️ Teknolojik Gereksinimler
Sistemin lokal ortamda çalıştırılabilmesi için aşağıdaki teknolojilerin ve Python kütüphanelerinin kurulu olması gerekmektedir:
*   Python 3.8+
*   `fastapi` & `uvicorn` (Backend API Sunucusu)
*   `xgboost` (Makine Öğrenmesi Modeli)
*   `shap` & `lime` (Açıklanabilir Yapay Zeka Çatısı)
*   `pandas` & `numpy` (Veri İşleme ve Manipülasyon)
*   `groq` (LLM Entegrasyonu için API İstemcisi)
*   `python-dotenv` (Çevresel Değişken Yönetimi)

## 🚀 Kurulum ve Çalıştırma

Projeyi kendi ortamınızda çalıştırmak için aşağıdaki adımları sırasıyla uygulayınız:

1.  **Depoyu Klonlayın:**
    ```bash
    git clone <repository-url>
    cd kredi_xai_projesi
    ```

2.  **Sanal Ortam (Virtual Environment) Oluşturun ve Aktif Edin:**
    ```bash
    python -m venv venv
    
    # Windows için:
    venv\Scripts\activate
    
    # Linux/MacOS için:
    source venv/bin/activate
    ```

3.  **Gerekli Bağımlılıkları Yükleyin:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Çevresel Değişkenleri (Environment Variables) Ayarlayın:**
    Proje kök dizininde bir `.env` dosyası oluşturun ve Groq API anahtarınızı ekleyin:
    ```env
    GROQ_API_KEY=sizin_api_anahtariniz_buraya
    ```

5.  **FastAPI Sunucusunu Başlatın:**
    ```bash
    uvicorn backend.api.main:app --reload
    ```
    *(Not: Uygulama varsayılan olarak `http://localhost:8000/` adresinde ayağa kalkacaktır.)*

6.  **Arayüze Erişin:**
    Sunucu çalıştıktan sonra tarayıcınızdan `frontend/index.html` dosyasını doğrudan açarak veya uygulamanın yapılandırmasına bağlı olarak ilgili port üzerinden sisteme erişebilirsiniz.

## 📄 Lisans
Bu proje **MIT Lisansı** altında açık kaynak olarak lisanslanmıştır. Daha fazla detay için lütfen `LICENSE` dosyasına göz atın.
