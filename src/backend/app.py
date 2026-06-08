# src/backend/app.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from src.model.schemas import ISGReportInput, ISGReportOutput
from src.model.predict import predict_isg_incident

# 1. FastAPI uygulamasını başlatalım (Dijital fabrikamızın ana binası)
app = FastAPI(
    title="İSG Yapay Zeka NLP API Hizmeti",
    description="İş Sağlığı ve Güvenliği bildirimlerini otomatik sınıflandıran backend servisi.",
    version="1.0.0"
)

# 2. CORS ayarları (Frontend'in backend'e erişmesine izin ver)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Hoş geldin (Ana sayfa) kapısı kuralları
@app.get("/")
def read_root():
    """Sistemin canlı ve ayakta olup olmadığını kontrol eden basit kapı"""
    return {"status": "healthy", "message": "İSG NLP Sistemi Sorunsuz Çalışıyor!"}

# 3. Asıl Yapay Zeka Tahmin Kapısı (POST Endpoint)
@app.post("/predict", response_model=ISGReportOutput)
def analyze_incident(payload: ISGReportInput):
    """
    Dış dünyadan gelen İSG metnini alır, yapay zekaya işletir ve şemaya uygun döner.
    """
    try:
        # Gelen metni (payload.text) al ve predict.py içindeki yapay zeka fonksiyonumuza gönder
        result = predict_isg_incident(payload.text)
        return result
    except Exception as e:
        # Eğer arkada yapay zeka yüklenirken bir hata olursa sistemi çökertme, dış dünyaya kibarca haber ver
        raise HTTPException(status_code=500, detail=f"Yapay zeka motoru hatası: {str(e)}")