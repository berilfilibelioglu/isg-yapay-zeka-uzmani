# src/backend/app.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from src.model.schemas import ISGReportInput, ISGReportOutput
from src.model.predict import predict_isg_incident

# 1. FastAPI uygulamasını başlatalım
app = FastAPI(
    title="İSG Yapay Zeka NLP API Hizmeti",
    description="İş Sağlığı ve Güvenliği bildirimlerini otomatik sınıflandıran backend servisi.",
    version="1.0.0"
)

# 2. CORS ayarları
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Ana sayfa kontrolü
@app.get("/")
def read_root():
    return {"status": "healthy", "message": "İSG NLP Sistemi Sorunsuz Çalışıyor!"}

# 4. Asıl Yapay Zeka Tahmin Kapısı
@app.post("/predict", response_model=ISGReportOutput)
def analyze_incident(payload: ISGReportInput):
    """
    Dış dünyadan gelen İSG metnini alır, yapay zekaya işletir ve şemaya uygun döner.
    """
    try:
        # result: ('Kategori Adı', 0.98) şeklinde bir tuple döndüğünü varsayıyoruz
        result = predict_isg_incident(payload.text)
        
        # FastAPI'nin response_model=ISGReportOutput ile eşleşmesi için 
        # tuple'ı sözlük formatına (dictionary) dönüştürüyoruz
        return {
            "category": str(result[0]),
            "confidence": float(result[1])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Yapay zeka motoru hatası: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    # host olarak 127.0.0.1 kullanarak yerel bağlantı sorunlarını engelledik
    uvicorn.run(
        "app:app", 
        host="127.0.0.1", 
        port=8000, 
        reload=True
    )