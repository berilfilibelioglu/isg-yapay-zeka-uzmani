# src/backend/app.py
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.model import model_loader
from src.model.schemas import ISGReportInput, ISGReportOutput
from src.model.predict import predict_isg_incident

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

_WARMUP_TEXT = "İşçi merdivenden düşerek sol bileğini burktu."


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Uygulama baslatiliyor...")

    # Classifier + embedder
    try:
        model_loader.initialize()
    except FileNotFoundError as exc:
        logger.critical("Model dosyasi eksik — sunucu baslatılamaz:\n%s", exc)
        raise SystemExit(1) from exc
    except ValueError as exc:
        logger.critical("Hash dogrulama basarisiz — sunucu baslatılamaz:\n%s", exc)
        raise SystemExit(1) from exc

    try:
        predict_isg_incident(_WARMUP_TEXT)
        logger.info("Warm-up tamamlandi. Servis hazir.")
    except Exception as exc:
        logger.critical("Warm-up basarisiz — tahmin motoru calışmiyor:\n%s", exc)
        raise SystemExit(1) from exc

    # FAISS index (isteğe bağlı — yoksa /search ve /ask devre dışı kalır)
    try:
        from src.search import engine as search_engine
        search_engine.initialize()
        logger.info("FAISS index yuklendi. /search ve /ask aktif.")
    except FileNotFoundError:
        logger.warning(
            "FAISS index bulunamadi — /search ve /ask devre disi. "
            "Indeks olusturmak icin: python scripts/build_index.py"
        )

    yield

    logger.info("Uygulama kapatiliyor.")


# ── FastAPI ───────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ISG Yapay Zeka NLP API",
    description="Is Sagligi ve Guvenligi arama ve soru-cevap sistemi.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────

class SearchInput(BaseModel):
    query: str = Field(..., min_length=3, description="ISG sorusu veya arama metni")
    top_k: int = Field(5, ge=1, le=20, description="Kac sonuc donsun")


class AskInput(BaseModel):
    query: str = Field(..., min_length=3, description="ISG sorusu")
    top_k: int = Field(5, ge=1, le=20, description="LLM'e verilecek kaynak sayisi")


# ── Mevcut endpoint'ler ───────────────────────────────────────────────────────

@app.get("/")
def read_root():
    return {"status": "healthy", "message": "ISG NLP Sistemi Sorunsuz Calisiyor!"}


@app.get("/health")
def health_details():
    if not model_loader.is_initialized():
        raise HTTPException(status_code=503, detail="Servis henuz hazir degil.")
    return {
        "status": "healthy",
        "offline_mode": True,
        "models": model_loader.get_metadata(),
    }


@app.post("/predict", response_model=ISGReportOutput)
def analyze_incident(payload: ISGReportInput):
    """Iş kazası metnini alır ve kategorisini döner."""
    try:
        prediction, confidence = predict_isg_incident(payload.text)
        return {
            "text": payload.text,
            "event_type": str(prediction),
            "body_part": None,
            "cause": None,
            "confidence_score": confidence,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Yapay zeka motoru hatasi: {exc}"
        ) from exc


# ── RAG endpoint'leri ─────────────────────────────────────────────────────────

@app.post("/search")
def search_isg(payload: SearchInput):
    """
    Vektör araması yapar ve en yakın belgeleri döner.
    LLM kullanmaz — hızlı mod.
    """
    from src.search import engine as search_engine

    if search_engine._index is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "FAISS index yuklu degil. "
                "Once calistirin: python scripts/build_index.py"
            ),
        )
    try:
        results = search_engine.search(payload.query, top_k=payload.top_k)
        return {"query": payload.query, "results": results}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Arama hatasi: {exc}") from exc


@app.post("/ask")
def ask_isg(payload: AskInput):
    """
    Vektör araması + Ollama LLM ile ISG sorusunu yanıtlar.
    Yalnızca getirilen bağlam metinlerine dayanarak cevap üretir.
    """
    from src.search import engine as search_engine
    from src.search.rag import ask

    if search_engine._index is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "FAISS index yuklu degil. "
                "Once calistirin: python scripts/build_index.py"
            ),
        )
    try:
        results = search_engine.search(payload.query, top_k=payload.top_k)
        answer = ask(payload.query, results)
        return {
            "query": payload.query,
            "answer": answer,
            "sources": results,
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Soru-cevap hatasi: {exc}") from exc


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.backend.app:app",
        host=os.getenv("APP_HOST", "127.0.0.1"),
        port=int(os.getenv("APP_PORT", "8001")),
        reload=True,
    )
