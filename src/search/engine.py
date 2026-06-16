"""
src/search/engine.py

FAISS tabanlı vektör arama motoru.

Startup'ta initialize() çağrılır, index bir kez yüklenir.
Sonraki her search() çağrısı yalnızca query'yi embed edip arama yapar.
"""

import pickle
from pathlib import Path
from typing import Optional

import faiss

BASE_DIR = Path(__file__).resolve().parent.parent.parent
INDEX_PATH = BASE_DIR / "data" / "isg_index.faiss"
DOCS_PATH = BASE_DIR / "data" / "isg_docs.pkl"

_index: Optional[faiss.Index] = None
_docs: Optional[list[dict]] = None


def initialize() -> None:
    """
    Startup'ta bir kez çağrılır. FAISS index ve belgeleri belleğe yükler.
    Index yoksa FileNotFoundError fırlatır (build_index.py henüz çalıştırılmamış).
    """
    global _index, _docs

    if _index is not None:
        return

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"FAISS index bulunamadi: {INDEX_PATH}\n"
            "Lutfen once calistirin: python scripts/build_index.py"
        )

    _index = faiss.read_index(str(INDEX_PATH))

    with DOCS_PATH.open("rb") as f:
        _docs = pickle.load(f)


def search(query: str, top_k: int = 5) -> list[dict]:
    """
    Kullanıcı sorgusunu embed eder, FAISS üzerinde nearest-neighbor arar
    ve en yakın top_k belgeyi skor ile birlikte döner.

    Args:
        query:  Kullanıcının ISG sorusu veya arama metni.
        top_k:  Kaç sonuç dönüleceği (varsayılan 5).

    Returns:
        [{"question": str|None, "text": str|None, "score": float}, ...]
    """
    if _index is None:
        raise RuntimeError(
            "Search engine baslatilmamis. "
            "Startup'ta engine.initialize() cagrildığından emin olun."
        )

    from src.model import model_loader

    embedder = model_loader.get_embedder()
    query_vec = embedder.encode(
        [query],
        show_progress_bar=False,
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = _index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        doc = _docs[idx]
        results.append(
            {
                "question": doc.get("question"),
                "text": doc.get("text"),
                "score": round(float(score), 4),
            }
        )

    return results
