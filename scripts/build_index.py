#!/usr/bin/env python3
"""
build_index.py

all_clean.jsonl'deki tüm kayıtları BGE-M3 ile embed eder ve
FAISS indeksine kaydeder. Tek seferlik çalıştırılır.

Çıktı:
    data/isg_index.faiss  - FAISS vektör indeksi
    data/isg_docs.pkl     - Belge metinleri (question, text)

Kullanım:
    python scripts/build_index.py
"""

import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA_PATH = Path("data/clean/all_clean.jsonl")
INDEX_PATH = Path("data/isg_index.faiss")
DOCS_PATH = Path("data/isg_docs.pkl")

BATCH_SIZE = 256
LOG_EVERY = 1000


def load_docs(path: Path) -> list[dict]:
    docs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def doc_to_text(doc: dict) -> str:
    parts = []
    if doc.get("question"):
        parts.append(doc["question"])
    if doc.get("text"):
        parts.append(doc["text"])
    return " ".join(parts)


def main() -> None:
    import faiss
    from src.model import model_loader

    print("Embedder yukleniyor (BGE-M3)...")
    model_loader.initialize(verify_hash=False)
    embedder = model_loader.get_embedder()
    print("Embedder hazir.")

    if not DATA_PATH.exists():
        print(f"HATA: Veri dosyasi bulunamadi: {DATA_PATH}")
        sys.exit(1)

    print(f"\nDokumanlar yukleniyor: {DATA_PATH}")
    docs = load_docs(DATA_PATH)
    total = len(docs)
    print(f"Toplam kayit: {total}")

    texts = [doc_to_text(d) for d in docs]

    print(f"\nEmbedding basliyor (batch_size={BATCH_SIZE})...")
    print("Her 1000 kayıtta ilerleme loglanacak.\n")

    all_vectors: list[np.ndarray] = []
    start_time = time.time()

    for i in range(0, total, BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        vecs = embedder.encode(
            batch,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        all_vectors.append(np.array(vecs, dtype="float32"))

        done = min(i + BATCH_SIZE, total)
        # Her LOG_EVERY kayıtta bir veya son batch'te log bas
        last_milestone = ((done - 1) // LOG_EVERY) * LOG_EVERY
        prev_milestone = ((done - len(batch) - 1) // LOG_EVERY) * LOG_EVERY
        if last_milestone != prev_milestone or done == total:
            elapsed = time.time() - start_time
            speed = done / elapsed if elapsed > 0 else 1.0
            remaining = (total - done) / speed
            print(
                f"  {done}/{total} tamamlandi | "
                f"gecen: {elapsed:.0f}s | "
                f"tahmini kalan: {remaining:.0f}s"
            )

    vectors = np.vstack(all_vectors).astype("float32")
    dim = vectors.shape[1]
    print(f"\nVektorler hazir: shape={vectors.shape}, dim={dim}")

    # FAISS IndexFlatIP: normalize edilmis vektorlerde inner product = cosine similarity
    print("FAISS index olusturuluyor...")
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    print(f"Index'e eklenen vektor sayisi: {index.ntotal}")

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    print(f"FAISS index kaydedildi: {INDEX_PATH}")

    with DOCS_PATH.open("wb") as f:
        pickle.dump(docs, f)
    print(f"Belgeler kaydedildi: {DOCS_PATH}")

    elapsed = time.time() - start_time
    print(f"\nTamamlandi! Toplam sure: {elapsed:.0f}s ({elapsed / 60:.1f} dakika)")
    print(f"Siradaki adim: uvicorn src.backend.app:app --reload")


if __name__ == "__main__":
    main()
