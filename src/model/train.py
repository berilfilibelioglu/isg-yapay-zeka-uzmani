"""
Model eğitim betiği.
Eğitim tamamlandığında classifier artifact'ını yeni hiyerarşiye kaydeder,
manifest.json ve registry.json'ı otomatik günceller.
"""
import os
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import json
import joblib
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from src.model.model_loader import compute_sha256

BASE_DIR       = Path(__file__).resolve().parent.parent.parent
DATA_PATH      = BASE_DIR / "data" / "processed" / "isg_notifications.csv"
EMBEDDER_PATH  = BASE_DIR / "models" / "embedder" / "paraphrase-multilingual-MiniLM-L12-v2"
CLASSIFIER_DIR = BASE_DIR / "models" / "classifier" / "isg_semantic_classifier"
ARTIFACT_NAME  = "v1.0.0.pkl"
OUTPUT_PATH    = CLASSIFIER_DIR / ARTIFACT_NAME
REGISTRY_PATH  = BASE_DIR / "models" / "registry.json"


def train_semantic_model() -> None:
    if not EMBEDDER_PATH.exists():
        raise FileNotFoundError(
            f"Embedder bulunamadı: {EMBEDDER_PATH}\n"
            "Lütfen önce çalıştırın: python scripts/download_embedder.py"
        )
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Veri seti bulunamadı: {DATA_PATH}")

    print("1. Veri seti yükleniyor...")
    df     = pd.read_csv(DATA_PATH, on_bad_lines="skip", engine="python")
    X_text = df["text"].tolist()
    y      = df["event_type"].tolist()

    print("2. Semantik Dil Modeli yükleniyor... (yerel MiniLM)")
    embedder = SentenceTransformer(str(EMBEDDER_PATH))

    print("3. Metinler vektörlere çevriliyor... (Biraz sürebilir)")
    X_embeddings = embedder.encode(X_text, show_progress_bar=True)

    print("4. Sınıflandırıcı eğitiliyor...")
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_embeddings, y)

    print("5. Model ve metadata kaydediliyor...")
    CLASSIFIER_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, OUTPUT_PATH)
    print(f"  Artifact  : {OUTPUT_PATH}")

    sha256 = compute_sha256(OUTPUT_PATH)
    manifest = {
        "name":           "isg_semantic_classifier",
        "format":         "pkl",
        "active_version": ARTIFACT_NAME,
        "sha256":         sha256,
        "migration_note": "Gelecek: skops formatına geçiş planlandı",
    }
    (CLASSIFIER_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  SHA-256   : {sha256}")

    # Registry güncellemesi (varsa okur, yoksa sıfırdan oluşturur)
    registry = {}
    if REGISTRY_PATH.exists():
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    registry.setdefault("embedder", {"name": "paraphrase-multilingual-MiniLM-L12-v2"})
    registry["classifier"] = {
        "name":           "isg_semantic_classifier",
        "active_version": ARTIFACT_NAME,
        "format":         "pkl",
    }
    REGISTRY_PATH.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  Registry  : {REGISTRY_PATH}")
    print("\nEĞİTİM TAMAMLANDI!")


if __name__ == "__main__":
    train_semantic_model()
