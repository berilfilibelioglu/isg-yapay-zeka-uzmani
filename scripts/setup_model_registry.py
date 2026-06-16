"""
Mevcut model yapısını yeni registry tabanlı hiyerarşiye taşır.
Yeniden çalıştırılması güvenlidir (idempotent).

Kullanım:
    python scripts/setup_model_registry.py

Ne yapar:
    1. models/isg_nlp_model/isg_semantic_classifier.pkl
       → models/classifier/isg_semantic_classifier/v1.0.0.pkl
    2. Her iki model için manifest.json oluşturur (SHA-256 dahil)
    3. models/registry.json oluşturur
"""
import json
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.model.model_loader import compute_sha256  # noqa: E402

# ── Yollar ────────────────────────────────────────────────────────────────────
OLD_CLASSIFIER  = BASE_DIR / "models" / "isg_nlp_model" / "isg_semantic_classifier.pkl"
CLASSIFIER_DIR  = BASE_DIR / "models" / "classifier" / "isg_semantic_classifier"
ARTIFACT_NAME   = "v1.0.0.pkl"
REGISTRY_PATH   = BASE_DIR / "models" / "registry.json"
EMBEDDER_NAME   = "paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDER_DIR    = BASE_DIR / "models" / "embedder" / EMBEDDER_NAME


# ── Adımlar ───────────────────────────────────────────────────────────────────

def step_migrate_classifier() -> bool:
    """Eski .pkl'i kopyalar, SHA-256 hesaplar, manifest.json üretir."""
    artifact_path = CLASSIFIER_DIR / ARTIFACT_NAME

    if not OLD_CLASSIFIER.exists() and not artifact_path.exists():
        print("  [UYARI] Classifier bulunamadı.")
        print(f"           Beklenen eski konum : {OLD_CLASSIFIER}")
        print("           Önce modeli eğitin   : python src/model/train.py")
        return False

    CLASSIFIER_DIR.mkdir(parents=True, exist_ok=True)

    if not artifact_path.exists():
        shutil.copy2(OLD_CLASSIFIER, artifact_path)
        print(f"  Kopyalandi : {OLD_CLASSIFIER.name} -> {artifact_path}")
    else:
        print(f"  Mevcut     : {artifact_path}  (üzerine yazılmadı)")

    sha256   = compute_sha256(artifact_path)
    manifest = {
        "name":           "isg_semantic_classifier",
        "format":         "pkl",
        "active_version": ARTIFACT_NAME,
        "sha256":         sha256,
        "migration_note": "Gelecek: skops formatına geçiş planlandı",
    }
    manifest_path = CLASSIFIER_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  Manifest   : {manifest_path}")
    print(f"  SHA-256    : {sha256}")
    return True


def step_create_embedder_manifest() -> bool:
    """İndirilen embedder dosyaları için required_files listesiyle manifest üretir."""
    if not EMBEDDER_DIR.exists():
        print(f"  [UYARI] Embedder bulunamadı: {EMBEDDER_DIR}")
        print("           Önce çalıştırın: python scripts/download_embedder.py")
        return False

    required_files = sorted(
        f.name for f in EMBEDDER_DIR.iterdir()
        if f.is_file() and f.name != "manifest.json"
    )
    manifest = {
        "name":           EMBEDDER_NAME,
        "source":         "huggingface",
        "required_files": required_files,
    }
    manifest_path = EMBEDDER_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  Manifest     : {manifest_path}")
    print(f"  Dosya sayısı : {len(required_files)}")
    return True


def step_create_registry() -> None:
    """Aktif model versiyonlarını tanımlayan registry.json'ı oluşturur."""
    registry = {
        "classifier": {
            "name":           "isg_semantic_classifier",
            "active_version": ARTIFACT_NAME,
            "format":         "pkl",
        },
        "embedder": {
            "name": EMBEDDER_NAME,
        },
    }
    REGISTRY_PATH.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  Registry : {REGISTRY_PATH}")


def main():
    print("=" * 55)
    print("  Model Registry Kurulum Betiği")
    print("=" * 55)

    print("\n[1/3] Classifier taşınıyor ve manifest oluşturuluyor...")
    step_migrate_classifier()

    print("\n[2/3] Embedder manifest oluşturuluyor...")
    step_create_embedder_manifest()

    print("\n[3/3] registry.json oluşturuluyor...")
    step_create_registry()

    print("\n" + "=" * 55)
    print("  Kurulum tamamlandı!")
    print("=" * 55)
    print("\nSıradaki adımlar:")
    print("  copy .env.example .env")
    print("  python -m uvicorn src.backend.app:app --host 127.0.0.1 --port 8000 --reload")


if __name__ == "__main__":
    main()
