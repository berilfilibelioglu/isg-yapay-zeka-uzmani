"""
Model yükleme, bütünlük doğrulama ve format soyutlama katmanı.

Bu modül import edildiği anda offline env variable'larını zorlar;
tüm HF kütüphaneleri bu import'tan sonra yüklenmelidir.
"""
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

# ── Offline modu: HF kütüphaneleri yüklenmeden önce zorlanır ──────────────────
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# ── Modül seviyesi önbellek ────────────────────────────────────────────────────
_embedder   = None
_classifier = None
_initialized = False
_loaded_metadata: dict = {}


# ═══════════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════════

def initialize(verify_hash: Optional[bool] = None) -> None:
    """
    Uygulama startup'ında bir kez çağrılır.
    Modelleri yükler, bütünlüğünü doğrular ve modül önbelleğine alır.

    Args:
        verify_hash: None → VERIFY_MODEL_HASH env değişkenine göre karar verir.
    """
    global _embedder, _classifier, _initialized, _loaded_metadata

    if _initialized:
        logger.debug("Model loader zaten başlatılmış, atlanıyor.")
        return

    if verify_hash is None:
        verify_hash = os.getenv("VERIFY_MODEL_HASH", "true").lower() == "true"

    logger.info("Model yükleme başlıyor... (hash doğrulama: %s)", verify_hash)

    _classifier, clf_meta = _load_classifier(verify_hash)
    _embedder,   emb_meta = _load_embedder(verify_hash)

    _loaded_metadata = {"classifier": clf_meta, "embedder": emb_meta}
    _initialized = True
    logger.info("Tüm modeller başarıyla yüklendi.")


def get_embedder():
    """Önbellekteki SentenceTransformer nesnesini döner."""
    _assert_initialized()
    return _embedder


def get_classifier():
    """Önbellekteki sklearn classifier nesnesini döner."""
    _assert_initialized()
    return _classifier


def get_metadata() -> dict:
    """Yüklenen modellerin versiyon ve path bilgilerini döner."""
    _assert_initialized()
    return _loaded_metadata


def is_initialized() -> bool:
    return _initialized


def compute_sha256(path: Path) -> str:
    """Verilen dosyanın SHA-256 hash değerini hesaplar. (Dışarıdan kullanılabilir)"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_classifier_integrity(model_dir: Path, artifact_name: str) -> None:
    """
    Classifier artifact'ının SHA-256 değerini manifest.json ile karşılaştırır.
    Uyuşmazlıkta ValueError fırlatır.
    """
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest bulunamadı: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hash = manifest.get("sha256")

    if not expected_hash:
        raise ValueError(f"Manifest'te 'sha256' alanı eksik: {manifest_path}")

    artifact_path = model_dir / artifact_name
    actual_hash   = compute_sha256(artifact_path)

    if actual_hash != expected_hash:
        raise ValueError(
            f"Hash doğrulama başarısız: {artifact_path.name}\n"
            f"  Beklenen : {expected_hash}\n"
            f"  Bulunan  : {actual_hash}\n"
            "Model dosyası bozulmuş veya yetkisiz değiştirilmiş olabilir."
        )
    logger.info("Hash doğrulandı: %s", artifact_path.name)


# ═══════════════════════════════════════════════════════════════════════════════
# Private
# ═══════════════════════════════════════════════════════════════════════════════

def _assert_initialized() -> None:
    if not _initialized:
        raise RuntimeError(
            "Model loader başlatılmamış. "
            "Startup'ta model_loader.initialize() çağrıldığından emin olun."
        )


def _load_registry() -> dict:
    registry_path = BASE_DIR / "models" / "registry.json"
    if not registry_path.exists():
        raise FileNotFoundError(
            f"Model registry bulunamadı: {registry_path}\n"
            "Lütfen çalıştırın: python scripts/setup_model_registry.py"
        )
    return json.loads(registry_path.read_text(encoding="utf-8"))


def _load_classifier(verify_hash: bool) -> tuple[Any, dict]:
    import joblib

    registry = _load_registry()
    cfg           = registry["classifier"]
    model_dir     = BASE_DIR / "models" / "classifier" / cfg["name"]
    artifact_name = cfg["active_version"]
    artifact_path = model_dir / artifact_name

    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Classifier artifact bulunamadı: {artifact_path}\n"
            "Eğitim: python src/model/train.py\n"
            "Registry: python scripts/setup_model_registry.py"
        )

    if verify_hash:
        verify_classifier_integrity(model_dir, artifact_name)

    fmt = cfg.get("format", "pkl")

    # ── FORMAT GEÇİŞ NOKTASI ─────────────────────────────────────────────────
    # Bu if/elif bloğu, ilerideki format göçleri için tek değişim noktasıdır.
    # skops  : import skops.io; model = skops.io.load(artifact_path, trusted=[...])
    # ONNX   : import onnxruntime; model = onnxruntime.InferenceSession(str(artifact_path))
    if fmt == "pkl":
        model = joblib.load(artifact_path)
    else:
        raise NotImplementedError(
            f"Desteklenmeyen format: '{fmt}'. "
            "Desteklenenler: 'pkl'. Yakında: 'skops', 'onnx'."
        )
    # ─────────────────────────────────────────────────────────────────────────

    meta = {
        "name":    cfg["name"],
        "version": artifact_name,
        "format":  fmt,
        "path":    str(artifact_path),
    }
    return model, meta


def _load_embedder(verify_hash: bool) -> tuple[Any, dict]:
    from sentence_transformers import SentenceTransformer

    registry    = _load_registry()
    cfg         = registry["embedder"]
    embedder_dir = BASE_DIR / "models" / "embedder" / cfg["name"]

    if not embedder_dir.exists():
        raise FileNotFoundError(
            f"Embedder dizini bulunamadı: {embedder_dir}\n"
            "Lütfen çalıştırın: python scripts/download_embedder.py"
        )

    if verify_hash:
        _verify_embedder_manifest(embedder_dir)

    model = SentenceTransformer(str(embedder_dir))

    meta = {
        "name": cfg["name"],
        "path": str(embedder_dir),
    }
    return model, meta


def _verify_embedder_manifest(embedder_dir: Path) -> None:
    manifest_path = embedder_dir / "manifest.json"
    if not manifest_path.exists():
        logger.warning(
            "Embedder manifest yok: %s — dosya bütünlüğü atlanıyor.", manifest_path
        )
        return

    manifest       = json.loads(manifest_path.read_text(encoding="utf-8"))
    required_files = manifest.get("required_files", [])
    missing        = [f for f in required_files if not (embedder_dir / f).exists()]

    if missing:
        raise FileNotFoundError(
            f"Embedder eksik dosyalar: {missing}\n"
            "Yeniden indirin: python scripts/download_embedder.py"
        )
    logger.info("Embedder dosya bütünlüğü doğrulandı (%d dosya).", len(required_files))
