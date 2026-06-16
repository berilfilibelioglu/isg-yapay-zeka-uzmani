"""
Tek seferlik çalıştırılır. Embedder ağırlıklarını HF Hub'dan çekip
models/embedder/ altına kaydeder. Sonraki tüm çalıştırmalarda internet gerekmez.

Kullanım:
    python scripts/download_embedder.py

NOT: Bu betik çalışırken TRANSFORMERS_OFFLINE env variable'ı 0 olmalı
     ya da hiç set edilmemiş olmalı. download_embedder.py, model_loader'ı
     import etmez; bu nedenle offline mod bu betiği etkilemez.
"""
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

EMBEDDER_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
BASE_DIR  = Path(__file__).resolve().parent.parent
SAVE_PATH = BASE_DIR / "models" / "embedder" / EMBEDDER_NAME


def _write_manifest(model_dir: Path) -> None:
    required_files = sorted(
        f.name for f in model_dir.iterdir()
        if f.is_file() and f.name != "manifest.json"
    )
    manifest = {
        "name":           EMBEDDER_NAME,
        "source":         "huggingface",
        "required_files": required_files,
    }
    manifest_path = model_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Manifest oluşturuldu: {manifest_path} ({len(required_files)} dosya)")


def main():
    if SAVE_PATH.exists() and any(SAVE_PATH.iterdir()):
        print(f"Embedder zaten mevcut: {SAVE_PATH}")
        # Manifest eksikse yine de oluştur
        if not (SAVE_PATH / "manifest.json").exists():
            _write_manifest(SAVE_PATH)
        else:
            print("Yeniden indirmek için klasörü silin.")
        return

    print(f"'{EMBEDDER_NAME}' HF Hub'dan indiriliyor (bir kez)...")
    model = SentenceTransformer(EMBEDDER_NAME)

    SAVE_PATH.mkdir(parents=True, exist_ok=True)
    model.save(str(SAVE_PATH))
    print(f"Kaydedildi: {SAVE_PATH}")

    _write_manifest(SAVE_PATH)
    print("Sistem artık tamamen çevrimdışı (offline) çalışabilir.")


if __name__ == "__main__":
    main()
