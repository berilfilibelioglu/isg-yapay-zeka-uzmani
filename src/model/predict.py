"""
Tahmin katmanı.
Model yükleme, offline konfigürasyonu ve bütünlük doğrulaması
model_loader modülü tarafından yönetilir.
"""
import numpy as np

# Bu import, offline env variable'larını model yüklenmeden önce tetikler.
from src.model import model_loader  # noqa: F401


def predict_isg_incident(text: str) -> tuple[str, float]:
    """
    Kullanıcıdan gelen metni anlamsal vektöre çevirir ve kategorisini tahmin eder.

    Returns:
        (kategori_adı, güven_skoru) tuple'ı
    """
    embedder   = model_loader.get_embedder()
    classifier = model_loader.get_classifier()

    embedding    = embedder.encode([text], show_progress_bar=False)
    prediction   = classifier.predict(embedding)[0]
    probabilities = classifier.predict_proba(embedding)[0]
    confidence   = float(np.max(probabilities))

    return prediction, confidence
