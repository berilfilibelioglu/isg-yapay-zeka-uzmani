import joblib
from sentence_transformers import SentenceTransformer
import numpy as np
import os

# Mevcut dosyanın konumundan kök dizine gitmek için:
# src/model/predict.py -> ../../models/...
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(BASE_DIR, "models", "isg_nlp_model", "isg_semantic_classifier.pkl")
print("Tahmin motoru ve Semantik Model (Embedder) ayağa kaldırılıyor...")
embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
classifier = joblib.load(MODEL_PATH)

def predict_isg_incident(text: str):
    """
    Kullanıcıdan gelen metni anlamsal vektöre çevirir ve kategorisini tahmin eder.
    """
    embedding = embedder.encode([text])
    prediction = classifier.predict(embedding)[0]
    
    probabilities = classifier.predict_proba(embedding)[0]
    confidence = float(np.max(probabilities))

    return prediction, confidence