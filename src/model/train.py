import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
import joblib
import os

def train_semantic_model():
    print("1. Veri seti yükleniyor...")
    # Dosya yolunu kendi klasör yapına göre kontrol et
    df = pd.read_csv("data/processed/isg_notifications.csv", on_bad_lines='skip', engine='python') 
    X_text = df["text"].tolist()
    y = df["event_type"].tolist()

    print("2. Semantik Dil Modeli yükleniyor... (MiniLM)")
    embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

    print("3. Metinler matematiksel anlama (vektörlere) çevriliyor... (Biraz sürebilir)")
    X_embeddings = embedder.encode(X_text, show_progress_bar=True)

    print("4. Yapay Zeka sınıflandırıcısı eğitiliyor...")
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_embeddings, y)

    print("5. Yeni model kaydediliyor...")
    os.makedirs("models/isg_nlp_model", exist_ok=True)
    joblib.dump(clf, "models/isg_nlp_model/isg_semantic_classifier.pkl")
    
    print("✅ EĞİTİM TAMAMLANDI! Sistem artık kelimeleri değil, anlamları okuyor.")

if __name__ == "__main__":
    train_semantic_model()