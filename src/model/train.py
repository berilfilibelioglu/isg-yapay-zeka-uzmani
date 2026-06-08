# src/model/train.py
import os
import pandas as pd
import spacy
from spacy.training import Example

def train_isg_model():
    print("🧠 Yapay Zeka (NLP) model eğitim süreci başlatılıyor...")
    
    # 1. Ürettiğimiz ham test verisini okuyalım
    csv_path = os.path.join("data", "raw", "isg_notifications.csv")
    if not os.path.exists(csv_path):
        print(f"❌ Hata: {csv_path} bulunamadı! Lütfen önce generate_data.py dosyasını çalıştırın.")
        return
        
    df = pd.read_csv(csv_path)
    print(f"📊 {len(df)} adet İSG bildirimi eğitim için başarıyla yüklendi.")
    
    # 2. Boş bir Türkçe NLP modeli oluşturalım
    nlp = spacy.blank("tr")
    
    # 3. Modele metin sınıflandırma (textcat) yeteneği ekleyelim
    if "textcat" not in nlp.pipe_names:
        textcat = nlp.add_pipe("textcat", last=True)
    else:
        textcat = nlp.get_pipe("textcat")
        
    # Benzersiz kaza türlerini (etiketleri) yapay zekaya tanıtalım
    unique_labels = df["event_type"].unique()
    for label in unique_labels:
        textcat.add_label(label)
        print(f"🏷️ Yapay zekaya yeni kategori tanımlandı: {label}")
        
    # 4. Verileri SpaCy'nin anlayacağı eğitim formatına dönüştürelım
    train_data = []
    for _, row in df.iterrows():
        text = row["text"]
        label = row["event_type"]
        
        cats = {l: 0.0 for l in unique_labels}
        cats[label] = 1.0  # Doğru olan kaza türünü 1, diğerlerini 0 yapıyoruz
        
        train_data.append((text, {"cats": cats}))
        
    # 5. Modeli Eğitmeye Başlayalım (Training Loop)
    print("🏋️ Yapay zeka modeli şu an eğitiliyor, lütfen bekleyin...")
    optimizer = nlp.begin_training()
    
    # Verimiz küçük olduğu için 10 tur (epoch) döndürmek yeterli
    for epoch in range(10):
        losses = {}
        for text, annotations in train_data:
            doc = nlp.make_doc(text)
            example = Example.from_dict(doc, annotations)
            nlp.update([example], sgd=optimizer, losses=losses)
        print(f"🔄 Tur {epoch+1}/10 - Hata Payı (Loss): {losses['textcat']:.4f}")
        
    # 6. Eğitilen Akıllı Modeli Diske Kaydedelim
    output_dir = os.path.join("models", "isg_nlp_model")
    nlp.to_disk(output_dir)
    print(f"🎉 Zafer! Yapay zeka modelimiz başarıyla eğitildi ve '{output_dir}' klasörüne kaydedildi!")

if __name__ == "__main__":
    train_isg_model()