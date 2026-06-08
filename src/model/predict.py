# src/model/predict.py
import os
import spacy
from src.model.schemas import ISGReportOutput

# 1. Modeli global olarak SADECE BİR KERE yüklüyoruz (Performans için kritik!)
model_path = os.path.join("models", "isg_nlp_model")
print(f"\n🧠 Yapay zeka beyni yükleniyor ({model_path})...")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"❌ Eğitilmiş model bulunamadı: {model_path}")
nlp = spacy.load(model_path)
print("✅ Model başarıyla uyandı!\n")

def predict_isg_incident(text: str) -> ISGReportOutput:
    """Eğitilen modeli kullanarak yeni gelen bir metnin kategorisini tahmin eder"""
    
    # 2. Metni hazırda bekleyen yapay zekaya işlettirelim
    doc = nlp(text)
    
    # 3. En yüksek güven skoruna sahip kategoriyi bulalım
    predictions = doc.cats
    best_match_label = max(predictions, key=predictions.get)
    confidence_score = predictions[best_match_label]
    
    # 4. Çıktımızı Pydantic şemamıza uygun olarak paketleyelim
    return ISGReportOutput(
        text=text,
        event_type=best_match_label,
        body_part="Şimdilik Statik",
        cause="Şimdilik Statik",
        confidence_score=round(float(confidence_score), 4)
    )

if __name__ == "__main__":
    print("======================================================")
    print(" 🤖 İSG Uzmanı Yapay Zeka Canlı Testine Hoş Geldiniz! ")
    print("      (Çıkmak için 'q' veya 'çıkış' yazın)            ")
    print("======================================================\n")
    
    # 5. Canlı Sohbet Döngüsü (Kullanıcı çıkana kadar devam eder)
    while True:
        user_input = input("🗣️ Yeni Kaza Senaryosunu Yazın: ")
        
        if user_input.lower() in ['q', 'çıkış', 'quit']:
            print("👋 Test sonlandırılıyor. İyi çalışmalar!")
            break
            
        if not user_input.strip():
            continue
            
        # Pydantic objemizi fonksiyonumuzdan alıyoruz
        sonuc = predict_isg_incident(user_input)
        sonuc = predict_isg_incident(user_input)
        
        # BAŞ MİMAR DOKUNUŞU: Senin istediğin o harika "Güvenlik Eşiği" (Threshold) Mantığı
        print("-" * 65)
        
        if sonuc.confidence_score < 0.60: # Eğer %60'tan az eminse HATA moduna geç!
            print(" ⚠️  SİSTEM UYARISI : Karar Verilemedi!")
            print(f" 📉  Eminlik Seviyesi : % {sonuc.confidence_score * 100:.2f}")
            print(" 💬  Sistem Mesajı  : Kayıtlarımızda bu tarife tam uyan bir kaza geçmişi bulunamadı.")
            print(f" 💡  Öneri          : Buna en yakın '{sonuc.event_type}' kategorisini saptadım.")
            print("                     Şunu mu demeye çalıştınız? Lütfen kaza anını (düşme, kesilme vb.) daha detaylı yazın.")
        else:
            # Eminse normal ve gururlu bir şekilde cevabı ver
            print(f" 🏷️  Yapay Zekanın Teşhisi : {sonuc.event_type}")
            print(f" 📊  Güven Skoru (Eminlik) : % {sonuc.confidence_score * 100:.2f}")
            print(" ✅  Durum                 : Güvenilir Teşhis")
            
        print("-" * 65 + "\n")
       