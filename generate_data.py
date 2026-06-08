# generate_data.py
import os
import pandas as pd

def generate_synthetic_isg_data():
    print("🤖 Sentetik İSG veri seti üretimi başlatılıyor...")
    
    # Gerçekçi İSG kaza senaryoları şablonu
    data = [
        {
            "text": "İnşaat sahasında iskele kurarken yüksekten düşme sonucu işçinin sağ ayak bileği burkuldu.",
            "event_type": "Yüksekten Düşme",
            "body_part": "sağ ayak bileği",
            "cause": "iskele"
        },
        {
            "text": "Montaj bandında çalışan operatörün eldiveni dönen aksama sıkıştı ve parmağı kesildi.",
            "event_type": "Uzuv Sıkışması",
            "body_part": "parmağı",
            "cause": "dönen aksam"
        },
        {
            "text": "Depoda forklift geri manevra yaparken raftan düşen ağır koli personelin omzuna çarptı.",
            "event_type": "Malzeme Düşmesi / Çarpma",
            "body_part": "omzuna",
            "cause": "ağır koli"
        },
        {
            "text": "Kaynak atölyesinde maskesiz çalışan çırağın gözüne sıçrayan çapak nedeniyle kornea zedelendi.",
            "event_type": "Göz Yaralanması",
            "body_part": "gözüne",
            "cause": "çapak"
        },
        {
            "text": "Zemindeki kablolara takılan temizlik personeli dengesini kaybederek yere düştü ve sol el bileğini incitti.",
            "event_type": "Düşme / Takılma",
            "body_part": "sol el bileğini",
            "cause": "Zemindeki kablolara"
        }
    ]
    
    # Veriyi genişletmek için şablonu çoklayalım (Eğitim için min 20-30 satır iyi olur)
    expanded_data = data * 5  # 25 satırlık temiz bir test veri seti
    
    # DataFrame oluşturma
    df = pd.DataFrame(expanded_data)
    
    # Klasörün varlığını kontrol et, yoksa oluştur
    output_dir = os.path.join("data", "raw")
    os.makedirs(output_dir, exist_ok=True)
    
    # Excel veya CSV olarak kaydetme
    output_path = os.path.join(output_dir, "isg_notifications.csv")
    df.to_csv(output_path, index=False, encoding="utf-8")
    
    print(output_path)
    print(f"✅ Toplam {len(df)} adet İSG bildirimi '{output_path}' konumuna başarıyla kaydedildi!")

if __name__ == "__main__":
    generate_synthetic_isg_data()