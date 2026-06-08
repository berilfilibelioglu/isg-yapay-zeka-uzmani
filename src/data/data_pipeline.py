# src/data/data_pipeline.py
import os
import time
import pandas as pd
from deep_translator import GoogleTranslator

def translate_text(text: str) -> str:
    """İngilizce metni Google Translate ile Türkçeye çevirir."""
    try:
        time.sleep(0.2) 
        return GoogleTranslator(source='en', target='tr').translate(text)
    except Exception as e:
        return text

def run_data_pipeline():
    print("\n🚀 İSG Büyük Veri Motoru (V2 - Akıllı Eşleştirme ve Dengeleme) Başlatılıyor...\n")
    
    raw_data_path = os.path.join("data", "raw", "raw_osha_reports.csv")
    processed_data_path = os.path.join("data", "processed", "isg_notifications.csv")
    
    # 1. Dev Veriyi Okuyalım
    df_raw = pd.read_csv(raw_data_path, on_bad_lines='skip', engine='python', encoding='utf-8-sig', sep=';')
    df_raw.columns = df_raw.columns.str.strip().str.lower()
    df_raw = df_raw.rename(columns={'final narrative': 'description', 'eventtitle': 'category'})
    
    if 'description' not in df_raw.columns or 'category' not in df_raw.columns:
        df_raw.columns = ['description', 'category'] + list(df_raw.columns[2:])
        
    print(f"📦 Devasa veri seti okundu: Toplam {len(df_raw)} satır.")

    # 2. AKILLI ETİKETLEME (Kelime Sırasıyla: SPESIFIK → GENEL)
    def map_osha_category(osha_cat):
        cat = str(osha_cat).lower()
        
        # 1. SPESIFIK KATEGORİLER (ÖNCELİKLİ - KASA ÇAKIŞMASI RİSKİ YÜKSEK)
        if "electric" in cat or "shock" in cat or "volt" in cat or "wire" in cat or "electrocut" in cat:
            return "Elektrik Çarpması"
        elif "cut" in cat or "lacerat" in cat or "puncture" in cat or "blade" in cat or "saw" in cat or "knife" in cat:
            return "Kesici / Delici Alet Yaralanması"
        elif "burn" in cat or "chemical" in cat or "acid" in cat or "heat" in cat or "fire" in cat or "scald" in cat:
            return "Yanık / Kimyasal Teması"
        elif "eye" in cat or "vision" in cat:
            return "Göz Yaralanması"
        
        # 2. ORTA DÜZEY KATEGORİLER
        elif "caught" in cat or "amputat" in cat or "entangle" in cat or "crush" in cat:
            return "Uzuv Sıkışması"
        elif "sprain" in cat or "strain" in cat or "ergonomic" in cat or "lift" in cat or "back pain" in cat or "twist" in cat:
            return "Ergonomik / Kas-İskelet İncinmesi"
        elif "vehicle" in cat or "forklift" in cat or "truck" in cat or "crash" in cat or "motor" in cat or "collision" in cat:
            return "Araç / İş Makinesi Kazası"
        
        # 3. GENEL KATEGORİLER (KASA ÇAKIŞMASI RİSKİ AZ)
        elif "struck" in cat or "hit" in cat or "impact" in cat:
            return "Malzeme Düşmesi / Çarpma"
        elif "fall" in cat or "slip" in cat or "trip" in cat:
            return "Yüksekten Düşme / Takılma"
        
        else:
            return "DİĞER"  # Tanımlanmayan kategoriler

    df_raw['hedef_kategori'] = df_raw['category'].apply(map_osha_category)

    # 3. VERİ DENGELEME (Class Balancing) - Her kategoriden eşit sayıda (300 adet) alalım
    balanced_dfs = []
    hedef_sayi = 300
    
    for cat in df_raw['hedef_kategori'].unique():
        if cat == "DİĞER": 
            continue # Sadece net bildiğimiz 4 ana kategoriye odaklanıyoruz
            
        cat_df = df_raw[df_raw['hedef_kategori'] == cat]
        if len(cat_df) > hedef_sayi:
            cat_df = cat_df.sample(n=hedef_sayi, random_state=42)
        balanced_dfs.append(cat_df)
        
    # Parçaları birleştirip karıştıralım
    df_balanced = pd.concat(balanced_dfs).sample(frac=1, random_state=42).reset_index(drop=True)
    
    print("\n⚖️ Veri Dengelendi! İşte modele sunulacak kusursuz eğitim seti:")
    for cat in df_balanced['hedef_kategori'].unique():
        print(f"  👉 {cat}: {len(df_balanced[df_balanced['hedef_kategori'] == cat])} adet")
        
    # 4. Çeviri İşlemi
    print(f"\n🔄 Toplam {len(df_balanced)} adet kaza çevriliyor (Yaklaşık 5-7 dakika sürebilir)...")
    
    translated_descriptions = []
    final_categories = []
    
    for index, row in df_balanced.iterrows():
        tr_text = translate_text(str(row['description'])) 
        translated_descriptions.append(tr_text)
        final_categories.append(row['hedef_kategori'])
        
        if len(translated_descriptions) % 50 == 0:
            print(f"   ⏳ {len(translated_descriptions)} / {len(df_balanced)} satır çevrildi...")
            
    df_processed = pd.DataFrame({
        "text": translated_descriptions,
        "event_type": final_categories
    })
    
    os.makedirs(os.path.dirname(processed_data_path), exist_ok=True)
    df_processed.to_csv(processed_data_path, index=False, encoding="utf-8")
    
    print(f"\n✅ MUHTEŞEM! {len(df_processed)} adet dengelenmiş ve tertemiz İSG verisi kaydedildi!")
    print("💡 Artık 'train.py' dosyasını çalıştırıp gerçek bir canavar eğitebiliriz!")

if __name__ == "__main__":
    run_data_pipeline()