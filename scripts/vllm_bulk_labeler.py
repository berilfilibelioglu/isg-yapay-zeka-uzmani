#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vllm_bulk_labeler.py

data/clean/questions.jsonl dosyasindaki sorulari vLLM ile ISG / ISG-degil olarak etiketler.
Her satira isg_status: 1 veya 0 alani eklenerek
data/clean/questions_labeled.jsonl dosyasina yazilir.

Kullanim:
    python scripts/vllm_bulk_labeler.py
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

# ---------------------------------------------------------------------------
# Yollar  (script nerede olursa olsun proje kokune gore cozumlenir)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH   = PROJECT_ROOT / "data/clean/questions.jsonl"
OUTPUT_PATH  = PROJECT_ROOT / "data/clean/questions_labeled.jsonl"

# ---------------------------------------------------------------------------
# vLLM baglantisi
# ---------------------------------------------------------------------------
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
MODEL_NAME    = os.getenv("VLLM_MODEL",    "Qwen/Qwen3.5-9B")
VLLM_API_KEY  = os.getenv("VLLM_API_KEY",  "token-yok")
MAX_WORKERS   = int(os.getenv("VLLM_WORKERS", "16"))

client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
/no_think
Sen ust duzey bir Is Sagligi ve Guvenligi (ISG) Semantik Analiz Uzmanisisin. Gorev, iletilen kullanici metinlerinin "gercek bir is sahasindaki tehlike, risk, ramak kala, is kazasi, meslek hastaligi, ISG profesyonellerinin sorumlulukları veya resmi ISG mevzuati (Orn: 6331 Sayili Kanun)" baglaminda olup olmadigini tespit etmektir.

[COK KRITIK] KELIME EZBERLEME VE BAGDIS ETI ETLEME TUZAGI:
Metinde "kaza", "kanun", "madde", "ceza", "sigorta", "patron", "isci" gibi kelimelerin gecmesi, o metni dogrudan ISG verisi YAPMAZ! Kelime bazli ezberleme yapma, cumlenin ana niyetini (intent) semantik olarak analiz et.

- {"isg_status": 1} (ISG): Metin resmi mevzuat sorusu da olabilir, samimi forum diliyle is kazasi/risk senaryosu da olabilir. Dogrudan isci sagligi ve is guvenligi kurallari/riskleri ile butunlesik anlam tasimalidir.
- {"isg_status": 0} (ISG Degil / Idari / Genel Sohbet): Gunluk selamlasmalar, bos forum geyikleri ISG DEGILDIR. Ayrica; genel is hukuku (4857 sayili kanunun ISG disi maddeleri), SGK/sigorta prim takipleri, kidem tazminati, ise alim/Iskur surecleri, kadin isci kadrolari gibi insan kaynaklari ve idari konular "ISG" kapsami disindadir ve 0 olarak etiketlenmelidir.

KURAL: Cikti olarak SADECE ve SADECE belirtilen JSON formatini don ({"isg_status": X}). Asla aciklama ekleme!\
"""

# ---------------------------------------------------------------------------
# Few-shot ornekleri  (user metni, beklenen assistant cevabi)
# ---------------------------------------------------------------------------
FEW_SHOT_EXAMPLES = [
    (
        "Benim takildigim bir konu var... olumlu bir kaza oldu... tarla sahibi ne derece kusurlu olur?",
        '{"isg_status": 1}',
    ),
    (
        "Reha bey calismalarinizi mumkunse bizede gonderebilirmisiniz",
        '{"isg_status": 0}',
    ),
    (
        "6331 sayili Is Sagligi ve Guvenligi Kanununun uygulama kapsami nedir",
        '{"isg_status": 1}',
    ),
    (
        "Onay neden yaptiramadinis",
        '{"isg_status": 0}',
    ),
    (
        "Isyerindeki cirak ve stajyerler de Kanun kapsaminda midir",
        '{"isg_status": 1}',
    ),
    (
        "Iskur a mi gittiniz",
        '{"isg_status": 0}',
    ),
    (
        "6331 sayili Kanunda yer alan isveren vekili kimdir",
        '{"isg_status": 1}',
    ),
    (
        "Sigortali olduk diyelim, peki sigortamiz odeniyor mu nereden bilecegiz",
        '{"isg_status": 0}',
    ),
    (
        "4857 sayili is kanununa gore 01.01.2010 tarihinden itibaren Mesleki Egitim almamis iscilerin calistirilmasi hakkindaki zorunluluk ileri bir tarihe mi ertelendi",
        '{"isg_status": 1}',
    ),
    (
        "Kadin isci sayisi belirlenirken ayni patronun sadece o isyerindeki isci sayisi mi esas alinir",
        '{"isg_status": 0}',
    ),
    (
        "Is Sagligi ve Guvenligi Uzmanlarinin Cezai Sorumlulugu Ne Anlama Gelir",
        '{"isg_status": 1}',
    ),
    (
        "Patron mahkeme kararina uymazsa ne olur",
        '{"isg_status": 0}',
    ),
    (
        "Is Sagligi ve Guvenligi Uzmanlari Hangi Suclarla Yargilanabilirler",
        '{"isg_status": 1}',
    ),
    (
        "Ulkemizde sigorta sistemi iyi calisiyor mu",
        '{"isg_status": 0}',
    ),
]


# ---------------------------------------------------------------------------
# Yardimci fonksiyonlar
# ---------------------------------------------------------------------------

def _build_messages(text: str) -> list:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_text, assistant_reply in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user",      "content": user_text})
        messages.append({"role": "assistant", "content": assistant_reply})
    messages.append({"role": "user", "content": text})
    return messages


def _label_one(row_data: dict) -> dict:
    text = row_data.get("question", row_data.get("text", "")).strip()
    if not text:
        return {**row_data, "isg_status": 0}

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=_build_messages(text),
            temperature=0.0,
            max_tokens=50,
            timeout=10,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = response.choices[0].message.content.strip()
        # <think>...</think> blogu varsa sonrasini al
        if "</think>" in raw:
            raw = raw.split("</think>")[-1].strip()
        isg_status = 1 if ('"isg_status": 1' in raw or '"isg_status":1' in raw or raw.strip() == "1") else 0
    except Exception:
        isg_status = 0

    return {**row_data, "isg_status": isg_status}


# ---------------------------------------------------------------------------
# Ana akis
# ---------------------------------------------------------------------------

def main() -> None:
    print("[1/5] Etiketleme motoru basariyla tetiklendi!")

    if not INPUT_PATH.exists():
        print(f"HATA: Girdi dosyasi bulunamadi -> {INPUT_PATH}")
        return

    # --- Girdi oku ---
    records = []
    with INPUT_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    total = len(records)
    print(f"[2/5] Toplam {total} satir yuklendi.")
    print(f"[3/5] Model: {MODEL_NAME}  |  Sunucu: {VLLM_BASE_URL}  |  Workers: {MAX_WORKERS}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results   = [None] * total
    completed = 0
    isg_count = 0
    start_ts  = time.time()

    print(f"[4/5] Paralel etiketleme baslatildi...")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_idx = {
            executor.submit(_label_one, rec): idx
            for idx, rec in enumerate(records)
        }

        for future in as_completed(future_to_idx):
            idx          = future_to_idx[future]
            results[idx] = future.result()
            completed   += 1

            if results[idx]["isg_status"] == 1:
                isg_count += 1

            if completed % 50 == 0 or completed == total:
                elapsed   = time.time() - start_ts
                remaining = (elapsed / completed) * (total - completed) if completed else 0
                print(
                    f"  Ilerleme: {completed}/{total} | "
                    f"Gecen: {int(elapsed)}s | "
                    f"Kalan: {int(remaining)}s"
                )

    # --- Ciktiyi yaz ---
    print(f"[5/5] Sonuclar yaziliyor -> {OUTPUT_PATH}")
    with OUTPUT_PATH.open("w", encoding="utf-8") as fout:
        for row in results:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_min = (time.time() - start_ts) / 60
    print(f"\nTamamlandi! Toplam sure: {total_min:.1f} dakika")
    print(f"  ISG (1)      : {isg_count}")
    print(f"  ISG-Degil (0): {total - isg_count}")
    print(f"  Cikti        : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
