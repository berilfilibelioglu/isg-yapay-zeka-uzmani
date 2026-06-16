#!/usr/bin/env python3
"""
label_data.py

all_clean.jsonl kayıtlarını vLLM ile ISG / NON_ISG olarak etiketler.
vLLM'in paralel işleme kapasitesini asyncio + AsyncOpenAI ile kullanır:
aynı anda MAX_CONCURRENT istek gönderilir, throughput maksimize edilir.

Kullanım:
    python scripts/label_data.py
    python scripts/label_data.py --input data/clean/all_clean.jsonl --concurrency 64

Çıktı:
    data/clean/all_clean_labeled.jsonl
    Her satır: {"question": ..., "text": ..., "label": "ISG"|"NON_ISG", "label_confidence": "llm"}

Gereksinimler:
    pip install openai
    vLLM: vllm serve <model> --port 8000
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

from openai import AsyncOpenAI

VLLM_BASE_URL   = os.getenv("VLLM_BASE_URL",  "http://localhost:8000/v1")
VLLM_MODEL      = os.getenv("VLLM_MODEL",      "mistral")
VLLM_API_KEY    = os.getenv("VLLM_API_KEY",    "EMPTY")

DEFAULT_INPUT   = Path("data/clean/all_clean.jsonl")
DEFAULT_OUTPUT  = Path("data/clean/all_clean_labeled.jsonl")
LOG_EVERY       = 500

_LABEL_SYSTEM = (
    "Sen bir İSG (İş Sağlığı ve Güvenliği) içerik sınıflandırma uzmanısın. "
    "Verilen metni oku ve yalnızca şu iki etiketten birini yaz: ISG veya NON_ISG.\n"
    "ISG   : İş sağlığı, güvenliği, iş kazaları, mesleki hastalıklar, çalışma "
    "ortamı güvenliği, kişisel koruyucu donanım, acil durum prosedürleri, "
    "iş mevzuatı (6331 sayılı Kanun vb.) ile doğrudan ilgili içerik.\n"
    "NON_ISG: Bunların dışındaki her şey.\n"
    "Sadece 'ISG' veya 'NON_ISG' yaz. Başka hiçbir şey yazma."
)


def _build_user_message(record: dict) -> str:
    parts = []
    if record.get("question"):
        parts.append(f"Soru: {record['question']}")
    if record.get("text"):
        parts.append(f"Metin: {record['text'][:600]}")  # uzun metinleri kırp
    return "\n".join(parts)


async def _label_one(
    client: AsyncOpenAI,
    record: dict,
    semaphore: asyncio.Semaphore,
    idx: int,
) -> dict:
    """Tek bir kaydı vLLM'e gönderir, etiket alır ve sonucu döner."""
    async with semaphore:
        try:
            resp = await client.chat.completions.create(
                model=VLLM_MODEL,
                messages=[
                    {"role": "system", "content": _LABEL_SYSTEM},
                    {"role": "user",   "content": _build_user_message(record)},
                ],
                temperature=0.0,
                max_tokens=8,
            )
            raw = resp.choices[0].message.content.strip().upper()
            label = "ISG" if "ISG" in raw and "NON" not in raw else "NON_ISG"
        except Exception:
            label = "NON_ISG"  # hata durumunda güvenli default

    return {**record, "label": label, "label_confidence": "llm"}


async def run(input_path: Path, output_path: Path, concurrency: int) -> None:
    print(f"Girdi : {input_path}")
    print(f"Cikti : {output_path}")
    print(f"Model : {VLLM_MODEL}  |  {VLLM_BASE_URL}")
    print(f"Eslzm : {concurrency} esanlı istek\n")

    records = []
    with input_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    total = len(records)
    print(f"Toplam kayit: {total}")

    client    = AsyncOpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)
    semaphore = asyncio.Semaphore(concurrency)

    tasks = [
        _label_one(client, rec, semaphore, i)
        for i, rec in enumerate(records)
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    isg_count = 0

    with output_path.open("w", encoding="utf-8") as fout:
        for coro in asyncio.as_completed(tasks):
            result = await coro
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            completed += 1
            if result["label"] == "ISG":
                isg_count += 1

            if completed % LOG_EVERY == 0 or completed == total:
                print(
                    f"  {completed}/{total} tamamlandi | "
                    f"ISG: {isg_count} | NON_ISG: {completed - isg_count}"
                )

    await client.close()

    print(f"\nBitti!")
    print(f"  ISG    : {isg_count}")
    print(f"  NON_ISG: {total - isg_count}")
    print(f"  Cikti  : {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="vLLM ile ISG/NON_ISG batch etiketleme"
    )
    parser.add_argument("--input",       default=str(DEFAULT_INPUT))
    parser.add_argument("--output",      default=str(DEFAULT_OUTPUT))
    parser.add_argument("--concurrency", type=int, default=32,
                        help="Esanlı gonderilecek maksimum istek sayisi")
    args = parser.parse_args()

    asyncio.run(run(Path(args.input), Path(args.output), args.concurrency))


if __name__ == "__main__":
    main()
