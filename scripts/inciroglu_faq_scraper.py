#!/usr/bin/env python3
"""
inciroglu_faq_scraper.py

incirogludanismanlik.com ISG sıkça sorulan sorular sayfasından
soru-cevap çiftlerini çeker ve JSONL/CSV formatında kaydeder.

HTML yapısı (Bootstrap accordion / Fusion panel):
    div.fusion-panel.panel-default
        div.panel-heading > h4.panel-title.toggle   ← soru
        div.panel-collapse > div.panel-body.toggle-content > p  ← cevap

Örnek:
    python scripts/inciroglu_faq_scraper.py
    python scripts/inciroglu_faq_scraper.py --output-csv data/inciroglu_faq_posts.csv

Kurulum:
    pip install requests beautifulsoup4 lxml
"""

import argparse
import csv
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup

DEFAULT_URL = "https://www.incirogludanismanlik.com/is-sagligi-ve-guvenliginde-sikca-sorulan-sorular/"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "tr-TR,tr;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


@dataclass
class FaqEntry:
    id: str
    source: str
    source_type: str
    source_url: str
    question_no: int
    language: str
    question: str
    text: str
    label: str
    label_confidence: str
    content_type: str
    domain: str
    is_hard_negative: bool
    needs_human_review: bool
    scraped_at: str
    metadata: dict


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def text_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_html(url: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=30)
            resp.raise_for_status()
            # Encoding'i HTML meta'dan veya response header'dan otomatik al
            if resp.encoding and resp.encoding.lower() in ("iso-8859-9", "windows-1254", "latin-1"):
                resp.encoding = "utf-8"
            return resp.text
        except requests.RequestException as exc:
            print(f"  Hata deneme {attempt + 1}/{retries}: {exc}")
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Sayfa cekilemedi: {url}")


def extract_faq_entries(html: str, url: str) -> list[FaqEntry]:
    soup = BeautifulSoup(html, "lxml")
    entries = []

    # Her accordion bloğu: div.fusion-panel.panel-default
    panels = soup.select("div.fusion-panel.panel-default")

    for idx, panel in enumerate(panels, start=1):
        # Soru: h4.panel-title içindeki metin
        # fusion-toggle-heading varsa ondan, yoksa doğrudan h4'ten al
        h4 = panel.select_one("h4.panel-title")
        if not h4:
            continue

        toggle_heading = h4.select_one("div.fusion-toggle-heading")
        question_raw = toggle_heading.get_text(" ", strip=True) if toggle_heading else h4.get_text(" ", strip=True)
        question = clean_text(question_raw)

        if not question:
            continue

        # Cevap: div.panel-body.toggle-content içindeki tüm metin
        body = panel.select_one("div.panel-body.toggle-content")
        if not body:
            body = panel.select_one("div.panel-body")
        if not body:
            continue

        answer = clean_text(body.get_text("\n", strip=True))

        if len(answer) < 10:
            continue

        entries.append(FaqEntry(
            id=f"inciroglu_faq_isg_{idx:03d}",
            source="inciroglu",
            source_type="faq",
            source_url=url,
            question_no=idx,
            language="tr",
            question=question,
            text=answer,
            label="ISG",
            label_confidence="silver",
            content_type="faq_answer",
            domain="isg_public_sector",
            is_hard_negative=False,
            needs_human_review=False,
            scraped_at=now_utc_iso(),
            metadata={
                "question": question,
                "text_sha256": text_hash(answer),
                "question_sha256": text_hash(question),
            },
        ))

    return entries


def write_jsonl(entries: list[FaqEntry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")


def write_csv(entries: list[FaqEntry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id", "source", "source_type", "source_url", "question_no",
        "language", "question", "text", "label", "label_confidence",
        "content_type", "domain", "is_hard_negative", "needs_human_review",
        "scraped_at", "metadata",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entry in entries:
            row = asdict(entry)
            row["metadata"] = json.dumps(row["metadata"], ensure_ascii=False)
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="incirogludanismanlik.com ISG SSS sayfasini JSONL/CSV olarak ceker."
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output-jsonl", default="data/inciroglu_faq_posts.jsonl")
    parser.add_argument("--output-csv", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Sayfa cekiliyor: {args.url}")
    html = fetch_html(args.url)

    print("Soru-cevaplar ayristiriliyor...")
    entries = extract_faq_entries(html, args.url)
    print(f"Bulunan soru-cevap: {len(entries)}")

    if not entries:
        print("Hic kayit bulunamadi. HTML yapisi degismis olabilir.")
        return

    out_jsonl = Path(args.output_jsonl)
    write_jsonl(entries, out_jsonl)
    print(f"JSONL: {out_jsonl}")

    if args.output_csv:
        write_csv(entries, Path(args.output_csv))
        print(f"CSV: {args.output_csv}")

    print(f"Tamamlandi. Toplam kayit: {len(entries)}")


if __name__ == "__main__":
    main()
