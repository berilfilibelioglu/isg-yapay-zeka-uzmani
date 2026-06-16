#!/usr/bin/env python3
"""
temaakademi_faq_scraper.py

temaakademi.com.tr ISG sıkça sorulan sorular blog sayfasından
soru-cevap çiftlerini çeker ve JSONL/CSV formatında kaydeder.

Örnek:
    python scripts/temaakademi_faq_scraper.py
    python scripts/temaakademi_faq_scraper.py --output-csv data/temaakademi_faq_posts.csv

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
from typing import Optional

import requests
from bs4 import BeautifulSoup, Tag

DEFAULT_URL = "https://www.temaakademi.com.tr/blog/is-sagligi-ve-guvenligi-sikca-sorulan-sorular/"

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

    # Ana blog icerik bolumu
    container = soup.select_one("div.col-xs-12.col-sm-12.blog")
    if not container:
        container = soup.select_one("div.blog")
    if not container:
        print("  Uyari: blog container bulunamadi, body uzerinden devam ediliyor.")
        container = soup.select_one("body")

    # h3 basliklarini ve ardindan gelen p taglarini topla
    # Yapi: h3 (soru) → p, p, p... (cevap paragrafları) → h3 (sonraki soru) → ...
    children = [el for el in container.children if isinstance(el, Tag)]

    question_no = 0
    current_question: Optional[str] = None
    current_paragraphs: list[str] = []

    def flush(q: str, paras: list[str], q_no: int) -> Optional[FaqEntry]:
        answer = clean_text("\n".join(p for p in paras if p.strip()))
        if len(answer) < 10:
            return None
        return FaqEntry(
            id=f"temaakademi_faq_isg_{q_no:03d}",
            source="temaakademi",
            source_type="faq",
            source_url=url,
            question_no=q_no,
            language="tr",
            question=q,
            text=answer,
            label="ISG",
            label_confidence="silver",
            content_type="faq_answer",
            domain="isg_public_sector",
            is_hard_negative=False,
            needs_human_review=False,
            scraped_at=now_utc_iso(),
            metadata={
                "question": q,
                "text_sha256": text_hash(answer),
                "question_sha256": text_hash(q),
            },
        )

    for el in children:
        if el.name == "h3":
            # Onceki soru-cevabi kaydet
            if current_question and current_paragraphs:
                entry = flush(current_question, current_paragraphs, question_no)
                if entry:
                    entries.append(entry)

            raw = clean_text(el.get_text(" ", strip=True))

            # Sadece numaralı soruları al: "1 –", "2 –", "1.", "2." vb.
            if re.match(r"^\d+\s*[–\-\.:]", raw):
                question_no += 1
                current_question = raw
                current_paragraphs = []
            else:
                # Numbered olmayan h3 (örn. bölüm başlığı) → sıfırla
                current_question = None
                current_paragraphs = []

        elif el.name in ("p", "ul", "ol") and current_question:
            text = clean_text(el.get_text("\n", strip=True))
            if text:
                current_paragraphs.append(text)

    # Son soruyu da kaydet
    if current_question and current_paragraphs:
        entry = flush(current_question, current_paragraphs, question_no)
        if entry:
            entries.append(entry)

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
        description="temaakademi.com.tr ISG SSS sayfasini JSONL/CSV olarak ceker."
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output-jsonl", default="data/temaakademi_faq_posts.jsonl")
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
