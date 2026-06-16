#!/usr/bin/env python3
"""
csgb_faq_scraper.py

csgb.gov.tr İş Sağlığı ve Güvenliği Genel Müdürlüğü SSS sayfasından
soru-cevap çiftlerini çeker ve JSONL/CSV formatında kaydeder.

Örnek:
    python scripts/csgb_faq_scraper.py
    python scripts/csgb_faq_scraper.py --output-csv data/csgb_faq_posts.csv
    python scripts/csgb_faq_scraper.py --url https://www.csgb.gov.tr/sikca-sorulan-sorular/...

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
from bs4 import BeautifulSoup

DEFAULT_URL = "https://www.csgb.gov.tr/sikca-sorulan-sorular/is-sagligi-ve-guvenligi-genel-mudurlugu/"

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
    raise RuntimeError(f"Sayfa çekilemedi: {url}")


def extract_faq_entries(html: str, url: str) -> list[FaqEntry]:
    soup = BeautifulSoup(html, "lxml")
    entries = []

    accordions = soup.select("div.accordion-group div.accordion.mb-1")

    for idx, accordion in enumerate(accordions, start=1):
        h5 = accordion.select_one("div.accordion-control h5")
        if not h5:
            continue
        question = clean_text(h5.get_text(" ", strip=True))

        q_match = re.match(r"Soru\s+(\d+)\s*:", question, re.IGNORECASE)
        question_no = int(q_match.group(1)) if q_match else idx

        content_div = accordion.select_one("div.accordion-content")
        if not content_div:
            continue
        answer = clean_text(content_div.get_text("\n", strip=True))

        if len(answer) < 10:
            continue

        entries.append(FaqEntry(
            id=f"csgb_faq_isg_{question_no:03d}",
            source="csgb",
            source_type="faq",
            source_url=url,
            question_no=question_no,
            language="tr",
            question=question,
            text=answer,
            label="ISG",
            label_confidence="gold",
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
        description="csgb.gov.tr İSG SSS sayfasını JSONL/CSV olarak çeker."
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="Kaynak URL")
    parser.add_argument(
        "--output-jsonl",
        default="data/csgb_faq_posts.jsonl",
        help="Çıktı JSONL dosyası",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Opsiyonel CSV çıktı dosyası",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Sayfa çekiliyor: {args.url}")
    html = fetch_html(args.url)

    print("Soru-cevaplar ayrıştırılıyor...")
    entries = extract_faq_entries(html, args.url)
    print(f"Bulunan soru-cevap: {len(entries)}")

    if not entries:
        print("Hiç kayıt bulunamadı. HTML yapısı değişmiş olabilir.")
        return

    out_jsonl = Path(args.output_jsonl)
    write_jsonl(entries, out_jsonl)
    print(f"JSONL: {out_jsonl}")

    if args.output_csv:
        out_csv = Path(args.output_csv)
        write_csv(entries, out_csv)
        print(f"CSV: {out_csv}")

    print(f"\nTamamlandi. Toplam kayit: {len(entries)}")


if __name__ == "__main__":
    main()
