#!/usr/bin/env python3
"""
isgfrm_thread_scraper.py

XenForo tabanlı isgfrm.com forum thread'lerinden mesaj metinlerini çeker.
Bu sürüm Lexpera'ya özel "ShowEntireDocumentButton / madde" mantığını kaldırır
ve her sayfadaki:

    article.message.message--post
        div.bbWrapper

içeriğini ayrı bir veri kaydı olarak JSONL/CSV formatında kaydeder.

Örnek:
    python isgfrm_thread_scraper.py \
      "https://isgfrm.com/threads/kamuda-calisan-is-guevenligi-uzmanlari.3245/#google_vignette" \
      --output-jsonl data/isgfrm_3245_posts.jsonl \
      --output-csv data/isgfrm_3245_posts.csv \
      --delay-min 2 \
      --delay-max 5 \
      --headless

Kurulum:
    pip install playwright beautifulsoup4 lxml pandas
    playwright install chromium
"""

import argparse
import asyncio
import csv
import hashlib
import json
import random
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup, Tag
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright


DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)


@dataclass
class ForumPost:
    id: str
    source: str
    source_type: str
    source_url: str
    thread_id: str
    page: int
    post_id: str
    post_no: Optional[str]
    language: str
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


def normalize_start_url(url: str) -> str:
    """
    #google_vignette gibi fragment'leri ve query parametrelerini temizler.
    """
    parsed = urlparse(url.strip())
    parsed = parsed._replace(query="", fragment="")
    return urlunparse(parsed)


def extract_thread_id(url: str) -> str:
    """
    /threads/kamuda-calisan-is-guevenligi-uzmanlari.3245/
    veya
    /threads/kamuda-calisan-is-guevenligi-uzmanlari.3245/page-117
    içinden 3245 değerini çıkarır.
    """
    parsed = urlparse(url)
    match = re.search(r"\.(\d+)(?:/|$)", parsed.path)
    if not match:
        raise ValueError(f"Thread id çıkarılamadı: {url}")
    return match.group(1)


def canonical_thread_base_url(url: str) -> str:
    """
    Başlangıç URL'sini thread'in ilk sayfasının canonical URL'sine çevirir.

    Input:
      https://isgfrm.com/threads/...3245/#google_vignette
      https://isgfrm.com/threads/...3245/page-117

    Output:
      https://isgfrm.com/threads/...3245/
    """
    url = normalize_start_url(url)
    parsed = urlparse(url)
    path = parsed.path

    path = re.sub(r"/page-\d+/?$", "/", path)

    if not path.endswith("/"):
        path += "/"

    parsed = parsed._replace(path=path, query="", fragment="")
    return urlunparse(parsed)


def build_page_url(base_url: str, page_num: int) -> str:
    """
    XenForo'da ilk sayfa canonical thread URL'sidir.
    2. sayfa ve sonrası /page-N formatındadır.
    """
    base_url = canonical_thread_base_url(base_url)

    if page_num <= 1:
        return base_url

    return base_url.rstrip("/") + f"/page-{page_num}"


def text_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def clean_extracted_text(text: str) -> str:
    """
    Forum metninden fazla boşluk, reklam/quote kalıntısı ve gereksiz satırları temizler.
    """
    text = text.replace("\xa0", " ")
    text = text.replace("\r", "\n")

    # Bazı XenForo / forum kalıntıları
    noise_patterns = [
        r"^Genişletmek için tıkla\.?$",
        r"^Alıntı:?$",
        r"^Tepkiler:?$",
        r"^Cevapla$",
        r"^Rapor et$",
        r"^Düzenle$",
        r"^Paylaş$",
        r"^Like$",
        r"^Advertisement$",
    ]

    lines = []
    for raw_line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            continue

        if any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in noise_patterns):
            continue

        lines.append(line)

    # Çoklu boş satırları azalt
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    return cleaned


def remove_unwanted_nodes(node: Tag) -> None:
    """
    Mesaj içeriğinin içinde yer alan reklam, script, alıntı ve gereksiz node'ları siler.
    """
    selectors_to_remove = [
        "script",
        "style",
        "noscript",
        "iframe",
        "ins",
        "svg",
        ".samCodeUnit",          # reklam blokları
        ".samItem",
        ".adsbygoogle",
        ".js-selectToQuoteEnd",
        ".bbCodeBlock",          # XenForo alıntı blokları
        ".bbCodeBlock-title",
        ".bbCodeBlock-content",
        "blockquote",
        ".messageNotice",
        ".reactionsBar",
    ]

    for selector in selectors_to_remove:
        for el in node.select(selector):
            el.decompose()


def extract_post_no(article: Tag) -> Optional[str]:
    """
    Sağ üstteki #1, #2 gibi post sırasını alır.
    """
    for a in article.select("ul.message-attribution-opposite a"):
        txt = a.get_text(" ", strip=True)
        if re.fullmatch(r"#\d+", txt):
            return txt.lstrip("#")
    return None


def extract_datetime(article: Tag) -> Optional[str]:
    time_el = article.select_one("time.u-dt")
    if not time_el:
        return None
    return time_el.get("datetime") or time_el.get_text(" ", strip=True)


def extract_posts_from_html(
    html: str,
    page_url: str,
    page_num: int,
    thread_id: str,
    min_chars: int = 30,
    default_label: str = "ISG",
    label_confidence: str = "silver",
    source: str = "isgfrm",
    language: str = "tr",
    include_author_hash: bool = False,
) -> list[ForumPost]:
    soup = BeautifulSoup(html, "lxml")

    posts: list[ForumPost] = []
    articles = soup.select("article.message.message--post.js-post")

    for index, article in enumerate(articles, start=1):
        post_content = article.get("data-content") or ""
        post_id_match = re.search(r"post-(\d+)", post_content)
        post_id = post_id_match.group(1) if post_id_match else ""

        if not post_id:
            anchor = article.select_one("span.u-anchorTarget[id^='post-']")
            if anchor:
                post_id = anchor.get("id", "").replace("post-", "")

        if not post_id:
            article_id = article.get("id", "")
            match = re.search(r"post-(\d+)", article_id)
            post_id = match.group(1) if match else f"p{page_num}_{index}"

        bb = article.select_one("article.message-body div.bbWrapper")
        if bb is None:
            bb = article.select_one("div.bbWrapper")

        if bb is None:
            continue

        # Orijinal node'u bozmamak için kopyayı BeautifulSoup ile tekrar parse et
        bb_copy = BeautifulSoup(str(bb), "lxml")
        wrapper = bb_copy.select_one("div.bbWrapper") or bb_copy
        remove_unwanted_nodes(wrapper)

        raw_text = wrapper.get_text("\n", strip=True)
        clean_text = clean_extracted_text(raw_text)

        if len(clean_text) < min_chars:
            continue

        post_no = extract_post_no(article)
        published_at = extract_datetime(article)

        metadata = {
            "published_at": published_at,
            "post_no": post_no,
            "original_post_ref": f"post-{post_id}",
            "text_sha256": text_hash(clean_text),
            "contains_author_removed": True,
        }

        if include_author_hash:
            author = article.get("data-author") or ""
            if author:
                metadata["author_hash"] = text_hash(author)

        record_id = f"isgfrm_{thread_id}_p{page_num:03d}_post{post_id}"

        posts.append(
            ForumPost(
                id=record_id,
                source=source,
                source_type="forum_thread",
                source_url=page_url,
                thread_id=thread_id,
                page=page_num,
                post_id=post_id,
                post_no=post_no,
                language=language,
                text=clean_text,
                label=default_label,
                label_confidence=label_confidence,
                content_type="forum_comment",
                domain="isg_public_sector",
                is_hard_negative=False,
                needs_human_review=False,
                scraped_at=now_utc_iso(),
                metadata=metadata,
            )
        )

    return posts


def detect_last_page(html: str, fallback: int = 1) -> int:
    """
    İlk sayfadaki XenForo pagination alanından son sayfa numarasını çıkarır.
    Örnek HTML'de input max="117" ve "1 of 117" yapısı var.
    """
    soup = BeautifulSoup(html, "lxml")

    candidates: list[int] = []

    # Page jump input max="117"
    for inp in soup.select("input.js-pageJumpPage"):
        max_val = inp.get("max")
        if max_val and str(max_val).isdigit():
            candidates.append(int(max_val))

    # pageNav üzerindeki numerik linkler
    for a in soup.select(".pageNav-page a"):
        txt = a.get_text(" ", strip=True)
        if txt.isdigit():
            candidates.append(int(txt))

    # "1 of 117"
    simple_current = soup.select_one(".pageNavSimple-el--current")
    if simple_current:
        txt = simple_current.get_text(" ", strip=True)
        match = re.search(r"\bof\s+(\d+)\b", txt, flags=re.IGNORECASE)
        if match:
            candidates.append(int(match.group(1)))

    return max(candidates) if candidates else fallback


async def fetch_page_html(
    page,
    url: str,
    wait_selector: str = "article.message--post",
    timeout_ms: int = 30_000,
    settle_ms: int = 800,
) -> str:
    await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)

    try:
        await page.wait_for_selector(wait_selector, timeout=timeout_ms)
    except PlaywrightTimeoutError:
        # Bazı sayfalarda geç yüklenme olabilir; yine de HTML'i almaya çalış.
        print(f"  Uyarı: selector zaman aşımı: {wait_selector}")

    # Reklam/JS eklemeleri için kısa bekleme; çok uzun tutmaya gerek yok.
    await page.wait_for_timeout(settle_ms)

    return await page.content()


async def scrape_thread(
    start_url: str,
    output_jsonl: str,
    output_csv: Optional[str] = None,
    start_page: int = 1,
    max_pages: Optional[int] = None,
    delay_min: float = 2.0,
    delay_max: float = 5.0,
    min_chars: int = 30,
    headless: bool = True,
    save_html_dir: Optional[str] = None,
    default_label: str = "ISG",
    label_confidence: str = "silver",
    include_author_hash: bool = False,
    retries: int = 2,
) -> list[ForumPost]:
    base_url = canonical_thread_base_url(start_url)
    thread_id = extract_thread_id(base_url)

    output_jsonl_path = Path(output_jsonl)
    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    html_dir = Path(save_html_dir) if save_html_dir else None
    if html_dir:
        html_dir.mkdir(parents=True, exist_ok=True)

    all_posts: list[ForumPost] = []
    seen_hashes: set[str] = set()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)

        context = await browser.new_context(
            viewport={"width": 1366, "height": 900},
            user_agent=DEFAULT_USER_AGENT,
            locale="tr-TR",
        )

        page = await context.new_page()

        # İlk sayfadan son sayfa sayısını tespit et
        first_page_url = build_page_url(base_url, start_page)
        print(f"İlk sayfa açılıyor: {first_page_url}")

        first_html = await fetch_page_html(page, first_page_url)
        detected_last_page = detect_last_page(first_html, fallback=start_page)

        if max_pages is not None:
            last_page = min(detected_last_page, start_page + max_pages - 1)
        else:
            last_page = detected_last_page

        print(f"Tespit edilen son sayfa: {detected_last_page}")
        print(f"Scrape aralığı: {start_page} - {last_page}")

        for page_num in range(start_page, last_page + 1):
            page_url = build_page_url(base_url, page_num)

            print(f"\n[{page_num}/{last_page}] Sayfa çekiliyor: {page_url}")

            html = None
            for attempt in range(retries + 1):
                try:
                    if page_num == start_page and attempt == 0:
                        html = first_html
                    else:
                        html = await fetch_page_html(page, page_url)
                    break
                except Exception as exc:
                    print(f"  Hata deneme {attempt + 1}/{retries + 1}: {exc}")
                    if attempt >= retries:
                        print("  Sayfa atlandı.")
                    else:
                        await asyncio.sleep(2 + attempt * 2)

            if not html:
                continue

            if html_dir:
                html_path = html_dir / f"isgfrm_thread_{thread_id}_page_{page_num:03d}.html"
                html_path.write_text(html, encoding="utf-8")

            posts = extract_posts_from_html(
                html=html,
                page_url=page_url,
                page_num=page_num,
                thread_id=thread_id,
                min_chars=min_chars,
                default_label=default_label,
                label_confidence=label_confidence,
                include_author_hash=include_author_hash,
            )

            unique_posts = []
            for post in posts:
                h = post.metadata["text_sha256"]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                unique_posts.append(post)

            print(f"  Bulunan mesaj: {len(posts)} | Yeni/tekil mesaj: {len(unique_posts)}")
            all_posts.extend(unique_posts)

            # Her sayfadan sonra incremental kayıt: uzun scrape yarıda kalırsa veri kaybolmaz.
            append_jsonl(unique_posts, output_jsonl_path)

            if output_csv:
                write_csv(all_posts, output_csv)

            if page_num < last_page:
                delay = random.uniform(delay_min, delay_max)
                print(f"  Bekleniyor: {delay:.1f} sn")
                await asyncio.sleep(delay)

        await context.close()
        await browser.close()

    print(f"\n✅ Tamamlandı. Toplam tekil mesaj: {len(all_posts)}")
    print(f"JSONL: {output_jsonl_path}")

    if output_csv:
        print(f"CSV: {output_csv}")

    return all_posts


def append_jsonl(posts: Iterable[ForumPost], path: Path) -> None:
    if not posts:
        return

    with path.open("a", encoding="utf-8") as f:
        for post in posts:
            f.write(json.dumps(asdict(post), ensure_ascii=False) + "\n")


def write_csv(posts: list[ForumPost], path: str) -> None:
    if not posts:
        return

    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "id",
        "source",
        "source_type",
        "source_url",
        "thread_id",
        "page",
        "post_id",
        "post_no",
        "language",
        "text",
        "label",
        "label_confidence",
        "content_type",
        "domain",
        "is_hard_negative",
        "needs_human_review",
        "scraped_at",
        "metadata",
    ]

    with path_obj.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for post in posts:
            row = asdict(post)
            row["metadata"] = json.dumps(row["metadata"], ensure_ascii=False)
            writer.writerow(row)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="isgfrm.com XenForo thread mesajlarını JSONL/CSV olarak çeker."
    )

    parser.add_argument("url", help="Thread URL'si")
    parser.add_argument(
        "--output-jsonl",
        default="data/isgfrm_posts.jsonl",
        help="Çıktı JSONL dosyası",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Opsiyonel CSV çıktı dosyası",
    )
    parser.add_argument(
        "--start-page",
        type=int,
        default=1,
        help="Başlanacak sayfa numarası",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="En fazla kaç sayfa çekilecek. Verilmezse son sayfaya kadar gider.",
    )
    parser.add_argument(
        "--delay-min",
        type=float,
        default=2.0,
        help="Sayfalar arası minimum bekleme saniyesi",
    )
    parser.add_argument(
        "--delay-max",
        type=float,
        default=5.0,
        help="Sayfalar arası maksimum bekleme saniyesi",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=30,
        help="Bu karakter sayısından kısa mesajlar atılır.",
    )
    parser.add_argument(
        "--save-html-dir",
        default=None,
        help="Verilirse her sayfanın HTML'i bu klasöre kaydedilir.",
    )
    parser.add_argument(
        "--label",
        default="ISG",
        choices=["ISG", "NON_ISG"],
        help="Bu kaynaktan çıkan mesajlara atanacak varsayılan etiket.",
    )
    parser.add_argument(
        "--label-confidence",
        default="silver",
        choices=["gold", "silver", "weak"],
        help="Etiket güven seviyesi.",
    )
    parser.add_argument(
        "--include-author-hash",
        action="store_true",
        help="Kullanıcı adını düz metin değil hash olarak metadata'ya ekler.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Tarayıcıyı headless modda açar.",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Tarayıcıyı görünür modda açar. Debug için kullanılır.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Sayfa hatasında tekrar deneme sayısı.",
    )

    args = parser.parse_args(argv)

    if args.delay_min < 0 or args.delay_max < 0:
        parser.error("delay değerleri negatif olamaz.")

    if args.delay_max < args.delay_min:
        parser.error("--delay-max, --delay-min değerinden küçük olamaz.")

    if args.headed:
        args.headless = False
    else:
        # Varsayılan olarak headless çalışsın.
        args.headless = True

    return args


async def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)

    # Aynı dosyaya tekrar çalıştırıldığında eski kayıtlarla karışmaması için dosyayı sıfırla.
    output_jsonl_path = Path(args.output_jsonl)
    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl_path.write_text("", encoding="utf-8")

    await scrape_thread(
        start_url=args.url,
        output_jsonl=args.output_jsonl,
        output_csv=args.output_csv,
        start_page=args.start_page,
        max_pages=args.max_pages,
        delay_min=args.delay_min,
        delay_max=args.delay_max,
        min_chars=args.min_chars,
        headless=args.headless,
        save_html_dir=args.save_html_dir,
        default_label=args.label,
        label_confidence=args.label_confidence,
        include_author_hash=args.include_author_hash,
        retries=args.retries,
    )


if __name__ == "__main__":
    asyncio.run(main())
