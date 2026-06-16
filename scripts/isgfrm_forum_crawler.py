#!/usr/bin/env python3
"""
isgfrm_forum_crawler.py

isgfrm.com forum kategorilerindeki tüm thread'leri bulur ve
her thread'deki mesajları JSONL formatında kaydeder.

Örnek:
    python scripts/isgfrm_forum_crawler.py \
      --forums \
        "https://isgfrm.com/forums/is-sagligi-ve-guevenligi-hakkinda.51/" \
        "https://isgfrm.com/forums/is-kazalari-hakkinda.46/" \
      --output-jsonl data/isgfrm_posts.jsonl

Test (ilk 3 thread):
    python scripts/isgfrm_forum_crawler.py \
      --forums "https://isgfrm.com/forums/is-sagligi-ve-guevenligi-hakkinda.51/" \
      --output-jsonl data/isgfrm_posts.jsonl \
      --max-threads 3
"""

import argparse
import asyncio
import sys
import re
from pathlib import Path
from urllib.parse import urlparse

# Parsing fonksiyonlarını mevcut scraper'dan al
sys.path.insert(0, str(Path(__file__).parent))
from isgfrm_thread_scraper import (
    DEFAULT_USER_AGENT,
    append_jsonl,
    build_page_url,
    canonical_thread_base_url,
    detect_last_page,
    extract_posts_from_html,
    extract_thread_id,
    text_hash,
)

from bs4 import BeautifulSoup
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright
import random


def detect_forum_last_page(html: str) -> int:
    soup = BeautifulSoup(html, "lxml")
    candidates = []

    for inp in soup.select("input.js-pageJumpPage"):
        max_val = inp.get("max")
        if max_val and str(max_val).isdigit():
            candidates.append(int(max_val))

    for a in soup.select(".pageNav-page a"):
        txt = a.get_text(strip=True)
        if txt.isdigit():
            candidates.append(int(txt))

    simple = soup.select_one(".pageNavSimple-el--current")
    if simple:
        match = re.search(r"\bof\s+(\d+)\b", simple.get_text(), re.IGNORECASE)
        if match:
            candidates.append(int(match.group(1)))

    return max(candidates) if candidates else 1


def extract_thread_urls_from_html(html: str, base_origin: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    urls = []

    for item in soup.select("div.structItem--thread"):
        title_div = item.select_one("div.structItem-title")
        if not title_div:
            continue
        for a in title_div.select('a[href*="/threads/"]'):
            href = a.get("href", "")
            if href.startswith("/"):
                href = base_origin + href
            if "/threads/" in href:
                urls.append(href)
                break

    return urls


async def fetch_html(page, url: str, wait_selector: str = "div.structItem--thread", timeout_ms: int = 30_000) -> str:
    await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
    try:
        await page.wait_for_selector(wait_selector, timeout=15_000)
    except PlaywrightTimeoutError:
        pass
    await page.wait_for_timeout(800)
    return await page.content()


async def collect_thread_urls(page, forum_url: str) -> list[str]:
    parsed = urlparse(forum_url)
    base_origin = f"{parsed.scheme}://{parsed.netloc}"
    base_url = forum_url.rstrip("/") + "/"

    print(f"\nForum taranıyor: {forum_url}")
    html = await fetch_html(page, base_url)

    last_page = detect_forum_last_page(html)
    print(f"  Toplam forum sayfasi: {last_page}")

    all_urls = extract_thread_urls_from_html(html, base_origin)
    print(f"  Sayfa 1: {len(all_urls)} thread")

    for page_num in range(2, last_page + 1):
        page_url = base_url.rstrip("/") + f"/page-{page_num}"
        html = await fetch_html(page, page_url)
        urls = extract_thread_urls_from_html(html, base_origin)
        all_urls.extend(urls)
        print(f"  Sayfa {page_num}: {len(urls)} thread (toplam: {len(all_urls)})")
        await asyncio.sleep(random.uniform(1.0, 2.0))

    # Deduplicate
    seen, unique = set(), []
    for url in all_urls:
        key = canonical_thread_base_url(url)
        if key not in seen:
            seen.add(key)
            unique.append(key)

    print(f"  Tekil thread: {len(unique)}")
    return unique


async def scrape_all_threads(
    thread_urls: list[str],
    output_jsonl: Path,
    page,
    delay_min: float,
    delay_max: float,
    min_chars: int,
    retries: int,
) -> int:
    seen_hashes: set[str] = set()
    total_posts = 0

    for i, thread_url in enumerate(thread_urls, start=1):
        print(f"\n[{i}/{len(thread_urls)}] {thread_url}")
        thread_id = extract_thread_id(thread_url)

        try:
            first_url = build_page_url(thread_url, 1)
            html = None
            for attempt in range(retries + 1):
                try:
                    await page.goto(first_url, wait_until="domcontentloaded", timeout=30_000)
                    await page.wait_for_selector("article.message--post", timeout=20_000)
                    await page.wait_for_timeout(800)
                    html = await page.content()
                    break
                except Exception as exc:
                    print(f"  Hata deneme {attempt + 1}: {exc}")
                    if attempt < retries:
                        await asyncio.sleep(2 * (attempt + 1))

            if not html:
                print("  Atlandı.")
                continue

            last_page = detect_last_page(html, fallback=1)

            for page_num in range(1, last_page + 1):
                if page_num > 1:
                    page_url = build_page_url(thread_url, page_num)
                    for attempt in range(retries + 1):
                        try:
                            await page.goto(page_url, wait_until="domcontentloaded", timeout=30_000)
                            await page.wait_for_selector("article.message--post", timeout=20_000)
                            await page.wait_for_timeout(800)
                            html = await page.content()
                            break
                        except Exception as exc:
                            print(f"  Sayfa {page_num} hata {attempt + 1}: {exc}")
                            if attempt < retries:
                                await asyncio.sleep(2 * (attempt + 1))

                posts = extract_posts_from_html(
                    html=html,
                    page_url=build_page_url(thread_url, page_num),
                    page_num=page_num,
                    thread_id=thread_id,
                    min_chars=min_chars,
                )

                new_posts = []
                for post in posts:
                    h = post.metadata["text_sha256"]
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        new_posts.append(post)

                append_jsonl(new_posts, output_jsonl)
                total_posts += len(new_posts)

                if page_num < last_page:
                    await asyncio.sleep(random.uniform(delay_min, delay_max))

            print(f"  Toplam mesaj su ana kadar: {total_posts}")

        except Exception as exc:
            print(f"  Thread hatasi: {exc}")
            continue

        if i < len(thread_urls):
            await asyncio.sleep(random.uniform(delay_min, delay_max))

    return total_posts


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="isgfrm.com forum kategorilerindeki tum thread'leri ceker."
    )
    parser.add_argument("--forums", nargs="+", required=True, help="Forum kategori URL'leri")
    parser.add_argument("--output-jsonl", default="data/isgfrm_posts.jsonl")
    parser.add_argument("--delay-min", type=float, default=2.0)
    parser.add_argument("--delay-max", type=float, default=5.0)
    parser.add_argument("--min-chars", type=int, default=30)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--headed", action="store_true")
    parser.add_argument(
        "--max-threads",
        type=int,
        default=None,
        help="Test icin maksimum thread sayisi",
    )

    args = parser.parse_args()
    if args.headed:
        args.headless = False

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("", encoding="utf-8")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=args.headless)
        context = await browser.new_context(
            viewport={"width": 1366, "height": 900},
            user_agent=DEFAULT_USER_AGENT,
            locale="tr-TR",
        )
        page = await context.new_page()

        # Tüm forum kategorilerinden thread URL'lerini topla
        all_thread_urls: list[str] = []
        for forum_url in args.forums:
            urls = await collect_thread_urls(page, forum_url)
            all_thread_urls.extend(urls)

        # Cross-forum deduplicate
        seen, unique_urls = set(), []
        for url in all_thread_urls:
            if url not in seen:
                seen.add(url)
                unique_urls.append(url)

        if args.max_threads:
            unique_urls = unique_urls[: args.max_threads]

        print(f"\nCekilecek thread sayisi: {len(unique_urls)}")

        total = await scrape_all_threads(
            thread_urls=unique_urls,
            output_jsonl=output_path,
            page=page,
            delay_min=args.delay_min,
            delay_max=args.delay_max,
            min_chars=args.min_chars,
            retries=args.retries,
        )

        await context.close()
        await browser.close()

    print(f"\nTamamlandi. Toplam mesaj: {total}")
    print(f"JSONL: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
