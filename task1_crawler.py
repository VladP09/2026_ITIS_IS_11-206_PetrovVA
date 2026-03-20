#!/usr/bin/env python3
"""
Задание №1: Веб-краулер для скачивания русскоязычных страниц.
Использование: python task1_crawler.py <url1> [url2] ...
Пример: python task1_crawler.py https://ru.wikipedia.org/wiki/Python
"""

import os
import sys
import re
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from collections import deque

MIN_WORDS = 1000
MAX_PAGES = 100
DELAY = 0.3  # вежливая задержка между запросами

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (compatible; InfoSearchBot/1.0; educational project)'
}


def extract_text(html: str) -> str:
    """Извлекает чистый текст из HTML без тегов."""
    soup = BeautifulSoup(html, 'html.parser')
    for tag in soup(['script', 'style', 'nav', 'header', 'footer', 'aside', 'meta']):
        tag.decompose()
    text = soup.get_text(separator=' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def count_words(text: str) -> int:
    return len(re.findall(r'\b[а-яёА-ЯЁa-zA-Z]{2,}\b', text))


def is_russian(text: str, threshold: float = 0.4) -> bool:
    """Проверяет, что текст преимущественно русскоязычный."""
    ru = len(re.findall(r'[а-яёА-ЯЁ]', text))
    total = len(re.findall(r'[а-яёА-ЯЁa-zA-Z]', text))
    return total > 0 and (ru / total) >= threshold


def get_links(html: str, base_url: str) -> list[str]:
    """Извлекает все ссылки с той же страницы (same domain)."""
    soup = BeautifulSoup(html, 'html.parser')
    base_domain = urlparse(base_url).netloc
    links = []
    for a in soup.find_all('a', href=True):
        full_url = urljoin(base_url, a['href']).split('#')[0]
        parsed = urlparse(full_url)
        if parsed.scheme in ('http', 'https') and parsed.netloc == base_domain:
            links.append(full_url)
    return links


def crawl(start_urls: list[str], output_dir: str = 'pages') -> list[tuple[int, str]]:
    """
    Краулит страницы начиная с start_urls.
    Возвращает список (doc_id, url).
    """
    os.makedirs(output_dir, exist_ok=True)

    visited: set[str] = set()
    queue: deque[str] = deque(start_urls)
    index: list[tuple[int, str]] = []
    doc_id = 1

    while queue and doc_id <= MAX_PAGES:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)

        print(f"[{doc_id}/{MAX_PAGES}] Скачиваю: {url}")

        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.encoding = resp.apparent_encoding or 'utf-8'

            if resp.status_code != 200:
                print(f"  Пропуск: статус {resp.status_code}")
                continue
            if 'text/html' not in resp.headers.get('content-type', ''):
                continue

            html = resp.text
            text = extract_text(html)
            words = count_words(text)

            # Добавляем ссылки с любой страницы для обхода
            for link in get_links(html, url):
                if link not in visited:
                    queue.append(link)

            if words < MIN_WORDS:
                print(f"  Пропуск: мало слов ({words} < {MIN_WORDS})")
                continue
            if not is_russian(text):
                print(f"  Пропуск: не русский язык")
                continue

            filename = os.path.join(output_dir, f'doc_{doc_id:04d}.txt')
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(text)

            index.append((doc_id, url))
            print(f"  Сохранено: {words} слов -> {filename}")
            doc_id += 1

            time.sleep(DELAY)

        except Exception as e:
            print(f"  Ошибка: {e}")

    # Сохраняем индекс
    with open('index.txt', 'w', encoding='utf-8') as f:
        for did, link in index:
            f.write(f"{did}\t{link}\n")

    print(f"\nГотово! Скачано {len(index)} страниц. Индекс -> index.txt")
    return index


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Использование: python task1_crawler.py <url1> [url2] ...")
        print("Пример: python task1_crawler.py https://ru.wikipedia.org/wiki/Python")
        sys.exit(1)

    crawl(sys.argv[1:])
