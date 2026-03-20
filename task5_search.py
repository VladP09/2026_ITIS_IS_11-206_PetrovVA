#!/usr/bin/env python3
"""
Задание №5: Векторный поиск на основе TF-IDF.
Читает tfidf.csv, idf.csv, index.txt.
Использование:
  python task5_search.py               # интерактивный поиск
  python task5_search.py "слово1 слово2"  # поиск по запросу
"""

import csv
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import pymorphy3 as pymorphy2

STOP_WORDS = {
    'и', 'в', 'во', 'не', 'что', 'он', 'на', 'я', 'с', 'со', 'как', 'а', 'то', 'все',
    'она', 'так', 'его', 'но', 'да', 'ты', 'к', 'у', 'же', 'вы', 'за', 'бы', 'по',
    'только', 'ее', 'мне', 'было', 'вот', 'от', 'меня', 'еще', 'нет', 'о', 'из',
    'ему', 'теперь', 'когда', 'даже', 'ну', 'вдруг', 'ли', 'если', 'уже', 'или',
    'ни', 'быть', 'был', 'него', 'до', 'вас', 'нибудь', 'опять', 'уж', 'вам',
    'ведь', 'там', 'потом', 'себя', 'ничего', 'ей', 'может', 'они', 'тут', 'где',
    'есть', 'надо', 'ней', 'для', 'мы', 'тебя', 'их', 'чем', 'была', 'сам', 'чтоб',
    'без', 'будто', 'чего', 'раз', 'тоже', 'себе', 'под', 'будет', 'ж', 'тогда',
    'кто', 'этот', 'того', 'потому', 'этого', 'какой', 'совсем', 'ним', 'здесь',
    'этом', 'один', 'почти', 'мой', 'тем', 'чтобы', 'нее', 'сейчас', 'были',
    'куда', 'зачем', 'всех', 'никогда', 'можно', 'при', 'наконец', 'два', 'об',
    'другой', 'хоть', 'после', 'над', 'больше', 'тот', 'через', 'эти', 'нас',
    'про', 'всего', 'них', 'какая', 'много', 'разве', 'три', 'эту', 'моя', 'впрочем',
    'хорошо', 'свою', 'этой', 'перед', 'иногда', 'лучше', 'чуть', 'том', 'нельзя',
    'такой', 'им', 'более', 'всегда', 'конечно', 'всю', 'между', 'это', 'который',
    'которые', 'также', 'однако', 'такие', 'такое', 'этим', 'со', 'об', 'бы',
    'же', 'ли', 'уж', 'вот', 'ну', 'вдруг', 'ведь', 'ни',
}


# ─── Загрузка данных ─────────────────────────────────────────────────────────

def load_tfidf(filename: str = 'tfidf.csv') -> dict[int, dict[str, float]]:
    """Загружает TF-IDF таблицу из CSV. Возвращает {doc_id: {term: value}}."""
    tfidf: dict[int, dict[str, float]] = {}
    with open(filename, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        doc_ids = [int(h.replace('doc_', '')) for h in header[1:]]
        for d in doc_ids:
            tfidf[d] = {}
        for row in reader:
            term = row[0]
            for i, val in enumerate(row[1:]):
                v = float(val)
                if v != 0.0:
                    tfidf[doc_ids[i]][term] = v
    return tfidf


def load_idf(filename: str = 'idf.csv') -> dict[str, float]:
    """Загружает IDF таблицу из CSV."""
    idf: dict[str, float] = {}
    with open(filename, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # пропустить заголовок
        for row in reader:
            if len(row) == 2:
                idf[row[0]] = float(row[1])
    return idf


def load_url_index(filename: str = 'index.txt') -> dict[int, str]:
    """Загружает URL-индекс из index.txt."""
    urls: dict[int, str] = {}
    if not os.path.exists(filename):
        return urls
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                urls[int(parts[0])] = parts[1]
    return urls


# ─── Предобработка запроса ───────────────────────────────────────────────────

def preprocess_query(query: str, morph: pymorphy2.MorphAnalyzer) -> list[str]:
    """Токенизация, лемматизация и удаление стоп-слов из поискового запроса."""
    tokens = re.findall(r'\b[а-яёА-ЯЁ]{2,}\b', query.lower())
    result = []
    for token in tokens:
        lemma = morph.parse(token)[0].normal_form
        if lemma not in STOP_WORDS and len(lemma) > 2:
            result.append(lemma)
    return result


# ─── Векторный поиск ─────────────────────────────────────────────────────────

def cosine_similarity(vec1: dict[str, float], vec2: dict[str, float]) -> float:
    """Косинусное сходство двух разреженных векторов (словарей)."""
    # Скалярное произведение только по общим термин(ам)
    dot = sum(vec1[t] * vec2[t] for t in vec1 if t in vec2)
    if dot == 0.0:
        return 0.0
    mag1 = math.sqrt(sum(v * v for v in vec1.values()))
    mag2 = math.sqrt(sum(v * v for v in vec2.values()))
    if mag1 == 0.0 or mag2 == 0.0:
        return 0.0
    return dot / (mag1 * mag2)


def build_query_vector(
    terms: list[str],
    idf: dict[str, float]
) -> dict[str, float]:
    """Строит TF-IDF вектор запроса."""
    total = len(terms)
    if total == 0:
        return {}
    tf = Counter(terms)
    return {
        term: (count / total) * idf.get(term, 0.0)
        for term, count in tf.items()
        if idf.get(term, 0.0) > 0.0  # игнорируем термины не из индекса
    }


def search(
    query_terms: list[str],
    tfidf: dict[int, dict[str, float]],
    idf: dict[str, float],
    top_k: int = 10
) -> list[tuple[int, float]]:
    """
    Векторный поиск.
    Возвращает список (doc_id, similarity), отсортированный по релевантности.
    """
    query_vec = build_query_vector(query_terms, idf)
    if not query_vec:
        return []

    results = []
    for doc_id, doc_vec in tfidf.items():
        sim = cosine_similarity(query_vec, doc_vec)
        if sim > 0.0:
            results.append((doc_id, sim))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


# ─── Демонстрация ─────────────────────────────────────────────────────────────

def demo_search(
    tfidf: dict[int, dict[str, float]],
    idf: dict[str, float],
    urls: dict[int, str]
) -> None:
    """Запускает 7 примеров из задания."""
    # Берём 3 термина со средним IDF — достаточно специфичных, но не уникальных
    # (отфильтровываем слова с IDF=0 или очень высоким IDF — встречаются в 2-10 документах)
    N = len(tfidf)
    mid_terms = [t for t, v in idf.items() if 0.5 < v < math.log(N / 2)]
    top_terms = sorted(mid_terms, key=lambda t: idf[t])[:3]
    if len(top_terms) < 3:
        top_terms = sorted(idf.keys(), key=lambda t: idf[t])[10:13]
    if len(top_terms) < 3:
        print("Недостаточно термин(ов) для демонстрации")
        return

    w1, w2, w3 = top_terms
    print(f"\nДемонстрация поиска (слова: '{w1}', '{w2}', '{w3}'):")
    print("-" * 60)

    queries = [
        [w1],
        [w2],
        [w3],
        [w1, w2],
        [w1, w3],
        [w2, w3],
        [w1, w2, w3],
    ]

    for terms in queries:
        label = ' '.join(terms)
        results = search(terms, tfidf, idf)
        print(f"\n  Запрос: {label}")
        if results:
            for rank, (doc_id, sim) in enumerate(results[:5], 1):
                url = urls.get(doc_id, f'doc_{doc_id:04d}')
                print(f"    {rank}. doc_{doc_id:04d}  sim={sim:.6f}  {url}")
        else:
            print("    Результатов нет")


# ─── Интерактивный режим ─────────────────────────────────────────────────────

def interactive(
    tfidf: dict[int, dict[str, float]],
    idf: dict[str, float],
    urls: dict[int, str]
) -> None:
    morph = pymorphy2.MorphAnalyzer()
    print(f"\nВекторный поиск. Загружено {len(tfidf)} документ(ов), {len(idf)} термин(ов)")
    print("Введите поисковый запрос или 'quit' для выхода.\n")

    while True:
        query = input("Запрос: ").strip()
        if query.lower() in ('quit', 'exit', 'q', ''):
            break

        terms = preprocess_query(query, morph)
        if not terms:
            print("Нет значимых слов в запросе после обработки.\n")
            continue

        print(f"Термины: {terms}")
        results = search(terms, tfidf, idf)

        if not results:
            print("Результатов нет.\n")
        else:
            print(f"\nТоп-{len(results)} результат(ов):")
            for rank, (doc_id, sim) in enumerate(results, 1):
                url = urls.get(doc_id, f'doc_{doc_id:04d}')
                print(f"  {rank:2}. doc_{doc_id:04d}  sim={sim:.6f}  {url}")
            print()


# ─── Точка входа ─────────────────────────────────────────────────────────────

def main() -> None:
    for fname in ('tfidf.csv', 'idf.csv'):
        if not os.path.exists(fname):
            print(f"Файл '{fname}' не найден. Запустите task4_tfidf.py")
            sys.exit(1)

    print("Загрузка индекса...")
    tfidf = load_tfidf()
    idf = load_idf()
    urls = load_url_index()
    print(f"Загружено: {len(tfidf)} документ(ов), {len(idf)} термин(ов)")

    args = sys.argv[1:]

    if '--demo' in args:
        demo_search(tfidf, idf, urls)
        return

    if args:
        # Поиск по аргументам командной строки (без лемматизации для простоты)
        morph = pymorphy2.MorphAnalyzer()
        query = ' '.join(args)
        terms = preprocess_query(query, morph)
        print(f"Запрос: {query}")
        print(f"Термины: {terms}")
        results = search(terms, tfidf, idf)
        if results:
            for rank, (doc_id, sim) in enumerate(results, 1):
                url = urls.get(doc_id, f'doc_{doc_id:04d}')
                print(f"  {rank}. doc_{doc_id:04d}  sim={sim:.6f}  {url}")
        else:
            print("Результатов нет.")
    else:
        interactive(tfidf, idf, urls)


if __name__ == '__main__':
    main()
