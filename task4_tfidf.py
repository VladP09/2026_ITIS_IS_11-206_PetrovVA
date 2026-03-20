#!/usr/bin/env python3
"""
Задание №4: Подсчёт TF, IDF, TF-IDF.
Читает processed/doc_XXXX.txt, сохраняет tf.csv, idf.csv, tfidf.csv.
Использование: python task4_tfidf.py
"""

import csv
import math
import os
from collections import Counter
from pathlib import Path


# ─── Загрузка документов ─────────────────────────────────────────────────────

def load_documents(processed_dir: str = 'processed') -> dict[int, list[str]]:
    """Загружает обработанные документы. Возвращает {doc_id: [tokens]}."""
    docs: dict[int, list[str]] = {}
    files = sorted(Path(processed_dir).glob('doc_*.txt'))
    if not files:
        print(f"Файлы не найдены в '{processed_dir}'. Запустите task2_tokenize.py")
        return {}
    for f in files:
        doc_id = int(f.stem.split('_')[1])
        docs[doc_id] = f.read_text(encoding='utf-8').split()
    return docs


# ─── Вычисление TF ────────────────────────────────────────────────────────────

def compute_tf(docs: dict[int, list[str]]) -> dict[int, dict[str, float]]:
    """
    TF(t, d) = количество_вхождений(t, d) / общее_число_токенов(d)
    Возвращает {doc_id: {term: tf_value}}.
    """
    tf: dict[int, dict[str, float]] = {}
    for doc_id, tokens in docs.items():
        total = len(tokens)
        if total == 0:
            tf[doc_id] = {}
            continue
        counts = Counter(tokens)
        tf[doc_id] = {term: cnt / total for term, cnt in counts.items()}
    return tf


# ─── Вычисление IDF ───────────────────────────────────────────────────────────

def compute_idf(docs: dict[int, list[str]]) -> dict[str, float]:
    """
    IDF(t) = log(N / df(t)), где df(t) — число документов, содержащих термин t.
    Возвращает {term: idf_value}.
    """
    N = len(docs)
    df: dict[str, int] = Counter()
    for tokens in docs.values():
        for term in set(tokens):
            df[term] += 1
    return {term: math.log(N / freq) for term, freq in df.items()}


# ─── Вычисление TF-IDF ───────────────────────────────────────────────────────

def compute_tfidf(
    tf: dict[int, dict[str, float]],
    idf: dict[str, float]
) -> dict[int, dict[str, float]]:
    """
    TF-IDF(t, d) = TF(t, d) * IDF(t)
    Возвращает {doc_id: {term: tfidf_value}}.
    """
    return {
        doc_id: {term: tf_val * idf.get(term, 0.0) for term, tf_val in tf_doc.items()}
        for doc_id, tf_doc in tf.items()
    }


# ─── Сохранение таблиц ───────────────────────────────────────────────────────

def save_tf(tf: dict[int, dict[str, float]], filename: str = 'tf.csv') -> None:
    """Сохраняет TF-таблицу: строки — термины, столбцы — документы."""
    all_docs = sorted(tf.keys())
    all_terms = sorted({t for doc in tf.values() for t in doc})

    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['term'] + [f'doc_{d:04d}' for d in all_docs])
        for term in all_terms:
            row = [term] + [f'{tf[d].get(term, 0):.6f}' for d in all_docs]
            writer.writerow(row)

    print(f"TF сохранён: {filename}  ({len(all_terms)} термин(ов) x {len(all_docs)} документ(ов))")


def save_idf(idf: dict[str, float], filename: str = 'idf.csv') -> None:
    """Сохраняет IDF-таблицу: термин → значение."""
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['term', 'idf'])
        for term in sorted(idf.keys()):
            writer.writerow([term, f'{idf[term]:.6f}'])

    print(f"IDF сохранён: {filename}  ({len(idf)} термин(ов))")


def save_tfidf(tfidf: dict[int, dict[str, float]], filename: str = 'tfidf.csv') -> None:
    """Сохраняет TF-IDF-таблицу: строки — термины, столбцы — документы."""
    all_docs = sorted(tfidf.keys())
    all_terms = sorted({t for doc in tfidf.values() for t in doc})

    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['term'] + [f'doc_{d:04d}' for d in all_docs])
        for term in all_terms:
            row = [term] + [f'{tfidf[d].get(term, 0):.6f}' for d in all_docs]
            writer.writerow(row)

    print(f"TF-IDF сохранён: {filename}  ({len(all_terms)} термин(ов) x {len(all_docs)} документ(ов))")


# ─── Точка входа ─────────────────────────────────────────────────────────────

def main() -> None:
    print("Загрузка документов...")
    docs = load_documents()
    if not docs:
        return

    print(f"Загружено {len(docs)} документ(ов)\n")

    print("Вычисляю TF...")
    tf = compute_tf(docs)

    print("Вычисляю IDF...")
    idf = compute_idf(docs)

    print("Вычисляю TF-IDF...")
    tfidf = compute_tfidf(tf, idf)

    print("\nСохраняю таблицы...")
    save_tf(tf)
    save_idf(idf)
    save_tfidf(tfidf)

    # Вывод топ-10 термин(ов) по среднему TF-IDF для наглядности
    print("\nТоп-10 термин(ов) по среднему TF-IDF:")
    all_terms = {t for doc in tfidf.values() for t in doc}
    avg_tfidf = {
        term: sum(tfidf[d].get(term, 0) for d in tfidf) / len(tfidf)
        for term in all_terms
    }
    top10 = sorted(avg_tfidf.items(), key=lambda x: x[1], reverse=True)[:10]
    for term, val in top10:
        print(f"  {term:<20} {val:.6f}")

    print("\nГотово!")


if __name__ == '__main__':
    main()
