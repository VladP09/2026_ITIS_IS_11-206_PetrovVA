#!/usr/bin/env python3
"""
Задание №3: Инвертированный индекс и булев поиск.
Читает processed/doc_XXXX.txt, сохраняет inverted_index.txt.
Использование:
  python task3_index.py --build          # построить индекс
  python task3_index.py                  # интерактивный поиск
  python task3_index.py "word1 & word2"  # поиск по запросу
"""

import os
import re
import sys
from pathlib import Path
from collections import defaultdict

INDEX_FILE = 'inverted_index.txt'


# ─── Построение индекса ───────────────────────────────────────────────────────

def build_index(processed_dir: str = 'processed') -> dict[str, set[int]]:
    """Строит инвертированный индекс из обработанных документов."""
    index: dict[str, set[int]] = defaultdict(set)

    files = sorted(Path(processed_dir).glob('doc_*.txt'))
    if not files:
        print(f"Файлы не найдены в '{processed_dir}'. Запустите task2_tokenize.py")
        return {}

    for doc_file in files:
        doc_id = int(doc_file.stem.split('_')[1])
        with open(doc_file, 'r', encoding='utf-8') as f:
            tokens = f.read().split()
        for token in set(tokens):  # set — уникальные термины документа
            index[token].add(doc_id)

    return dict(index)


def save_index(index: dict[str, set[int]], filename: str = INDEX_FILE) -> None:
    """Сохраняет индекс в файл, отсортированный по алфавиту."""
    with open(filename, 'w', encoding='utf-8') as f:
        for term in sorted(index.keys()):
            doc_ids = ' '.join(map(str, sorted(index[term])))
            f.write(f"{term}: {doc_ids}\n")
    print(f"Индекс сохранён: {filename} ({len(index)} термин(ов))")


def load_index(filename: str = INDEX_FILE) -> dict[str, set[int]]:
    """Загружает инвертированный индекс из файла."""
    index: dict[str, set[int]] = {}
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if ':' not in line:
                continue
            term, rest = line.split(':', 1)
            ids = {int(x) for x in rest.split() if x.isdigit()}
            index[term.strip()] = ids
    return index


# ─── Булев поиск (рекурсивный нисходящий парсер) ─────────────────────────────
# Грамматика (приоритет: NOT > AND > OR):
#   expr   := term (OR term)*
#   term   := factor (AND factor)*
#   factor := NOT? atom
#   atom   := WORD | '(' expr ')'

class BooleanSearchParser:
    """Парсер булевых запросов с учётом приоритета операторов."""

    AND_OPS = {'&', 'и'}
    OR_OPS  = {'|', 'или'}
    NOT_OPS = {'!', 'не'}

    def __init__(self, index: dict[str, set[int]]):
        self.index = index
        self.all_docs: set[int] = set()
        for docs in index.values():
            self.all_docs |= docs
        self.tokens: list[str] = []
        self.pos = 0

    def _tokenize(self, query: str) -> list[str]:
        """Разбивает запрос на токены."""
        # Нормализуем пробелы вокруг операторов
        query = re.sub(r'\s+', ' ', query.strip().lower())
        # Добавляем пробелы вокруг спецсимволов
        query = re.sub(r'([&|!()\[\]])', r' \1 ', query)
        return [t for t in query.split() if t]

    def parse(self, query: str) -> set[int]:
        self.tokens = self._tokenize(query)
        self.pos = 0
        result = self._parse_expr()
        return result

    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _parse_expr(self) -> set[int]:
        """expr := term (OR term)*"""
        result = self._parse_term()
        while self._peek() in self.OR_OPS:
            self._consume()
            result = result | self._parse_term()
        return result

    def _parse_term(self) -> set[int]:
        """term := factor (AND factor)*"""
        result = self._parse_factor()
        while self._peek() in self.AND_OPS:
            self._consume()
            result = result & self._parse_factor()
        return result

    def _parse_factor(self) -> set[int]:
        """factor := NOT? atom"""
        if self._peek() in self.NOT_OPS or self._peek() == '!':
            self._consume()
            return self.all_docs - self._parse_atom()
        return self._parse_atom()

    def _parse_atom(self) -> set[int]:
        """atom := WORD | '(' expr ')'"""
        tok = self._peek()
        if tok is None:
            return set()
        if tok == '(':
            self._consume()
            result = self._parse_expr()
            if self._peek() == ')':
                self._consume()
            return result
        self._consume()
        return set(self.index.get(tok, set()))


def search(query: str, index: dict[str, set[int]]) -> list[int]:
    """Выполняет булев поиск по запросу, возвращает отсортированный список doc_id."""
    parser = BooleanSearchParser(index)
    try:
        result = parser.parse(query)
        return sorted(result)
    except Exception as e:
        print(f"Ошибка парсинга запроса: {e}")
        return []


# ─── Демонстрация ─────────────────────────────────────────────────────────────

def demo_search(index: dict[str, set[int]]) -> None:
    """Запускает 5 примеров булевого поиска из задания."""
    # Берём 3 слова со средней частотой (10-50 документов) — показательнее для булева поиска
    N = sum(1 for docs in index.values() for _ in [1])  # не нужен, но считаем кол-во docs
    mid_terms = [t for t in index if 10 <= len(index[t]) <= 50]
    mid_terms.sort(key=lambda t: len(index[t]), reverse=True)
    top_terms = mid_terms[:3] if len(mid_terms) >= 3 else sorted(index.keys(), key=lambda t: len(index[t]), reverse=True)[10:13]
    if len(top_terms) < 3:
        print("Недостаточно термин(ов) для демонстрации")
        return

    w1, w2, w3 = top_terms
    print(f"\nДемонстрация поиска (слова: '{w1}', '{w2}', '{w3}'):")
    print("-" * 60)

    queries = [
        f"{w1} & {w2} & {w3}",
        f"{w1} & {w2} & !{w3}",
        f"{w1} & {w2} | {w3}",
        f"{w1} & !{w2} | !{w3}",
        f"{w1} | {w2} | {w3}",
    ]

    for q in queries:
        result = search(q, index)
        print(f"  {q}")
        print(f"    -> {len(result)} документ(ов): {result[:10]}{'...' if len(result) > 10 else ''}")


# ─── Интерактивный режим ──────────────────────────────────────────────────────

def interactive(index: dict[str, set[int]]) -> None:
    all_docs = set()
    for docs in index.values():
        all_docs |= docs
    print(f"\nИндекс загружен: {len(index)} термин(ов), {len(all_docs)} документ(ов)")
    print("Операторы: & или И (AND), | или ИЛИ (OR), ! или НЕ (NOT)")
    print("Пример: слово1 & слово2 | !слово3")
    print("Введите 'quit' для выхода\n")

    while True:
        query = input("Запрос: ").strip()
        if query.lower() in ('quit', 'exit', 'q', ''):
            break
        result = search(query, index)
        print(f"Найдено {len(result)} документ(ов): {result}\n")


# ─── Точка входа ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    args = sys.argv[1:]

    # Построение индекса
    if '--build' in args or not os.path.exists(INDEX_FILE):
        print("Строю инвертированный индекс...")
        idx = build_index()
        if idx:
            save_index(idx)
    else:
        idx = load_index()

    if not idx:
        sys.exit(1)

    # Демонстрация 5 примеров
    if '--demo' in args or '--build' in args:
        demo_search(idx)

    # Поиск по аргументу командной строки
    query_args = [a for a in args if not a.startswith('--')]
    if query_args:
        q = ' '.join(query_args)
        result = search(q, idx)
        print(f"Запрос: {q}")
        print(f"Результат: {result}")
    elif '--build' not in args:
        interactive(idx)
