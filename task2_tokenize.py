#!/usr/bin/env python3
"""
Задание №2: Токенизация, лемматизация, удаление стоп-слов.
Читает pages/doc_XXXX.txt, сохраняет processed/doc_XXXX.txt.
Использование: python task2_tokenize.py
"""

import os
import re
from pathlib import Path

import pymorphy3 as pymorphy2

# Стоп-слова русского языка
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
    'которые', 'также', 'однако', 'такие', 'такое', 'этим', 'нас', 'их', 'вся',
    'со', 'об', 'бы', 'же', 'ли', 'уж', 'вот', 'ну', 'вдруг', 'ведь', 'ни',
}


def tokenize(text: str) -> list[str]:
    """Токенизация: извлечение слов на русском (и латинском) языке."""
    return re.findall(r'\b[а-яёА-ЯЁ]{2,}\b', text.lower())


def lemmatize(tokens: list[str], morph: pymorphy2.MorphAnalyzer) -> list[str]:
    """Лемматизация с помощью pymorphy2."""
    return [morph.parse(t)[0].normal_form for t in tokens]


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Удаление стоп-слов и коротких токенов."""
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 2]


def process_document(text: str, morph: pymorphy2.MorphAnalyzer) -> list[str]:
    """Полный пайплайн обработки документа."""
    tokens = tokenize(text)
    lemmas = lemmatize(tokens, morph)
    return remove_stopwords(lemmas)


def process_all(input_dir: str = 'pages', output_dir: str = 'processed') -> None:
    os.makedirs(output_dir, exist_ok=True)
    morph = pymorphy2.MorphAnalyzer()

    files = sorted(Path(input_dir).glob('doc_*.txt'))
    if not files:
        print(f"Файлы не найдены в '{input_dir}'. Сначала запустите task1_crawler.py")
        return

    print(f"Обработка {len(files)} документов...")

    for doc_file in files:
        with open(doc_file, 'r', encoding='utf-8') as f:
            text = f.read()

        tokens = process_document(text, morph)

        out_file = Path(output_dir) / doc_file.name
        with open(out_file, 'w', encoding='utf-8') as f:
            f.write(' '.join(tokens))

        print(f"  {doc_file.name}: {len(tokens)} токенов после обработки")

    print(f"\nГотово! Обработанные документы сохранены в '{output_dir}/'")


if __name__ == '__main__':
    process_all()
