"""Recognize explicit quantities for checking citable story evidence."""
from decimal import Decimal
import re


RU = (
    "ноль нуль", "один одна одно одну одного одной одному одним",
    "два две двух двум двумя", "три трех трем тремя", "четыре четырех четырем четырьмя",
    "пять пяти пятью", "шесть шести шестью", "семь семи семью", "восемь восьми восемью",
    "девять девяти девятью", "десять десяти десятью", "одиннадцать одиннадцати", "двенадцать двенадцати",
    "тринадцать тринадцати", "четырнадцать четырнадцати", "пятнадцать пятнадцати", "шестнадцать шестнадцати",
    "семнадцать семнадцати", "восемнадцать восемнадцати", "девятнадцать девятнадцати",
)
EN = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
TENS = (
    "двадцать двадцати twenty", "тридцать тридцати thirty", "сорок сорока forty", "пятьдесят пятидесяти fifty",
    "шестьдесят шестидесяти sixty", "семьдесят семидесяти seventy", "восемьдесят восьмидесяти eighty",
    "девяносто девяноста ninety",
)
HUNDREDS = ("сто ста", "двести двухсот", "триста трехсот", "четыреста четырехсот", "пятьсот пятисот",
            "шестьсот шестисот", "семьсот семисот", "восемьсот восьмисот", "девятьсот девятисот")
VALUES = {word: n for n, forms in enumerate(RU) for word in forms.split()}
VALUES.update({word: n for n, word in enumerate(EN.split())})
VALUES.update({word: n * 10 for n, forms in enumerate(TENS, 2) for word in forms.split()})
VALUES.update({word: n * 100 for n, forms in enumerate(HUNDREDS, 1) for word in forms.split()})
TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[^\W\d_]+", re.UNICODE)
UNITS = (
    ("seconds", 1, r"секунд\w*|seconds?"),
    ("seconds", 60, r"минут\w*|minutes?"),
    ("seconds", 3600, r"час(?:а|ов|ам|ами|е|у)?|hours?"),
    ("seconds", 86400, r"дней|дн(?:я|ем|ю|ям|ями|ях)|день|сут(?:ки|ок|кам|ками|ках)|days?"),
    ("seconds", 604800, r"недел\w*|weeks?"),
    ("months", 1, r"месяц\w*|months?"),
    ("months", 12, r"лет|год(?:а|у|е|ов|ами|ам)?|years?"),
)
MODIFIER = re.compile(
    r"(?:\b(?:около|примерно|почти|свыше|более|меньше|до|от|кроме|не|about|almost|over|under|between|from|than)\s+)$"
)
ALTERNATIVES = re.compile(r"^\s*(?:[-–—]\s*\w|или\b|либо\b|до\s+\d|or\b|to\s+\d)")


def quantities(text, *, exact_only):
    """Return canonical values and units, leaving approximate and alternative values to semantic verification."""
    folded = text.lower().replace("ё", "е")
    tokens = list(TOKEN.finditer(folded))
    pos = 0
    while pos < len(tokens):
        token = tokens[pos]
        pos += 1
        word = token[0]
        if word[0].isdigit():
            if len(word) > 16:
                continue
            value = Decimal(word.replace(",", "."))
        elif word in VALUES:
            value = VALUES[word]
        else:
            continue
        start, end = token.span()
        first = value
        place = 100 if value >= 100 and value % 100 == 0 else (10 if value >= 20 and value % 10 == 0 else 0)
        while not word[0].isdigit() and place and pos < len(tokens):
            next_token = tokens[pos]
            smaller = VALUES.get(next_token[0])
            gap = folded[end:next_token.start()]
            if smaller is None or not 0 < smaller < place or not re.fullmatch(r"[ \t]+|-", gap):
                break
            value += smaller
            end = next_token.end()
            pos += 1
            place = 10 if smaller >= 20 and smaller % 10 == 0 else 0
        unit = None
        if pos < len(tokens) and not folded[end:tokens[pos].start()].strip(" \t-"):
            for name, scale, pattern in UNITS:
                if re.fullmatch(pattern, tokens[pos][0]):
                    unit = name
                    # A four-digit year is a date even when the word «год» follows it.
                    if unit == "months" and 1000 <= value <= 2200 and scale == 12:
                        unit = None
                    else:
                        value *= scale
                    end = tokens[pos].end()
                    break
        if exact_only:
            previous = folded[max(0, start - 24):start]
            if ((not word[0].isdigit() and first <= 1 and not unit)
                    or MODIFIER.search(previous) or ALTERNATIVES.match(folded[end:])
                    or re.search(r"(?:\d\s*[-–—]\s*|\b(?:или|либо|or)\s+)$", previous)):
                continue
        yield format(Decimal(value).normalize(), "f"), unit, text[start:end]
