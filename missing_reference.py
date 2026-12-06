"""Recognize film identification requests that depend on material outside the query."""

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from filters import ADAPTATION_SOURCE, STOP, norm, words


URL = re.compile(r"(?<![\w@])(?:https?://|www\.|(?:[a-z0-9-]+\.)+[a-z]{2,}/)[^\s<>«»\"“”]+", re.I)
FILM = re.compile(r"\b(?:(?:кино|фильм|сериал|мультфильм|мультик)\w*|картин(?:а|ы|у|ой|е|))\b", re.I)
IDENTIFY = re.compile(r"\b(?:ищу|найд\w*|узна\w*|определ\w*|опозна\w*|вспомн\w*|назв\w*|назов\w*|выбер\w*|"
                      r"что\s+(?:это\s+)?за|како[йяея]|как\s+называ\w*|откуда)\b", re.I)
MODIFIER = (
    r"(?:(?:(?:мо|сво)(?:й|я|[еёюи]|его|ему|ей|[её]м|им|их|ими)|наш\w*|эт\w*|т(?:ом|ой|ого|ому)|"
    r"[а-яё]{3,}(?:ого|его|ому|ему|[оые]й|[ое]м|[ыи]х|[ые]ю))\s+)*"
)
SOURCE = re.compile(
    rf"\b(?:из|по|с|со|в|во|на|(?:у\s+меня|у\s+нас)\s+есть|наш[её]л\w*|нашла\w*|сохранил\w*)\s+{MODIFIER}(?:"
    r"(?P<collection>спис(?:к|ок)\w*|подборк\w*|таблиц\w*|избранн\w*|заклад\w*|"
    rf"истори[ияю]\s+{MODIFIER}(?:просмотр|поиск|браузер)\w*)|"
    r"(?P<link>ссылк\w*|url)|"
    r"(?P<ticket>билет\w*|квитанци\w*|чек(?:а|е|ом|и)?)|"
    r"(?P<record>запис(?:ь|и|ью|ей|ях|ями)|заметк\w*|публикаци\w*|пост(?:а|е|ов)?|"
    r"комментар\w*|переписк\w*|сообщени\w*|чат\w*|письм\w*|стать[еяию])|"
    r"(?P<media>ролик\w*|видео\w*|клип\w*|кадр\w*|скрин\w*|фото\w*|картинк\w*|снимк\w*|"
    r"изображени\w*|фрагмент\w*|отрывк\w*|трейлер\w*))\b", re.I,
)
VIEWED = r"(?:смотрел|посмотрел|досмотрел|видел|увидел|услышал|слышал|читал|прочитал|сохранил|записал|добавил)\w*"
PERSONAL = re.compile(
    rf"\b(?:(?:я|мы|котор\w*)\s+(?:\w+\s+){{0,3}}{VIEWED}|"
    r"(?:я|мы|котор\w*)\s+(?:\w+\s+){0,3}(?:прервал|остановил|бросил|перестал|начал)\w*\s+(?:смотреть|просмотр\w*)|"
    r"(?:мне|нам)\s+(?:\w+\s+){0,2}(?:показал|посоветовал|рекомендовал)\w*|"
    r"на\s+котор\w*\s+(?:я\s+|мы\s+)?остановил\w*|"
    r"просмотр\w*\s+(?:остановил|прервал)\w*|из\s+(?:моего\s+)?детства)\b", re.I,
)
QUOTE = re.compile(r"«([^»]+)»|\"([^\"]+)\"|“([^”]+)”")
STORY = re.compile(r"\b(?:про(?!\s+котор)|где|там(?=\s|:)|в\s+котор(?:ом|ой|ых)|о\s+том[, ]+как)\b", re.I)
REFUSAL = re.compile(
    r"^\s*(?:(?:увы|к\s+сожалению)[ ,]+)?(?:(?:я|мы|у\s+меня|у\s+нас)\s+)?(?:"
    r"(?:нет|ничего|не\s+(?:помню|могу|знаю|наш[её]л\w*|остал\w*|сохрани\w*)|потерял\w*)\b|"
    r"(?:список|ссылк\w*|билет\w*|запис\w*|фото\w*|снимок|видео|истори\w*)\s+"
    r"(?:не\s+(?:помню|наш[её]л\w*|остал\w*|сохрани\w*)|потерял\w*|удал[еи]л\w*|пропал\w*|недоступ\w*)\b)", re.I,
)
REPLY_DELIMITER = re.compile(r"[,.!;]+|\b(?:но|зато|однако|кроме\s+того)\b", re.I)
RECOMMENDATION = re.compile(r"\b(?:посоветуй\w*|подбер\w*|порекомендуй\w*|похож\w*|наподобие)\b", re.I)
INTRO = re.compile(r"^\s*(?:(?:можете\s+)?(?:пожалуйста[ ,]+)?(?:помоги(?:те)?\s+)?"
                   r"(?:вспомн\w*|опозна\w*|определ\w*|найд\w*|найти|узна\w*|подскаж\w*|ищу|выбер\w*|не\s+(?:могу\s+вспомнить|помню)|"
                   r"что\s+(?:это\s+)?за|како[йяея]|как\s+называ\w*|назв\w*|назов\w*|откуда)\s*[:,]?\s*)+", re.I)
FUNCTION = STOP | words("это такой тот этот именно подскажи ли название какой мой наш свой его её их есть этот следующий "
                        "снимок фото кадр заметка запись список ссылка строка пункт номер по счёту фильм сериал мультик "
                        "мультфильм картина телепередача название вспомнить увы к сожалению только совсем больше "
                        "помню видел известно не нет ничего пожалуйста первый второй последний вчера сегодня недавно следующий вот "
                        "интересный любимый сохранённый этот прежний который просмотр не нашёл не сохранился")

QUESTIONS = {
    "collection": "Можете прислать список или описать, что запомнилось из фильма?",
    "link": "Можете прислать ссылку или описать, что там было видно или слышно?",
    "record": "Можете прислать текст записи или описать, что в ней было о фильме?",
    "ticket": "Можете переписать данные с билета или описать, что запомнилось из фильма?",
    "media": "Можете прислать ссылку на материал или описать, что там видно или слышно?",
    "personal": "Можете прислать запись о просмотре или описать сцену, героя либо реплику?",
    "external_link": "Можете прислать текст по ссылке или описать, что там было видно или слышно?",
}

# Ordinals are interpreted as list positions only after detecting a list dependency.
ORDINALS = {
    name: index for index, name in enumerate(("первый", "второй", "третий", "четвертый", "пятый", "шестой", "седьмой",
                                            "восьмой", "девятый", "десятый", "одиннадцатый", "двенадцатый",
                                            "тринадцатый", "четырнадцатый", "пятнадцатый", "шестнадцатый", "семнадцатый",
                                            "восемнадцатый", "девятнадцатый", "двадцатый"), start=1)
}
ORDINALS.update(тридцатый=30, сороковой=40, пятидесятый=50, шестидесятый=60, семидесятый=70, восьмидесятый=80,
                девяностый=90, сотый=100, последний=-1, предпоследний=-2)
TENS = {name: index for index, name in enumerate(("двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят",
                                                 "семьдесят", "восемьдесят", "девяносто"), start=2)}
NUMBER = re.compile(r"(?<!\w)(?:(?:№\s*|(?:номер\w*|пункт\w*|строк\w*|позици\w*)\s+)(\d{1,3})(?!\d)|"
                    r"(\d{1,3})\s*[-–‑]\s*(?:й|я|е|ый|ой|ий|ая|ое|ю|ую|го|му|м)(?!\w))", re.I)
LIST_MARK = re.compile(r"(?:^|(?<=\s))(\d{1,3})[.)]\s+(?=\S)")
BULLET = re.compile(r"^\s*[-–—•*]\s+")
TITLE_YEAR = re.compile(r"^(.*?)\s*\(((?:18|19|20)\d{2})\)\s*$", re.S)


@dataclass(frozen=True)
class Reference:
    source: str
    criteria: str
    position: int | None = None
    inline_material: str = ""


def supplied_urls(query):
    for match in URL.finditer(query):
        value = match[0].rstrip(".,!?:;)]}")
        try:
            address = urlsplit(value if "://" in value else "https://" + value)
            if address.hostname and "." in address.hostname:
                yield match.start(), match.start() + len(value), address
        except ValueError:
            continue


def ivi_path(address):
    if address.hostname in ("ivi.ru", "www.ivi.ru") and address.path.startswith("/watch/"):
        return address.path.rstrip("/")
    return None


def without_urls(query, urls):
    for start, end, _ in reversed(urls):
        query = query[:start] + " " + query[end:]
    return query.strip()


def content_terms(text):
    return {term for term in words(INTRO.sub("", text)) - FUNCTION if not term.isdigit() and len(term) > 1}


def quoted_clue(text):
    return any(content_terms(quote[quote.lastindex]) for quote in QUOTE.finditer(text))


def has_clue(text):
    if quoted_clue(text):
        return True
    for marker in STORY.finditer(text):
        tail = text[marker.end():].strip()
        if content_terms(tail) and not SOURCE.match(tail) and not PERSONAL.match(tail):
            return True
    return False


def list_position(text, morph):
    number = NUMBER.search(text)
    if number:
        return int(number[1] or number[2]), number.span()
    tokens = list(re.finditer(r"[^\W\d_]+", text))
    for index, token in enumerate(tokens):
        value = next((ORDINALS[form] for form in morph(token[0]) if form in ORDINALS), None)
        if value is not None:
            prior = tokens[index - 1] if index else None
            if prior and 1 <= value <= 9 and text[prior.end():token.start()].isspace() and norm(prior[0]) in TENS:
                return 10 * TENS[norm(prior[0])] + value, (prior.start(), token.end())
            return value, token.span()
    return None, None


def identification_request(query):
    return bool(IDENTIFY.search(query) and not RECOMMENDATION.search(query))


def reference_request(query, morph):
    if RECOMMENDATION.search(query) or ADAPTATION_SOURCE.search(query) or not (IDENTIFY.search(query) or FILM.search(query)):
        return None
    source = SOURCE.search(query)
    personal = PERSONAL.search(query)
    if source and (not personal or source.lastgroup == "collection" or source.start() < personal.start()):
        kind, start, end = source.lastgroup, source.start(), source.end()
    elif personal:
        kind, start, end = "personal", personal.start(), personal.end()
    else:
        return None

    prefix, tail = query[:start], query[end:].lstrip()
    if has_clue(prefix):
        return None
    # A name directly after the source identifies the list or record itself.
    if kind in {"collection", "record"} and (label := QUOTE.match(tail)):
        tail = tail[label.end():]
    inline_material = ""
    if kind == "collection" and tail.lstrip().startswith(":"):
        inline_material = tail.lstrip()[1:].strip()
        tail = ""
    criterion = re.split(r"[,;:]|\s[—–]\s", tail, maxsplit=1)
    independent = criterion[1].strip() if len(criterion) == 2 else ""
    position, span = list_position(prefix, morph) if kind == "collection" else (None, None)
    if kind == "collection" and position is None and not has_clue(tail):
        pos, found = list_position(tail, morph)
        if found and not content_terms(tail[:found[0]]):
            position = pos
            span = tuple(len(prefix) + 1 + offset for offset in found)
    if position is None and (has_clue(tail) or len(content_terms(prefix)) >= 2
                             or (not PERSONAL.search(independent) and len(content_terms(independent)) >= 2)):
        return None
    if not (identification_request(query) or FILM.search(prefix) or FILM.match(query)):
        return None

    if span:
        selection = f"{prefix} {tail}"
        if position > 0 and re.search(r"\bс\s+конца\b", selection[span[1]:], re.I):
            position = -position
        if span[1] <= len(prefix):
            prefix = prefix[:span[0]] + " " + prefix[span[1]:]
        elif independent:
            offset = len(selection) - len(tail) + tail.find(independent)
            if span[0] >= offset:
                independent = independent[:span[0] - offset] + " " + independent[span[1] - offset:]
        prefix = re.sub(r"\b(?:по\s+сч[её]ту|с\s+конца)\b", " ", prefix, flags=re.I)
    return Reference(kind, clean_criteria(f"{prefix} {independent}"), position, inline_material)


def clean_criteria(text):
    return " ".join(INTRO.sub("", text.strip(" \t\r\n,:;—–.!?")).split()).strip(" ,:;—–.!?")


def reference_reply(query, *, known_title=False):
    if known_title or any(supplied_urls(query)) or quoted_clue(query):
        return query
    if REFUSAL.search(query):
        return next((part.strip() for part in REPLY_DELIMITER.split(query)[1:]
                     if not REFUSAL.search(part) and content_terms(part)), None)
    return query if content_terms(query) else None


def list_entries(material, *, literal):
    heading = re.match(r"^[^\n;:]{1,60}:\s*", material)
    if heading and ("\n" in heading[0] or not content_terms(heading[0])):
        material = material[heading.end():]
    marks = list(LIST_MARK.finditer(material))
    if len(marks) >= 2 or (marks and marks[0].start() == 0):
        rows = [(int(mark[1]), material[mark.end():marks[index + 1].start() if index + 1 < len(marks) else len(material)])
                for index, mark in enumerate(marks)]
    elif literal(material):
        return []
    else:
        parts = re.split(r"[\n;]+", material)
        if len(parts) == 1:
            quotes = list(QUOTE.finditer(material))
            if len(quotes) >= 2 and not content_terms(QUOTE.sub("", material)):
                parts = [quote[0] for quote in quotes]
            else:
                parts = re.split(r",\s+", material)
                if len(parts) > 1 and not all(literal(part) or part.lstrip()[:1].isupper() for part in parts):
                    return []
        parts = [part for part in parts if part.strip()]
        if len(parts) < 2 and not BULLET.search(material):
            return []
        rows = list(enumerate(parts, start=1))
    return [(number, BULLET.sub("", title).strip(" \t\r\n,:;")) for number, title in rows]
