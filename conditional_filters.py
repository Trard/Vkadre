"""Propose a second reading of one filter, grounded in the original query."""

from dataclasses import dataclass
import re

from filters import STOP, norm, root, words


STORY = re.compile(r"\b(?:про|о|об|где|в\s+котор(?:ом|ой|ых)|по\s+сюжету|действие|события)\b")
RELEASE_BEFORE = re.compile(
    r"\b(?:выпуск\w*|релиз\w*|премьер\w*|выш(?:ел|ла|ло|ли|едш\w+)|снят\w*|"
    r"фильм\w*|сериал\w*|мультфильм\w*)\s*(?:(?:в|на\s+экраны\s+в)\s+)?$"
)
RELEASE_AFTER = re.compile(r"^\s*(?:года?\s+)?(?:выпуска|релиза|выхода|премьеры)\b")
SERIES = re.compile(r"\b(?:сериал\w*|сезон\w*)\b")
WORK = re.compile(r"\b(?:фильм\w*|мультфильм\w*|полнометраж\w*)\b")
DURATION = re.compile(r"\b(?:мин(?:ут\w*)?|час\w*|хронометраж\w*|длительност\w*|длится)\b")
UNIT = r"(?:сери(?:я|и|ю|ей|й|ями|ях)|эпизод\w*|выпуск(?:а|е|у|ов|ам|ами|ах|и|ом)?)"
EPISODE_LENGTH = re.compile(
    rf"\b(?:длительност\w*|хронометраж\w*)\s+(?:одн\w*\s+|кажд\w*\s+)?{UNIT}\b"
    rf"|\b{UNIT}\s+(?:(?:по|до|длительностью|длится|идет)\s+)?\d+(?:[.,]\d+)?\s*(?:мин\w*|час\w*)\b"
    rf"|\b(?:мин(?:ут\w*)?|час\w*)\s+(?:на|за)\s+{UNIT}\b"
)
TOTAL_LENGTH = re.compile(r"\b(?:целиком|суммарн\w*|(?:общ\w*|полн\w*)\s+(?:длительност\w*|хронометраж\w*))\b")
TRACK_CUES = {"subtitles": r"субтитр\w*", "audio_tracks": r"(?:озвуч\w*|дубляж\w*|аудиодорожк\w*)"}
QUOTED_TITLE = re.compile(r'«([^«»]+)»|"([^"\n]+)"|“([^“”]+)”')
NAMED_TITLE = re.compile(r"\b(?:название|называется)[:\s]+([^,;.!?]+)")
VERSION_LABEL = re.compile(r"[\[(]([^()\[\]]+)[\])]|(?:[:—–]|\s-\s|\bс(?=\s))\s*([^:\n—–]+)$")
NEGATED_SUBTITLES = re.compile(r"\b(?:без|нет)\s+\b(?:[а-я]+\s+){0,2}субтитр\w*\b")
TITLE_WORDS = words("название называется фильм сериал мультфильм титул под названием")


@dataclass(frozen=True)
class Interpretation:
    index: int
    kind: str
    replacement: tuple | None = None
    event_year: str = ""
    title_keys: tuple = ()
    semantic: str | None = None
    subtitle_languages: frozenset[str] = frozenset()


def year_interpretation(text, semantic, year, index):
    year = str(int(year)) if int(year) == year else ""
    if len(year) != 4:
        return None
    mentions = list(re.finditer(rf"\b{year}\b", text))
    if len(mentions) != 1:
        return None
    mention = mentions[0]
    before, after = text[:mention.start()], text[mention.end():]
    marker = STORY.search(before)
    if RELEASE_AFTER.match(after) or RELEASE_BEFORE.search(before):
        return None
    if not words(semantic) - STOP - {year} and marker:
        semantic = text[marker.start():]
    if not words(semantic) - STOP - {year}:
        return None
    if year not in words(semantic):
        semantic = f"{semantic} {year}"
    return Interpretation(index, "event_year", event_year=year, semantic=semantic)


def language_root(label):
    match = re.search(r"[а-яa-z]+", norm(label))
    return root(match[0]) if match else ""


def attached_languages(text, cue):
    before = re.compile(rf"\b{cue}[\s:—–(-]+(?:на\s+)?$")
    after = re.compile(rf"^\s+(?:язык\w*\s+)?{cue}\b")
    return {root(match[0]) for match in re.finditer(r"[а-яa-z]+", text)
            if before.search(text[:match.start()]) or after.match(text[match.end():])}


def version_subtitles(title):
    """Use explicit track annotations from a version title as catalog evidence."""
    return {language for match in VERSION_LABEL.finditer(norm(title))
            for label in match.groups() if label and not NEGATED_SUBTITLES.search(label)
            for language in attached_languages(label, TRACK_CUES["subtitles"])}


def title_interpretation(text, semantic, languages, index, title_matches):
    matches = list(QUOTED_TITLE.finditer(text)) or list(NAMED_TITLE.finditer(text))
    if len(matches) != 1:
        return None
    match = matches[0]
    title = next(value for value in match.groups() if value is not None).strip()
    elsewhere = text[:match.start()] + " " + text[match.end():]
    if re.search(rf"\b(?:{'|'.join(TRACK_CUES.values())})\b", elsewhere):
        return None
    if not (words(title) & languages or re.search(rf"\b{TRACK_CUES['subtitles']}\b", title)):
        return None
    keys = tuple(title_matches(title))
    if not keys:
        return None
    semantic = re.sub(re.escape(title), " ", semantic, flags=re.I).strip()
    if not words(semantic) - STOP - TITLE_WORDS:
        semantic = ""
    return Interpretation(index, "title", title_keys=keys, semantic=semantic)


def second_interpretation(query, semantic, rules, vocabulary, title_matches, *, adaptation=False):
    text = norm(query)
    story = STORY.search(text)
    catalog_clause = text[:story.start()] if story else text
    episode_length = SERIES.search(catalog_clause) or EPISODE_LENGTH.search(text)
    candidates = []
    for index, (field, op, value) in enumerate(rules):
        alternative = None
        if field == "years" and op == "=" and not adaptation:
            alternative = year_interpretation(text, semantic, value, index)
        elif field in ("runtime", "episode_runtime_minutes") and DURATION.search(text):
            if field == "runtime" and episode_length and not TOTAL_LENGTH.search(text):
                alternative = Interpretation(index, "episode_runtime", ("episode_runtime_minutes", op, value))
            if field == "episode_runtime_minutes" and WORK.search(catalog_clause) and not episode_length:
                alternative = Interpretation(index, "work_runtime", ("runtime", op, value))
        elif field in TRACK_CUES and op == "include":
            target = "subtitles" if field == "audio_tracks" else "audio_tracks"
            languages = {language_root(label) for label in value} - {""}
            labels = tuple(label for label in vocabulary[target] if language_root(label) in languages)
            source_languages = attached_languages(text, TRACK_CUES[field])
            if languages and languages == {language_root(label) for label in labels}:
                target_languages = attached_languages(text, TRACK_CUES[target])
                if languages <= target_languages and not languages & source_languages:
                    alternative = Interpretation(index, target, (target, op, labels))
            if alternative is None and field == "subtitles" and not adaptation:
                alternative = title_interpretation(text, semantic, languages, index, title_matches)
            subtitle_intent = (languages and not NEGATED_SUBTITLES.search(text)
                               and languages <= attached_languages(text, TRACK_CUES["subtitles"]))
            if alternative is None and subtitle_intent and (field == "subtitles" or not languages & source_languages):
                alternative = Interpretation(index, "title_subtitles", subtitle_languages=frozenset(languages))
        if alternative is not None:
            candidates.append(alternative)
    return candidates[0] if len(candidates) == 1 else None
