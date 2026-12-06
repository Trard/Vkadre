"""Look up citable passages in an optional, read-only film corpus."""
from collections import Counter
from contextlib import closing
from itertools import combinations
import json
import os
from pathlib import Path
import re
import sqlite3
from time import monotonic

from filters import words
from missing_reference import QUOTE, content_terms


KINDS = (
    "plot", "synopsis", "season_plot", "episode", "production", "trivia", "localization", "characters",
    "editorial_article", "editorial_comment", "subtitle_cues", "clip", "scene", "shot",
    "visual_description", "visual_stage_direction",
)
ROW_LIMIT = 48
PASSAGE_LIMIT = 14
WORK_LIMIT = 8
SQL_SECONDS = 0.6
VERIFY_SECONDS = 12
TOKEN = re.compile(r"[^\W_]+")
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")

# Trivia comes from work pages. Keep evaluation imports out even if their kind changes.
LOOKUP = """
    SELECT p.pid, p.work, p.kind, p.source, p.url, substr(p.text, 1, 12000),
           CASE WHEN p.kind = 'subtitle_cues' THEN p.extra END
    FROM search JOIN passage p ON p.pid = search.rowid
    WHERE search MATCH ? AND p.work IN (SELECT value FROM json_each(?))
    AND p.kind IN (SELECT value FROM json_each(?))
    AND (p.kind != 'trivia' OR p.source IN ('kp_snapshot', 'ivi_editorial'))
    AND p.source NOT IN ('wikiquote_ru', 'cinepile', 'movierecapsqa')
    AND p.source NOT GLOB 'moviebench_*'
    AND (p.url GLOB 'https://?*' OR p.url GLOB 'http://?*')
    ORDER BY rank LIMIT ?
"""


def corpus_path(here, work):
    configured = os.environ.get("IVI_FILM_CORPUS")
    choices = (Path(configured).expanduser(),) if configured else (
        work / "film_knowledge" / "films.sqlite",
        here.parent / "film_knowledge" / "films.sqlite",
    )
    if configured == "":
        return None
    return next((path.resolve() for path in choices if path.is_file()), None)


def search_plans(query, queries):
    # Quoted phrases are useful anchors for dialogue. Also try inflected wording from the semantic plan.
    plans = []
    for match in list(QUOTE.finditer(query))[:1]:
        phrase = TOKEN.findall(match[match.lastindex].lower())[:10]
        if len(phrase) >= 2:
            plans.append(('text: "' + " ".join(phrase) + '"', content_terms(" ".join(phrase))))

    anchors = []
    for clue in (*queries[:3], query):
        terms = sorted((term for term in content_terms(clue) if len(term) >= 4), key=lambda term: (-len(term), term))[:6]
        if len(terms) >= 2 and terms not in anchors:
            anchors.append(terms)
    for terms in anchors:
        plans.append(("text: (" + " AND ".join(f'"{term}"*' for term in terms) + ")", set(terms)))
    # Full conjunctions often miss synonyms and concepts phrased across sentences.
    # Require two different anchors on the looser pass to avoid single-word matches.
    if anchors and len(anchors[0]) > 2:
        terms = anchors[0][:5]
        pairs = " OR ".join(f'("{a}"* AND "{b}"*)' for a, b in combinations(terms, 2))
        plans.append(("text: (" + pairs + ")", set(terms)))
    return plans[:6]


def passage_units(text, cue_metadata):
    if cue_metadata:
        try:
            cues = json.loads(cue_metadata)["cues"]
            if cues and " ".join(cue[2] for cue in cues) == text:
                start = 0
                units = []
                for start_ms, end_ms, cue in cues:
                    units.append((start, start + len(cue), start_ms, end_ms))
                    start += len(cue) + 1
                return units
        except (ValueError, KeyError, TypeError, IndexError):
            pass
    units = []
    start = 0
    for boundary in SENTENCE.finditer(text):
        if start < boundary.start():
            units.append((start, boundary.start(), None, None))
        start = boundary.end()
    if start < len(text):
        units.append((start, len(text), None, None))
    return units


def passage_window(text, terms, cue_metadata):
    units = passage_units(text, cue_metadata)
    if not units:
        return None
    hits = [words(text[start:end]) & terms for start, end, _, _ in units]
    center = max(range(len(units)), key=lambda pos: (len(set().union(*hits[max(0, pos - 1):pos + 2])),
                                                     len(hits[pos])))
    strength = (len(set().union(*hits[max(0, center - 1):center + 2])), len(hits[center]))
    left, right = center, center
    for distance in range(1, 4):
        if center - distance >= 0 and units[right][1] - units[center - distance][0] <= 900:
            left = center - distance
        if center + distance < len(units) and units[center + distance][1] - units[left][0] <= 900:
            right = center + distance
    start, end = units[left][0], units[right][1]
    if end - start > 900:
        return None
    relative = [(lo - start, min(hi, end) - start, start_ms, end_ms)
                for lo, hi, start_ms, end_ms in units[left:right + 1]]
    return strength, text[start:end], start, left, relative


def corpus_passages(path, pool, plans):
    candidates = {}
    deadline = monotonic() + SQL_SECONDS
    status = "no_hits"
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.05)) as db:
            db.set_progress_handler(lambda: monotonic() >= deadline, 500)
            works_json, kinds_json = json.dumps(list(pool)), json.dumps(KINDS)
            for expression, terms in plans:
                if monotonic() >= deadline:
                    status = "timeout"
                    break
                for rank, (pid, work, kind, source, url, text, cue_metadata) in enumerate(
                        db.execute(LOOKUP, (expression, works_json, kinds_json, ROW_LIMIT))):
                    if monotonic() >= deadline:
                        status = "timeout"
                        break
                    if work not in pool or not text:
                        continue
                    if window := passage_window(text, terms, cue_metadata):
                        strength, excerpt, offset, first_unit, units = window
                        rating = (*strength, -rank)
                        if pid not in candidates or candidates[pid][0] < rating:
                            candidates[pid] = (rating, dict(id=pid, work=work, kind=kind, source=source, url=url,
                                                            text=excerpt, offset=offset, first_unit=first_unit, units=units))
    except sqlite3.Error as error:
        status = "timeout" if error.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT else "unavailable"
    if not candidates:
        return [], status

    per_work = Counter()
    seen = set()
    selected = []
    for _, passage in sorted(candidates.values(), key=lambda entry: entry[0], reverse=True):
        work = passage["work"]
        key = (work, passage["text"])
        if key in seen or per_work[work] >= 2 or (work not in per_work and len(per_work) >= WORK_LIMIT):
            continue
        per_work[work] += 1
        seen.add(key)
        selected.append(passage)
        if len(selected) == PASSAGE_LIMIT:
            break
    return selected, status
