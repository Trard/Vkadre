"""Resolve likely typos in context while preserving the original search."""
import re
from collections import Counter
from functools import lru_cache

from pymorphy3 import MorphAnalyzer
from rapidfuzz import process
from rapidfuzz.distance import DamerauLevenshtein
from spellchecker import SpellChecker

TOKEN = re.compile(r"[а-яёa-z]+", re.I)
LATIN = re.compile(r"[a-z]+", re.I)
LOOKALIKE = str.maketrans("acekmop txy".replace(" ", ""), "асекмортху")
LAYOUT = str.maketrans("qwertyuiopasdfghjklzxcvbnm", "йцукенгшщзфывапролдячсмить")
ACRONYMS = {"ссср":"СССР", "сша":"США"}
AMBIGUOUS = {"ссор":("СССР","ссоры")}


class Spelling:
    def __init__(self, rows):
        self.morph = MorphAnalyzer()
        self.ru = SpellChecker(language="ru").word_frequency.dictionary
        self.en = SpellChecker(language="en").word_frequency.dictionary
        self.names = set()
        self.frequency = Counter()
        for row in rows:
            self.names.update(TOKEN.findall(row["title"].lower()))
            self.frequency.update(TOKEN.findall((row["description_ru"] or "").lower()))
        self.vocab = sorted(set(self.ru) | self.names | set(self.frequency) | set(ACRONYMS))

    @lru_cache(maxsize=16000)
    def known(self, word):
        if LATIN.fullmatch(word):
            return word in self.en or word in self.names
        return (self.morph.word_is_known(word) or word in self.ru or word in self.names
                or self.frequency[word]>=3 or word in ACRONYMS)

    @lru_cache(maxsize=2000)
    def alternatives(self, word):
        if word in AMBIGUOUS:
            return AMBIGUOUS[word]
        if self.known(word):
            return None
        vocab = self.en.keys() if LATIN.fullmatch(word) else self.vocab
        limit = 1 if len(word)<5 else 2
        hits = process.extract(word, vocab, scorer=DamerauLevenshtein.distance,
                               score_cutoff=limit, limit=None)
        hits.sort(key=lambda hit:(hit[1],-self.frequency[hit[0]],-self.ru.get(hit[0],0)))
        options = [candidate for candidate,_,_ in hits]
        if LATIN.fullmatch(word):
            layout=word.translate(LAYOUT)
            if self.known(layout):
                options.insert(0,layout)
        elif re.search("[a-z]", word):
            options.insert(0,word.translate(LOOKALIKE)) if self.known(word.translate(LOOKALIKE)) else None
        return tuple(dict.fromkeys(ACRONYMS.get(w,w) for w in options))[:4]

    def resolve(self, query, accepted, router, title_matches, report, *, protected=()):
        matches = list(TOKEN.finditer(query))
        replacements = {}
        pending = {}
        questions = {}
        for index, match in enumerate(matches):
            word = match.group().lower()
            if index in accepted or len(word) < 3 or any(start <= match.start() < end for start, end in protected):
                continue
            options = self.alternatives(word)
            if not options:
                continue
            nearest = [v for v in options if DamerauLevenshtein.distance(word, v.lower()) == 1]
            layout = word.translate(LAYOUT) if LATIN.fullmatch(word) else word.translate(LOOKALIKE)
            if word in AMBIGUOUS and len(matches) == 1:
                questions[index] = options
            elif word in AMBIGUOUS and re.search(r"\b(?:производства|снят(?:ые|ый|ая|о)? в|родом из|кино из)\s*$",
                                                  query[:match.start()], re.I) and "СССР" in options:
                replacements[index] = "СССР"
            elif layout != word and layout in [v.lower() for v in options] and len(word) >= 4:
                replacements[index] = layout
            elif len(nearest) == 1 and len(word) >= 5 and (index == 0 or not match.group().istitle()) and word not in AMBIGUOUS:
                replacements[index] = nearest[0]
            elif (len(word) >= 10 and match.group().islower() and len(options) == 1
                  and self.frequency[options[0]] >= 3 and self.morph.word_is_known(options[0])
                  and DamerauLevenshtein.distance(word, options[0]) == 2):
                replacements[index] = options[0]
            elif (len(nearest) > 1 and len(word) >= 5 and not match.group().istitle()
                  and self.frequency[nearest[0]] >= max(30, 12 * max(self.frequency[v] for v in nearest[1:]))
                  and word not in AMBIGUOUS):
                replacements[index] = nearest[0]
            else:
                pending[index] = options

        def render(changes):
            parts = []
            start = 0
            for i, match in enumerate(matches):
                value = changes.get(i, match.group())
                if match.group().isupper():
                    value = value.upper()
                elif match.group().istitle():
                    value = value[:1].upper() + value[1:]
                parts.extend((query[start:match.start()], value))
                start = match.end()
            return "".join(parts) + query[start:]

        # An exact catalog title can resolve the last uncertain word locally.
        if len(pending) == 1:
            i, options = next(iter(pending.items()))
            titles = [v for v in options if title_matches(render({**replacements, i: v}))]
            if len(titles) == 1:
                replacements[i] = titles[0]
                pending.clear()

        decisions = router.spelling_choices(render(replacements), pending, report) if pending else {}
        suggestions = {}
        for i, options in pending.items():
            decision = decisions.get(i)
            if decision is None:
                continue
            action, values = decision
            if action == "correct":
                replacements[i] = values[0]
                if len(values) > 1:
                    suggestions[i] = values[1:]
            elif action == "ask":
                questions[i] = values

        effective = render(replacements)
        if questions:
            i, options = next(iter(questions.items()))
            original = matches[i].group()
            choices = [{"label": v, "query": render({**replacements, i: v})} for v in options]
            if not any(choice["query"] == effective for choice in choices):
                choices.append({"label": f"Оставить «{original}»", "query": effective})
            return effective, {"strategy": "Уточнение написания", "items": [], "wordIndex": i,
                               "message": f"Какой вариант вы имели в виду под «{original}»?", "choices": choices}
        info = {}
        if effective != query:
            info["correctedQuery"] = effective
            if suggestions:
                info["spellingSuggestions"] = [
                    {"query": render({**replacements, i: v}), "wordIndex": i}
                    for i, options in suggestions.items() for v in options
                ]
        return effective, info
