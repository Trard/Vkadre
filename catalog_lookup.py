import re
from collections import defaultdict
from functools import lru_cache

from filters import CREDIT_ROLES, norm


NAME_WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")
NAME_JOIN = re.compile(r"[\s,«»\"“”]*(?:(?:и|вместе\s+с|а\s+также)[\s,«»\"“”]+)?", re.I)
DIRECTOR = r"режисс[её]р(?:а|ом|у|ы|ов|ами)?|постановщик(?:а|ом|и|ов)?"
ACTOR = r"акт[её]р(?:а|ом|у|ы|ов|ами)?|актрис(?:а|ы|ой|у)?"
PLAYING = r"(?:играл|сыграл|поиграл)(?:а|и)?|игра(?:ет|ют)"
ACTING = rf"снимал(?:ся|ась|ись)|снял(?:ся|ась|ись)|снима(?:ется|ются)|{PLAYING}"
EXPLICIT_CREDIT = re.compile(rf"\b(?:{DIRECTOR}|{ACTOR}|в\s+ролях|с\s+участием)\b", re.I)
PLAYING_CUE = re.compile(rf"\b(?:{PLAYING})\b", re.I)
DIRECTING = r"снял(?:а|и)?|снимал(?:а|и)?|снят(?:ый|ая|ые|о)?|поставил(?:а|и)?"
ROLE_BEFORE = re.compile(
    rf"\b(?:(?P<directors>{DIRECTOR}|{DIRECTING})|"
    rf"(?P<actors>с(?:\s+участием(?:\s+(?:{ACTOR}))?|\s+(?:{ACTOR}))?|в\s+ролях|{ACTOR}|{ACTING})|"
    r"(?P<people>участвовал(?:а|и)?|работал(?:а|и)?))(?:\s+ли)?[\s:—–«\"“]*$", re.I,
)
ROLE_AFTER = re.compile(
    rf"^[\s«»\"“”]*(?:(?:оба|обе|вместе)\s+)*(?:(?P<actors>{ACTING})|(?P<directors>{DIRECTING})|"
    r"(?P<people>участвовал(?:а|и)?|работал(?:а|и)?))\b", re.I,
)
STORY_MARKER = re.compile(r"\b(?:про|где|в\s+котор(?:ом|ой|ых)|о\s+том[, ]+как)\b", re.I)
RELATIVE = re.compile(r"(?:где|в\s+котор(?:ом|ой|ых))", re.I)
CATALOG_WITH = re.compile(
    r"\b(?:фильм|сериал|мультфильм|кино)\w*(?:\s+\d{4}(?:\s+года?)?)?[\s,]*$", re.I,
)
SINGLE_CREDIT_END = re.compile(
    r'^[\s»"”]*(?:$|[,.!?;:]|(?:в\s+)?\d{4}\b|'
    r'(?:вместе|совместно|одновременно|выш\w*|где|котор\w*)\b)', re.I,
)
NONPOSITIVE_CREDIT = re.compile(r'\b(?:не|без|кроме|или|либо)[\s,«»"“”]*$', re.I)
ALTERNATIVE = re.compile(r"^[\s,«»\"“”]*(?:или|либо)\b", re.I)
CREDIT_WORDS = re.compile(
    r"\b(?:вместе|совместн(?:о|ый|ая|ое|ые|ых)|одновременно|оба|обе|"
    r"общ(?:ий|ая|ие|их)|(?:есть\s+ли)|в\s+одном(?=\s+(?:фильме|сериале|мультфильме)\b)|"
    r"работ(?:а|у|ы)|пересечени(?:е|я)|фильмографи(?:я|ю|и|й)|в\s+как(?:ом|ой|их)(?:\s+именно)?|"
    r"назови(?:те)?|название|называ(?:ется|ются)|"
    r"подскаж(?:и|ите)|вспомн(?:ить|и|ите)|выш(?:ел|ла|ли|едш(?:ий|ая|ие|их))(?:\s+в\s+прокат)?|"
    r"(?<=\d )г(?=\.|\s|$))\b", re.I,
)


class CatalogLookup:
    def __init__(self, rows, morph):
        self.morph = morph
        self.titles = {}
        self.names_by_first = defaultdict(set)
        self.full_name_parts = set()
        self.credits = defaultdict(lambda: defaultdict(set))
        self.credit_names = defaultdict(lambda: defaultdict(set))
        for key, row in rows.items():
            self.titles.setdefault(self.title_key(row["title"]), []).append(key)
            for role in CREDIT_ROLES:
                for name in row[role]:
                    tokens = tuple(norm(word) for word in NAME_WORD.findall(name))
                    if not tokens or (len(tokens) == 1 and not NAME_WORD.fullmatch(name.strip())):
                        continue
                    self.names_by_first[tokens[0]].add(tokens)
                    if len(tokens) > 1:
                        self.full_name_parts.update(tokens)
                    for field in (role, "people"):
                        self.credits[tokens][field].add(key)
                        self.credit_names[tokens][field].add(name)

    @staticmethod
    def title_key(text):
        return " ".join(norm(text).strip(' «»"!?').split())

    def title_matches(self, query):
        q = self.title_key(query)
        if q in self.titles:
            return self.titles[q]
        q = re.sub(r"^(?:(?:найди|покажи)\s+)(?:(?:фильм|сериал)\s+)?", "", q)
        return self.titles.get(self.title_key(q), [])

    @lru_cache(maxsize=8192)
    def name_parses(self, word):
        return tuple(self.morph.parse(word)) if re.search(r"[а-я]", word) else ()

    @lru_cache(maxsize=8192)
    def name_forms(self, word):
        return {word, *(norm(form.normal_form) for form in self.name_parses(word))}

    def common_noun(self, word):
        return any(form.is_known and form.tag.POS == "NOUN" and
                   not {"Name", "Surn", "Patr", "Geox"} & form.tag.grammemes
                   for form in self.name_parses(norm(word)))

    @lru_cache(maxsize=256)
    def match_people(self, query, *, single_credits=False):
        words = list(NAME_WORD.finditer(query))
        tokens = [norm(word[0]) for word in words]
        mentions = []
        start = 0
        while start < len(words):
            candidates = []
            for first in self.name_forms(tokens[start]):
                for name in self.names_by_first.get(first, ()):
                    if len(name) == 1:
                        if not single_credits or len(tokens[start]) < 2:
                            continue
                        # A question particle or conjunction cannot open a lowercase name.
                        if not words[start][0][0].isupper() and any(
                            form.is_known and form.tag.POS in {"PREP", "CONJ", "PRCL"}
                            for form in self.name_parses(tokens[start])
                        ):
                            continue
                    end = start + len(name)
                    if end > len(words):
                        continue
                    if any(not query[words[i - 1].end():words[i].start()].isspace() for i in range(start + 1, end)):
                        continue
                    input_tokens = tokens[start:end]
                    if all(p in self.name_forms(w) for p, w in zip(name, input_tokens)):
                        candidates.append((len(name), sum(p == w for p, w in zip(name, input_tokens)), name))
            if not candidates:
                start += 1
                continue
            length, exact, _ = max(candidates)
            matches = tuple(name for size, same, name in candidates if (size, same) == (length, exact))
            end = start + length
            mentions.append((words[start].start(), words[end - 1].end(), matches))
            start = end
        return mentions

    def extract_people(self, query, *, implicit=False, allow_explicit_empty=False):
        mentions = self.match_people(query, single_credits=True)
        rules, filmographies, pieces = [], [], []
        group_start = cursor = 0
        used_lowercase = False
        verified_mentions = 0
        for i, (_, end, _) in enumerate(mentions):
            next_start = mentions[i + 1][0] if i + 1 < len(mentions) else len(query)
            after = query[end:next_start]
            if i + 1 < len(mentions) and NAME_JOIN.fullmatch(after):
                continue
            group = mentions[group_start:i + 1]
            group_start = i + 1
            start = group[0][0]
            before = query[cursor:start]
            prefix = ROLE_BEFORE.search(before)
            suffix = ROLE_AFTER.match(after)
            start_credit = cursor + prefix.start() if prefix else start
            marker = list(STORY_MARKER.finditer(query, cursor, start_credit))
            relative = marker[-1] if marker else None
            if relative:
                adjacent = re.fullmatch(r"[\s,«»\"“”]*(?:(?:оба|обе|вместе|одновременно)\s+)?",
                                        query[relative.end():start_credit], re.I)
                if not (RELATIVE.fullmatch(relative[0]) and adjacent and (prefix or suffix)):
                    continue
                start_credit = relative.start()
            tail = after[suffix.end():] if suffix else after
            if NONPOSITIVE_CREDIT.search(query[:start_credit]) or ALTERNATIVE.match(tail):
                continue
            roles = {cue.lastgroup for cue in (prefix, suffix) if cue and cue.lastgroup != "people"}
            if len(roles) > 1 or (not implicit and not (prefix or suffix)):
                continue
            role = next(iter(roles), "people")
            mononyms = [query[left:right] for left, right, names in group if len(names[0]) == 1]
            lowercase = [word for word in mononyms if not word[0].isupper()]
            if mononyms:
                # A catalog spelling alone cannot distinguish a mononym from a plot word.
                prefix_text = before[:prefix.start()] if prefix else before
                bare_with = prefix and norm(prefix[0].strip(' :—–«"“')) == "с"
                if not (prefix or suffix) or not SINGLE_CREDIT_END.match(tail):
                    continue
                if bare_with and (relative or not CATALOG_WITH.search(prefix_text)):
                    continue
                if relative and len(group) == 1 and all(PLAYING_CUE.search(cue[0]) for cue in (prefix, suffix) if cue):
                    continue
                if any(not query[left_end:right_start].strip()
                       for (_, left_end, _), (right_start, _, _) in zip(group, group[1:])):
                    continue
                if any(len(names[0]) == 1 and not any(role in self.credits[name] for name in names)
                       for _, _, names in group):
                    continue
            matches = [tuple(name for name in names if role in self.credits[name]) or names for _, _, names in group]
            if any(len(names) != 1 for names in matches):
                continue
            cues = tuple(cue[0] for cue in (prefix, suffix) if cue)
            weak_story_cue = relative is not None and all(PLAYING_CUE.search(cue) for cue in cues)
            common = {norm(word) for word in lowercase if self.common_noun(word)}
            fragments = {name[0] for (left, right, _), (name,) in zip(group, matches)
                         if len(name) == 1 and name[0] in self.full_name_parts
                         and query[left:right] in lowercase}
            if lowercase and (common or fragments):
                explicit_role = any(EXPLICIT_CREDIT.search(cue) for cue in cues)
                distinct_names = {name for (name,) in matches}
                independent_credit = any(
                    len(name) > 1 or (name[0] not in fragments and norm(query[left:right]) not in common)
                    for (left, right, _), (name,) in zip(group, matches)
                )
                shared_credit = len(distinct_names) > 1 and independent_credit and not weak_story_cue
                if not shared_credit and (fragments or not explicit_role):
                    continue
            used_lowercase = used_lowercase or bool(lowercase)
            if allow_explicit_empty and cues and not weak_story_cue and all(
                role in self.credits[name] and (len(name) > 1 or name[0] not in self.full_name_parts)
                for (name,) in matches
            ) and not any(self.common_noun(word) for word in mononyms):
                verified_mentions += len(group)
            for (name,) in matches:
                fields = self.credit_names[name]
                values = tuple(sorted(fields.get(role) or fields["people"]))
                rule = (role, "include", values)
                if rule not in rules:
                    rules.append(rule)
                    filmographies.append(self.credits[name].get(role, set()))
            pieces.append(query[cursor:start_credit])
            cursor = end + (suffix.end() if suffix else 0)
        if not filmographies:
            return query, (), None
        works = set.intersection(*filmographies)
        if not works:
            if allow_explicit_empty:
                # The absence of shared credits cannot resolve an ambiguous name or role.
                if len(rules) < 2 or verified_mentions != len(mentions):
                    return query, (), None
            elif used_lowercase:
                return query, (), None
        pieces.append(query[cursor:])
        residual = " ".join(pieces)
        # Strip only catalog wording before the remaining plot description, if any.
        marker = STORY_MARKER.search(residual)
        split = marker.start() if marker else len(residual)
        residual = CREDIT_WORDS.sub(" ", residual[:split]) + residual[split:]
        return residual, tuple(rules), works
