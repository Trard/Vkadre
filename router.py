"""Recognize catalog field values and their inflections in the metadata clause."""
from collections import defaultdict
import re

from filters import genre_values, norm, STOP, words

FIELDS = ("categories", "production_countries", "genres", "moods")


class CatalogFields:
    def __init__(self, rows, morph):
        self.by_form = defaultdict(dict)
        for field in FIELDS:
            values = {v for row in rows for v in row[field] if v and v != "Unknown"}
            if field == "genres":
                self.genre_labels = values
            for value in sorted(values):
                text = norm(value)
                forms = {text}
                if text.isalpha():
                    forms.update(norm(p.word) for p in morph.parse(text)[0].lexeme)
                for form in forms:
                    self.by_form[form].setdefault(field, []).append(value)
        names = sorted(self.by_form, key=len, reverse=True)
        self.pattern = re.compile(r"(?<!\w)(?:(без|не|кроме)\s+)?(" +
                                  "|".join(map(re.escape,names)) + r")(?!\w)")

    def extract(self, clause, rules):
        matches = list(self.pattern.finditer(clause))
        remaining = self.pattern.sub(" ", clause)
        narrative = bool(words(remaining) - STOP)
        def take(match):
            fields = self.by_form[match[2]]
            field = next(f for f in FIELDS if f in fields)
            # A country or adjective in a story can describe a character.
            if narrative and field=="production_countries" and not any(
                "categories" in self.by_form[m[2]] or "genres" in self.by_form[m[2]] for m in matches
            ) and not any(r[0] in ("categories","genres") for r in rules):
                return match[0]
            values = genre_values(fields[field], self.genre_labels) if field == "genres" else fields[field]
            rules.append((field,"exclude" if match[1] else "include",values))
            return " "
        return self.pattern.sub(take,clause)
