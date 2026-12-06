"""Recognize explicit catalog queries before sending them to any model."""
import re

SCENE = re.compile(
    r"\b(?:порн\w*|эротик\w*|эротическ\w*|секс(?:а|ом|е)?|секс[- ]?сцен\w*|"
    r"сексуальн\w*\s+(?:сцен|контакт|отношени)\w*|интим(?:а|ом)?|"
    r"(?:интимн|постельн|откровенн)\w*\s+сцен\w*|сцен\w*\s+(?:интим\w*|близости|секса)|"
    r"обнаж[её]нк\w*|нагота|сиськ\w*|сисек|жоп\w*|х(?:уй|уя|уем|уём|уе|ю|уи)|"
    r"пизд\w*|еб(?:ать|ля|аться)|трах(?:аться|ают\w*|ал\w*)|porn\w*|sex(?:ual)?|nude)\b",
    re.I,
)
SLANG = re.compile(r"\b(?:порн\w*|сиськ\w*|сисек|жоп\w*|х(?:уй|уя|уем|уём|уе|ю|уи)|пизд\w*)\b", re.I)


def scene_query(query):
    if not SCENE.search(query):
        return None
    if SLANG.search(query):
        # Keep locations, catalog filters and other details outside the slang.
        return " ".join(SLANG.sub(" ", query).split()) + " интимная сцена"
    return re.sub(r"\b(?:постельн|интимн|сексуальн)\w*\s+сцен\w*\b", "интимная сцена", query, flags=re.I)
