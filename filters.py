import re
from functools import lru_cache

from snowballstemmer import stemmer
from threading import local

_thread = local()
@lru_cache(maxsize=60000)
def root(word):
    if not hasattr(_thread, "stemmer"):
        _thread.stemmer = stemmer("russian")
    return _thread.stemmer.stemWord(word)

def norm(s):
    return s.casefold().replace("ё","е")

def words(s):
    return {root(w) for w in re.findall(r"[а-яa-z0-9]+", norm(s))}

STOP = words("я найди покажи посоветуй подбери хочу посмотреть пожалуйста кино что нибудь мне где как для с на в о об от про у по к из и а который чтобы есть очень помню какой какие пожалуйста посоветовать найди смотреть хочется что-нибудь чтонибудь бы чтобы мне деталь фильмец год года годов выпуска вечером вечер на под настроение атмосферой атмосферный история про то что-нибудь")
CREDIT_ROLES = {"actors": "В ролях", "directors": "Режиссёр"}
SOURCE_KIND = r"(?:произведени|книг|роман|повест|рассказ|сказк|пьес|поэм|комикс)\w*"
ADAPTATION_SOURCE = re.compile(
    rf"(?i:\b(?:по|на\s+основе)\s+(?:мотивам|(?:одноим[её]нн\w*\s+)?{SOURCE_KIND})\s+)(?=\S)"
    rf"|(?i:\bэкранизаци\w*\s+(?:одноим[её]нн\w*\s+)?)(?=(?i:{SOURCE_KIND})\b|[«\"А-ЯЁA-Z])"
)
RULES = {
    "genres": {
        "комеди": ["Комедии","Комедия","Комедийные"], "мелодрам":["Мелодрамы","Мелодрама"],
        "драм":["Драмы","Драма"], "боевик":["Боевики","Боевик"], "детектив":["Детективы","Детектив"],
        "триллер":["Триллеры"], "ужас":["Ужасы"], "фантастик":["Фантастика"], "фэнтези":["Фэнтези"],
        "приключен":["Приключения"], "семейн":["Семейные","Для всей семьи"], "историческ":["Исторические"],
        "военный фильм":["Военные","Военный"], "аниме":["Аниме","Аниме / Дунхуа"], "документальн":["Документальные"],
        r"детск\w*\s+пес(?:н|е)":["Детские песни"], "детск":["Детское","Для детей"],
        r"для\s+детей":["Детское","Для детей"], "мюзикл":["Мюзикл"],
        "музыкальн":["Музыкальные","Музыка","Мюзикл"], "экранизаци":["Экранизации"]},
    "production_countries": {
        "канад":["Канада"], "австрали":["Австралия"], "индийск":["Индия"], "инди":["Индия"],
        "бразил":["Бразилия"], "мексик":["Мексика"], "казах":["Казахстан"], "белорус":["Беларусь"],
        "южная корея":["Южная Корея"], "южной кореи":["Южная Корея"],
        "франц":["Франция"], "американск":["США"], "сша":["США"], "российск":["Россия"],
        "росси":["Россия"], "советск":["СССР"], "ссср":["СССР"], "япон":["Япония"],
        "южнокорейск":["Южная Корея"], "турецк":["Турция"], "турци":["Турция"],
        "италь":["Италия"], "итали":["Италия"], "китай":["Китай"], "немецк":["Германия"],
        "германи":["Германия"], "британ":["Великобритания"], "испан":["Испания"]},
    "categories":{"мульт":["Мультфильмы"], "сериал":["Сериалы"], "фильм":["Фильмы"]},
    "moods":{"уютн":["уютное"],"добр":["доброе"],"весел":["весёлое"],"трогательн":["трогательное"],
             "мрачн":["мрачное"],"ностальги":["ностальгическое"],"страшн":["страшное"],
             "вдохновля":["вдохновляющее"], "грустн":["грустное"],"захватыва":["захватывающее"]}
}

def genre_values(values, vocabulary):
    """Resolve variants and aliases to the labels actually available in this catalog."""
    labels = {norm(label): label for label in vocabulary}
    resolved = []
    for value in values:
        if not isinstance(value, str):
            return ()
        name = " ".join(norm(value).split())
        variants = next((variants for prefix, variants in RULES["genres"].items()
                         if re.fullmatch(prefix + r"\w*", name) or name in map(norm, variants)), ())
        if not variants and name in labels:
            variants = (labels[name],)
        matches = [label for label in variants if label in vocabulary]
        if not matches:
            return ()
        resolved.extend(matches)
    return tuple(dict.fromkeys(resolved))


def adaptation_query(query):
    source = ADAPTATION_SOURCE.search(query)
    return query[source.start():].strip() if source else ""


def requires_genre(query):
    text = norm(query)
    if re.search(r"\b(?:в жанре|по жанру)\b", text):
        return True
    return any(re.search(r"\b(?:только|исключительно|обязательно)\s+" + prefix + r"\w*", text)
               for prefix in RULES["genres"])


def parse(query,person_rules=(),catalog_fields=None):
    rest = re.sub(r"^(?:мне\s+)?нуж(?:на|но|ны|ен)\b", " ", norm(query))
    plot_clause = ""
    markers = (re.search(r"\b(?:про|где|в котором|в которой|в которых|о том[, ]+как)\b",rest),
               ADAPTATION_SOURCE.search(rest))
    marker = min((m for m in markers if m), key=lambda m: m.start(), default=None)
    if marker:
        rest,plot_clause = rest[:marker.start()],rest[marker.start():]
    # Remove presentation requests only outside the plot clause.
    rest = re.sub(r"\bтоп[\s-]*(?:5|пять)\b|\b(?:лучш(?:ие|их|ую|ий|ая|ее)|самые рейтинговые|подборк[ауи]|в жанре|по жанру|страна производства|производства|из каталога)\b", " ", rest)
    rules = list(person_rules)
    def extract(pattern, factory):
        nonlocal rest
        def add(m):
            rules.append(factory(m))
            return " "
        rest = re.sub(pattern, add, rest)
    extract(r"\b(?:с|от)\s+(\d{4})\s*(?:года?\s*)?(?:по|до)\s+(\d{4})\b",lambda m:("years","range",(int(m[1]),int(m[2]))))
    extract(r"\bрейтинг(?:ом)?\s+(?:иви\s+)?(\d+(?:[.,]\d+)?)\s*(?:\+|и\s+(?:выше|больше))",lambda m:("rating",">=",float(m[1].replace(",","."))))
    extract(r"\b(до|после|раньше|позже|с|от)\s+(\d{4})\b",
            lambda m: ("years",{"до":"<","раньше":"<","после":">","позже":">","с":">=","от":">="}[m[1]],int(m[2])))
    extract(r"\b(\d{4})\s*[-–—]\s*(\d{4})\b",lambda m:("years","range",(int(m[1]),int(m[2]))))
    extract(r"\b(\d{4})\b",lambda m:("years","=",int(m[1])))
    extract(r"\b(?:до|не более|не дольше)\s+(\d+)\s*мин\w*",lambda m:("runtime","<=",int(m[1])))
    extract(r"\b(?:до\s+)?(0|6|12|16|18)\s*\+",lambda m:("age","<=" if m[0].startswith("до") else "=",int(m[1])))
    extract(r"\b(?:рейтинг(?:ом)?\s+(?:иви\s+)?)(от|выше|больше|не ниже)\s*(\d+(?:[.,]\d+)?)",lambda m:("rating",">" if m[1] in ("выше","больше") else ">=",float(m[2].replace(",","."))))
    # In a short catalog request the standalone neuter adjective can specify origin.
    # Preserve the text of plot clauses and phrases such as "русское слово".
    if re.search(r"\bрусское(?=\s*(?:$|кино\b|[,;]))", rest) and len(words(rest)-STOP)<=4:
        extract(r"\bрусское(?=\s*(?:$|кино\b|[,;]))",lambda m:("production_countries","include",["Россия"]))
    catalog_context = any(re.search(r"\b"+prefix+r"\w*",rest) for field in ("categories","genres") for prefix in RULES[field])
    for field, mapping in RULES.items():
        if field=="production_countries" and not catalog_context and len(words(rest)-STOP)>2:
            # In narrative queries a country can describe a character or team.
            continue
        for prefix, vals in mapping.items():
            extract(r"\b(?:(без|не|кроме)\s+)?"+prefix+r"\w*",
                    lambda m: (field,"exclude" if m[1] else "include",vals))
    if catalog_fields is not None:
        rest = catalog_fields.extract(rest,rules)
    rest = rest + " " + plot_clause
    unclear = bool(re.search(r"\b(без|не|кроме|или|либо)\b",rest))
    terms = words(rest) - STOP
    residual = " ".join(w for w in rest.split() if words(w) - STOP)
    return rules, terms, unclear, residual

def compare(n, op, v):
    if op=="range": return v[0]<=n<=v[1]
    return {"<":n<v,">":n>v,"=":n==v,">=":n>=v,"<=":n<=v}[op]

def reasons(row,rules):
    result=[]
    for field,op,value in rules:
        if field in CREDIT_ROLES or field == "people":
            roles = CREDIT_ROLES if field == "people" else (field,)
            matched = [(role, name) for role in roles for name in value if name in row[role]]
            if not any(row[role] for role in roles) or bool(matched) != (op == "include"):
                return None
            result.extend([f"{CREDIT_ROLES[role]} · {name}" for role, name in matched] or ["Исключено: " + value[0]])
        elif field in RULES or field in ("audio_tracks","subtitles"):
            present=row[field]
            if field == "genres" and "Для детей" in row["categories"]:
                # The same catalog label is stored as a category on some children's works.
                present = (*present, "Для детей")
            overlap=[v for v in value if v in present]
            if not present or bool(overlap)!=(op=="include"):return None
            if field=="moods":
                evidence=row["mood_evidence"].get(value[0],[])
                if op=="include" and evidence:
                    result.append("Подборка Иви «"+evidence[0]+"»")
                    continue
            result.append(({"audio_tracks":"Аудиодорожка · ","subtitles":"Субтитры · "}.get(field,"")+overlap[0]) if overlap else "Без жанра «"+value[0]+"»" if field=="genres" else "Исключено: "+value[0])
        else:
            values=row[field] if field=="years" else [row[field]]
            matched=[n for n in values if n is not None and compare(n,op,value)]
            if not matched:return None
            result.append(str(matched[0])+{"runtime":" мин","age":"+","years":" г.","rating":" на Иви","episode_runtime_minutes":" мин/серия","episode_count":" эп.","season_count":" сез."}[field])
    return result

