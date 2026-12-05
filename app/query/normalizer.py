"""Multilingual query normalization, language detection, synonym mapping, and fuzzy spell correction."""

from dataclasses import dataclass, field
import difflib
import re
from typing import Any

from app.database.schema import SchemaCatalog

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u0900-\u097F]+")

_HINGLISH_MARKERS = {
    "kitne",
    "kitni",
    "kitna",
    "hain",
    "hai",
    "jile",
    "jila",
    "zila",
    "zilla",
    "sabse",
    "jyada",
    "zyada",
    "kam",
    "batao",
    "bataiye",
    "dikhao",
    "dikha",
    "kaha",
    "kahan",
    "kaun",
    "kon",
    "kya",
    "ke",
    "ki",
    "ka",
    "ko",
    "mein",
    "se",
    "aur",
    "tulna",
    "karo",
    "bhasha",
    "khabar",
    "khabre",
    "samachar",
    "chahiye",
    "iska",
    "iski",
    "iske",
    "unme",
    "usme",
    "waha",
    "wahan",
    "aaj",
    "kal",
    "namaste",
    "namaskar",
    "shukriya",
    "dhanyavad",
    "bada",
    "chhota",
    "puri",
    "poori",
    "jankari",
}

_ABBREVIATION_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bu\.?k\.?\b", re.IGNORECASE), "uttarakhand"),
    (re.compile(r"\buttrakhand\b|\buttaranchal\b", re.IGNORECASE), "uttarakhand"),
    (re.compile(r"\bus\s*nagar\b|\bu\.?s\.?\s*nagar\b|\budhamsingh\s*nagar\b", re.IGNORECASE), "udham singh nagar"),
    (re.compile(r"\bddun\b", re.IGNORECASE), "dehradun"),
    (re.compile(r"\bpos\b", re.IGNORECASE), "positive"),
    (re.compile(r"\bneg\b", re.IGNORECASE), "negative"),
    (re.compile(r"\beng\b", re.IGNORECASE), "english"),
    (re.compile(r"\bavg\b", re.IGNORECASE), "average"),
    (re.compile(r"\bnd\b", re.IGNORECASE), "and"),
    (re.compile(r"\bfrm\b", re.IGNORECASE), "from"),
    (re.compile(r"\bgovt\b", re.IGNORECASE), "government"),
    (re.compile(r"\binfo\b", re.IGNORECASE), "information"),
    (re.compile(r"\bdistt?\b", re.IGNORECASE), "district"),
    (re.compile(r"\bkya\s+h\b", re.IGNORECASE), "kya hai"),
)

# Multilingual district & location aliases (Hindi + Hinglish + alternate spellings)
_DISTRICT_ALIASES: dict[str, tuple[str, ...]] = {
    "Dehradun": ("dehradun", "dehradoon", "dehradhun", "ddun", "देहरादून"),
    "Champawat": ("champawat", "chmapawat", "champavat", "चंपावत", "चम्पावत"),
    "Nainital": ("nainital", "nainitaal", "नैनीताल"),
    "Pithoragarh": ("pithoragarh", "pithoragadh", "पिथौरागढ़", "पिथौरागढ"),
    "Chamoli": ("chamoli", "chamauli", "चमोली"),
    "Haridwar": ("haridwar", "hardwar", "हरिद्वार"),
    "Udham Singh Nagar": ("udham singh nagar", "udhamsingh nagar", "us nagar", "उधम सिंह नगर", "ऊधम सिंह नगर"),
    "Bageshwar": ("bageshwar", "bageswar", "बागेश्वर"),
    "Tehri Garhwal": ("tehri garhwal", "tehri", "टिहरी गढ़वाल", "टिहरी"),
    "Uttarkashi": ("uttarkashi", "uttar kashi", "उत्तरकाशी"),
    "Rudraprayag": ("rudraprayag", "rudrapryag", "रुद्रप्रयाग"),
    "Almora": ("almora", "almorah", "अल्मोड़ा", "अल्मोडा"),
    "Pauri Garhwal": ("pauri garhwal", "pauri", "पौड़ी गढ़वाल", "पौड़ी"),
}

_ASPECT_ALIASES: dict[str, tuple[str, ...]] = {
    "politics_governance": (
        "politics", "political", "governance", "government", "govt", "minister",
        "chief minister", "dhami", "cabinet", "election", "policy", "sarkar",
        "सरकार", "राजनीति", "मुख्यमंत्री", "धामी",
    ),
    "protest_agitation": (
        "protest", "protests", "agitation", "dharna", "strike", "rally",
        "demonstration", "andolan", "विरोध", "प्रदर्शन", "आंदोलन", "धरना", "हड़ताल",
    ),
    "health_education": (
        "health", "hospital", "medical", "doctor", "education", "school",
        "college", "university", "student", "students", "swasthya", "shiksha",
        "स्वास्थ्य", "शिक्षा", "अस्पताल", "स्कूल", "कॉलेज",
    ),
    "infrastructure": (
        "infrastructure", "road", "roads", "highway", "bridge", "tunnel",
        "construction", "electricity", "water supply", "railway", "sadak", "pul",
        "सड़क", "हाईवे", "पुल", "सुरंग", "निर्माण",
    ),
    "environment_disaster": (
        "environment", "disaster", "disasters", "flood", "floods", "landslide",
        "landslides", "cloudburst", "rain", "rainfall", "weather", "earthquake",
        "forest", "leopard", "wildlife", "aapda", "barish", "bhuskhalan", "hadso", "hadsa",
        "आपदा", "हादसा", "हादसों", "भूस्खलन", "बाढ़", "बारिश", "मौसम",
    ),
    "tourism_religion": (
        "tourism", "tourist", "pilgrimage", "chardham", "char dham", "yatra",
        "kedarnath", "badrinath", "temple", "mandir", "paryatan",
        "पर्यटन", "तीर्थ", "यात्रा", "केदारनाथ", "बद्रीनाथ", "मंदिर",
    ),
    "investigation_justice": (
        "investigation", "justice", "police", "crime", "court", "arrest",
        "arrested", "fir", "murder", "accident", "case", "jaanch", "kanoon",
        "पुलिस", "जांच", "न्याय", "गिरफ्तार", "अपराध", "अदालत", "दुर्घटना",
    ),
    "recruitment_jobs": (
        "recruitment", "job", "jobs", "employment", "vacancy", "vacancies",
        "bharti", "rozgar", "uksssc", "ukpsc", "नौकरी", "भर्ती", "रोजगार",
    ),
    "exam_paper_leak": (
        "paper leak", "paperleak", "exam leak", "exam scam", "cheating", "nakal",
        "पेपर लीक", "परीक्षा",
    ),
    "migration_demography": (
        "migration", "demography", "palayan", "पलायन",
    ),
}

_SENTIMENT_ALIASES: dict[str, tuple[str, ...]] = {
    "positive": ("positive", "favorable", "sakaratmak", "सकारात्मक", "अच्छी"),
    "negative": ("negative", "adverse", "nakaratmak", "नकारात्मक", "बुरी"),
    "neutral": ("neutral", "tatasth", "तटस्थ"),
}

_LANGUAGE_ALIASES: dict[str, tuple[str, ...]] = {
    "hi": ("hindi", "angrezi nahi", "हिंदी", "हिन्दी"),
    "en": ("english", "angrezi", "अंग्रेजी"),
}

_QUERY_SPELL_VOCAB = {
    "articles", "article", "district", "districts", "publisher", "publishers",
    "sentiment", "sentiments", "language", "languages", "uttarakhand",
    "positive", "negative", "neutral", "compare", "comparison", "difference",
    "highest", "lowest", "largest", "smallest", "average", "total", "count",
    "summary", "complete", "information", "population", "infrastructure",
    "environment", "disaster", "protest", "agitation", "politics", "governance",
    "tourism", "religion", "recruitment", "education", "health", "investigation",
    "justice", "migration", "demography", "english", "hindi", "published",
    "august", "september", "october", "november", "july", "between", "breakdown",
    "distribution", "mention", "mentions", "word", "score", "database", "tables",
}


@dataclass(frozen=True)
class NormalizationResult:
    """Normalized query representation with detected language and spelling fixes."""

    language: str
    canonical_text: str
    tokens: tuple[str, ...]
    corrections: dict[str, str] = field(default_factory=dict)


def detect_language(text: str) -> str:
    """Classify query language into 'hi', 'hinglish', 'mixed', or 'en'."""
    has_devanagari = bool(_DEVANAGARI_RE.search(text))
    latin_tokens = [tok.lower() for tok in re.findall(r"[A-Za-z]+", text)]
    if has_devanagari:
        return "mixed" if len(latin_tokens) >= 2 else "hi"

    hinglish_hits = sum(1 for tok in latin_tokens if tok in _HINGLISH_MARKERS)
    if hinglish_hits >= 1:
        return "hinglish"
    return "en"


def build_schema_entity_index(catalog: SchemaCatalog | None) -> dict[str, Any]:
    """Build dynamic alias maps and fuzzy-spell vocabulary from SchemaCatalog."""
    vocab = set(_QUERY_SPELL_VOCAB)
    column_values: dict[str, dict[str, list[str]]] = {}

    if catalog is not None:
        for table in catalog.tables:
            vocab.add(table.name.lower())
            for col in table.columns:
                vocab.add(col.name.lower())
                if not col.distinct_values:
                    continue
                val_map: dict[str, list[str]] = {}
                for raw_val in col.distinct_values:
                    canonical = str(raw_val).strip()
                    if not canonical:
                        continue
                    aliases: list[str] = [canonical.lower()]
                    for sub in re.findall(r"[A-Za-z]{3,}", canonical.lower()):
                        vocab.add(sub)
                    if col.name.lower() == "districts" and canonical in _DISTRICT_ALIASES:
                        aliases.extend(_DISTRICT_ALIASES[canonical])
                    elif col.name.lower() == "aspects" and canonical in _ASPECT_ALIASES:
                        aliases.extend(_ASPECT_ALIASES[canonical])
                    elif col.name.lower() == "sentiment_label" and canonical in _SENTIMENT_ALIASES:
                        aliases.extend(_SENTIMENT_ALIASES[canonical])
                    elif col.name.lower() == "language" and canonical in _LANGUAGE_ALIASES:
                        aliases.extend(_LANGUAGE_ALIASES[canonical])
                    val_map[canonical] = list(dict.fromkeys(aliases))
                if val_map:
                    column_values[col.name] = val_map

    # Ensure core bilingual domain aliases still work when no SchemaCatalog is attached
    if "districts" not in column_values:
        column_values["districts"] = {k: list(v) for k, v in _DISTRICT_ALIASES.items()}
    if "aspects" not in column_values:
        column_values["aspects"] = {k: list(v) for k, v in _ASPECT_ALIASES.items()}
    if "sentiment_label" not in column_values:
        column_values["sentiment_label"] = {k: list(v) for k, v in _SENTIMENT_ALIASES.items()}
    if "language" not in column_values:
        column_values["language"] = {k: list(v) for k, v in _LANGUAGE_ALIASES.items()}

    for alias_dict in (_DISTRICT_ALIASES, _ASPECT_ALIASES, _SENTIMENT_ALIASES):
        for canonical, alias_list in alias_dict.items():
            for alias in alias_list:
                if alias.isascii() and " " not in alias and len(alias) >= 4:
                    vocab.add(alias.lower())

    return {
        "vocab": sorted(vocab),
        "column_values": column_values,
    }


def normalize_and_correct(
    text: str,
    *,
    entity_index: dict[str, Any] | None = None,
) -> NormalizationResult:
    """Normalize abbreviations/Hinglish/typos while preserving original query intent."""
    language = detect_language(text)
    expanded = text.strip()
    for pattern, replacement in _ABBREVIATION_MAP:
        expanded = pattern.sub(replacement, expanded)

    lowered = expanded.lower()
    vocab: list[str] = (entity_index or {}).get("vocab") or sorted(_QUERY_SPELL_VOCAB)
    vocab_set = set(vocab)
    skip_fuzzy = _HINGLISH_MARKERS | {
        "the", "and", "for", "are", "was", "were", "with", "that", "this",
        "from", "have", "has", "does", "what", "which", "when", "where", "who",
        "how", "many", "much", "more", "most", "show", "give", "find", "tell",
        "about", "them", "they", "their", "there", "here", "only", "also",
        "into", "over", "than", "then", "your", "name", "names", "list",
        "orders", "placed", "customer", "revenue", "total", "stock", "market",
        "prices", "motors", "coverage", "martian", "spaceports", "pluto",
        "happenings", "interesting", "something", "local",
    }

    tokens = _WORD_TOKEN_RE.findall(lowered)
    corrected_tokens: list[str] = []
    corrections: dict[str, str] = {}

    for tok in tokens:
        if (
            tok.isascii()
            and tok.isalpha()
            and len(tok) >= 5
            and tok not in vocab_set
            and tok not in skip_fuzzy
        ):
            matches = difflib.get_close_matches(tok, vocab, n=1, cutoff=0.82)
            if matches and matches[0] != tok:
                corrections[tok] = matches[0]
                corrected_tokens.append(matches[0])
                continue
        corrected_tokens.append(tok)

    canonical_text = lowered
    for wrong, right in corrections.items():
        canonical_text = re.sub(rf"\b{re.escape(wrong)}\b", right, canonical_text)

    return NormalizationResult(
        language=language,
        canonical_text=canonical_text,
        tokens=tuple(corrected_tokens),
        corrections=corrections,
    )
