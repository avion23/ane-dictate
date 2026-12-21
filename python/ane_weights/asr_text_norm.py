"""Pure-stdlib ASR text normalization, EN/EU canonical ITN expansion, OpenASR folding, and hesitation rules."""

from __future__ import annotations

import functools
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

ALL_PUNCT_MARKS: tuple[str, ...] = (".", ",", "?", "!")
SUPPORTED_NORM_LANGUAGES: frozenset[str] = frozenset(
    {"en", "de", "fr", "es", "it", "nl", "de+en", "detect", "multi", "none"}
)

_CHAR_FOLD = str.maketrans(
    {
        "\u2019": "'",
        "\u2018": "'",
        "\u02bc": "'",
        "`": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }
)
_NON_WORD_RE = re.compile(r"[^\w\s']|_")

_UNCONDITIONAL_TITLES: dict[str, str] = {
    "mr": "mister",
    "mrs": "missus",
    "dr": "doctor",
    "prof": "professor",
    "st": "saint",
}
_DOTTED_TITLES: dict[str, str] = {
    **_UNCONDITIONAL_TITLES,
    "capt": "captain",
    "lt": "lieutenant",
    "sgt": "sergeant",
    "rev": "reverend",
    "jr": "junior",
    "sr": "senior",
}
_CONTRACTIONS: dict[str, str] = {
    "can't": "can not",
    "cannot": "can not",
    "won't": "will not",
    "shan't": "shall not",
    "let's": "let us",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "i've": "i have",
    "you've": "you have",
    "we've": "we have",
    "they've": "they have",
    "i'll": "i will",
    "you'll": "you will",
    "he'll": "he will",
    "she'll": "she will",
    "it'll": "it will",
    "we'll": "we will",
    "they'll": "they will",
}
_SPELLING_EQUIV: dict[str, str] = {
    "ok": "okay",
    "recognising": "recognizing",
    "recognise": "recognize",
    "colour": "color",
    "behaviour": "behavior",
    "favour": "favor",
    "honour": "honor",
    "humour": "humor",
    "labour": "labor",
    "neighbour": "neighbor",
    "centre": "center",
    "theatre": "theater",
    "defence": "defense",
    "offence": "offense",
    "travelled": "traveled",
    "travelling": "traveling",
    "cancelled": "canceled",
    "cancelling": "canceling",
    # Unit symbols an ITN writes for the spoken unit (``200 Hz`` is "two hundred hertz").
    "hz": "hertz",
    "khz": "kilohertz",
    "mhz": "megahertz",
}
_DOTTED_TITLE_RE = re.compile(r"\b(" + "|".join(_DOTTED_TITLES) + r")\.('s)?(?!\w)")
_TITLE_DOT_RE = re.compile(r"\b(" + "|".join(_DOTTED_TITLES) + r")\.", re.IGNORECASE)

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
).split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_SCALES = ((10**9, "billion"), (10**6, "million"), (10**3, "thousand"))
_CARDINAL_LIMIT = 10**12
_IRREGULAR_ORDINALS = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
# [$]integer[.fraction][ordinal suffix | %], where the integer is plain digits or 3-digit comma groups. A number
# glued to letters (``5kg``, ``1990s``) is left as written.
_NUMBER_RE = re.compile(r"(?<!\w)([\$€£])?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(st|nd|rd|th|%)?(?!\w)")
_DOLLAR_SCALE_RE = re.compile(
    r"([\$€£])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s+(thousand|million|billion|trillion)\b", re.IGNORECASE
)
# ``a.m.`` / ``p.m.`` are the same word as ``AM`` / ``PM``; a unit glued to its number (``8am``, ``16kHz``) is split.
_MERIDIEM_RE = re.compile(r"(?<![^\W\d_])(?<!\.)([ap])\.m\.?(?!\w)")
_GLUED_UNIT_RE = re.compile(r"(?<=\d)(?=(?:[ap]m|[km]?hz)(?!\w))")

# A reference token whose exact spelling carries the meaning: it holds a digit, an underscore or slash, an inner
# hyphen or (in text that is not all capitals) an acronym of two capitals in a row, or it is one of TECHNICAL_TERMS.
_TECH_SHAPE_RE = re.compile(r"\d|[_/]|(?<=\w)-(?=\w)")
_ACRONYM_RE = re.compile(r"[A-Z]{2}")
_EDGE_PUNCT = ".,;:!?\"'()[]{}"
TECHNICAL_TERMS: frozenset[str] = frozenset(
    """
    acoustic aliasing allocation allocations assembly async bitrate boolean buffer buffers cache callback callbacks
    calibration checkpoint checksum checksums codec compiler convolution covariance decoder dequantization
    deterministic embedding encoder finiteness firmware gradient heap inference kernel kilohertz latency logits
    manifest mutex neural normalization pipeline polyphase preprocessing quantization quantized queue queues resampling
    runtime safetensors sampler softmax spectrogram subsampling tensor tensors throughput token tokenizer tokens
    transducer transformer vocoder waveform
    """.split()
)
# Sentence-boundary and clause marks. A mark counts where it ends a token: the points of ``3.5`` and ``1,987`` do not.
# eval-stream reports one confidence per word between these separators (split_words in core/stream.cpp).
_TYPED_SPLIT_RE = re.compile(r"[ \t\r\n]+")
_PUNCT_RE = re.compile(r"[.,?](?=[\"')\]]*(?:\s|$))")
_ALL_PUNCT_SPLIT_RE = re.compile(r"([.,?!])(?=[\"')\]»”]*(?:\s|$))")
_MULTI_TITLE_DOT_RE = re.compile(
    r"\b(mr|mrs|ms|dr|dra|prof|st|capt|lt|sgt|rev|jr|sr|sra|hr|hrn|fr|nr|bzw|mme|mlle|sig|dott|dhr|mevr)\.",
    re.IGNORECASE,
)

_ONES_VALUE = {w: v for v, w in enumerate(_ONES) if 1 <= v <= 9}
_TEEN_VALUE = {w: v for v, w in enumerate(_ONES) if v >= 10}
_TENS_VALUE = {w: 10 * v for v, w in enumerate(_TENS) if w}
_SCALE_VALUE = {w: v for v, w in _SCALES}
_NUMBER_START = _ONES_VALUE.keys() | _TEEN_VALUE.keys() | _TENS_VALUE.keys()
_SPOKEN_ZERO = ("oh", "zero")

# Language codes scored with the English normalizer; every other code keeps its own orthography.
_ENGLISH_LANGUAGES: frozenset[str | None] = frozenset({None, "en"})
# str.lower() maps "I" to "i" and dotted "İ" to "i" + U+0307; Turkish and Azerbaijani pair I/ı and İ/i instead.
_TURKIC_LANGUAGES: frozenset[str] = frozenset({"tr", "az"})
_TURKIC_CASE = str.maketrans({"I": "\u0131", "\u0130": "i"})
# Letters NFKD does not decompose, mapped to the base forms the HF OpenASR multilingual normalizer writes.
_OPEN_ASR_FOLD = str.maketrans(
    {
        "\u00df": "ss",
        "\u0153": "oe",
        "\u00e6": "ae",
        "\u00f8": "o",
        "\u0142": "l",
        "\u0111": "d",
        "\u00f0": "d",
        "\u00fe": "th",
        "\u0131": "i",
    }
)

# Vocalized hesitation stripping and language-aware filler vocabulary (tested in tests/python/test_prior_and_eval.py).
_HESITATION_OUTER = ".,!?;:"
_HESITATION_MAX_BYTES = 8  # longer than "mm-hmm" or UTF-8 "\u00e4hm" is a word
_UNIVERSAL_HESITATIONS: frozenset[str] = frozenset(
    {"uh", "uhh", "uhm", "umm", "hm", "hmm", "mm", "mm-hmm", "erm", "\u00e4h", "\u00e4hm", "\u00f6hm", "euh", "ehm"}
)
_UM_ER = ("um", "er")
_UM_ER_WORD_LANGUAGES: frozenset[str] = frozenset({"de", "nl", "pt", "da", "sv"})  # "um"/"er" are words here
_LANGUAGE_HESITATIONS: dict[str, frozenset[str]] = {"de": frozenset({"\u00f6h"}), "fr": frozenset({"heu"})}

_KEEP_OPEN_ASR_MARKS: frozenset[str] = frozenset({"\u3099", "\u309a"})
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9']+")

_EN_CURRENCIES: dict[str, tuple[str, str, str, str]] = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
}

_DE_ONES = (
    "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn "
    "sechzehn siebzehn achtzehn neunzehn"
).split()
_DE_TENS = ("", "", "zwanzig", "dreissig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig")
_FR_ONES = (
    "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize "
    "dix-sept dix-huit dix-neuf"
).split()
_FR_TENS = ("", "", "vingt", "trente", "quarante", "cinquante", "soixante")
_ES_ONES = (
    "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
    "dieciséis diecisiete dieciocho diecinueve"
).split()
_ES_TWENTIES = (
    "veinte veintiuno veintidós veintitrés veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve"
).split()
_ES_TENS = ("", "", "veinte", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa")
_ES_HUNDREDS = (
    "", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos",
    "seiscientos", "setecientos", "ochocientos", "novecientos",
)
_IT_ONES = (
    "zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici quattordici "
    "quindici sedici diciassette diciotto diciannove"
).split()
_IT_TENS = ("", "", "venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta", "novanta")
_NL_ONES = (
    "nul een twee drie vier vijf zes zeven acht negen tien elf twaalf dertien veertien vijftien "
    "zestien zeventien achttien negentien"
).split()
_NL_TENS = ("", "", "twintig", "dertig", "veertig", "vijftig", "zestig", "zeventig", "tachtig", "negentig")
_UNSET_LANG = object()

_EU_DEC_WORD: dict[str, str] = {"de": "komma", "fr": "virgule", "es": "coma", "it": "virgola", "nl": "komma"}
_EU_PCT_WORDS: dict[str, tuple[str, ...]] = {
    "de": ("prozent",),
    "fr": ("pourcent",),
    "es": ("por", "ciento"),
    "it": ("percento",),
    "nl": ("procent",),
}
_EU_CURRENCIES: dict[str, dict[str, tuple[str, str]]] = {
    "de": {"€": ("euro", "euro"), "$": ("dollar", "dollar"), "£": ("pfund", "pfund")},
    "fr": {"€": ("euro", "euros"), "$": ("dollar", "dollars"), "£": ("livre", "livres")},
    "es": {"€": ("euro", "euros"), "$": ("dólar", "dólares"), "£": ("libra", "libras")},
    "it": {"€": ("euro", "euro"), "$": ("dollaro", "dollari"), "£": ("sterlina", "sterline")},
    "nl": {"€": ("euro", "euro"), "$": ("dollar", "dollar"), "£": ("pond", "pond")},
}
_EU_TITLES: dict[str, dict[str, str]] = {
    "de": {
        "dr": "doktor",
        "prof": "professor",
        "hr": "herr",
        "hrn": "herrn",
        "fr": "frau",
        "nr": "nummer",
        "st": "sankt",
        "bzw": "beziehungsweise",
    },
    "fr": {"m": "monsieur", "mr": "monsieur", "mme": "madame", "mlle": "mademoiselle", "dr": "docteur", "st": "saint"},
    "es": {"sr": "señor", "sra": "señora", "dr": "doctor", "dra": "doctora"},
    "it": {"sig": "signor", "dott": "dottore", "dr": "dottore", "prof": "professore"},
    "nl": {"dhr": "de heer", "mevr": "mevrouw", "dr": "dokter", "prof": "professor"},
}
_EU_TITLE_DOT_RES: dict[str, re.Pattern[str]] = {
    lang: re.compile(r"\b(" + "|".join(titles) + r")\.(?!\w)") for lang, titles in _EU_TITLES.items()
}
_EU_NUMBER_RE = re.compile(
    r"(?<!\w)([\$€£])?\s*(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?\s*(%|\$|€|£)?(?!\w)"
)
_DE_ZB_RE = re.compile(r"\bz\.\s*b\.", re.IGNORECASE)
_DE_TIME_UHR_RE = re.compile(r"(?<!\w)(\d{1,2}):(\d{2})\s*uhr\b", re.IGNORECASE)
_DE_UHR_WORD_RE = re.compile(r"\buhr\b")
_FR_TIME_H_RE = re.compile(r"(?<!\w)(\d{1,2})\s*h(?:\s*(\d{2}))?(?!\w)", re.IGNORECASE)
_COLON_TIME_RE = re.compile(r"(?<!\w)(\d{1,2}):(\d{2})(?!\w)")
_FR_CLITIC_RE = re.compile(r"\b(jusqu|lorsqu|puisqu|qu|[ldnscjmt])'", re.IGNORECASE)
_IT_CLITIC_RE = re.compile(r"\b(dell|nell|all|dall|sull|un|[ldc])'", re.IGNORECASE)
_NL_HET_RE = re.compile(r"(?<!\w)'t\b", re.IGNORECASE)
_DE_SCALE_SPLIT_RE = re.compile(
    r"^(ein|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|dreizehn|vierzehn|"
    r"fünfzehn|sechzehn|siebzehn|achtzehn|neunzehn|[a-zäöü]+zig)(hundert|tausend)(.*)$"
)
_NL_SCALE_SPLIT_RE = re.compile(
    r"^(een|twee|drie|vier|vijf|zes|zeven|acht|negen|tien|elf|twaalf|dertien|veertien|"
    r"vijftien|zestien|zeventien|achttien|negentien|[a-z]+tig)(honderd|duizend)(.*)$"
)
_IT_CENTO_SPLIT_RE = re.compile(r"^(due|tre|quattro|cinque|sei|sette|otto|nove)cento(.*)$")
_IT_MILA_SPLIT_RE = re.compile(r"^([a-zàèéìòù]+)mila$")
_EU_THOUSANDS_DOT_RE = re.compile(r"(?<=\d)\.(?=\d{3}(?!\d))")
_EU_DECIMAL_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_EN_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_EN_CURRENCY_CENTS_RE = re.compile(r"([\$€£])(\d+)\.(\d{2})(?!\d)")
_EN_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_MID_BREAK_RE = re.compile(r"[.!?]\s+[A-Z]")

_LANG_DETECT_MARKERS: dict[str, frozenset[str]] = {
    "de": frozenset({"der", "die", "das", "und", "wir", "ich", "nicht", "uhr", "mit", "am", "im", "vor", "für"}),
    "fr": frozenset({"le", "la", "les", "des", "dans", "pour", "avec", "est", "une", "sur", "avant", "merci"}),
    "es": frozenset({"el", "los", "las", "una", "para", "con", "por", "está", "antes", "buenos", "días", "hola"}),
    "it": frozenset({"il", "gli", "nel", "nella", "della", "sono", "prima", "buongiorno", "nostro", "alle"}),
    "en": frozenset({"hello", "the", "today", "and", "please", "with", "this", "that", "you"}),
    "nl": frozenset({"het", "een", "van", "voor", "naar", "maar", "niet", "kantoor", "vergadering", "goedemorgen"}),
}


@functools.lru_cache(maxsize=4096)
def _is_word_char(ch: str) -> bool:
    return ch == "'" or unicodedata.category(ch)[0] in ("L", "M", "N")


def _extract_word_tokens(text: str, *, strip_edge_apostrophe: bool = True) -> list[str]:
    """Splits text into word tokens keeping Unicode letters (L), marks (M), numbers (N), and inner apostrophes."""
    if text.isascii():
        raw = _ASCII_WORD_RE.findall(text)
        if not strip_edge_apostrophe:
            return raw
        return [t for tok in raw if (t := tok.strip("'"))]
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text:
        if _is_word_char(ch):
            buf.append(ch)
        elif buf:
            tok = "".join(buf)
            if strip_edge_apostrophe:
                tok = tok.strip("'")
            if tok:
                tokens.append(tok)
            buf.clear()
    if buf:
        tok = "".join(buf)
        if strip_edge_apostrophe:
            tok = tok.strip("'")
        if tok:
            tokens.append(tok)
    return tokens


def _fold_chars(text: str) -> str:
    return text if (text.isascii() and "`" not in text) else text.translate(_CHAR_FOLD)


def normalize_words(text: str) -> list[str]:
    """Raw lowercase NFC words: marks/diacritics preserved, punctuation dropped, typographic apostrophes folded."""
    low = _fold_chars(text).lower()
    composed = low if low.isascii() else unicodedata.normalize("NFC", low)
    return _extract_word_tokens(composed, strip_edge_apostrophe=True)


def cardinal_words(n: int) -> list[str]:
    """English cardinal for 0 <= n < 10**12, without "and" (``121`` -> one hundred twenty one)."""
    if not 0 <= n < _CARDINAL_LIMIT:
        raise ValueError(f"cardinal out of range: {n}")
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [_ONES[n // 100], "hundred"] + (cardinal_words(n % 100) if n % 100 else [])
    scale, name = next((s, w) for s, w in _SCALES if n >= s)
    return cardinal_words(n // scale) + [name] + (cardinal_words(n % scale) if n % scale else [])


def _ordinal_word(word: str) -> str:
    if word in _IRREGULAR_ORDINALS:
        return _IRREGULAR_ORDINALS[word]
    return word[:-1] + "ieth" if word.endswith("y") else word + "th"


def spoken_currency_scale(text: str) -> str:
    """Moves the unit of a scaled currency amount to where it is spoken: ``$3.5 million`` -> ``3.5 million dollars``."""
    return _DOLLAR_SCALE_RE.sub(
        lambda m: f"{m.group(2)}{m.group(3) or ''} {m.group(4)} {_EN_CURRENCIES[m.group(1)][1]}",
        text,
    )


def _spell_number(m: re.Match[str]) -> str:
    """One spoken reading of a written number; `_fold_spoken_numbers` maps every reading to the canonical one."""
    currency, whole, frac, suffix = m.groups()
    digits = whole.replace(",", "")
    n = int(digits)
    if (len(digits) > 1 and digits[0] == "0") or n >= _CARDINAL_LIMIT:
        words = [_ONES[int(d)] for d in digits]  # identifiers / codes are read digit by digit
    else:
        words = cardinal_words(n)
    cur_names = _EN_CURRENCIES.get(currency) if currency else None
    if cur_names and frac and len(frac) == 2:
        cents = int(frac)
        words.append(cur_names[0] if n == 1 else cur_names[1])
        if cents:  # $19.00 is spoken "nineteen dollars"
            words += [*cardinal_words(cents), cur_names[2] if cents == 1 else cur_names[3]]
    else:
        if frac:
            words += ["point"] + [_ONES[int(d)] for d in frac]
        if cur_names:
            words.append(cur_names[0] if n == 1 and not frac else cur_names[1])
    if suffix == "%":
        words.append("percent")
    elif suffix:
        words[-1] = _ordinal_word(words[-1])
    return " " + " ".join(words) + " "


def _two_digit(t: Sequence[str], i: int) -> tuple[int, int] | None:
    """Parses a spoken 10..99 at ``t[i]``; returns (value, next index)."""
    if i >= len(t):
        return None
    if t[i] in _TEEN_VALUE:
        return _TEEN_VALUE[t[i]], i + 1
    if t[i] in _TENS_VALUE:
        if i + 1 < len(t) and t[i + 1] in _ONES_VALUE:
            return _TENS_VALUE[t[i]] + _ONES_VALUE[t[i + 1]], i + 2
        return _TENS_VALUE[t[i]], i + 1
    return None


def _small(t: Sequence[str], i: int) -> tuple[int, int] | None:
    """Parses a spoken 1..99 at ``t[i]``."""
    if i < len(t) and t[i] in _ONES_VALUE:
        return _ONES_VALUE[t[i]], i + 1
    return _two_digit(t, i)


def _pair_low(t: Sequence[str], i: int) -> tuple[int, int] | None:
    """Parses the low half of a pair reading at ``t[i]``: "eighty seven" in 1987 or "oh five" in 1905."""
    if i + 1 < len(t) and t[i] in _SPOKEN_ZERO and t[i + 1] in _ONES_VALUE:
        return _ONES_VALUE[t[i + 1]], i + 2
    return _two_digit(t, i)


def _opens_number(t: Sequence[str], value: int, k: int, scale_cap: int) -> bool:
    """Whether the 1..99 ``value`` ending before ``t[k]`` starts a number of its own instead of ending one.

    It does before "hundred", before a scale word the running number has already passed
    (``nineteen hundred and one thousand``), and as the head of a pair reading (``... and nineteen oh five``).
    """
    if k >= len(t):
        return False
    if t[k] == "hundred" or _SCALE_VALUE.get(t[k], 0) >= scale_cap:
        return True
    return value >= 10 and _pair_low(t, k) is not None


def _tail(t: Sequence[str], i: int, scale_cap: int) -> tuple[int, int]:
    """Parses the optional ``[and] <1..99>`` that completes "... hundred" or "... thousand"; (0, i) if absent."""
    small = _small(t, i + 1 if i < len(t) and t[i] == "and" else i)
    if small is None or _opens_number(t, small[0], small[1], scale_cap):
        return 0, i
    return small


def _cardinal(t: Sequence[str], i: int) -> tuple[int, int] | None:
    """Parses ``[<1..999> billion] [<1..999> million] [<1..999> thousand] [<1..999>]`` with British "and"."""
    total, cap, k = 0, _CARDINAL_LIMIT, i
    while True:
        if k + 1 < len(t) and t[k] in _ONES_VALUE and t[k + 1] == "hundred":
            tail, j = _tail(t, k + 2, cap)
            group = 100 * _ONES_VALUE[t[k]] + tail
        else:
            small = _small(t, k)
            if small is None:
                break
            group, j = small
        scale = _SCALE_VALUE.get(t[j]) if j < len(t) else None
        if scale is None:
            return total + group, j
        if scale >= cap:  # a scale that does not descend starts the next number ("one thousand two thousand")
            break
        total, cap, k = total + group * scale, scale, j + 1
        if k < len(t) and t[k] == "and":  # "two thousand and four" ends the number
            tail, j = _tail(t, k, cap)
            return total + tail, j
    return (total, k) if k > i else None


def _number_at(t: Sequence[str], i: int) -> tuple[int, int] | None:
    """Parses the spoken number starting at ``t[i]``: a pair / hundreds reading or a plain cardinal."""
    head = _two_digit(t, i)
    if head is not None:
        hi, j = head
        if j < len(t) and t[j] == "hundred":  # nineteen hundred [and] eighty seven
            tail, k = _tail(t, j + 1, 1)  # no scale word may follow: every one opens the next number
            return 100 * hi + tail, k
        lo = _pair_low(t, j)
        if lo is not None:  # nineteen eighty seven, nineteen oh five, twelve thirty
            return 100 * hi + lo[0], lo[1]
    return _cardinal(t, i)


def _canonical_number_words(n: int) -> list[str]:
    """The one reading every spoken form of ``n`` maps to: 1001..1999 in pairs (years, times), else the cardinal."""
    if not 1000 < n < 2000:
        return cardinal_words(n)
    hi, lo = divmod(n, 100)
    tail = ["hundred"] if lo == 0 else (["oh", _ONES[lo]] if lo < 10 else cardinal_words(lo))
    return cardinal_words(hi) + tail


def _fold_spoken_numbers(tokens: Sequence[str]) -> list[str]:
    """Rewrites every spoken number to its canonical reading, so that readings of one value compare equal.

    A written number has several readings (``1987``: nineteen eighty seven, nineteen hundred [and] eighty
    seven, one thousand nine hundred [and] eighty seven), so the canonical form is a function of the value,
    not of the digits: each maximal number phrase is parsed to an integer and spelled once.
    """
    out: list[str] = []
    i = 0
    while i < len(tokens):
        parsed = _number_at(tokens, i) if tokens[i] in _NUMBER_START else None
        if parsed is None:
            out.append(tokens[i])
            i += 1
        else:
            value, i = parsed
            out.extend(_canonical_number_words(value))
    return out


@functools.lru_cache(maxsize=64)
def _language_code(language: str | None) -> str | None:
    """Lower-case primary subtag of a language code (``de_DE`` and ``de-AT`` are ``de``); None stays None."""
    if language is None:
        return None
    s = language.strip().lower()
    for sep in ("-", "_"):
        idx = s.find(sep)
        if idx != -1:
            s = s[:idx]
    if not s:
        raise ValueError(f"empty language code: {language!r}")
    return s


def is_english_language(language: str | None) -> bool:
    """Whether `language` selects the English normalizer: ``None`` or ``en`` (any region)."""
    return _language_code(language) in _ENGLISH_LANGUAGES


def _lower(text: str, code: str | None) -> str:
    return (text.translate(_TURKIC_CASE) if code in _TURKIC_LANGUAGES else text).lower()


def resolve_item_language(item: Mapping[str, Any], *, language: str | None = None) -> str:
    """Canonical clip language resolution preferring explicit `language`, unifying `language` and `lang` keys."""
    if language is not None:
        text = str(language).strip()
        if not text:
            raise ValueError(f"empty language code: {language!r}")
        return text
    raw_language = item.get("language")
    raw_lang = item.get("lang")
    v_language = str(raw_language).strip() if raw_language is not None else ""
    v_lang = str(raw_lang).strip() if raw_lang is not None else ""
    if v_language and v_lang and v_language.lower() != v_lang.lower():
        raise ValueError(f"Conflicting item language tags: language={v_language!r} vs lang={v_lang!r}")
    return v_language or v_lang or "en"


def _orthographic_words(text: str, code: str | None) -> list[str]:
    """Lower-case words of non-English text with Unicode marks, diacritics, and inner apostrophes kept."""
    composed = unicodedata.normalize("NFC", text.translate(_CHAR_FOLD))
    lowered = unicodedata.normalize("NFC", _lower(composed, code))
    return _extract_word_tokens(lowered, strip_edge_apostrophe=True)


def cardinal_words_lang(n: int, lang: str = "en") -> list[str]:
    """Canonical cardinal word list for 0 <= n < 10**9 across en/de/fr/es/it/nl (10**12 for en)."""
    if lang == "en":
        return cardinal_words(n)
    if not 0 <= n < 10**9:
        raise ValueError(f"cardinal out of range for {lang!r}: {n}")
    if lang == "de":
        if n < 20:
            return [_DE_ONES[n]]
        if n < 100:
            ten, u = _DE_TENS[n // 10], n % 10
            if u == 0:
                return [ten]
            return [f"{'ein' if u == 1 else _DE_ONES[u]}und{ten}"]
        if n < 1000:
            hi, rem = divmod(n, 100)
            head = ["hundert"] if hi == 1 else [_DE_ONES[hi], "hundert"]
            return head + (cardinal_words_lang(rem, "de") if rem else [])
        if n < 10**6:
            hi, rem = divmod(n, 1000)
            head = ["tausend"] if hi == 1 else [*cardinal_words_lang(hi, "de"), "tausend"]
            return head + (cardinal_words_lang(rem, "de") if rem else [])
        hi, rem = divmod(n, 10**6)
        head = ["eine", "million"] if hi == 1 else [*cardinal_words_lang(hi, "de"), "millionen"]
        return head + (cardinal_words_lang(rem, "de") if rem else [])
    if lang == "fr":
        if n < 20:
            return _FR_ONES[n].split("-")
        if n < 70:
            ten, u = _FR_TENS[n // 10], n % 10
            if u == 0:
                return [ten]
            return [ten, "et", "un"] if u == 1 else [ten, *cardinal_words_lang(u, "fr")]
        if n < 80:
            rem = n - 60
            return ["soixante", "et", "onze"] if rem == 11 else ["soixante", *cardinal_words_lang(rem, "fr")]
        if n < 100:
            rem = n - 80
            return ["quatre", "vingt"] if rem == 0 else ["quatre", "vingt", *cardinal_words_lang(rem, "fr")]
        if n < 1000:
            hi, rem = divmod(n, 100)
            head = ["cent"] if hi == 1 else [*cardinal_words_lang(hi, "fr"), "cent"]
            return head + (cardinal_words_lang(rem, "fr") if rem else [])
        if n < 10**6:
            hi, rem = divmod(n, 1000)
            head = ["mille"] if hi == 1 else [*cardinal_words_lang(hi, "fr"), "mille"]
            return head + (cardinal_words_lang(rem, "fr") if rem else [])
        hi, rem = divmod(n, 10**6)
        head = [*cardinal_words_lang(hi, "fr"), "million" if hi == 1 else "millions"]
        return head + (cardinal_words_lang(rem, "fr") if rem else [])
    if lang == "es":
        if n < 20:
            return [_ES_ONES[n]]
        if n < 30:
            return [_ES_TWENTIES[n - 20]]
        if n < 100:
            ten, u = _ES_TENS[n // 10], n % 10
            return [ten] if u == 0 else [ten, "y", _ES_ONES[u]]
        if n == 100:
            return ["cien"]
        if n < 1000:
            hi, rem = divmod(n, 100)
            return [_ES_HUNDREDS[hi]] + (cardinal_words_lang(rem, "es") if rem else [])
        if n < 10**6:
            hi, rem = divmod(n, 1000)
            hi_words = ["mil"] if hi == 1 else [*cardinal_words_lang(hi, "es"), "mil"]
            if len(hi_words) >= 2 and hi_words[-2] == "uno":
                hi_words[-2] = "un"
            elif len(hi_words) >= 2 and hi_words[-2] == "veintiuno":
                hi_words[-2] = "veintiún"
            return hi_words + (cardinal_words_lang(rem, "es") if rem else [])
        hi, rem = divmod(n, 10**6)
        head = ["un", "millón"] if hi == 1 else [*cardinal_words_lang(hi, "es"), "millones"]
        return head + (cardinal_words_lang(rem, "es") if rem else [])
    if lang == "it":
        if n < 20:
            return [_IT_ONES[n]]
        if n < 100:
            ten, u = _IT_TENS[n // 10], n % 10
            if u == 0:
                return [ten]
            stem = ten[:-1] if u in (1, 8) else ten
            return [stem + ("uno" if u == 1 else ("otto" if u == 8 else _IT_ONES[u]))]
        if n < 1000:
            hi, rem = divmod(n, 100)
            head = ["cento"] if hi == 1 else [_IT_ONES[hi], "cento"]
            return head + (cardinal_words_lang(rem, "it") if rem else [])
        if n < 10**6:
            hi, rem = divmod(n, 1000)
            head = ["mille"] if hi == 1 else [*cardinal_words_lang(hi, "it"), "mila"]
            return head + (cardinal_words_lang(rem, "it") if rem else [])
        hi, rem = divmod(n, 10**6)
        head = ["un", "milione"] if hi == 1 else [*cardinal_words_lang(hi, "it"), "milioni"]
        return head + (cardinal_words_lang(rem, "it") if rem else [])
    if lang == "nl":
        if n < 20:
            return [_NL_ONES[n]]
        if n < 100:
            ten, u = _NL_TENS[n // 10], n % 10
            if u == 0:
                return [ten]
            return [f"{_NL_ONES[u]}en{ten}"]
        if n < 1000:
            hi, rem = divmod(n, 100)
            head = ["honderd"] if hi == 1 else [_NL_ONES[hi], "honderd"]
            return head + (cardinal_words_lang(rem, "nl") if rem else [])
        if n < 10**6:
            hi, rem = divmod(n, 1000)
            head = ["duizend"] if hi == 1 else [*cardinal_words_lang(hi, "nl"), "duizend"]
            return head + (cardinal_words_lang(rem, "nl") if rem else [])
        hi, rem = divmod(n, 10**6)
        head = [*cardinal_words_lang(hi, "nl"), "miljoen"]
        return head + (cardinal_words_lang(rem, "nl") if rem else [])
    raise ValueError(f"unsupported cardinal language: {lang!r}")


def detect_norm_language(text: str) -> str:
    """Lightweight deterministic language detector over en/de/fr/es/it/nl for lang='detect'/'multi'."""
    low = unicodedata.normalize("NFKC", text.translate(_CHAR_FOLD)).lower()
    if "ß" in low or any(ch in low for ch in "äöü"):
        return "de"
    if "¿" in low or "¡" in low or "ñ" in low:
        return "es"
    toks = set(_NON_WORD_RE.sub(" ", low).split())
    best_lang, best_hits = "none", 0
    for cand, markers in _LANG_DETECT_MARKERS.items():
        hits = len(toks & markers)
        if hits > best_hits:
            best_lang, best_hits = cand, hits
    return best_lang


def _decompose_compound_number_token(tok: str, lang: str) -> list[str]:
    """Splits single-word German/Dutch/Italian scale compounds onto cardinal_words_lang canonical tokens."""
    if lang == "de":
        if tok in ("einhundert", "hundert"):
            return ["hundert"]
        if tok in ("eintausend", "tausend"):
            return ["tausend"]
        m = _DE_SCALE_SPLIT_RE.match(tok)
        if m:
            lead, scale, rest = m.groups()
            head = [scale] if lead == "ein" else [lead, scale]
            return head + (_decompose_compound_number_token(rest, "de") if rest else [])
    elif lang == "nl":
        tok_clean = tok.replace("ë", "e")
        if tok_clean in ("eenhonderd", "honderd"):
            return ["honderd"]
        if tok_clean in ("eenduizend", "duizend"):
            return ["duizend"]
        m = _NL_SCALE_SPLIT_RE.match(tok_clean)
        if m:
            lead, scale, rest = m.groups()
            head = [scale] if lead == "een" else [lead, scale]
            return head + (_decompose_compound_number_token(rest, "nl") if rest else [])
        return [tok_clean]
    elif lang == "it":
        m = _IT_CENTO_SPLIT_RE.match(tok)
        if m:
            lead, rest = m.groups()
            return [lead, "cento"] + (_decompose_compound_number_token(rest, "it") if rest else [])
        m2 = _IT_MILA_SPLIT_RE.match(tok)
        if m2 and m2.group(1) in set(_IT_ONES[2:]):
            return [m2.group(1), "mila"]
    return [tok]


def _normalize_eu_words(text: str, lang: str) -> list[str]:
    """Canonical European (de, fr, es, it, nl) ASR normalizer."""
    t = unicodedata.normalize("NFKC", text.translate(_CHAR_FOLD)).lower()
    if lang == "de":
        t = t.replace("ß", "ss")
        t = _DE_ZB_RE.sub(" zum beispiel ", t)
        t = _DE_TIME_UHR_RE.sub(
            lambda m: (
                " "
                + " ".join(cardinal_words_lang(int(m.group(1)), "de"))
                + " uhr "
                + (" ".join(cardinal_words_lang(int(m.group(2)), "de")) if int(m.group(2)) else "")
                + " "
            ),
            t,
        )
    elif lang == "fr":
        t = _FR_CLITIC_RE.sub(r"\1 ", t)
        t = _FR_TIME_H_RE.sub(
            lambda m: (
                " "
                + " ".join(cardinal_words_lang(int(m.group(1)), "fr"))
                + (" heure " if int(m.group(1)) == 1 else " heures ")
                + (" ".join(cardinal_words_lang(int(m.group(2)), "fr")) if m.group(2) and int(m.group(2)) else "")
                + " "
            ),
            t,
        )
    elif lang == "es":
        t = t.replace("¿", " ").replace("¡", " ")
    elif lang == "it":
        t = _IT_CLITIC_RE.sub(r"\1 ", t)
    elif lang == "nl":
        t = _NL_HET_RE.sub(" het ", t).replace("één", "een")

    def _spell_clock(m: re.Match[str]) -> str:
        hh, mm = int(m.group(1)), int(m.group(2))
        words = cardinal_words_lang(hh, lang)
        if mm == 0:
            return " " + " ".join(words) + " "
        if mm < 10:
            words += [*cardinal_words_lang(0, lang), *cardinal_words_lang(mm, lang)]
        else:
            words += cardinal_words_lang(mm, lang)
        return " " + " ".join(words) + " "

    t = _COLON_TIME_RE.sub(_spell_clock, t)
    titles = _EU_TITLES[lang]
    t = _EU_TITLE_DOT_RES[lang].sub(lambda m: " " + titles[m.group(1)] + " ", t)

    def _spell_eu_num(m: re.Match[str]) -> str:
        cur_lead, whole, frac, tail_sym = m.groups()
        digits = whole.replace(".", "")
        n = int(digits)
        if (len(digits) > 1 and digits[0] == "0") or n >= 10**9:
            words = [w for d in digits for w in cardinal_words_lang(int(d), lang)]
        else:
            words = cardinal_words_lang(n, lang)
            if lang == "de" and n == 1 and (cur_lead or tail_sym in ("€", "$", "£")):
                words = ["ein"]
            elif lang == "es" and n == 1 and (cur_lead or tail_sym in ("€", "$", "£")):
                words = ["un"]
        if frac:
            words.append(_EU_DEC_WORD[lang])
            words.extend(w for d in frac for w in cardinal_words_lang(int(d), lang))
        cur = cur_lead or (tail_sym if tail_sym in ("€", "$", "£") else None)
        if cur:
            sing, plur = _EU_CURRENCIES[lang][cur]
            words.append(sing if n == 1 and not frac else plur)
        if tail_sym == "%":
            words.extend(_EU_PCT_WORDS[lang])
        return " " + " ".join(words) + " "

    t = _EU_NUMBER_RE.sub(_spell_eu_num, t)
    t = _NON_WORD_RE.sub(" ", t)
    out: list[str] = []
    for raw in t.split():
        tok = raw.strip("'")
        if not tok:
            continue
        if lang == "fr":
            if tok == "vingts":
                tok = "vingt"
            elif tok == "cents":
                tok = "cent"
        if lang == "es" and tok == "veintiun":
            tok = "veintiún"
        if tok in titles and tok not in ("m", "fr"):
            out.extend(titles[tok].split())
        else:
            out.extend(_decompose_compound_number_token(tok, lang))
    return out


def _normalize_codeswitch_de_en(text: str) -> list[str]:
    """Bilingual German/English code-switch normalizer folding ß -> ss, DE/EN titles, and spoken numbers."""
    t = unicodedata.normalize("NFKC", text.translate(_CHAR_FOLD)).lower().replace("ß", "ss")
    if _DE_UHR_WORD_RE.search(t) or any(w in t.split() for w in ("wir", "er", "das", "die", "der", "morgen", "um")):
        return _normalize_eu_words(text, "de")
    return normalize_asr_words(t, lang="en")


def normalize_asr_words(
    text: str,
    *,
    language: str | None | object = _UNSET_LANG,
    lang: str | None = None,
) -> list[str]:
    """Canonical ASR text normalizer supporting both diacritic-preserving `language=` and EU-ITN `lang=` modes."""
    if lang is not None:
        lang_key = lang.lower().strip()
        if lang_key not in SUPPORTED_NORM_LANGUAGES:
            raise ValueError(
                f"unsupported normalization language {lang!r}; expected one of {sorted(SUPPORTED_NORM_LANGUAGES)}"
            )
        if lang_key in ("detect", "multi"):
            lang_key = detect_norm_language(text)
        if lang_key == "none":
            return normalize_words(text)
        if lang_key == "de+en":
            return _normalize_codeswitch_de_en(text)
        if lang_key != "en":
            return _normalize_eu_words(text, lang_key)
    else:
        eff_language = "en" if language is _UNSET_LANG else (None if language is None else str(language))
        code = _language_code(eff_language)
        if code not in _ENGLISH_LANGUAGES:
            return _orthographic_words(text, code)
    t = unicodedata.normalize("NFKC", text.translate(_CHAR_FOLD)).lower()
    t = _GLUED_UNIT_RE.sub(" ", _MERIDIEM_RE.sub(r"\1m", t))
    t = _NUMBER_RE.sub(_spell_number, spoken_currency_scale(t))
    t = _DOTTED_TITLE_RE.sub(lambda m: _DOTTED_TITLES[m.group(1)] + (m.group(2) or " "), t)
    t = _NON_WORD_RE.sub(" ", t)
    out: list[str] = []
    for raw in t.split():
        tok = raw.strip("'")
        if not tok:
            continue
        if tok in _UNCONDITIONAL_TITLES:
            out.append(_UNCONDITIONAL_TITLES[tok])
        elif tok.endswith("'s") and tok[:-2] in _UNCONDITIONAL_TITLES:
            out.append(_UNCONDITIONAL_TITLES[tok[:-2]] + "'s")
        elif tok in _CONTRACTIONS:
            out.extend(_CONTRACTIONS[tok].split())
        else:
            out.append(_SPELLING_EQUIV.get(tok, tok))
    return _fold_spoken_numbers(out)


def normalize_open_asr_words(text: str, *, language: str | None = "en") -> list[str]:
    """Words as the Hugging Face OpenASR leaderboard normalizers of arXiv:2509.14128v2 section 6.1 compare them.

    English (``None``, ``en``) is `normalize_asr_words`: numbers, abbreviations and currencies folded.
    Every other language gets the multilingual rule of that section, "replacing symbols and punctuation-like
    markers with spaces and mapping or stripping diacritics to their base forms": lower case, the letters NFKD
    cannot decompose folded (``ß`` -> ss, ``œ`` -> oe, ``æ`` -> ae, ``ø`` -> o, ``ł`` -> l, ``đ`` -> d, ``ı`` -> i),
    NFKD, combining marks dropped, and every mark, symbol or punctuation character (apostrophes and hyphens
    included) turned into a space. It forgives accents, so it is the number to hold against Tables 11-13 of the
    paper; `normalize_words` and `normalize_asr_words(language=...)` keep them and catch a diacritic regression.
    """
    code = _language_code(language)
    if code in _ENGLISH_LANGUAGES:
        return normalize_asr_words(text, language="en")
    folded = _lower(text.translate(_CHAR_FOLD), code).translate(_OPEN_ASR_FOLD)
    chars: list[str] = []
    for ch in unicodedata.normalize("NFKD", folded):
        if unicodedata.combining(ch):
            if ch in _KEEP_OPEN_ASR_MARKS:
                chars.append(ch)
            continue
        chars.append(" " if unicodedata.category(ch)[0] in "MSP" else ch)
    return unicodedata.normalize("NFC", "".join(chars)).split()


def is_hesitation_token(
    token: str, *, language: str | None = "en", after_digit: bool = False, cased_text: bool = True
) -> bool:
    """Whether `token` is a vocalized hesitation under the multilingual filler vocabulary rules.

    Punctuation around the token is ignored. The universal fillers are ``uh uhh uhm umm hm hmm mm mm-hmm erm äh
    ähm öhm euh ehm``; ``um`` and ``er`` are fillers except in German, Dutch, Portuguese, Danish, and Swedish,
    where they are words. ``mm``
    after a number is the unit (``5 mm``), and a token of two or more capitals (``ER``, ``MM``) is an abbreviation
    unless the whole text is capitals (`cased_text` False: a LibriSpeech reference), where case says nothing.
    The scorer additionally knows ``öh`` (German) and ``heu`` (French). The decoder's confidence-gated "yeah" has
    no text-only counterpart and is never a hesitation here.
    """
    word = token.translate(_CHAR_FOLD).strip(_HESITATION_OUTER)
    if not word or len(word.encode("utf-8")) > _HESITATION_MAX_BYTES:
        return False
    if cased_text and len(word) >= 2 and all("A" <= ch <= "Z" for ch in word):
        return False
    stem = word.lower()
    if after_digit and stem == "mm":
        return False
    if language is None:
        code: str | None = None
        subcodes: frozenset[str] = frozenset()
    elif "+" in language:
        parts = [_language_code(p) for p in language.split("+")]
        subcodes = frozenset(p for p in parts if p is not None)
        code = next(iter(subcodes), None)
    else:
        code = _language_code(language)
        subcodes = frozenset({code}) if code is not None else frozenset()
    if stem in _UM_ER:
        return not bool(subcodes & _UM_ER_WORD_LANGUAGES)
    return stem in _UNIVERSAL_HESITATIONS or any(
        stem in _LANGUAGE_HESITATIONS.get(c, frozenset()) for c in subcodes
    )


def _hesitation_counts(text: str, language: str | None) -> Counter[str]:
    """How often each hesitation occurs in `text`, split on whitespace as the decoder's words are."""
    cased = any(ch.islower() for ch in text)
    counts: Counter[str] = Counter()
    kept = ""  # the last word the decoder would have kept: a dropped filler does not shield "mm" from a number
    for raw in text.split():
        after_digit = kept[-1:].isascii() and kept[-1:].isdigit()
        if is_hesitation_token(raw, language=language, after_digit=after_digit, cased_text=cased):
            counts[raw.translate(_CHAR_FOLD).strip(_HESITATION_OUTER).lower()] += 1
        else:
            kept = raw
    return counts


def count_leaked_fillers(ref_text: str, hyp_text: str, *, language: str | None = "en") -> int:
    """Hesitations the hypothesis has beyond the reference's own count of each: the fillers that leaked through.

    Asymmetric on purpose. A filler the speaker did not say (by the reference) is a leak; one the reference has
    and the hypothesis lacks is not credited here, and it stays a deletion in every WER, because hypotheses are
    never stripped of fillers before scoring: a model cannot lower its WER by emitting them.
    """
    ref = _hesitation_counts(ref_text, language)
    return sum(max(0, n - ref[word]) for word, n in _hesitation_counts(hyp_text, language).items())


def technical_tokens(text: str) -> list[str]:
    """Case-folded tokens of `text` whose exact spelling matters: numbers, acronyms, identifiers, technical terms.

    A token is technical when it holds a digit, an underscore or slash, an inner hyphen or two capitals in a
    row, or when it is one of `TECHNICAL_TERMS`. Capitals mark an acronym only in text that also has lowercase
    letters: in an all-capitals transcript (LibriSpeech) they say nothing. Punctuation around a token is dropped
    (``FP16,`` is ``fp16``).
    """
    cased = any(ch.islower() for ch in text)
    out: list[str] = []
    for raw in text.translate(_CHAR_FOLD).split():
        tok = raw.strip(_EDGE_PUNCT)
        shaped = _TECH_SHAPE_RE.search(tok) or (cased and _ACRONYM_RE.search(tok))
        if tok and (shaped or tok.casefold() in TECHNICAL_TERMS):
            out.append(tok.casefold())
    return out


def tech_recall_counts(ref_text: str, hyp_text: str) -> tuple[int, int]:
    """(found, total) technical reference tokens the hypothesis reproduces exactly, ignoring case and order.

    Each hypothesis token answers for at most one reference token, so a term spoken twice must be written twice.
    """
    wanted = Counter(technical_tokens(ref_text))
    written = Counter(raw.strip(_EDGE_PUNCT).casefold() for raw in hyp_text.translate(_CHAR_FOLD).split())
    return sum(min(n, written[tok]) for tok, n in wanted.items()), sum(wanted.values())


def punct_marks(text: str) -> Counter[str]:
    """How often each of ``.``, ``,`` and ``?`` ends a token; title and ``a.m.`` / ``p.m.`` periods are not marks."""
    folded = _MERIDIEM_RE.sub(r"\1m", _TITLE_DOT_RE.sub(r"\1", text.translate(_CHAR_FOLD)).lower())
    return Counter(_PUNCT_RE.findall(folded))


def punct_f1_counts(ref_text: str, hyp_text: str) -> tuple[int, int, int]:
    """(matched, reference, hypothesis) punctuation marks, matched per mark by count: 2 TP / (ref + hyp) is the F1.

    It compares how densely each mark is used, not where: a transcript with the right number of commas scores
    full marks even if one sits a word early.
    """
    ref, hyp = punct_marks(ref_text), punct_marks(hyp_text)
    return sum(min(n, hyp[mark]) for mark, n in ref.items()), sum(ref.values()), sum(hyp.values())


def words_with_terminal_punct(text: str, *, lang: str = "en") -> list[tuple[str, str]]:
    """Canonical words paired with any sentence/clause mark ('.', ',', '?', '!') terminating their span."""
    lang_key = lang.lower().strip()
    if lang_key in ("detect", "multi"):
        lang_key = detect_norm_language(text)
    folded = text.translate(_CHAR_FOLD).replace("¿", " ").replace("¡", " ")
    folded = _MERIDIEM_RE.sub(r"\1m", _MULTI_TITLE_DOT_RE.sub(r"\1", folded))
    if lang_key in ("de", "de+en"):
        folded = _DE_ZB_RE.sub(" zum beispiel ", folded)
    if lang_key in ("de", "fr", "es", "it", "nl"):
        folded = _EU_THOUSANDS_DOT_RE.sub("", folded)
        folded = _EU_DECIMAL_COMMA_RE.sub(f" {_EU_DEC_WORD[lang_key]} ", folded)
    elif lang_key in ("en", "de+en"):
        folded = _EN_THOUSANDS_COMMA_RE.sub("", folded)
        folded = _EN_CURRENCY_CENTS_RE.sub(
            lambda m: (
                f"{m.group(2)} {_EN_CURRENCIES[m.group(1)][0 if int(m.group(2)) == 1 else 1]}"
                + (
                    ""
                    if int(m.group(3)) == 0
                    else f" {int(m.group(3))} {_EN_CURRENCIES[m.group(1)][2 if int(m.group(3)) == 1 else 3]}"
                )
            ),
            folded,
        )
        folded = _EN_DECIMAL_DOT_RE.sub(" point ", folded)

    parts = _ALL_PUNCT_SPLIT_RE.split(folded)
    out: list[tuple[str, str]] = []
    idx = 0
    while idx < len(parts):
        chunk = parts[idx]
        mark = parts[idx + 1] if (idx + 1 < len(parts) and parts[idx + 1] in ALL_PUNCT_MARKS) else ""
        idx += 2 if mark else 1
        words = (
            normalize_asr_words(chunk, lang=lang_key)
            if lang_key in SUPPORTED_NORM_LANGUAGES
            else normalize_asr_words(chunk, language=lang_key)
        )
        if not words:
            if mark and out and not out[-1][1]:
                out[-1] = (out[-1][0], mark)
            continue
        for w in words[:-1]:
            out.append((w, ""))
        out.append((words[-1], mark))
    return out


def count_adjacent_duplicates(ref_text: str, hyp_text: str) -> int:
    """Consecutive repeated normalized words in ``hyp_text`` beyond those legitimately present in ``ref_text``.

    Asymmetric like ``count_leaked_fillers``: catches live-streaming seam stutters (``"Maybe. Maybe."``, ``"Do Do"``)
    without false-positiving on legitimate reference repeats such as ``"had had"`` or ``"that that"``.
    """

    def _adjacent_counts(text: str) -> Counter[str]:
        words = normalize_words(text)
        return Counter(b for a, b in zip(words, words[1:], strict=False) if a == b)

    ref = _adjacent_counts(ref_text)
    return sum(max(0, n - ref[word]) for word, n in _adjacent_counts(hyp_text).items())


def count_mid_breaks(text: str) -> int:
    """Counts spurious sentence boundaries (``. Capital``) inside a single sentence, ignoring title periods."""
    return len(_MID_BREAK_RE.findall(_TITLE_DOT_RE.sub(r"\1", text.strip())))
