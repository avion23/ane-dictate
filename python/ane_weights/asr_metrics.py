"""Pure ASR text normalization, canonical ITN expansion, optimal Levenshtein alignment, and metric aggregation.

Word and character error rates (raw, canonical per language, and the Hugging Face OpenASR leaderboard form),
technical-term recall, punctuation F1, confidence calibration, streaming commit lag, language-aware hesitation
counts, and the statistics that say whether a WER difference is real: Wilson intervals, the one-word quantum of a
denominator, and a paired utterance-level bootstrap with an exact sign test. Zero I/O: every function operates
purely on strings, token lists, and in-memory utterance dictionaries.
"""

from __future__ import annotations

import functools
import math
import re
import unicodedata
from collections import Counter, deque
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest

MODES: tuple[str, ...] = ("batch", "live")
CALIBRATION_BINS = 10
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

WILSON_Z95 = 1.959963984540054  # the 97.5 % quantile of the standard normal distribution
MDE_REFERENCE_WER = 0.03
_BOOTSTRAP_CHUNK = 256  # replicates drawn at once: bounds the index matrix at 256 x utterances
# metric of `paired_wer_bootstrap` -> (substitutions, deletions, insertions, reference words) keys of a scored row
_WER_METRIC_KEYS: dict[str, tuple[str, str, str, str]] = {
    "raw": ("sub", "del", "ins", "ref_words"),
    "norm": ("norm_sub", "norm_del", "norm_ins", "norm_ref_words"),
    "open_asr": ("open_asr_sub", "open_asr_del", "open_asr_ins", "open_asr_ref_words"),
}


_KEEP_OPEN_ASR_MARKS: frozenset[str] = frozenset({"\u3099", "\u309a"})


_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_WORD_CHAR_OK_CACHE: dict[str, bool] = {
    chr(c): (chr(c) == "'" or unicodedata.category(chr(c))[0] in ("L", "M", "N"))
    for c in range(256)
}


def _extract_word_tokens(text: str, *, strip_edge_apostrophe: bool = True) -> list[str]:
    """Splits text into word tokens keeping Unicode letters (L), marks (M), numbers (N), and inner apostrophes."""
    if text.isascii():
        raw = _ASCII_WORD_RE.findall(text)
        if not strip_edge_apostrophe:
            return raw
        return [t for tok in raw if (t := tok.strip("'"))]
    tokens: list[str] = []
    buf: list[str] = []
    cache = _WORD_CHAR_OK_CACHE
    cat_fn = unicodedata.category
    for ch in text:
        ok = cache.get(ch)
        if ok is None:
            ok = cat_fn(ch)[0] in ("L", "M", "N")
            if len(cache) < 4096:
                cache[ch] = ok
        if ok:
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


_EN_CURRENCIES: dict[str, tuple[str, str, str, str]] = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
}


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
_EU_NUMBER_RE = re.compile(
    r"(?<!\w)([\$€£])?\s*(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?\s*(%|\$|€|£)?(?!\w)"
)
_DE_ZB_RE = re.compile(r"\bz\.\s*b\.", re.IGNORECASE)
_DE_TIME_UHR_RE = re.compile(r"(?<!\w)(\d{1,2}):(\d{2})\s*uhr\b", re.IGNORECASE)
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

_LANG_DETECT_MARKERS: dict[str, frozenset[str]] = {
    "de": frozenset({"der", "die", "das", "und", "wir", "ich", "nicht", "uhr", "mit", "am", "im", "vor", "für"}),
    "fr": frozenset({"le", "la", "les", "des", "dans", "pour", "avec", "est", "une", "sur", "avant", "merci"}),
    "es": frozenset({"el", "los", "las", "una", "para", "con", "por", "está", "antes", "buenos", "días", "hola"}),
    "it": frozenset({"il", "gli", "nel", "nella", "della", "sono", "prima", "buongiorno", "nostro", "alle"}),
    "en": frozenset({"hello", "the", "today", "and", "please", "with", "this", "that", "you"}),
    "nl": frozenset({"het", "een", "van", "voor", "naar", "maar", "niet", "kantoor", "vergadering", "goedemorgen"}),
}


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
    title_dot_re = re.compile(r"\b(" + "|".join(titles) + r")\.(?!\w)")
    t = title_dot_re.sub(lambda m: " " + titles[m.group(1)] + " ", t)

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
    if re.search(r"\buhr\b", t) or any(w in t.split() for w in ("wir", "er", "das", "die", "der", "morgen", "um")):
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


def wilson_interval_pct(k: int, n: int, *, z: float = WILSON_Z95) -> tuple[float, float] | None:
    """Wilson score interval, in percent, of a proportion with `k` events in `n` trials; None without trials.

    (p + z^2/2n -+ z sqrt(p(1-p)/n + z^2/4n^2)) / (1 + z^2/n) with p = k/n: unlike the normal approximation
    it stays inside [0, 100] and has a positive width at k = 0, where "0 errors in 17 words" still allows 18 %.
    The default z gives the 95 % interval.
    """
    if n <= 0:
        return None
    if not 0 <= k <= n:
        raise ValueError(f"wilson_interval_pct needs 0 <= k <= n, got k={k}, n={n}")
    if not (math.isfinite(z) and z > 0.0):
        raise ValueError(f"wilson_interval_pct needs a finite z > 0, got {z}")
    p = k / n
    z2n = z * z / n
    centre = p + z2n / 2.0
    half = z * math.sqrt(p * (1.0 - p) / n + z2n / (4.0 * n))
    scale = 100.0 / (1.0 + z2n)
    # At k = 0 and k = n the bounds are 0 and 100 exactly; the closed form only reaches them up to rounding.
    low = 0.0 if k == 0 else max(0.0, scale * (centre - half))
    high = 100.0 if k == n else min(100.0, scale * (centre + half))
    return low, high


def min_detectable_wer_delta_pct(ref_words: int) -> dict[str, float] | None:
    """How small a WER change `ref_words` reference words can show at all; None without words.

    ``one_word_quantum_pct`` is the step of the WER itself: one word error more or less moves it by 100 / N, so no
    smaller difference exists on this denominator. ``mde95_at_3pct_wer`` is the 95 % half-width of the difference
    of two WERs near 3 % if words erred independently, z sqrt(2 p (1 - p) / N) in points: differences below it are
    within sampling noise of two unpaired runs. `paired_wer_bootstrap` gives the sharper, paired answer.
    """
    if ref_words <= 0:
        return None
    p = MDE_REFERENCE_WER
    return {
        "one_word_quantum_pct": 100.0 / ref_words,
        "mde95_at_3pct_wer": 100.0 * WILSON_Z95 * math.sqrt(2.0 * p * (1.0 - p) / ref_words),
    }


CLUSTER_FIELDS: tuple[str, ...] = ("cluster_id", "source_id", "speaker_id", "speaker")
AUDIO_HASH_FIELDS: tuple[str, ...] = ("wav_sha256", "audio_sha256", "audio_hash")


def paired_cluster_id(a: dict[str, Any], b: dict[str, Any], clip_key: str) -> str:
    """Resolves shared speaker/source/cluster identifier for correlated utterance aggregation."""
    hashes = {row[hk] for row in (a, b) for hk in AUDIO_HASH_FIELDS if row.get(hk)}
    if len(hashes) > 1:
        raise ValueError(f"Audio hash mismatch for {clip_key!r}")
    for field in CLUSTER_FIELDS:
        va = a.get(field)
        vb = b.get(field)
        sa = str(va).strip() if va is not None and str(va).strip() else None
        sb = str(vb).strip() if vb is not None and str(vb).strip() else None
        if sa is not None and sb is not None and sa != sb:
            raise ValueError(f"Cluster identifier mismatch for {clip_key!r} ({field}): {sa!r} vs {sb!r}")
        if sa is not None or sb is not None:
            return f"{field}:{sa or sb}"
    return clip_key


def _pair_key(row: dict[str, Any]) -> str:
    """What identifies the utterance of a scored row across two runs: category and name, else the WAV path."""
    if row.get("name") is not None:
        return f"{row.get('category', '')}/{row['name']}"
    if row.get("wav") is None:
        raise ValueError("a row to pair needs a 'name' or a 'wav'")
    return str(row["wav"])


def _keyed(rows: Sequence[dict[str, Any]], what: str) -> dict[str, dict[str, Any]]:
    keyed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = _pair_key(row)
        if key in keyed:
            raise ValueError(f"{what} rows contain {key!r} twice")
        keyed[key] = row
    return keyed


def sign_test_p_value(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test of wins against losses under p = 1/2 (ties left out); 1.0 without either."""
    if wins < 0 or losses < 0:
        raise ValueError(f"sign test needs non-negative counts, got {wins} and {losses}")
    n = wins + losses
    if n == 0:
        return 1.0
    return float(binomtest(min(wins, losses), n, p=0.5).pvalue)


def paired_wer_bootstrap(
    baseline_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
    *,
    metric: str = "norm",
    n_boot: int = 2000,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Whether the candidate's WER differs from the baseline's on the same utterances, with its uncertainty.

    Rows (of `score_row`) are paired by category and name, else by WAV path; both runs must hold the same
    utterances with the same reference length. Utterances without reference words are left out (no WER is
    defined on them) and counted in ``excluded_empty_reference``. ``delta_wer_pct`` = candidate - baseline of the
    pooled WER (errors summed over reference words summed), so negative is an improvement.

    The interval is the percentile bootstrap over utterances (Bisani & Ney 2004): `n_boot` resamples of the
    utterance set with replacement, each giving the pooled delta of its draw; words within an utterance err
    together, so resampling words would understate the variance. It is deterministic in `seed`.
    ``prob_improved`` is the share of resamples with a negative delta, ``statistically_significant_95`` whether the
    95 % interval excludes zero. ``wins`` / ``losses`` / ``ties`` count utterances with fewer / more / as many
    errors, and ``sign_test_p_value`` is the exact two-sided binomial test of wins against losses.
    O(n_boot * utterances) time, at most 64 resamples in memory at once.
    """
    if metric not in _WER_METRIC_KEYS:
        raise ValueError(f"unknown metric {metric!r}: expected one of {tuple(_WER_METRIC_KEYS)}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    sub_key, del_key, ins_key, ref_key = _WER_METRIC_KEYS[metric]
    base, cand = _keyed(baseline_rows, "baseline"), _keyed(candidate_rows, "candidate")
    if base.keys() != cand.keys():
        only = sorted(base.keys() ^ cand.keys())
        raise ValueError(f"baseline and candidate hold different utterances ({len(only)} unpaired, e.g. {only[:3]})")
    base_err: list[int] = []
    cand_err: list[int] = []
    refs: list[int] = []
    excluded = 0
    clusters: dict[str, list[int]] = {}
    for key, b in base.items():
        c = cand[key]
        if b[ref_key] != c[ref_key]:
            raise ValueError(f"{key!r}: {b[ref_key]} reference words in the baseline, {c[ref_key]} in the candidate")
        if b.get("ref") != c.get("ref") or resolve_item_language(b) != resolve_item_language(c):
            raise ValueError(f"{key!r}: reference text or language mismatch")
        cluster = paired_cluster_id(b, c, key)
        if b[ref_key] == 0:
            excluded += 1
            continue
        clusters.setdefault(cluster, []).append(len(refs))
        refs.append(int(b[ref_key]))
        base_err.append(int(b[sub_key] + b[del_key] + b[ins_key]))
        cand_err.append(int(c[sub_key] + c[del_key] + c[ins_key]))
    if not refs:
        raise ValueError("no paired utterance has reference words: the WER is undefined")
    ref_arr = np.asarray(refs, dtype=np.int64)
    diff_arr = np.asarray(cand_err, dtype=np.int64) - np.asarray(base_err, dtype=np.int64)
    total_ref = int(ref_arr.sum())
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    n = len(clusters)
    utt_wins = int(np.sum(diff_arr < 0))
    utt_losses = int(np.sum(diff_arr > 0))
    if n < len(refs):
        ref_arr = np.array([ref_arr[pos].sum() for pos in clusters.values()])
        diff_arr = np.array([diff_arr[pos].sum() for pos in clusters.values()])
    cluster_wins = int(np.sum(diff_arr < 0))
    cluster_losses = int(np.sum(diff_arr > 0))
    boot_chunk = min(_BOOTSTRAP_CHUNK, 64)
    for start in range(0, n_boot, boot_chunk):
        draw = rng.integers(0, n, size=(min(boot_chunk, n_boot - start), n))
        deltas[start : start + len(draw)] = 100.0 * diff_arr[draw].sum(axis=1) / ref_arr[draw].sum(axis=1)
    low, high = (float(q) for q in np.percentile(deltas, [2.5, 97.5]))
    return {
        "metric": metric,
        "utterances": len(refs),
        "independent_clusters": n,
        "excluded_empty_reference": excluded,
        "ref_words": total_ref,
        "baseline_wer_pct": 100.0 * sum(base_err) / total_ref,
        "candidate_wer_pct": 100.0 * sum(cand_err) / total_ref,
        "delta_wer_pct": 100.0 * int(diff_arr.sum()) / total_ref,
        "ci95_low_pct": low,
        "ci95_high_pct": high,
        "prob_improved": float(np.mean(deltas < 0.0)),
        "statistically_significant_95": n >= 2 and bool(high < 0.0 or low > 0.0),
        "wins": utt_wins,
        "losses": utt_losses,
        "ties": len(refs) - utt_wins - utt_losses,
        "cluster_wins": cluster_wins,
        "cluster_losses": cluster_losses,
        "cluster_ties": n - cluster_wins - cluster_losses,
        "sign_test_p_value": sign_test_p_value(cluster_wins, cluster_losses),
        "one_word_quantum_pct": 100.0 / total_ref,
        "n_boot": n_boot,
        "seed": seed,
    }


def wer_counts(
    ref_text: str,
    hyp_text: str,
    *,
    language: str | None = "en",
    ref_words: Sequence[str] | None = None,
    hyp_words: Sequence[str] | None = None,
    norm_ref_words: Sequence[str] | None = None,
    norm_hyp_words: Sequence[str] | None = None,
) -> dict[str, int]:
    """Word error counts of one utterance under the three normalizers, keyed as `score_row` keys them.

    ``ref_words``, ``hyp_words``, ``sub``, ``del``, ``ins`` on raw words; the same with the prefix ``norm_`` on the
    canonical words of `language` and with ``open_asr_`` on the OpenASR leaderboard words. A function of the two
    texts alone, so two saved reports can be rescored with one normalizer version before they are compared.
    """
    raw_ref = normalize_words(ref_text) if ref_words is None else ref_words
    raw_hyp = normalize_words(hyp_text) if hyp_words is None else hyp_words
    raw_sub, raw_del, raw_ins = edit_ops(raw_ref, raw_hyp)

    norm_ref = normalize_asr_words(ref_text, language=language) if norm_ref_words is None else norm_ref_words
    norm_hyp = normalize_asr_words(hyp_text, language=language) if norm_hyp_words is None else norm_hyp_words
    norm_sub, norm_del, norm_ins = edit_ops(norm_ref, norm_hyp)

    if _language_code(language) in _ENGLISH_LANGUAGES:
        open_ref, open_hyp = norm_ref, norm_hyp
        open_sub, open_del, open_ins = norm_sub, norm_del, norm_ins
    else:
        open_ref = normalize_open_asr_words(ref_text, language=language)
        open_hyp = normalize_open_asr_words(hyp_text, language=language)
        open_sub, open_del, open_ins = edit_ops(open_ref, open_hyp)

    return {
        "ref_words": len(raw_ref),
        "hyp_words": len(raw_hyp),
        "sub": raw_sub,
        "del": raw_del,
        "ins": raw_ins,
        "norm_ref_words": len(norm_ref),
        "norm_hyp_words": len(norm_hyp),
        "norm_sub": norm_sub,
        "norm_del": norm_del,
        "norm_ins": norm_ins,
        "open_asr_ref_words": len(open_ref),
        "open_asr_hyp_words": len(open_hyp),
        "open_asr_sub": open_sub,
        "open_asr_del": open_del,
        "open_asr_ins": open_ins,
    }


_ALIGN_BITS = 20
_ALIGN_MASK = (1 << _ALIGN_BITS) - 1
_ALIGN_LIMIT = 1 << (_ALIGN_BITS - 1)
_STEP_SUB = (1 << (3 * _ALIGN_BITS)) | (1 << (2 * _ALIGN_BITS))
_STEP_DEL = (1 << (3 * _ALIGN_BITS)) | (1 << _ALIGN_BITS)
_STEP_INS = (1 << (3 * _ALIGN_BITS)) | 1


def _alignment_rows_packed(ref: Sequence[str], hyp: Sequence[str]) -> list[list[int]]:
    """Bit-packed Wagner-Fischer table for canonical `(cost, subs, dels, ins)` lexicographic alignment."""
    n_hyp = len(hyp)
    step_sub = _STEP_SUB
    step_del = _STEP_DEL
    step_ins = _STEP_INS
    prev = [j * step_ins for j in range(n_hyp + 1)]
    rows = [prev]
    for i, ref_word in enumerate(ref, 1):
        cur_val = i * step_del
        curr = [cur_val] * (n_hyp + 1)
        prev_diag = prev[0]
        for j, hyp_word in enumerate(hyp, 1):
            prev_j = prev[j]
            diag = prev_diag if ref_word == hyp_word else prev_diag + step_sub
            delete = prev_j + step_del
            insert = cur_val + step_ins
            best = diag if diag <= delete else delete
            if insert < best:
                best = insert
            curr[j] = best
            cur_val = best
            prev_diag = prev_j
        rows.append(curr)
        prev = curr
    return rows


def _alignment_rows(ref: Sequence[str], hyp: Sequence[str]) -> Iterable[list[tuple[int, int, int, int]]]:
    """Rows of the Wagner-Fischer table of the canonical optimal alignment: row i aligns ref[:i] with hyp[:j].

    Each cell is (cost, subs, dels, ins); tuple order is the lexicographic objective, and it is additive along a
    path, so the usual prefix-optimality argument of the recurrence holds for it.
    """
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    yield prev
    for i, ref_word in enumerate(ref, 1):
        curr = [(i, 0, i, 0)]
        for j, hyp_word in enumerate(hyp, 1):
            cost, subs, dels, ins = prev[j - 1]
            diag = (cost, subs, dels, ins) if ref_word == hyp_word else (cost + 1, subs + 1, dels, ins)
            cost, subs, dels, ins = prev[j]
            delete = (cost + 1, subs, dels + 1, ins)
            cost, subs, dels, ins = curr[j - 1]
            insert = (cost + 1, subs, dels, ins + 1)
            curr.append(min(diag, delete, insert))
        yield curr
        prev = curr


def edit_ops(ref: Sequence[str], hyp: Sequence[str]) -> tuple[int, int, int]:
    """Returns (substitutions, deletions, insertions) of the canonical optimal Levenshtein alignment.

    S + D + I is the edit distance and I - D == len(hyp) - len(ref), so an empty reference yields only
    insertions and an empty hypothesis only deletions. Optimal alignments can split the same distance
    differently (3 S or 1 S + 1 D + 1 I); the one with the fewest substitutions is returned, which is the one
    with the most matched words (hits = len(ref) - S - D and S + 2 D is fixed by the distance) and is unique.
    Only the newest row is kept: O(len(hyp)) memory.
    """
    n_ref = len(ref)
    n_hyp = len(hyp)
    if n_ref == 0:
        return 0, 0, n_hyp
    if n_hyp == 0:
        return 0, n_ref, 0
    # Strip exact common prefix & suffix (preserves canonical (S, D, I) identically).
    lo = 0
    lim = n_ref if n_ref < n_hyp else n_hyp
    while lo < lim and ref[lo] == hyp[lo]:
        lo += 1
    hi_r = n_ref
    hi_h = n_hyp
    while hi_r > lo and hi_h > lo and ref[hi_r - 1] == hyp[hi_h - 1]:
        hi_r -= 1
        hi_h -= 1
    if lo == hi_r:
        return 0, 0, hi_h - lo
    if lo == hi_h:
        return 0, hi_r - lo, 0
    ref = ref[lo:hi_r]
    hyp = hyp[lo:hi_h]
    n_ref = len(ref)
    n_hyp = len(hyp)
    if n_ref + n_hyp < _ALIGN_LIMIT:
        step_sub = _STEP_SUB
        step_del = _STEP_DEL
        step_ins = _STEP_INS
        prev = [j * step_ins for j in range(n_hyp + 1)]
        for i, ref_word in enumerate(ref, 1):
            cur_val = i * step_del
            prev_diag = prev[0]
            prev[0] = cur_val
            for j, hyp_word in enumerate(hyp, 1):
                prev_j = prev[j]
                diag = prev_diag if ref_word == hyp_word else prev_diag + step_sub
                delete = prev_j + step_del
                insert = cur_val + step_ins
                best = diag if diag <= delete else delete
                if insert < best:
                    best = insert
                prev[j] = best
                cur_val = best
                prev_diag = prev_j
        cell = prev[-1]
        mask = _ALIGN_MASK
        return (cell >> (2 * _ALIGN_BITS)) & mask, (cell >> _ALIGN_BITS) & mask, cell & mask
    (last,) = deque(_alignment_rows(ref, hyp), maxlen=1)
    _, subs, dels, ins = last[-1]
    return subs, dels, ins


def hyp_word_hits(ref: Sequence[str], hyp: Sequence[str]) -> list[bool]:
    """Which hypothesis words an alignment with the counts of `edit_ops` matches to an equal reference word.

    There are len(ref) - S - D of them. Where several alignments share those counts, the one traced back from
    the end of both texts with the diagonal step preferred is taken.
    """
    n_ref = len(ref)
    n_hyp = len(hyp)
    hits = [False] * n_hyp
    if n_ref == 0 or n_hyp == 0:
        return hits
    # Strip exact common prefix & suffix (preserves end-to-start diagonal-preferred traceback identically).
    lo = 0
    lim = n_ref if n_ref < n_hyp else n_hyp
    while lo < lim and ref[lo] == hyp[lo]:
        hits[lo] = True
        lo += 1
    hi_r = n_ref
    hi_h = n_hyp
    while hi_r > lo and hi_h > lo and ref[hi_r - 1] == hyp[hi_h - 1]:
        hi_r -= 1
        hi_h -= 1
        hits[hi_h] = True
    if lo == hi_r or lo == hi_h:
        return hits
    mid_ref = ref[lo:hi_r]
    mid_hyp = hyp[lo:hi_h]
    m_ref = len(mid_ref)
    m_hyp = len(mid_hyp)
    if m_ref + m_hyp < _ALIGN_LIMIT:
        table = _alignment_rows_packed(mid_ref, mid_hyp)
        step_sub = _STEP_SUB
        step_del = _STEP_DEL
        i, j = m_ref, m_hyp
        while i > 0 and j > 0:
            cell = table[i][j]
            same = mid_ref[i - 1] == mid_hyp[j - 1]
            if table[i - 1][j - 1] == (cell if same else cell - step_sub):
                hits[lo + j - 1] = same
                i -= 1
                j -= 1
            elif table[i - 1][j] == cell - step_del:
                i -= 1
            else:
                j -= 1
        return hits
    table_t = list(_alignment_rows(mid_ref, mid_hyp))
    i, j = m_ref, m_hyp
    while i > 0 and j > 0:
        cost, subs, dels, ins = table_t[i][j]
        same = mid_ref[i - 1] == mid_hyp[j - 1]
        if table_t[i - 1][j - 1] == (cost - (not same), subs - (not same), dels, ins):
            hits[lo + j - 1] = same
            i, j = i - 1, j - 1
        elif table_t[i - 1][j] == (cost - 1, subs, dels - 1, ins):
            i -= 1
        else:
            j -= 1
    return hits


def char_distance(ref: str, hyp: str) -> int:
    """Exact Levenshtein distance between two strings, in characters.

    Myers' bit-vector algorithm in Hyyro's formulation: the column of the dynamic-programming table is held as
    the vertical +1 / -1 deltas in two integers, so one character of `hyp` costs a constant number of big-integer
    operations instead of len(ref) cell updates: O(len(hyp) * ceil(len(ref) / w)) for word size w.
    """
    if ref == hyp:
        return 0
    if not ref or not hyp:
        return len(ref) + len(hyp)
    # Exact common prefix/suffix stripping preserves Levenshtein distance identically.
    lo = 0
    n_ref = len(ref)
    n_hyp = len(hyp)
    lim = n_ref if n_ref < n_hyp else n_hyp
    while lo < lim and ref[lo] == hyp[lo]:
        lo += 1
    hi_r = n_ref
    hi_h = n_hyp
    while hi_r > lo and hi_h > lo and ref[hi_r - 1] == hyp[hi_h - 1]:
        hi_r -= 1
        hi_h -= 1
    ref = ref[lo:hi_r]
    hyp = hyp[lo:hi_h]
    if not ref or not hyp:
        return len(ref) + len(hyp)
    positions: dict[str, int] = {}
    for i, ch in enumerate(ref):
        positions[ch] = positions.get(ch, 0) | (1 << i)
    mask = (1 << len(ref)) - 1
    last = 1 << (len(ref) - 1)
    plus, minus, distance = mask, 0, len(ref)
    for ch in hyp:
        eq = positions.get(ch, 0)
        diag_zero = (((eq & plus) + plus) ^ plus) | eq | minus
        horiz_plus = (minus | ~(diag_zero | plus)) & mask
        horiz_minus = plus & diag_zero
        if horiz_plus & last:
            distance += 1
        elif horiz_minus & last:
            distance -= 1
        horiz_plus = ((horiz_plus << 1) | 1) & mask
        horiz_minus = (horiz_minus << 1) & mask
        plus = (horiz_minus | ~(diag_zero | horiz_plus)) & mask
        minus = horiz_plus & diag_zero
    return distance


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
        folded = re.sub(r"(?<=\d)\.(?=\d{3}(?!\d))", "", folded)
        folded = re.sub(r"(?<=\d),(?=\d)", f" {_EU_DEC_WORD[lang_key]} ", folded)
    elif lang_key in ("en", "de+en"):
        folded = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", folded)
        folded = re.sub(
            r"([\$€£])(\d+)\.(\d{2})(?!\d)",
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
        folded = re.sub(r"(?<=\d)\.(?=\d)", " point ", folded)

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


def _align_last_row_packed(ref: Sequence[str], hyp: Sequence[str]) -> list[int]:
    """Final DP row of bit-packed `(cost, subs, dels, ins)` alignment in `O(len(hyp))` memory."""
    step_sub = _STEP_SUB
    step_del = _STEP_DEL
    step_ins = _STEP_INS
    prev = [j * step_ins for j in range(len(hyp) + 1)]
    for i, ref_word in enumerate(ref, 1):
        cur_val = i * step_del
        prev_diag = prev[0]
        prev[0] = cur_val
        for j, hyp_word in enumerate(hyp, 1):
            prev_j = prev[j]
            diag = prev_diag if ref_word == hyp_word else prev_diag + step_sub
            delete = prev_j + step_del
            insert = cur_val + step_ins
            best = diag if diag <= delete else delete
            if insert < best:
                best = insert
            prev[j] = best
            cur_val = best
            prev_diag = prev_j
    return prev


def _align_last_row_tuples(
    ref: Sequence[str], hyp: Sequence[str]
) -> list[tuple[int, int, int, int]]:
    """Final DP row of tuple `(cost, subs, dels, ins)` alignment in `O(len(hyp))` memory."""
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, ref_word in enumerate(ref, 1):
        cur_val = (i, 0, i, 0)
        prev_diag = prev[0]
        prev[0] = cur_val
        for j, hyp_word in enumerate(hyp, 1):
            prev_j = prev[j]
            c, s, d, ins = prev_diag
            diag = (c, s, d, ins) if ref_word == hyp_word else (c + 1, s + 1, d, ins)
            c, s, d, ins = prev_j
            delete = (c + 1, s, d + 1, ins)
            c, s, d, ins = cur_val
            insert = (c + 1, s, d, ins + 1)
            best = diag if diag <= delete else delete
            if insert < best:
                best = insert
            prev[j] = best
            cur_val = best
            prev_diag = prev_j
    return prev


_HIRSCHBERG_BASE_CELLS = 16_384


def _hirschberg_aligned_pairs(
    r_off: int,
    ref: Sequence[str],
    h_off: int,
    hyp: Sequence[str],
    out: list[tuple[int, int]],
    *,
    packed: bool,
) -> None:
    """Exact linear-space Hirschberg alignment emitting diagonal `(ref_idx, hyp_idx)` pairs."""
    nr = len(ref)
    nh = len(hyp)
    if nr == 0 or nh == 0:
        return
    if nr == 1:
        rw = ref[0]
        for j in range(nh - 1, -1, -1):
            if hyp[j] == rw:
                out.append((r_off, h_off + j))
                return
        out.append((r_off, h_off + nh - 1))
        return
    if nr * nh <= _HIRSCHBERG_BASE_CELLS:
        if packed:
            table_p = _alignment_rows_packed(ref, hyp)
            step_sub = _STEP_SUB
            step_del = _STEP_DEL
            i, j = nr, nh
            local: list[tuple[int, int]] = []
            while i > 0 and j > 0:
                cell = table_p[i][j]
                same = ref[i - 1] == hyp[j - 1]
                if table_p[i - 1][j - 1] == (cell if same else cell - step_sub):
                    local.append((r_off + i - 1, h_off + j - 1))
                    i -= 1
                    j -= 1
                elif table_p[i - 1][j] == cell - step_del:
                    i -= 1
                else:
                    j -= 1
        else:
            table = list(_alignment_rows(ref, hyp))
            i, j = nr, nh
            local = []
            while i > 0 and j > 0:
                cost, subs, dels, ins = table[i][j]
                same = ref[i - 1] == hyp[j - 1]
                if table[i - 1][j - 1] == (cost - (not same), subs - (not same), dels, ins):
                    local.append((r_off + i - 1, h_off + j - 1))
                    i -= 1
                    j -= 1
                elif table[i - 1][j] == (cost - 1, subs, dels - 1, ins):
                    i -= 1
                else:
                    j -= 1
        local.reverse()
        out.extend(local)
        return

    mid = nr // 2
    if packed:
        fwd = _align_last_row_packed(ref[:mid], hyp)
        bwd = _align_last_row_packed(ref[mid:][::-1], hyp[::-1])
        split = 0
        best_cost = fwd[0] + bwd[nh]
        for j in range(1, nh + 1):
            cand = fwd[j] + bwd[nh - j]
            if cand <= best_cost:
                best_cost = cand
                split = j
    else:
        fwd_t = _align_last_row_tuples(ref[:mid], hyp)
        bwd_t = _align_last_row_tuples(ref[mid:][::-1], hyp[::-1])
        split = 0
        fa, ba = fwd_t[0], bwd_t[nh]
        best_t = (fa[0] + ba[0], fa[1] + ba[1], fa[2] + ba[2], fa[3] + ba[3])
        for j in range(1, nh + 1):
            fa, ba = fwd_t[j], bwd_t[nh - j]
            cand_t = (fa[0] + ba[0], fa[1] + ba[1], fa[2] + ba[2], fa[3] + ba[3])
            if cand_t <= best_t:
                best_t = cand_t
                split = j
    _hirschberg_aligned_pairs(r_off, ref[:mid], h_off, hyp[:split], out, packed=packed)
    _hirschberg_aligned_pairs(r_off + mid, ref[mid:], h_off + split, hyp[split:], out, packed=packed)


def aligned_punct_counts(
    ref_text: str,
    hyp_text: str,
    *,
    lang: str = "en",
) -> dict[str, tuple[int, int, int]]:
    """Positionally word-aligned (tp, ref_count, hyp_count) for each mark in ('.', ',', '?', '!') and 'all'."""
    ref_wp = words_with_terminal_punct(ref_text, lang=lang)
    hyp_wp = words_with_terminal_punct(hyp_text, lang=lang)
    ref_words = [w for w, _ in ref_wp]
    hyp_words = [w for w, _ in hyp_wp]

    n_ref_w = len(ref_words)
    n_hyp_w = len(hyp_words)
    # Strip exact common prefix & suffix (preserves optimal (cost, S, D, I) in O(N) for near-matching transcripts).
    lo = 0
    lim = n_ref_w if n_ref_w < n_hyp_w else n_hyp_w
    while lo < lim and ref_words[lo] == hyp_words[lo]:
        lo += 1
    hi_r = n_ref_w
    hi_h = n_hyp_w
    while hi_r > lo and hi_h > lo and ref_words[hi_r - 1] == hyp_words[hi_h - 1]:
        hi_r -= 1
        hi_h -= 1

    aligned_pairs: list[tuple[int, int]] = [(k, k) for k in range(lo)]
    mid_r = ref_words[lo:hi_r]
    mid_h = hyp_words[lo:hi_h]
    _hirschberg_aligned_pairs(
        lo,
        mid_r,
        lo,
        mid_h,
        aligned_pairs,
        packed=(len(mid_r) + len(mid_h) < _ALIGN_LIMIT),
    )
    tail_len = n_ref_w - hi_r
    for k in range(tail_len):
        aligned_pairs.append((hi_r + k, hi_h + k))

    tp_by_mark: Counter[str] = Counter()
    for ri, hj in aligned_pairs:
        rm, hm = ref_wp[ri][1], hyp_wp[hj][1]
        if rm and rm == hm:
            tp_by_mark[rm] += 1

    ref_by_mark = Counter(m for _, m in ref_wp if m)
    hyp_by_mark = Counter(m for _, m in hyp_wp if m)
    out: dict[str, tuple[int, int, int]] = {}
    for m in ALL_PUNCT_MARKS:
        out[m] = (tp_by_mark[m], ref_by_mark[m], hyp_by_mark[m])
    out["all"] = (
        sum(tp_by_mark.values()),
        sum(ref_by_mark.values()),
        sum(hyp_by_mark.values()),
    )
    return out


def nearest_rank(values: Sequence[float], percent: int) -> float:
    """The smallest value with at least `percent` % of `values` at or below it (1 <= percent <= 100)."""
    if not values or not 1 <= percent <= 100:
        raise ValueError("nearest_rank needs values and a percentage in [1, 100]")
    return sorted(values)[(percent * len(values) + 99) // 100 - 1]


def calibration_bins(confidences: Sequence[float | None], correct: Sequence[bool]) -> list[list[float]]:
    """Per equal-width confidence bin: [words, sum of confidences, correct words]; ``None`` confidences are skipped.

    The bins are the sufficient statistic of the expected calibration error and add up across clips.
    """
    if len(confidences) != len(correct):
        raise ValueError(f"{len(confidences)} confidences for {len(correct)} words")
    bins = [[0, 0.0, 0] for _ in range(CALIBRATION_BINS)]
    for conf, ok in zip(confidences, correct, strict=True):
        if conf is None:
            continue
        if not (math.isfinite(conf) and 0.0 <= conf <= 1.0):
            raise ValueError(f"confidence outside [0, 1]: {conf!r}")
        cell = bins[min(int(conf * CALIBRATION_BINS), CALIBRATION_BINS - 1)]
        cell[0] += 1
        cell[1] += conf
        cell[2] += bool(ok)
    return bins


def expected_calibration_error(bins: Sequence[Sequence[float]]) -> float | None:
    """ECE = sum over bins of (n_bin / n) * |accuracy_bin - mean confidence_bin|; None without any word."""
    total = sum(cell[0] for cell in bins)
    if not total:
        return None
    return sum(abs(cell[2] - cell[1]) for cell in bins) / total


def word_correctness(ref_text: str, hyp_text: str) -> list[bool | None]:
    """Per hypothesis word, split as eval-stream splits: whether the raw-word alignment matches all of it.

    A word can normalize to several tokens (``$28.75`` is ``28 75``), all of which must match; one without any
    token (a lone dash) is ``None``. Correctness is judged on raw words, so a written-out number counts as wrong.
    """
    words = [normalize_words(word) for word in _TYPED_SPLIT_RE.split(hyp_text) if word]
    hits = iter(hyp_word_hits(normalize_words(ref_text), [tok for word in words for tok in word]))
    out: list[bool | None] = []
    for word in words:
        matched = [next(hits) for _ in word]
        out.append(all(matched) if matched else None)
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
    return len(re.findall(r"[.!?]\s+[A-Z]", _TITLE_DOT_RE.sub(r"\1", text.strip())))


def parse_config(cfg: str) -> tuple[str, str, str]:
    """Splits ``backend:precision:mode``; the mode must be one eval-stream implements."""
    parts = cfg.split(":")
    if len(parts) != 3 or not all(parts) or parts[2] not in MODES:
        raise ValueError(f"config {cfg!r}: expected backend:precision:mode with mode in {MODES}")
    return parts[0], parts[1], parts[2]


def plan_runs(configs: Iterable[tuple[str, str, str]]) -> list[tuple[str, str, tuple[str, ...]]]:
    """Groups (backend, precision, mode) configs into one eval-stream run per model.

    Loading the model dominates a short run, so every mode asked of one (backend, precision) shares a single
    load. Runs come in order of first appearance, their modes in the order of `MODES`.
    """
    modes: dict[tuple[str, str], set[str]] = {}
    for backend, precision, mode in configs:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}: expected one of {MODES}")
        modes.setdefault((backend, precision), set()).add(mode)
    return [(*model, tuple(m for m in MODES if m in asked)) for model, asked in modes.items()]


def mode_argument(modes: Sequence[str]) -> str:
    """The eval-stream ``--mode`` value for a run of `modes`: the mode itself, or ``both`` for batch and live."""
    if len(modes) == 1 and modes[0] in MODES:
        return modes[0]
    if tuple(modes) == MODES:
        return "both"
    raise ValueError(f"modes {tuple(modes)!r}: expected one of {MODES} or both in that order")


def split_rows_by_mode(rows: Iterable[dict[str, Any]], modes: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """Separates the rows of one eval-stream run by their ``mode``, keeping clip order within each mode."""
    by_mode: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
    for row in rows:
        if row.get("mode") not in by_mode:
            raise RuntimeError(f"result row with mode {row.get('mode')!r} in a run of {tuple(modes)}")
        by_mode[row["mode"]].append(row)
    return by_mode


def pair_rows(items: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]]) -> None:
    """Checks that eval-stream answered every clip, in order.

    Scoring a row against another clip's reference would produce a plausible but meaningless WER.
    """
    if len(rows) != len(items):
        raise RuntimeError(f"expected {len(items)} result rows, got {len(rows)}")
    for item, row in zip(items, rows, strict=True):
        if row["wav"] != item["wav"]:
            raise RuntimeError(f"result row for {row['wav']!r} where {item['wav']!r} was expected")


def _commit_lags(row: dict[str, Any]) -> tuple[list[float] | None, float | None, float | None]:
    """(word lags, mean, 90th percentile) of the commit lag eval-stream reports for a live clip, None when absent.

    Word-level lags (``word_lags_ms``, null for a word without a timestamp) give the statistics themselves; a row
    with only ``mean_commit_lag_ms`` / ``p90_commit_lag_ms`` keeps those.
    """
    if row.get("word_lags_ms") is not None:
        lags = [float(lag) for lag in row["word_lags_ms"] if lag is not None]
        if not all(math.isfinite(lag) for lag in lags):
            raise ValueError("non-finite word lag")
        if not lags:
            return [], None, None
        return lags, round(sum(lags) / len(lags), 1), nearest_rank(lags, 90)
    return None, row.get("mean_commit_lag_ms"), row.get("p90_commit_lag_ms")


def score_row(
    item: dict[str, Any],
    row: dict[str, Any],
    *,
    mid_break_categories: Iterable[str] = ("clause_pauses_breaths",),
    language: str | None = None,
) -> dict[str, Any]:
    """Scores one transcribed clip against its ground-truth item.

    Word and character error counts on raw and canonical ITN text, technical-token recall and punctuation counts
    come from the two texts alone. Three word error counts are kept side by side: raw (``sub`` ...), canonical in
    the clip's language (``norm_*``, diacritics kept outside English) and the HF OpenASR leaderboard form
    (``open_asr_*``, diacritics folded). The language is `language`, else the item's ``language``, else English.
    ``leaked_fillers`` counts hesitations the hypothesis has beyond the reference; the hypothesis is scored as
    written, fillers included. ``valid_frames`` / ``bucket_frames`` (encoder frames of the clip and of the bucket
    it ran in) are passed through when eval-stream reports them. Streaming metadata of the row is optional:
    ``word_confs`` (one confidence or null per whitespace-separated word of the text) yields the calibration bins,
    ``word_lags_ms`` or the per-clip ``mean_commit_lag_ms`` / ``p90_commit_lag_ms`` the commit lag, and ``wall_ms``
    the real-time factor.
    """
    ref_text = item["ref"]
    hyp_text = row["text"]
    lang = resolve_item_language(item, language=language)
    ref_w = normalize_words(ref_text)
    hyp_w = normalize_words(hyp_text)
    norm_ref_w = normalize_asr_words(ref_text, language=lang)
    norm_hyp_w = normalize_asr_words(hyp_text, language=lang)
    counts = wer_counts(
        ref_text,
        hyp_text,
        language=lang,
        ref_words=ref_w,
        hyp_words=hyp_w,
        norm_ref_words=norm_ref_w,
        norm_hyp_words=norm_hyp_w,
    )
    ref_chars, norm_ref_chars = " ".join(ref_w), " ".join(norm_ref_w)
    char_errors = char_distance(ref_chars, " ".join(hyp_w))
    norm_char_errors = char_distance(norm_ref_chars, " ".join(norm_hyp_w))
    tech_hit, tech_ref = tech_recall_counts(ref_text, hyp_text)
    punct_tp, punct_ref, punct_hyp = punct_f1_counts(ref_text, hyp_text)
    aligned_punct = aligned_punct_counts(ref_text, hyp_text, lang=lang)
    ap_tp, ap_ref, ap_hyp = aligned_punct["all"]
    q_tp, q_ref, q_hyp = aligned_punct["?"]
    bins = None
    scored_confs: list[float] | None = None
    scored_hits: list[bool] | None = None
    if row.get("word_confs") is not None:
        correct = word_correctness(ref_text, hyp_text)
        if len(row["word_confs"]) != len(correct):
            raise ValueError(f"{row.get('wav')!r}: {len(row['word_confs'])} word_confs for {len(correct)} words")
        scored = [(conf, ok) for conf, ok in zip(row["word_confs"], correct, strict=True) if ok is not None]
        bins = calibration_bins([conf for conf, _ in scored], [bool(ok) for _, ok in scored])
        paired_cw = [(float(c), bool(ok)) for c, ok in scored if c is not None]
        scored_confs = [c for c, _ in paired_cw]
        scored_hits = [ok for _, ok in paired_cw]
    lags, lag_mean, lag_p90 = _commit_lags(row)
    break_cats = set(mid_break_categories)
    return {
        **item,
        "language": lang,
        "hyp": hyp_text,
        **counts,
        "wer_pct": _ratio_pct(counts["sub"] + counts["del"] + counts["ins"], counts["ref_words"]),
        "norm_wer_pct": _ratio_pct(
            counts["norm_sub"] + counts["norm_del"] + counts["norm_ins"], counts["norm_ref_words"]
        ),
        "open_asr_wer_pct": _ratio_pct(
            counts["open_asr_sub"] + counts["open_asr_del"] + counts["open_asr_ins"], counts["open_asr_ref_words"]
        ),
        "leaked_fillers": count_leaked_fillers(ref_text, hyp_text, language=lang),
        "adjacent_duplicates": count_adjacent_duplicates(ref_text, hyp_text),
        "valid_frames": row.get("valid_frames"),
        "bucket_frames": row.get("bucket_frames"),
        "ref_chars": len(ref_chars),
        "char_errors": char_errors,
        "cer_pct": _ratio_pct(char_errors, len(ref_chars)),
        "norm_ref_chars": len(norm_ref_chars),
        "norm_char_errors": norm_char_errors,
        "norm_cer_pct": _ratio_pct(norm_char_errors, len(norm_ref_chars)),
        "tech_ref": tech_ref,
        "tech_hit": tech_hit,
        "tech_recall_pct": _ratio_pct(tech_hit, tech_ref),
        "punct_ref": punct_ref,
        "punct_hyp": punct_hyp,
        "punct_tp": punct_tp,
        "punct_f1_pct": _ratio_pct(2 * punct_tp, punct_ref + punct_hyp),
        "aligned_punct_ref": ap_ref,
        "aligned_punct_hyp": ap_hyp,
        "aligned_punct_tp": ap_tp,
        "aligned_punct_f1_pct": _ratio_pct(2 * ap_tp, ap_ref + ap_hyp),
        "question_ref": q_ref,
        "question_hyp": q_hyp,
        "question_tp": q_tp,
        "question_f1_pct": _ratio_pct(2 * q_tp, q_ref + q_hyp),
        "punct_by_mark": {
            m: {"tp": tp_m, "ref": r_m, "hyp": h_m, "f1_pct": _ratio_pct(2 * tp_m, r_m + h_m)}
            for m, (tp_m, r_m, h_m) in aligned_punct.items()
            if m != "all"
        },
        "calibration_bins": bins,
        "scored_word_confs": scored_confs,
        "scored_word_hits": scored_hits,
        "ece": _rounded(expected_calibration_error(bins) if bins is not None else None, 4),
        "commit_lags_ms": lags,
        "mean_commit_lag_ms": lag_mean,
        "p90_commit_lag_ms": lag_p90,
        "mid_breaks": count_mid_breaks(hyp_text) if item["category"] in break_cats else 0,
        "eval_count": row["eval_count"],
        "encoder_ms": row["encoder_ms"],
        "total_ms": row["total_ms"],
        "wall_ms": row.get("wall_ms"),
        "audio_s": row["audio_s"],
        "duty_pct": row["duty_pct"],
    }


def score_rows(
    items: Sequence[dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    *,
    mid_break_categories: Iterable[str] = ("clause_pauses_breaths",),
) -> list[dict[str, Any]]:
    """Pairs and scores all clips of one mode from one eval-stream invocation."""
    pair_rows(items, rows)
    break_cats = frozenset(mid_break_categories)
    return [score_row(item, row, mid_break_categories=break_cats) for item, row in zip(items, rows, strict=True)]


def _ratio_pct(numerator: float, denominator: float) -> float | None:
    """100 * numerator / denominator, or None (undefined, never 0 %) without a denominator."""
    return round(100.0 * numerator / denominator, 2) if denominator else None


def _rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


# Counts that add up across clips; every rate of a category or of the suite is a ratio of these sums.
_COUNT_KEYS: tuple[str, ...] = (
    "ref_words",
    "hyp_words",
    "sub",
    "del",
    "ins",
    "norm_ref_words",
    "norm_hyp_words",
    "norm_sub",
    "norm_del",
    "norm_ins",
    "open_asr_ref_words",
    "open_asr_hyp_words",
    "open_asr_sub",
    "open_asr_del",
    "open_asr_ins",
    "leaked_fillers",
    "adjacent_duplicates",
    "ref_chars",
    "char_errors",
    "norm_ref_chars",
    "norm_char_errors",
    "tech_ref",
    "tech_hit",
    "punct_ref",
    "punct_hyp",
    "punct_tp",
    "aligned_punct_ref",
    "aligned_punct_hyp",
    "aligned_punct_tp",
    "question_ref",
    "question_hyp",
    "question_tp",
    "mid_breaks",
    "audio_s",
    "encoder_ms",
    "eval_count",
)


def _pooled_ece(rows: Iterable[dict[str, Any]]) -> float | None:
    """ECE over the words of all rows that carry confidences; None when none does."""
    pooled = [[0, 0.0, 0] for _ in range(CALIBRATION_BINS)]
    for r in rows:
        for cell, add in zip(pooled, r.get("calibration_bins") or (), strict=False):
            for k in range(3):
                cell[k] += add[k]
    return _rounded(expected_calibration_error(pooled), 4)


def _pooled_lag(rows: Sequence[dict[str, Any]]) -> tuple[float | None, float | None]:
    """(mean, 90th percentile) commit lag in ms over the rows that report one.

    Over all their words when every such row carries word-level lags; otherwise over clips (the mean of the clip
    means and the nearest-rank 90th percentile of the clip percentiles), which is all per-clip statistics allow.
    """
    timed = [r for r in rows if r.get("mean_commit_lag_ms") is not None]
    if not timed:
        return None, None
    if all(r.get("commit_lags_ms") for r in timed):
        lags = [lag for r in timed for lag in r["commit_lags_ms"]]
        return round(sum(lags) / len(lags), 1), nearest_rank(lags, 90)
    p90s = [r["p90_commit_lag_ms"] for r in timed if r.get("p90_commit_lag_ms") is not None]
    mean = round(sum(r["mean_commit_lag_ms"] for r in timed) / len(timed), 1)
    return mean, nearest_rank(p90s, 90) if p90s else None


def padding_waste(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Encoder frames spent on padding by the rows that report their bucket; empty when none does.

    ``padding_waste_pct`` = 100 * (1 - valid_frames / bucket_frames) over the summed frames: the share of the
    fixed-shape ANE bucket (T = 32, 64 or 112) that held zero padding instead of audio.
    """
    valid = bucket = 0
    for r in rows:
        if r.get("bucket_frames") is None:
            continue
        v, b = r.get("valid_frames"), r["bucket_frames"]
        if v is None or not 0 <= v <= b or b <= 0:
            raise ValueError(f"{r.get('wav')!r}: valid_frames={v!r} with bucket_frames={b!r}")
        valid, bucket = valid + v, bucket + b
    if not bucket:
        return {}
    return {"valid_frames": valid, "bucket_frames": bucket, "padding_waste_pct": round(100.0 * (1 - valid / bucket), 2)}


def _one_word_quantum_pct(ref_words: int) -> float | None:
    quantum = min_detectable_wer_delta_pct(ref_words)
    return None if quantum is None else round(quantum["one_word_quantum_pct"], 4)


def _rates(counts: dict[str, Any], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The rates of a set of rows with the summed `counts`."""
    lag_mean, lag_p90 = _pooled_lag(rows)
    return {
        "cer_pct": _ratio_pct(counts["char_errors"], counts["ref_chars"]),
        "norm_cer_pct": _ratio_pct(counts["norm_char_errors"], counts["norm_ref_chars"]),
        "tech_recall_pct": _ratio_pct(counts["tech_hit"], counts["tech_ref"]),
        "punct_f1_pct": _ratio_pct(2 * counts["punct_tp"], counts["punct_ref"] + counts["punct_hyp"]),
        "aligned_punct_f1_pct": _ratio_pct(
            2 * counts["aligned_punct_tp"], counts["aligned_punct_ref"] + counts["aligned_punct_hyp"]
        ),
        "question_f1_pct": _ratio_pct(2 * counts["question_tp"], counts["question_ref"] + counts["question_hyp"]),
        "mean_commit_lag_ms": lag_mean,
        "p90_commit_lag_ms": lag_p90,
        "ece": _pooled_ece(rows),
    }


def summarize(
    rows: Sequence[dict[str, Any]],
    *,
    mid_break_category: str = "clause_pauses_breaths",
    nonspeech_category: str = "nonspeech_disturbances",
) -> dict[str, Any]:
    """Aggregates scored rows per category and overall speech/non-speech summary metrics.

    Error rates are sums of errors over sums of reference units, so a category without reference words has no WER
    or CER (None, never 0 %). Calibration, commit lag and the real-time factor ``rtfx`` (audio seconds per
    wall-clock second) are None unless the rows carry the eval-stream metadata they are computed from.
    ``one_word_quantum_pct`` (100 / normalized reference words, per category and over the speech categories) is the
    smallest WER change the denominator can show; ``valid_frames``, ``bucket_frames`` and ``padding_waste_pct``
    appear, per category and overall, where rows carry ``bucket_frames``.
    """
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    cats: dict[str, dict[str, Any]] = {}
    for name, members in by_cat.items():
        c: dict[str, Any] = {"clips": len(members), **{key: sum(r[key] for r in members) for key in _COUNT_KEYS}}
        raw_spoken = [r for r in members if r["ref_words"] > 0]
        norm_spoken = [r for r in members if r["norm_ref_words"] > 0]
        oasr_spoken = [r for r in members if r["open_asr_ref_words"] > 0]
        raw_char_spoken = [r for r in members if r["ref_chars"] > 0]
        norm_char_spoken = [r for r in members if r["norm_ref_chars"] > 0]
        c["wer_pct"] = _ratio_pct(
            sum(r["sub"] + r["del"] + r["ins"] for r in raw_spoken), sum(r["ref_words"] for r in raw_spoken)
        )
        c["norm_wer_pct"] = _ratio_pct(
            sum(r["norm_sub"] + r["norm_del"] + r["norm_ins"] for r in norm_spoken),
            sum(r["norm_ref_words"] for r in norm_spoken),
        )
        open_errors = sum(r["open_asr_sub"] + r["open_asr_del"] + r["open_asr_ins"] for r in oasr_spoken)
        c["open_asr_wer_pct"] = _ratio_pct(open_errors, sum(r["open_asr_ref_words"] for r in oasr_spoken))
        c["one_word_quantum_pct"] = _one_word_quantum_pct(sum(r["norm_ref_words"] for r in norm_spoken))
        c.update(padding_waste(members))
        c.update(_rates(c, members))
        c["cer_pct"] = _ratio_pct(
            sum(r["char_errors"] for r in raw_char_spoken), sum(r["ref_chars"] for r in raw_char_spoken)
        )
        c["norm_cer_pct"] = _ratio_pct(
            sum(r["norm_char_errors"] for r in norm_char_spoken), sum(r["norm_ref_chars"] for r in norm_char_spoken)
        )
        c["duty_pct"] = round(100.0 * c["encoder_ms"] / (c["audio_s"] * 1000.0), 2) if c["audio_s"] else 0.0
        cats[name] = c

    total = {key: sum(c[key] for c in cats.values()) for key in _COUNT_KEYS}

    def speech(errors: Sequence[str], reference: str) -> float | None:
        """The error rate over utterances that have a reference; empty-reference utterances never leak into WER."""
        spoken = [r for r in rows if r[reference] > 0]
        return _ratio_pct(sum(r[key] for r in spoken for key in errors), sum(r[reference] for r in spoken))

    speech_norm_ref_words = sum(r["norm_ref_words"] for r in rows if r["norm_ref_words"] > 0)
    nonspeech_rows = [r for r in rows if r["ref_words"] == 0 and r["norm_ref_words"] == 0]
    mde = min_detectable_wer_delta_pct(speech_norm_ref_words)
    walls = [r.get("wall_ms") for r in rows]
    wall_ms = round(sum(walls), 2) if walls and all(w is not None for w in walls) else None
    return {
        "overall_speech_wer_pct": speech(("sub", "del", "ins"), "ref_words"),
        "normalized_speech_wer_pct": speech(("norm_sub", "norm_del", "norm_ins"), "norm_ref_words"),
        "open_asr_speech_wer_pct": speech(("open_asr_sub", "open_asr_del", "open_asr_ins"), "open_asr_ref_words"),
        "speech_norm_ref_words": speech_norm_ref_words,
        "one_word_quantum_pct": _one_word_quantum_pct(speech_norm_ref_words),
        "mde95_at_3pct_wer": None if mde is None else round(mde["mde95_at_3pct_wer"], 4),
        "leaked_fillers": total["leaked_fillers"],
        "adjacent_duplicates": total["adjacent_duplicates"],
        **padding_waste(rows),
        "overall_speech_cer_pct": speech(("char_errors",), "ref_chars"),
        "normalized_speech_cer_pct": speech(("norm_char_errors",), "norm_ref_chars"),
        **{k: v for k, v in _rates(total, rows).items() if k not in ("cer_pct", "norm_cer_pct")},
        "audio_s": round(total["audio_s"], 3),
        "wall_ms": wall_ms,
        "rtfx": round(total["audio_s"] * 1000.0 / wall_ms, 2) if wall_ms else None,
        "nonspeech_hallucinated_words": sum(int(r["hyp_words"]) for r in nonspeech_rows),
        "clause_mid_breaks": cats.get(mid_break_category, {}).get("mid_breaks", 0),
        "categories": cats,
        "items": list(rows),
    }


def format_pct(value: float | None, undefined: str = "n/a") -> str:
    """Formats a percentage or returns ``undefined`` when the denominator is zero."""
    return undefined if value is None else f"{value:.2f}%"


def _format_number(value: float | None, digits: int, undefined: str = "n/a") -> str:
    return undefined if value is None else f"{value:.{digits}f}"


def format_wer_table(cfg: str, summary: dict[str, Any]) -> str:
    """Renders a compact Markdown table of the per-category and overall quality, latency and calibration metrics."""
    lines = [
        f"\n=== {cfg} | Overall WER: {format_pct(summary['overall_speech_wer_pct'])} | "
        f"Norm WER: {format_pct(summary['normalized_speech_wer_pct'])} | "
        f"CER: {format_pct(summary['overall_speech_cer_pct'])} | "
        f"TechRec: {format_pct(summary['tech_recall_pct'])} | "
        f"PunctF1: {_format_number(summary['punct_f1_pct'], 1)} | "
        f"Lag ms: {_format_number(summary['mean_commit_lag_ms'], 0)} "
        f"(p90 {_format_number(summary['p90_commit_lag_ms'], 0)}) | "
        f"ECE: {_format_number(summary['ece'], 3)} | "
        f"RTFx: {_format_number(summary['rtfx'], 1)} | "
        f"NonSpeech Words: {summary['nonspeech_hallucinated_words']} | "
        f"Clause Breaks: {summary['clause_mid_breaks']} | "
        f"Stutters: {summary.get('adjacent_duplicates', 0)} | "
        f"OpenASR WER: {format_pct(summary['open_asr_speech_wer_pct'])} | "
        f"RefW: {summary['speech_norm_ref_words']} | "
        f"1-word quantum: {format_pct(summary['one_word_quantum_pct'])}"
        + (f" | Pad waste: {format_pct(summary['padding_waste_pct'])}" if "padding_waste_pct" in summary else "")
        + " ===",
        "| Category | RefW | WER % | Norm WER % | CER % | TechRec % | PunctF1 | Lag ms | ECE | Enc Duty % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, v in summary["categories"].items():
        wer_s = format_pct(v["wer_pct"], f"({v['hyp_words']} words)")
        nwer_s = format_pct(v["norm_wer_pct"], f"({v['norm_hyp_words']} words)")
        lines.append(
            f"| `{cat}` | {v['ref_words']} | {wer_s} | {nwer_s} | {format_pct(v['cer_pct'])} | "
            f"{format_pct(v['tech_recall_pct'])} | {_format_number(v['punct_f1_pct'], 1)} | "
            f"{_format_number(v['mean_commit_lag_ms'], 0)} | {_format_number(v['ece'], 3)} | {v['duty_pct']:.2f}% |"
        )
    return "\n".join(lines)


__all__ = [
    "ALL_PUNCT_MARKS",
    "CALIBRATION_BINS",
    "MODES",
    "SUPPORTED_NORM_LANGUAGES",
    "TECHNICAL_TERMS",
    "WILSON_Z95",
    "aligned_punct_counts",
    "calibration_bins",
    "cardinal_words",
    "cardinal_words_lang",
    "detect_norm_language",
    "char_distance",
    "count_adjacent_duplicates",
    "count_leaked_fillers",
    "count_mid_breaks",
    "edit_ops",
    "expected_calibration_error",
    "format_pct",
    "format_wer_table",
    "hyp_word_hits",
    "is_english_language",
    "is_hesitation_token",
    "min_detectable_wer_delta_pct",
    "mode_argument",
    "nearest_rank",
    "normalize_asr_words",
    "normalize_open_asr_words",
    "normalize_words",
    "padding_waste",
    "pair_rows",
    "paired_wer_bootstrap",
    "parse_config",
    "plan_runs",
    "punct_f1_counts",
    "punct_marks",
    "resolve_item_language",
    "score_row",
    "score_rows",
    "sign_test_p_value",
    "split_rows_by_mode",
    "spoken_currency_scale",
    "summarize",
    "tech_recall_counts",
    "technical_tokens",
    "wer_counts",
    "wilson_interval_pct",
    "word_correctness",
    "words_with_terminal_punct",
]
