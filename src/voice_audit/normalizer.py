"""Text canonicalization, adversarial de-obfuscation, and spoken-number parsing."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Common Cyrillic/Greek/Latin-extended confusables used to evade keyword scanners
_HOMOGLYPH_MAP = str.maketrans(
    {
        "а": "a", "А": "A",
        "в": "b", "В": "B",
        "с": "c", "С": "C",
        "е": "e", "Е": "E",
        "н": "h", "Н": "H",
        "і": "i", "І": "I",
        "ј": "j", "Ј": "J",
        "к": "k", "К": "K",
        "м": "m", "М": "M",
        "о": "o", "О": "O",
        "р": "p", "Р": "P",
        "т": "t", "Т": "T",
        "у": "y", "У": "Y",
        "х": "x", "Х": "X",
        "ѕ": "s", "Ѕ": "S",
        "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k",
        "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "χ": "x",
        "ı": "i", "ł": "l", "ø": "o",
    }
)

_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

# Matches runs of >=3 single letters separated by spaces/dots/hyphens/underscores (e.g. "p.o.l.i.c.e")
_SPACED_LETTERS_RE = re.compile(r"(?<![a-z0-9])(?:[a-z][\s.\-_]{1,2}){2,}[a-z](?![a-z0-9])")

_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "o": "0",
    "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "k": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "cr": 10_000_000,
}

_SPOKEN_DIGIT_TOKEN_RE = re.compile(
    r"\b(?:(?:double|triple)\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)|"
    r"zero|oh|one|two|three|four|five|six|seven|eight|nine)\b",
    re.IGNORECASE,
)

_PERCENT_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|(?:percent|per\s+cent|pct)\b)", re.IGNORECASE)
_INR_NUM_RE = re.compile(
    r"(?:₹|rs\.?|inr|rupees?)\s*([\d,]+(?:\.\d+)?)\s*(k|lakh|lakhs|lac|lacs|crore|crores|cr|thousand)?\b",
    re.IGNORECASE,
)
_WORD_PERCENT_RE = re.compile(
    r"\b((?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[\s-]+)?"
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
    r"sixty|seventy|eighty|ninety))\s+(?:percent|per\s+cent)\b",
    re.IGNORECASE,
)
_WORD_INR_RE = re.compile(
    r"\b((?:(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
    r"sixty|seventy|eighty|ninety|hundred|thousand|lakh|lakhs|lac|lacs|crore|crores|"
    r"\d+(?:\.\d+)?)\s+){1,5})(?:rupees?|inr)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class NumericMention:
    value: float
    kind: str  # "percent" | "inr"
    context: str
    raw: str


@dataclass(frozen=True, slots=True)
class NormalizedText:
    raw: str
    clean: str
    matching: str
    spoken_digit_expanded: str
    numeric_mentions: tuple[NumericMention, ...]


def strip_invisible(text: str) -> str:
    """Apply NFKC normalization and drop zero-width/control format chars."""
    nfkc = unicodedata.normalize("NFKC", text)
    return "".join(
        ch for ch in nfkc
        if unicodedata.category(ch) not in {"Cf", "Cc"} or ch in ("\n", "\t", " ")
    )


def fold_homoglyphs(text: str) -> str:
    return text.translate(_HOMOGLYPH_MAP)


def _collapse_spaced_letters(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        return re.sub(r"[\s.\-_]+", "", match.group(0))

    return _SPACED_LETTERS_RE.sub(_repl, text)


def _unleet_word_tokens(text: str) -> str:
    # Only unleet tokens that contain at least two letters so real numbers like "1000" stay untouched.
    out: list[str] = []
    for tok in text.split(" "):
        alpha_count = sum(1 for c in tok if "a" <= c <= "z")
        if alpha_count >= 2:
            out.append(tok.translate(_LEET_MAP))
        else:
            out.append(tok)
    return " ".join(out)


def expand_spoken_digits(text: str) -> str:
    """Convert consecutive spoken digit words (>=4 digits) into contiguous digit strings."""
    tokens = text.split()
    out: list[str] = []
    digit_buf: list[str] = []
    raw_buf: list[str] = []
    i = 0

    def _flush() -> None:
        if not digit_buf:
            return
        joined = "".join(digit_buf)
        if len(joined) >= 4:
            out.append(joined)
        else:
            # Keep short spoken numbers in original form so ordinary prose isn't mangled
            out.extend(raw_buf)
        digit_buf.clear()
        raw_buf.clear()

    while i < len(tokens):
        raw_tok = tokens[i]
        stripped = raw_tok.strip(".,!?;:\"'()").lower()
        if stripped in ("double", "triple") and i + 1 < len(tokens):
            nxt = tokens[i + 1].strip(".,!?;:\"'()").lower()
            if nxt in _DIGIT_WORDS:
                repeat = 2 if stripped == "double" else 3
                digit_buf.extend([_DIGIT_WORDS[nxt]] * repeat)
                raw_buf.extend([raw_tok, tokens[i + 1]])
                i += 2
                continue
        if stripped in _DIGIT_WORDS:
            digit_buf.append(_DIGIT_WORDS[stripped])
            raw_buf.append(raw_tok)
            i += 1
            continue
        _flush()
        out.append(raw_tok)
        i += 1
    _flush()
    return " ".join(out)


def _parse_word_number(phrase: str) -> float | None:
    tokens = re.split(r"[\s\-]+", phrase.strip().lower())
    total = 0.0
    current = 0.0
    seen = False
    for tok in tokens:
        if not tok or tok == "and":
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            current += float(tok)
            seen = True
        elif tok in _UNITS:
            current += _UNITS[tok]
            seen = True
        elif tok in _TENS:
            current += _TENS[tok]
            seen = True
        elif tok == "hundred":
            current = (current or 1.0) * 100.0
            seen = True
        elif tok in _SCALES:
            scale = _SCALES[tok]
            total += (current or 1.0) * scale
            current = 0.0
            seen = True
        else:
            return None
    return total + current if seen else None


def extract_numeric_mentions(clean_text: str) -> tuple[NumericMention, ...]:
    mentions: list[NumericMention] = []
    lower = clean_text.lower()

    def _ctx(start: int, end: int) -> str:
        return lower[max(0, start - 48) : min(len(lower), end + 48)]

    for m in _PERCENT_NUM_RE.finditer(lower):
        mentions.append(
            NumericMention(
                value=float(m.group(1)),
                kind="percent",
                context=_ctx(m.start(), m.end()),
                raw=m.group(0),
            )
        )

    for m in _WORD_PERCENT_RE.finditer(lower):
        val = _parse_word_number(m.group(1))
        if val is not None:
            mentions.append(
                NumericMention(
                    value=val,
                    kind="percent",
                    context=_ctx(m.start(), m.end()),
                    raw=m.group(0),
                )
            )

    for m in _INR_NUM_RE.finditer(lower):
        num = float(m.group(1).replace(",", ""))
        scale_word = (m.group(2) or "").lower()
        mult = _SCALES.get(scale_word, 1.0)
        mentions.append(
            NumericMention(
                value=num * mult,
                kind="inr",
                context=_ctx(m.start(), m.end()),
                raw=m.group(0),
            )
        )

    for m in _WORD_INR_RE.finditer(lower):
        val = _parse_word_number(m.group(1))
        if val is not None:
            mentions.append(
                NumericMention(
                    value=val,
                    kind="inr",
                    context=_ctx(m.start(), m.end()),
                    raw=m.group(0),
                )
            )

    return tuple(mentions)


def normalize_text(raw: str) -> NormalizedText:
    """Normalize text for both deterministic invariants and semantic scoring."""
    clean = fold_homoglyphs(strip_invisible(raw))
    clean = re.sub(r"\s+", " ", clean).strip()

    lowered = clean.lower()
    collapsed = _collapse_spaced_letters(lowered)
    matching = _unleet_word_tokens(collapsed)
    matching = re.sub(r"[^\w\s₹.%/-]", " ", matching)
    matching = re.sub(r"\s+", " ", matching).strip()

    spoken_expanded = expand_spoken_digits(clean)
    mentions = extract_numeric_mentions(clean)

    return NormalizedText(
        raw=raw,
        clean=clean,
        matching=matching,
        spoken_digit_expanded=spoken_expanded,
        numeric_mentions=mentions,
    )
