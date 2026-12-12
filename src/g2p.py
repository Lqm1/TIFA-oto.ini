import re
import unicodedata
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Protocol

import pyopenjtalk

KANA_MORA = re.compile(r"[ぁ-ゖァ-ヶ][ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ]*|ー")
HIRAGANA_TO_KATAKANA = str.maketrans(
    {chr(c): chr(c + 0x60) for c in range(0x3041, 0x3097)}
)
LONG_VOWEL_KANA = dict(zip("aiueo", "あいうえお", strict=True))
DEVOICED_VOWELS = frozenset("AIUEO")


class VocabularyResolver(Protocol):
    """Protocol for resolving phonemes against a TIFA vocabulary."""

    def resolve(
        self, symbol: str, languages: Iterable[str] = ()
    ) -> tuple[int, str] | None: ...


def transcription_from_filename(stem: str) -> str:
    chunks = re.split(r"[_\s]+", unicodedata.normalize("NFKC", stem))
    return " SP ".join(
        " ".join(morae) for chunk in chunks if (morae := KANA_MORA.findall(chunk))
    )


@lru_cache(maxsize=1024)
def pronunciation(grapheme: str) -> tuple[str, ...]:
    # Katakana keeps isolated は and へ from being read as particles.
    phones = pyopenjtalk.g2p(grapheme.translate(HIRAGANA_TO_KATAKANA), join=False)
    return tuple(phones) if isinstance(phones, list) else ()


def transcription_tokens(transcription: str) -> list[str]:
    tokens: list[str] = []
    for word in unicodedata.normalize(
        "NFKC", transcription.removeprefix("\ufeff")
    ).split():
        for token in re.findall(r"[^ーっッ]+|[ーっッ]", word):
            if token == "ー":
                phones = (
                    pronunciation(tokens[-1]) if tokens and tokens[-1] != "SP" else ()
                )
                if not phones or phones[-1] not in LONG_VOWEL_KANA:
                    raise ValueError("A long vowel mark must follow a vowel.")
                token = LONG_VOWEL_KANA[phones[-1]]
            tokens.append(token)
    return tokens


def split_transcription_tokens(
    tokens: Sequence[str],
) -> tuple[list[str], frozenset[int]]:
    """Separate speech tokens from explicit SP phrase boundaries."""
    speech_tokens: list[str] = []
    explicit_breaks: set[int] = set()
    seen_break = False
    for token in tokens:
        if token == "SP":
            seen_break = True
            continue
        if seen_break and speech_tokens:
            explicit_breaks.add(len(speech_tokens))
        speech_tokens.append(token)
        seen_break = False
    return speech_tokens, frozenset(explicit_breaks)


def resolve_grapheme_phones(
    grapheme: str,
    vocabulary: VocabularyResolver,
    language: str = "ja",
) -> list[str]:
    """Resolve PyOpenJTalk phonemes for a grapheme against a TIFA vocabulary."""
    phones = pronunciation(grapheme)
    if not phones or phones[0] == "SP" or phones[-1] == "SP":
        raise ValueError(f"No usable pronunciation for {grapheme}.")

    resolved: list[str] = []
    languages = (language,)
    for phone in phones:
        if vocabulary.resolve(phone, languages) is not None:
            resolved.append(phone)
        elif (
            phone in DEVOICED_VOWELS
            and vocabulary.resolve(phone.lower(), languages) is not None
        ):
            resolved.append(phone.lower())
        elif (
            phone == "fy"
            and vocabulary.resolve("f", languages) is not None
            and vocabulary.resolve("y", languages) is not None
        ):
            resolved.extend(("f", "y"))
        else:
            raise ValueError(f"Unsupported phoneme {phone!r} for {grapheme}.")
    return resolved


def build_dictionary(
    graphemes: Iterable[str],
    vocabulary: VocabularyResolver,
    language: str = "ja",
) -> dict[str, list[str]]:
    """Build a grapheme-to-phoneme dictionary validated against a TIFA vocabulary."""
    dictionary: dict[str, list[str]] = {}
    for grapheme in dict.fromkeys(graphemes):
        if grapheme == "SP":
            continue
        dictionary[grapheme] = resolve_grapheme_phones(
            grapheme, vocabulary, language=language
        )
    return dictionary
