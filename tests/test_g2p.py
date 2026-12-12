import unittest
from collections.abc import Iterable

from src.g2p import (
    build_dictionary,
    resolve_grapheme_phones,
    split_transcription_tokens,
    transcription_from_filename,
    transcription_tokens,
)


class FakeVocabulary:
    def __init__(self, symbols: Iterable[str]):
        self._symbols = {sym: idx + 3 for idx, sym in enumerate(symbols)}

    def resolve(
        self, symbol: str, languages: Iterable[str] = ()
    ) -> tuple[int, str] | None:
        if symbol in self._symbols:
            return self._symbols[symbol], symbol
        if "/" in symbol:
            return None
        for language in languages:
            prefixed = f"{language}/{symbol}"
            if prefixed in self._symbols:
                return self._symbols[prefixed], prefixed
        return None


TIFA_JA_PHONES = (
    "N",
    "a",
    "b",
    "by",
    "ch",
    "cl",
    "d",
    "dy",
    "e",
    "f",
    "g",
    "gw",
    "gy",
    "h",
    "hy",
    "i",
    "j",
    "k",
    "kw",
    "ky",
    "m",
    "my",
    "n",
    "ny",
    "o",
    "p",
    "py",
    "r",
    "ry",
    "s",
    "sh",
    "t",
    "ts",
    "ty",
    "u",
    "um",
    "v",
    "w",
    "y",
    "z",
)


class G2PTest(unittest.TestCase):
    def test_transcription_from_filename_splits_morae_and_chunks(self):
        self.assertEqual(
            transcription_from_filename("_あきゃふぁ_ん"), "あ きゃ ふぁ SP ん"
        )
        self.assertEqual(
            transcription_from_filename("かー カタカナ"), "か ー SP カ タ カ ナ"
        )
        self.assertEqual(transcription_from_filename("01_テスト"), "テ ス ト")

    def test_transcription_tokens_expands_long_vowels_and_geminates(self):
        self.assertEqual(
            transcription_tokens("\ufeffかー きゃっ たッ SP あ"),
            ["か", "あ", "きゃ", "っ", "た", "ッ", "SP", "あ"],
        )
        with self.assertRaisesRegex(ValueError, "long vowel"):
            transcription_tokens("ー")
        with self.assertRaisesRegex(ValueError, "long vowel"):
            transcription_tokens("あ SP ー")

    def test_split_transcription_tokens_tracks_explicit_breaks(self):
        speech, breaks = split_transcription_tokens(
            ["SP", "あ", "SP", "SP", "い", "う", "SP"]
        )
        self.assertEqual(speech, ["あ", "い", "う"])
        self.assertEqual(breaks, frozenset({1}))

    def test_build_dictionary_handles_prefixed_and_bare_vocabularies(self):
        prefixed_vocab = FakeVocabulary(f"ja/{ph}" for ph in TIFA_JA_PHONES)
        bare_vocab = FakeVocabulary(TIFA_JA_PHONES)

        for vocab in (prefixed_vocab, bare_vocab):
            dictionary = build_dictionary(["SP", "は", "へ", "きゃ", "ん", "っ"], vocab)
            self.assertEqual(
                dictionary,
                {
                    "は": ["h", "a"],
                    "へ": ["h", "e"],
                    "きゃ": ["ky", "a"],
                    "ん": ["N"],
                    "っ": ["cl"],
                },
            )

    def test_fallbacks_for_devoiced_vowels_and_fy(self):
        vocab = FakeVocabulary(f"ja/{ph}" for ph in TIFA_JA_PHONES)
        self.assertEqual(resolve_grapheme_phones("きく", vocab), ["k", "i", "k", "u"])
        self.assertEqual(resolve_grapheme_phones("ふゅ", vocab), ["f", "y", "u"])

    def test_unsupported_phoneme_raises_value_error(self):
        minimal_vocab = FakeVocabulary(["ja/a"])
        with self.assertRaisesRegex(ValueError, "Unsupported phoneme"):
            resolve_grapheme_phones("か", minimal_vocab)
        with self.assertRaisesRegex(ValueError, "No usable pronunciation"):
            resolve_grapheme_phones("...", minimal_vocab)
