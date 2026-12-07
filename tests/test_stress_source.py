"""``StressedWord.source`` names where the stress of each word comes from.

Each sentence holds a word the input marks, a word of the backend's word
list, an invented word, and a one-vowel word.  The expected sources follow
from that design; the test checks the word-list membership directly.
"""
import pytest

from stressonnx import analyze
from stressonnx.pipeline import DEFAULT_PIPELINE


def _backend(lang, model):
    backend = DEFAULT_PIPELINE._backend(lang, model, model)[1]
    backend._ensure_loaded()
    return backend


def _sources(text, lang, model):
    return [w.source for w in analyze(text, lang, model=model).words]


def test_input_mark_is_input():
    words = analyze("замо́к", "ru").words
    assert [(w.text, w.source) for w in words] == [("замо́к", "input")]


@pytest.mark.parametrize("lang, text, listed, expected", [
    # фыщ: one vowel, invented; шкворчёк: invented, stressed on its ё
    ("ru", "замо́к на фыщ шкворчёк", "на", ["input", "vocabulary", "rule", "rule"]),
    ("be", "замо́к хата фыщ шкворчёк", "хата", ["input", "vocabulary", "rule", "rule"]),
    # шкварк: one vowel, invented
    ("uk", "замо́к хата шкварк", "хата", ["input", "vocabulary", "rule"]),
])
def test_simple_sources(lang, text, listed, expected):
    assert listed in _backend(lang, "simple")._vocab
    assert _sources(text, lang, "simple") == expected


@pytest.mark.parametrize("lang, text, listed", [
    ("ru", "замо́к почему кот шкворчащий", "почему"),
    ("uk", "замо́к україна кіт шкваркотіти", "україна"),
    ("be", "замо́к альманах кот шкварадзецца", "альманах"),
])
def test_silero_sources(lang, text, listed):
    assert listed in _backend(lang, "silero")._exceptions
    # the one-vowel word is a rule; the invented word is a prediction
    assert _sources(text, lang, "silero") == ["input", "vocabulary", "rule", "model"]


def test_silero_yo_is_rule():
    assert _sources("ёлка", "ru", "silero") == ["rule"]


def test_ruaccent_sources():
    assert "почему" in _backend("ru", "ruaccent")._accents
    # ruaccent leaves a one-vowel word without stress
    assert _sources("замо́к почему кот шкворчащий", "ru", "ruaccent") == [
        "input", "vocabulary", None, "model"]
