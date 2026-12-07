"""Model selection: model= with prefer=, measured sizes, accuracy values (#189)."""
import json
import math
from pathlib import Path

import pytest

from stressonnx import StressPipeline, analyze, stress, stress_batch
from stressonnx.langs import load_languages
from stressonnx.registry import MODEL_REGISTRY

ROOT = Path(__file__).resolve().parent.parent
SIZES = json.loads((ROOT / "stressonnx" / "model_sizes.json").read_text(encoding="utf-8"))["bytes"]
RESULTS = json.loads((ROOT / "benchmarks" / "results.json").read_text(encoding="utf-8"))

#: The gold set that the "accuracy" field of a language file reports.
ACCURACY_SET = "russtress"

_P = StressPipeline()
CALLS = {
    "stress": lambda **kw: stress("привет", "ru", **kw),
    "stress_batch": lambda **kw: stress_batch(["привет"], "ru", **kw),
    "stress_batch_empty": lambda **kw: stress_batch([], "ru", **kw),
    "analyze": lambda **kw: analyze("привет", "ru", **kw),
    "pipeline.stress": lambda **kw: _P.stress("привет", "ru", **kw),
    "pipeline.stress_batch": lambda **kw: _P.stress_batch(["привет"], "ru", **kw),
    "pipeline.analyze": lambda **kw: _P.analyze("привет", "ru", **kw),
}


@pytest.mark.parametrize("call", sorted(CALLS))
@pytest.mark.parametrize("prefer", ["best", "fast", "smallest"])
def test_model_with_prefer_raises(call, prefer):
    with pytest.raises(ValueError, match="not both"):
        CALLS[call](model="simple", prefer=prefer)


def test_model_alone_keeps_default_prefer():
    assert StressPipeline()._resolve("ru", "silero", None) == ("ru", "silero", "silero")


@pytest.mark.parametrize("lang", sorted(SIZES))
def test_smallest_follows_measured_sizes(lang):
    from stressonnx.pipeline import _smallest_order
    expected = tuple(sorted(SIZES[lang], key=lambda m: SIZES[lang][m]))
    assert _smallest_order(lang) == expected
    assert StressPipeline()._resolve(lang, None, "smallest")[1] == expected[0]


def test_sizes_cover_every_language():
    assert set(SIZES) == set(load_languages())


def test_sizes_are_at_the_pinned_revision():
    from stressonnx.registry import HF_REPO_REVISION
    sizes = json.loads((ROOT / "stressonnx" / "model_sizes.json").read_text(encoding="utf-8"))
    assert sizes["revision"] == HF_REPO_REVISION


@pytest.mark.parametrize("model", sorted(MODEL_REGISTRY))
def test_sizes_cover_every_model_and_language(model):
    missing = sorted(lang for lang in MODEL_REGISTRY[model].langs if model not in SIZES.get(lang, {}))
    assert not missing, f"{model}: no size for {missing}"


def test_smallest_ranks_by_size(monkeypatch):
    from stressonnx import pipeline
    fake = {"ru": {"ruaccent": 30, "simple": 20, "kubataba": 5, "silero": 10, "stressrnn": 40}}
    monkeypatch.setattr(pipeline, "MODEL_SIZES", fake)
    assert pipeline._smallest_order("ru") == ("kubataba", "silero", "simple", "ruaccent", "stressrnn")
    assert StressPipeline()._resolve("ru", None, "smallest")[1] == "kubataba"


def test_smallest_for_ru_is_the_smallest_download():
    assert StressPipeline()._resolve("ru", None, "smallest")[1] == min(SIZES["ru"], key=SIZES["ru"].get)
    assert min(SIZES["ru"], key=SIZES["ru"].get) == "stressrnn"


def _accuracy_cases():
    for lang, spec in sorted(load_languages().items()):
        for model, typed in sorted(spec.get("accuracy", {}).items()):
            rows = [r["accuracy"] for r in RESULTS
                    if (r["lang"], r["model"], r["set"]) == (lang, model, ACCURACY_SET)]
            yield pytest.param(lang, model, typed, rows, id=f"{lang}-{model}")


@pytest.mark.parametrize("lang,model,typed,rows", list(_accuracy_cases()))
def test_accuracy_matches_results_json(lang, model, typed, rows):
    assert len(rows) == 1, f"{lang} {model}: {len(rows)} {ACCURACY_SET} rows"
    # values are typed to 3 decimals: half a unit of the last place
    assert math.isclose(typed, rows[0], abs_tol=5e-4 + 1e-9), (lang, model, typed, rows[0])
