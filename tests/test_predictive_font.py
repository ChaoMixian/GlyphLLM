import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fontTools.ttLib import TTFont


ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "build_predictive_font.py"
SOURCE_FONT = ROOT / "fonts" / "source" / "GeistMono-Regular.ttf"
MODEL_SOURCE = ROOT / "model" / "language-model.json"


@pytest.fixture(scope="module")
def built_font(tmp_path_factory):
    output = tmp_path_factory.mktemp("glyphllm")
    ttf = output / "GlyphLLM.ttf"
    woff2 = output / "GlyphLLM.woff2"
    compiled = output / "language-model.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--source-font",
            str(SOURCE_FONT),
            "--model-source",
            str(MODEL_SOURCE),
            "--ttf",
            str(ttf),
            "--woff2",
            str(woff2),
            "--compiled-model",
            str(compiled),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return ttf, compiled


def shaped_names(font_path: Path, text: str) -> list[str]:
    font = TTFont(font_path)
    order = font.getGlyphOrder()
    output = subprocess.check_output(
        [
            "hb-shape",
            str(font_path),
            text,
            "--features=calt=1,rlig=1",
            "--no-glyph-names",
            "--no-clusters",
        ],
        text=True,
    )
    ids = [int(piece.split("+", 1)[0]) for piece in output.strip().strip("[]").split("|")]
    return [order[glyph_id] for glyph_id in ids]


def test_compiled_model_has_large_vocabulary(built_font):
    _, compiled = built_font
    model = json.loads(compiled.read_text())
    assert len(model["vocabulary"]) >= 150
    assert len(model["stories"]) >= 15
    assert len(model["starts"]) >= 150
    assert len(model["bigrams"]) >= 200


def test_font_contains_prediction_tables(built_font):
    ttf, _ = built_font
    font = TTFont(ttf)
    assert {"GSUB", "COLR", "CPAL"}.issubset(font.keys())
    assert font["COLR"].version == 0
    assert len(font["CPAL"].palettes) == 2
    names = font.getGlyphOrder()
    assert any(name.startswith("tok.g") for name in names)
    assert any(name.startswith("state.g") for name in names)
    assert any(name.startswith("pred.g") for name in names)


@pytest.mark.skipif(shutil.which("hb-shape") is None, reason="HarfBuzz CLI is not installed")
@pytest.mark.parametrize(
    "text",
    [
        "weather > _",
        "the weather > _",
        "code > _",
        "the ocean > _",
    ],
)
def test_known_context_substitutes_prediction_glyph(built_font, text):
    ttf, _ = built_font
    names = shaped_names(ttf, text)
    assert any(name.startswith("pred.g") for name in names)
    assert "underscore" not in names


@pytest.mark.skipif(shutil.which("hb-shape") is None, reason="HarfBuzz CLI is not installed")
def test_unknown_context_leaves_placeholder(built_font):
    ttf, _ = built_font
    names = shaped_names(ttf, "qzxvq > _")
    assert "underscore" in names
    assert not any(name.startswith("pred.g") for name in names)


def test_compiled_model_can_finish_a_sentence(built_font):
    _, compiled = built_font
    model = json.loads(compiled.read_text())
    tokens = ["weather"]
    transition = model["starts"][tokens[-1]]
    for _ in range(30):
        next_token = transition["next"]
        tokens.append(next_token)
        if next_token == ".":
            break
        transition = model["bigrams"][f"{tokens[-2]} {tokens[-1]}"]
    assert tokens[-1] == "."
    assert len(tokens) >= 10
    assert " ".join(tokens[:5]) == "weather feels bright today and"
