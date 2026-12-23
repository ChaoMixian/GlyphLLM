#!/usr/bin/env python3
"""Compile the finite word model into a predictive OpenType font."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
from pathlib import Path
from typing import Any

from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PALETTES = (
    (
        (0.0, 0.0, 0.0, 1.0),
        (0.78, 0.34, 0.20, 1.0),
        (0.27, 0.47, 0.64, 1.0),
        (0.36, 0.47, 0.28, 1.0),
        (0.56, 0.40, 0.13, 1.0),
        (0.25, 0.25, 0.25, 1.0),
    ),
    (
        (1.0, 1.0, 1.0, 1.0),
        (1.0, 0.57, 0.37, 1.0),
        (0.52, 0.72, 0.90, 1.0),
        (0.66, 0.77, 0.55, 1.0),
        (0.86, 0.70, 0.39, 1.0),
        (0.70, 0.70, 0.70, 1.0),
    ),
)


def token_parts(token: str) -> list[str]:
    return [char for char in token if char != " "]


def compile_model(source: dict[str, Any]) -> dict[str, Any]:
    vocabulary: OrderedDict[str, int] = OrderedDict()
    starts: dict[str, dict[str, Any]] = {}
    bigrams: dict[str, dict[str, Any]] = {}
    for story in source["stories"]:
        tokens = story["tokens"]
        for token in tokens:
            vocabulary.setdefault(token, len(vocabulary))
        for index, token in enumerate(tokens[:-1]):
            next_token = tokens[index + 1]
            starts.setdefault(
                token,
                {"next": next_token, "palette": story["palette"], "story": story["id"]},
            )
            if index + 2 < len(tokens):
                key = f"{token} {next_token}"
                candidate = {
                    "next": tokens[index + 2],
                    "palette": story["palette"],
                    "story": story["id"],
                }
                existing = bigrams.get(key)
                if existing and existing["next"] != candidate["next"]:
                    raise ValueError(
                        f"ambiguous bigram {key!r}: {existing['next']!r} / {candidate['next']!r}"
                    )
                bigrams[key] = candidate
    return {
        "version": 1,
        "vocabulary": list(vocabulary),
        "starts": starts,
        "bigrams": bigrams,
        "fallback": source["fallback"],
        "stories": source["stories"],
    }


def glyph_name(font: TTFont, char: str) -> str:
    name = font.getBestCmap().get(ord(char))
    if not name:
        raise ValueError(f"base font does not contain {char!r}")
    return name


def add_empty_glyph(font: TTFont, name: str, advance_width: int) -> None:
    pen = TTGlyphPen(font.getGlyphSet())
    font["glyf"].glyphs[name] = pen.glyph()
    font["hmtx"].metrics[name] = (advance_width, 0)


def add_word_glyph(font: TTFont, name: str, text: str) -> int:
    glyph_set = font.getGlyphSet()
    cmap = font.getBestCmap()
    pen = TTGlyphPen(glyph_set)
    x_offset = 0
    for char in token_parts(text):
        base_name = cmap[ord(char)]
        glyph_set[base_name].draw(TransformPen(pen, (1, 0, 0, 1, x_offset, 0)))
        x_offset += font["hmtx"].metrics[base_name][0]
    font["glyf"].glyphs[name] = pen.glyph()
    font["hmtx"].metrics[name] = (x_offset, 0)
    return x_offset


def add_glyphs(
    font: TTFont, model: dict[str, Any]
) -> tuple[dict[str, str], list[dict[str, Any]], dict[str, str]]:
    order = list(font.getGlyphOrder())
    added: list[str] = []
    token_glyphs: dict[str, str] = {}
    for index, token in enumerate(model["vocabulary"]):
        name = f"tok.g{index}"
        add_word_glyph(font, name, token)
        token_glyphs[token] = name
        added.append(name)

    greater_width = font["hmtx"].metrics[glyph_name(font, ">")][0]
    contexts: list[dict[str, Any]] = []
    for context, transition in model["starts"].items():
        contexts.append({"kind": "start", "context": (context,), **transition})
    for context, transition in model["bigrams"].items():
        contexts.append({"kind": "bigram", "context": tuple(context.split(" ")), **transition})

    prediction_glyphs: dict[str, str] = {}
    for index, entry in enumerate(contexts):
        state_name = f"state.g{index}"
        prediction_name = f"pred.g{index}"
        add_empty_glyph(font, state_name, greater_width)
        next_width = font["hmtx"].metrics[token_glyphs[entry["next"]]][0]
        add_empty_glyph(font, prediction_name, next_width)
        added.extend((state_name, prediction_name))
        entry["state"] = state_name
        entry["prediction"] = prediction_name
        prediction_glyphs[prediction_name] = token_glyphs[entry["next"]]
    font.setGlyphOrder(order + added)
    return token_glyphs, contexts, prediction_glyphs


def add_color_tables(
    font: TTFont,
    contexts: list[dict[str, Any]],
    prediction_glyphs: dict[str, str],
) -> None:
    greater = glyph_name(font, ">")
    color_glyphs: dict[str, list[tuple[str, int]]] = {}
    for entry in contexts:
        palette = int(entry["palette"])
        color_glyphs[entry["state"]] = [(greater, palette)]
        color_glyphs[entry["prediction"]] = [(prediction_glyphs[entry["prediction"]], palette)]
    font["COLR"] = buildCOLR(color_glyphs, version=0)
    font["CPAL"] = buildCPAL(PALETTES, nameTable=font["name"])


def build_feature_source(
    font: TTFont,
    token_glyphs: dict[str, str],
    contexts: list[dict[str, Any]],
) -> str:
    cmap = font.getBestCmap()
    lines = [
        "languagesystem DFLT dflt;",
        "languagesystem latn dflt;",
        "@LETTER = [a b c d e f g h i j k l m n o p q r s t u v w x y z];",
        "",
        "lookup IGNORE_PARTIAL_WORDS {",
    ]
    for token, ligature_name in token_glyphs.items():
        sequence = [cmap[ord(char)] for char in token_parts(token)]
        lines.append(f"  ignore sub @LETTER {sequence[0]}' {' '.join(sequence[1:])};")
        lines.append(f"  ignore sub {' '.join(sequence)}' @LETTER;")
    lines.extend([" } IGNORE_PARTIAL_WORDS;", "", "lookup TOKENIZE {"])
    for token, ligature_name in token_glyphs.items():
        sequence = [cmap[ord(char)] for char in token_parts(token)]
        lines.append(f"  sub {' '.join(sequence)} by {ligature_name};")
    lines.extend([" } TOKENIZE;", "", "lookup SELECT_STATE {"])
    greater = glyph_name(font, ">")
    for entry in contexts:
        context_glyphs = " ".join(token_glyphs[token] for token in entry["context"])
        lines.append(f"  sub {context_glyphs} space {greater}' by {entry['state']};")
    lines.extend([" } SELECT_STATE;", "", "lookup PREDICT {"])
    underscore = glyph_name(font, "_")
    for entry in contexts:
        lines.append(f"  sub {entry['state']} space {underscore}' by {entry['prediction']};")
    lines.extend([" } PREDICT;", ""])
    for feature in ("calt", "rlig"):
        lines.extend(
            [
                f"feature {feature} {{",
                "  lookup IGNORE_PARTIAL_WORDS;",
                "  lookup TOKENIZE;",
                "  lookup SELECT_STATE;",
                "  lookup PREDICT;",
                f"}} {feature};",
                "",
            ]
        )
    return "\n".join(lines)


def update_names(font: TTFont) -> None:
    replacements = {
        1: "GlyphLLM",
        2: "Regular",
        4: "GlyphLLM",
        6: "GlyphLLM-Regular",
        16: "GlyphLLM",
    }
    for record in font["name"].names:
        if record.nameID in replacements:
            record.string = replacements[record.nameID]


def build(
    source_font: Path,
    model_source: Path,
    ttf_output: Path,
    woff2_output: Path,
    compiled_output: Path,
) -> dict[str, Any]:
    source = json.loads(model_source.read_text())
    model = compile_model(source)
    font = TTFont(source_font)
    token_glyphs, contexts, prediction_glyphs = add_glyphs(font, model)
    add_color_tables(font, contexts, prediction_glyphs)
    update_names(font)
    addOpenTypeFeaturesFromString(font, build_feature_source(font, token_glyphs, contexts))
    ttf_output.parent.mkdir(parents=True, exist_ok=True)
    font.save(ttf_output)
    font.flavor = "woff2"
    font.save(woff2_output)
    compiled_output.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")) + "\n")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-font",
        default=str(PROJECT_ROOT / "fonts" / "source" / "GeistMono-Regular.ttf"),
    )
    parser.add_argument(
        "--model-source",
        default=str(PROJECT_ROOT / "model" / "language-model.json"),
    )
    parser.add_argument("--ttf", default=str(PROJECT_ROOT / "web" / "GlyphLLM.ttf"))
    parser.add_argument("--woff2", default=str(PROJECT_ROOT / "web" / "GlyphLLM.woff2"))
    parser.add_argument(
        "--compiled-model",
        default=str(PROJECT_ROOT / "web" / "language-model.json"),
    )
    args = parser.parse_args()
    model = build(
        Path(args.source_font),
        Path(args.model_source),
        Path(args.ttf),
        Path(args.woff2),
        Path(args.compiled_model),
    )
    print(
        f"built {len(model['vocabulary'])} tokens, "
        f"{len(model['starts'])} start transitions, "
        f"{len(model['bigrams'])} bigram transitions"
    )
    print(f"built {args.ttf}")
    print(f"built {args.woff2}")
    print(f"built {args.compiled_model}")


if __name__ == "__main__":
    main()
