"""Inspect the OpenType tables used by Geist Mono Highlight.

This script does not bundle or redistribute the font. Download it from the
project page, then pass its path with --font.
"""

from __future__ import annotations

import argparse
from collections import Counter

from fontTools.ttLib import TTFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", required=True, help="path to GeistMonoHighlight.ttf")
    return parser.parse_args()


def unwrapped_subtables(font: TTFont, table_name: str) -> list[object]:
    lookups = font[table_name].table.LookupList.Lookup
    result = []
    for lookup in lookups:
        for subtable in lookup.SubTable:
            if hasattr(subtable, "ExtSubTable"):
                result.append(subtable.ExtSubTable)
            else:
                result.append(subtable)
    return result


def main() -> None:
    args = parse_args()
    font = TTFont(args.font)
    print(f"family: {font['name'].getDebugName(1)}")
    print(f"glyphs: {len(font.getGlyphOrder()):,}")
    print(
        "axes: "
        + ", ".join(
            f"{axis.axisTag}=[{axis.minValue}, {axis.defaultValue}, {axis.maxValue}]"
            for axis in font["fvar"].axes
        )
    )
    for table_name in ("GSUB", "GPOS"):
        lookups = font[table_name].table.LookupList.Lookup
        subtables = unwrapped_subtables(font, table_name)
        print(f"{table_name}: {len(lookups):,} lookups, {len(subtables):,} subtables")
        print("  " + ", ".join(f"{name}: {count}" for name, count in Counter(type(s).__name__ for s in subtables).most_common()))
    print(f"COLR parsable: {'yes' if 'COLR' in font else 'no'}")
    print(f"CPAL palettes: {len(font['CPAL'].palettes)}")
    print(f"CPAL entries per palette: {len(font['CPAL'].palettes[0])}")


if __name__ == "__main__":
    main()

