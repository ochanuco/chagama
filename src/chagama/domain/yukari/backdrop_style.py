"""The hand-drawn backdrop patterns and the sets a picker offers patterns in.

A set names the frame colours that go with its patterns. Lengths are shares
of the longest side.
"""

from __future__ import annotations

from typing import NamedTuple

from .delivery_style import BACKDROP_LABELS, BACKDROP_PALETTE, FRAME_LINE, FRAME_PAPER, FRAME_RIM

CREAM_SUFFIX = "-cream"

# `backdrops.PATTERNS` name -> label. Every one but `wash` also comes in cream,
# where its overlaps turn muddy.
DRAWN_LABELS = {
    "split": "斜めの塗り分け",
    "crayon": "クレヨンの線",
    "graph": "方眼紙と色面",
    "scribble": "ぐるぐる落書き",
    "dabs": "筆のちょん塗り",
    "wash": "水彩のにじみ",
}
CREAM_PATTERNS = tuple(name for name in DRAWN_LABELS if name != "wash")
LABELS = {**BACKDROP_LABELS, **DRAWN_LABELS,
          **{name + CREAM_SUFFIX: f"{DRAWN_LABELS[name]}（生成り）" for name in CREAM_PATTERNS}}
# Patterns on a near-white ground: a white paper around the frame reads as
# the same surface, so theirs is tinted.
PALE_GROUND = ("crayon", "graph", "scribble", "dabs")

SPLIT_HEIGHT = 0.92
SPLIT_SLOPE = 0.72
SPLIT_LINE = 0.011
SPLIT_THIN_LINE = 0.003
SPLIT_THIN_OFFSET = 0.03

CRAYON_WIDTHS = (0.012, 0.025, 0.05)  # half widths of the strokes
CRAYON_GAP = (0.02, 0.04)
CRAYON_WOBBLE = 0.03
CRAYON_GRAIN_CELLS = 220

GRAPH_CELL = 0.045
GRAPH_CELLS_PER_BLOCK = 5
GRAPH_LINE = 0.0011
GRAPH_BLOCK_LINE = 0.0024
GRAPH_PATCH_CENTER = (0.42, 0.5)
GRAPH_PATCH_RADIUS = 0.33

SCRIBBLE_ROWS = 5
SCRIBBLE_LINE = 0.011
SCRIBBLE_LOOP = 0.05

DAB_COLUMNS = 7
DAB_ROWS = 11
DAB_SIZE = (0.042, 0.017)

# (centre x, centre y, radius) of each wash.
WASHES = ((0.25, 0.3, 0.34), (0.6, 0.62, 0.36), (0.62, 0.14, 0.2), (0.14, 0.86, 0.2))


class FrameColours(NamedTuple):
    line: str
    rim: str


class BackdropSet(NamedTuple):
    name: str
    label: str
    # The stage frame colours offered beside the set, the recipe's default first.
    lines: tuple[FrameColours, ...]
    papers: tuple[str, ...]


DRAWN, CREAM, CLASSIC = "drawn", "cream", "classic"

_DEFAULT_LINE = FrameColours(FRAME_LINE["color"], FRAME_RIM["color"])
_LINES = (_DEFAULT_LINE, FrameColours("#a78bc9", "#7c5fa3"), FrameColours("#e39ab9", "#b56a8d"))
_PAPERS = (FRAME_PAPER, BACKDROP_PALETTE.paper, "#f9e3ec")
BACKDROP_SETS = (
    BackdropSet(DRAWN, "薄紫と桃", _LINES, _PAPERS),
    BackdropSet(CREAM, "生成りと紫",
                (_DEFAULT_LINE, FrameColours("#8d67b3", "#5f4182"),
                 FrameColours("#dfb04f", "#a97a26")),
                (FRAME_PAPER, BACKDROP_PALETTE.cream_paper, "#e6daf1")),
    BackdropSet(CLASSIC, "これまでの柄", _LINES, _PAPERS),
)


def set_of(pattern: str) -> str:
    """The `BackdropSet` name a day pattern belongs to."""
    if pattern.endswith(CREAM_SUFFIX):
        return CREAM
    return DRAWN if pattern in DRAWN_LABELS else CLASSIC
