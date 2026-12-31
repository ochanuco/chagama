"""Akari's delivery bands, backdrop palette and stage frame: yukari's, with
her orange rim outermost, her backdrops on a peach ground deepened toward a brown orange
and her frame drawn in browns."""

from __future__ import annotations

from ..yukari.backdrop_style import CLASSIC, CREAM, DRAWN, BackdropSet, FrameColours
from ..yukari.delivery_style import BACKDROP_PALETTE as SHARED_PALETTE
from ..yukari.delivery_style import FRAME_LINE as SHARED_FRAME_LINE
from ..yukari.delivery_style import FRAME_RIM as SHARED_FRAME_RIM
from ..yukari.delivery_style import FRAME_PAPER
from ..yukari.delivery_style import OUTLINES as SHARED_OUTLINES

OUTLINES = (SHARED_OUTLINES[0], {**SHARED_OUTLINES[-1], "color": "#f48e00"})

BACKDROP_PALETTE = SHARED_PALETTE._replace(
    base="#f7d3b5", deep_stroke="#c27138", ground="#fdf6f0", paper="#fbe8d9",
    cream_base="#f2bf98")

FRAME_LINE = {**SHARED_FRAME_LINE, "color": "#56321a"}
FRAME_RIM = {**SHARED_FRAME_RIM, "color": "#33200f"}

_DEFAULT_LINE = FrameColours(FRAME_LINE["color"], FRAME_RIM["color"])
_LINES = (_DEFAULT_LINE, FrameColours("#e59a5c", "#b56a2e"), FrameColours("#e39ab9", "#b56a8d"))
_PAPERS = (FRAME_PAPER, BACKDROP_PALETTE.paper, "#f9e3ec")
BACKDROP_SETS = (
    BackdropSet(DRAWN, "橙と桃", _LINES, _PAPERS),
    BackdropSet(CREAM, "生成りと橙",
                (_DEFAULT_LINE, FrameColours("#d9853f", "#a35b1f"),
                 FrameColours("#dfb04f", "#a97a26")),
                (FRAME_PAPER, BACKDROP_PALETTE.cream_paper, "#fbe8d9")),
    BackdropSet(CLASSIC, "これまでの柄", _LINES, _PAPERS),
)
