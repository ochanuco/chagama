"""The stickers that can be put on a drawing, and how they sit on it."""

from __future__ import annotations

from typing import NamedTuple


class Sticker(NamedTuple):
    """A one-colour shape. `filled` is drawn, `holes` cut out of it and
    `rings` drawn back into the holes, in units of the shape's own `height`
    around its `centre`: ("ellipse", cx, cy, rx, ry, degrees),
    ("circle", cx, cy, r), ("ring", cx, cy, r, width) or a closed
    ("curve", start, (control, end), ...) of quadratic segments, a control
    of None for a straight one."""
    label: str
    color: str
    centre: tuple[float, float]
    height: float
    filled: tuple
    holes: tuple = ()
    rings: tuple = ()


STICKERS: dict[str, Sticker] = {
    "rabbit": Sticker(
        label="うさぎ", color="#ffb3fe", centre=(200.0, 200.8), height=375.0,
        filled=(("ellipse", 123.5, 131.0, 32.2, 123.5, -18.0),
                ("ellipse", 276.5, 131.0, 32.2, 123.5, 18.0),
                ("circle", 200.0, 283.0, 105.2)),
        holes=(("circle", 153.5, 273.0, 14.0),
               ("circle", 243.0, 269.5, 34.5),
               ("curve", (254, 342), ((255, 337), (261, 336)), (None, (266, 335.5)),
                (None, (266, 344)), (None, (259, 346)), ((254, 346), (254, 342))),
               ("curve", (270.5, 336.5), ((284, 332), (297, 322)), (None, (310, 330)),
                (None, (288, 340.5)), ((279, 342), (270.5, 345)))),
        rings=(("ring", 243.0, 269.5, 22.2, 7.4),)),
}
STICKER_DEFAULT = "rabbit"

# `height` is the shape's own, as a share of the picture's height; `angle` is
# clockwise; `curve` bends it round an upright cylinder, seen from above when
# positive and from below when negative.
STICKER_HEIGHT = {"min": 0.02, "max": 1.0, "default": 0.13}
STICKER_ANGLE = {"min": -180.0, "max": 180.0, "default": 0.0}
STICKER_CURVE = {"min": -1.0, "max": 1.0, "default": 0.0}

# In shape heights: the white border, and the clear margin of the art that
# holds it.
STICKER_BAND = 0.037
STICKER_MARGIN = 0.06
# The cylinder's radius is the shape's height over `curve` x this; the tilt
# is how far its middle drops, as a share of that radius.
STICKER_CURVE_MAX = 2.0
STICKER_TILT = 0.14

# The drawing's own shading under the sticker, read past marks smaller than
# `reach` shape heights and clipped to this range.
STICKER_SHADE_REACH = 0.12
STICKER_SHADE_BLUR = 0.03
STICKER_SHADE_RANGE = (0.6, 1.06)
# The darker lower-right edge of a bordered sticker: its width in shape
# heights and its strength.
STICKER_EDGE = 0.006
STICKER_EDGE_DARKEN = 0.25
# The catalog's picture of a sticker, in pixels of shape height.
STICKER_ART_HEIGHT = 384
