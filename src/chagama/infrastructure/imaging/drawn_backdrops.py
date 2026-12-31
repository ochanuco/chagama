"""The hand-drawn backdrop patterns: marker, crayon, paper and wash looks.

Each takes `(height, width, inks)` and paints a `(height, width, 3)` float
array. Everything is drawn in shares of the longest side, so a thumbnail and
a delivery show the same drawing.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from ...domain.yukari import backdrop_style as style
from ...domain.yukari.delivery_style import BackdropPalette


class Inks(NamedTuple):
    ground: np.ndarray
    main: np.ndarray
    second: np.ndarray
    # Whether overlapped inks darken into each other; complementary ones turn brown.
    blend: bool = True


def inks(palette: BackdropPalette, cream: bool = False) -> Inks:
    from .delivery import parse_color

    names = (("cream_ground", "cream_base", "cream_accent") if cream
             else ("ground", "base", "accent"))
    return Inks(*(np.array(parse_color(getattr(palette, name)), dtype=float)
                  for name in names), blend=not cream)


def _grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    longest = max(height, width)
    y, x = np.mgrid[0:height, 0:width].astype(float)
    return x / longest, y / longest


def _edge(v: np.ndarray, soft: float = 0.004) -> np.ndarray:
    return np.clip(v / soft + 0.5, 0.0, 1.0)


def _noise(x: np.ndarray, y, cells: int, seed: int) -> np.ndarray:
    """Smooth value noise in 0..1, `cells` to the longest side, tiling past it."""
    lattice = np.random.default_rng(seed).random((cells * 3 + 4, cells * 3 + 4))
    size = len(lattice)
    u, v = np.broadcast_arrays((x + 0.5) * cells, (y + 0.5) * cells)
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - i, v - j
    fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    i0, i1, j0, j1 = i % size, (i + 1) % size, j % size, (j + 1) % size
    return ((lattice[j0, i0] * (1 - fu) + lattice[j0, i1] * fu) * (1 - fv)
            + (lattice[j1, i0] * (1 - fu) + lattice[j1, i1] * fu) * fv)


def _cloud(x: np.ndarray, y: np.ndarray, cells: int, seed: int) -> np.ndarray:
    return sum(_noise(x, y, cells * 2 ** k, seed + k) / 2 ** k for k in range(4)) / 1.875


def _flat(height: int, width: int, colour: np.ndarray) -> np.ndarray:
    return np.broadcast_to(colour, (height, width, 3)).copy()


def _cover(img: np.ndarray, colour: np.ndarray, t: np.ndarray) -> np.ndarray:
    return img * (1 - t[..., None]) + colour * t[..., None]


def _stain(img: np.ndarray, colour: np.ndarray, t: np.ndarray) -> np.ndarray:
    """A see-through ink: overlaps darken."""
    return img * (1 - t[..., None] * (1 - colour / 255.0))


def _lay(img: np.ndarray, ink: Inks, which: int, t: np.ndarray) -> np.ndarray:
    return (_stain if ink.blend else _cover)(img, ink[which], t)


def split(height: int, width: int, ink: Inks) -> np.ndarray:
    """Two colours meeting on a slanted, slightly uneven white line."""
    x, y = _grid(height, width)
    d = y - style.SPLIT_HEIGHT + x * style.SPLIT_SLOPE + (_noise(x, y, 7, 2) - 0.5) * 0.01
    img = _cover(_flat(height, width, ink.main), ink.second, _edge(d))
    img = _cover(img, ink.ground, _edge(style.SPLIT_LINE - np.abs(d)))
    return _cover(img, ink.ground,
                  _edge(style.SPLIT_THIN_LINE - np.abs(d + style.SPLIT_THIN_OFFSET)))


def crayon(height: int, width: int, ink: Inks) -> np.ndarray:
    """Horizontal crayon strokes, the paper's grain showing through."""
    x, y = _grid(height, width)
    img = _flat(height, width, ink.ground)
    rng = np.random.default_rng(5)
    grain = _noise(x, y, style.CRAYON_GRAIN_CELLS, 1)
    top, k = -0.01, 0
    while top < 1.05:
        half = rng.choice(style.CRAYON_WIDTHS)
        v = y - top - (_noise(x, k * 0.02, 4, k) - 0.5) * style.CRAYON_WOBBLE
        rows = np.flatnonzero((np.abs(v) < half + 0.01).any(axis=1))
        if rows.size:
            part = slice(rows[0], rows[-1] + 1)
            rough = _noise(x[part] * 0.5, y[part], 160, k) * 0.5 + grain[part] * 0.6
            t = _edge(half - np.abs(v[part]), 0.008) * np.clip((rough - 0.18) * 2.6, 0.0, 1.0)
            img[part] = _stain(img[part], ink[1 + k % 3 % 2], t)
        top += half * 2 + rng.uniform(*style.CRAYON_GAP)
        k += 1
    return img


def graph(height: int, width: int, ink: Inks) -> np.ndarray:
    """Hand-ruled graph paper with one soft patch of colour."""
    x, y = _grid(height, width)
    img = _flat(height, width, ink.ground)
    bend = (_noise(x, y, 5, 1) - 0.5) * 0.008, (_noise(x, y, 5, 2) - 0.5) * 0.008
    for cell, line, strength in (
            (style.GRAPH_CELL, style.GRAPH_LINE, 0.8),
            (style.GRAPH_CELL * style.GRAPH_CELLS_PER_BLOCK, style.GRAPH_BLOCK_LINE, 1.0)):
        for q in (x + bend[0], y + bend[1]):
            off = np.abs((q + cell / 2) % cell - cell / 2)
            img = _stain(img, ink.main, _edge(line - off, 0.0015) * strength)
    cx, cy = style.GRAPH_PATCH_CENTER
    d = np.hypot(x - cx * x.max() / 0.625, (y - cy * y.max()) * 0.9)
    d += (_cloud(x, y, 4, 12) - 0.5) * 0.16
    return _stain(img, ink.second, _edge(style.GRAPH_PATCH_RADIUS - d, 0.01) * 0.65)


def scribble(height: int, width: int, ink: Inks) -> np.ndarray:
    """Rows of looping pen scribbles."""
    longest = max(height, width)
    img = _flat(height, width, ink.ground)
    t = np.linspace(0.0, 1.0, 900)
    for k in range(style.SCRIBBLE_ROWS):
        # Across the longest side whatever the box, so a wider one shows more loops.
        turns = 2 * np.pi * (5 + k % 3) * 1.45 * t + k
        px = -0.1 + t * 1.2 + 0.055 * np.sin(turns)
        py = (0.08 + k * 0.21 + 0.05 * np.sin(3 * t + k)
              + style.SCRIBBLE_LOOP * np.cos(turns) * (1 + 0.5 * np.sin(7 * t + k)))
        mask = Image.new("L", (width * 2, height * 2))
        ImageDraw.Draw(mask).line(
            [(a * longest * 2, b * longest * 2) for a, b in zip(px, py)],
            fill=255, width=max(1, round(style.SCRIBBLE_LINE * longest * 2)), joint="curve")
        cover = np.asarray(mask.resize((width, height), Image.LANCZOS), dtype=float) / 255.0
        img = _cover(img, ink[1 + k % 2], cover * 0.85)
    return img


def dabs(height: int, width: int, ink: Inks) -> np.ndarray:
    """Short slanted brush dabs, scattered evenly."""
    longest = max(height, width)
    x, y = _grid(height, width)
    img = _flat(height, width, ink.ground)
    rng = np.random.default_rng(11)
    pitch_x, pitch_y = 0.625 / style.DAB_COLUMNS, 1.0 / style.DAB_ROWS
    columns = round(1.0 / pitch_x) + 1
    for k in range(columns * style.DAB_ROWS):
        jx, jy = rng.uniform(-0.3, 0.3, 2)
        turn, size = rng.uniform(-1.0, -0.4), rng.uniform(0.7, 1.25)
        cx, cy = (k % columns + 0.5 + jx) * pitch_x, (k // columns + 0.5 + jy) * pitch_y
        reach = 0.07 * size
        box = (slice(max(0, int((cy - reach) * longest)), max(0, int((cy + reach) * longest) + 1)),
               slice(max(0, int((cx - reach) * longest)), max(0, int((cx + reach) * longest) + 1)))
        if not img[box].size:
            continue
        a, b = x[box] - cx, y[box] - cy
        u, v = a * np.cos(turn) + b * np.sin(turn), -a * np.sin(turn) + b * np.cos(turn)
        long, short = (half * size for half in style.DAB_SIZE)
        t = _edge(1 - (np.abs(u) / long) ** 3 - (np.abs(v) / short) ** 2
                  + (_noise(v, 0.01 * k, 90, k) - 0.5) * 0.5, 0.15)
        img[box] = _stain(img[box], ink[1 + (k + k // columns) % 2],
                          t * (0.65 + 0.35 * _noise(v, u * 0.1, 120, k)))
    return img


def wash(height: int, width: int, ink: Inks) -> np.ndarray:
    """Overlapping watercolour washes, pigment pooled at their edges."""
    x, y = _grid(height, width)
    img = _flat(height, width, ink.ground)
    for k, (cx, cy, radius) in enumerate(style.WASHES):
        centre = cx * x.max() / 0.625, cy * y.max()
        radius *= max(1.0, x.max() / 0.625 * 0.8)
        d = (np.hypot(x - centre[0], y - centre[1])
             + (_cloud(x, y, 4, k * 9 + 5) - 0.5) * 0.3 - radius)
        colour = ink[1 + k % 2]
        cover, pigment = _edge(-d, 0.012), 0.42 + 0.4 * _cloud(x, y, 3, k + 70)
        if ink.blend:
            img = _stain(img, colour, cover * pigment)
        else:
            full = np.clip(0.4 + pigment, 0.0, 1.0)
            img = _cover(img, _cover(_flat(height, width, ink.ground), colour, full), cover)
        img = _stain(img, colour, np.exp(-((d + 0.006) / 0.006) ** 2) * 0.4)
    return img


def marker(height: int, width: int, ink: Inks) -> np.ndarray:
    """Broad slanted marker strokes with uneven ends."""
    x, y = _grid(height, width)
    img = _flat(height, width, ink.ground)
    rng = np.random.default_rng(3)
    cos, sin = np.cos(style.MARKER_TURN), np.sin(style.MARKER_TURN)
    u, v = x * cos + y * sin, -x * sin + y * cos
    reach = max(1.0, u.max() / 0.93)
    for k, centre in enumerate(np.arange(-0.3, 1.1, style.MARKER_PITCH)):
        half = rng.uniform(*style.MARKER_HALF)
        start, end = rng.uniform(-0.1, 0.22), rng.uniform(0.75, 1.3) * reach
        off = np.abs(v - centre - (_noise(u, k * 0.03, 5, k) - 0.5) * 0.012)
        t = (_edge(half - off, 0.006) * _edge(end - u, 0.006)
             * _edge(u - start - (_noise(v, 0.0, 30, k) - 0.5) * 0.03, 0.006))
        img = _lay(img, ink, 1 + k % 2,
                   t * (0.75 + 0.25 * _noise(u * 0.4, v * 6, 14, k + 40)) * 0.8)
    return img


def crescent(height: int, width: int, ink: Inks) -> np.ndarray:
    """One big moon beside the figure, among small four-point stars."""
    x, y = _grid(height, width)
    wobble = (_noise(x, y, 9, 4) - 0.5) * 0.006
    cx, cy = np.multiply(style.CRESCENT_CENTER, (x.max(), y.max()))
    dx, dy, bite = style.CRESCENT_BITE
    disc = _edge(style.CRESCENT_RADIUS - np.hypot(x - cx, y - cy) + wobble)
    img = _cover(_flat(height, width, ink.main), ink.second, disc)
    img = _cover(img, ink.main, _edge(bite - np.hypot(x - cx - dx, y - cy - dy) + wobble))
    rng = np.random.default_rng(8)
    for _ in range(style.CRESCENT_STARS):
        sx, sy, size = rng.random() * x.max(), rng.random() * y.max(), rng.uniform(0.012, 0.026)
        star = size ** 0.5 - np.abs(x - sx) ** 0.5 - np.abs(y - sy) ** 0.5
        img = _cover(img, ink.ground, _edge(star, 0.02))
    return img


def bunny(height: int, width: int, ink: Inks) -> np.ndarray:
    """A pair of tall rabbit ears rising on both sides of the figure."""
    x, y = _grid(height, width)
    img = _flat(height, width, ink.main)
    wobble = (_noise(x, y, 8, 3) - 0.5) * 0.08
    for cx, cy, lean in style.BUNNY_EARS:
        a, b = x - cx * x.max(), y - cy * y.max()
        u, v = a * np.cos(lean) + b * np.sin(lean), -a * np.sin(lean) + b * np.cos(lean)
        for (across, along), colour in ((style.BUNNY_OUTER, ink.ground),
                                        (style.BUNNY_INNER, ink.second)):
            taper = across * (1 - 0.35 * np.clip(-v / along, 0.0, 1.0))
            img = _cover(img, colour, _edge(1 - (u / taper) ** 2 - (v / along) ** 2 + wobble, 0.045))
    return img


def tape(height: int, width: int, ink: Inks) -> np.ndarray:
    """Strips of dotted and striped masking tape on coloured paper."""
    x, y = _grid(height, width)
    img = _flat(height, width, ink.main) + (_noise(x, y, 300, 1) - 0.5)[..., None] * 5
    for k, (cx, cy, turn, length, half) in enumerate(style.TAPES):
        a, b = x - cx * x.max(), y - cy * y.max()
        u, v = a * np.cos(turn) + b * np.sin(turn), -a * np.sin(turn) + b * np.cos(turn)
        strip = (_edge(half - np.abs(v), 0.003)
                 * _edge(length - np.abs(u) + (_noise(v, 0.0, 70, k) - 0.5) * 0.016, 0.003))
        if k % 2:
            img = _cover(img, ink.second, strip * 0.85)
            stripes = _edge(np.abs((u / 0.03) % 1 - 0.5) - 0.25, 0.1)
            img = _cover(img, ink.ground, strip * stripes * 0.6)
        else:
            img = _cover(img, ink.ground, strip * 0.85)
            dots = np.hypot((u + 0.02) % 0.04 - 0.02, (v + 0.02) % 0.04 - 0.02)
            img = _cover(img, ink.main, strip * _edge(0.012 - dots, 0.003))
    return img


PATTERNS = {"split": split, "crayon": crayon, "graph": graph,
            "scribble": scribble, "dabs": dabs, "wash": wash, "marker": marker,
            "crescent": crescent, "bunny": bunny, "tape": tape}
