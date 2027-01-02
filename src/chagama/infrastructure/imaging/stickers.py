"""Draw a sticker and put it on a picture: bent, and shaded as the surface
under it is."""

from __future__ import annotations

import io
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from ...domain.yukari import sticker_style as style

_OVERSAMPLE = 4
_SHIFT = 4


def _curve_points(start, segments) -> np.ndarray:
    points, at = [start], np.array(start, float)
    for control, end in segments:
        end = np.array(end, float)
        if control is None:
            points.append(tuple(end))
        else:
            t = np.linspace(0, 1, 17)[1:, None]
            points += [tuple(p) for p in
                       (1 - t) ** 2 * at + 2 * t * (1 - t) * np.array(control, float) + t ** 2 * end]
        at = end
    return np.array(points, float)


def _draw(mask: np.ndarray, shape: tuple, value: int, place, scale: float) -> None:
    fixed = 1 << _SHIFT

    def point(x, y):
        return tuple(int(round(v * fixed)) for v in place(x, y))

    def length(v):
        return int(round(v * scale * fixed))

    kind, *values = shape
    if kind == "ellipse":
        cx, cy, rx, ry, degrees = values
        cv2.ellipse(mask, point(cx, cy), (length(rx), length(ry)), degrees, 0, 360,
                    value, -1, cv2.LINE_8, _SHIFT)
    elif kind == "circle":
        cx, cy, r = values
        cv2.circle(mask, point(cx, cy), length(r), value, -1, cv2.LINE_8, _SHIFT)
    elif kind == "ring":
        cx, cy, r, width = values
        cv2.circle(mask, point(cx, cy), length(r), value, max(1, round(width * scale)),
                   cv2.LINE_8, _SHIFT)
    elif kind == "curve":
        outline = np.array([point(x, y) for x, y in _curve_points(values[0], values[1:])],
                           np.int32)
        cv2.fillPoly(mask, [outline], value, cv2.LINE_8, _SHIFT)
    else:
        raise ValueError(f"unknown sticker shape {kind!r}")


@lru_cache(maxsize=16)
def art(name: str, height: int, white_band: bool) -> np.ndarray:
    """The flat sticker as an HxWx4 0..255 float array, its shape `height`
    pixels tall in the middle of a square `1 + 2 * STICKER_MARGIN` times
    that; with `white_band`, on white that reaches `STICKER_BAND` outside it
    and fills its holes."""
    sticker = style.STICKERS[name]
    side = int(round(height * (1 + 2 * style.STICKER_MARGIN)))
    big = side * _OVERSAMPLE
    scale = height * _OVERSAMPLE / sticker.height

    def place(x, y):
        return ((x - sticker.centre[0]) * scale + big / 2 - 0.5,
                (y - sticker.centre[1]) * scale + big / 2 - 0.5)

    mask = np.zeros((big, big), np.uint8)
    for shapes, value in ((sticker.filled, 255), (sticker.holes, 0), (sticker.rings, 255)):
        for shape in shapes:
            _draw(mask, shape, value, place, scale)

    def down(array):
        return cv2.resize(array, (side, side), interpolation=cv2.INTER_AREA).astype(float) / 255

    ink = down(mask)
    colour = np.array([int(sticker.color[i:i + 2], 16) for i in (1, 3, 5)], float)
    if not white_band:
        return np.dstack([np.broadcast_to(colour, (side, side, 3)), ink * 255.0])
    solid = ndimage.binary_fill_holes(mask > 0)
    reach = ndimage.distance_transform_edt(~solid)
    paper = down(np.where(reach <= style.STICKER_BAND * height * _OVERSAMPLE, 255, 0)
                 .astype(np.uint8))
    return np.dstack([255.0 + ink[..., None] * (colour - 255.0), paper * 255.0])


def art_png(name: str, *, white_band: bool) -> bytes:
    """The flat sticker as the catalog shows it."""
    output = io.BytesIO()
    drawn = art(name, style.STICKER_ART_HEIGHT, white_band)
    Image.fromarray(np.rint(drawn).astype(np.uint8), "RGBA").save(output, "PNG", optimize=True)
    return output.getvalue()


def surface(x: np.ndarray, y: np.ndarray, angle: float, curve: float
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where on the flat sticker a picture point `x`, `y` from its centre
    looks, in shape heights, and whether the surface faces the viewer there."""
    bend = style.STICKER_CURVE_MAX * abs(curve)
    facing = np.ones(np.shape(x), bool)
    if bend > 0:
        turn = np.asarray(x) * bend
        facing = np.abs(turn) < 1
        around = np.arcsin(np.clip(turn, -1, 1))
        x = around / bend
        y = y - np.sign(curve) * style.STICKER_TILT * (np.cos(around) - 1) / bend
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return x * c + y * s, -x * s + y * c, facing


def _shade(rgb: np.ndarray, under: np.ndarray, size: float) -> np.ndarray:
    """How dark the surface is beside its usual tone, past small marks."""
    luma = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    reach = max(1, int(round(style.STICKER_SHADE_REACH * size)))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    smooth = cv2.GaussianBlur(cv2.morphologyEx(luma, cv2.MORPH_CLOSE, disc), (0, 0),
                              max(0.5, style.STICKER_SHADE_BLUR * size))
    usual = float(np.median(smooth[under])) if under.any() else 0.0
    if usual <= 0:
        return np.ones(luma.shape)
    return np.clip(smooth / usual, *style.STICKER_SHADE_RANGE)


def put(picture: np.ndarray, placed: dict) -> tuple[np.ndarray, np.ndarray]:
    """The `placed` sticker as it lies on the HxWx3 0..255 `picture`: its
    colour and its coverage 0..1."""
    height, width = picture.shape[:2]
    size = placed["height"] * height
    cx, cy = placed["position"][0] * width, placed["position"][1] * height
    yy, xx = np.mgrid[:height, :width] + 0.5
    u, v, facing = surface((xx - cx) / size, (yy - cy) / size,
                           placed["angle"], placed["curve"])
    flat = art(placed["sticker"], max(8, int(round(size))), placed["white_band"])
    side = flat.shape[0]
    scale = side / (1 + 2 * style.STICKER_MARGIN)
    premultiplied = np.dstack([flat[..., :3] * flat[..., 3:] / 255.0, flat[..., 3]])
    lying = cv2.remap(premultiplied.astype(np.float32),
                      (u * scale + side / 2 - 0.5).astype(np.float32),
                      (v * scale + side / 2 - 0.5).astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    coverage = np.where(facing, lying[..., 3] / 255.0, 0.0)
    colour = lying[..., :3] / np.maximum(lying[..., 3:] / 255.0, 1e-6)
    colour = colour * _shade(picture, coverage > 0.5, size)[..., None]
    if placed["white_band"]:
        step = style.STICKER_EDGE * size
        inside = ndimage.shift(coverage, (-step, -step), order=1)
        colour = colour * (1 - np.clip(coverage - inside, 0, 1)
                           * style.STICKER_EDGE_DARKEN)[..., None]
    return np.clip(colour, 0, 255), coverage


def sticker_pngs(picture_png: bytes, cutout_png: bytes | None, placed: dict
                 ) -> tuple[bytes, bytes | None]:
    """The picture with the sticker on it, and its transparent cutout with
    the same when there is one; then the sticker stays inside the cutout."""
    picture = np.asarray(Image.open(io.BytesIO(picture_png)).convert("RGB"), float)
    colour, coverage = put(picture, placed)
    cutout = None
    if cutout_png is not None:
        cutout = np.array(Image.open(io.BytesIO(cutout_png)).convert("RGBA"), float)
        if cutout.shape[:2] != picture.shape[:2]:
            raise ValueError("the cutout is not the picture's size")
        coverage = coverage * cutout[..., 3] / 255.0

    def over(base):
        return base + coverage[..., None] * (colour - base)

    def png(array, mode):
        output = io.BytesIO()
        Image.fromarray(np.clip(np.rint(array), 0, 255).astype(np.uint8), mode).save(output, "PNG")
        return output.getvalue()

    if cutout is not None:
        cutout[..., :3] = over(cutout[..., :3])
    return png(over(picture), "RGB"), None if cutout is None else png(cutout, "RGBA")
