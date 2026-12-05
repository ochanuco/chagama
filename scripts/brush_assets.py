"""Turn brush-stroke scans into the strips `brush_texture` paints with.

Each scan is rotated so its stroke runs left to right, flipped so the end
with more ink (the press) is on the left, cropped to the ink and saved as a
greyscale coverage strip at most STRIP_LENGTH long.

    uv run scripts/brush_assets.py <dir of brushNNN.png> assets/brushes
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

STROKES = (1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 21, 22, 23, 26, 27, 28,
           35, 36, 38, 39, 41, 43, 101, 102)
STRIP_LENGTH = 512


def strip(path: Path) -> Image.Image:
    alpha = np.array(Image.open(path).convert("RGBA"))[..., 3].astype(float)
    ys, xs = np.nonzero(alpha > 8)
    weights = alpha[ys, xs]
    cx, cy = np.average(xs, weights=weights), np.average(ys, weights=weights)
    cov = np.cov(np.vstack([xs - cx, ys - cy]), aweights=weights)
    vx, vy = np.linalg.eigh(cov)[1][:, -1]
    angle = np.degrees(np.arctan2(vy, vx))
    image = Image.fromarray(alpha.astype(np.uint8)).rotate(
        angle, resample=Image.BICUBIC, expand=True)
    ink = np.array(image).astype(float)
    ys, xs = np.nonzero(ink > 8)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    half = ink.shape[1] // 2
    if ink[:, half:].sum() > ink[:, :half].sum():
        ink = ink[:, ::-1]
    result = Image.fromarray(ink.astype(np.uint8))
    scale = min(1.0, STRIP_LENGTH / result.width)
    return result.resize((max(1, round(result.width * scale)),
                          max(1, round(result.height * scale))), Image.LANCZOS)


def main(source: str, target: str) -> None:
    out = Path(target)
    out.mkdir(parents=True, exist_ok=True)
    for number in STROKES:
        name = f"brush{number:03d}"
        strip(Path(source) / f"{name}.png").save(out / f"{name}.png", optimize=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
