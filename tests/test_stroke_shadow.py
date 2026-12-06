import numpy as np
import pytest

from chagama.domain.yukari import delivery_style
from chagama.infrastructure.imaging import delivery


def _disc(size: int = 200) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    return (yy - size / 2) ** 2 + (xx - size / 2) ** 2 <= (size / 4) ** 2


def test_without_stroke_shadow_is_band_alphas():
    figure = _disc()
    alphas, colours = delivery.band_layers(figure, None, "n", None)
    expected = delivery.band_alphas(figure, None, "n")
    assert len(alphas) == len(colours) == len(expected)
    for got, want in zip(alphas, expected):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("style", ("deep", "offset", "hatch", "halftone"))
def test_stroke_shadow_adds_one_layer_away_from_the_light(style):
    figure = _disc()
    alphas, colours = delivery.band_layers(figure, None, "n", style)
    assert len(alphas) == len(colours) == len(delivery_style.OUTLINES) + 1
    shadow = alphas[-1]
    quarter = figure.shape[0] // 4
    far = shadow[-quarter:].sum()
    assert far > 0
    assert shadow[:quarter].sum() < 0.05 * far
    assert not shadow[figure].any()


def test_offset_leaves_a_gap_to_the_band():
    figure = _disc(600)
    alphas, _ = delivery.band_layers(figure, None, "s", "offset")
    outer = figure.copy()
    for alpha in alphas[:-1]:
        outer |= alpha >= 0.5
    ring = delivery.ndimage.binary_dilation(outer, iterations=1) & ~outer
    assert alphas[-1][ring].max() < 0.5


def test_stroke_shadow_needs_a_light_direction():
    figure = _disc()
    alphas, _ = delivery.band_layers(figure, None, "even", "deep")
    assert len(alphas) == len(delivery_style.OUTLINES)


def test_unknown_stroke_shadow_is_rejected():
    with pytest.raises(ValueError):
        delivery.band_layers(_disc(), None, "n", "glow")


def test_hatch_fade_extends_the_band_over_hatching():
    figure = _disc(600)
    alphas, colours = delivery.band_layers(figure, None, "n", "hatch_fade")
    assert len(alphas) == len(delivery_style.OUTLINES) + 2
    np.testing.assert_array_equal(colours[-2], colours[-3])
    band, hatch = alphas[-2], alphas[-1]
    reach = lambda alpha: np.nonzero((alpha > 0.5).any(axis=1))[0].max()
    assert reach(band) > reach(alphas[-3])
    assert reach(hatch) >= reach(band)


@pytest.mark.parametrize("style,extra", [("brush", 1), ("brush_hatch", 2)])
def test_brush_sweeps_the_band_further(style, extra):
    figure = _disc(600)
    alphas, colours = delivery.band_layers(figure, None, "n", style)
    assert len(alphas) == len(colours) == len(delivery_style.OUTLINES) + extra
    sweep = alphas[len(delivery_style.OUTLINES)]
    np.testing.assert_array_equal(colours[len(delivery_style.OUTLINES)], colours[-1 - extra])
    reach = lambda alpha: np.nonzero((alpha > 0.5).any(axis=1))[0].max()
    assert reach(sweep) > reach(alphas[len(delivery_style.OUTLINES) - 1])


def test_brush_textures_are_the_shipped_strips():
    names = delivery.brush_textures()
    assert "brush002" in names
    assert all(name.startswith("brush") and len(name) == 8 for name in names)


def test_brush_texture_paints_the_sweep():
    figure = _disc(600)
    alphas, _ = delivery.band_layers(figure, None, "n", "brush", "brush027")
    plain, _ = delivery.band_layers(figure, None, "n", "brush")
    sweep, computed = alphas[len(delivery_style.OUTLINES)], plain[len(delivery_style.OUTLINES)]
    assert sweep.sum() > 0
    assert not np.array_equal(sweep, computed)


def test_brush_texture_lifts_off_toward_the_tip():
    figure = _disc(600)
    alphas, _ = delivery.band_layers(figure, None, "n", "brush", "brush043")
    sweep = alphas[len(delivery_style.OUTLINES)]
    middle = sweep[:, sweep.shape[1] // 2 - 40:sweep.shape[1] // 2 + 40]
    rows = np.nonzero(middle.mean(axis=1) > 0.01)[0]
    top, bottom = rows.min(), rows.max()
    quarter = (bottom - top) // 4
    assert middle[bottom - quarter:bottom + 1].mean() < middle[top:top + quarter].mean()


def test_unknown_brush_texture_is_rejected():
    with pytest.raises(ValueError):
        delivery.band_layers(_disc(), None, "n", "brush", "brush999")
