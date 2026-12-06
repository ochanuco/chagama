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


def test_offset_band_thins_toward_the_light():
    figure = _disc(600)
    alphas, _ = delivery.band_layers(figure, None, "n", "offset")
    band = alphas[len(delivery_style.OUTLINES) - 1][:, 290:310] >= 0.5
    rows = np.nonzero(band.any(axis=1))[0]
    top = rows[rows < 300].size
    bottom = rows[rows > 300].size
    assert top > 0
    assert bottom > 2 * top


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


def test_drop_shadow_is_cast_by_the_bands_under_the_stroke_shadow():
    figure = _disc(600)
    alphas, _ = delivery.band_layers(figure, None, "n", "offset")
    cast = delivery._drop_shadow(figure, alphas, None, "n")
    bands_only = delivery._drop_shadow(figure, alphas[:len(delivery_style.OUTLINES)], None, "n")
    assert cast.sum() > 0
    assert cast[alphas[-1] >= 0.99].max() < 0.02
    assert not np.any(cast > bands_only + 1e-9)


def test_transparent_stroke_shadow_carries_its_drop_shadow():
    figure = _disc(600)
    px = np.full(figure.shape + (3,), 200.0)
    coverage = figure.astype(float)
    plain = delivery._transparent_over_bands(px, figure, coverage, "n", "", None)
    shadowed = delivery._transparent_over_bands(px, figure, coverage, "n", "", None,
                                                stroke_shadow="offset")
    alphas, _ = delivery.band_layers(figure, None, "n", "offset")
    covered = np.clip(sum(alphas), 0.0, 1.0)
    extra = (shadowed.outline_alpha > covered + 0.05) & (plain.outline_alpha == 0)
    assert extra.any()


def test_stage_does_not_cast_again_from_a_stroke_shadow():
    from chagama.application.stage import inherited_shadow
    assert inherited_shadow({"transparent": True, "stroke_light": "n"}) == "n"
    assert inherited_shadow({"transparent": True, "stroke_light": "n",
                             "stroke_shadow": "offset"}) is None
