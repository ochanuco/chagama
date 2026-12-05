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


@pytest.mark.parametrize("style", delivery_style.STROKE_SHADOWS)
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
