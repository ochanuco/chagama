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


def test_stage_does_not_cast_again_from_a_stroke_shadow():
    from chagama.application.stage import inherited_shadow
    assert inherited_shadow({"transparent": True, "stroke_light": "n"}) == "n"
    assert inherited_shadow({"transparent": True, "stroke_light": "n",
                             "stroke_shadow": "offset"}) is None


_WITH_DARK_BAND = list(delivery_style.OUTLINES) + [
    {"color": "#4f3d58", "width": 1.872, "side": "away"}]
_LEANING = [{**band, "lean": delivery_style.BAND_LEAN}
            for band in [*delivery_style.OUTLINES, delivery_style.DARK_BAND]]


def test_dark_band_lies_only_away_from_the_light():
    figure = _disc(600)
    alphas = delivery.band_alphas(figure, _WITH_DARK_BAND, "n")
    inside = figure | (sum(alphas[:-1]) >= 0.5)
    band = ((alphas[-1] >= 0.5) & ~inside)[:, 290:310]
    rows = np.nonzero(band.any(axis=1))[0]
    assert rows.size > 0
    assert rows.min() > 300


def test_dark_band_needs_a_light_direction():
    figure = _disc(600)
    alphas = delivery.band_alphas(figure, _WITH_DARK_BAND, "even")
    assert not alphas[-1].any()


def test_the_purple_stays_uniform_under_a_dark_band():
    figure = _disc(600)
    alphas = delivery.band_alphas(figure, _WITH_DARK_BAND, "n")
    purple = alphas[len(delivery_style.OUTLINES) - 1][:, 295:305] >= 0.5
    rows = np.nonzero(purple.any(axis=1))[0]
    top = rows[rows < 300].size
    bottom = rows[rows > 300].size
    assert abs(top - bottom) <= 2


def test_stroke_shadow_is_one_translucent_black_layer():
    figure = _disc(600)
    alphas, colours = delivery.band_layers(figure, _WITH_DARK_BAND, "n", "deep")
    assert len(alphas) == len(_WITH_DARK_BAND) + 1
    assert np.array_equal(colours[-1], np.zeros(3))
    assert 0 < alphas[-1].max() <= delivery_style.STICKER_SHADOW_DARKEN + 1e-9


def test_shadow_throw_is_measured_from_the_band_drawn_all_around():
    unit = delivery.shadow_unit(1000, 1000, _WITH_DARK_BAND)
    assert unit == pytest.approx(10 * delivery_style.OUTLINES[-1]["width"])


def test_shadow_falls_beyond_the_dark_band():
    figure = _disc(600)
    alphas, _ = delivery.band_layers(figure, _WITH_DARK_BAND, "n", "deep")
    column = slice(290, 310)
    lowest_band = np.nonzero((alphas[-2][:, column] >= 0.5).any(axis=1))[0].max()
    lowest_shadow = np.nonzero((alphas[-1][:, column] > 0.1).any(axis=1))[0].max()
    assert lowest_shadow > lowest_band


def _visible_rows(alphas, index, column=slice(295, 305)):
    inside = sum(alphas[:index]) >= 0.5 if index else np.zeros(alphas[0].shape, bool)
    band = ((alphas[index] >= 0.5) & ~inside)[:, column]
    return np.nonzero(band.any(axis=1))[0]


@pytest.mark.parametrize("index", (1, 2))
def test_leaning_bands_thin_toward_the_light(index):
    figure = _disc(600)
    alphas = delivery.band_alphas(figure, _LEANING, "n")
    rows = _visible_rows([np.where(figure, 1.0, 0.0)] + alphas, index + 1)
    top = rows[rows < 300].size
    bottom = rows[rows > 300].size
    assert top > 0
    assert bottom > 2 * top


def test_leaning_bands_are_uniform_without_a_direction():
    figure = _disc(600)
    alphas = delivery.band_alphas(figure, _LEANING, "even")
    rows = _visible_rows([np.where(figure, 1.0, 0.0)] + alphas, 3)
    assert abs(rows[rows < 300].size - rows[rows > 300].size) <= 2
