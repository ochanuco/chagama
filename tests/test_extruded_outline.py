import numpy as np
import pytest
from scipy import ndimage

from chagama.application.stage import inherited_shadow, throws_own_shadow
from chagama.domain.yukari import delivery_style
from chagama.infrastructure.imaging import delivery

SIZE = 600
CENTRE = SIZE // 2


def _disc() -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    return (yy - CENTRE) ** 2 + (xx - CENTRE) ** 2 <= 150 ** 2


def _layers(light: str = "w"):
    return delivery.band_layers(_disc(), None, light, "extruded")


def _run(mask_line: np.ndarray) -> int:
    """Length of the first run of True in a 1-D mask."""
    hits = np.nonzero(mask_line)[0]
    if not hits.size:
        return 0
    breaks = np.nonzero(np.diff(hits) > 1)[0]
    return int((breaks[0] + 1) if breaks.size else hits.size)


def _visible(alphas, index):
    above = sum(alphas[:index]) if index else np.zeros(alphas[0].shape)
    return (alphas[index] >= 0.5) & (above < 0.5) & ~_disc()


def test_without_a_direction_it_is_the_flat_bands():
    figure = _disc()
    alphas, colours = delivery.band_layers(figure, None, "even", "extruded")
    expected = delivery.band_alphas(figure, None)
    assert len(alphas) == len(colours) == len(expected)
    for got, want in zip(alphas, expected):
        np.testing.assert_array_equal(got, want)


def test_flat_is_the_rows_as_given():
    figure = _disc()
    alphas, _ = delivery.band_layers(figure, None, "w", "flat")
    assert len(alphas) == len(delivery_style.OUTLINES)


def test_the_white_is_the_first_row_widened_all_round():
    alphas, _ = _layers()
    white = _visible(alphas, 0)
    right = _run(white[CENTRE, CENTRE:])
    left = _run(white[CENTRE, CENTRE::-1])
    top = _run(white[CENTRE::-1, CENTRE])
    bottom = _run(white[CENTRE:, CENTRE])
    assert max(right, left, top, bottom) - min(right, left, top, bottom) <= 1
    flat, _ = delivery.band_layers(_disc(), None, "w", "flat")
    flat_left = _run(_visible(flat, 0)[CENTRE, CENTRE::-1])
    assert left >= flat_left


def test_the_outer_band_is_thin_facing_the_light_and_on_its_sides():
    alphas, _ = _layers()
    outer = _visible(alphas, 3)
    far = _run(outer[CENTRE, CENTRE:])
    near = _run(outer[CENTRE, CENTRE::-1])
    side = _run(outer[CENTRE::-1, CENTRE])
    style = delivery_style.EXTRUDED_OUTLINE
    unit = SIZE / 100 * style["outer_width"]
    assert near <= unit * style["near"] + 2
    assert side <= unit * style["near"] + 2
    assert far >= unit * style["far"] - 2


def test_the_lines_lie_only_away_from_the_light():
    alphas, _ = _layers()
    for index in (1, 2):
        line = alphas[index]
        assert line[:, CENTRE:].sum() > 0
        assert line[:, :CENTRE - 20].sum() == 0


def test_the_shadow_fades_along_its_throw_away_from_the_light():
    alphas, colours = _layers()
    shadow = alphas[-1]
    assert shadow[:, :CENTRE - 20].sum() == 0
    row = shadow[CENTRE, CENTRE:]
    lit = row[row > 0]
    assert lit.max() <= delivery_style.EXTRUDED_OUTLINE["shadow_darken"] + 1e-9
    assert np.all(np.diff(lit[1:]) <= 1e-9)


def test_the_shadow_runs_the_length_asked_for_and_moves_nothing_else():
    figure = _disc()
    unit = SIZE / 100 * delivery_style.EXTRUDED_OUTLINE["outer_width"]
    default, _ = _layers()
    for length in delivery_style.SHADOW_LENGTHS:
        alphas, _ = delivery.band_layers(figure, None, "w", "extruded", length)
        assert abs(_run(alphas[-1][CENTRE, CENTRE:] > 0) - unit * length) <= 3
        for got, want in zip(alphas[:-1], default[:-1]):
            np.testing.assert_array_equal(got, want)


def test_yukari_inks_are_the_agreed_colours():
    _, colours = _layers()
    hexes = ["#%02x%02x%02x" % tuple(int(round(v)) for v in colour)
             for colour in (colours[1], colours[2], colours[-1])]
    assert hexes == [delivery_style.EXTRUDED_OUTLINE["crease"],
                     delivery_style.EXTRUDED_OUTLINE["edge"],
                     delivery_style.EXTRUDED_OUTLINE["shadow"]]


def test_extruded_takes_its_colours_from_the_first_and_last_rows():
    rows = [{"color": "#ffffff", "width": 0.8}, {"color": "#f48e00", "width": 1.04}]
    assert delivery.extruded_bands(rows) == [
        {"color": "#ffffff", "width": 0.8 + delivery_style.EXTRUDED_OUTLINE["white_width"]},
        {"color": "#f48e00", "width": delivery_style.EXTRUDED_OUTLINE["outer_width"]}]


@pytest.mark.parametrize("parameters, own", [
    ({"transparent": True, "stroke_light": "n", "outline_style": "extruded",
      "outlines": list(delivery_style.OUTLINES)}, True),
    ({"transparent": True, "stroke_light": "even", "outline_style": "extruded"}, False),
    ({"transparent": True, "stroke_light": "n", "outline_style": "extruded",
      "outlines": []}, False),
    ({"transparent": True, "stroke_light": "n", "outline_style": "flat"}, False),
    ({"transparent": True, "stroke_light": "n"}, False),
])
def test_stage_does_not_cast_again_from_an_extruded_delivery(parameters, own):
    assert throws_own_shadow(parameters) is own
    if own:
        assert inherited_shadow(parameters) is None


def test_stage_still_casts_from_a_flat_transparent_delivery():
    assert inherited_shadow({"transparent": True, "stroke_light": "n",
                             "outline_style": "flat"}) == "n"


def test_a_stitch_is_the_extruded_style_with_dashes_on_its_white():
    figure = _disc()
    alphas, colours = delivery.band_layers(figure, None, "w", "stitch")
    plain, plain_colours = _layers()
    for got, want in zip(alphas[1:], plain, strict=True):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(colours[0], delivery._band_colours()[-1])
    sewn = alphas[0] >= 0.5
    white = (plain[0] >= 0.5) & ~figure
    assert sewn.any() and not (sewn & ~white).any()
    dashes = ndimage.label(sewn, np.ones((3, 3)))[1]
    loop = 2 * np.pi * np.hypot(*(np.argwhere(sewn) - CENTRE).T).mean()
    # The seam is measured along the pixel contour, up to 8% longer than the circle.
    assert dashes == pytest.approx(
        loop / (delivery_style.STITCH_LINE["pitch"] * SIZE / 100), rel=0.08)


def test_a_double_is_white_colour_white_colour_the_same_all_round():
    alphas, colours = delivery.band_layers(_disc(), None, "even", "double")
    white, outer = delivery._band_colours()
    for got, want in zip(colours, (white, outer, white, outer), strict=True):
        np.testing.assert_array_equal(got, want)
    for index in range(4):
        band = _visible(alphas, index)
        runs = [_run(band[CENTRE, CENTRE:]), _run(band[CENTRE, CENTRE::-1]),
                _run(band[CENTRE:, CENTRE]), _run(band[CENTRE::-1, CENTRE])]
        assert min(runs) >= 1 and max(runs) - min(runs) <= 1


@pytest.mark.parametrize("style, light, colour", [
    ("stitch", "n", "#454f86"), ("double", "even", "#454f86")])
def test_the_new_styles_recompose_from_their_layers(style, light, colour):
    figure = _disc()
    rows = [{"color": "#ffffff", "width": 0.8}, {"color": colour, "width": 1.04}]
    flat, bands, outline, alpha = delivery._sticker_layers(
        figure, (200, 180, 230), (*figure.shape, 3), light, None, True, None, None,
        rows, style)
    again = flat * (1 - alpha[..., None]) + outline * alpha[..., None]
    assert np.abs(again - bands).max() < 1.5


def test_stage_leaves_the_stitch_shadow_alone_and_casts_for_a_double():
    drawn = {"transparent": True, "stroke_light": "n"}
    assert throws_own_shadow({**drawn, "outline_style": "stitch"})
    assert not throws_own_shadow({**drawn, "outline_style": "double"})
