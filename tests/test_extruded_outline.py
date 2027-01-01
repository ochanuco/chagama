import numpy as np
import pytest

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
