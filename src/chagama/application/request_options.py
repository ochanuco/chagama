"""Turn a `requests` row's JSON `options` into a use-case's kwargs.

The wire contract is chimera's docs/worker-protocol.md.
"""

from __future__ import annotations

from collections.abc import Mapping

from ..domain.yukari.delivery_style import (
    DELIVER_DEFAULTS,
    DOF_F_NUMBER,
    DOF_SCOPE,
    DOF_VIEWFINDER,
    FRAME_COORD_RANGE,
    FRAME_EXPAND,
    FRAME_LINE_PATTERNS,
    FRAME_PAPER,
    FRAME_POINTS_MAX,
    FRAME_SIDE_CHOICES,
    FRAME_SIDE_DEFAULTS,
    FRAME_SIDES,
    FRAME_STROKE_MODES,
    FRAME_STROKE_POINTS_MAX,
    FRAME_STROKE_WIDTH_MAX_PCT,
    FRAME_STROKES_MAX,
    LENS_CENTER_DEFAULT,
    LENS_RADIUS,
    LENS_SHAPE,
    LENS_STRENGTH,
    LIGHT_FROM_DEFAULT,
    MATTE_MODELS,
    LIGHT_SCENES,
    LIGHTING_STRENGTH,
    MAGENTA_STRENGTH,
    SATURATION_STRENGTH,
    PHOTO_BOKEH,
    PHOTO_FOCAL_LENGTH,
    PHOTO_HEIGHT,
    PHOTO_NEARER,
    PHOTO_PLACE_DEFAULT,
    PHOTO_PLACE_MAX_Y,
    PHOTO_TILT,
    OUTLINE_WIDTH_MAX_PCT,
    OUTLINES_MAX,
    OUTLINE_STYLES,
    EXTRUDED_STYLES,
    SHADOW_LENGTHS,
    STROKE_CHOICES,
    STROKE_EVEN,
    STROKE_LIGHTS,
    Light,
)
from ..domain.recipes import backdrop_palette, deliver_outlines, frame_bands
from ..domain.yukari import sticker_style, trail_style
from ..infrastructure.imaging.backdrops import PATTERNS, is_backdrop
from ..infrastructure.imaging.backdrops import paper as default_paper
from .deliver import RECIPE_DEFAULT
from .picture_source import stroke_light_conflict
from .redraw import HIRES_DENOISE

_KNOWN_DELIVER_OPTIONS = frozenset({
    "keep_scene", "transparent", "backdrop", "stroke_light", "outlines",
    "outline_style", "shadow_length", "matte", "light",
    "see_through", "saturation", "magenta",
})
# The see-through gain's range; 1 is the cut as solved.
_SEE_THROUGH_RANGE = (1.0, 5.0)

# The photo keys only apply to a delivery set in a photo (stage).
_DOF_PHOTO_OPTIONS = frozenset({"stand_at", "nearer", "tilt", "bokeh", "focal_length"})
_KNOWN_DOF_OPTIONS = frozenset({"focus", "f_number", "scope", "viewfinder"}) | _DOF_PHOTO_OPTIONS

_KNOWN_LENS_OPTIONS = frozenset({"center", "strength", "shape", "radius"})

_KNOWN_PHOTO_OPTIONS = frozenset({
    "photo", "place", "height", "stand_at", "nearer", "focus", "f_number", "tilt", "bokeh",
    "focal_length"})

_KNOWN_STAGE_OPTIONS = frozenset({"photo", "place", "height", "backdrop", "shadow_from",
                                  "light", "frame"})
_STAGE_PHOTO_OPTIONS = frozenset({"photo", "place", "height"})
_STAGE_PATTERN_OPTIONS = frozenset({"backdrop", "shadow_from", "light", "frame"})
_KNOWN_FRAME_KEYS = frozenset({"box", "sides", "line", "rim", "paper", "canvas", "expand",
                               "strokes"})

_KNOWN_LIGHTING_OPTIONS = frozenset({"direction", "strength", "scene"})
_KNOWN_STICKER_OPTIONS = frozenset(
    {"sticker", "position", "height", "angle", "curve", "white_band"})
_KNOWN_SATURATION_OPTIONS = frozenset({"strength", "matte"})
_KNOWN_TRAIL_OPTIONS = frozenset({
    "template", "points", "front", "path", "rule", "width", "color", "head",
    "head_at_end", "in_frame", "seed"})

_KNOWN_REDRAW_OPTIONS = {
    "hires": frozenset({"hires", "denoise"}),
}


def _outlines_argument(value: object, *, key: str = "outlines") -> list[dict] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{key} must be null or an array, got {type(value).__name__}")
    if len(value) > OUTLINES_MAX:
        raise ValueError(f"{key} must have at most {OUTLINES_MAX} entries, got {len(value)}")
    parsed = []
    for index, outline in enumerate(value):
        where = f"{key}[{index}]"
        if not isinstance(outline, Mapping) or set(outline) != {"color", "width"}:
            raise ValueError(f"{where} must be {{\"color\", \"width\"}}, got {outline!r}")
        width = _number(outline["width"], key=f"{where}.width")
        if not (0 < width <= OUTLINE_WIDTH_MAX_PCT):
            raise ValueError(
                f"{where}.width must be > 0 and <= {OUTLINE_WIDTH_MAX_PCT:g}, got {width!r}")
        band = {"color": _hex_colour(outline["color"], key=f"{where}.color"),
                "width": width}
        parsed.append(band)
    return parsed


def _hex_colour(value: object, *, key: str) -> str:
    if (not isinstance(value, str) or len(value) != 7 or value[0] != "#"
            or any(c not in "0123456789abcdefABCDEF" for c in value[1:])):
        raise ValueError(f"{key} must be #rrggbb, got {value!r}")
    return value.lower()


def _number(value: object, *, key: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{key} must be a number, got {value!r}")
    return float(value)


def _frame_share(value: object, *, key: str) -> float:
    share = _number(value, key=key)
    low, high = FRAME_COORD_RANGE
    if not (low <= share <= high):
        raise ValueError(f"{key} must be within {low:g}..{high:g}, got {value!r}")
    return share


def _frame_rect(value: object, *, key: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{key} must be [x0, y0, x1, y1], got {value!r}")
    x0, y0, x1, y1 = (_frame_share(v, key=f"{key}[{i}]") for i, v in enumerate(value))
    if not (x0 < x1 and y0 < y1):
        raise ValueError(f"{key} must have x0 < x1 and y0 < y1, got {value!r}")
    return [x0, y0, x1, y1]


def _frame_canvas(value: object, *, key: str) -> list[float | None] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{key} must be [x0, y0, x1, y1] (each a share or null), got {value!r}")
    rect = [None if v is None else _frame_share(v, key=f"{key}[{i}]")
            for i, v in enumerate(value)]
    for low, high in ((rect[0], rect[2]), (rect[1], rect[3])):
        if low is not None and high is not None and not low < high:
            raise ValueError(f"{key} must have x0 < x1 and y0 < y1, got {value!r}")
    return None if all(v is None for v in rect) else rect


def _frame_expand(value: object, *, key: str) -> bool | dict[str, bool]:
    if isinstance(value, bool):
        return value
    if (not isinstance(value, Mapping) or not set(value) <= set(FRAME_SIDES)
            or not all(isinstance(v, bool) for v in value.values())):
        raise ValueError(
            f"{key} must be true, false or an object of {list(FRAME_SIDES)} booleans, "
            f"got {value!r}")
    return {side: value.get(side, FRAME_EXPAND) for side in FRAME_SIDES}


def _frame_strokes(value: object, *, key: str) -> list[dict]:
    if not isinstance(value, list):
        raise ValueError(f"{key} must be an array, got {type(value).__name__}")
    if len(value) > FRAME_STROKES_MAX:
        raise ValueError(f"{key} must have at most {FRAME_STROKES_MAX} strokes, got {len(value)}")
    parsed, total = [], 0
    for index, stroke in enumerate(value):
        where = f"{key}[{index}]"
        if not isinstance(stroke, Mapping) or set(stroke) != {"mode", "width", "points"}:
            raise ValueError(f"{where} must be {{\"mode\", \"width\", \"points\"}}, got {stroke!r}")
        if stroke["mode"] not in FRAME_STROKE_MODES:
            raise ValueError(
                f"{where}.mode must be one of {list(FRAME_STROKE_MODES)}, got {stroke['mode']!r}")
        width = _number(stroke["width"], key=f"{where}.width")
        if not (0 < width <= FRAME_STROKE_WIDTH_MAX_PCT):
            raise ValueError(f"{where}.width must be > 0 and <= "
                             f"{FRAME_STROKE_WIDTH_MAX_PCT:g}, got {width!r}")
        points = stroke["points"]
        if not isinstance(points, list) or not 1 <= len(points) <= FRAME_STROKE_POINTS_MAX:
            raise ValueError(
                f"{where}.points must be 1..{FRAME_STROKE_POINTS_MAX} [x, y] points")
        total += len(points)
        if total > FRAME_POINTS_MAX:
            raise ValueError(f"{key} must have at most {FRAME_POINTS_MAX} points in all")
        xy = []
        for number, point in enumerate(points):
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError(f"{where}.points[{number}] must be [x, y], got {point!r}")
            xy.append([_frame_share(v, key=f"{where}.points[{number}]") for v in point])
        parsed.append({"mode": stroke["mode"], "width": width, "points": xy})
    return parsed


def _frame_band(value: object, default: Mapping, *, key: str) -> dict | None:
    if value is None:
        return None
    keys = set(default)
    if not isinstance(value, Mapping) or not set(value) <= keys:
        raise ValueError(f"{key} must be null or an object of {sorted(keys)}, got {value!r}")
    value = {**default, **value}
    width = _number(value["width"], key=f"{key}.width")
    if not (0 <= width <= OUTLINE_WIDTH_MAX_PCT):
        raise ValueError(f"{key}.width must be within 0..{OUTLINE_WIDTH_MAX_PCT:g}, got {width!r}")
    if width == 0:
        return None
    band = {"color": _hex_colour(value["color"], key=f"{key}.color"), "width": width}
    if "pattern" in value:
        if value["pattern"] not in FRAME_LINE_PATTERNS:
            raise ValueError(f"{key}.pattern must be one of {list(FRAME_LINE_PATTERNS)}, "
                             f"got {value['pattern']!r}")
        band["pattern"] = value["pattern"]
    return band


def _frame_argument(value: object, *, recipe: str | None = None,
                    paper: str = FRAME_PAPER, key: str = "frame") -> dict | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be null or an object, got {type(value).__name__}")
    unknown = sorted(set(value) - _KNOWN_FRAME_KEYS)
    if unknown:
        raise ValueError(f"{key} has unknown keys: {unknown}")
    if "box" not in value:
        raise ValueError(f"{key}.box is required")
    sides = value.get("sides", {})
    if not isinstance(sides, Mapping) or not set(sides) <= set(FRAME_SIDES):
        raise ValueError(f"{key}.sides must be an object of {list(FRAME_SIDES)}, got {sides!r}")
    for side, choice in sides.items():
        if choice not in FRAME_SIDE_CHOICES:
            raise ValueError(f"{key}.sides.{side} must be one of "
                             f"{list(FRAME_SIDE_CHOICES)}, got {choice!r}")
    line, rim = frame_bands(recipe)
    return {"box": _frame_rect(value["box"], key=f"{key}.box"),
            "sides": {side: sides.get(side, FRAME_SIDE_DEFAULTS[side]) for side in FRAME_SIDES},
            "line": _frame_band(value.get("line", line), line, key=f"{key}.line"),
            "rim": _frame_band(value.get("rim", rim), rim, key=f"{key}.rim"),
            "paper": _hex_colour(value.get("paper", paper), key=f"{key}.paper"),
            "canvas": _frame_canvas(value.get("canvas"), key=f"{key}.canvas"),
            "expand": _frame_expand(value.get("expand", FRAME_EXPAND), key=f"{key}.expand"),
            "strokes": _frame_strokes(value.get("strokes", []), key=f"{key}.strokes")}


def _light_argument(value: object, *, key: str = "light") -> Light | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be null or an object, got {type(value).__name__}")
    unknown = sorted(set(value) - {"scene", "from"})
    if unknown:
        raise ValueError(f"{key} has unknown keys: {unknown}")
    scene = value.get("scene")
    if scene not in LIGHT_SCENES:
        raise ValueError(
            f"{key}.scene must be one of {sorted(LIGHT_SCENES)}, got {scene!r}")
    direction = value.get("from", LIGHT_FROM_DEFAULT)
    if direction not in STROKE_LIGHTS:
        raise ValueError(
            f"{key}.from must be one of {sorted(STROKE_LIGHTS)}, got {direction!r}")
    return Light(scene, direction)


def _denoise_argument(value: object, *, key: str = "denoise", max_value: float = 1) -> float:
    if not (isinstance(value, (int, float)) and not isinstance(value, bool)):
        raise ValueError(f"{key} must be a number, got {type(value).__name__}")
    if not (0 < value <= max_value):
        raise ValueError(f"{key} must be > 0 and <= {max_value}, got {value!r}")
    return float(value)


def redraw_arguments(options: Mapping) -> dict:
    """Validate a redraw request's `options` and map it to redraw() kwargs.

    `method` selects which options are accepted, and every method takes
    `cut` (false when absent) and, with `cut`, `matte` and `white_band` (false
    when absent); unknown keys or a wrong type raise ValueError naming the
    offending key.
    """
    if not isinstance(options, Mapping):
        raise ValueError(
            f"redraw options must be an object, got {type(options).__name__}")
    method = options.get("method")
    if method not in _KNOWN_REDRAW_OPTIONS:
        raise ValueError(
            f"method must be one of {sorted(_KNOWN_REDRAW_OPTIONS)}, got {method!r}")
    unknown = sorted(set(options) - _KNOWN_REDRAW_OPTIONS[method] 
                     - {"method", "cut", "matte", "white_band"})
    if unknown:
        raise ValueError(
            f"redraw {method} が受け付けない option です: {', '.join(unknown)}")
    cut = options.get("cut", False)
    if not isinstance(cut, bool):
        raise ValueError(f"cut must be true or false, got {cut!r}")
    matte = _matte_argument(options)
    if matte and not cut:
        raise ValueError("matte は cut: true の redraw にだけ使えます")
    white_band = options.get("white_band", False)
    if not isinstance(white_band, bool):
        raise ValueError(f"white_band must be true or false, got {white_band!r}")
    if white_band and not cut:
        raise ValueError("white_band は cut: true の redraw にだけ使えます")

    hires = options.get("hires")
    if not (isinstance(hires, int) and not isinstance(hires, bool)):
        raise ValueError(f"hires must be an integer, got {hires!r}")
    if hires <= 0:
        raise ValueError(f"hires must be at least 1, got {hires!r}")
    denoise = (_denoise_argument(options["denoise"]) if "denoise" in options
               else HIRES_DENOISE)
    return {"method": method, "hires": hires, "denoise": denoise, "cut": cut,
            **({"white_band": white_band} if cut else {}), **matte}


def deliver_arguments(options: Mapping) -> dict:
    """Validate a deliver request's `options` and map it to deliver() kwargs.

    Absent keys take DELIVER_DEFAULTS, except `outlines`, left None for the
    source's recipe to fill, and `outline_style`, `flat` when `outlines`
    is given; unknown keys or a wrong type raise ValueError
    naming the offending key.
    """
    if not isinstance(options, Mapping):
        raise ValueError(
            f"deliver options must be an object, got {type(options).__name__}")
    unknown = sorted(set(options) - _KNOWN_DELIVER_OPTIONS)
    if unknown:
        raise ValueError(f"deliver が受け付けない option です: {', '.join(unknown)}")
    def boolean(key: str, default: bool = False) -> bool:
        value = options.get(key, default)
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be a boolean, got {type(value).__name__}")
        return value

    transparent = options.get("transparent")
    if transparent is not None and not isinstance(transparent, bool):
        raise ValueError(
            f"transparent must be null or a boolean, got {type(transparent).__name__}")
    keep_scene = boolean("keep_scene")
    if transparent is None and "backdrop" in options and options["backdrop"] is None:
        transparent = True
    transparent = bool(transparent) and not keep_scene

    if "backdrop" not in options:
        backdrop = None if transparent else DELIVER_DEFAULTS["backdrop"]
    else:
        backdrop = options["backdrop"]
        if backdrop is not None:
            if not isinstance(backdrop, str):
                raise ValueError(
                    f"backdrop must be null or a string, got {type(backdrop).__name__}")
            if not is_backdrop(backdrop):
                names = ", ".join(repr(key) for key in sorted(PATTERNS))
                raise ValueError(
                    f"backdrop must be null, a #RRGGBB colour or one of {names}, "
                    f"got {backdrop!r}")

    light = _light_argument(options.get("light"))
    if "stroke_light" not in options:
        stroke_light = light.direction if light is not None else RECIPE_DEFAULT
    else:
        stroke_light = options["stroke_light"]
        if stroke_light is not None and stroke_light not in STROKE_CHOICES:
            valid = ", ".join(repr(key) for key in STROKE_CHOICES)
            raise ValueError(
                f"stroke_light must be null or one of {valid}, got {stroke_light!r}")
    if (light is not None and stroke_light in STROKE_LIGHTS
            and stroke_light != light.direction):
        raise ValueError(stroke_light_conflict(light.direction))

    outlines = _outlines_argument(options.get("outlines"))

    outline_style = options.get("outline_style")
    if outline_style is None:
        outline_style = ("flat" if outlines is not None
                         else DELIVER_DEFAULTS["outline_style"])
    elif outline_style not in OUTLINE_STYLES:
        valid = ", ".join(repr(key) for key in OUTLINE_STYLES)
        raise ValueError(
            f"outline_style must be null or one of {valid}, got {outline_style!r}")
    if outline_style != "flat" and outlines and len(outlines) != 2:
        raise ValueError(f"outline_style {outline_style} の outlines は白と外側の 2 本だけ")
    if outline_style == "double" and stroke_light is RECIPE_DEFAULT:
        stroke_light = STROKE_EVEN
    shadow_length = options.get("shadow_length")
    if shadow_length is None:
        shadow_length = (DELIVER_DEFAULTS["shadow_length"]
                         if outline_style in EXTRUDED_STYLES else None)
    elif isinstance(shadow_length, bool) or shadow_length not in SHADOW_LENGTHS:
        valid = ", ".join(f"{length:g}" for length in SHADOW_LENGTHS)
        raise ValueError(
            f"shadow_length must be null or one of {valid}, got {shadow_length!r}")
    elif outline_style not in EXTRUDED_STYLES:
        raise ValueError("shadow_length は outline_style extruded / stitch のときだけ")

    see_through = options.get("see_through")
    if see_through is None:
        see_through = 1.0
    elif not isinstance(see_through, (int, float)) or isinstance(see_through, bool):
        raise ValueError(
            f"see_through must be null or a number, got {type(see_through).__name__}")
    low, high = _SEE_THROUGH_RANGE
    if not low <= see_through <= high:
        raise ValueError(f"see_through must be between {low:g} and {high:g}, got {see_through!r}")

    saturation = float(_ranged(options, "saturation", SATURATION_STRENGTH))
    magenta = (None if options.get("magenta") is None
               else _ranged(options, "magenta", MAGENTA_STRENGTH))

    return {
        "keep_scene": keep_scene,
        "transparent": transparent,
        "backdrop": backdrop,
        "stroke_light": stroke_light,
        "outlines": outlines,
        "outline_style": outline_style,
        **({"shadow_length": float(shadow_length)}
           if shadow_length is not None else {}),
        "light": light,
        "saturation": 0.0 if keep_scene else saturation,
        **({"magenta": 0.0 if keep_scene else magenta}
           if magenta is not None else {}),
        **({"see_through": float(see_through)} if see_through != 1.0 else {}),
        **_matte_argument(options),
    }


def _matte_argument(options: Mapping) -> dict:
    matte = options.get("matte")
    if matte is None:
        return {}
    if matte not in MATTE_MODELS:
        valid = ", ".join(repr(key) for key in MATTE_MODELS)
        raise ValueError(f"matte must be null or one of {valid}, got {matte!r}")
    return {"matte": matte}


def dof_arguments(options: Mapping) -> dict:
    """Validate a dof request's `options` and map it to dof() kwargs.

    `focus` is required; absent keys take the catalog defaults; unknown keys
    or a wrong type raise ValueError naming the offending key.
    """
    if not isinstance(options, Mapping):
        raise ValueError(
            f"dof options must be an object, got {type(options).__name__}")
    unknown = sorted(set(options) - _KNOWN_DOF_OPTIONS)
    if unknown:
        raise ValueError(f"dof が受け付けない option です: {', '.join(unknown)}")
    focus = options.get("focus")
    if (not isinstance(focus, list) or len(focus) != 2
            or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                   for v in focus)):
        raise ValueError(f"focus must be [x, y] numbers, got {focus!r}")
    if any(not (0 <= v <= 1) for v in focus):
        raise ValueError(f"focus values must be within 0..1, got {focus!r}")
    f_number = options.get("f_number", DOF_F_NUMBER["default"])
    if not isinstance(f_number, (int, float)) or isinstance(f_number, bool):
        raise ValueError(f"f_number must be a number, got {f_number!r}")
    if not (DOF_F_NUMBER["min"] <= f_number <= DOF_F_NUMBER["max"]):
        raise ValueError(
            f"f_number must be between {DOF_F_NUMBER['min']} and "
            f"{DOF_F_NUMBER['max']}, got {f_number!r}")
    scope = options.get("scope")
    if scope is None:
        scope = {}
    if not isinstance(scope, Mapping):
        raise ValueError(f"scope must be null or an object, got {type(scope).__name__}")
    unknown = sorted(set(scope) - set(DOF_SCOPE))
    if unknown:
        raise ValueError(f"scope has unknown keys: {unknown}")
    if any(not isinstance(value, bool) for value in scope.values()):
        raise ValueError(f"scope values must be booleans, got {dict(scope)!r}")
    scope = {**DOF_SCOPE, **scope}
    if not any(scope.values()):
        raise ValueError("scope は figure / outline / backdrop のどれか一つはオンにしてください")
    viewfinder = options.get("viewfinder", DOF_VIEWFINDER["default"])
    if viewfinder not in DOF_VIEWFINDER["values"]:
        raise ValueError(
            f"viewfinder must be one of {DOF_VIEWFINDER['values']}, got {viewfinder!r}")
    photo_blur = None
    if _DOF_PHOTO_OPTIONS & set(options):
        photo_blur = {"stand_at": _point(options, "stand_at", None),
                      "nearer": _ranged(options, "nearer", PHOTO_NEARER),
                      "tilt": _ranged(options, "tilt", PHOTO_TILT),
                      "bokeh": _ranged(options, "bokeh", PHOTO_BOKEH),
                      "focal_length": _focal_length(options)}
    return {"focus": (float(focus[0]), float(focus[1])),
            "f_number": float(f_number), "scope": scope, "viewfinder": viewfinder,
            "photo_blur": photo_blur}


def lens_arguments(options: Mapping) -> dict:
    """Validate a lens request's `options` and map it to lens() kwargs.

    Absent keys take the catalog defaults; unknown keys or a wrong type raise
    ValueError naming the offending key.
    """
    if not isinstance(options, Mapping):
        raise ValueError(
            f"lens options must be an object, got {type(options).__name__}")
    unknown = sorted(set(options) - _KNOWN_LENS_OPTIONS)
    if unknown:
        raise ValueError(f"lens が受け付けない option です: {', '.join(unknown)}")
    center = options.get("center", list(LENS_CENTER_DEFAULT))
    if (not isinstance(center, list) or len(center) != 2
            or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                   for v in center)):
        raise ValueError(f"center must be [x, y] numbers, got {center!r}")
    if any(not (0 <= v <= 1) for v in center):
        raise ValueError(f"center values must be within 0..1, got {center!r}")
    strength = options.get("strength", LENS_STRENGTH["default"])
    if not isinstance(strength, (int, float)) or isinstance(strength, bool):
        raise ValueError(f"strength must be a number, got {strength!r}")
    if not (LENS_STRENGTH["min"] <= strength <= LENS_STRENGTH["max"]):
        raise ValueError(
            f"strength must be between {LENS_STRENGTH['min']} and "
            f"{LENS_STRENGTH['max']}, got {strength!r}")
    if strength == 0:
        raise ValueError("strength 0 ではレンズが歪みません。魚眼は正、逆魚眼は負の値です")
    shape = options.get("shape", LENS_SHAPE["default"])
    if shape not in LENS_SHAPE["values"]:
        raise ValueError(f"shape must be one of {LENS_SHAPE['values']}, got {shape!r}")
    radius = None
    if shape == "sphere":
        radius = options.get("radius", LENS_RADIUS["default"])
        if not isinstance(radius, (int, float)) or isinstance(radius, bool):
            raise ValueError(f"radius must be a number, got {radius!r}")
        if not (LENS_RADIUS["min"] <= radius <= LENS_RADIUS["max"]):
            raise ValueError(
                f"radius must be between {LENS_RADIUS['min']} and "
                f"{LENS_RADIUS['max']}, got {radius!r}")
        radius = float(radius)
    elif "radius" in options:
        raise ValueError("radius は shape が sphere のときだけ使えます")
    return {"center": (float(center[0]), float(center[1])),
            "strength": float(strength), "shape": shape, "radius": radius}


def _point(options: Mapping, key: str, default, max_y: float = 1.0):
    value = options.get(key, default)
    if value is None:
        return None
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in value)):
        raise ValueError(f"{key} must be [x, y] numbers, got {value!r}")
    if not (0 <= value[0] <= 1 and 0 <= value[1] <= max_y):
        bounds = "0..1" if max_y == 1.0 else f"0..1 for x and 0..{max_y} for y"
        raise ValueError(f"{key} values must be within {bounds}, got {value!r}")
    return (float(value[0]), float(value[1]))


def _ranged(options: Mapping, key: str, limits: Mapping) -> float:
    value = options.get(key, limits["default"])
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{key} must be a number, got {value!r}")
    if not (limits["min"] <= value <= limits["max"]):
        raise ValueError(
            f"{key} must be between {limits['min']} and {limits['max']}, got {value!r}")
    return float(value)


def _focal_length(options: Mapping) -> str:
    value = options.get("focal_length", PHOTO_FOCAL_LENGTH["default"])
    if value not in PHOTO_FOCAL_LENGTH["values"]:
        raise ValueError(
            f"focal_length must be one of {PHOTO_FOCAL_LENGTH['values']}, got {value!r}")
    return value


def photo_arguments(options: Mapping) -> dict:
    """Validate a photo request's `options` and map it to photo() kwargs.

    `photo` (the Generation whose image is the scene) is required; absent
    keys take the catalog defaults; unknown keys or a wrong type raise
    ValueError naming the offending key.
    """
    if not isinstance(options, Mapping):
        raise ValueError(
            f"photo options must be an object, got {type(options).__name__}")
    unknown = sorted(set(options) - _KNOWN_PHOTO_OPTIONS)
    if unknown:
        raise ValueError(f"photo が受け付けない option です: {', '.join(unknown)}")
    photo_id = options.get("photo")
    if not isinstance(photo_id, str) or not photo_id:
        raise ValueError(f"photo must be the photo Generation's id, got {photo_id!r}")
    focus = options.get("focus", "subject")
    if focus != "subject":
        focus = _point(options, "focus", None)
        if focus is None:
            raise ValueError('focus must be "subject" or [x, y]')
    return {
        "photo_id": photo_id,
        "place": _point(options, "place", list(PHOTO_PLACE_DEFAULT), PHOTO_PLACE_MAX_Y),
        "height": _ranged(options, "height", PHOTO_HEIGHT),
        "stand_at": _point(options, "stand_at", None),
        "nearer": _ranged(options, "nearer", PHOTO_NEARER),
        "focus": focus,
        "f_number": _ranged(options, "f_number", DOF_F_NUMBER),
        "tilt": _ranged(options, "tilt", PHOTO_TILT),
        "bokeh": _ranged(options, "bokeh", PHOTO_BOKEH),
        "focal_length": _focal_length(options),
    }


_SHADOW_INHERITED = object()


def stage_arguments(options: Mapping, *, recipe: str | None = None) -> dict:
    """Validate a stage request's `options` and map it to stage() kwargs.

    `photo` (a photo Generation's id) sets the delivery in that photo, at
    `place` and `height`; without it the delivery is set on `backdrop`, a
    pattern or #RRGGBB (the deliver default when absent), with the drop
    shadow thrown away from `shadow_from` (a direction, null for none,
    absent to take the delivery's own light) and `light` ({scene, from}
    tinting the backdrop as a delivery in that scene; null for none; absent
    for the nearest light redraw in the picture's lineage) and `frame` (the
    backdrop fills its box; see `_frame_argument`, null or absent for none;
    its line and rim default to `recipe`'s, the staged picture's recipe, and
    its paper to the one that goes with `backdrop`).
    The two sets of keys do not mix.
    """
    if not isinstance(options, Mapping):
        raise ValueError(
            f"stage options must be an object, got {type(options).__name__}")
    unknown = sorted(set(options) - _KNOWN_STAGE_OPTIONS)
    if unknown:
        raise ValueError(f"stage が受け付けない option です: {', '.join(unknown)}")
    if "photo" in options:
        mixed = sorted(_STAGE_PATTERN_OPTIONS & set(options))
        if mixed:
            raise ValueError(f"photo と一緒には使えない option です: {', '.join(mixed)}")
        photo_id = options["photo"]
        if not isinstance(photo_id, str) or not photo_id:
            raise ValueError(f"photo must be the photo Generation's id, got {photo_id!r}")
        return {"photo_id": photo_id,
                "place": _point(options, "place", list(PHOTO_PLACE_DEFAULT),
                                PHOTO_PLACE_MAX_Y),
                "height": _ranged(options, "height", PHOTO_HEIGHT)}
    stray = sorted((_STAGE_PHOTO_OPTIONS - {"photo"}) & set(options))
    if stray:
        raise ValueError(f"photo なしでは使えない option です: {', '.join(stray)}")
    backdrop = options.get("backdrop", DELIVER_DEFAULTS["backdrop"])
    if not isinstance(backdrop, str) or not is_backdrop(backdrop):
        raise ValueError(
            f"backdrop must be one of {sorted(PATTERNS)} or a #RRGGBB colour, got {backdrop!r}")
    shadow_from = options.get("shadow_from", _SHADOW_INHERITED)
    if shadow_from is not _SHADOW_INHERITED and shadow_from is not None \
            and shadow_from not in STROKE_LIGHTS:
        raise ValueError(
            f"shadow_from must be null or one of {sorted(STROKE_LIGHTS)}, got {shadow_from!r}")
    return {"backdrop": backdrop,
            "shadow_from": None if shadow_from is _SHADOW_INHERITED else shadow_from,
            "inherit_shadow": shadow_from is _SHADOW_INHERITED,
            "light": _light_argument(options.get("light")),
            "inherit_light": "light" not in options,
            "frame": _frame_argument(options.get("frame"), recipe=recipe,
                                     paper=default_paper(backdrop, backdrop_palette(recipe)))}


def lighting_arguments(options: Mapping) -> dict:
    """Validate a lighting request's `options` and map it to lighting()
    kwargs: `direction` (null or absent for none; a scene's default is nw),
    `strength` and `scene` (sunset / moon, null or absent for none)."""
    if not isinstance(options, Mapping):
        raise ValueError(
            f"lighting options must be an object, got {type(options).__name__}")
    unknown = sorted(set(options) - _KNOWN_LIGHTING_OPTIONS)
    if unknown:
        raise ValueError(f"lighting が受け付けない option です: {', '.join(unknown)}")
    direction = options.get("direction")
    if direction is not None and direction not in STROKE_LIGHTS:
        raise ValueError(
            f"direction must be null or one of {sorted(STROKE_LIGHTS)}, got {direction!r}")
    scene = options.get("scene")
    if scene is not None and scene not in LIGHT_SCENES:
        raise ValueError(f"scene must be null or one of {sorted(LIGHT_SCENES)}, got {scene!r}")
    return {"direction": direction,
            "strength": _ranged(options, "strength", LIGHTING_STRENGTH),
            "scene": scene}


def _choice(options: Mapping, key: str, values, default):
    value = options.get(key, default)
    if value not in values:
        raise ValueError(f"{key} must be one of {list(values)}, got {value!r}")
    return value


def _flag(options: Mapping, key: str, default: bool) -> bool:
    value = options.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false, got {value!r}")
    return value


def trail_arguments(options: Mapping, *, recipe: str | None = None) -> dict:
    """Validate a trail request's `options` and resolve every default: the
    template supplies points and front flags that `points` / `front`
    override, the colour defaults to the recipe's, and `seed` stays None
    when absent so the use case picks one."""
    if not isinstance(options, Mapping):
        raise ValueError(f"trail options must be an object, got {type(options).__name__}")
    unknown = sorted(set(options) - _KNOWN_TRAIL_OPTIONS)
    if unknown:
        raise ValueError(f"trail が受け付けない option です: {', '.join(unknown)}")
    name = options.get("template", trail_style.TRAIL_DEFAULT_TEMPLATE)
    chosen = trail_style.template(name) if isinstance(name, str) else None
    if chosen is None:
        raise ValueError(
            f"template must be one of {[t.name for t in trail_style.TRAIL_TEMPLATES]}, got {name!r}")
    low, high = trail_style.TRAIL_POINT_RANGE
    points = options.get("points", [list(p) for p in chosen.points])
    if (not isinstance(points, (list, tuple)) or len(points) != 4
            or any(not isinstance(p, (list, tuple)) or len(p) != 2
                   or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in p)
                   for p in points)):
        raise ValueError(f"points must be four [x, y] numbers, got {points!r}")
    if any(not (low <= v <= high) for p in points for v in p):
        raise ValueError(f"points values must be within {low:g}..{high:g}, got {points!r}")
    front = options.get("front", list(chosen.front))
    if (not isinstance(front, (list, tuple)) or len(front) != 4
            or any(not isinstance(f, bool) for f in front)):
        raise ValueError(f"front must be four booleans, got {front!r}")
    color = options.get("color")
    color = (_hex_colour(color, key="color") if color is not None
             else trail_style.default_color(deliver_outlines(recipe)[-1]["color"]))
    seed = options.get("seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)
                             or not 0 <= seed <= trail_style.TRAIL_SEED_MAX):
        raise ValueError(f"seed must be an integer 0..{trail_style.TRAIL_SEED_MAX}, got {seed!r}")
    return {
        "template": name,
        "points": [[float(x), float(y)] for x, y in points],
        "front": list(front),
        "path": _choice(options, "path", trail_style.TRAIL_PATHS, "curve"),
        "rule": _choice(options, "rule", trail_style.TRAIL_RULES, "both"),
        "width": _ranged(options, "width", trail_style.TRAIL_WIDTH),
        "color": color,
        "head": _choice(options, "head", trail_style.TRAIL_HEADS, "light"),
        "head_at_end": _flag(options, "head_at_end", True),
        "in_frame": _flag(options, "in_frame", True),
        "seed": seed,
    }


def sticker_arguments(options: Mapping) -> dict:
    """Validate a sticker request's `options` and map it to sticker()'s
    `placed`: which one, its centre (`position`, required), its height, tilt,
    bend and white border."""
    if not isinstance(options, Mapping):
        raise ValueError(
            f"sticker options must be an object, got {type(options).__name__}")
    unknown = sorted(set(options) - _KNOWN_STICKER_OPTIONS)
    if unknown:
        raise ValueError(f"sticker が受け付けない option です: {', '.join(unknown)}")
    position = _point(options, "position", None)
    if position is None:
        raise ValueError("position は必須です。貼る位置の中心を [x, y] で渡してください")
    return {"sticker": _choice(options, "sticker", tuple(sticker_style.STICKERS),
                               sticker_style.STICKER_DEFAULT),
            "position": list(position),
            "height": _ranged(options, "height", sticker_style.STICKER_HEIGHT),
            "angle": _ranged(options, "angle", sticker_style.STICKER_ANGLE),
            "curve": _ranged(options, "curve", sticker_style.STICKER_CURVE),
            "white_band": _flag(options, "white_band", True)}


def saturation_arguments(options: Mapping) -> dict:
    """Validate a saturation request's `options` and map it to saturation()
    kwargs: `strength` (absent for full compression) and `matte`."""
    if not isinstance(options, Mapping):
        raise ValueError(
            f"saturation options must be an object, got {type(options).__name__}")
    unknown = sorted(set(options) - _KNOWN_SATURATION_OPTIONS)
    if unknown:
        raise ValueError(f"saturation が受け付けない option です: {', '.join(unknown)}")
    return {"strength": _ranged(options, "strength", SATURATION_STRENGTH),
            **_matte_argument(options)}


