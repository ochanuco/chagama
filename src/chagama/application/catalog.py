"""The recipe catalog: every pose, costume and patch target this checkout
serves, published to chimera under the worker's branch.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from typing import Protocol

from ..domain.generation.fingerprint import prompt_fingerprint
from ..domain.generation.patches import (
    LORA_STRENGTH_RANGE,
    LORAS_TARGETS,
    NUMBER_CONSTRAINTS,
    NUMBER_TARGETS,
    PART_TARGET_PREFIX,
    PATCH_KEYS,
    POSE_TARGETS,
    STRING_TARGETS,
    TEXT_OP_KEYS,
    TEXT_TARGETS,
)
from ..domain.anima.angles import ANGLE_LABELS, ANGLES
from ..domain.anima.components import PART_GROUPS, Framing
from ..domain.anima.drawing import MODEL_LORAS, QUALITY_LABELS
from ..domain.anima.framing import FRAMING, FRAMING_LABELS
from ..domain.anima.legwear import LEGWEAR_STATES, LEGWEARS
from ..domain.anima.loras import PATCH_LORAS
from ..domain.anima.style import HEIGHT, WIDTH
from ..domain.recipes import DEFAULT_RECIPE, RECIPES, RecipeEntry, deliver_outlines
from ..domain.yukari import backdrop_style, sticker_style, trail_style
from ..domain.yukari.delivery_style import (
    BACKDROP,
    DELIVER_DEFAULTS,
    DOF_F_NUMBER,
    DOF_SCOPE,
    DOF_VIEWFINDER,
    FRAME_COORD_RANGE,
    FRAME_EXPAND,
    FRAME_LINE,
    FRAME_LINE_PATTERNS,
    FRAME_MARGIN_PCT,
    FRAME_PAPER,
    FRAME_POINTS_MAX,
    FRAME_RIM,
    FRAME_SIDE_CHOICES,
    FRAME_SIDE_DEFAULTS,
    FRAME_STROKE_MODES,
    FRAME_STROKE_POINTS_MAX,
    FRAME_STROKE_WIDTH_MAX_PCT,
    FRAME_STROKES_MAX,
    LENS_CENTER_DEFAULT,
    LENS_RADIUS,
    LENS_SHAPE,
    LENS_STRENGTH,
    LIGHTING_STRENGTH,
    PHOTO_BOKEH,
    PHOTO_FOCAL_LENGTH,
    PHOTO_HEIGHT,
    PHOTO_NEARER,
    PHOTO_PLACE_DEFAULT,
    PHOTO_PLACE_MAX_Y,
    PHOTO_TILT,
    LIGHT_SCENES,
    OUTLINE_WIDTH_MAX_PCT,
    OUTLINES_MAX,
    MATTE_MODELS,
    OUTLINE_COLOURS,
    OUTLINE_STYLES,
    SHADOW_LENGTHS,
    MAGENTA_COSTUMES,
    MAGENTA_STRENGTH,
    SATURATION_STRENGTH,
    STROKE_CHOICES,
    STROKE_LIGHTS,
    BackdropPalette,
    WHITE_BAND,
)
from ..infrastructure.imaging import backdrops as backdrop_patterns
from ..infrastructure.imaging.backdrops import previews as backdrop_previews
from ..infrastructure.imaging.backdrops import thumbnail as backdrop_thumbnail
from ..infrastructure.imaging.stickers import art_png
from ..infrastructure.imaging.depth_blur import sharp_reach_per_f
from .generate import KNOWN_PARAMETERS, RECIPE_REJECTED_PARAMETERS
from .redraw import HIRES_DENOISE

SCHEMA_VERSION = 3
_SEED, _PREFIX = 0, "catalog"


class Management(Protocol):
    def put_catalog(self, recipe_ref: str, catalog: dict) -> dict: ...


def _parameters(recipe: str) -> dict:
    rejected = RECIPE_REJECTED_PARAMETERS.get(recipe, frozenset())
    return {
        "allowed": sorted(KNOWN_PARAMETERS - rejected),
        "rejected": sorted(rejected),
    }


def _base_pose(entry: RecipeEntry) -> dict:
    persona = entry.recipe.character.persona_pose
    spec = entry.recipe.render_spec(persona, _SEED, _PREFIX)
    return {
        "name": persona,
        "canvas": [spec.width, spec.height],
        "positive": spec.prompts.positive,
        "negative": spec.prompts.negative,
        "parts": [{"name": part_name, "text": text}
                  for part_name, text in spec.positive_parts],
    }


def _recipe(recipe_name: str, entry: RecipeEntry) -> dict:
    recipe = entry.recipe
    render_spec = recipe.render_spec
    first_pose = sorted(recipe.poses)[0]
    poses = []
    model = None
    for name in sorted(recipe.poses):
        pose = recipe.poses[name]
        spec = render_spec(name, _SEED, _PREFIX)
        model = spec.model_path
        poses.append({
            "name": name,
            "costume": pose.costume,
            "face": None,
            "expression": pose.expression,
            "legwear": pose.legwear_kind if pose.legwear else None,
            "legwear_state": pose.legwear_state.value if pose.legwear else None,
            "label": entry.pose_labels[name],
            "framing": pose.framing.value,
            "canvas": [spec.width, spec.height],
            "positive": spec.prompts.positive,
            "negative": spec.prompts.negative,
            "fingerprint": prompt_fingerprint(recipe_name, name,
                                              spec.prompts.positive,
                                              spec.prompts.negative),
            "parts":[{"name": part_name, "text": text}
                     for part_name, text in spec.positive_parts],
        })
    return {
        "name": recipe_name,
        "model": model,
        "parameters": _parameters(recipe_name),
        "qualities": list(recipe.character.drawings),
        "quality_labels": {} if "quality" in entry.rejected_parameters else {
            name: QUALITY_LABELS[name] for name in recipe.character.drawings},
        "model_loras": list(MODEL_LORAS),
        "costumes": sorted(recipe.character.wardrobe.costumes),
        "legwear": list(LEGWEARS),
        "legwear_state": list(LEGWEAR_STATES),
        "angles": list(ANGLES),
        "framings": [framing.value for framing in Framing],
        "canvas": [WIDTH, HEIGHT],
        "framing_canvases": {framing.value: list(FRAMING[framing].canvas)
                             for framing in Framing if FRAMING[framing].canvas},
        "angle_labels": ANGLE_LABELS,
        "framing_labels": {framing.value: FRAMING_LABELS[framing]
                           for framing in Framing},
        "expressions": sorted(recipe.expressions),
        "poses": poses,
        "base_pose": _base_pose(entry),
        "parts": [name for name, _ in
                 render_spec(first_pose, _SEED, _PREFIX).positive_parts],
        "part_groups": {name: list(members)
                        for name, members in PART_GROUPS.items()},
        "identity_tags": sorted(recipe.identity_tags(first_pose)),
        "dials": entry.dials,
        "deliver": {
            "defaults": {key: value for key, value in DELIVER_DEFAULTS.items()
                         if key != "outlines"},
            "outlines": {"default": deliver_outlines(recipe_name),
                         "max_count": OUTLINES_MAX,
                         "max_width": OUTLINE_WIDTH_MAX_PCT},
            "outline_colors": [colour._asdict() for colour in OUTLINE_COLOURS],
            "outline_style": list(OUTLINE_STYLES),
            "shadow_length": list(SHADOW_LENGTHS),
            "matte": list(MATTE_MODELS),
            "white_band": dict(WHITE_BAND),
            "stroke_light": list(STROKE_CHOICES),
            "saturation": {**SATURATION_STRENGTH,
                           "help": "the figure's saturation compressed on repin's curve "
                                   "before the outlines are drawn; the outlines keep "
                                   "their colours. 0 for none"},
            "magenta": {**MAGENTA_STRENGTH,
                        "costumes": sorted(costume for recipe, costume
                                           in MAGENTA_COSTUMES
                                           if recipe == recipe_name),
                        "help": "saturated light pink in the figure pulled to "
                                "purple; omitted, 1 for a picture drawn in one "
                                "of `costumes`, else 0"},
            "backdrop_color": BACKDROP,
            "backdrop_sets": [
                {"name": group.name, "label": group.label,
                 "lines": [line._asdict() for line in group.lines],
                 "papers": list(group.papers)}
                for group in entry.backdrop_sets],
            "backdrops": _backdrops_block(entry.backdrop_palette, previews=True),
        },
        "stage": {
            "frame": {"line": dict(entry.frame_line), "rim": dict(entry.frame_rim)},
        },
        "trail": {"color": trail_style.default_color(entry.outlines[-1]["color"])},
        "redraw": {
            "defaults": {
                "hires": {"hires_denoise": HIRES_DENOISE},
            },
        },
    }


def _loras_target() -> dict:
    defaults = {name: [list(lora) for lora in entry.recipe.character.loras]
                for name, entry in RECIPES.items()}
    return {
        "op": "set",
        "value": "[[file name, strength], ...], at least one pair",
        "example": defaults[DEFAULT_RECIPE],
        "strength": dict(zip(("min", "max"), LORA_STRENGTH_RANGE)),
        "defaults": defaults,
        "available": [{"name": name, "help": text}
                      for name, text in PATCH_LORAS.items()],
        "help": "replaces the recipe's whole list, so repeat its defaults to keep "
                "them; strength 0 leaves a LoRA out. The model's own LoRA (the "
                "Turbo LoRA) stays and is not listed here. available is what the "
                "worker's manifest installs: any other .safetensors in the GPU "
                "box's loras folder, such as a newly trained one, can be named too",
    }


def _patches_block() -> dict:
    return {
        "keys": list(PATCH_KEYS),
        "text": {
            "targets": list(TEXT_TARGETS),
            "part_target": PART_TARGET_PREFIX + "<part>",
            "ops": {op: list(keys) for op, keys in TEXT_OP_KEYS.items()},
        },
        "number": {
            target: {"op": "set", "constraints": NUMBER_CONSTRAINTS[target]}
            for target in NUMBER_TARGETS
        },
        "string": {
            target: {"op": "set", "values": None}
            for target in STRING_TARGETS
        },
        "loras": {target: _loras_target() for target in LORAS_TARGETS},
        "pose": {target: {"op": "set"} for target in POSE_TARGETS},
        "overrides": {
            "identity_override": (
                "non-empty reason string; required when patches or a prompt "
                "override remove identity_tags"),
        },
    }


def _trail_block() -> dict:
    return {
        "templates": [
            {"name": t.name, "label": t.label, "points": [list(p) for p in t.points],
             "front": list(t.front)}
            for t in trail_style.TRAIL_TEMPLATES
        ],
        "default_template": trail_style.TRAIL_DEFAULT_TEMPLATE,
        "paths": list(trail_style.TRAIL_PATHS),
        "rules": list(trail_style.TRAIL_RULES),
        "heads": list(trail_style.TRAIL_HEADS),
        "width": dict(trail_style.TRAIL_WIDTH),
        "point_range": list(trail_style.TRAIL_POINT_RANGE),
    }


def _backdrop_label(name: str) -> str:
    base = name.removesuffix(trail_style.NIGHT_SUFFIX)
    if backdrop_patterns.is_night(name):
        return backdrop_style.LABELS[base] + trail_style.NIGHT_LABEL_SUFFIX
    return backdrop_style.LABELS[name]


def _data_uri(kind: str, data: bytes) -> str:
    return f"data:image/{kind};base64," + base64.b64encode(data).decode("ascii")


def _backdrops_block(palette: BackdropPalette, *, previews: bool = False) -> list[dict]:
    return [
        {
            "name": name,
            "label": _backdrop_label(name),
            "night": backdrop_patterns.is_night(name),
            "set": backdrop_style.set_of(name.removesuffix(trail_style.NIGHT_SUFFIX)),
            "paper": backdrop_patterns.paper(name, palette),
            "thumbnail": _data_uri("png", backdrop_thumbnail(name, palette)),
            **({"previews": {shape: _data_uri("webp", data)
                             for shape, data in backdrop_previews(name, palette)}}
               if previews and not backdrop_patterns.is_night(name) else {}),
        }
        for name in backdrop_patterns.names()
    ]


def _dof_block() -> dict:
    return {
        "f_number": DOF_F_NUMBER,
        "scope": DOF_SCOPE,
        "viewfinder": DOF_VIEWFINDER,
        "focus": "fractions [x, y] of the delivered picture",
        "guide_radius_per_f": round(sharp_reach_per_f(), 4),
        "photo": {"stand_at": {"default": None}, "nearer": PHOTO_NEARER,
                  "tilt": PHOTO_TILT, "bokeh": PHOTO_BOKEH,
                  "focal_length": PHOTO_FOCAL_LENGTH,
                  "help": "only for a picture set in a photo by stage: the card's "
                          "depth and lean, the photo's bokeh and the lens, as the photo "
                          "block describes; scope does not apply there"},
    }


def _lens_block() -> dict:
    return {
        "strength": LENS_STRENGTH,
        "shape": LENS_SHAPE,
        "radius": {**LENS_RADIUS,
                   "help": "sphere only: the bent disc's radius as a share of "
                           "the shorter side"},
        "center": {"default": list(LENS_CENTER_DEFAULT),
                   "help": "fractions [x, y] of the picture; the fisheye swells "
                           "what sits here, the inverse shrinks it"},
    }


def _photo_block() -> dict:
    return {
        "place": {"default": list(PHOTO_PLACE_DEFAULT), "max_y": PHOTO_PLACE_MAX_Y,
                  "help": "fractions [x, y] of the photo where the middle of the "
                          "card's bottom edge (the stand's base) goes; y above 1 "
                          "puts the base below the frame, cropping the feet"},
        "height": {**PHOTO_HEIGHT, "help": "the card's height as a share of the photo's"},
        "stand_at": {"default": None,
                     "help": "a photo point [x, y] whose depth the card stands at, "
                             "e.g. a signboard to share its focus; null stands it at "
                             "its own base"},
        "nearer": {**PHOTO_NEARER, "help": "how far to pull the card toward the "
                                           "camera, in normalised scene depth"},
        "tilt": {**PHOTO_TILT, "help": "how much farther the card's top is than "
                                       "its base (negative: nearer); with a focus on "
                                       "the face the body blurs below it"},
        "focus": {"default": "subject",
                  "help": '"subject" focuses on the card (its middle when tilted); '
                          "[x, y] on that point of the picture"},
        "f_number": DOF_F_NUMBER,
        "focal_length": {**PHOTO_FOCAL_LENGTH,
                         "help": "the full-frame lens the composite is shot through; "
                                 "the card stands for a 1.5 m figure, so a closer-up "
                                 "card or a longer lens blurs the scene more"},
        "bokeh": {**PHOTO_BOKEH, "help": "how strongly the photo's out-of-focus "
                                         "highlights (street lamps) open into bright "
                                         "discs; 0 leaves them as they blur"},
    }


def _stage_block() -> dict:
    return {
        "photo": {"help": "a photo Generation's id: the delivery's figure and outline "
                          "are set in it, unblurred, at place and height"},
        "place": {"default": list(PHOTO_PLACE_DEFAULT), "max_y": PHOTO_PLACE_MAX_Y},
        "height": PHOTO_HEIGHT,
        "backdrop": {"default": DELIVER_DEFAULTS["backdrop"],
                     "help": "without a photo: a backdrops pattern name or #RRGGBB"},
        "shadow_from": {"values": sorted(STROKE_LIGHTS),
                        "help": "without a photo: the light the drop shadow is "
                                "thrown away from; null for none, absent for the "
                                "delivery's own light"},
        "light": {"values": sorted(LIGHT_SCENES),
                  "help": "without a photo: {scene, from} tints the backdrop as a "
                          "delivery in that scene does; null for none, absent for the "
                          "nearest light redraw in the lineage"},
        "frame": {
            "sides": dict(FRAME_SIDE_DEFAULTS),
            "side_values": list(FRAME_SIDE_CHOICES),
            "line": dict(FRAME_LINE),
            "rim": dict(FRAME_RIM),
            "line_width_max": OUTLINE_WIDTH_MAX_PCT,
            "line_patterns": list(FRAME_LINE_PATTERNS),
            "paper": FRAME_PAPER,
            "margin": FRAME_MARGIN_PCT,
            "expand": FRAME_EXPAND,
            "range": list(FRAME_COORD_RANGE),
            "stroke_modes": list(FRAME_STROKE_MODES),
            "stroke_width_max": FRAME_STROKE_WIDTH_MAX_PCT,
            "limits": {"strokes": FRAME_STROKES_MAX,
                       "points_per_stroke": FRAME_STROKE_POINTS_MAX,
                       "points": FRAME_POINTS_MAX},
            "help": "without a photo: set the delivery in a square panel the backdrop "
                    "fills. box and canvas are [x0, y0, x1, y1] shares of the "
                    "delivery's canvas; the rim edges both sides of the line; a cut "
                    "side clips the figure at the border's inner edge, an out side "
                    "lets it over the border, a behind side keeps it on both sides "
                    "of the border with the border over it; canvas sides left null "
                    "are resolved, past the delivery's canvas only where expand "
                    "(one boolean or one per side) allows; strokes erase or "
                    "restore the figure in order. Widths are percent of the "
                    "delivery's longest side",
        },
    }


def _lighting_block() -> dict:
    return {
        "direction": {"values": sorted(STROKE_LIGHTS), "default": None,
                      "help": "also shade the figure from this side; null for "
                              "exposure and colour only"},
        "strength": LIGHTING_STRENGTH,
        "scene": {"values": sorted(LIGHT_SCENES), "default": None,
                  "help": "light the figure as this scene (default direction nw) and "
                          "tint a pattern backdrop to it; a photo stays as it is"},
    }


def _sticker_block() -> dict:
    return {
        "stickers": [{"name": name, "label": entry.label,
                      "image": _data_uri("png", art_png(name, white_band=False)),
                      "image_white_band": _data_uri("png", art_png(name, white_band=True))}
                     for name, entry in sticker_style.STICKERS.items()],
        "default": sticker_style.STICKER_DEFAULT,
        "margin": sticker_style.STICKER_MARGIN,
        "height": sticker_style.STICKER_HEIGHT,
        "angle": sticker_style.STICKER_ANGLE,
        "curve": {**sticker_style.STICKER_CURVE,
                  "bend": sticker_style.STICKER_CURVE_MAX,
                  "tilt": sticker_style.STICKER_TILT},
        "white_band": {"default": True},
        "help": "put on a drawing before its saturation and deliver: position is the "
                "centre as fractions [x, y] and is required, height a share of the "
                "picture's, angle clockwise degrees, curve the bend of an upright "
                "cylinder seen from above (negative: from below)",
    }


def build_catalog(git: dict) -> dict:
    """The catalog document for this worker checkout. Pure -- no I/O."""
    return {
        "schema_version": SCHEMA_VERSION,
        "git_commit": git.get("commit"),
        "git_branch": git.get("branch"),
        "git_dirty": bool(git.get("dirty")),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "recipes": [_recipe(name, entry) for name, entry in RECIPES.items()],
        "patches": _patches_block(),
        "dof": _dof_block(),
        "lens": _lens_block(),
        "photo": _photo_block(),
        "stage": _stage_block(),
        "lighting": _lighting_block(),
        "trail": _trail_block(),
        "saturation": {"strength": SATURATION_STRENGTH,
                       "help": "compresses a delivery's figure and outline layers, "
                               "outline colours included; refused for a deliver that "
                               "already compressed its figure (saturation > 0)"},
        "sticker": _sticker_block(),
        "backdrops": _backdrops_block(RECIPES[DEFAULT_RECIPE].backdrop_palette),
    }


def publish_catalog(client: Management, git: dict, catalog: dict | None = None) -> dict:
    """PUT the catalog document to chimera, upserting on the worker's branch."""
    document = catalog if catalog is not None else build_catalog(git)
    return client.put_catalog(git.get("branch"), document)
