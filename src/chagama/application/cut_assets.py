"""The cut of a picture Generation (alpha, depth) stored as its assets."""

from __future__ import annotations

import json
from collections.abc import Callable

from ..domain.yukari import delivery_style
from ..infrastructure.comfyui.refinement_graph import (
    DEPTH_CKPT,
    DEPTH_MAX_PIXELS,
    RMBG3,
)
from .ingest import asset_key, attach_asset

CUT_ROLE = "cut"
ALPHA_ROLE = "alpha"
DEPTH_ROLE = "depth"
CUTOUT_ROLE = "cutout"


def current_cut(matte: str = delivery_style.MATTE_DEFAULT) -> dict:
    """How this checkout makes the alpha and depth cut assets, with the
    alpha cut by `matte` (a key of `delivery_style.MATTE_MODELS`)."""
    return {
        "alpha": {
            "matte_model": delivery_style.MATTE_MODELS[matte],
            **({"matte_settings": dict(RMBG3), "matte_fit": "center_crop",
                "grey_gap": {"min_px": delivery_style.WHITE_GREY_GAP_MIN_PX,
                             "max_matte": delivery_style.WHITE_GREY_GAP_MAX_MATTE}}
               if matte == "rmbg3" else
               {"matte_margin_pct": delivery_style.MATTE_MARGIN_PCT}),
            "matting_model": delivery_style.MATTING_MODEL,
            "matting_revision": delivery_style.MATTING_REVISION,
            "trimap_px": delivery_style.MATTING_TRIMAP_PX,
            "tile_px": delivery_style.MATTING_TILE_PX,
            "tile_overlap_px": delivery_style.MATTING_TILE_OVERLAP_PX,
            "hole_key_share": delivery_style.MATTE_HOLE_MIN_KEY_SHARE,
            "enclosed_key_min_shade": delivery_style.ENCLOSED_KEY_MIN_SHADE,
            "translucent_min_key_share": delivery_style.TRANSLUCENT_MIN_KEY_SHARE,
            "translucent_min_area": delivery_style.TRANSLUCENT_MIN_AREA,
            "white_backdrop_min": delivery_style.WHITE_BACKDROP_MIN,
            "white_drawn": {
                "paper_deficit": delivery_style.WHITE_PAPER_DEFICIT,
                "paper_max_matte": delivery_style.WHITE_PAPER_MAX_MATTE,
                "paper_free_matte": delivery_style.WHITE_PAPER_FREE_MATTE,
                "faint_deficit": delivery_style.WHITE_FAINT_DEFICIT,
                "faint_chroma": delivery_style.WHITE_FAINT_CHROMA,
                "near_ink_px": delivery_style.WHITE_NEAR_INK_PX,
                "ramp_steps": delivery_style.WHITE_RAMP_STEPS,
                "ramp_rise": delivery_style.WHITE_RAMP_RISE,
                "far_px": delivery_style.WHITE_FAR_PX,
                "pocket_max_deficit": delivery_style.WHITE_POCKET_MAX_DEFICIT,
                "paper_seed": "edge",
            },
            "chroma_edge": {
                "band_px": delivery_style.CHROMA_BAND_PX,
                "noise": delivery_style.CHROMA_NOISE,
                "ref_min": delivery_style.CHROMA_REF_MIN,
                "dark_line": delivery_style.CHROMA_DARK_LINE,
                "ink_px": list(delivery_style.CHROMA_INK_PX),
                "line_side_px": list(delivery_style.CHROMA_LINE_SIDE_PX),
                "line_clean_shade": delivery_style.CHROMA_LINE_CLEAN_SHADE,
                "line_max_shade": delivery_style.CHROMA_LINE_MAX_SHADE,
                "line_min_length": delivery_style.CHROMA_LINE_MIN_LENGTH,
            },
        },
        "depth": {"ckpt": DEPTH_CKPT, "max_pixels": DEPTH_MAX_PIXELS,
                  "size": "native"},
    }


def stored_cut(services, generation_id: str) -> tuple[dict, set[str]]:
    roles = {asset["role"] for asset in
             services.management.list_assets(generation_id)}
    if CUT_ROLE not in roles:
        return {}, roles
    raw = services.management.fetch_asset(generation_id, CUT_ROLE)
    try:
        stored = json.loads(raw) if raw else {}
    except ValueError:
        stored = {}
    return (stored if isinstance(stored, dict) else {}), roles


def reusable(services, generation_id: str, role: str, stored: dict,
             roles: set[str], current: dict) -> bytes | None:
    if role not in roles or stored.get(role) != current[role]:
        return None
    return services.management.fetch_asset(generation_id, role)


def attach_cut(management, emit: Callable[[str], None], generation_id: str, *,
               key_prefix: str | None, fetched: dict, stored: dict,
               roles: set[str], current: dict, cut_roles: list[str]) -> None:
    """Attach the freshly cut `cut_roles` and the merged `cut` description."""
    for role in cut_roles:
        name, data = fetched[role]
        attach_asset(management, generation_id, role=role, name=name, data=data,
                     idempotency_key=asset_key(key_prefix, 0, role))
        emit(f"{name} -> {role} on {generation_id}")
    if cut_roles:
        merged = {role: entry for role, entry in
                  {**stored, **{role: current[role] for role in cut_roles}}.items()
                  if role in roles or role in cut_roles}
        attach_asset(management, generation_id, role=CUT_ROLE, name="cut.json",
                     data=json.dumps(merged, indent=2).encode(),
                     content_type="application/json",
                     idempotency_key=asset_key(key_prefix, 0, CUT_ROLE))
        emit(f"cut.json -> {CUT_ROLE} on {generation_id}")
