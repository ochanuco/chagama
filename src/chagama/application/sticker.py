"""Put a sticker on a drawing before it is cut out and outlined."""

from __future__ import annotations

import uuid

from ..infrastructure.comfyui.stage_graph import sticker_graph
from ..infrastructure.imaging.matting import own_alpha
from .cut_assets import ALPHA_ROLE, CUT_ROLE, CUTOUT_ROLE, DEPTH_ROLE
from .ingest import classify_sticker_outputs
from .picture_source import is_cut_redraw, is_delivered
from .stage import StageServices, _fetch, _finish, _load_state, _parameters, _record, _run

DELIVERED = ("ステッカーを貼れるのは納品前の絵だけです。"
             "元の絵か描き直した絵に貼ってから、納品し直してください")
TRANSPARENT = "背景が透明な元絵にはステッカーを貼れません"
CUT_MISSING = "この絵の切り抜きが見つからないので、描き直しからやり直してください"
# The sticker stays inside the figure, so the source's cut fits as it is.
CARRIED_CUT = {ALPHA_ROLE: "alpha.png", DEPTH_ROLE: "depth.png", CUT_ROLE: "cut.json"}


def sticker(generation_id: str, services: StageServices, *, placed: dict,
            key_prefix: str | None = None, request_id: str | None = None,
            context: dict | None = None) -> dict:
    """Put the `placed` sticker on the drawing `generation_id`. The result is
    a drawing again; a cut redraw's comes with the same cut, the sticker on
    its cutout too."""
    state_path, state = _load_state(services, "sticker", key_prefix)
    if state.get("status") == "completed" and state.get("result"):
        return state["result"]
    management = services.management
    if context is None:
        context = management.request("GET", f"/api/v1/generations/{generation_id}/context")
    if is_delivered(context["request"]):
        raise SystemExit(DELIVERED)
    source = _parameters(context)
    cut = is_cut_redraw(source)
    picked = management.fetch_generation_image(generation_id)
    if own_alpha(picked) is not None:
        raise SystemExit(TRANSPARENT)
    present = ({asset["role"] for asset in management.list_assets(generation_id)}
               if cut else set())
    if cut and not {CUTOUT_ROLE, ALPHA_ROLE} <= present:
        raise SystemExit(CUT_MISSING)

    prefix = f"stk-{generation_id}"
    token = uuid.uuid4().hex[:8]
    upload = services.comfyui.upload_image
    picture_image = upload(f"{prefix}-source-{token}.png", picked)
    cutout_image = (upload(f"{prefix}-cutout-{token}.png",
                           management.fetch_asset(generation_id, CUTOUT_ROLE))
                    if cut else None)
    graph = sticker_graph(picture_image, prefix, placed=placed, cutout_image=cutout_image)
    prompt_id = _run(services, prefix=prefix, graph=graph, state=state,
                     state_path=state_path)
    outputs = classify_sticker_outputs(services.comfyui.wait_for(prompt_id))
    fetched = _fetch(services, outputs, ("picture", *([CUTOUT_ROLE] if cut else [])), prefix)
    assets = {role: (name, management.fetch_asset(generation_id, role))
              for role, name in CARRIED_CUT.items() if role in present}
    if cut:
        assets[CUTOUT_ROLE] = fetched[CUTOUT_ROLE]
    result = _record(
        services, generation_id=generation_id, context=context, key_prefix=key_prefix,
        request_id=request_id, prompt_id=prompt_id, graph=graph,
        picture=fetched["picture"], layers=assets,
        raw_instruction=f"{generation_id} にステッカーを貼る",
        parameters={"kind": "sticker", "base_generation": generation_id, **placed,
                    **{key: source[key] for key in ("cut", "matte")
                       if cut and key in source}},
        references=[{"source_generation_id": generation_id, "purpose": "rebuild",
                     "aspect": "composition", "instruction": "この絵にステッカーを貼る"}],
        title="sticker")
    return _finish(services, state_path, state, result)
