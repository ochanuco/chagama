"""The LoRAs a `render.loras` patch is offered on chimera."""

from __future__ import annotations

# File name -> what it does. Only the files `manifests/worker-models.toml`
# puts on the box for a patch to name; the model's own LoRAs and the pose
# adapter are loaded by the graph.
PATCH_LORAS = {
    "yukari-style-20261221.safetensors":
        "Yukari's drawn style, trained on her own renders",
    "yukari-style-v2.safetensors":
        "the version of Yukari's drawn style before yukari-style-20261221",
    "anima_rgba_lora.safetensors":
        "real transparency; needs render.vae set to anima_rgba_vae.safetensors "
        "and a transparent background in the prompt",
}
