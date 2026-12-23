"""Pure generation values shared by recipes and graph adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PromptPair:
    positive: str
    negative: str


@dataclass(frozen=True)
class HiresSpec:
    width: int
    height: int
    denoise: float
    negative: str
    positive: str | None = None


@dataclass(frozen=True)
class PoseControl:
    """The pose the picture follows, from a source frame whose width over
    height is `aspect`. A `skeleton` control has 133 COCO-WholeBody
    `(x, y, score)` in `points`, x and y as fractions of the frame; a
    `silhouette` or `lineart` control has the frame as a base64 black-on-white
    PNG in `picture`, a `depth` control as a white-near-on-black one; either
    is followed until `end` of the sampling (a fraction). A `free_head` or
    `free_chest` depth leaves the head or the chest, found from `points`, to
    the prompt; a `blur` depth is smoothed inside the figure by that fraction
    of its short side."""
    aspect: float
    strength: float
    control: str = "skeleton"
    points: tuple[tuple[float, float, float], ...] = ()
    picture: str | None = None
    end: float = 1.0
    free_head: bool = False
    free_chest: bool = False
    blur: float = 0.0


@dataclass(frozen=True)
class RenderSpec:
    model_path: str
    prompts: PromptPair
    width: int
    height: int
    seed: int
    steps: int
    cfg: float
    sampler_name: str
    scheduler: str
    denoise: float
    filename_prefix: str
    hires: HiresSpec | None = None
    loras: tuple[tuple[str, float], ...] = ()
    # LoRAs the model itself needs; a `render.loras` patch leaves them, a
    # `render.model` patch drops them.
    model_loras: tuple[tuple[str, float], ...] = ()
    # The VAE file the graph loads; a request swaps it with `render.vae`
    # (the RGBA VAE is how a generation carries its own alpha).
    vae_name: str = "qwen_image_vae.safetensors"
    # Leading steps sampled at `cfg`, the rest at CFG 1.0, same noise
    # schedule. None or 0 means a plain single KSampler.
    guided_steps: int | None = None
    # (name, text) breakdown of `prompts.positive`, in order -- joining the
    # texts reproduces it byte for byte. Empty when the recipe has no named
    # parts.
    positive_parts: tuple[tuple[str, str], ...] = ()
    # Legacy part name -> `positive_parts` names that composed it, for a
    # `prompt.positive.<part>` patch that still names a legacy part.
    part_groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    pose: PoseControl | None = None
