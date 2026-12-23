"""Which model draws a picture, and how it is sampled."""

from __future__ import annotations

from dataclasses import dataclass

from .style import CFG, GUIDED_STEPS, MODEL, SAMPLER, SCHEDULER, STEPS


@dataclass(frozen=True)
class Drawing:
    model: str
    steps: int
    cfg: float
    # Leading steps at `cfg`, the rest at CFG 1; 0 keeps `cfg` on every step.
    guided_steps: int
    sampler: str
    scheduler: str
    # LoRAs that belong to the model, not to the picture's style.
    model_loras: tuple[tuple[str, float], ...] = ()


GEM_MODEL = "anima-gem-2.9b-v3.safetensors"

SILVERMOON = Drawing(MODEL, STEPS, CFG, GUIDED_STEPS, SAMPLER, SCHEDULER)
# At CFG 1 on every step the negative is off and the tights turn coarse; at
# full LoRA strength the look drifts from GEM_FULL.
GEM_TURBO = Drawing(GEM_MODEL, 12, 3.0, 6, "euler", "simple",
                    (("Anima-Gem-2.9B-Turbo-LoRA.safetensors", 0.6),))
GEM_FULL = Drawing(GEM_MODEL, 30, 4.5, 0, "euler", "sgm_uniform")

# A Gem draft's second pass: Gem's own evens out the hand-drawn line.
GEM_FINISH = Drawing(MODEL, STEPS, 1.0, 0, SAMPLER, SCHEDULER)

DEFAULT_QUALITY = "turbo"

# The name a `quality` is offered under on chimera.
QUALITY_LABELS = {"turbo": "Gem Turbo", "full": "Gem NonTurbo",
                  "silvermoon": "SilvermoonMix"}

# A `render.loras` patch naming one of these ties the request to its model.
MODEL_LORAS = tuple(name for name, _ in GEM_TURBO.model_loras)
