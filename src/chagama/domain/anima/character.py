"""Who is drawn: every character-specific value the Anima recipe assembles,
so one style serves any character that fills a `Character`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from .drawing import Drawing
from .expression import EyeQuality
from .legwear import OFF_LEGWEAR, REMOVING_LEGWEAR, LegwearState

SNEAKERS = "(sneakers:1.3), (white sneakers:1.2), "


@dataclass(frozen=True)
class Wardrobe:
    costumes: Mapping[str, str]
    # A costume's tags when the request's angle shows her back.
    behind: Mapping[str, str]
    behind_ban: Mapping[str, str]
    # Negative tags a costume adds, in this order, after the character's bans.
    garment_ban: Mapping[str, str]
    costume_ban: Mapping[str, str]
    # Costumes whose garments include a hood or cardigan skip `hood_ban`.
    hooded: frozenset[str]
    hood_ban: str
    # The `opaque` legwear: each costume's own tights.
    opaque: Mapping[str, str]
    # The `sheer` and `sheer-gloss` legwear: one block for every costume.
    sheer: str
    sheer_gloss: str
    sheer_tone_ban: str
    # A costume's own footwear, put in place of a pose's sneakers.
    shoes: Mapping[str, str] = field(default_factory=dict)
    # A costume's own hair: (identity text, replacement) pairs.
    hair: Mapping[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)

    def identity_text(self, costume: str, identity: str) -> str:
        for old, new in self.hair.get(costume, ()):
            identity = identity.replace(old, new)
        return identity

    def gesture_text(self, costume: str, gesture: str) -> str:
        shoes = self.shoes.get(costume)
        if shoes is None:
            return gesture
        return gesture.replace(SNEAKERS, shoes)

    def costume_text(self, costume: str, behind: bool) -> str:
        if behind:
            return self.behind.get(costume, self.costumes[costume])
        return self.costumes[costume]

    def legwear_block(self, costume: str, legwear: str) -> str:
        if legwear == "sheer-gloss":
            return self.sheer_gloss
        if legwear == "sheer":
            return self.sheer
        if legwear != "opaque":
            raise KeyError(legwear)
        return self.opaque[costume]

    def legwear_text(self, costume: str, legwear: str,
                     state: LegwearState) -> str:
        if state is LegwearState.OFF:
            return OFF_LEGWEAR
        text = self.legwear_block(costume, legwear)
        if state is LegwearState.REMOVING:
            return text + REMOVING_LEGWEAR
        return text

    def negative(self, costume: str, behind: bool) -> str:
        return ((self.hood_ban if costume not in self.hooded else "")
                + self.garment_ban.get(costume, "")
                + self.costume_ban.get(costume, "")
                + (self.behind_ban.get(costume, "") if behind else ""))


@dataclass(frozen=True)
class PoseLook:
    """A character's own blocks for one shared pose; None keeps the pose's."""
    costume: str | None = None
    body: str | None = None
    face: str | None = None
    identity: str | None = None
    # Appended to the pose's own negative.
    negative: str = ""


@dataclass(frozen=True)
class ExpressionLook:
    """A character's own eyes for one shared expression; None keeps the
    expression's."""
    eyes: str | None = None
    eye_base: str | None = None
    face_drop: frozenset[str] | None = None


@dataclass(frozen=True)
class Character:
    tag: str
    series: str
    # Nothing overrides it but a pose's own; the identity guard checks it.
    identity: str
    # Bare-tag form (no weight/parens) -- must match what `prompt_tags`
    # strips tags down to.
    identity_tag_names: frozenset[str]
    costume: str
    eye_shape: str
    # Leads the eye_quality component, per `Expression.eye_quality`.
    eye_quality: Mapping[EyeQuality, str]
    nails: str
    body: str
    face: str
    # The whole style block; a pose's own replaces it.
    style: str
    # The artist part, and the LoRAs every render loads before a pose's own.
    artist: str
    loras: tuple[tuple[str, float], ...]
    # By the request's `quality`; `DEFAULT_QUALITY` is always one of them.
    drawings: Mapping[str, Drawing]
    wardrobe: Wardrobe
    # Negative tags in the order `Recipe.negative` places them: `line_ban`
    # after the style's line ban, `eye_ban` and `palette_ban` after its tail,
    # `tail_ban` last of the fixed bans.
    line_ban: str
    eye_ban: str
    palette_ban: str
    tail_ban: str
    # The character alone, for a reference render: no pose, framing, angle
    # or expression of its own. Never listed as a look.
    persona_pose: str
    # Laid over the shared poses and expressions by name.
    pose_looks: Mapping[str, PoseLook]
    expression_looks: Mapping[str, ExpressionLook]
