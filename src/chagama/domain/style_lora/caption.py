"""The style-LoRA training captions: a render's positive prompt without weights, artist tags or style tags."""

from __future__ import annotations

import re

# What the LoRA is meant to learn without being asked for, so the captions
# leave it out: the recipe's style block, quality words and the backdrop.
STYLE_TAG = re.compile(
    r"^(flat color|sketch|traditional media|masterpiece|best quality|score_\d.*|"
    r"anime coloring|simple background|white background)$", re.I)
WEIGHTED = re.compile(r"\((.+):[\d.]+\)")


def caption(prompt: str) -> str:
    tags: list[str] = []
    for raw in prompt.split(","):
        tag = raw.strip()
        match = WEIGHTED.fullmatch(tag)
        if match:
            tag = match.group(1).strip()
        tag = tag.strip("()").strip()
        if not tag or "@" in tag or STYLE_TAG.match(tag) or tag in tags:
            continue
        tags.append(tag)
    return ", ".join(tags)


def positive(record: dict) -> str:
    samplers = ((record.get("comfy_job") or {}).get("render_facts") or {}).get("samplers") or []
    for sampler in samplers:
        text = (sampler.get("prompt") or {}).get("positive")
        if text:
            return text
    return record["request"]["prompt"]
