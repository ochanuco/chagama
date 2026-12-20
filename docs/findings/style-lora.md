# Yukari's style LoRA

Yukari draws with `yukari-style-v2.safetensors` at 0.7 and no artist tags
(`domain/yukari/prompt_style.py` `STYLE_LORA`). It is trained on her own
renders so that the style belongs to this repository, not to a mix of
other artists' tags. Akari keeps the artist tags; the LoRA has not been
judged on her. The renders behind each line carry a 【label】 in their
chimera semantic summary.

## Holds

- Training set: the user's pick of the oshiki + yoshikawa renders on
  SilvermoonMix from 2026-10 to 2026-12, minus every picture whose back hair
  is drawn black. The pick is the chimera tag `lora:train` (66 pictures);
  the rejects are `lora:exclude`. Captions are the request's positive
  prompt with weights stripped and the artist tags removed. `[Anima]`
- Settings that work (sd-scripts): base is the non-Turbo
  SilvermoonMix v2.3 in bf16, network dim 16 / alpha 2, lr 1e-4,
  resolution 1152 with bucket steps 32 so 896x1440 trains at its own size,
  2 repeats, 10 epochs. The result draws on the Turbo base. `[Anima]`
- Strength 0.7: from the front, 1.0 widens the face and reads younger
  (bust, Live2D-style straight-on); 0.7 and 0.5 both fix it, and 0.7 keeps
  the style on stand, anyo, pillow and the other shared poses. `[Anima]`
- Full-body stand draws shorter than with the artist tags. Most of that
  comes from removing the tags, not from the LoRA; `(tall female:1.2)` in
  `body_build` barely moves it. Accepted. `[Anima]`
- Black back hair on gao is the base model's habit with or without the
  LoRA. `[Anima]`

## Does not work

- Training on the Turbo base with alpha 8: the LoRA moves the style away
  from its own training pictures, more so at higher strength.
- `(black hair:1.3), (dark hair:1.2)` in the negative against black back
  hair: worse.
- A pixel distance between a render and its training picture as the
  verdict: it scored the working v2 further away than the broken v1.
