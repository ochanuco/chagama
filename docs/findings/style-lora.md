# Yukari's style LoRA

Yukari draws with `yukari-style-20261221.safetensors` at 0.4 beside
`(@oshiki hitoshi:0.7), (@yoshikawa hideaki:0.3)`, without `flat color`
(`domain/yukari/prompt_style.py` `STYLE_LORA`, `ARTIST_TAG`). It is trained
on her own renders. Akari keeps her own artist tags; the LoRA has not been
judged on her. The renders behind each line carry a 【label】 in their
chimera semantic summary.

## Holds

- Training set: the user's pick of the oshiki + yoshikawa renders on
  SilvermoonMix from 2026-10 to 2026-12, minus every picture whose back hair
  is drawn black. The pick is the chimera tag `lora:train`; the version
  in use continues v2 (66 pictures) on 102 for 4 epochs, and the
  rejects are `lora:exclude`. Captions are the request's positive
  prompt with weights stripped and the artist, style, quality and backdrop
  tags removed, so the LoRA carries those without being asked. `[Anima]`
- Settings that work (sd-scripts): base is the non-Turbo
  SilvermoonMix v2.3 in bf16, network dim 16 / alpha 2, lr 1e-4,
  resolution 1152 with bucket steps 32 so 896x1440 trains at its own size,
  2 repeats, 10 epochs. The result draws on the Turbo base and on
  Anima-Gem 2.9B v3. `[Anima]`
- Strength 0.4 without `flat color`: a stronger LoRA, or the tag, evens and
  thickens the outline, flattens the fill, takes hair highlights and loose
  strands away and darkens the tights. From 1.0 the face also widens and
  reads younger from the front. Judged on bust, anyo
  and a lying persona draft, one seed each. `[Anima]`
- On Gem 0.8 paints the back hair black; 0.4 does not. `[Anima]`
- `yoshikawa` at 0.3 holds back the black back hair `oshiki` at 0.7 draws
  alone. `oshiki` 1.3 + `yoshikawa` 0.7 gives more highlights on bust and
  brings the black back. `[Anima]`
- `redraw` brings back line weight and cloth shadow at any strength; after it
  the weak tags are hard to tell from no tags at 0.4. `[Anima]`
- Full-body stand draws shorter than with the artist tags. Most of that
  comes from removing the tags, not from the LoRA; `(tall female:1.2)` in
  `body_build` barely moves it. Accepted. `[Anima]`
- Black back hair on gao is the base model's habit with or without the
  LoRA. `[Anima]`

## Training a new version

A version is a `train` request. Go on chimera's GUI queues it from the
current `lora:train` pick; the worker on the box runs it
(`application/train.py`) and needs no hand work.

1. Once per box: `scripts/style_lora/setup.ps1` puts sd-scripts at its
   pinned commit in a venv at `D:\lora-train` (`lora_train_root` in
   `worker.json` moves it). The box's `hf-token` must carry write access
   to `ochanuco/yukari-style`: the worker reads the same token to fetch a
   parent version and to upload the new one.
2. The worker checks the tokens, the venv, the base model files and the
   parent version before it touches the GPU, then writes the dataset
   (`dataset.py` makes the same set by hand) and frees ComfyUI. An
   `incremental` version continues from its parent's file, found in
   ComfyUI's `loras` by sha256 or downloaded from the parent's commit;
   `scratch` starts from nothing.
3. sd-scripts trains for the request's epochs; settings live in
   `infrastructure/style_lora/sd_scripts.py` and in the version record.
   Everything of a try is in `D:\lora-train\runs\<name>\attempt-<n>\`,
   which is never deleted.
4. The weights and `<name>.json` (the version record) go in one commit to
   branch `nightly` of `ochanuco/yukari-style`, and the weights into
   ComfyUI's `loras`. The worker then queues six comparison renders
   (anyo, bust and stand at the recipe's strength, the new file and the current
   `STYLE_LORA`), and reports their requests with the commit and sha256.
5. A deploy during training kills the trainer, so the request fails and the
   run directory stays.
6. A version that wins on chimera is committed from its run directory to
   `main` of `ochanuco/yukari-style` and tagged with its name; that
   commit's revision and sha256 go into `manifests/worker-models.toml`,
   and the file into `STYLE_LORA`, in one PR. Earlier versions stay in
   the manifest for renders derived from them.

## Does not work

- `gomennasai` at 0.3 on top of the two tags: no visible change in style.
- Training on the Turbo base with alpha 8: the LoRA moves the style away
  from its own training pictures, more so at higher strength.
- `(black hair:1.3), (dark hair:1.2)` in the negative against black back
  hair: worse.
- A pixel distance between a render and its training picture as the
  verdict: it scored the working v2 further away than the broken v1.
