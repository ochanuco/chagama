# Queueing

> Yuzuki Yukari belongs to her original creators and rights holders — see
> [Derivative work](../README.md#derivative-work) in the README.

Every render is a row on chimera's `requests` queue, posted through the MCP
(`derive_request`, `redraw_generation`, `deliver_generation`,
`dof_generation`, `lens_generation`, `photo_generation`, `stage_generation`,
`lighting_generation`, `trail_generation`,
`create_request`) or `POST /api/v1/requests`.
`chagama work` on the GPU box claims a row, runs it, and ingests the
result back into chimera. Nothing else submits to ComfyUI.

## Where the details are

This page only covers rules that cannot be read from one place in the code.
Options, defaults and ranges live here:

| Question | Source |
|---|---|
| The wire contract (claim, heartbeat, done/failed) | chimera `docs/worker-protocol.md` |
| Every option of a kind, its default and range | `uv run chagama <generate\|work\|redraw\|deliver\|saturation\|stage\|lighting\|dof\|lens\|photo> --help`, `application/request_options.py` (`trail_arguments` for `trail`) |
| Poses, costumes, parts, patch targets, dials, redraw, deliver, saturation, stage, trail, lighting, dof, lens and photo defaults | `list_catalog` / `get_catalog_pose` on the MCP, or `uv run chagama catalog` |
| Patch targets, their ops and the catalog `patches` grammar chimera validates | `domain/generation/patches.py`, `docs/architecture.md` |
| What a request would render, without rendering | `uv run chagama generate --request r.json --dry-run` |

## Kinds

| Kind | Payload | Does |
|---|---|---|
| `generate` | a request.json body | render the recipe with its parameters and patches |
| `redraw` | `{generation_id, options}` | one pixel-changing `method` (`hires`) on a picture Generation; uploads one white-background picture |
| `deliver` | `{generation_id, options}` | cut and decorate a picture Generation: backdrop, outline bands; never redraws |
| `saturation` | `{generation_id, options}` | on a drawing: cut the figure out with no outline and compress its saturation, for a later `deliver` to outline; on a delivery: compress its figure and outline layers and recompose the picture |
| `stage` | `{generation_id, options}` | set a delivery's figure and outline layers on a backdrop pattern, in a frame or in a photo, unblurred |
| `trail` | `{generation_id, options}` | draw a shooting-star trail across a staged picture, behind the figure on some stretches and over it on others ([trail.md](trail.md)) |
| `lighting` | `{generation_id, options}` | light a staged picture's figure and outline by its backdrop: exposure, colour cast, optional side shading |
| `dof` | `{generation_id, options}` | depth-of-field blur over a delivered or staged picture's layers |
| `lens` | `{generation_id, options}` | fisheye / inverse fisheye over a delivered picture, or a spherize bulge / pinch of a disc in it |
| `photo` | `{generation_id, options}` | stand a delivery's figure in a photo like an acrylic stand and blur the scene by depth |
| `reference` | `{recipe}`, the picture uploaded on chimera | read the picture into tags: the proposed tags and every candidate; draws nothing |
| `reference_render` | `{reference_request_id, pose, seed?, applied, pose_follow?}` | queue one `generate` that draws the tags picked from a done `reference` on `yukari_persona`, the layers with no pose (`pose` is always `yukari_persona`); `pose_follow` is `off` (the tags only), `loose` (the default: the skeleton) or `firm` (the depth, smoothed of hems and folds, with the head and the chest left to the tags; the skeleton for a reference read before depth was kept); when the reference crops the head, either follow grows the frame past it so the head is drawn whole and drops `head out of frame` and `close-up`; no GPU |

A `finalize`, `repair` or `masked_redraw` row is refused. They stack as
separate requests in the workbench's order: `redraw` (white background),
`saturation` (on the drawing), `deliver` (transparent; with no `saturation`
before it, it compresses the figure itself), `stage`, `trail`, `lighting`, `dof`,
then `lens`. A cut `redraw` (`cut: true`, with `cutout` and `alpha`) and a
`saturation` of a drawing stand in for a transparent delivery with no
outlines. `photo` is the older one-step stage-and-blur.

## Rules the code spreads across files

### Worker

- A row's `recipe_ref` must equal the worker's ref (release.json, else git branch), or the row fails.
- Idempotency keys come from the request id (`request:{id}`, `…:job:{i}`, `…:gen:{j}`, `…:asset:{role}`), so a re-claimed row resumes
  its own records. A ComfyUI prompt id the server forgot is resubmitted.
- The WorkerHub websocket claims rows as they are posted and relays
  progress. Polling at `--interval` always runs underneath it.
- The worker publishes its catalog at startup (best-effort). The catalog
  describes the worker's checkout, not your branch.

### Redraw options

- `options` is required and names a `method`; any key the method does not
  take is an error. One request changes the picture once and uploads one
  picture Generation (white background, no delivery) that refines the source,
  saved under `rdw-<generation id>`. Its `parameters` are `kind: "redraw"`,
  `method`, `base_generation` and the resolved options; `seed` is the sampler seed.
- `hires` takes `hires` (the long side in px of the area a 1024x1640 canvas
  has) and `denoise` (0 < d <= 1, default 0.45). It re-samples the stored
  graph of the Anima generate output, so a `repair`, `masked_redraw` or
  `redraw` output and a stitched base are refused.
- A source is refused when it is a delivered picture (the same set deliver refuses)
  or a LayerDiffuse picture. The graph is read from the original generate
  output by following `base_generation` (at most 10 hops).
- `cut` (default false) is taken too: the result is also cut as deliver
  cuts it, its `alpha`, `depth` and `cut` assets attached to it for deliver
  to reuse, with an RGBA `cutout` (figure colour under the alpha).

### Deliver options

- The source must be a picture (not a delivered or LayerDiffuse one), of any
  recipe or model. A `saturation` of a drawing is delivered from the drawing
  and its cut at the saturation's `strength`, not the option's (never `keep_scene`).
- The options are `keep_scene`, `transparent`, `backdrop`, `stroke_light`,
  `outlines`, `light`, `see_through` and `saturation`; any other key is an
  error. An absent `stroke_light`, `backdrop` or `saturation` takes the
  recipe's `deliver.defaults`, as the WebUI sends. `light` only shades the
  stroke and tints the backdrop. `backdrop: null` without `transparent` is
  transparent; `transparent: false` keeps the white background.
- `outlines` lists the bands around the figure, innermost first, each
  `{"color": "#rrggbb", "width": w}` with `w` a percent of the longest side,
  0 < w <= 5, at most 6 bands. The outermost may add `"side": "away"`: it then
  lies only away from the `stroke_light` direction, reaching `w` past the band
  inside it, and is not drawn without a direction (`deliver.outlines.dark_band`
  in the catalog is the dark purple one). Absent or `null` takes
  `deliver.outlines.default` from the catalog; `[]` delivers without bands
  and without a drop shadow. Each band starts at the previous band's outer
  edge; the innermost also runs under the figure's soft edge.
- `saturation` 0..1 (default 1) compresses the cut figure on the `REPIN_*`
  curve before the bands are drawn, so the bands keep the `outlines` colours
  exactly; it is recorded when above 0, and a `keep_scene` delivery is never compressed.
- `stroke_light` is a light direction (`n` .. `nw`) or `even` (a uniform outermost
  band, the same as `null`); it shades and extrudes the outermost band only. Only a
  direction throws the drop shadow, straight away from the light, in the outermost
  band's shape. `light.scene` (`sunset` or `moon`) tints and brightens the backdrop
  toward the light and casts the sticker shadow in the scene's colour, both from
  `light.from`; an absent `stroke_light` follows `from`, `even` keeps its band and
  still gets the scene's shadow, and a different direction is an error. Transparent
  and `keep_scene` deliveries take the lit figure without the backdrop tint.
- `stroke_shadow` (`deep`, `offset`, `hatch`, `halftone`, `hatch_fade`; needs a
  `stroke_light` direction) adds the shadow all the bands throw away from the
  light, translucent black, into `layer-outline`: solid, detached by a gap,
  hatched, dotted, or breaking into shrinking dots. Its throw is measured from
  the outermost band drawn all around. A stage of such a delivery adds no
  shadow of its own unless `shadow_from` is given.
- Dial words (`"keep"`, `"on"`, …) are accepted wherever a number is. The
  row's result carries `resolved_options` with what actually ran.
- The cut is stored on the source Generation: `alpha` (ViTMatte alpha),
  `depth` (built by `dof`) and a json `cut` asset recording
  the matte model, matting model and revision, trimap and tile sizes, and
  the depth checkpoint and size rule (inferred at the picture's own size;
  only a picture over 2048x2560 pixels is shrunk to fit, aspect kept, never
  upscaled). A later deliver loads an asset when
  its `cut` entry equals the worker's current values, and cuts again (and
  replaces the asset) when it differs or the asset is missing. The
  foreground colour is estimated again each time.
- The delivered Generation refines the source and carries its layers as
  PNG assets at the delivered size: `layer-figure` (RGBA, the
  figure with the matte as alpha), `layer-outline` (RGBA, bands and drop
  shadow) and `layer-backdrop` (RGB; the kept scene for `keep_scene`, absent
  for a transparent delivery). Backdrop, outline, figure composited in that
  order give the delivered picture. No `mask` asset is attached.
- An absent `light` takes the `scene` and `from` of the nearest `light`
  redraw in the source's lineage (the source, then `base_generation` or what
  it refines, at most 10 hops). The inherited light is recorded in the
  request's `parameters`, and an absent `stroke_light` follows its `from`;
  an explicit `stroke_light` direction that differs is an error.

### Stage options

- The source must be a deliver or saturation output with `layer-figure` and
  `layer-outline`, or a cut redraw (no inherited shadow; an explicit
  `shadow_from` is drawn); anything else is refused.
- With `photo`, the card is placed at `place` / `height` exactly as the
  photo kind places it, at the photo's canvas, unblurred. Without it, the
  layers stay at their canvas on `backdrop` (pattern or `#RRGGBB`, default
  the deliver default) with the drop shadow thrown away from `shadow_from`
  (null: none; absent: the transparent delivery's own light, else the
  scene's), merged into the outline layer. `light` (`{scene, from}`; absent:
  the nearest light redraw in the lineage; null: none) tints the backdrop
  and casts the shadow in the scene's colour, as deliver does. The two sets
  of keys do not mix. `frame` sets the pattern in a square panel instead
  ([yukari/delivery_style.md](yukari/delivery_style.md#stage-frame)).
- The output (`-set`) is a delivered picture with canvas-sized layers
  (figure, outline, backdrop), recording `kind: "stage"` and its options.

### Saturation options

- On a drawing: the deliver graph, transparent with `outlines: []`, at `strength`
  0..1 (default 1) on the drawing's `alpha` cut, the figure its `deliver` outlines.
  Records `kind: "saturation"`, `base_generation` and `strength`.
- On a deliver output not yet compressed: each layer through its own alpha,
  outline colour included. Any other delivered picture is refused.

### Lighting options

- The source must be a stage or trail output, a delivery or its saturation, or
  a cut redraw; a lighting output is refused. With no backdrop layer there is no
  ambient: only `direction` / `scene` shade (one required), staying transparent.
- The ambient is the backdrop in a ring around the card (6% of the longest
  side). Figure and outline take `(ambient luminance / 0.35) ** (0.4 ×
  strength)` (within 0.35..1.15, linear) and half its colour cast at
  strength 1. A `direction` first shades the figure with the scene's
  underpaint, its lit side tinted by the backdrop's brightest light.
  `strength` 0..1 (default 0.7). A `scene` (sunset / moon) shades and tints
  the figure the same way (`direction` default nw) and tints a
  pattern backdrop; a photo backdrop is never changed.
- The output (`-lit`) carries the relit layers (and backdrop) and records
  `kind: "lighting"`, `direction` and `strength`.

### Dof options

- The source must be a delivered picture carrying its layer assets: a
  delivery, a saturation, stage, trail or lighting output, or a cut redraw. A dof output, a picture
  that was not delivered and a delivery without layers (delivered before
  layers existed: deliver it again) are refused.
- `focus` (`[x, y]`, fractions of the picture) is required. `f_number`
  1.4..22 (default 2.8), `scope` `{"figure", "outline", "backdrop"}` booleans
  (absent keys on; all off is an error) and `viewfinder` `off | on | both`
  follow the catalog's top-level `dof` section.
- Depth is the `depth` asset of the delivery's source (`base_generation`),
  reused under the `cut` rule, or built in the graph and attached to it. For a
  cut redraw, or a picture built on one, it is the cut redraw's own `depth`.
  The figure takes its own depth, the outline the nearest figure depth, the
  backdrop the far plane; only the layers in `scope` are blurred, the rest
  are composited sharp. A transparent delivery stays transparent.
- A picture whose lineage (through `saturation`, `lighting` and `stage`) set it in a
  photo is blurred as the photo kind blurs: the photo's depth, the card's
  `place` and `height` from the stage, and the options `stand_at`,
  `nearer`, `tilt`, `bokeh` and `focal_length` with the photo kind's
  defaults and meanings; `scope` does not apply. Those options are refused
  elsewhere; a pattern stage (or a delivery) takes its source depth as above.
- The output Generation (`-dof`; `both` adds `-viewfinder`) refines the
  delivery, is itself a delivered picture, and records `kind: "dof"`,
  `base_generation` and the resolved options (the photo options in place of
  `scope` for a photo-set picture).

### Lens options

- The source must be a delivered picture: a delivery, a cut redraw, a dof picture without
  the viewfinder overlay, or a lens picture. A picture that was not
  delivered and a viewfinder picture (`viewfinder: on`, or the second output
  of `both`) are refused. A dof on a lens picture is refused too: its depth
  and layers would no longer line up, so blur first and bend after.
- `center` (`[x, y]`, fractions of the picture, default `[0.5, 0.5]`) and
  `strength` (-1..1, default 0.7; 0 is an error) follow the catalog's
  top-level `lens` section. A positive strength remaps the picture, taken as
  rectilinear, to an equidistant fisheye whose half angle at the farthest
  corner is `strength` × 75°: the centre swells and the rim is squeezed. A
  negative strength is the exact inverse, zoomed in just enough that no
  sample falls outside the picture. Put the centre on the feet to push the legs forward.
- `shape` `fisheye` (default) bends the whole frame as above. `shape`
  `sphere` is a spherize filter: only the disc of `radius` (0.05..1 of the
  shorter side, default 0.3; refused with `fisheye`) around `center` is
  wrapped over a hemisphere seen head-on, so a positive strength bulges it
  like a ball and a negative one pinches it; `|strength|` blends that with
  no bend, and everything outside the disc keeps its pixels.
- The output Generation (`-lens`) refines its source, is itself a delivered
  picture, and records `kind: "lens"`, `base_generation` and the resolved
  options (`radius` only for a sphere).

### Photo options

- The source must be a deliver or saturation output, or a cut redraw, carrying
  `layer-figure` and `layer-outline` (its backdrop is replaced by the photo);
  anything else, a dof or lens output and a delivery without layers are refused.
  `photo` names the Generation whose image is the scene: any Generation, usually a
  photo uploaded on chimera's GUI (an `import` whose `parameters.kind` is `photo`).
- The figure over its outline bands is one flat card, like an acrylic stand.
  `place` (`[x, y]` of the photo, default `[0.5, 0.95]`; y may go to 1.5,
  below the frame, to crop the feet and show the card larger) is where the
  middle of its bottom edge goes; `height` (0.05..1.5 of the photo height, default
  0.7) its size. The output is the photo's size.
- The photo's depth is the `depth` asset of the photo Generation, reused
  under the `cut` rule, or built in the graph and attached to it. The card
  takes one depth: the photo's at `stand_at` (`[x, y]`; null, the default,
  is the card's own base), pulled toward the camera by `nearer` (0..1 of the
  normalised scene depth, default 0).
- `tilt` (-1..1, default 0) leans the card: its top is that much farther
  than its base (negative: nearer), its depth changing row by row, so a
  focus on the face lets the body blur below it.
- `bokeh` (0..1, default 0) lifts the photo's out-of-focus highlights above
  white before the blur, so street lamps open into bright discs instead of
  smearing into the dark; in-focus pixels are left as they were.
- `focus` is `"subject"` (the card; its middle when tilted, default) or `[x, y]` of
  the picture (a point on the card is the card's depth there); `f_number` follows
  the dof's range; `focal_length` names the full-frame lens (catalog `photo.focal_length`, default `85mm`). The card stands for a 1.5 m figure: the
  aperture (focal / f-number) at its pixels per mm is the disc of an infinitely far
  point, and a point blurs by |depth − focus| / focus of that (depth read as
  disparity, far end = infinity; focus floored at 0.1, disc capped at 8% of the long
  side). The photo is blurred in 24 depth slices laid far to near and the card row
  by row by the same disc; the card is composited over the photo.
- The output Generation (`-staged`) refines the delivery, is itself a
  delivered picture (a lens may follow), and records `kind: "photo"`,
  `base_generation`, `photo` and the resolved options.

### Stored repair and masked_redraw outputs

- No worker claims `repair` or `masked_redraw` any more. Generations they
  made earlier stay valid sources for `redraw` and `deliver`.
- Redrawing or delivering one reads recipe, prompts, seed and loaders from
  `parameters.base_generation`. The repaired pixels are what gets redrawn.

### Generate requests

- `generation.parameters` is a closed set. Annotations go in
  `semantic.attributes`, and diffs go in `generation.patches`.
  `semantic.summary` is required.
- Patches apply in order after the recipe compiles, and each needs a
  `reason`. A `replace`/`remove` whose `old` is absent fails; it never
  silently skips.
- `prompt.positive.<part>` edits one component. A legacy group name
  resolves to the single member containing `old`.
- Patches are exclusive with `generation.graph` and with a full
  `prompt`/`negative_prompt`. `generation.graph` is the escape hatch for a
  graph the recipe cannot build. In graph mode, `parameters` only records
  what the graph really contains.
- After all edits, every identity tag of the unpatched prompt must still be
  in the positive, compared bare. Otherwise the request fails, unless
  `generation.identity_override` gives a reason, which is recorded on the
  generation.
- `experiment.overrides.patches` (from a chimera ExperimentRun) uses the
  same vocabulary and is exclusive with `generation.patches`.

### Reference requests

- `reference` fetches the picture, `/free`s ComfyUI, runs the tagger then d1
  in a subprocess and deletes the picture; a 404 re-queues while attempts remain.
- `reference_render` rechecks each `(part, tag)` against the source's
  `candidates` and posts a `generate` (`system`, key `reference_render:{id}`).
- The render draws on `yukari_persona` (`Recipe.persona`, not among the catalog's poses):
  the character with no pose, framing, angle, expression or legwear of its own.
- The analysis runs in the reference env (`docs/release.md`) with the
  `reference/` models of `worker-models.toml`; without them only reference rows fail.
