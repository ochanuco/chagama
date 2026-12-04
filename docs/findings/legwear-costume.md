# Legwear and costume

Tags and `a<n> §` pointers: see [`docs/README.md`](../README.md).

## Current decisions

- One garment on the leg. The official design draws one; two layers (tights
  under knee-highs / thighhighs) are retired after long failure. `[all]` (a2 §Two garments on one leg)
- Canonical legwear is the black-purple `sheer` block, one block for every
  pose and costume (`SHEER_LEGWEAR` in `yukari/costumes.py`); axes opaque /
  sheer-gloss / sheer (PR #230, #239). `[Anima]`
- `thin translucent legwear` draws vertical stripes on the leg and no negative
  removes them; the sheer-gloss block uses `skin visible through legwear`
  instead (PR #253). In the `sheer` block the line is drawn by
  `thin translucent legwear` together with `subtle sheen on legwear`:
  dropping only the first left the streak, dropping both removed it on every
  seed tried, prompt-only and under depth control alike; without the sheen
  word the tights read slightly more matte. `[Anima]`
- Gloss: `shiny pantyhose` 1.3 is the ceiling, and an IL redraw evens the
  gloss out. `[Anima]` On IL, unwanted gloss was held down by four shiny
  words in the negative; removing body-mass tags did nothing. `[IL]`
  On Anima, the streak highlights on sheer tights are drawn by the block's
  own see-through pair (`see-through black tights`, `skin clearly visible
  through pantyhose`), and no negative ban removes them; the `sheer` block
  drops that pair and carries matte words instead, which removes the
  streaks while keeping the colour and the sheerness — a soft sheen on the
  knee stays. Full suppression takes an opaque block and costs the
  sheerness and the purple (the tights read near-black). `[Anima]`
- Costume is the official one by default; garment colours move by the black
  ban in the negative, and delivery repins them back to black. `[Anima]`
- Her wrist ring is on her right arm only (`standard`). The model draws a
  ring on both sleeve cuffs by itself; naming the one she wears
  (`single bracelet`, `bracelet on right wrist`) draws a bangle on both
  wrists, and `wrist ring` draws finger rings. Name the bare left side
  instead (`plain left sleeve cuff`, `bare left wrist`) and ban
  `bracelets` / `symmetrical` / `ring`; the remaining ring lands on her
  right wrist. `[Anima]`

## Holds

- Sheerness cannot be added afterwards: masked refine at 0.55–0.95 stayed
  opaque; img2img cannot recolour a garment (black → white reached L 39 of
  145). Ask for it at generation, or paint numerically then redraw low. `[all]` (a1 §Where a colour change belongs; a5 §根本原因)
- Colour inside a hue family (white → cream) ignores weight and belongs after
  the sampler; across categories (white → black, opaque → sheer) it lands in
  the prompt. `[all]` (a1 §Where a colour change belongs)
- Translucent tags leak colour with a fixed direction: `skin visible through
  pantyhose` pink, `sheer legwear` green. A strong colour anchor stops it.
  `[IL]` (a5 §膝枕: 透けタグの色漏れ地図)
- Unspecified garment colour randomises across seeds; presence is stable.
  Pin colours with a tag. `[all]` (a5 §roomwear costume 初回)
- Symmetry answers only to the negative guard (`mismatched legwear`, `single thighhigh`); asking for matching legwear made it worse. `[all]` (a1 §Mashing two renders)
- A layer boundary is read as a garment edge: a hem above a second colour
  reads as bike shorts whatever the colours. `[all]` (a2 §「タイツになってないな…スパッツだ…」)
- Coverage answers to the noun, not the weight: swap the garment word. `[IL]` (a1 §Garment length)
- A garment-recruiting tag (`oversized shirt`) pulls a button-front
  shirt-dress; remove it and ban `buttons` / placket too. `[all]` (a5 §2026-08-29 `cackle`)
- Swapping a garment onto a pose is two edits: the positive block and the
  pose's opposing negative ban. `[all]` (a5 §2026-08-28 新ポーズ `recover`)
- Gate costume behaviour on set membership (`costume in SHOD`), never on
  equality with the one costume that existed then. `[all]` (a4 §`fitness`)
- A guard may exist for a costume reason, not a pose reason; ask why before
  releasing it. `[all]` (a4 §`fitness`)
- A full-body pose with feet in frame needs a footwear tag or the legs end in
  stumps. `[IL]` (a3 §The legs were never)
- A structure tag (straps, halter) applied globally brought intruders; keep it
  as a per-pose splice. `[IL]` (a3 §The ears were already off)
- A splice goes silently no-op when the shared default rises to its value; the
  costume contract checks declared exceptions exist. `[all]` (a3 §The ears were already off)
- A costume change silently breaks per-pose splices of every pose not
  re-rendered right after. `[all]` (a5 §`stand` が銀紙ノイズ)

## Levers away from the default (SilvermoonMix)

- Brown in sheer legwear: negative `brown legwear` / `brown pantyhose` /
  `tan` / `beige legwear`; keep the `gradient` / `soft shading` bans or the
  sheer turns brown-to-black. `[Anima]`
- Official knee-highs: `(light purple thighhighs:1.4), (ribbed legwear:1.35),
  (purple trim on thighhighs:1.1), (zettai ryouiki:1.3)` with `pantyhose` /
  `tights` / `bare legs` banned. Removing every legwear word gives bare legs.
  Over the default tights: `(thighhighs over pantyhose:1.4)` + the same words,
  without the bans. `[Anima]`
- Pantyhose, not thigh-highs: `(pantyhose:1.4)` + negative `thighhighs` /
  `knee highs` / `zettai ryouiki` / `bare thighs`. Worn polka dots need
  `large polka dots` near 1.5. `[Anima]`
- Oversized hoodie means silhouette, not material: `(oversized
  cardigan:1.6), (sleeves past wrists:1.1), (cardigan too big for her:1.3),
  (long cardigan reaching mid-thigh:1.3), (dropped shoulders:1.3), (wide
  sleeves:1.25)` + negative `fur trim` / `fur` / `fleece`. `oversized` alone
  changes nothing; the shoulders and sleeves do. `[Anima]`
- Pullover roomwear: replace the costume part, `(no shoes:1.2)` for the
  sneakers, drop the `hood` ban, ban `zipper` / `open jacket` / `hood up` /
  `shoes`. `[Anima]`
- `sleeves past fingers` weakens as soon as expression words are added. `[Anima]`

## Does not work

- Directional gradient legwear (purple thigh → black ankle): 11 arms, the
  model puts the dark end where contrast is needed. Gradient words also turn
  brown on Anima. `[all]` (a3 §The gradient direction is ABANDONED)
- Naming a second colour to place it: it appears, but not where asked. `[IL]` (a3 §Naming the colour)
- `muted color` / `limited palette` to calm legwear: desaturates the backdrop
  too. `[IL]` (a5 §膝枕深掘り)
- Post-hoc painting of tights colour or sheerness: rejected as degradation. `[all]`
- Pale-purple pantyhose: reads as bare white skin. `[Anima]`
- The standard dress hem: length words and frill removal leave it as drawn. `[Anima]`
- Underwear shown through a sheer top: `bra` turns into a bikini, a tube top
  reverts to the purple dress. Use a one-piece sheer garment. `[Anima]`
- Empty discarded tights (`no humans`): the legs stay inside. `[Anima]`
- Removing the pink accent the model adds to Yukari's costumes from the
  prompt: bans, colour-named parts and dropped tags (ornament, headphones,
  hair ornament, red pupils) all left one pink cord. Delivery's `magenta`
  eases it to purple, per costume (`MAGENTA_COSTUMES`). `[Anima]`
- `asymmetrical sleeves` to single out the wrist ring: the word is read as
  two different sleeves and surfaces the arm cover she wears under the
  parka — a whole sleeve turns light, or an extra light sleeve hangs
  beside the arm. The bare-left-side words above hold the ring on their
  own, across poses, with no surfacing. `[Anima]`
- Headphones on Yukari without her hair ornament: the ornament comes back on
  the ear cup whatever the prompt says (`no hair ornament`, its ban, a gold
  ornament named). Drop the headphones; `NO_HAIR_ORNAMENT` then holds. `[Anima]`
