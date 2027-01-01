"""Yukari's delivery policy: what happens to a render after the model.

The prompt cannot hold these values (the backdrop is not prompt-stable, the
purple marker is a post-process), so the delivery tools apply them instead
and every tool reads its default from here -- one source for what a
delivered picture wears. `delivery_check.py` fingerprints this file, so a
change here changes every future delivery.

Calibration measurements behind each number are in
docs/yukari/delivery_style.md.
"""

from typing import NamedTuple

# The backdrop every delivered picture is repainted to.
BACKDROP = "#ffffff"

# The bands framing the figure, innermost first: each a colour and a width
# as a share of the longest side. They are drawn after the figure's
# saturation is compressed and keep their colours exactly; the purple
# marker is outermost.
OUTLINES = ({"color": "#ffffff", "width": 0.8},
            {"color": "#815f82", "width": 1.04})
OUTLINES_MAX = 6
OUTLINE_WIDTH_MAX_PCT = 5
# The band a cut redraw's cutout wears on request (`white_band`): paper and
# drawn white share a colour, so the edge can read ragged without it.
WHITE_BAND = {"color": "#ffffff", "width": 0.3}

# Douglas-Peucker epsilon for the band outlines' outer edge, as a percent of
# the longest side, for a hand-cut angular look instead of the smooth
# distance-field ramp. 0 reproduces the smooth ramp exactly; band_alphas
# branches on this.
STROKE_CUT_EPS_PCT = 0.5

# `extruded` frames a figure with a light direction this way: white the same
# all round, the outer colour pushed away from the light, inked where it
# meets the white and the shadow, and a shadow fading along its throw.
# `stitch` is `extruded` with a dashed seam in the outer colour on the white.
# `double` is the white, then the outer colour, white and a thin outer line,
# the same all round with no shadow. `flat` draws the `outlines` rows as given.
OUTLINE_STYLES = ("extruded", "stitch", "double", "flat")
EXTRUDED_STYLES = ("extruded", "stitch")
# Widths in percent of the longest side; `white_width` widens the first
# row's white uniformly all round; `near` / `far`, the outer band
# facing / away from the light, and `shadow_reach`, the default of
# SHADOW_LENGTHS, in outer widths. `edge`,
# `crease` and `shadow` are the colours for OUTLINES[-1]; another outer colour
# scales them per channel. `shadow` is BACKDROP_PALETTE.deep_stroke, so the
# shadow takes the backdrop's hue.
EXTRUDED_OUTLINE = {
    "white_width": 0.24, "outer_width": 2.29, "near": 0.3, "far": 1.0,
    "line_width": 0.15, "corner_turn": 30.0,
    "edge": "#715172", "crease": "#513754",
    "shadow_reach": 1.0, "shadow_darken": 0.4, "shadow": "#885b80",
}
# In percent of the longest side: the seam's distance inside the white's outer
# edge, its dashes' spacing, length and thickness, and the shortest loop sewn.
STITCH_LINE = {"inset": 0.42, "pitch": 1.25, "dash": 0.55, "width": 0.26,
               "loop_min": 15.0}
# Percent of the longest side, outward from the first row's white.
DOUBLE_OUTLINE = {"inner": 0.8, "gap": 0.55, "outer": 0.4}

# The shadow lengths a deliver can name (`shadow_length`), in outer widths.
SHADOW_LENGTHS = (1.0, 1.5, 2.0, 3.0)


class OutlineColour(NamedTuple):
    """A ready-made colour for the outer band; any other `#rrggbb` works too."""
    name: str
    label: str
    color: str


OUTLINE_COLOURS = (
    OutlineColour("purple", "紫", "#815f82"),
    OutlineColour("orange", "橙", "#f48e00"),
    OutlineColour("pink", "桃", "#e0789f"),
    OutlineColour("magenta", "赤紫", "#a8406f"),
    OutlineColour("navy", "紺", "#454f86"),
    OutlineColour("sky", "水色", "#5fa9cc"),
    OutlineColour("green", "緑", "#5f9b7c"),
    OutlineColour("ink", "墨", "#4a4450"),
)

# Drop shadow throw, in outermost band widths, straight away from the light
# -- the same direction that band is extruded.
STICKER_SHADOW_OFFSET = 1.6
# How much the shadow darkens the backdrop under it, 0..1.
STICKER_SHADOW_DARKEN = 0.28
# Sigma of the distance-field blur each band's edge ramps from, in 2x
# supersample pixels -- fixed, not a share of band width: the staircase
# being rounded off is always one source pixel high regardless of band
# width, so scaling this with band width would over- or under-blur it.
STROKE_EDGE_SMOOTH = 1.0
# Unit vectors toward the light, image coordinates (x right, y down).
_R = 2 ** -0.5
STROKE_LIGHTS = {
    "n": (0.0, -1.0), "ne": (_R, -_R), "e": (1.0, 0.0), "se": (_R, _R),
    "s": (0.0, 1.0), "sw": (-_R, _R), "w": (-1.0, 0.0), "nw": (-_R, -_R),
}
# The `stroke_light` value without a light: a uniform outermost band (null
# is accepted as "even").
STROKE_EVEN = "even"
STROKE_CHOICES = (STROKE_EVEN, *STROKE_LIGHTS)


class BackdropPalette(NamedTuple):
    """The colours every backdrop pattern paints with. `base` is the ground
    (its light tint is derived via STRIPES_CONTRAST); `accent` the
    ear/sticker/ornament motifs; `deep_stroke` pulls `base` darker for the
    pencil/paper-cut motifs. The hand-drawn patterns put `base` and `accent`
    on the pale `ground`, or the `cream_` three; `paper` and `cream_paper` go
    around a framed pattern whose ground is pale."""
    base: str
    accent: str
    deep_stroke: str
    ground: str = "#f7f2fb"
    paper: str = "#e9dff5"
    cream_ground: str = "#fbf5e6"
    cream_base: str = "#c9b3e0"
    cream_accent: str = "#f3dca6"
    cream_paper: str = "#f3e6c2"


# Yukari's: the hair's lavender, a pink accent, and `deep` toward the
# stroke's purple before saturation; the backdrop is never saturated.
BACKDROP_PALETTE = BackdropPalette(
    base="#d9c6ee", accent="#f4c9dc", deep_stroke="#885b80")
BACKDROP_DEEP_LAVENDER_SHARE = 0.82
BACKDROP_DEEP_STROKE_SHARE = 0.18

# `stripes` backdrop: diagonal bands in the palette's base with a white
# radial burst. Lengths are shares of the longest side.
STRIPES_PITCH = 0.12
STRIPES_CONTRAST = 0.45
STRIPES_BURST_RAYS = 16
STRIPES_BURST = 0.6
STRIPES_BURST_CENTER = (0.5, 0.55)
STRIPES_BURST_REACH = 0.75

# `waveform`: VOICEROID-style voice-meter bars, loud behind the figure and
# quiet at the edges. Lengths are shares of the longest side.
WAVEFORM_ROW_HEIGHT = 0.13
WAVEFORM_PITCH = 0.018
WAVEFORM_BAR = 0.009
WAVEFORM_CENTER_SPREAD = 0.35
WAVEFORM_AMP_MIN = 0.008
WAVEFORM_AMP_GAIN = 0.052
WAVEFORM_EDGE_SOFT = 0.0015

# `ears`: rabbit-hood ears on a staggered lattice, pink inner ear, alternating
# lean. Lengths are shares of the longest side.
EARS_CELL = 0.13
EARS_LEAN = 0.18
EARS_TILT = 0.1
EARS_OFFSET_X = 0.011
EARS_OFFSET_Y = 0.004
EARS_OUTER_RX = 0.0085
EARS_OUTER_RY = 0.04
EARS_INNER_RX = 0.0042
EARS_INNER_RY = 0.028
EARS_INNER_OFFSET_Y = 0.006
EARS_INNER_ALPHA = 0.55
EARS_EDGE_SOFT = 0.0015

# `phases`: rows of moon phases waxing and waning across the canvas, every
# disc outlined.
PHASES_CELL_X = 0.105
PHASES_CELL_Y = 0.125
PHASES_RADIUS = 0.03
PHASES_RING_WIDTH = 0.0016
PHASES_RING_ALPHA = 0.45
PHASES_EDGE_SOFT = 0.0015

# `hatching`: two diagonal pencil layers, noised for a hand-drawn wobble and
# broken into dashed patches rather than solid lines.
HATCHING_LAYERS = (
    {"direction": (1, -1), "colour": "lavender", "alpha": 0.9, "threshold": 0.42},
    {"direction": (1, 1), "colour": "deep", "alpha": 0.55, "threshold": 0.6},
)
HATCHING_PITCH = 0.011
HATCHING_LINE_HALF_WIDTH = 0.0024
HATCHING_LINE_EDGE_SOFT = 0.0012
HATCHING_WOBBLE_CELLS = 40
HATCHING_WOBBLE_SEED = 10
HATCHING_WOBBLE_AMPLITUDE = 0.006
HATCHING_DASH_FREQ = 90
HATCHING_DASH_STROKE_FREQ = 2.7
HATCHING_DASH_BIAS = 0.55
HATCHING_DASH_EDGE_SOFT = 0.3
HATCHING_PATCH_CELLS = 6
HATCHING_PATCH_SEED = 20
HATCHING_PATCH_EDGE_SOFT = 0.04

# `torn`: hand-cut paper layers behind the figure, white paper edges like the
# delivery's own rim.
TORN_CENTER = (0.5, 0.55)
TORN_SEED = 7
TORN_LAYERS = (
    (1.05, "lavender"), (0.8, "light"), (0.6, "lavender"),
    (0.42, "light"), (0.26, "lavender"),
)
TORN_VERTICES = 13
TORN_JITTER = 0.16
TORN_PAPER_LIP = 0.008
TORN_EDGE_SOFT = 0.002

# `stickers`: scattered crescents, sparkles and hood ears, seeded and sparse.
STICKERS_SEED = 3
STICKERS_CELL = 0.1
STICKERS_JITTER = 0.03
STICKERS_SCALE_RANGE = (0.8, 1.2)
STICKERS_ANGLE_RANGE = (-0.6, 0.6)
STICKERS_PINK_CHANCE = 0.15
STICKERS_MOTIF_RADIUS_SHARE = 0.05
STICKERS_EDGE_SOFT = 0.0015
STICKERS_MOON_RADIUS = 0.022
STICKERS_MOON_BITE_SHARE = 0.9
STICKERS_MOON_BITE_OFFSET = (0.45, 0.2)
STICKERS_SPARKLE_RADIUS = 0.026
STICKERS_SPARKLE_SCALE = 0.08
STICKERS_SPARKLE_EDGE_SOFT = 0.0012
STICKERS_EAR_TILT = 0.1
STICKERS_EAR_OFFSET = 0.009
STICKERS_EAR_RX = 0.007
STICKERS_EAR_RY = 0.032

# `ornament`: Yukari's hair ornament, a ringed disc with a small satellite, as
# a lattice motif.
ORNAMENT_CELL = 0.15
ORNAMENT_RIM_RADIUS = 0.026
ORNAMENT_RIM_ALPHA = 0.9
ORNAMENT_RING_RADIUS = 0.018
ORNAMENT_CENTER_RADIUS = 0.012
ORNAMENT_HUB_ALPHA = 0.8
ORNAMENT_SATELLITE_OFFSET = (0.024, -0.022)
ORNAMENT_SATELLITE_HUB_RADIUS = 0.006
ORNAMENT_EDGE_SOFT = 0.0015

# `dots`: white polka dots on lavender, alternating row offset. Lengths are
# shares of the longest side.
DOTS_CELL = 0.11
DOTS_RADIUS_SHARE = 0.28  # share of DOTS_CELL
DOTS_EDGE_SOFT = 0.004

# `gingham`: two translucent lavender bands, darker where they cross.
GINGHAM_CELL = 0.10
GINGHAM_BAND_SHARE = 0.25  # share of GINGHAM_CELL
GINGHAM_BAND_ALPHA = 0.6
GINGHAM_EDGE_SOFT = 0.004

# `moons`: small white crescents on a staggered lattice, the stripes burst
# behind at reduced strength.
MOONS_CELL = 0.12
MOONS_RADIUS = 0.028
MOONS_HOLE_RADIUS = 0.026
MOONS_HOLE_OFFSET = (0.012, 0.006)
MOONS_BURST = 0.35

# `halftone`: white dots growing toward the lower-left, a faint white
# crescent behind. `HALFTONE_GRADIENT_SPAN` sets how far the growth runs
# before clamping.
HALFTONE_CELL = 0.045
HALFTONE_GRADIENT_SPAN = 1.3
HALFTONE_RADIUS_MIN = 0.08     # share of HALFTONE_CELL
HALFTONE_RADIUS_GROWTH = 0.34  # share of HALFTONE_CELL, added by the gradient
HALFTONE_EDGE_SOFT = 0.0015
HALFTONE_DOT_ALPHA = 0.75
HALFTONE_CRESCENT_CENTER = (0.62, 0.3)
HALFTONE_CRESCENT_RADIUS = 0.34
HALFTONE_CRESCENT_HOLE_OFFSET = (0.12, 0.06)
HALFTONE_CRESCENT_HOLE_RADIUS = 0.32
HALFTONE_CRESCENT_ALPHA = 0.55

# `sunburst`: wide alternating wedges, its own centre (matches the stripes
# burst by eye, not by dependency) and wedge count.
SUNBURST_CENTER = (0.5, 0.55)
SUNBURST_WEDGES = 12
SUNBURST_EDGE_SOFT = 0.01

# `chevron`: horizontal zigzag bands.
CHEVRON_PERIOD = 0.14
CHEVRON_AMPLITUDE = 0.035
CHEVRON_PITCH = 0.1
CHEVRON_EDGE_SOFT = 0.01

# `checker`: diagonal checkerboard, the stripes burst behind at reduced
# strength.
CHECKER_CELL = 0.09
CHECKER_BURST = 0.35

# The catalog thumbnail every backdrop publishes alongside its label.
BACKDROP_THUMBNAIL_WIDTH = 120
BACKDROP_THUMBNAIL_HEIGHT = 192
# (width, height) of the larger pictures a picker lays under a figure; it
# takes the shape nearest the box and scales it over the box.
BACKDROP_PREVIEWS = {"portrait": (400, 640), "square": (640, 640), "landscape": (640, 400)}

# Japanese labels for the chimera WebUI's backdrop picker, keyed by
# `backdrops.PATTERNS` name.
BACKDROP_LABELS = {
    "stripes": "斜めストライプ",
    "waveform": "音声波形",
    "ears": "うさ耳",
    "phases": "月の満ち欠け",
    "hatching": "鉛筆ハッチング",
    "torn": "切り紙",
    "stickers": "ステッカー",
    "ornament": "髪飾り",
    "dots": "水玉",
    "gingham": "ギンガムチェック",
    "moons": "三日月",
    "halftone": "網点と月",
    "sunburst": "放射",
    "chevron": "ジグザグ",
    "checker": "斜め市松",
}

# The acceptance band. A pass is not approval -- the human still judges --
# but a FAIL never goes forward. The frame mean tracks the figure's canvas
# share, so the upper bound only catches an explosion; FIGURE_SAT below is
# the composition-independent guard.
SAT_BAND = (30.0, 95.0)
BG_SAT_MAX = 60.0

# The figure's own saturation, measured over non-backdrop pixels at
# V >= FIGURE_MIDTONE_V -- the floor exempts black tights/coat (which sit
# below it) while still catching midtone saturation.
FIGURE_MIDTONE_V = 80
FIGURE_SAT_MEAN_MAX = 95.0
FIGURE_SAT_P90_MAX = 230.0

# Saturation normalization applied to the raw render (scripts/desat.py, HSV
# S alone) before the layered delivery: scale the figure's LIGHT band
# (pale dress/hair, V >= FIGURE_LIGHT_V) saturation by target/measured,
# clamped to at most 1.0 so a pale render is never pushed up.
FIGURE_LIGHT_V = 150
FIGURE_LIGHT_SAT_TARGET = 28.0

# Per-material colour targets, applied by scripts/repin.py: V stays
# untouched (the render's own), only hue and saturation move. Each window's
# saturation target is per V band (light >= FIGURE_LIGHT_V / mid below),
# blended continuously so no band boundary shows.
PALETTE_WINDOWS = (
    {"name": "purple", "hue": (170.0, 225.0), "hue_target": 191.0,
     "sat_light": 50.4, "sat_mid": 45.1},
    {"name": "skin", "hue": (0.0, 48.0), "hue_target": 17.8,
     "sat_light": 45.0, "sat_mid": 75.0},
    {"name": "cyan", "hue": (115.0, 140.0), "hue_target": 128.0,
     "sat_light": 50.4, "sat_mid": 45.1},
)

# The windows `repin` compresses and hue-eases, by name into PALETTE_WINDOWS.
REPIN_CHROMA_WINDOWS = ("purple", "cyan")
# The pink between purple and skin; its light end is skin shading.
REPIN_PINK_WINDOW = (225.0, 255.0)
# Hue ranges `repin` compresses on the same curve without easing their hue,
# only below REPIN_SAT_ONLY_V_MAX (fading to zero over the last 20 levels).
# (140, 170) is the navy of the cushion, between cyan and purple. The pink
# stops at 245 so reds across the 255/0 seam (the open mouth) keep their colour.
REPIN_SAT_ONLY_WINDOWS = ((140.0, 170.0), (225.0, 245.0))
REPIN_SAT_ONLY_V_MAX = 210.0
# Light skin (skin window and REPIN_PINK_WINDOW, V from
# REPIN_SKIN_CAP_V up, full 20 levels later) is compressed on this
# (knee, ratio); accents keep ACCENT_KEEP of their excess as elsewhere.
REPIN_SKIN_CAP = (75.0, 0.3)
REPIN_SKIN_CAP_V = 190.0
# The window `skin_mask` reads skin from.
REPIN_SKIN_WINDOW = "skin"
# `magenta`: saturated, light pink (S and V each faded in over its
# (start, width)) eased to the purple window's hue and compressed, even
# where it is an accent. Off by default: the standard costume's pink lining
# is meant; on for the costumes in MAGENTA_COSTUMES, whose pink the model
# adds unasked.
REPIN_MAGENTA = {"hue": (222.0, 250.0), "s": (95.0, 25.0), "v": (140.0, 30.0)}
MAGENTA_STRENGTH = {"min": 0.0, "max": 1.0, "default": 0.0}
MAGENTA_COSTUMES = frozenset({("yukari", "rei")})

SKIN_SOURCE_S_MIN = 20.0
SKIN_SOURCE_V_MIN = 110.0
# One coherent field, not the warm grain along every line.
SKIN_PIN_MIN_AREA = 4096

# repin's compression curve, per V band: (knee, ratio). Saturation below
# the knee is untouched; only the excess is kept, at the ratio. The dark
# band applies to every hue except warm skin shadows (REPIN_WARM_EXEMPT).
REPIN_LIGHT = (28.0, 0.25)   # V >= FIGURE_LIGHT_V
REPIN_MID = (60.0, 0.15)     # midtones inside the purple window
REPIN_DARK = (29.0, 0.08)    # V < 80, any hue
REPIN_WARM_EXEMPT = (0.0, 48.0)
# Hue ranges the dark band leaves alone.
REPIN_DARK_EXEMPT = (REPIN_WARM_EXEMPT, (115.0, 140.0))

# Accents (iris, hair pins) sit far above any field's saturation, so a ramp
# over this S range lets them keep ACCENT_KEEP of their excess and their
# own hue while the fields pin pale. Without it, the eyes wash out to
# white.
ACCENT_RAMP = (150.0, 60.0)  # start, width
ACCENT_KEEP = 0.65
# Saturation alone doesn't identify an accent -- without a value floor, a
# saturated dark hoodie/tights would be read as an iris and preserved.
# Gated at FIGURE_MIDTONE_V so the dark band never claims accent
# protection.
ACCENT_VALUE_RAMP = (FIGURE_MIDTONE_V, 40.0)  # start, width

# Backdrop flatness screen, on the RAW render's corner brightness spread. A
# gradient backdrop starves the flood mask palette.py measures through, so
# every figure number it reports is against a backdrop leak. It screens the
# numbers only -- the cut-out comes from the matte regardless of what the
# backdrop does.
BACKDROP_SPREAD_MAX = 25.0

# The worker-side models that cut the figure out, by the name a request's
# `matte` option takes; has to come from something other than colour, since
# repin moves the figure's colours into the backdrop's tolerance before the
# delivery ever sees them. `rmbg3` opens the gaps inside the figure but can
# drop white trim; `birefnet` keeps the trim and leaves narrow gaps closed.
# refinement_graph reads the prefix of each model name.
MATTE_MODELS = {
    "rmbg3": "rmbg3:RMBG-3.0-fp8.safetensors",
    "birefnet": "rmbg:BiRefNet-general",
}
MATTE_DEFAULT = "rmbg3"
# White paper added on every side of a picture drawn on white before
# `birefnet` sees it, as a share of the longest side: paper that touches
# the picture's own edge beside the figure is otherwise read as figure.
MATTE_MARGIN_PCT = 2.0
# The band either side of the matte's edge, as a share of the longest side,
# inside which a pixel is figure when it differs from the backdrop by more
# than MATTE_EDGE_TOLERANCE on any channel.
MATTE_EDGE_BAND_PCT = 0.6
MATTE_EDGE_TOLERANCE = 20
# The colour retrace is bounded by the matte model's own soft output: it may
# only add a pixel the model gave any coverage (> SUPPORT) and may not drop
# one the model was sure of (> CERTAIN). A shaded backdrop next to the figure
# fails the tolerance test, and the figure's own light passages pass it.
MATTE_SOFT_SUPPORT = 8
MATTE_SOFT_CERTAIN = 200
# A cast shadow the figure throws on the floor is cut off the silhouette
# where it reaches the outside: a grey pixel (channel spread under CHROMA)
# darker than the local backdrop by between the two DARK bounds. The
# figure's own blacks are darker than the far bound, and a pixel the matte
# model was certain of (> MATTE_SOFT_CERTAIN) is never cut.
SHADOW_CHROMA = 14
SHADOW_DARK_NEAR = 8
SHADOW_DARK_FAR = 90

# Backdrop the figure encloses is cut out of the silhouette even where the
# matte model was certain of it, but only on a green key: green has to be
# the raw backdrop's dominant channel, by at least this. Nothing on the
# figure is green, while its whites and pale hair sit inside
# MATTE_EDGE_TOLERANCE of a grey or light blue backdrop.
ENCLOSED_KEY_MIN_GREEN_EXCESS = 12
# A gap deep in a loop of hair is the key in shadow, not the key itself: a
# pocket the figure fully encloses is also cut where it is the key darkened
# to no less than this share of itself, within MATTE_EDGE_TOLERANCE.
ENCLOSED_KEY_MIN_SHADE = 0.75
# A pocket can also hold the key seen through a dark translucent layer --
# sheer tights over the gap between spread toes: the layer darkens the key
# like a shade but dilutes its green excess, so the excess share falls to
# no more than this ratio of the pixel's shade, while a true shade keeps
# the two shares equal. The diluted reading still needs at least this
# share of the key's excess, so a near-neutral dark pixel is not the key.
ENCLOSED_KEY_DILUTED_RATIO = 0.5
ENCLOSED_KEY_MIN_DILUTED_SHARE = 0.05
# When the corners are not a green key (a drawn frame line closes the green
# off from a white outside), the key is taken from the figure's own green
# pixels instead, once there are at least this many of them. Interior
# linework holds a few pixels within the excess by accident; a pocket the
# matte kept holds thousands.
ENCLOSED_POCKET_MIN_AREA = 256
# The matte model also punches holes through dark figure passages it reads
# as background, such as a cushion seen between the legs. On a green key, an
# enclosed hole in its soft output is figure when under this share of it is
# key-coloured; the gaps a loop of hair closes are nearly all key.
MATTE_HOLE_MIN_KEY_SHARE = 0.5
# A drawn frame the figure steps out of is delivered as a window: with under
# MAX_BORDER_GREEN of the canvas border key-coloured (a green screen is far
# above it), the key-coloured components touching the figure (within
# FIGURE_REACH_PX) and covering at least MIN_AREA_PCT percent of the canvas
# are the frame's inside. The backdrop, bands and shadow stay inside it;
# outside it the raw is kept, bar its own key green. The bands are drawn
# from the figure at least EDGE_PX inside the window, so a frame line or
# bezel the matte took as figure gets none.
FRAME_WINDOW_MAX_BORDER_GREEN = 0.5
FRAME_WINDOW_FIGURE_REACH_PX = 12
FRAME_WINDOW_MIN_AREA_PCT = 2
FRAME_WINDOW_EDGE_PX = 12

# On the keyed-edge path, a white outline the raw drew around the figure
# (`white outline` in the prompt) is painted pure white: a pixel
# within MAX_TINT of a blend of the key and white, or of the key darkened
# to no less than MIN_KEY_SHADE of itself, within DEPTH_BANDS edge
# bands of the matte's edge
# and reached from the outside through such pixels. It applies only when
# those pixels hold at least MIN_EDGE of the figure's edge; without a drawn
# outline only white props touch the edge, at 10% or less.
DRAWN_OUTLINE_MAX_TINT = 14
DRAWN_OUTLINE_DEPTH_BANDS = 2
DRAWN_OUTLINE_MIN_EDGE = 0.5
DRAWN_OUTLINE_MIN_KEY_SHADE = 0.75
DRAWN_OUTLINE_MAX_POCKET_BANDS = 16

# A raw backdrop counts as a chromatic key when its dominant channel
# exceeds the larger of the other two by at least this.
KEY_DESPILL_MIN_EXCESS = 12
# The figure's outermost ring, in pixels, whose coverage ramps by colour
# distance from the local backdrop instead of being 1.
KEY_EDGE_RING_PX = 1
# Coverage in that ring reaches 1 at this multiple of MATTE_EDGE_TOLERANCE
# of colour distance from the local backdrop.
KEY_EDGE_RAMP = 2.0

# The matting stage between the matte model and the delivery: the retraced
# figure, eroded and dilated by TRIMAP_PX, is the trimap's known figure and
# known backdrop, and the model solves the alpha of the band between.
MATTING_MODEL = "hustvl/vitmatte-base-composition-1k"
MATTING_REVISION = "bf486d01a7d9e3dbcc8400f7942835caf0eaf76e"
MATTING_TRIMAP_PX = 12
# The model runs on square tiles of TILE_PX around the unknown band,
# overlapping by OVERLAP_PX and feathered across it: its global attention
# over a whole 2048-px picture does not fit the worker's GPU.
MATTING_TILE_PX = 512
MATTING_TILE_OVERLAP_PX = 64
# White is a corner patch with no channel below WHITE_BACKDROP_MIN; such a
# picture is not keyed or matted. It is opaque but for paper (white within
# PAPER_DEFICIT reaching the edge of the picture, or an enclosed pocket the
# matte calls backdrop anywhere whose mean deficit is within
# POCKET_MAX_DEFICIT), neutral faint marks beside it the matte leaves out,
# and the antialias up to the first ink ridge (RAMP_STEPS px, each RAMP_RISE
# deeper), which takes alpha from that ink. White against white, and marks
# beyond FAR_PX of the filled silhouette, follow the matte.
WHITE_BACKDROP_MIN = 240
WHITE_PAPER_DEFICIT = 8
WHITE_PAPER_MAX_MATTE = 0.9
WHITE_PAPER_FREE_MATTE = 0.3
WHITE_FAINT_DEFICIT = 64
WHITE_FAINT_CHROMA = 10
WHITE_NEAR_INK_PX = 3
WHITE_RAMP_STEPS = 3
WHITE_RAMP_RISE = 6
WHITE_FAR_PX = 6
WHITE_POCKET_MAX_DEFICIT = 2
# A gap the drawing fills with faint grey is paper too where the fine matte
# is sure of it: GREY_GAP_MIN_PX or more, at a mean matte below MAX_MATTE.
# The coarse matte is not: it clears part of a grey backdrop and stops.
WHITE_GREY_GAP_MIN_PX = 30
WHITE_GREY_GAP_MAX_MATTE = 0.1
# On a green key the soft edge (CHROMA_BAND_PX either side of the cut
# silhouette) is keyed, not matted: alpha is 1 - the key's share along its
# chroma, less CHROMA_NOISE of grain. The darkness left after the nearest
# figure colour (at least REF_MIN bright) is ink within INK_PX of the line
# core and the key in shade past it, so a redraw's rim fades while its lines
# stay; a thin dark mark with the clean key LINE_SIDE_PX away on both sides
# is ink anywhere.
CHROMA_BAND_PX = 12
CHROMA_NOISE = 0.07
CHROMA_REF_MIN = 40.0
CHROMA_DARK_LINE = 0.3
CHROMA_INK_PX = (1.5, 3.0)
CHROMA_LINE_SIDE_PX = (4, 5)
CHROMA_LINE_CLEAN_SHADE = 0.9
CHROMA_LINE_MAX_SHADE = 0.85
CHROMA_LINE_MIN_LENGTH = 6
# See-through clothing on a green key: a figure pixel whose green excess is
# at least MIN_KEY_SHARE of the key's own is a non-green material over the
# key, its alpha capped at 1 - that share and its colour unmixed from the
# key. Only components of at least MIN_AREA pixels reaching the trimap's
# known figure count; the colour is solved only from MIN_SOLVE_ALPHA up.
TRANSLUCENT_MIN_KEY_SHARE = 0.08
TRANSLUCENT_MIN_AREA = 256
TRANSLUCENT_MIN_SOLVE_ALPHA = 0.25
# A pocket the figure encloses that the binary cut kept whole: the key
# diluted through a dark layer there (the enclosed cut's own diluted test)
# caps alpha at 1 - share / FULL_SHARE instead of staying opaque. Only
# tinted components of at least MIN_AREA pixels sitting at least
# MIN_DEPTH_PX inside the silhouette count, so the solved edge and the
# surface fringe keep the alpha the matte gave them.
POCKET_KEY_FULL_SHARE = 0.08
POCKET_KEY_MIN_AREA = 16
POCKET_KEY_MIN_DEPTH_PX = 3

DOF_F_NUMBER = {"min": 1.4, "max": 22, "default": 2.8,
                "stops": [1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2, 3.5, 4.0, 4.5,
                          5.0, 5.6, 6.3, 7.1, 8.0, 9.0, 10.0, 11.0, 13.0, 14.0,
                          16.0, 18.0, 20.0, 22.0]}
# The delivered layers a dof blurs, all of them unless the request says so.
DOF_SCOPE = {"figure": True, "outline": True, "backdrop": True}
DOF_VIEWFINDER = {"values": ["off", "on", "both"], "default": "off"}
# A lens request's strength: positive swells the frame around its centre (a
# fisheye), negative shrinks it and stretches the rim (the inverse fisheye).
LENS_STRENGTH = {"min": -1.0, "max": 1.0, "default": 0.7}
LENS_CENTER_DEFAULT = (0.5, 0.5)
# `fisheye` bends the whole frame; `sphere` bends only a disc of `radius`
# (a share of the shorter side) around the centre, like a spherize filter.
LENS_SHAPE = {"values": ["fisheye", "sphere"], "default": "fisheye"}
LENS_RADIUS = {"min": 0.05, "max": 1.0, "default": 0.3}
# A photo request stands a delivery's figure and outline, one flat card like
# an acrylic stand, in a photo: the middle of the card's bottom edge on
# `place`, its height a share of the photo's, its depth the photo's where it
# stands pulled toward the camera by `nearer`. The f-number is the dof's.
PHOTO_PLACE_DEFAULT = (0.5, 0.95)
# The base may sit below the frame (y > 1), cropping the card's feet so it
# can be shown larger.
PHOTO_PLACE_MAX_Y = 1.5
PHOTO_HEIGHT = {"min": 0.05, "max": 1.5, "default": 0.7}
PHOTO_NEARER = {"min": 0.0, "max": 1.0, "default": 0.0}
# How much farther the card's top is than its base (negative: nearer), so a
# focus on the face blurs the body below it.
PHOTO_TILT = {"min": -1.0, "max": 1.0, "default": 0.0}
# How strongly the photo's out-of-focus highlights open into bright discs.
PHOTO_BOKEH = {"min": 0.0, "max": 1.0, "default": 0.0}
# The lens a photo composite (and a dof on a photo-set picture) is shot
# through, by name: its full-frame focal length in mm. The card's framing is
# fixed, so a longer lens stands farther back with a wider aperture at one
# f-number and blurs the scene more. Add a lens here to offer it.
PHOTO_FOCAL_LENGTHS = {"85mm": 85.0}
PHOTO_FOCAL_LENGTH = {"values": list(PHOTO_FOCAL_LENGTHS), "default": "85mm"}
# The real height the card stands for: a standing Yukari, about 1.5 m. A
# seated or cropped figure is smaller, so it blurs a little less than the
# same framing would through a real lens.
PHOTO_SUBJECT_MM = 1500.0
# A stage request sets a delivery's figure and outline layers on a backdrop of
# their own: a pattern (or #RRGGBB) at the delivery's canvas, optionally with
# the drop shadow thrown away from `shadow_from`, or a photo, the card's base
# on `place` and `height` tall as a photo request places it, unblurred.
# A lighting request then lights the figure and outline by that backdrop.
LIGHTING_STRENGTH = {"min": 0.0, "max": 1.0, "default": 0.7}

# A deliver compresses the figure's saturation on repin's curve before it
# draws the outlines; a saturation request compresses both layers of a
# delivery made without it. `strength` blends the compression in (0 leaves
# the layers as they are).
SATURATION_STRENGTH = {"min": 0.0, "max": 1.0, "default": 1.0}

# A framed stage sets the delivery in a square panel: the backdrop
# fills the panel, the paper colour the canvas around it, and each side of the
# panel cuts the figure along its hand-drawn border (the line and the rim
# along both its edges), lets it out over the border or passes it behind it.
# Boxes are shares of the delivery's canvas (x of its width, y of its height),
# widths percent of its longest side.
FRAME_SIDES = ("top", "right", "bottom", "left")
FRAME_SIDE_CHOICES = ("cut", "out", "behind")
FRAME_SIDE_DEFAULTS = {"top": "out", "right": "cut", "bottom": "cut", "left": "cut"}
FRAME_LINE = {"color": "#4a3152", "width": 0.6, "pattern": "solid"}
FRAME_LINE_PATTERNS = ("solid", "slash")
# The slash pattern's pairs of "/" across the line, as shares of the line's
# width: the pair's period along the line, each slash's thickness and the
# offset of its second slash.
FRAME_SLASH = {"period": 2.2, "thickness": 0.14, "offset": 0.34}
FRAME_RIM = {"color": "#2e2236", "width": 0.25}
# The border is drawn with a dry brush. Path: `wobble` (bow and wave) and
# `tilt` (end offset) as percent of the delivery's longest side, `overshoot`
# the (low, high) range of how far a side runs past its corner, same unit.
# Brush, as shares of the brush's width: dab `spacing` along the line, `rough`
# the dab radius and sideways jitter, `streaks` per width of line the brush
# skipped (`line_streaks` for the inner line) with their `streak_length`,
# `streak_offset` (from the centre, of the half width), `streak_thickness`
# (half thickness) ranges and `streak_drift`. `seed` fixes the drawing.
FRAME_BRUSH = {"seed": 5, "wobble": 0.05, "tilt": 0.06, "overshoot": (0.15, 0.5),
               "spacing": 0.16, "rough": 0.035, "streaks": 0.08, "line_streaks": 0.04,
               "streak_length": (0.4, 1.6), "streak_offset": (0.4, 0.88),
               "streak_thickness": (0.025, 0.06), "streak_drift": 0.06, "supersample": 2}
FRAME_PAPER = "#ffffff"
FRAME_COORD_RANGE = (-1.0, 2.0)
FRAME_MARGIN_PCT = 4.0
FRAME_EXPAND = False
FRAME_STROKE_MODES = ("erase", "restore")
FRAME_STROKE_WIDTH_MAX_PCT = 20.0
FRAME_STROKES_MAX = 200
FRAME_STROKE_POINTS_MAX = 2000
FRAME_POINTS_MAX = 20000


class Light(NamedTuple):
    scene: str
    direction: str


LIGHT_FROM_DEFAULT = "nw"
LIGHT_ELEVATION = 0.15
LIGHT_REACH = 0.12
LIGHT_GRADIENT = 0.9
LIGHT_SHADE = 1.0
LIGHT_RIM = 1.0
LIGHT_CAST_STRENGTH = 0.45
LIGHT_BACKDROP_BRIGHTEN = (1.12, 0.3)
# colour: the light; tint: how far the lit side drifts to it; shadow: figure
# shadow multiplier; backdrop: (rgb, amount, value); cast: sticker shadow
# multiplier; skin_keep: how much skin resists shade and tint.
LIGHT_SCENES = {
    "sunset": {"color": (255, 168, 96), "tint": 0.55,
               "shadow": (0.42, 0.38, 0.70),
               "backdrop": ((255, 168, 96), 0.45, 1.0),
               "cast": (0.42, 0.33, 0.62),
               "words": "(sunset:1.1), (orange light:1.1), evening",
               "skin_keep": 0.0},
    "moon": {"color": (184, 204, 255), "tint": 0.5,
             "shadow": (0.33, 0.37, 0.62),
             "backdrop": ((150, 170, 235), 0.5, 0.72),
             "cast": (0.22, 0.25, 0.48),
             "words": "(moonlight:1.15), night, (blue lighting:1.0)",
             "skin_keep": 0.5},
}

DELIVER_DEFAULTS = {"stroke_light": "n", "outline_style": "extruded",
                    "shadow_length": EXTRUDED_OUTLINE["shadow_reach"], "backdrop": "dots",
                    "matte": MATTE_DEFAULT,
                    "saturation": SATURATION_STRENGTH["default"],
                    "outlines": [dict(outline) for outline in OUTLINES]}
