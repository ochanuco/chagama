# Sticker

A `sticker` puts a flat shape on a thing in a drawing, such as the rabbit on a
mug. It changes no other pixel and redraws nothing. The workbench calls it
ステッカー and puts it between 描き直し (`redraw`) and 彩度 (`saturation`).

## Source and output

- The source is a picture that is not delivered yet: a raw pick, a `redraw` or
  another `sticker`. A delivered picture is refused, because its outline is
  already drawn: put the sticker on the drawing under it and deliver again.
- The output is a drawing like its source, so `saturation` and `deliver` take
  it. On a cut `redraw` the sticker also goes on the `cutout`, and the source's
  cut comes along, so nothing is cut again; the sticker stays inside the
  figure.
- A `redraw` refuses it: a redraw would repaint the shape.

## How it lies

- It is drawn over everything there, fingers included. Place it where nothing
  should cover it.
- The drawing's own shading is laid over it, read past marks as small as a
  polka dot, so a pattern under the sticker does not show through as shade.
- The white border fills the shape's holes, and the shape reads on a patterned
  surface. Without it the surface shows through the holes.

The options, their ranges and the sticker names are in the catalog's top-level
`sticker` section.

## The browser preview

The workbench bends the catalog's picture of the sticker with the same formula
as `surface` in `imaging/stickers.py`; the shading is only in the result.
`tests/fixtures/sticker_surface.json` pins the formula, and chimera tests its
port against a copy of it: a change to the formula changes both.

## Adding a shape

One entry in `STICKERS` (`domain/yukari/sticker_style.py`). The catalog and
the worker read it from there; the workbench offers `STICKER_DEFAULT`.
