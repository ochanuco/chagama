"""ComfyUI nodes wrapping this repo's imaging functions unchanged.

Each node's body is: tensors in, PNG bytes out, call the existing function,
PNG bytes back to tensors. The imaging logic itself lives in
``chagama.infrastructure.imaging`` and is not duplicated here.
"""

from __future__ import annotations

import base64
import json

import numpy as np

from chagama.domain.generation import anima_blocks
from chagama.domain.yukari.delivery_style import BACKDROP_PALETTE, BackdropPalette
from chagama.infrastructure.imaging import (
    delivery,
    depth_blur,
    lens,
    matting,
    photo_stage,
    pose_skeleton,
    relight,
    viewfinder,
)
from chagama.infrastructure.imaging import light as lighting
from chagama.infrastructure.imaging import saturation as saturating
from chagama.infrastructure.imaging import stage as staging
from chagama.infrastructure.imaging import stickers
from chagama.infrastructure.imaging import trail as trailing

from . import bridge, vitmatte


def _palette(value: str) -> BackdropPalette:
    """A `backdrop_palette` input (JSON of its fields); empty is
    the delivery default."""
    return BackdropPalette(**json.loads(value)) if value else BACKDROP_PALETTE


class YukariMatteMargin:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)}}

    def run(self, image):
        return (bridge.png_to_image(matting.margin_png(bridge.image_to_png(image))),)


class YukariMatteTrim:
    CATEGORY = "yukari"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("matte",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"matte": ("MASK",), "image": ("IMAGE",)}}

    def run(self, matte, image):
        size = delivery.image_size(bridge.image_to_png(image))
        return (bridge.png_to_mask(
            matting.trimmed_png(bridge.mask_to_png(matte), size)),)


class YukariMatteFit:
    CATEGORY = "yukari"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("matte",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"matte": ("IMAGE",), "image": ("IMAGE",)}}

    def run(self, matte, image):
        size = delivery.image_size(bridge.image_to_png(image))
        return (bridge.png_to_mask(
            matting.fitted_png(bridge.image_to_png(matte), size)),)


class YukariMatting:
    CATEGORY = "yukari"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("alpha",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "matte": ("MASK",)},
                "optional": {"grey_gaps": ("BOOLEAN", {"default": False})}}

    def run(self, image, matte, grey_gaps=False):
        try:
            alpha = matting.alpha_png(
                bridge.image_to_png(image), bridge.mask_to_png(matte),
                vitmatte.predict, grey_gaps)
        finally:
            vitmatte.release()
        return (bridge.png_to_mask(alpha),)


class YukariForeground:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "alpha": ("MASK",)}}

    def run(self, image, alpha):
        data = matting.foreground_png(
            bridge.image_to_png(image), bridge.mask_to_png(alpha),
            vitmatte.foreground)
        return (bridge.png_to_image(data),)


class YukariSeeThrough:
    CATEGORY = "yukari"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("alpha",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",), "alpha": ("MASK",),
            "gain": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 5.0, "step": 0.1}),
        }}

    def run(self, image, alpha, gain):
        data = matting.clearer_png(
            bridge.image_to_png(image), bridge.mask_to_png(alpha), gain)
        return (bridge.png_to_mask(data),)


class YukariDeliver:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE", "STRING", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "tag", "figure", "outline", "backdrop")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "matte": ("MASK",),
            "keep_scene": ("BOOLEAN", {"default": False}),
        }, "optional": {
            "transparent": ("BOOLEAN", {"default": False}),
            "stroke_light": ("STRING", {"default": ""}),
            "backdrop": ("STRING", {"default": ""}),
            "light_scene": ("STRING", {"default": ""}),
            "light_from": ("STRING", {"default": ""}),
            "matted": ("BOOLEAN", {"default": False}),
            "outlines": ("STRING", {"default": ""}),
            "silhouette": ("MASK",),
            "saturation": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "backdrop_palette": ("STRING", {"default": ""}),
            "magenta": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "outline_style": ("STRING", {"default": ""}),
            "shadow_length": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3.0, "step": 0.1}),
        }}

    def run(self, image, matte, keep_scene, transparent=False, stroke_light="",
            backdrop="", light_scene="", light_from="", matted=False, outlines="",
            silhouette=None, saturation=0.0, backdrop_palette="", magenta=0.0,
            outline_style="", shadow_length=0.0):
        picture, figure, outline, backdrop_png, tag = delivery.deliver_pngs(
            bridge.image_to_png(image), bridge.mask_to_png(matte),
            keep_scene=keep_scene, transparent=transparent,
            light=stroke_light or None, backdrop=backdrop or None,
            scene=light_scene or None, light_from=light_from or None,
            matted=matted, outlines=json.loads(outlines) if outlines else None,
            silhouette=None if silhouette is None else bridge.mask_to_png(silhouette),
            figure_colour=saturating.figure_colour(saturation, magenta),
            backdrop_palette=_palette(backdrop_palette),
            outline_style=outline_style or None,
            shadow_length=shadow_length or None)
        mode = "RGBA" if (transparent and not keep_scene) else "RGB"
        # A transparent delivery has no backdrop layer; this output is never saved.
        backdrop_image = bridge.png_to_image(
            backdrop_png or bridge.array_to_png(np.zeros((1, 1, 3), np.uint8), "RGB"))
        return (bridge.png_to_image(picture, mode), tag,
                bridge.png_to_image(figure, "RGBA"),
                bridge.png_to_image(outline, "RGBA"), backdrop_image)


class YukariDepthOfField:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "figure": ("IMAGE",),
            "figure_mask": ("MASK",),
            "outline": ("IMAGE",),
            "outline_mask": ("MASK",),
            "depth": ("IMAGE",),
            "focus_x": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0,
                                  "step": 0.001}),
            "focus_y": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0,
                                  "step": 0.001}),
            "f_number": ("FLOAT", {"default": 2.8, "min": 1.4, "max": 22.0,
                                   "step": 0.1}),
            "blur_figure": ("BOOLEAN", {"default": True}),
            "blur_outline": ("BOOLEAN", {"default": True}),
            "blur_backdrop": ("BOOLEAN", {"default": True}),
        }, "optional": {
            "backdrop": ("IMAGE",),
            "depth_place": ("STRING", {"default": ""}),
        }}

    def run(self, figure, figure_mask, outline, outline_mask, depth, focus_x,
            focus_y, f_number, blur_figure, blur_outline, blur_backdrop,
            backdrop=None, depth_place=""):
        scope = {"figure": blur_figure, "outline": blur_outline,
                 "backdrop": blur_backdrop}
        data = depth_blur.blur_layers_png(
            bridge.loaded_rgba_png(figure, figure_mask),
            bridge.loaded_rgba_png(outline, outline_mask),
            bridge.image_to_png(backdrop) if backdrop is not None else None,
            bridge.image_to_png(depth), focus_x, focus_y, f_number, scope,
            depth_place=json.loads(depth_place) if depth_place else None)
        return (bridge.png_to_image(data, "RGB" if backdrop is not None else "RGBA"),)


class YukariLight:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "depth": ("IMAGE",),
            "matte": ("MASK",),
            "direction": ("STRING", {"default": "nw"}),
            "scene": ("STRING", {"default": "sunset"}),
        }}

    def run(self, image, depth, matte, direction, scene):
        data = lighting.underpaint_png(
            bridge.image_to_png(image), bridge.image_to_png(depth),
            bridge.mask_to_png(matte), direction, scene)
        return (bridge.png_to_image(data),)


class YukariViewfinder:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "focus_x": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0,
                                  "step": 0.001}),
            "focus_y": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0,
                                  "step": 0.001}),
            "f_number": ("FLOAT", {"default": 2.8, "min": 0.7, "max": 22.0,
                                   "step": 0.1}),
        }}

    def run(self, image, focus_x, focus_y, f_number):
        data = viewfinder.viewfinder_png(
            bridge.image_to_png(image), (focus_x, focus_y), f_number)
        return (bridge.png_to_image(data, "RGBA" if image.shape[-1] == 4 else "RGB"),)


class YukariLens:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "mask": ("MASK",),
            "center_x": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0,
                                   "step": 0.001}),
            "center_y": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0,
                                   "step": 0.001}),
            "strength": ("FLOAT", {"default": 0.7, "min": -1.0, "max": 1.0,
                                   "step": 0.01}),
        }, "optional": {
            "shape": (list(lens.SHAPES), {"default": "fisheye"}),
            "radius": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 1.0,
                                 "step": 0.01}),
        }}

    def run(self, image, mask, center_x, center_y, strength, shape="fisheye",
            radius=0.3):
        data, mode = lens.lens_png(
            bridge.loaded_rgba_png(image, mask), (center_x, center_y), strength,
            shape, radius if shape == "sphere" else None)
        return (bridge.png_to_image(data, mode),)


class YukariPhotoStage:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        def fraction(default):
            return ("FLOAT", {"default": default, "min": 0.0, "max": 1.0, "step": 0.001})

        return {"required": {
            "photo": ("IMAGE",),
            "depth": ("IMAGE",),
            "figure": ("IMAGE",),
            "figure_mask": ("MASK",),
            "outline": ("IMAGE",),
            "outline_mask": ("MASK",),
            "place_x": fraction(0.5),
            "place_y": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.5, "step": 0.001}),
            "height": ("FLOAT", {"default": 0.7, "min": 0.05, "max": 1.5, "step": 0.01}),
            "stand": (["base", "point"], {"default": "base"}),
            "stand_x": fraction(0.5),
            "stand_y": fraction(0.5),
            "nearer": fraction(0.0),
            "focus": (["subject", "point"], {"default": "subject"}),
            "focus_x": fraction(0.5),
            "focus_y": fraction(0.5),
            "f_number": ("FLOAT", {"default": 2.8, "min": 1.4, "max": 22.0, "step": 0.1}),
        }, "optional": {
            "tilt": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01}),
            "bokeh": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "focal_mm": _focal_mm(),
        }}

    def run(self, photo, depth, figure, figure_mask, outline, outline_mask,
            place_x, place_y, height, stand, stand_x, stand_y, nearer, focus,
            focus_x, focus_y, f_number, tilt=0.0, bokeh=0.0,
            focal_mm=photo_stage.DEFAULT_FOCAL_MM):
        data = photo_stage.stage_png(
            bridge.image_to_png(photo), bridge.image_to_png(depth),
            bridge.loaded_rgba_png(figure, figure_mask),
            bridge.loaded_rgba_png(outline, outline_mask),
            place=(place_x, place_y), height=height,
            stand_at=(stand_x, stand_y) if stand == "point" else None,
            nearer=nearer,
            focus=(focus_x, focus_y) if focus == "point" else photo_stage.SUBJECT,
            f_number=f_number, tilt=tilt, bokeh=bokeh, focal_mm=focal_mm)
        return (bridge.png_to_image(data),)


def _focal_mm():
    return ("FLOAT", {"default": photo_stage.DEFAULT_FOCAL_MM, "min": 8.0,
                      "max": 800.0, "step": 1.0})


def _fraction(default):
    return ("FLOAT", {"default": default, "min": 0.0, "max": 1.0, "step": 0.001})


class YukariStage:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "figure", "outline", "backdrop")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "figure": ("IMAGE",),
            "figure_mask": ("MASK",),
            "outline": ("IMAGE",),
            "outline_mask": ("MASK",),
            "mode": (["pattern", "photo"], {"default": "pattern"}),
        }, "optional": {
            "photo": ("IMAGE",),
            "backdrop": ("STRING", {"default": ""}),
            "shadow_from": ("STRING", {"default": ""}),
            "outlines": ("STRING", {"default": ""}),
            "place_x": _fraction(0.5),
            "place_y": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.5, "step": 0.001}),
            "height": ("FLOAT", {"default": 0.7, "min": 0.05, "max": 1.5, "step": 0.01}),
            "light_scene": ("STRING", {"default": ""}),
            "light_from": ("STRING", {"default": ""}),
            "frame": ("STRING", {"default": ""}),
            "backdrop_palette": ("STRING", {"default": ""}),
        }}

    def run(self, figure, figure_mask, outline, outline_mask, mode, photo=None,
            backdrop="", shadow_from="", outlines="", place_x=0.5, place_y=0.95,
            height=0.7, light_scene="", light_from="", frame="", backdrop_palette=""):
        if mode == "photo" and photo is None:
            raise ValueError("YukariStage in photo mode needs a photo")
        picture, figure_png, outline_png, backdrop_png = staging.stage_pngs(
            bridge.loaded_rgba_png(figure, figure_mask),
            bridge.loaded_rgba_png(outline, outline_mask),
            photo_png=bridge.image_to_png(photo) if mode == "photo" else None,
            backdrop=backdrop or None, shadow_from=shadow_from or None,
            outlines=json.loads(outlines) if outlines else None,
            place=(place_x, place_y), height=height, scene=light_scene or None,
            light_from=light_from or None, frame=json.loads(frame) if frame else None,
            backdrop_palette=_palette(backdrop_palette))
        return (bridge.png_to_image(picture), bridge.png_to_image(figure_png, "RGBA"),
                bridge.png_to_image(outline_png, "RGBA"), bridge.png_to_image(backdrop_png))


class YukariSaturation:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "figure", "outline")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "figure": ("IMAGE",),
            "figure_mask": ("MASK",),
            "outline": ("IMAGE",),
            "outline_mask": ("MASK",),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
        }, "optional": {
            "backdrop": ("IMAGE",),
        }}

    def run(self, figure, figure_mask, outline, outline_mask, strength, backdrop=None):
        picture, figure_png, outline_png = saturating.saturation_pngs(
            bridge.loaded_rgba_png(figure, figure_mask),
            bridge.loaded_rgba_png(outline, outline_mask),
            bridge.image_to_png(backdrop) if backdrop is not None else None,
            strength=strength)
        return (bridge.png_to_image(picture, "RGB" if backdrop is not None else "RGBA"),
                bridge.png_to_image(figure_png, "RGBA"),
                bridge.png_to_image(outline_png, "RGBA"))


class YukariSticker:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "cutout")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "picture": ("IMAGE",),
            "placed": ("STRING", {"default": ""}),
        }, "optional": {
            "cutout": ("IMAGE",),
            "cutout_mask": ("MASK",),
        }}

    def run(self, picture, placed, cutout=None, cutout_mask=None):
        image, cutout_png = stickers.sticker_pngs(
            bridge.image_to_png(picture),
            bridge.loaded_rgba_png(cutout, cutout_mask) if cutout is not None else None,
            json.loads(placed))
        return (bridge.png_to_image(image),
                bridge.png_to_image(cutout_png, "RGBA") if cutout_png is not None else None)


class YukariTrail:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "backdrop", "front")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "figure": ("IMAGE",),
            "figure_mask": ("MASK",),
            "outline": ("IMAGE",),
            "outline_mask": ("MASK",),
            "backdrop": ("IMAGE",),
            "trail": ("STRING", {"default": ""}),
        }, "optional": {
            "back_box": ("STRING", {"default": ""}),
        }}

    def run(self, figure, figure_mask, outline, outline_mask, backdrop, trail, back_box=""):
        spec = json.loads(trail)
        picture, behind, front = trailing.trail_pngs(
            bridge.loaded_rgba_png(figure, figure_mask),
            bridge.loaded_rgba_png(outline, outline_mask),
            bridge.image_to_png(backdrop),
            trailing.Trail(points=tuple(tuple(p) for p in spec["points"]),
                           front=tuple(spec["front"]), path=spec["path"], rule=spec["rule"],
                           width=spec["width"], color=spec["color"], head=spec["head"],
                           head_at_end=spec["head_at_end"], seed=spec["seed"]),
            json.loads(back_box) if back_box else None)
        return (bridge.png_to_image(picture), bridge.png_to_image(behind),
                bridge.png_to_image(front, "RGBA"))


class YukariOver:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "layer": ("IMAGE",),
            "layer_mask": ("MASK",),
        }}

    def run(self, image, layer, layer_mask):
        data = trailing.over_png(bridge.image_to_png(image),
                                 bridge.loaded_rgba_png(layer, layer_mask))
        return (bridge.png_to_image(data, "RGBA" if image.shape[-1] == 4 else "RGB"),)


class YukariRelight:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "figure", "outline", "backdrop")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "figure": ("IMAGE",),
            "figure_mask": ("MASK",),
            "outline": ("IMAGE",),
            "outline_mask": ("MASK",),
            "direction": ("STRING", {"default": ""}),
            "strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
        }, "optional": {
            "backdrop": ("IMAGE",),
            "scene": ("STRING", {"default": ""}),
            "tint_backdrop": ("BOOLEAN", {"default": False}),
        }}

    def run(self, figure, figure_mask, outline, outline_mask, backdrop=None, direction="",
            strength=0.7, scene="", tint_backdrop=False):
        picture, figure_png, outline_png, backdrop_png = relight.relight_pngs(
            bridge.loaded_rgba_png(figure, figure_mask),
            bridge.loaded_rgba_png(outline, outline_mask),
            bridge.image_to_png(backdrop) if backdrop is not None else None,
            direction=direction or None, strength=strength, scene=scene or None,
            tint_backdrop=tint_backdrop)
        # Without a backdrop the fourth output is the picture again, unsaved.
        return (bridge.png_to_image(picture, "RGB" if backdrop is not None else "RGBA"),
                bridge.png_to_image(figure_png, "RGBA"),
                bridge.png_to_image(outline_png, "RGBA"),
                bridge.png_to_image(backdrop_png if backdrop_png is not None else picture,
                                    "RGB" if backdrop is not None else "RGBA"))


class YukariPhotoDepthOfField:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "backdrop": ("IMAGE",),
            "depth": ("IMAGE",),
            "figure": ("IMAGE",),
            "figure_mask": ("MASK",),
            "outline": ("IMAGE",),
            "outline_mask": ("MASK",),
            "place_x": _fraction(0.5),
            "place_y": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.5, "step": 0.001}),
            "height": ("FLOAT", {"default": 0.7, "min": 0.05, "max": 1.5, "step": 0.01}),
            "stand": (["base", "point"], {"default": "base"}),
            "stand_x": _fraction(0.5),
            "stand_y": _fraction(0.5),
            "nearer": _fraction(0.0),
            "focus": (["subject", "point"], {"default": "subject"}),
            "focus_x": _fraction(0.5),
            "focus_y": _fraction(0.5),
            "f_number": ("FLOAT", {"default": 2.8, "min": 1.4, "max": 22.0, "step": 0.1}),
            "tilt": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01}),
            "bokeh": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
        }, "optional": {
            "focal_mm": _focal_mm(),
        }}

    def run(self, backdrop, depth, figure, figure_mask, outline, outline_mask,
            place_x, place_y, height, stand, stand_x, stand_y, nearer, focus,
            focus_x, focus_y, f_number, tilt, bokeh,
            focal_mm=photo_stage.DEFAULT_FOCAL_MM):
        data = staging.blur_on_photo_png(
            bridge.image_to_png(backdrop), bridge.image_to_png(depth),
            bridge.loaded_rgba_png(figure, figure_mask),
            bridge.loaded_rgba_png(outline, outline_mask),
            place=(place_x, place_y), height=height,
            stand_at=(stand_x, stand_y) if stand == "point" else None,
            nearer=nearer,
            focus=(focus_x, focus_y) if focus == "point" else photo_stage.SUBJECT,
            f_number=f_number, tilt=tilt, bokeh=bokeh, focal_mm=focal_mm)
        return (bridge.png_to_image(data),)


class YukariPoseSkeleton:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("skeleton",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "points": ("STRING", {"multiline": True}),
            "aspect": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0,
                                 "step": 0.0001}),
            "width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
            "height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
        }}

    def run(self, points, aspect, width, height):
        import torch
        skeleton = pose_skeleton.patch_padded(
            pose_skeleton.draw(json.loads(points), aspect, width, height))
        return (torch.from_numpy(skeleton.astype(np.float32) / 255.0)[None, ...],)


class YukariPoseOutline:
    CATEGORY = "yukari"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("outline",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "picture": ("STRING", {"multiline": True}),
            "aspect": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0,
                                 "step": 0.0001}),
            "width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
            "height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
        }, "optional": {
            "fill": ("INT", {"default": 255, "min": 0, "max": 255}),
            "blur": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.2, "step": 0.001}),
        }}

    def run(self, picture, aspect, width, height, fill=255, blur=0.0):
        import torch
        canvas = pose_skeleton.outline(base64.b64decode(picture), aspect, width,
                                       height, fill, blur)
        return (torch.from_numpy(canvas.astype(np.float32) / 255.0)[None, ...],)


class YukariPoseHeadMask:
    CATEGORY = "yukari"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "points": ("STRING", {"multiline": True}),
            "aspect": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0,
                                 "step": 0.0001}),
            "width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
            "height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
        }, "optional": {
            "head": ("BOOLEAN", {"default": True}),
            "chest": ("BOOLEAN", {"default": False}),
        }}

    def run(self, points, aspect, width, height, head=True, chest=False):
        import torch
        mask = pose_skeleton.free_mask(json.loads(points), aspect, width, height,
                                       head, chest)
        return (torch.from_numpy(mask)[None, ...],)


class YukariAnimaControlRemap:
    """Moves a 28-block Anima VACE ControlNet's control layers onto `model`'s
    blocks."""
    CATEGORY = "yukari"
    RETURN_TYPES = ("CONTROL_NET",)
    RETURN_NAMES = ("control_net",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"control_net": ("CONTROL_NET",), "model": ("MODEL",)}}

    def run(self, control_net, model):
        vace = control_net.vace
        base = getattr(vace, "yukari_base_layers", None) or list(vace.control_layers)
        vace.yukari_base_layers = base
        vace.control_layers = anima_blocks.remap(
            base, len(model.model.diffusion_model.blocks))
        return (control_net,)


NODE_CLASS_MAPPINGS = {
    "YukariSaturation": YukariSaturation,
    "YukariMatteMargin": YukariMatteMargin,
    "YukariMatteTrim": YukariMatteTrim,
    "YukariMatteFit": YukariMatteFit,
    "YukariMatting": YukariMatting,
    "YukariForeground": YukariForeground,
    "YukariSeeThrough": YukariSeeThrough,
    "YukariDeliver": YukariDeliver,
    "YukariDepthOfField": YukariDepthOfField,
    "YukariLight": YukariLight,
    "YukariViewfinder": YukariViewfinder,
    "YukariLens": YukariLens,
    "YukariPhotoStage": YukariPhotoStage,
    "YukariStage": YukariStage,
    "YukariRelight": YukariRelight,
    "YukariTrail": YukariTrail,
    "YukariSticker": YukariSticker,
    "YukariOver": YukariOver,
    "YukariPhotoDepthOfField": YukariPhotoDepthOfField,
    "YukariPoseSkeleton": YukariPoseSkeleton,
    "YukariPoseOutline": YukariPoseOutline,
    "YukariAnimaControlRemap": YukariAnimaControlRemap,
    "YukariPoseHeadMask": YukariPoseHeadMask,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "YukariSaturation": "Yukari Saturation",
    "YukariMatteMargin": "Yukari Matte Margin",
    "YukariMatteTrim": "Yukari Matte Trim",
    "YukariMatteFit": "Yukari Matte Fit",
    "YukariMatting": "Yukari Matting",
    "YukariForeground": "Yukari Foreground",
    "YukariSeeThrough": "Yukari See Through",
    "YukariDeliver": "Yukari Deliver",
    "YukariDepthOfField": "Yukari Depth of Field",
    "YukariLight": "Yukari Light",
    "YukariViewfinder": "Yukari Viewfinder",
    "YukariLens": "Yukari Lens",
    "YukariPhotoStage": "Yukari Photo Stage",
    "YukariStage": "Yukari Stage",
    "YukariRelight": "Yukari Relight",
    "YukariTrail": "Yukari Trail",
    "YukariSticker": "Yukari Sticker",
    "YukariOver": "Yukari Over",
    "YukariPhotoDepthOfField": "Yukari Photo Depth of Field",
    "YukariPoseSkeleton": "Yukari Pose Skeleton",
    "YukariPoseOutline": "Yukari Pose Outline",
    "YukariAnimaControlRemap": "Yukari Anima Control Remap",
    "YukariPoseHeadMask": "Yukari Pose Head Mask",
}
