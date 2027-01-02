"""The sticker kind: how it lies on a picture, and what the use case records."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from chagama.application.cut_assets import current_cut
from chagama.application.dof import DofServices, dof
from chagama.application.picture_source import is_cut_redraw, is_delivered
from chagama.application.request_options import sticker_arguments
from chagama.application.stage import StageServices, stage
from chagama.application.sticker import sticker
from chagama.domain.yukari import sticker_style
from chagama.infrastructure.imaging import stickers
from test_stage_application import ManagementFake, node, services_for, uploaded_data

PLACED = {"sticker": "rabbit", "position": [0.5, 0.5], "height": 0.5,
          "angle": 0.0, "curve": 0.0, "white_band": True}
DRAWN = {"kind": "redraw", "method": "hires", "base_generation": "raw"}
CUT = {**DRAWN, "cut": True, "matte": "rmbg3", "white_band": True}
CUT_ASSETS = {"cutout": b"cutout-png", "alpha": b"alpha-png", "depth": b"depth-png",
              "cut": b"{}"}


def _png(array: np.ndarray, mode: str) -> bytes:
    output = io.BytesIO()
    Image.fromarray(array.astype(np.uint8), mode).save(output, "PNG")
    return output.getvalue()


def _read(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)), int)


def _paper(value: int = 240, size=(300, 200)) -> np.ndarray:
    return np.full((*size, 3), value)


class ArtTest(unittest.TestCase):
    def test_every_shape_fills_its_declared_height_about_its_centre(self):
        for name in sticker_style.STICKERS:
            with self.subTest(name=name):
                drawn = stickers.art(name, 400, False)[..., 3] > 127
                rows = np.nonzero(drawn.any(axis=1))[0]
                columns = np.nonzero(drawn.any(axis=0))[0]
                middle = (drawn.shape[0] - 1) / 2
                self.assertAlmostEqual(np.ptp(rows) + 1, 400, delta=4)
                self.assertAlmostEqual((rows[0] + rows[-1]) / 2, middle, delta=2)
                self.assertAlmostEqual((columns[0] + columns[-1]) / 2, middle, delta=2)

    def test_the_border_is_white_and_fills_the_holes(self):
        bare = stickers.art("rabbit", 400, False)
        bordered = stickers.art("rabbit", 400, True)
        eye = tuple(int(bare.shape[0] / 2 + (at - centre) * 400 / 375)
                    for at, centre in ((273.0, 200.8), (153.5, 200.0)))
        self.assertEqual(bare[eye][3], 0)
        np.testing.assert_allclose(bordered[eye], 255)
        self.assertGreater((bordered[..., 3] > 127).sum(), (bare[..., 3] > 127).sum())


class SurfaceTest(unittest.TestCase):
    def test_it_matches_the_plan_the_browser_preview_is_tested_with(self):
        rows = json.loads((Path(__file__).parent / "fixtures/sticker_surface.json").read_text())
        for row in rows:
            with self.subTest(row=row):
                u, v, facing = stickers.surface(np.array(row["x"]), np.array(row["y"]),
                                                row["angle"], row["curve"])
                self.assertEqual(bool(facing), row["facing"])
                self.assertAlmostEqual(float(u), row["u"], places=5)
                self.assertAlmostEqual(float(v), row["v"], places=5)


class PutTest(unittest.TestCase):
    def test_only_the_pixels_under_it_change(self):
        picture = _paper()
        out, cutout = stickers.sticker_pngs(_png(picture, "RGB"), None, PLACED)
        changed = np.abs(_read(out) - picture).max(axis=2) > 2
        rows, columns = np.nonzero(changed)
        self.assertIsNone(cutout)
        self.assertAlmostEqual(np.ptp(rows), 150 * 1.07, delta=5)
        self.assertLess(np.ptp(columns), 150)

    def test_it_takes_the_shading_but_not_a_small_mark(self):
        picture = _paper()
        picture[:, :100] = 180
        shaded = _read(stickers.sticker_pngs(_png(picture, "RGB"), None, PLACED)[0])
        self.assertLess(shaded[185, 75].sum(), shaded[185, 125].sum() - 60)
        dotted = _paper()
        dotted[180:186, 97:103] = 120
        plain = _read(stickers.sticker_pngs(_png(_paper(), "RGB"), None, PLACED)[0])
        marked = _read(stickers.sticker_pngs(_png(dotted, "RGB"), None, PLACED)[0])
        self.assertLessEqual(np.abs(marked[183, 100] - plain[183, 100]).max(), 2)

    def test_it_stays_inside_the_cutout_and_leaves_its_alpha(self):
        alpha = np.zeros((300, 200))
        alpha[:, :100] = 255
        cutout = np.dstack([_paper(), alpha])
        out, cut = stickers.sticker_pngs(_png(_paper(), "RGB"), _png(cutout, "RGBA"), PLACED)
        np.testing.assert_array_equal(_read(cut)[..., 3], alpha)
        np.testing.assert_array_equal(_read(out)[:, 100:], 240)
        np.testing.assert_array_equal(_read(cut)[:, :100, :3], _read(out)[:, :100])
        self.assertTrue((_read(out)[:, :100] != 240).any())


class ArgumentsTest(unittest.TestCase):
    def test_the_position_is_enough(self):
        self.assertEqual(sticker_arguments({"position": [0.4, 0.6]}), {
            "sticker": "rabbit", "position": [0.4, 0.6], "height": 0.13,
            "angle": 0.0, "curve": 0.0, "white_band": True})

    def test_a_bad_value_is_named(self):
        for key, value in (("sticker", "cat"), ("position", [2, 0]), ("height", 0),
                           ("angle", 200), ("curve", 1.5), ("white_band", "yes"),
                           ("colour", "#fff")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                sticker_arguments({"position": [0.5, 0.5], key: value})
        with self.assertRaisesRegex(ValueError, "position"):
            sticker_arguments({})


class StickerTest(unittest.TestCase):
    def run_on(self, parameters, assets):
        management = ManagementFake({"drw": (parameters, assets)})
        with tempfile.TemporaryDirectory() as directory:
            services = services_for(StageServices, management, directory)
            result = sticker("drw", services, placed=PLACED)
        return management, services, result

    def test_a_drawing_gets_a_sticker_and_stays_a_drawing(self):
        management, services, result = self.run_on(DRAWN, {})
        inputs = node(services, "YukariSticker")["inputs"]
        self.assertEqual(json.loads(inputs["placed"]), PLACED)
        self.assertNotIn("cutout", inputs)
        self.assertEqual(result, {"generation_ids": ["out-1"]})
        parameters = management.resolution()["parameters"]
        self.assertEqual(parameters, {"kind": "sticker", "base_generation": "drw", **PLACED})
        self.assertEqual(management.asset_roles(), [])
        self.assertFalse(is_delivered({"kind": "sticker", "parameters": parameters}))
        self.assertFalse(is_cut_redraw(parameters))

    def test_a_cut_redraw_keeps_its_cut_with_the_sticker_on_the_cutout(self):
        management, services, _ = self.run_on(CUT, CUT_ASSETS)
        self.assertIn("cutout", node(services, "YukariSticker")["inputs"])
        uploaded = {call[3][0]["role"]: call[3] for call in management.calls
                    if call[0] == "POST" and call[1].endswith("/assets")}
        self.assertEqual(set(uploaded), set(CUT_ASSETS))
        parameters = management.resolution()["parameters"]
        self.assertEqual((parameters["cut"], parameters["matte"]), (True, "rmbg3"))
        self.assertTrue(is_cut_redraw(parameters))

    def test_a_transparent_drawing_is_refused(self):
        clear = _png(np.zeros((8, 8, 4)), "RGBA")
        with mock.patch.object(ManagementFake, "fetch_generation_image", lambda *_: clear), \
                self.assertRaisesRegex(SystemExit, "透明"):
            self.run_on(DRAWN, {})

    def test_a_delivered_picture_or_a_lost_cut_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "納品前"):
            self.run_on({"kind": "deliver", "base_generation": "raw"}, {})
        with self.assertRaisesRegex(SystemExit, "切り抜き"):
            self.run_on(CUT, {"cutout": b"cutout-png"})


class StickerSourceTest(unittest.TestCase):
    """A sticker on a cut redraw is taken by the steps after it as that redraw is."""

    def management(self):
        return ManagementFake({
            "stk": ({"kind": "sticker", "base_generation": "cr", **PLACED,
                     "cut": True, "matte": "rmbg3"}, {
                "cutout": _png(np.full((8, 8, 4), 255), "RGBA"), "alpha": b"alpha-png",
                "depth": b"depth-png",
                "cut": json.dumps(current_cut("rmbg3")).encode()}),
            "plain": ({"kind": "sticker", "base_generation": "raw", **PLACED}, {})})

    def test_it_is_staged_as_a_transparent_figure_with_no_outline(self):
        with tempfile.TemporaryDirectory() as directory:
            services = services_for(StageServices, self.management(), directory)
            stage("stk", services, backdrop="dots", inherit_shadow=True)
            self.assertEqual(node(services, "YukariStage")["inputs"]["shadow_from"], "")
            with self.assertRaisesRegex(SystemExit, "切り抜いた描き直し"):
                stage("plain", services, backdrop="dots")

    def test_it_is_blurred_by_the_depth_it_carried(self):
        with tempfile.TemporaryDirectory() as directory:
            services = services_for(DofServices, self.management(), directory)
            dof("stk", services, focus=(0.5, 0.5), f_number=2.8,
                scope={"figure": True, "outline": True, "backdrop": False})
        self.assertIn(b"depth-png", uploaded_data(services))


if __name__ == "__main__":
    unittest.main()
