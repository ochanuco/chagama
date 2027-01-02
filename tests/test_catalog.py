"""Tests for the published recipe catalog.

All collaborators are fakes or pure functions: this suite never opens a
network socket.
"""

from __future__ import annotations

import base64
import io
import re
import tomllib
import unittest
from pathlib import Path

from PIL import Image

from chagama.application.catalog import build_catalog, publish_catalog
from chagama.application.generate import validate_request
from chagama.application.request_options import (
    _KNOWN_DELIVER_OPTIONS,
    deliver_arguments,
    redraw_arguments,
)
from chagama.domain.anima.drawing import MODEL_LORAS
from chagama.domain.anima.loras import PATCH_LORAS
from chagama.domain.generation.fingerprint import prompt_fingerprint
from chagama.domain.recipes import RECIPES
from chagama.domain.generation.patches import (
    LORAS_TARGETS,
    NUMBER_TARGETS,
    STRING_TARGETS,
    TARGET_KINDS,
    TEXT_TARGETS,
    parse_patches,
)
from chagama.domain.yukari.backdrop_style import LABELS as BACKDROP_LABELS
from chagama.domain.yukari.delivery_style import BACKDROP_PREVIEWS, FRAME_PAPER
from chagama.infrastructure.comfyui.anima_graph import POSE_ADAPTER
from chagama.infrastructure.imaging.backdrops import PATTERNS as BACKDROP_PATTERNS

REPO_ROOT = Path(__file__).resolve().parent.parent

GIT = {"commit": "abc123", "branch": "dev/catalog-publish", "dirty": False}

_DIAL_WORD = re.compile(r"^[a-z][a-z0-9-]*$")

# scope -> the real option/target keys a dial in that scope may name.
_DIAL_SCOPE_KEYS = {
    "patches": set(NUMBER_TARGETS),
}


def _request(recipe: str, parameters: dict) -> dict:
    return {
        "schema_version": 1,
        "request": {"count": 1, "instruction": "test"},
        "generation": {"recipe": recipe, "parameters": parameters},
        "semantic": {"summary": "test arm"},
    }


# One legal dummy value per KNOWN_PARAMETERS key, used to probe whether
# validate_request accepts or rejects it for a given recipe.
_DUMMY_VALUES = {
    "quality": "full",
    "hires": 1024, "denoise": 0.5, "costume": "default",
    "arm": "a", "expression": "doya",
    "legwear": "sheer-gloss", "legwear_state": "removing",
    "angle": "from_below,dutch", "framing": "full",
}


class BuildCatalogTest(unittest.TestCase):
    def test_schema_version_and_git_metadata(self):
        catalog = build_catalog(GIT)
        self.assertEqual(catalog["schema_version"], 3)
        self.assertEqual(catalog["git_commit"], "abc123")
        self.assertEqual(catalog["git_branch"], "dev/catalog-publish")
        self.assertIs(catalog["git_dirty"], False)
        self.assertIn("generated_at", catalog)

    def test_is_pure_and_takes_no_io(self):
        # Calling twice must not raise and must agree on everything but the
        # timestamp -- build_catalog does no I/O of its own.
        first = build_catalog(GIT)
        second = build_catalog(GIT)
        first.pop("generated_at")
        second.pop("generated_at")
        self.assertEqual(first, second)

    def test_every_recipe_has_every_pose_with_non_empty_prompts_and_canvas(self):
        catalog = build_catalog(GIT)
        names = {recipe["name"] for recipe in catalog["recipes"]}
        self.assertEqual(names, set(RECIPES))
        for recipe in catalog["recipes"]:
            self.assertTrue(recipe["poses"], recipe["name"])
            for pose in recipe["poses"]:
                with self.subTest(recipe=recipe["name"], pose=pose["name"]):
                    self.assertTrue(pose["positive"])
                    self.assertTrue(pose["negative"])
                    canvas = pose["canvas"]
                    self.assertEqual(len(canvas), 2)
                    for side in canvas:
                        self.assertIsInstance(side, int)
                        self.assertGreater(side, 0)

    def test_pose_fingerprint_matches_what_the_worker_reports(self):
        catalog = build_catalog(GIT)
        for recipe in catalog["recipes"]:
            for pose in recipe["poses"]:
                with self.subTest(recipe=recipe["name"], pose=pose["name"]):
                    spec = RECIPES[recipe["name"]].recipe.render_spec(
                        pose["name"], 0, "fingerprint")
                    self.assertEqual(
                        pose["fingerprint"],
                        prompt_fingerprint(recipe["name"], pose["name"],
                                           spec.prompts.positive, spec.prompts.negative))

    def test_yukari_poses_carry_an_expression(self):
        catalog = build_catalog(GIT)
        by_name = {recipe["name"]: recipe for recipe in catalog["recipes"]}
        for pose in by_name["yukari"]["poses"]:
            self.assertIn("expression", pose)
            self.assertIsInstance(pose["expression"], str)

    def test_yukari_recipe_lists_its_expressions(self):
        catalog = build_catalog(GIT)
        by_name = {recipe["name"]: recipe for recipe in catalog["recipes"]}
        self.assertIn("expressions", by_name["yukari"])

    def test_only_yukari_offers_a_choice_of_quality(self):
        by_name = {recipe["name"]: recipe for recipe in build_catalog(GIT)["recipes"]}
        self.assertEqual(by_name["yukari"]["qualities"], ["turbo", "full", "silvermoon"])
        self.assertEqual(list(by_name["yukari"]["quality_labels"]),
                         by_name["yukari"]["qualities"])
        self.assertEqual(by_name["akari"]["quality_labels"], {})
        self.assertEqual(by_name["yukari"]["model_loras"],
                         ["Anima-Gem-2.9B-Turbo-LoRA.safetensors"])
        self.assertEqual(by_name["akari"]["qualities"], ["turbo"])
        self.assertIn("quality", by_name["akari"]["parameters"]["rejected"])

    def test_an_unknown_quality_is_refused_before_it_renders(self):
        for bad in ("best", ["full"], None):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                validate_request(_request("yukari", {"pose": "bust", "quality": bad}))

    def test_recipe_parameters_agree_with_validate_request(self):
        catalog = build_catalog(GIT)
        for recipe in catalog["recipes"]:
            name = recipe["name"]
            pose = recipe["poses"][0]["name"]
            for key in recipe["parameters"]["rejected"]:
                with self.subTest(recipe=name, key=key, expect="rejected"):
                    request = _request(
                        name, {"pose": pose, key: _DUMMY_VALUES[key]})
                    with self.assertRaises(SystemExit):
                        validate_request(request)
            for key in recipe["parameters"]["allowed"]:
                if key == "pose":
                    continue
                with self.subTest(recipe=name, key=key, expect="allowed"):
                    request = _request(
                        name, {"pose": pose, key: _DUMMY_VALUES[key]})
                    validate_request(request)  # must not raise

    def test_patches_block_lists_every_target(self):
        catalog = build_catalog(GIT)
        patches = catalog["patches"]
        self.assertEqual(set(patches["text"]["targets"]), set(TEXT_TARGETS))
        self.assertEqual(set(patches["number"]), set(NUMBER_TARGETS))
        self.assertEqual(set(patches["string"]), set(STRING_TARGETS))
        for target in NUMBER_TARGETS:
            self.assertEqual(patches["number"][target]["op"], "set")
            self.assertIsInstance(patches["number"][target]["constraints"], str)
        for target in STRING_TARGETS:
            self.assertEqual(patches["string"][target]["op"], "set")
            self.assertIsNone(patches["string"][target]["values"])

    def test_patches_block_lists_exactly_the_targets_parse_patches_accepts(self):
        patches = build_catalog(GIT)["patches"]
        published = {
            **dict.fromkeys(patches["text"]["targets"], "text"),
            **{target: kind for kind in ("number", "string", "loras")
               for target in patches[kind]},
            **dict.fromkeys(patches["pose"], "pose"),
        }
        self.assertEqual(published, TARGET_KINDS)
        self.assertEqual(set(patches["loras"]), set(LORAS_TARGETS))
        part_target = patches["text"]["part_target"].replace("<part>", "costume")
        for target in [*published, part_target]:
            with self.subTest(target=target):
                with self.assertRaises(ValueError) as caught:
                    parse_patches([{"target": target, "op": "no-such-op",
                                    "reason": "r"}])
                self.assertNotIn("unknown target", str(caught.exception))

    def test_published_loras_are_values_parse_patches_accepts(self):
        for target, spec in build_catalog(GIT)["patches"]["loras"].items():
            strengths = spec["strength"].values()
            values = [spec["example"], *filter(None, spec["defaults"].values()),
                      *([[lora["name"], strength]] for lora in spec["available"]
                        for strength in strengths)]
            for value in values:
                with self.subTest(target=target, value=value):
                    parse_patches([{"target": target, "op": spec["op"],
                                    "value": value, "reason": "r"}])

    def test_published_loras_cover_each_recipe_default(self):
        spec = build_catalog(GIT)["patches"]["loras"]["render.loras"]
        self.assertEqual(set(spec["defaults"]), set(RECIPES))
        names = {lora["name"] for lora in spec["available"]}
        for recipe, loras in spec["defaults"].items():
            with self.subTest(recipe=recipe):
                self.assertLessEqual({name for name, _ in loras}, names)

    def test_published_loras_are_the_ones_the_manifest_installs(self):
        manifest = tomllib.loads(
            (REPO_ROOT / "manifests" / "worker-models.toml").read_text("utf-8"))
        installed = {model["dest"].removeprefix("loras/")
                     for model in manifest["model"]
                     if model["dest"].startswith("loras/")}
        self.assertEqual(set(PATCH_LORAS),
                         installed - set(MODEL_LORAS) - {POSE_ADAPTER})

    def test_patches_block_text_ops_are_the_keys_each_op_requires(self):
        ops = build_catalog(GIT)["patches"]["text"]["ops"]
        for op, keys in ops.items():
            complete = {"target": "prompt.positive", "op": op, "reason": "r",
                        **{key: "x" for key in keys}}
            with self.subTest(op=op):
                parse_patches([complete])  # must not raise
            for key in [*keys, "reason"]:
                for broken in ({k: v for k, v in complete.items() if k != key},
                               {**complete, key: ""}):
                    with self.subTest(op=op, key=key, patch=broken):
                        with self.assertRaises(ValueError):
                            parse_patches([broken])
            for key in {"value", "old"} - set(keys):
                with self.subTest(op=op, extra=key):
                    with self.assertRaises(ValueError):
                        parse_patches([{**complete, key: "x"}])

    def test_patches_block_carries_the_part_target_and_identity_override(self):
        catalog = build_catalog(GIT)
        patches = catalog["patches"]
        self.assertEqual(patches["text"]["part_target"], "prompt.positive.<part>")
        self.assertIn("identity_override", patches["overrides"])
        self.assertTrue(patches["overrides"]["identity_override"])

    def test_yukari_publishes_legwear_state_words_and_pose_defaults(self):
        catalog = build_catalog(GIT)
        by_name = {recipe["name"]: recipe for recipe in catalog["recipes"]}
        yukari = by_name["yukari"]
        self.assertEqual(set(yukari["legwear_state"]), {"worn", "removing", "off"})
        by_pose = {pose["name"]: pose for pose in yukari["poses"]}
        self.assertEqual(by_pose["stand"]["legwear_state"], "worn")
        self.assertIsNone(by_pose["bust"]["legwear_state"])

    def test_yukari_publishes_angle_words_and_framings(self):
        catalog = build_catalog(GIT)
        by_name = {recipe["name"]: recipe for recipe in catalog["recipes"]}
        yukari = by_name["yukari"]
        self.assertIn("from_below", yukari["angles"])
        self.assertIn("full", yukari["framings"])
        by_pose = {pose["name"]: pose for pose in yukari["poses"]}
        self.assertEqual(by_pose["bust"]["framing"], "bust")

    def test_yukari_publishes_japanese_labels(self):
        catalog = build_catalog(GIT)
        yukari = {recipe["name"]: recipe for recipe in catalog["recipes"]}["yukari"]
        self.assertEqual(set(yukari["angle_labels"]), set(yukari["angles"]))
        self.assertEqual(set(yukari["framing_labels"]), set(yukari["framings"]))
        self.assertEqual(yukari["angle_labels"]["from_below"], "あおり")
        for pose in yukari["poses"]:
            with self.subTest(pose=pose["name"]):
                self.assertTrue(pose["label"])

    def test_yukari_poses_carry_parts_that_join_into_positive(self):
        catalog = build_catalog(GIT)
        by_name = {recipe["name"]: recipe for recipe in catalog["recipes"]}
        for pose in by_name["yukari"]["poses"]:
            with self.subTest(pose=pose["name"]):
                self.assertIn("parts", pose)
                self.assertTrue(pose["parts"])
                for part in pose["parts"]:
                    self.assertEqual(set(part), {"name", "text"})
                joined = "".join(part["text"] for part in pose["parts"])
                self.assertEqual(joined, pose["positive"])

    def test_yukari_publishes_the_persona_as_a_base_pose_not_a_look(self):
        catalog = build_catalog(GIT)
        yukari = {recipe["name"]: recipe for recipe in catalog["recipes"]}["yukari"]
        base = yukari["base_pose"]
        self.assertEqual(base["name"], "yukari_persona")
        self.assertNotIn(base["name"], [pose["name"] for pose in yukari["poses"]])
        self.assertEqual([part["name"] for part in base["parts"]], yukari["parts"])
        self.assertEqual("".join(part["text"] for part in base["parts"]), base["positive"])
        blank = {part["name"] for part in base["parts"] if not part["text"]}
        self.assertTrue({"framing_tags", "action", "mood", "gesture"} <= blank)
        width, height = base["canvas"]
        self.assertEqual((width % 8, height % 8), (0, 0))

    def test_recipe_level_parts_and_identity_tags(self):
        catalog = build_catalog(GIT)
        by_name = {recipe["name"]: recipe for recipe in catalog["recipes"]}
        self.assertEqual(
            by_name["yukari"]["parts"],
            ["quality", "count", "character", "series", "artist", "identity",
             "eye_base", "eye_quality", "framing_tags",
             "leg_display", "body_build", "action", "mouth", "mood",
             "gesture", "nails", "costume", "legwear", "cutout", "face", "style"])
        self.assertEqual(
            by_name["yukari"]["part_groups"],
            {"quality": ["quality", "count"],
             "identity": ["character", "series", "artist", "identity"],
             "pose": ["action"], "mouth": ["mouth"], "mood": ["mood"],
             "eyes": ["eye_base", "eye_quality"], "gesture": ["gesture"], "nails": ["nails"],
             "costume": ["costume", "legwear"],
             "scene": ["framing_tags", "leg_display"],
             "body": ["body_build"], "background": ["cutout"],
             "face": ["face"], "style": ["style"]})
        tags = by_name["yukari"]["identity_tags"]
        self.assertTrue(tags)
        self.assertEqual(tags, sorted(set(tags)))
        for tag in tags:
            self.assertNotIn("(", tag)
            self.assertNotIn(":", tag)


class DialsTest(unittest.TestCase):
    def test_every_recipe_publishes_a_dials_block(self):
        catalog = build_catalog(GIT)
        for recipe in catalog["recipes"]:
            with self.subTest(recipe=recipe["name"]):
                self.assertIn("dials", recipe)
                self.assertLessEqual(set(recipe["dials"]), set(_DIAL_SCOPE_KEYS))

    def test_yukari_dial_scopes(self):
        catalog = build_catalog(GIT)
        by_name = {recipe["name"]: recipe for recipe in catalog["recipes"]}
        self.assertEqual(set(by_name["yukari"]["dials"]),
                         {"patches"})

    def test_dial_keys_are_real_option_keys_of_their_scope(self):
        catalog = build_catalog(GIT)
        for recipe in catalog["recipes"]:
            for scope, options in recipe["dials"].items():
                with self.subTest(recipe=recipe["name"], scope=scope):
                    self.assertLessEqual(set(options), _DIAL_SCOPE_KEYS[scope])

    def test_dial_words_match_the_naming_pattern(self):
        catalog = build_catalog(GIT)
        for recipe in catalog["recipes"]:
            for scope, options in recipe["dials"].items():
                for key, words in options.items():
                    for word in words:
                        with self.subTest(
                                recipe=recipe["name"], scope=scope, key=key, word=word):
                            self.assertRegex(word, _DIAL_WORD)

    def test_dial_values_satisfy_their_option_s_own_range(self):
        # Runs each dial value through the exact validator its option uses at
        # request time -- a value out of range raises there, same as a
        # caller-supplied number out of range would.
        catalog = build_catalog(GIT)
        for recipe in catalog["recipes"]:
            for scope, options in recipe["dials"].items():
                for key, words in options.items():
                    for word in words:
                        with self.subTest(
                                recipe=recipe["name"], scope=scope, key=key, word=word):
                            if scope == "redraw":
                                redraw_arguments(
                                    {"method": "canvas", key: word}, options)
                            else:
                                parse_patches(
                                    [{"target": key, "op": "set", "value": word,
                                      "reason": "catalog pin"}],
                                    options)


class DeliverSectionTest(unittest.TestCase):
    def section(self, recipe: str = "yukari") -> dict:
        by_name = {recipe["name"]: recipe for recipe in build_catalog(GIT)["recipes"]}
        return by_name[recipe]["deliver"]

    def test_defaults_are_the_delivery_recipe_and_valid_options(self):
        defaults = self.section()["defaults"]
        self.assertEqual(defaults, {"stroke_light": "n", "outline_style": "extruded",
                                    "shadow_length": 1.0,
                                    "backdrop": "dots", "matte": "rmbg3",
                                    "saturation": 1.0})
        self.assertIn(defaults["matte"], self.section()["matte"])
        self.assertEqual(self.section()["white_band"], {"color": "#ffffff", "width": 0.3})
        self.assertLessEqual(set(defaults), _KNOWN_DELIVER_OPTIONS)
        deliver_arguments(defaults)

    def test_publishes_the_outline_choices_with_each_recipes_own_among_them(self):
        for recipe in ("yukari", "akari"):
            with self.subTest(recipe):
                section = self.section(recipe)
                self.assertIn(section["defaults"]["shadow_length"], section["shadow_length"])
                colours = [colour["color"] for colour in section["outline_colors"]]
                self.assertIn(section["outlines"]["default"][-1]["color"], colours)
                self.assertEqual(len(set(colours)), len(colours))

    def test_publishes_the_saturation_range_the_figure_is_compressed_with(self):
        saturation = self.section()["saturation"]
        self.assertEqual((saturation["min"], saturation["max"], saturation["default"]),
                         (0.0, 1.0, 1.0))
        self.assertIsInstance(saturation["help"], str)

    def test_publishes_the_outline_default_and_limits_without_a_dof(self):
        section = self.section()
        self.assertEqual(section["outlines"], {
            "default": [{"color": "#ffffff", "width": 0.8},
                        {"color": "#815f82", "width": 1.04}],
            "max_count": 6, "max_width": 5})
        self.assertNotIn("dof", section)
        self.assertNotIn("dof", section["defaults"])
        self.assertNotIn("outlines", section["defaults"])

    def test_each_recipe_publishes_its_own_outline_default(self):
        self.assertEqual(self.section("akari")["outlines"]["default"],
                         [{"color": "#ffffff", "width": 0.8},
                          {"color": "#f48e00", "width": 1.04}])

    def test_publishes_the_lens_section_at_the_catalog_root(self):
        lens = build_catalog(GIT)["lens"]
        self.assertEqual(lens["strength"], {"min": -1.0, "max": 1.0, "default": 0.7})
        self.assertEqual(lens["center"]["default"], [0.5, 0.5])
        self.assertIsInstance(lens["center"]["help"], str)
        self.assertEqual(lens["shape"], {"values": ["fisheye", "sphere"],
                                         "default": "fisheye"})
        self.assertEqual((lens["radius"]["min"], lens["radius"]["max"],
                          lens["radius"]["default"]), (0.05, 1.0, 0.3))

    def test_publishes_the_stickers_with_both_pictures_and_the_ranges(self):
        section = build_catalog(GIT)["sticker"]
        self.assertEqual([entry["name"] for entry in section["stickers"]], ["rabbit"])
        for key in ("image", "image_white_band"):
            self.assertTrue(section["stickers"][0][key].startswith("data:image/png;base64,"))
        self.assertEqual(set(section["height"]), {"min", "max", "default"})
        self.assertEqual((section["curve"]["min"], section["curve"]["max"]), (-1.0, 1.0))

    def test_publishes_the_saturation_section_at_the_catalog_root(self):
        saturation = build_catalog(GIT)["saturation"]
        self.assertEqual(saturation["strength"], {"min": 0.0, "max": 1.0, "default": 1.0})
        self.assertIn("refused", saturation["help"])

    def test_publishes_the_photo_section_at_the_catalog_root(self):
        photo = build_catalog(GIT)["photo"]
        self.assertEqual((photo["place"]["default"], photo["place"]["max_y"]),
                         ([0.5, 0.95], 1.5))
        self.assertEqual((photo["height"]["min"], photo["height"]["max"],
                          photo["height"]["default"]), (0.05, 1.5, 0.7))
        self.assertIsNone(photo["stand_at"]["default"])
        self.assertEqual(photo["focus"]["default"], "subject")
        self.assertEqual((photo["bokeh"]["min"], photo["bokeh"]["max"],
                          photo["bokeh"]["default"]), (0.0, 1.0, 0.0))
        self.assertEqual((photo["tilt"]["min"], photo["tilt"]["max"],
                          photo["tilt"]["default"]), (-1.0, 1.0, 0.0))
        self.assertEqual(photo["f_number"]["default"], 2.8)
        self.assertEqual(photo["focal_length"]["default"], "85mm")
        self.assertIn("85mm", photo["focal_length"]["values"])

    def test_publishes_the_dof_section_at_the_catalog_root(self):
        dof = build_catalog(GIT)["dof"]
        self.assertEqual(dof["f_number"], {
            "min": 1.4, "max": 22, "default": 2.8,
            "stops": [1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2, 3.5, 4.0, 4.5,
                      5.0, 5.6, 6.3, 7.1, 8.0, 9.0, 10.0, 11.0, 13.0, 14.0,
                      16.0, 18.0, 20.0, 22.0]})
        self.assertEqual(dof["scope"],
                         {"figure": True, "outline": True, "backdrop": True})
        self.assertEqual(dof["viewfinder"],
                         {"values": ["off", "on", "both"], "default": "off"})
        self.assertIsInstance(dof["focus"], str)
        self.assertEqual(dof["guide_radius_per_f"], 0.0417)

    def test_publishes_the_stroke_choices_and_solid_backdrop(self):
        section = self.section()
        self.assertEqual(section["stroke_light"],
                         ["even", "n", "ne", "e", "se", "s", "sw", "w", "nw"])
        self.assertEqual(section["backdrop_color"], "#ffffff")


class StageFrameTest(unittest.TestCase):
    def test_each_recipe_publishes_its_frame_colours(self):
        catalog = build_catalog(GIT)
        frames = {recipe["name"]: recipe["stage"]["frame"] for recipe in catalog["recipes"]}
        shared = catalog["stage"]["frame"]
        self.assertEqual(frames["yukari"], {"line": shared["line"], "rim": shared["rim"]})
        self.assertEqual(frames["akari"], {
            "line": {**shared["line"], "color": "#56321a"},
            "rim": {**shared["rim"], "color": "#33200f"}})


class BackdropsBlockTest(unittest.TestCase):
    def test_each_recipe_publishes_thumbnails_in_its_own_palette(self):
        catalog = build_catalog(GIT)
        by_name = {recipe["name"]: recipe["deliver"]["backdrops"]
                   for recipe in catalog["recipes"]}
        self.assertEqual([{key: value for key, value in entry.items() if key != "previews"}
                          for entry in by_name["yukari"]], catalog["backdrops"])
        for yukari, akari in zip(by_name["yukari"], by_name["akari"], strict=True):
            with self.subTest(name=yukari["name"]):
                self.assertEqual((akari["name"], akari["label"]),
                                 (yukari["name"], yukari["label"]))
                self.assertNotEqual(akari["thumbnail"], yukari["thumbnail"])

    def test_a_recipes_day_patterns_carry_previews_and_every_pattern_a_listed_set(self):
        for recipe in build_catalog(GIT)["recipes"]:
            sets = recipe["deliver"]["backdrop_sets"]
            names = [group["name"] for group in sets]
            self.assertEqual({entry["set"] for entry in recipe["deliver"]["backdrops"]},
                             set(names))
            self.assertEqual(len(names), len(set(names)))
            frame = recipe["stage"]["frame"]
            for group in sets:
                with self.subTest(recipe=recipe["name"], set=group["name"]):
                    self.assertEqual(group["lines"][0], {"line": frame["line"]["color"],
                                                         "rim": frame["rim"]["color"]})
                    self.assertEqual(group["papers"][0], FRAME_PAPER)
            for entry in recipe["deliver"]["backdrops"]:
                with self.subTest(recipe=recipe["name"], name=entry["name"]):
                    self.assertRegex(entry["paper"], r"^#[0-9a-f]{6}$")
                    self.assertEqual("previews" in entry, not entry["night"])
                    if not entry["night"]:
                        self.assertEqual(set(entry["previews"]), set(BACKDROP_PREVIEWS))
                        for uri in entry["previews"].values():
                            self.assertTrue(uri.startswith("data:image/webp;base64,"))

    def test_lists_every_pattern_in_registry_order_then_its_night_variant(self):
        catalog = build_catalog(GIT)
        backdrops = catalog["backdrops"]
        self.assertEqual([entry["name"] for entry in backdrops],
                         [*BACKDROP_PATTERNS, *(f"{name}-night" for name in BACKDROP_PATTERNS
                                                if not name.endswith("-cream"))])
        for entry in backdrops:
            with self.subTest(name=entry["name"]):
                self.assertEqual(set(entry), {"name", "label", "night", "set", "paper", "thumbnail"})
                base = entry["name"].removesuffix("-night")
                self.assertEqual(entry["night"], entry["name"] != base)
                self.assertEqual(entry["label"],
                                 BACKDROP_LABELS[base] + ("（夜）" if entry["night"] else ""))
                self.assertTrue(entry["thumbnail"].startswith("data:image/png;base64,"))
                raw = base64.b64decode(entry["thumbnail"].split(",", 1)[1])
                image = Image.open(io.BytesIO(raw))
                self.assertEqual(image.format, "PNG")
                self.assertEqual(image.size, (120, 192))


class PublishCatalogTest(unittest.TestCase):
    def test_puts_the_given_document_to_the_branchs_catalog_path(self):
        calls = []

        class ManagementFake:
            def put_catalog(self, recipe_ref, catalog):
                calls.append((recipe_ref, catalog))
                return {"ok": True}

        document = {"schema_version": 1}
        response = publish_catalog(ManagementFake(), GIT, catalog=document)
        self.assertEqual(response, {"ok": True})
        self.assertEqual(calls, [("dev/catalog-publish", document)])

    def test_builds_the_document_itself_when_none_is_given(self):
        calls = []

        class ManagementFake:
            def put_catalog(self, recipe_ref, catalog):
                calls.append((recipe_ref, catalog))
                return {}

        publish_catalog(ManagementFake(), GIT)
        self.assertEqual(len(calls), 1)
        recipe_ref, catalog = calls[0]
        self.assertEqual(recipe_ref, "dev/catalog-publish")
        self.assertEqual(catalog["git_branch"], "dev/catalog-publish")


class RedrawSectionTest(unittest.TestCase):
    def test_the_redraw_section_publishes_the_hires_defaults(self):
        redraw = build_catalog(GIT)["recipes"][0]["redraw"]
        self.assertEqual(set(redraw), {"defaults"})
        self.assertEqual(set(redraw["defaults"]), {"hires"})
        self.assertEqual(set(redraw["defaults"]["hires"]), {"hires_denoise"})

    def test_only_the_current_request_kinds_are_published(self):
        recipe = build_catalog(GIT)["recipes"][0]
        self.assertIn("deliver", recipe)
        self.assertIn("redraw", recipe)
        self.assertNotIn("finalize", recipe)


if __name__ == "__main__":
    unittest.main()
