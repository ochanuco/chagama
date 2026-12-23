"""A Gem draft is finished by SilvermoonMix; any other draft by its own model."""

from __future__ import annotations

import unittest

from chagama.application.generate import request_graph
from chagama.domain.akari.recipe import RECIPE as AKARI
from chagama.domain.anima.style import MODEL
from chagama.domain.generation.patches import apply_patches, parse_patches
from chagama.domain.yukari.recipe import render_spec
from chagama.infrastructure.comfyui import anima_graph
from chagama.infrastructure.comfyui.base_graph import base_roles, hires_graph

GEM = "anima-gem-2.9b-v3.safetensors"
STYLE = ("yukari-style-20261221.safetensors", 0.4)
TURBO = ("Anima-Gem-2.9B-Turbo-LoRA.safetensors", 0.6)


def chain(graph, ref):
    """The model file and the LoRAs in load order behind `ref`."""
    loras = []
    while graph[ref[0]]["class_type"] == "LoraLoaderModelOnly":
        inputs = graph[ref[0]]["inputs"]
        loras.insert(0, (inputs["lora_name"], inputs["strength_model"]))
        ref = inputs["model"]
    return graph[ref[0]]["inputs"]["unet_name"], loras


def second_pass(graph):
    (upscale,) = [k for k, n in graph.items() if n["class_type"] == "LatentUpscale"]
    (sampler,) = [n["inputs"] for n in graph.values()
                  if n["inputs"].get("latent_image") == [upscale, 0]]
    return sampler


def redrawn(graph):
    return hires_graph(graph, base_roles(graph), 1280 * 2048, 0.45, "p")


class FinishTest(unittest.TestCase):
    def assert_finished_by_silvermoon(self, graph):
        sampler = second_pass(graph)
        self.assertEqual(chain(graph, sampler["model"]), (MODEL, [STYLE]))
        self.assertEqual(
            {key: sampler[key] for key in ("steps", "cfg", "sampler_name", "scheduler")},
            {"steps": 10, "cfg": 1.0, "sampler_name": "euler", "scheduler": "normal"})

    def test_a_redraw_of_either_quality_is_finished_by_silvermoon(self):
        for quality, loras in (("turbo", [STYLE, TURBO]), ("full", [STYLE])):
            with self.subTest(quality=quality):
                draft = anima_graph.build_graph(render_spec("gao", 7, "p", quality=quality))
                self.assertEqual(chain(draft, draft["3"]["inputs"]["model"]), (GEM, loras))
                result = redrawn(draft)
                self.assert_finished_by_silvermoon(result)
                self.assertEqual(second_pass(result)["denoise"], 0.45)
                self.assertEqual(second_pass(result)["seed"], 7)
                self.assertEqual(chain(result, result["3"]["inputs"]["model"]), (GEM, loras))

    def test_a_request_with_hires_is_finished_by_silvermoon(self):
        graph = anima_graph.build_graph(render_spec("bust", 7, "p", hires=2048))
        self.assert_finished_by_silvermoon(graph)

    def test_a_posed_draft_is_finished_without_the_adapter(self):
        pose = {"target": "render.pose", "op": "set", "reason": "r",
                "value": {"points": [[0.5, 0.5, 0.9]] * 133, "aspect": 0.5, "strength": 1.0}}
        spec = apply_patches(render_spec("coffee", 7, "p"), parse_patches([pose]))
        self.assert_finished_by_silvermoon(redrawn(anima_graph.build_graph(spec)))

    def test_a_silvermoon_draft_keeps_its_own_model_and_settings(self):
        draft = anima_graph.build_graph(AKARI.render_spec("bust", 7, "p"))
        sampler = second_pass(redrawn(draft))
        self.assertEqual(sampler["model"], draft["3"]["inputs"]["model"])
        self.assertEqual((sampler["steps"], sampler["cfg"]), (10, 2.0))

    def test_silvermoon_draws_and_redraws_yukari_on_its_own_settings(self):
        draft = anima_graph.build_graph(render_spec("gao", 7, "p", quality="silvermoon"))
        self.assertEqual(chain(draft, draft["3"]["inputs"]["model"]), (MODEL, [STYLE]))
        sampler = second_pass(redrawn(draft))
        self.assertEqual(chain(draft, sampler["model"]), (MODEL, [STYLE]))
        self.assertEqual((sampler["steps"], sampler["cfg"], sampler["scheduler"]),
                         (10, 2.0, "normal"))

    def test_the_quality_parameter_reaches_the_spec(self):
        spec = request_graph(
            {"recipe": "yukari", "parameters": {"pose": "bust", "quality": "full"}},
            7, "p", render_spec, lambda spec: spec)
        self.assertEqual((spec.steps, spec.model_loras), (30, ()))


if __name__ == "__main__":
    unittest.main()
