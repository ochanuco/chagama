from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from chagama.application.train import (
    ProcessResult,
    TrainPaths,
    TrainServices,
    file_sha256,
    parse_payload,
    train,
)
from chagama.domain.yukari.prompt_style import STYLE_LORA
from chagama.infrastructure.style_lora import sd_scripts

TOKEN = "hf_write_secret"
PARENT_BYTES = b"parent-weights"
PARENT_SHA = hashlib.sha256(PARENT_BYTES).hexdigest()


def payload(**changes) -> dict:
    base = {"lora": "yukari-style", "name": "yukari-style-20261221", "mode": "scratch",
            "parent": None, "generation_ids": ["g1", "g2"], "epochs": 3}
    return {**base, **changes}


def incremental() -> dict:
    return payload(mode="incremental",
                   parent={"request_id": "req-parent", "name": "yukari-style-v2"})


def row(body: dict, attempt: int = 1) -> dict:
    return {"id": "req-1", "kind": "train", "payload": body, "attempt": attempt,
            "recipe_ref": "production"}


class Management:
    def __init__(self, fail_comparison_for: str | None = None):
        self.calls: list[tuple] = []
        self.fail_comparison_for = fail_comparison_for
        self.posted = 0

    def request(self, method, path, body=None, multipart=None):
        self.calls.append((method, path, body))
        if path == "/api/v1/requests/req-parent":
            return {"kind": "train", "status": "done", "result": {
                "name": "yukari-style-v2", "hf_repo": "ochanuco/yukari-style",
                "hf_branch": "main", "hf_revision": "c5db85b", "sha256": PARENT_SHA}}
        if path.startswith("/api/v1/generations/"):
            gid = path.rsplit("/", 1)[1]
            return {"short_id": f"s-{gid}",
                    "request": {"prompt": "(@artist:1.2), 1girl, (jitome:1.1), solo"}}
        if method == "POST":
            if self.fail_comparison_for and self.fail_comparison_for in body["idempotency_key"]:
                raise SystemExit("503")
            self.posted += 1
            return {"id": f"cmp-{self.posted}"}
        raise AssertionError(path)


class Rig:
    def __init__(self, directory: Path, *, management=None, train_exit=0, write_weights=True,
                 import_ok=True, tokens=True, upload_ok=True):
        self.root = directory / "lora-train"
        self.comfy = directory / "portable" / "ComfyUI"
        self.config = directory / "config"
        self.scripts = directory / "scripts"
        self.paths = TrainPaths(self.root, self.comfy, self.config, self.scripts)
        self.management = management or Management()
        self.runs: list[tuple[list[str], dict]] = []
        self.downloads: list[tuple] = []
        self.events: list[str] = []
        self.train_exit = train_exit
        self.write_weights = write_weights
        self.import_ok = import_ok
        self.upload_ok = upload_ok
        self.emitted: list[str] = []
        self.config.mkdir(parents=True)
        if tokens:
            (self.config / "hf-write-token").write_text(TOKEN + "\n")
            (self.config / "hf-token").write_text("hf_read\n")
        for path in (self.paths.python, self.paths.sd_scripts / "anima_train_network.py",
                     self.paths.sample_prompts, self.paths.upload_script,
                     self.paths.models / sd_scripts.BASE_MODEL,
                     self.paths.models / sd_scripts.TEXT_ENCODER,
                     self.paths.models / sd_scripts.VAE):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")

    def services(self) -> TrainServices:
        return TrainServices(
            management=self.management, fetch_image=lambda short_id: b"png-" + short_id.encode(),
            free_comfyui=lambda: self.events.append("free"), run_process=self.run_process,
            download=self.download, paths=self.paths, emit=self.emitted.append,
            sleep=lambda seconds: self.events.append("sleep"))

    def download(self, url, destination, token):
        self.downloads.append((url, token))
        destination.write_bytes(PARENT_BYTES)

    def run_process(self, argv, *, cwd=None, env=None, log=None):
        self.runs.append((argv, {"cwd": cwd, "env": env, "log": log}))
        if "-c" in argv:
            return ProcessResult(0 if self.import_ok else 1)
        if "anima_train_network.py" in argv:
            self.events.append("train")
            output = Path(next(a for a in argv if a.startswith("--output_dir=")).split("=", 1)[1])
            if self.write_weights:
                output.mkdir(parents=True, exist_ok=True)
                (output / next(a for a in argv if a.startswith("--output_name=")).split("=", 1)[1]
                 ).with_suffix(".safetensors").write_bytes(b"trained")
            log.write_text("step 1\nboom\n")
            return ProcessResult(self.train_exit)
        self.events.append("upload")
        if not self.upload_ok:
            return ProcessResult(1, f"error with {TOKEN}")
        return ProcessResult(0, 'noise\n{"oid": "abc1234567890"}\n')

    def train_calls(self):
        return [argv for argv, _ in self.runs if "anima_train_network.py" in argv]


class PayloadTest(unittest.TestCase):
    def test_a_valid_payload_parses(self):
        job = parse_payload(incremental())
        self.assertEqual((job.mode, job.epochs, job.generation_ids), ("incremental", 3, ("g1", "g2")))

    def test_bad_payloads_are_refused(self):
        for changes in ({"lora": "other"}, {"name": "Yukari_1"}, {"name": "-x"},
                        {"mode": "full"}, {"mode": "incremental", "parent": None},
                        {"generation_ids": []}, {"generation_ids": ["a", "a"]},
                        {"epochs": 0}, {"epochs": 101}, {"epochs": True}, {"epochs": "4"}):
            with self.subTest(changes=changes), self.assertRaises(SystemExit):
                parse_payload(payload(**changes))


class TrainTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def test_preflight_failures_stop_before_the_gpu(self):
        cases = {"no write token": dict(tokens=False), "no huggingface_hub": dict(import_ok=False)}
        for label, options in cases.items():
            with self.subTest(label):
                rig = Rig(self.directory / label.replace(" ", "-"), **options)
                with self.assertRaises(SystemExit):
                    train(row(payload()), rig.services())
                self.assertNotIn("free", rig.events)
                self.assertEqual(rig.train_calls(), [])

    def test_a_missing_model_stops_before_the_gpu(self):
        rig = Rig(self.directory)
        (rig.paths.models / sd_scripts.VAE).unlink()
        with self.assertRaisesRegex(SystemExit, "qwen_image_vae"):
            train(row(payload()), rig.services())
        self.assertNotIn("free", rig.events)

    def test_scratch_has_no_network_weights_and_incremental_has(self):
        rig = Rig(self.directory / "a")
        train(row(payload()), rig.services())
        self.assertFalse(any(a.startswith("--network_weights") for a in rig.train_calls()[0]))
        self.assertIn("--max_train_epochs=3", rig.train_calls()[0])

        rig = Rig(self.directory / "b")
        local = rig.paths.loras / "yukari-style-v2.safetensors"
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(PARENT_BYTES)
        train(row(incremental()), rig.services())
        self.assertIn(f"--network_weights={local}", rig.train_calls()[0])
        self.assertEqual(rig.downloads, [])

    def test_a_parent_without_a_matching_local_file_is_downloaded(self):
        rig = Rig(self.directory)
        stale = rig.paths.loras / "yukari-style-v2.safetensors"
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_bytes(b"something else")
        train(row(incremental()), rig.services())
        self.assertEqual(rig.downloads, [(
            "https://huggingface.co/ochanuco/yukari-style/resolve/c5db85b/"
            "yukari-style-v2.safetensors", "hf_read")])
        weights = [a for a in rig.train_calls()[0] if a.startswith("--network_weights=")][0]
        self.assertIn("attempt-1", weights)

    def test_a_download_with_the_wrong_sha_fails_before_the_gpu(self):
        rig = Rig(self.directory)
        rig.download = lambda url, destination, token: destination.write_bytes(b"corrupt")
        with self.assertRaisesRegex(SystemExit, "different sha256"):
            train(row(incremental()), rig.services())
        self.assertNotIn("free", rig.events)

    def test_failed_training_names_the_run_dir_and_log(self):
        for options in (dict(train_exit=1), dict(write_weights=False)):
            with self.subTest(options=options):
                rig = Rig(self.directory / str(sorted(options)), **options)
                with self.assertRaises(SystemExit) as caught:
                    train(row(payload(), attempt=2), rig.services())
                self.assertIn("attempt-2", str(caught.exception))
                self.assertIn("boom", str(caught.exception))
                self.assertNotIn("upload", rig.events)

    def test_the_result_and_the_order_of_work(self):
        rig = Rig(self.directory)
        result = train(row(payload()), rig.services())
        weights = rig.root / "runs" / "yukari-style-20261221" / "attempt-1" / "out" / (
            "yukari-style-20261221.safetensors")
        self.assertEqual(result["name"], "yukari-style-20261221")
        self.assertEqual(result["hf_repo"], "ochanuco/yukari-style")
        self.assertEqual(result["hf_branch"], "nightly")
        self.assertEqual(result["hf_revision"], "abc1234567890")
        self.assertEqual(result["sha256"], file_sha256(weights))
        self.assertEqual(rig.events, ["free", "sleep", "train", "upload"])
        installed = rig.paths.loras / "yukari-style-20261221.safetensors"
        self.assertEqual(installed.read_bytes(), b"trained")
        record = json.loads(weights.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual((record["epochs"], record["sha256"], record["request_id"]),
                         (3, result["sha256"], "req-1"))
        self.assertTrue((weights.parents[1] / "dataset" / "s-g1.png").is_file())
        self.assertEqual((weights.parents[1] / "dataset" / "s-g1.txt").read_text(), "1girl, jitome, solo")

    def test_comparison_covers_three_poses_for_both_loras(self):
        rig = Rig(self.directory)
        result = train(row(payload()), rig.services())
        self.assertEqual(len(result["comparison_request_ids"]), 6)
        posts = [body for method, _, body in rig.management.calls if method == "POST"]
        seen = {(post["payload"]["generation"]["parameters"]["pose"],
                 post["payload"]["generation"]["patches"][0]["value"][0][0]) for post in posts}
        files = {"yukari-style-20261221.safetensors", STYLE_LORA[0]}
        self.assertEqual(seen, {(pose, file) for pose in ("anyo", "bust", "stand") for file in files})
        self.assertEqual({post["payload"]["generation"]["patches"][0]["value"][0][1] for post in posts}, {0.7})
        self.assertTrue(all(post["created_by"] == "system" and post["recipe_ref"] == "production"
                            for post in posts))
        self.assertEqual(len({post["idempotency_key"] for post in posts}), 6)

    def test_one_failed_comparison_keeps_the_trained_version(self):
        rig = Rig(self.directory, management=Management(fail_comparison_for="compare:bust"))
        result = train(row(payload()), rig.services())
        self.assertEqual(len(result["comparison_request_ids"]), 4)
        self.assertEqual(result["hf_revision"], "abc1234567890")

    def test_the_write_token_only_travels_in_the_environment(self):
        rig = Rig(self.directory)
        train(row(payload()), rig.services())
        for argv, options in rig.runs:
            self.assertFalse(any(TOKEN in arg for arg in argv))
        upload = [(argv, options) for argv, options in rig.runs
                  if str(rig.paths.upload_script) in argv][0]
        self.assertEqual(upload[1]["env"], {"HF_TOKEN": TOKEN})
        self.assertFalse(any(TOKEN in line for line in rig.emitted))

    def test_an_upload_failure_is_retried_and_never_echoes_the_token(self):
        rig = Rig(self.directory, upload_ok=False)
        with self.assertRaises(SystemExit) as caught:
            train(row(payload()), rig.services())
        self.assertNotIn(TOKEN, str(caught.exception))
        self.assertEqual(rig.events.count("upload"), 3)


class SdScriptsTest(unittest.TestCase):
    def test_the_command_carries_the_recorded_settings(self):
        argv = sd_scripts.train_argv(
            python=Path("py"), models_dir=Path("models"), dataset_config=Path("d.toml"),
            output_dir=Path("out"), output_name="n", logging_dir=Path("logs"),
            sample_prompts=Path("s.txt"), epochs=4, parent_weights=None)
        for expected in ("--network_dim=16", "--network_alpha=2", "--learning_rate=1e-4",
                         "--blocks_to_swap=16", "--seed=42", "--qwen_image_vae_2d",
                         "--max_train_epochs=4", "--cache_text_encoder_outputs_to_disk"):
            self.assertIn(expected, argv)
        self.assertIn("resolution = 1152", sd_scripts.dataset_toml(Path("x")))
