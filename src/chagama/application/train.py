"""The `train` kind: train the style LoRA with sd-scripts, publish it, queue its comparison.

The worker runs the trainer in a separate process, because sd-scripts keeps its own
venv, and holds the claim thread until it exits; the heartbeat thread keeps
the request alive meanwhile. A restart kills the process, so `release_claims`
fails the request instead of queueing it for a rerun from epoch 0.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ..domain.style_lora.caption import caption, positive
from ..domain.yukari.prompt_style import STYLE_LORA
from ..infrastructure.style_lora import sd_scripts
from .generate import validate_request
from .reference import FREE_SETTLE_SECONDS
from .worker_channels import Management

LORA = "yukari-style"
HF_ORG = "ochanuco"
HF_BRANCH = "nightly"
NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")
MODES = ("incremental", "scratch")
UPLOAD_ATTEMPTS = 3
UPLOAD_RETRY_SECONDS = 30.0
COMPARISON_STRENGTH = 0.7
# The three poses the style is judged on, each at its own seed.
COMPARISON_DRAWS = (("anyo", 20260926), ("bust", 7), ("stand", 141414141))
LOG_TAIL_LINES = 20


@dataclass(frozen=True)
class TrainPaths:
    root: Path
    comfy_dir: Path
    config: Path
    scripts: Path

    @property
    def python(self) -> Path:
        return self.root / "venv" / "Scripts" / "python.exe"

    @property
    def sd_scripts(self) -> Path:
        return self.root / "sd-scripts"

    @property
    def models(self) -> Path:
        return self.comfy_dir / "models"

    @property
    def loras(self) -> Path:
        return self.models / "loras"

    @property
    def write_token(self) -> Path:
        return self.config / "hf-write-token"

    @property
    def read_token(self) -> Path:
        return self.config / "hf-token"

    @property
    def sample_prompts(self) -> Path:
        return self.scripts / "sample-prompts.txt"

    @property
    def upload_script(self) -> Path:
        return self.scripts / "upload.py"


@dataclass(frozen=True)
class ProcessResult:
    code: int
    output: str = ""


@dataclass(frozen=True)
class TrainServices:
    management: Management
    fetch_image: Callable[[str], bytes]
    free_comfyui: Callable[[], None]
    # Runs argv to its end; with `log`, output goes to that file and `output` stays empty.
    run_process: Callable[..., ProcessResult]
    download: Callable[[str, Path, str], None]
    paths: TrainPaths
    emit: Callable[[str], None] = print
    sleep: Callable[[float], None] = time.sleep


@dataclass(frozen=True)
class Job:
    lora: str
    name: str
    mode: str
    parent: Mapping | None
    generation_ids: tuple[str, ...]
    epochs: int


def parse_payload(payload: Mapping) -> Job:
    lora, name, mode = payload.get("lora"), payload.get("name"), payload.get("mode")
    if lora != LORA:
        raise SystemExit(f"train payload.lora must be {LORA!r}, got {lora!r}")
    if not isinstance(name, str) or not NAME.match(name):
        raise SystemExit(f"train payload.name must match {NAME.pattern}, got {name!r}")
    if mode not in MODES:
        raise SystemExit(f"train payload.mode must be one of {MODES}, got {mode!r}")
    parent = payload.get("parent")
    if mode == "incremental":
        if (not isinstance(parent, Mapping) or not isinstance(parent.get("request_id"), str)
                or not isinstance(parent.get("name"), str)):
            raise SystemExit("train payload.parent {request_id, name} is required for incremental")
    else:
        parent = None
    ids = payload.get("generation_ids")
    if (not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids)
            or len(set(ids)) != len(ids)):
        raise SystemExit("train payload.generation_ids must be a non-empty list of unique ids")
    epochs = payload.get("epochs")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or not 1 <= epochs <= 100:
        raise SystemExit(f"train payload.epochs must be an integer in 1..100, got {epochs!r}")
    return Job(lora, name, mode, parent, tuple(ids), epochs)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_token(path: Path, what: str) -> str:
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError:
        token = ""
    if not token:
        raise SystemExit(f"{what} not found or empty: {path}")
    return token


def _resolve_parent(job: Job, run_dir: Path, services: TrainServices) -> Path:
    paths = services.paths
    source = services.management.request("GET", f"/api/v1/requests/{job.parent['request_id']}") or {}
    result = source.get("result") or {}
    if source.get("kind") != "train" or source.get("status") != "done":
        raise SystemExit(f"parent request {job.parent['request_id']} is not a done train")
    parent_name, sha = result.get("name"), result.get("sha256")
    if parent_name != job.parent["name"] or not sha:
        raise SystemExit(f"parent request does not carry {job.parent['name']!r}")
    local = paths.loras / f"{parent_name}.safetensors"
    if local.is_file() and file_sha256(local) == sha:
        return local
    url = (f"https://huggingface.co/{result['hf_repo']}/resolve/"
           f"{result['hf_revision']}/{parent_name}.safetensors")
    fetched = run_dir / f"parent-{parent_name}.safetensors"
    services.emit(f"train: downloading parent {parent_name}")
    services.download(url, fetched, _read_token(paths.read_token, "hf-token"))
    if file_sha256(fetched) != sha:
        raise SystemExit(f"parent {parent_name} downloaded with a different sha256")
    return fetched


def preflight(job: Job, run_dir: Path, services: TrainServices) -> Path | None:
    """Everything that can be found missing without the GPU; returns the parent weights."""
    paths = services.paths
    _read_token(paths.write_token, "hf-write-token")
    required = [paths.python, paths.sd_scripts / "anima_train_network.py", paths.sample_prompts,
                paths.upload_script, paths.models / sd_scripts.BASE_MODEL,
                paths.models / sd_scripts.TEXT_ENCODER, paths.models / sd_scripts.VAE]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("train preflight: missing " + ", ".join(missing))
    probe = services.run_process([str(paths.python), "-c", "import huggingface_hub"])
    if probe.code != 0:
        raise SystemExit("train preflight: the training venv cannot import huggingface_hub")
    if job.mode == "incremental":
        return _resolve_parent(job, run_dir, services)
    return None


def build_dataset(job: Job, directory: Path, services: TrainServices) -> None:
    directory.mkdir(parents=True, exist_ok=True)

    def one(generation_id: str) -> None:
        record = services.management.request("GET", f"/api/v1/generations/{generation_id}")
        short_id = record["short_id"]
        (directory / f"{short_id}.png").write_bytes(services.fetch_image(short_id))
        (directory / f"{short_id}.txt").write_text(caption(positive(record)), encoding="utf-8")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, job.generation_ids))


def _tail(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(no log)"
    return "\n".join(lines[-LOG_TAIL_LINES:])


def _train(job: Job, run_dir: Path, parent: Path | None, services: TrainServices) -> Path:
    paths = services.paths
    toml = run_dir / "dataset.toml"
    toml.write_text(sd_scripts.dataset_toml(run_dir / "dataset"), encoding="utf-8")
    argv = sd_scripts.train_argv(
        python=paths.python, models_dir=paths.models, dataset_config=toml,
        output_dir=run_dir / "out", output_name=job.name, logging_dir=run_dir / "logs",
        sample_prompts=paths.sample_prompts, epochs=job.epochs, parent_weights=parent)
    log = run_dir / "train.log"
    services.emit(f"train {job.name}: {job.mode}, {job.epochs} epochs, "
                  f"{len(job.generation_ids)} pictures, log {log}")
    result = services.run_process(argv, cwd=paths.sd_scripts, log=log)
    weights = run_dir / "out" / f"{job.name}.safetensors"
    if result.code != 0 or not weights.is_file():
        raise SystemExit(f"training failed (exit {result.code}, run dir {run_dir}); "
                         f"log tail:\n{_tail(log)}")
    return weights


def _version_record(job: Job, request_id: str, sha256: str) -> dict:
    return {
        "name": job.name, "lora": job.lora, "mode": job.mode, "parent": job.parent,
        "generation_ids": list(job.generation_ids), "epochs": job.epochs,
        "request_id": request_id, "sha256": sha256,
        "base_model": Path(sd_scripts.BASE_MODEL).name,
        "settings": {**sd_scripts.HYPERPARAMETERS, "flags": list(sd_scripts.FLAGS),
                     "dataset": sd_scripts.DATASET},
    }


def _upload(job: Job, files: Sequence[Path], services: TrainServices) -> str:
    paths = services.paths
    token = _read_token(paths.write_token, "hf-write-token")
    argv = [str(paths.python), str(paths.upload_script), "--repo", f"{HF_ORG}/{job.lora}",
            "--branch", HF_BRANCH, "--message", f"{job.name}", *map(str, files)]
    problem = ""
    for attempt in range(1, UPLOAD_ATTEMPTS + 1):
        result = services.run_process(argv, env={"HF_TOKEN": token})
        lines = [line for line in result.output.splitlines() if line.startswith("{")]
        if result.code == 0 and lines:
            return json.loads(lines[-1])["oid"]
        problem = result.output.replace(token, "***")[-1000:]
        services.emit(f"train {job.name}: upload attempt {attempt} failed")
        if attempt < UPLOAD_ATTEMPTS:
            services.sleep(UPLOAD_RETRY_SECONDS)
    raise SystemExit(f"upload to Hugging Face failed: {problem}")


def _install(weights: Path, name: str, services: TrainServices) -> str:
    target = services.paths.loras / f"{name}.safetensors"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(weights, target)
    return target.name


def comparison_body(pose: str, seed: int, lora_file: str, name: str) -> dict:
    return {
        "schema_version": 1,
        "request": {"instruction": f"{name} の比較: {pose}", "count": 1, "seeds": [seed]},
        "generation": {
            "recipe": "yukari", "parameters": {"pose": pose},
            "patches": [{"target": "render.loras", "op": "set",
                         "value": [[lora_file, COMPARISON_STRENGTH]],
                         "reason": f"{name} の学習結果の比較"}]},
        "semantic": {"summary": (
            f"{name} の学習の比較。{pose}、seed {seed}、画風 LoRA は {lora_file} を "
            f"{COMPARISON_STRENGTH} で掛ける。")},
    }


def queue_comparison(job: Job, row: Mapping, new_file: str, services: TrainServices) -> list[str]:
    """The comparison draws; one failed POST is logged and the rest still go."""
    ids: list[str] = []
    for lora_file in dict.fromkeys((new_file, STYLE_LORA[0])):
        for pose, seed in COMPARISON_DRAWS:
            try:
                body = comparison_body(pose, seed, lora_file, job.name)
                validate_request(body)
                queued = {"kind": "generate", "created_by": "system",
                          "idempotency_key": f"train:{row['id']}:compare:{pose}:{lora_file}",
                          "payload": body}
                if row.get("recipe_ref"):
                    queued["recipe_ref"] = row["recipe_ref"]
                created = services.management.request("POST", "/api/v1/requests", queued)
                ids.append(created["id"])
            except (SystemExit, Exception) as error:
                services.emit(f"train {job.name}: comparison {pose} {lora_file} not queued: {error}")
    return ids


def train(row: Mapping, services: TrainServices) -> dict:
    job = parse_payload(row.get("payload") or {})
    attempt = row.get("attempt") or 1
    run_dir = services.paths.root / "runs" / job.name / f"attempt-{attempt}"
    run_dir.mkdir(parents=True, exist_ok=True)
    parent = preflight(job, run_dir, services)
    build_dataset(job, run_dir / "dataset", services)
    services.free_comfyui()
    services.sleep(FREE_SETTLE_SECONDS)
    weights = _train(job, run_dir, parent, services)
    sha256 = file_sha256(weights)
    record = weights.with_suffix(".json")
    record.write_text(json.dumps(_version_record(job, row["id"], sha256), indent=2,
                                 ensure_ascii=False), encoding="utf-8")
    revision = _upload(job, (weights, record), services)
    new_file = _install(weights, job.name, services)
    ids = queue_comparison(job, row, new_file, services)
    services.emit(f"train {job.name}: published {revision[:10]}, {len(ids)} comparison requests")
    return {"name": job.name, "hf_repo": f"{HF_ORG}/{job.lora}", "hf_branch": HF_BRANCH,
            "hf_revision": revision, "sha256": sha256, "comparison_request_ids": ids}
