"""The worker's composition root: wires a `WorkServices` from concrete adapters.

Shared by `interfaces/cli.py`'s `work` command and `comfy_nodes/yukari_worker`
(same claim loop inside ComfyUI's own process), so the wiring is written once.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import urllib.request
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

from ..application.deliver import DeliverServices
from ..application.dof import DofServices
from ..application.lens import LensServices
from ..application.photo import PhotoServices
from ..application.stage import StageServices
from ..application.train import ProcessResult, TrainPaths, TrainServices
from ..application.redraw import RedrawServices
from ..application.reference import ReferenceServices
from ..application.generate import GenerateServices, request_graph
from ..application.work import WorkServices, work
from ..domain.generation.fingerprint import prompt_fingerprint
from ..domain.generation.prompt_lint import conflicts
from ..domain.recipes import RECIPES as RECIPE_ENTRIES
from ..infrastructure.chimera.client import USER_AGENT, ChimeraClient
from ..infrastructure.comfyui.anima_graph import build_graph as anima_build_graph
from ..infrastructure.comfyui.client import ComfyUIClient
from ..infrastructure.comfyui.progress import ProgressFeed
from ..infrastructure.comfyui.timings import AttemptTimings, EnvCollector
from ..infrastructure.imaging.delivery import graph_from_png_or_none, image_size
from ..infrastructure.imaging.palette import summarize
from ..infrastructure.notifications.discord import DiscordNotifier
from ..infrastructure.persistence.run_state import JsonRunState
from ..infrastructure.locations import config_dir, data_dir
from ..infrastructure.repository import discover_repository, git_metadata, release_info
from ..infrastructure.worker_status import status_writer

# deploy writes this file to ask for a drain and waits for it to go; the
# worker removes it as its last act.
DRAIN_FILE = "worker/drain"

# Must track the `work` subparser's own defaults in interfaces/cli.py by
# hand -- no single source both can read.
DEFAULT_KINDS = ("generate", "redraw", "deliver", "dof", "lens", "photo", "stage",
                 "trail", "lighting", "saturation", "sticker", "reference",
                 "reference_render", "train")


def default_worker_id() -> str:
    """Identify one worker process without conflating co-located workers."""
    return f"{socket.gethostname()}:{os.getpid()}"


# `generation.recipe` -> (RenderSpec builder, ComfyUI graph builder).
RECIPES = {
    name: (entry.recipe.render_spec, anima_build_graph)
    for name, entry in RECIPE_ENTRIES.items()
}

# `generation.recipe` -> its identity_tags(pose, costume, expression) function.
IDENTITY_TAGS = {
    name: entry.recipe.identity_tags for name, entry in RECIPE_ENTRIES.items()
}


def _build_generation_graph(generation: dict, seed: int, prefix: str) -> dict:
    if generation.get("graph"):
        return request_graph(generation, seed, prefix, None, None)
    spec_builder, encode = RECIPES[generation["recipe"]]
    return request_graph(generation, seed, prefix, spec_builder, encode)


def _identity_tags(recipe: str, pose: str, costume: str | None,
                   expression: str | None = None) -> frozenset[str] | None:
    fn = IDENTITY_TAGS.get(recipe)
    if fn is None:
        return None
    return fn(pose, costume, expression)


def _pose_fingerprint(recipe: str, pose: str) -> str | None:
    if recipe not in RECIPES:
        return None
    spec_builder, _ = RECIPES[recipe]
    # Fixed at the default costume: an override is a legitimate request-time
    # choice, so folding it in would make it indistinguishable from drift.
    spec = spec_builder(pose, 0, "fingerprint")
    return prompt_fingerprint(recipe, pose, spec.prompts.positive, spec.prompts.negative)


def build_generate_services(chimera: ChimeraClient, comfyui: ComfyUIClient, notifier: object,
                       repository: Path, repository_metadata) -> GenerateServices:
    return GenerateServices(
        management=chimera,
        comfyui=comfyui,
        state=JsonRunState(),
        notifier=notifier,
        graph_builder=_build_generation_graph,
        git_metadata=repository_metadata,
        conflicts=conflicts,
        output_root=data_dir(repository) / "chimera",
        measure=summarize,
        presets=chimera.get_preset,
        pose_fingerprint=_pose_fingerprint,
        identity_tags=_identity_tags,
    )


def build_redraw_services(chimera: ChimeraClient, comfyui: ComfyUIClient, notifier: object,
                          repository: Path, repository_metadata) -> RedrawServices:
    return RedrawServices(
        management=chimera,
        comfyui=comfyui,
        graph_from_png=graph_from_png_or_none,
        git_metadata=repository_metadata,
        notifier=notifier,
        output_root=data_dir(repository) / "redraw",
    )


def build_deliver_services(chimera: ChimeraClient, comfyui: ComfyUIClient, notifier: object,
                           repository: Path, repository_metadata) -> DeliverServices:
    return DeliverServices(
        management=chimera,
        comfyui=comfyui,
        graph_from_png=graph_from_png_or_none,
        git_metadata=repository_metadata,
        notifier=notifier,
        output_root=data_dir(repository) / "deliver",
        measure=summarize,
    )


def build_dof_services(chimera: ChimeraClient, comfyui: ComfyUIClient, notifier: object,
                       repository: Path, repository_metadata) -> DofServices:
    return DofServices(
        management=chimera,
        comfyui=comfyui,
        git_metadata=repository_metadata,
        notifier=notifier,
        output_root=data_dir(repository) / "dof",
    )


def build_lens_services(chimera: ChimeraClient, comfyui: ComfyUIClient, notifier: object,
                        repository: Path, repository_metadata) -> LensServices:
    return LensServices(
        management=chimera,
        comfyui=comfyui,
        git_metadata=repository_metadata,
        notifier=notifier,
        output_root=data_dir(repository) / "lens",
    )


def build_photo_services(chimera: ChimeraClient, comfyui: ComfyUIClient, notifier: object,
                         repository: Path, repository_metadata) -> PhotoServices:
    return PhotoServices(
        management=chimera,
        comfyui=comfyui,
        git_metadata=repository_metadata,
        notifier=notifier,
        output_root=data_dir(repository) / "photo",
    )


def build_stage_services(chimera: ChimeraClient, comfyui: ComfyUIClient, notifier: object,
                         repository: Path, repository_metadata) -> StageServices:
    return StageServices(
        management=chimera,
        comfyui=comfyui,
        git_metadata=repository_metadata,
        notifier=notifier,
        output_root=data_dir(repository) / "stage",
    )


def build_reference_services(chimera: ChimeraClient, comfyui: ComfyUIClient,
                             repository: Path,
                             emit: Callable[[str], None] = print) -> ReferenceServices:
    def analyze(image: bytes) -> dict:
        from ..infrastructure.reference.env import env_python, run_analysis
        from ..infrastructure.reference.models import models_dir

        return run_analysis(env_python(repository), Path(__file__).resolve().parents[2],
                            image, models_dir=models_dir())

    def rate_image(image: bytes) -> dict:
        from ..infrastructure.imaging.safety import rate_image as rate

        return rate(image)

    return ReferenceServices(
        management=chimera,
        fetch_image=chimera.fetch_reference_image,
        delete_image=chimera.delete_reference_image,
        free_comfyui=comfyui.free,
        analyze=analyze,
        emit=emit,
        rate_image=rate_image,
    )


DEFAULT_TRAIN_ROOT = r"D:\lora-train"


def _run_process(argv: list[str], *, cwd: Path | None = None, env: dict | None = None,
                 log: Path | None = None) -> ProcessResult:
    # ComfyUI's own interpreter settings must not reach the training venv.
    child = {key: value for key, value in os.environ.items()
             if key not in ("PYTHONHOME", "PYTHONPATH")}
    child.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", **(env or {})})
    options = dict(cwd=cwd, env=child, stdin=subprocess.DEVNULL)
    if log is not None:
        with log.open("ab") as out:
            return ProcessResult(subprocess.run(
                argv, stdout=out, stderr=subprocess.STDOUT, **options).returncode)
    done = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", **options)
    return ProcessResult(done.returncode, done.stdout + done.stderr)


def _download(url: str, destination: Path, token: str) -> None:
    request = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT})
    partial = destination.with_name(destination.name + ".part")
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
    partial.replace(destination)


def build_train_services(chimera: ChimeraClient, comfyui: ComfyUIClient, repository: Path,
                         emit: Callable[[str], None] = print) -> TrainServices | None:
    """None on a host whose `worker.json` names no ComfyUI to train beside."""
    config = config_dir(repository)
    try:
        settings = json.loads((config / "worker.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    portable = settings.get("comfyui_portable_root")
    if not portable:
        return None
    paths = TrainPaths(
        root=Path(settings.get("lora_train_root") or DEFAULT_TRAIN_ROOT),
        comfy_dir=Path(portable) / "ComfyUI", config=config,
        scripts=repository / "scripts" / "style_lora")
    return TrainServices(
        management=chimera, fetch_image=chimera.fetch_generation_image,
        free_comfyui=comfyui.free, run_process=_run_process, download=_download,
        paths=paths, emit=emit)


def wire_work_services(chimera: ChimeraClient, comfyui: ComfyUIClient, notifier: object,
                        repository: Path, repository_metadata, *, worker_id: str,
                        kinds: tuple[str, ...], hub: bool = True,
                        emit: Callable[[str], None] = print) -> WorkServices:
    """Assemble a `WorkServices` from already-built adapters.

    Shared by `build_work_services` and `interfaces/cli.py`, which already
    has its own `ChimeraClient`.
    """
    hub_factory = None
    if hub:
        from ..infrastructure.chimera.hub import HubConnection, hub_url

        def hub_factory() -> HubConnection:
            headers = {**chimera.credentials(), "User-Agent": USER_AGENT}
            return HubConnection(hub_url(chimera.base_url), headers).open()

    if comfyui.client_id is None:
        comfyui.client_id = uuid.uuid4().hex

    def progress_factory() -> ProgressFeed:
        return ProgressFeed(comfyui.base_url, client_id=comfyui.client_id).open()

    if comfyui.timings is None:
        comfyui.timings = AttemptTimings(
            env_provider=EnvCollector(comfyui, repository_metadata))

    drain_file = data_dir(repository) / DRAIN_FILE
    release = release_info(repository) or {}
    return WorkServices(
        management=chimera,
        generate_services=build_generate_services(
            chimera, comfyui, notifier, repository, repository_metadata),
        redraw_services=build_redraw_services(
            chimera, comfyui, notifier, repository, repository_metadata),
        deliver_services=build_deliver_services(
            chimera, comfyui, notifier, repository, repository_metadata),
        dof_services=build_dof_services(
            chimera, comfyui, notifier, repository, repository_metadata),
        lens_services=build_lens_services(
            chimera, comfyui, notifier, repository, repository_metadata),
        photo_services=build_photo_services(
            chimera, comfyui, notifier, repository, repository_metadata),
        stage_services=build_stage_services(
            chimera, comfyui, notifier, repository, repository_metadata),
        reference_services=build_reference_services(chimera, comfyui, repository, emit),
        train_services=build_train_services(chimera, comfyui, repository, emit),
        git_metadata=repository_metadata,
        worker_id=worker_id,
        version=release.get("version"),
        commit=release.get("commit"),
        kinds=kinds,
        hub=hub_factory,
        progress_feed=progress_factory,
        timings=comfyui.timings,
        status=status_writer(repository, repository_metadata),
        draining=drain_file.exists,
        drained=lambda: drain_file.unlink(missing_ok=True),
        emit=emit,
        keep_awake=_keep_awake(),
    )


def _keep_awake() -> Callable[[], AbstractContextManager]:
    if sys.platform != "win32":
        return nullcontext
    from ..infrastructure.power import windows

    return windows.keep_awake


def build_work_services(repository: Path, *, worker_id: str,
                        kinds: tuple[str, ...], hub: bool = True,
                        emit: Callable[[str], None] = print) -> WorkServices:
    """Build a complete `WorkServices` from just a repository checkout.

    The entry point for a host with no adapters of its own, such as
    `comfy_nodes/yukari_worker` running inside ComfyUI's process.
    """
    chimera = ChimeraClient(repository)
    comfyui = ComfyUIClient()
    notifier = DiscordNotifier(repository)

    def repository_metadata() -> dict:
        return git_metadata(repository)

    return wire_work_services(
        chimera, comfyui, notifier, repository, repository_metadata,
        worker_id=worker_id, kinds=kinds, hub=hub, emit=emit)


def run(repository: Path | None = None, *, worker_id: str | None = None,
        kinds: tuple[str, ...] | None = None, interval: float = 30,
        hub: bool = True, publish_catalog: bool = True,
        once: bool = False, emit: Callable[[str], None] = print) -> None:
    """Build a `WorkServices` and run the claim loop until stopped."""
    repository = repository or discover_repository()
    services = build_work_services(
        repository,
        worker_id=worker_id or default_worker_id(),
        kinds=kinds or DEFAULT_KINDS,
        hub=hub,
        emit=emit,
    )
    work(services, interval=interval, once=once, publish_catalog=publish_catalog)
