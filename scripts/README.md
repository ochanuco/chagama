# Script surface

`scripts/` is not the application layer. The only public application entry
point is:

```bash
uv run chagama --help
```

The Python package under `src/chagama/` owns the generation workflows,
Yukari domain, external adapters, and CLI wiring. Files here are grouped by why
they still need to exist:

- `delivery_check.py`, `palette_check.py`, `prompt_lint.py` — contract and
  request checks.
- `repin.py`, `glitch.py` — manual image utilities.
- `atlas.py` — where things are, without reading them.
- `worker/*.ps1`, `fetch-models-windows.ps1` — GPU box setup and deploy.
- `worker_models.py` — the Hugging Face and Civitai models in
  `manifests/worker-models.toml`, fetched onto the GPU box by the
  `fetch worker models` workflow.
- `style_lora/` — training yukari's style LoRA: the training set from
  chimera (`dataset.py`, run on the Mac) and sd-scripts on the GPU box
  (`setup.ps1`, `upload.py`); see `docs/findings/style-lora.md`.
- `pixal3d_run.py` — a chimera turnaround sheet through the core Pixal3D
  multi-view graph into a GLB, run on the GPU box by the `pixal3d` workflow.

If a script starts coordinating a recorded batch, it belongs in
`application/` behind `chagama`; if it expresses Yukari policy, it
belongs in `domain/yukari/`.
