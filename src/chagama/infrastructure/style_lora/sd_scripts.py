"""The sd-scripts command that trains the style LoRA, and the dataset config it reads."""

from __future__ import annotations

from pathlib import Path

BASE_MODEL = "diffusion_models/silvermoon-v2.3.safetensors"
TEXT_ENCODER = "text_encoders/qwen_3_06b_base.safetensors"
VAE = "vae/qwen_image_vae.safetensors"

# The same settings go into the version record, so what was trained is
# readable from the record alone.
HYPERPARAMETERS = {
    "save_model_as": "safetensors", "save_precision": "bf16",
    "network_module": "networks.lora_anima", "network_dim": 16, "network_alpha": 2,
    "learning_rate": "1e-4", "optimizer_type": "AdamW8bit", "lr_scheduler": "constant",
    "timestep_sampling": "sigmoid", "discrete_flow_shift": 1.0,
    "save_every_n_epochs": 2, "sample_every_n_epochs": 2, "sample_sampler": "euler",
    "seed": 42, "mixed_precision": "bf16", "blocks_to_swap": 16,
    "max_data_loader_n_workers": 2,
}
FLAGS = (
    "network_train_unet_only", "gradient_checkpointing",
    "cache_latents", "cache_latents_to_disk",
    "cache_text_encoder_outputs", "cache_text_encoder_outputs_to_disk",
    "qwen_image_vae_2d", "persistent_data_loader_workers",
)
# Bucket steps of 32 let a 896x1440 draft train at its own size.
DATASET = {"resolution": 1152, "batch_size": 1, "min_bucket_reso": 512,
           "max_bucket_reso": 2048, "bucket_reso_steps": 32, "num_repeats": 2}


def dataset_toml(image_dir: Path) -> str:
    return f"""[general]
caption_extension = ".txt"
shuffle_caption = false
keep_tokens = 0

[[datasets]]
resolution = {DATASET["resolution"]}
batch_size = {DATASET["batch_size"]}
enable_bucket = true
min_bucket_reso = {DATASET["min_bucket_reso"]}
max_bucket_reso = {DATASET["max_bucket_reso"]}
bucket_reso_steps = {DATASET["bucket_reso_steps"]}

  [[datasets.subsets]]
  image_dir = '{image_dir}'
  num_repeats = {DATASET["num_repeats"]}
"""


def train_argv(*, python: Path, models_dir: Path, dataset_config: Path, output_dir: Path,
               output_name: str, logging_dir: Path, sample_prompts: Path, epochs: int,
               parent_weights: Path | None) -> list[str]:
    argv = [str(python), "-m", "accelerate.commands.launch",
            "--num_cpu_threads_per_process", "1", "anima_train_network.py",
            f"--pretrained_model_name_or_path={models_dir / BASE_MODEL}",
            f"--qwen3={models_dir / TEXT_ENCODER}",
            f"--vae={models_dir / VAE}",
            f"--dataset_config={dataset_config}",
            f"--output_dir={output_dir}", f"--output_name={output_name}",
            f"--logging_dir={logging_dir}",
            f"--sample_prompts={sample_prompts}",
            f"--max_train_epochs={epochs}"]
    argv += [f"--{key}={value}" for key, value in HYPERPARAMETERS.items()]
    argv += [f"--{flag}" for flag in FLAGS]
    if parent_weights is not None:
        argv.append(f"--network_weights={parent_weights}")
    return argv
