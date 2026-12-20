# Train the style LoRA on non-Turbo SilvermoonMix 2.9B from the pictures dataset.py put in $Root\dataset.
param(
    [string]$Root = "D:\lora-train",
    [Parameter(Mandatory)][string]$Name,
    [int]$Epochs = 10
)
$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "..\worker\common.ps1")
$models = Join-Path $ComfyDir "models"
$vpy = "$Root\venv\Scripts\python.exe"
$out = "$Root\out-$Name"
# Bucket steps of 32 let a 896x1440 draft train at its own size.
@"
[general]
caption_extension = ".txt"
shuffle_caption = false
keep_tokens = 0

[[datasets]]
resolution = 1152
batch_size = 1
enable_bucket = true
min_bucket_reso = 512
max_bucket_reso = 2048
bucket_reso_steps = 32

  [[datasets.subsets]]
  image_dir = '$Root\dataset'
  num_repeats = 2
"@ | Set-Content -Encoding UTF8 "$Root\dataset-$Name.toml"
Set-Location "$Root\sd-scripts"
& $vpy -m accelerate.commands.launch --num_cpu_threads_per_process 1 anima_train_network.py `
  --pretrained_model_name_or_path="$models\diffusion_models\silvermoon-v2.3.safetensors" `
  --qwen3="$models\text_encoders\qwen_3_06b_base.safetensors" `
  --vae="$models\vae\qwen_image_vae.safetensors" `
  --dataset_config="$Root\dataset-$Name.toml" `
  --output_dir=$out --output_name=$Name `
  --save_model_as=safetensors --save_precision=bf16 `
  --network_module=networks.lora_anima --network_dim=16 --network_alpha=2 `
  --network_train_unet_only `
  --learning_rate=1e-4 --optimizer_type=AdamW8bit --lr_scheduler=constant `
  --timestep_sampling=sigmoid --discrete_flow_shift=1.0 `
  --max_train_epochs=$Epochs --save_every_n_epochs=2 --sample_every_n_epochs=2 `
  --sample_prompts=(Join-Path $PSScriptRoot "sample-prompts.txt") --sample_sampler=euler --seed=42 `
  --mixed_precision=bf16 --gradient_checkpointing --blocks_to_swap=16 `
  --cache_latents --cache_latents_to_disk --cache_text_encoder_outputs --cache_text_encoder_outputs_to_disk `
  --qwen_image_vae_2d `
  --max_data_loader_n_workers=2 --persistent_data_loader_workers `
  --logging_dir="$Root\logs-$Name" 2>&1 | Out-File -Encoding utf8 "$Root\train-$Name.log"
"exit $LASTEXITCODE"
