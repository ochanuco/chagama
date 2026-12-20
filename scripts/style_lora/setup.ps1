# sd-scripts in its own venv over ComfyUI's embedded Python, so torch stays ComfyUI's.
param([string]$Root = "D:\lora-train")
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "..\worker\common.ps1")
$uv = (Get-Command uv).Source
$repo = Join-Path $Root "sd-scripts"
if (-not (Test-Path "$repo\.git")) { git clone https://github.com/kohya-ss/sd-scripts.git $repo }
git -C $repo fetch origin
git -C $repo checkout 88ff6b5391e89822d0463df8769591273d0d28b1
& $uv venv --clear --python $EmbeddedPython --system-site-packages "$Root\venv"
$vpy = "$Root\venv\Scripts\python.exe"
# The embedded Python keeps its packages out of a venv's system site.
Set-Content -Encoding ASCII "$Root\venv\Lib\site-packages\comfy_torch.pth" (Join-Path $PortableRoot "python_embeded\Lib\site-packages")
Push-Location $repo
& $uv pip install --python $vpy -r requirements.txt --excludes (Join-Path $PSScriptRoot "excludes.txt")
Pop-Location
& $vpy -c "import torch, accelerate, transformers, bitsandbytes; print('ok', torch.__version__, torch.cuda.is_available())"
