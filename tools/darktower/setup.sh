#!/usr/bin/env bash
# One-time setup of the Precognition worker on DARKTOWER (RTX 3090). Run from DARKSIDE in Git Bash.
# Copies models over the LAN instead of downloading them; installs only the Python packages.
# Layout on DARKTOWER mirrors this PC:  D:\Precognition\{Precognition (code), .venv, data, models, hf}
set -u
HUB="$HOME/.cache/huggingface/hub"
R=darktower
say() { echo "=== $(date '+%T') $*"; }

say "folders"
ssh $R "New-Item -ItemType Directory -Force D:\Precognition\models, D:\Precognition\hf\hub, D:\Precognition\data, D:\Precognition\jobs | Out-Null; 'ok'"

say "venv + packages"
ssh $R "if (-not (Test-Path D:\Precognition\.venv)) { py -3.11 -m venv D:\Precognition\.venv }; D:\Precognition\.venv\Scripts\python.exe -m pip install -q --upgrade pip; D:\Precognition\.venv\Scripts\python.exe -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128; D:\Precognition\.venv\Scripts\python.exe -m pip install -q diffusers transformers accelerate safetensors pydantic pillow numpy pytest omegaconf scikit-learn scipy; D:\Precognition\.venv\Scripts\python.exe -c \"import torch,diffusers,transformers;print(torch.__version__,torch.cuda.is_available(),diffusers.__version__,transformers.__version__)\""

say "SDXL checkpoint (6.9 GB)"
ssh $R "Test-Path D:\Precognition\models\sd_xl_base_1.0.safetensors" | grep -q True || \
  scp -q "/c/Users/penum/Documents/ComfyUI/models/checkpoints/sd_xl_base_1.0.safetensors" $R:D:/Precognition/models/

say "detector (0.6 GB)"
ssh $R "Test-Path D:\Precognition\models\owlv2\model.safetensors" | grep -q True || \
  scp -q -r "$HUB"/models--google--owlv2-base-patch16-ensemble/snapshots/*/ $R:D:/Precognition/models/owlv2

say "VLM judge (16 GB)"
ssh $R "Test-Path D:\Precognition\models\qwen25vl7b\model-00005-of-00005.safetensors" | grep -q True || \
  scp -q -r "$HUB"/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/ $R:D:/Precognition/models/qwen25vl7b

say "small hub caches (tokenizer, SDXL pipeline configs)"
for m in models--openai--clip-vit-large-patch14 models--stabilityai--stable-diffusion-xl-base-1.0; do
  ssh $R "Test-Path D:\Precognition\hf\hub\\$m" | grep -q True || scp -q -r "$HUB/$m" $R:D:/Precognition/hf/hub/
done

say "sizes on DARKTOWER"
ssh $R "Get-ChildItem D:\Precognition\models -Recurse -File | Measure-Object Length -Sum | ForEach-Object { '{0:N1} GB in {1} files' -f (\$_.Sum/1GB), \$_.Count }"
say "setup done"
