"""Paths and model ids. Override with environment variables; nothing here is secret."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("PRECOG_ROOT", Path(__file__).resolve().parent.parent))
DATA = Path(os.environ.get("PRECOG_DATA", ROOT.parent / "data"))  # working data lives outside the git checkout
TASKS = ROOT / "tasks" / "tasks.jsonl"

SDXL_CKPT = Path(os.environ.get(
    "PRECOG_SDXL_CKPT", r"C:\Users\penum\Documents\ComfyUI\models\checkpoints\sd_xl_base_1.0.safetensors"))

DETECTOR_ID = os.environ.get("PRECOG_DETECTOR", "google/owlv2-base-patch16-ensemble")
VLM_ID = os.environ.get("PRECOG_VLM", "Qwen/Qwen2.5-VL-7B-Instruct")
