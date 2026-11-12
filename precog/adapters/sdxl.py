"""SDXL base 1.0 via diffusers, loaded from the local single-file checkpoint."""
from __future__ import annotations

import hashlib
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .. import config
from ..ablate import TextEncoderAblation
from ..capture import AttnCapture
from ..schemas import CaptureSpec, GenRequest, GenResult


def _file_sha(path) -> str:
    """sha256 of the checkpoint, cached beside the data dir keyed by size+mtime."""
    st = os.stat(path)
    cache = config.DATA / "ckpt_hashes.json"
    key = f"{path}|{st.st_size}|{int(st.st_mtime)}"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    if key not in known:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
        known[key] = h.hexdigest()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known, indent=1))
    return known[key]


class SDXLAdapter:
    name = "sdxl-base-1.0"
    token_limit = 77

    def __init__(self, ckpt=None, device="cuda"):
        self.ckpt = str(ckpt or config.SDXL_CKPT)
        self.device = device
        self.pipe = None
        self._hash = None
        self.ablation_means = None  # set by ablate.compute_means before any mean_ablate request

    def load(self):
        if self.pipe is not None:
            return
        import diffusers
        from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        pipe = StableDiffusionXLPipeline.from_single_file(
            self.ckpt, torch_dtype=torch.float16, use_safetensors=True)
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe.to(self.device)
        self._env = {
            "torch": torch.__version__, "diffusers": diffusers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "dtype": "float16", "noise": "cpu-generator-float32",
        }

    def unload(self):
        self.pipe = None
        torch.cuda.empty_cache()

    def model_hash(self) -> str:
        if self._hash is None:
            self._hash = _file_sha(self.ckpt)
        return self._hash

    def tokenize(self, prompt: str) -> list[str]:
        """Tokens of the prompt without BOS/EOS and without truncation."""
        from transformers import CLIPTokenizer
        if not hasattr(self, "_tok"):
            self._tok = self.pipe.tokenizer if self.pipe is not None else CLIPTokenizer.from_pretrained(
                "openai/clip-vit-large-patch14")
        ids = self._tok(prompt, add_special_tokens=False, truncation=False)["input_ids"]
        return self._tok.convert_ids_to_tokens(ids)

    @torch.no_grad()
    def generate(self, req: GenRequest, store, capture: CaptureSpec | None = None) -> GenResult:
        self.load()
        pipe = self.pipe
        if req.scheduler != "euler":
            raise ValueError("only the euler scheduler is wired up")
        warnings = []
        ntok = len(self.tokenize(req.prompt))
        if ntok > self.token_limit - 2:
            warnings.append(f"prompt is {ntok} tokens; only the first {self.token_limit - 2} reach the model")

        abl = None
        if req.intervention:
            if req.intervention.get("type") != "mean_ablate":
                raise ValueError(f"unsupported intervention {req.intervention}")
            abl = TextEncoderAblation(pipe, req.intervention, self.ablation_means)
        try:
            pe, npe, ppe, nppe = pipe.encode_prompt(
                prompt=req.prompt, negative_prompt=req.negative_prompt or None,
                device=self.device, do_classifier_free_guidance=True)
        finally:
            if abl:
                abl.detach()
        g = torch.Generator("cpu").manual_seed(req.seed)
        latents = torch.randn((1, 4, req.height // 8, req.width // 8), generator=g, dtype=torch.float32)
        latents = latents.to(self.device, dtype=pipe.unet.dtype)

        cap = AttnCapture(pipe.unet, capture) if capture is not None else None
        if cap:
            cap.wrap_scheduler(pipe.scheduler)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            out = pipe(
                prompt_embeds=pe, negative_prompt_embeds=npe,
                pooled_prompt_embeds=ppe, negative_pooled_prompt_embeds=nppe,
                latents=latents, num_inference_steps=req.steps, guidance_scale=req.guidance,
                height=req.height, width=req.width,
                callback_on_step_end=cap.on_step_end if cap else None)
        finally:
            if cap:
                cap.detach()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        image = out.images[0]
        image_sha = store.put_image(image)

        capture_sha = embed_sha = None
        if cap is not None:
            capture_sha = store.put_arrays(cap.result())
            # text-conditioning is per prompt, not per seed: content addressing dedups it
            embed_sha = store.put_arrays({
                "prompt_embeds": pe[0].float().cpu().numpy().astype(np.float16),
                "pooled": ppe[0].float().cpu().numpy().astype(np.float16)})
        return GenResult(
            request=req, image_sha=image_sha, seconds=seconds,
            peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20,
            model_hash=self.model_hash(), env=self._env,
            capture_sha=capture_sha, embed_sha=embed_sha, warnings=warnings)
