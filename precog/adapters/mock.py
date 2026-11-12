"""Deterministic CPU-only adapter. Exercises storage, CLI, evaluation and reports with no GPU."""
from __future__ import annotations

import hashlib
import time

import numpy as np
from PIL import Image

from ..schemas import CaptureSpec, GenRequest, GenResult


class MockAdapter:
    name = "mock"
    token_limit = 77

    def load(self):
        pass

    def unload(self):
        pass

    def model_hash(self) -> str:
        return "mock-0"

    def tokenize(self, prompt: str) -> list[str]:
        return prompt.replace(",", " ,").split()

    def generate(self, req: GenRequest, store, capture: CaptureSpec | None = None) -> GenResult:
        t0 = time.perf_counter()
        seed = int.from_bytes(hashlib.sha256(f"{req.prompt}|{req.seed}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        sha = store.put_image(Image.fromarray(arr).resize((256, 256), Image.NEAREST))
        capture_sha = None
        if capture is not None:
            n = len(self.tokenize(req.prompt)) + 2
            capture_sha = store.put_arrays({
                "attn": rng.random((len(capture.steps), n, capture.res, capture.res)).astype(np.float16),
                "steps": np.array(capture.steps)})
        return GenResult(request=req, image_sha=sha, seconds=time.perf_counter() - t0,
                         model_hash=self.model_hash(), env={"adapter": "mock"}, capture_sha=capture_sha)
