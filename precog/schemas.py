"""Core data contracts. Everything that crosses a module boundary is one of these."""
from __future__ import annotations

import hashlib
import json
from typing import Literal, Optional

from pydantic import BaseModel

Kind = Literal["presence", "count", "color", "spatial", "vqa"]
Rel = Literal["left of", "right of", "above", "below"]


class Requirement(BaseModel):
    id: str
    kind: Kind
    text: str  # human-readable statement that must be true of the image
    obj: Optional[str] = None
    n: Optional[int] = None
    color: Optional[str] = None
    rel: Optional[Rel] = None
    obj2: Optional[str] = None
    question: Optional[str] = None  # vqa: yes/no question whose correct answer is "yes"


class Task(BaseModel):
    id: str
    category: str
    split: Literal["dev", "test"]
    prompt: str
    requirements: list[Requirement]


class CaptureSpec(BaseModel):
    """Which internals to log. Capture must never change the generated image."""
    steps: list[int] = [0, 3, 6]
    layer_regex: str = (
        r"^(down_blocks\.2\.attentions\.1|mid_block\.attentions\.0|up_blocks\.0\.attentions\.[01])"
        r"\.transformer_blocks\.(0|4|9)\.attn2$"
    )
    res: int = 16


class GenRequest(BaseModel):
    model: str
    prompt: str
    negative_prompt: str = ""
    seed: int
    width: int = 1024
    height: int = 1024
    steps: int = 30
    guidance: float = 5.0
    scheduler: str = "euler"
    intervention: Optional[dict] = None  # e.g. {"type":"mean_ablate","encoder":1,"layer":3,"comp":"attn"}

    def key(self) -> str:
        blob = json.dumps(self.model_dump(exclude_none=True), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class GenResult(BaseModel):
    request: GenRequest
    image_sha: str
    seconds: float
    peak_vram_mb: Optional[float] = None
    model_hash: str
    env: dict
    capture_sha: Optional[str] = None
    embed_sha: Optional[str] = None
    warnings: list[str] = []


class ReqVerdict(BaseModel):
    req_id: str
    passed: bool
    score: Optional[float] = None
    evidence: dict = {}
