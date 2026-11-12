"""Per-requirement evaluation.

presence / count / spatial -> open-vocabulary detector + geometry (no LLM opinion involved)
color / vqa                -> local VLM, scored as P(yes) from first-token logits (deterministic)

The thresholds here are starting values. Gate 0 measures them against human labels.
"""
from __future__ import annotations

import hashlib

from PIL import Image

from . import config
from .schemas import ReqVerdict, Task

DET_THR = 0.30
NMS_IOU = 0.5
SPATIAL_MARGIN = 0.05  # fraction of image side the centres must differ by


class MockEvaluator:
    name = "mock"

    def evaluate(self, image: Image.Image, image_sha: str, task: Task) -> list[ReqVerdict]:
        out = []
        for r in task.requirements:
            b = hashlib.sha256(f"{image_sha}|{task.id}|{r.id}".encode()).digest()[0]
            out.append(ReqVerdict(req_id=r.id, passed=b >= 96, score=b / 255))
        return out


class Detector:
    def __init__(self, model_id=None, device="cuda"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.id = model_id or config.DETECTOR_ID
        self.proc = Owlv2Processor.from_pretrained(self.id)
        self.model = Owlv2ForObjectDetection.from_pretrained(self.id).to(device).eval()
        self.device = device

    def detect(self, image: Image.Image, names: list[str], thr: float = DET_THR) -> dict[str, list[dict]]:
        """Boxes per name, sorted by score, after per-name NMS. Boxes are xyxy in pixels."""
        from torchvision.ops import nms
        torch = self.torch
        texts = [[f"a photo of a {n}" for n in names]]
        inputs = self.proc(text=texts, images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        side = max(image.size)  # owlv2 pads to a square
        target = torch.tensor([[side, side]], device=self.device)
        post = getattr(self.proc, "post_process_grounded_object_detection", None) or \
            self.proc.post_process_object_detection
        res = post(outputs=outputs, threshold=thr, target_sizes=target)[0]
        out = {n: [] for n in names}
        for li, n in enumerate(names):
            m = res["labels"] == li
            boxes, scores = res["boxes"][m].float(), res["scores"][m].float()
            if len(boxes) == 0:
                continue
            keep = nms(boxes, scores, NMS_IOU)
            for i in keep.tolist():
                out[n].append({"score": round(float(scores[i]), 4), "box": [round(float(v), 1) for v in boxes[i]]})
            out[n].sort(key=lambda d: -d["score"])
        return out


class VLM:
    def __init__(self, model_id=None, device="cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.id = model_id or config.VLM_ID
        self.proc = AutoProcessor.from_pretrained(self.id)
        self.model = AutoModelForImageTextToText.from_pretrained(self.id, dtype=torch.bfloat16).to(device).eval()
        self.device = device
        tok = self.proc.tokenizer
        first = lambda words: sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})
        self.yes_ids = first(["yes", "Yes", " yes", " Yes"])
        self.no_ids = first(["no", "No", " no", " No"])

    def chat(self, text: str, max_new_tokens: int = 120) -> str:
        """Greedy text-only completion. Used for the one-shot prompt-rewrite arm (B)."""
        torch = self.torch
        msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        inputs = self.proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def yes_prob(self, image: Image.Image, question: str) -> float:
        torch = self.torch
        image = _fit(image)
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": f"{question} Answer with only yes or no."}]}]
        inputs = self.proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        y = torch.logsumexp(logits[self.yes_ids], 0)
        n = torch.logsumexp(logits[self.no_ids], 0)
        return float(torch.sigmoid(y - n))


def _fit(image: Image.Image, lo: int = 224, hi: int = 768) -> Image.Image:
    """Scale so the longest side is in [lo, hi], keeping aspect ratio. Never grows past hi."""
    w, h = image.size
    m = max(w, h)
    s = hi / m if m > hi else lo / m if m < lo else 1.0
    if s == 1.0:
        return image
    return image.resize((max(28, round(w * s)), max(28, round(h * s))), Image.LANCZOS)


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _crop(image: Image.Image, box, pad=0.1) -> Image.Image:
    w, h = box[2] - box[0], box[3] - box[1]
    W, H = image.size
    return image.crop((max(0, box[0] - pad * w), max(0, box[1] - pad * h),
                       min(W, box[2] + pad * w), min(H, box[3] + pad * h)))


class RealEvaluator:
    def __init__(self, use_vlm=True):
        self.det = Detector()
        self.vlm = VLM() if use_vlm else None
        self.name = f"v2 det:{self.det.id}@{DET_THR}" + (f"+vlm:{self.vlm.id}" if self.vlm else "")

    def evaluate(self, image: Image.Image, image_sha: str, task: Task) -> list[ReqVerdict]:
        names = sorted({o for r in task.requirements for o in (r.obj, r.obj2) if o})
        dets = self.det.detect(image, names) if names else {}
        side = max(image.size)
        out = []
        for r in task.requirements:
            d = dets.get(r.obj, []) if r.obj else []
            if r.kind == "presence":
                out.append(ReqVerdict(req_id=r.id, passed=len(d) > 0, score=d[0]["score"] if d else 0.0,
                                      evidence={"boxes": d[:5]}))
            elif r.kind == "count":
                out.append(ReqVerdict(req_id=r.id, passed=len(d) == r.n, score=float(len(d)),
                                      evidence={"found": len(d), "want": r.n, "boxes": d[:8]}))
            elif r.kind == "spatial":
                d2 = dets.get(r.obj2, [])
                if not d or not d2:
                    out.append(ReqVerdict(req_id=r.id, passed=False, evidence={"missing": True}))
                    continue
                (ax, ay), (bx, by) = _center(d[0]["box"]), _center(d2[0]["box"])
                dx, dy, m = (ax - bx) / side, (ay - by) / side, SPATIAL_MARGIN
                ok = {"left of": dx < -m, "right of": dx > m, "above": dy < -m, "below": dy > m}[r.rel]
                out.append(ReqVerdict(req_id=r.id, passed=ok, evidence={"dx": round(dx, 3), "dy": round(dy, 3)}))
            elif r.kind == "color":
                if self.vlm is None:
                    continue
                if not d:
                    out.append(ReqVerdict(req_id=r.id, passed=False, score=0.0, evidence={"missing": True}))
                    continue
                p = self.vlm.yes_prob(_crop(image, d[0]["box"]), f"Is the {r.obj} in this image {r.color}?")
                out.append(ReqVerdict(req_id=r.id, passed=p >= 0.5, score=round(p, 4), evidence={"box": d[0]["box"]}))
            elif r.kind == "vqa":
                if self.vlm is None:
                    continue
                p = self.vlm.yes_prob(image, r.question)
                out.append(ReqVerdict(req_id=r.id, passed=p >= 0.5, score=round(p, 4)))
        return out
