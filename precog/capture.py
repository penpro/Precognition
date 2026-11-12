"""Read-only cross-attention capture.

The UNet's own forward pass is left untouched: a forward *pre*-hook on each selected `attn2`
module recomputes attention probabilities on the side from the same inputs. Because the hook
returns None and uses no in-place ops, the generated image must be byte-identical with capture
on or off. `precog selfcheck` verifies that claim on the real model.
"""
from __future__ import annotations

import math
import re

import numpy as np
import torch
import torch.nn.functional as F

from .schemas import CaptureSpec


class AttnCapture:
    def __init__(self, unet, spec: CaptureSpec):
        self.spec = spec
        self.steps = set(spec.steps)
        self.step = 0
        self.acc: dict[int, torch.Tensor] = {}
        self.cnt: dict[int, int] = {}
        self.x0: dict[int, torch.Tensor] = {}
        self.layers: list[str] = []
        self.handles = []
        rx = re.compile(spec.layer_regex)
        for name, mod in unet.named_modules():
            if name.endswith("attn2") and rx.search(name):
                self.layers.append(name)
                self.handles.append(mod.register_forward_pre_hook(self._hook, with_kwargs=True))
        if not self.layers:
            raise RuntimeError(f"capture regex matched no attn2 layers: {spec.layer_regex}")

    def reset(self):
        self.step = 0
        self.acc.clear()
        self.cnt.clear()
        self.x0.clear()

    def wrap_scheduler(self, scheduler):
        """Record the scheduler's predicted clean latents at captured steps. Read-only: the
        wrapped step returns exactly what the original returned."""
        orig = scheduler.step

        def step(model_output, timestep, sample, *a, **k):
            out = orig(model_output, timestep, sample, *a, **k)
            if self.step in self.steps:
                sigma = scheduler.sigmas[scheduler.step_index - 1]
                self.x0[self.step] = (sample.float() - sigma.float() * model_output.float())[0].half().cpu()
            return out

        scheduler.step = step
        self._sched = scheduler

    def on_step_end(self, pipe, i, t, cb_kwargs):
        self.step = i + 1
        return cb_kwargs

    @torch.no_grad()
    def _hook(self, module, args, kwargs):
        if self.step not in self.steps:
            return None
        hs = args[0] if args else kwargs["hidden_states"]
        ehs = kwargs.get("encoder_hidden_states")
        if ehs is None:
            return None
        hs, ehs = hs[-1:], ehs[-1:]  # under CFG the batch is [uncond, cond]; keep cond
        h = module.heads
        q = module.to_q(hs).float()
        k = module.to_k(ehs).float()
        b, n, d = q.shape
        q = q.view(b, n, h, d // h).transpose(1, 2)
        k = k.view(b, -1, h, d // h).transpose(1, 2)
        probs = torch.softmax(q @ k.transpose(-1, -2) * (d // h) ** -0.5, dim=-1).mean(1)[0]  # (HW, T)
        side = int(math.isqrt(n))
        if side * side != n:
            return None
        m = probs.T.reshape(1, -1, side, side)
        m = F.adaptive_avg_pool2d(m, self.spec.res)[0]  # (T, res, res)
        if self.step in self.acc:
            self.acc[self.step] += m
            self.cnt[self.step] += 1
        else:
            self.acc[self.step] = m.clone()
            self.cnt[self.step] = 1
        return None

    def result(self) -> dict[str, np.ndarray]:
        steps = sorted(self.acc)
        attn = torch.stack([self.acc[s] / self.cnt[s] for s in steps]).cpu().numpy().astype(np.float16)
        out = {"attn": attn, "steps": np.array(steps), "layers": np.array(self.layers)}
        if self.x0:
            out["x0"] = torch.stack([self.x0[s] for s in sorted(self.x0)]).numpy()  # (S,4,h,w) float16 latents
        return out

    def detach(self):
        for hd in self.handles:
            hd.remove()
        self.handles = []
        if getattr(self, "_sched", None) is not None:
            del self._sched.step  # drop the instance override, restoring the class method
            self._sched = None
