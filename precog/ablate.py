"""Reversible mean-ablation of SDXL text-encoder components (combined test X1).

A component is one residual branch: the self-attention or the MLP of one encoder layer.
Ablating it replaces that branch's output with its per-position mean over a reference prompt
set, which keeps the residual stream on-distribution (zero-ablation does not). Nothing is
written to the weights; hooks are removed after encoding.

Built-in negative control: SDXL conditions on the *penultimate* hidden state of each encoder,
so ablating the last layer of encoder 0 (CLIP-L) cannot change the image at all, and the last
layer of encoder 1 can only act through the pooled embedding.
"""
from __future__ import annotations

import torch

COMPS = {"attn": "self_attn", "mlp": "mlp"}


def encoders(pipe):
    return [pipe.text_encoder, pipe.text_encoder_2]


def _layers(te):
    """Encoder layer list; the attribute path differs between transformers versions and classes."""
    return getattr(te, "text_model", te).encoder.layers


def _module(pipe, enc: int, layer: int, comp: str):
    return getattr(_layers(encoders(pipe)[enc])[layer], COMPS[comp])


def components(pipe) -> list[dict]:
    out = []
    for e, te in enumerate(encoders(pipe)):
        for l in range(len(_layers(te))):
            for c in COMPS:
                out.append({"type": "mean_ablate", "encoder": e, "layer": l, "comp": c})
    return out


def _first(out):
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def compute_means(pipe, prompts: list[str], device="cuda") -> dict:
    """Per-position mean output of every component over the reference prompts."""
    sums, handles = {}, []
    for spec in components(pipe):
        key = (spec["encoder"], spec["layer"], spec["comp"])

        def hook(mod, args, out, key=key):
            o = _first(out).float().sum(0)
            sums[key] = sums.get(key, 0) + o

        handles.append(_module(pipe, *key).register_forward_hook(hook))
    try:
        for i in range(0, len(prompts), 16):
            pipe.encode_prompt(prompt=prompts[i:i + 16], device=device, do_classifier_free_guidance=False)
    finally:
        for h in handles:
            h.remove()
    return {k: (v / len(prompts)) for k, v in sums.items()}


class TextEncoderAblation:
    def __init__(self, pipe, spec: dict, means: dict | None):
        if means is None:
            raise RuntimeError("ablation means not computed; call compute_means first")
        key = (spec["encoder"], spec["layer"], spec["comp"])
        mean = means[key]

        def hook(mod, args, out):
            o = _first(out)
            new = mean.to(o.dtype).unsqueeze(0).expand_as(o).clone()
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new

        self.handle = _module(pipe, *key).register_forward_hook(hook)

    def detach(self):
        self.handle.remove()


def arm_name(spec: dict | None) -> str:
    return "X1:none" if spec is None else f"X1:e{spec['encoder']}.l{spec['layer']:02d}.{spec['comp']}"
