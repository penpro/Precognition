"""Small-LM wrapper: deterministic batched generation, and LoRA training on (question, target) pairs.
Base checkpoints are never modified; every trained variant is a separate adapter folder."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
VRAM_FRACTION = 0.55  # hard cap per process (13.5 GB of 24; training peaks at 10.6); see release()

from . import MODELS  # noqa: E402
SYSTEM = "Solve the problem. Show brief working, then end with a final line of the form 'Answer: <answer>'."
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _chat(tok, q: str) -> str:
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                                   tokenize=False, add_generation_prompt=True)


class LM:
    def __init__(self, tag: str, adapter: str | Path | None = None, damage: dict | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tag, self.id = tag, MODELS[tag]
        self.tok = AutoTokenizer.from_pretrained(self.id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        release()
        self.model = AutoModelForCausalLM.from_pretrained(self.id, dtype=torch.bfloat16).to("cuda")
        apply_damage(self.model, damage)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter)).merge_and_unload()
        self.model.eval()

    @torch.no_grad()
    def generate(self, questions: list[str], max_new_tokens: int = 300, bs: int = 32) -> list[str]:
        prompts = [_chat(self.tok, q) for q in questions]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [""] * len(prompts)
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
            for i, g in zip(idx, gen):
                out[i] = self.tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            del enc, gen
            release()
        return out


def train_lora(tag: str, examples: list[tuple[str, str]], out_dir: Path, seed: int = 0, epochs: int = 3, damage: dict | None = None,
               lr: float = 2e-4, bs: int = 4, accum: int = 2, r: int = 16, max_target_tokens: int = 256) -> dict:
    """Fixed-budget LoRA fine-tune. Loss is on the assistant tokens only. LoRA weights stay in float32
    (bf16 would silently drop small updates); the frozen base runs in bf16 under autocast."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    random.seed(seed)
    tok = AutoTokenizer.from_pretrained(MODELS[tag])
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    release()
    model = AutoModelForCausalLM.from_pretrained(MODELS[tag], dtype=torch.bfloat16).to("cuda")
    apply_damage(model, damage)
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=LORA_TARGETS,
                                             task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    rows = []
    for q, target in examples:
        p_ids = tok(_chat(tok, q), add_special_tokens=False)["input_ids"]
        t_ids = tok(target, add_special_tokens=False)["input_ids"][:max_target_tokens] + [tok.eos_token_id]
        rows.append((p_ids, t_ids))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps_total = epochs * ((len(rows) + bs * accum - 1) // (bs * accum))  # optimizer steps; effective batch = bs * accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / steps_total))
    model.train()
    t0, step, micro, losses = time.time(), 0, 0, []
    for _ in range(epochs):
        random.shuffle(rows)
        for s in range(0, len(rows), bs):
            batch = rows[s:s + bs]
            L = max(len(p) + len(t) for p, t in batch)
            ids = torch.full((len(batch), L), tok.pad_token_id)
            lab = torch.full((len(batch), L), -100)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            for i, (p, t) in enumerate(batch):
                n = len(p) + len(t)
                ids[i, :n] = torch.tensor(p + t)
                lab[i, len(p):n] = torch.tensor(t)
                att[i, :n] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss
            # Small physical batch + accumulation: with a 152k-token vocabulary the loss alone builds
            # several ~1.4 GB tensors per 8 sequences, which is what exhausted the card on 2026-11-12.
            (loss / accum).backward()
            losses.append(float(loss))
            micro += 1
            if micro % accum == 0 or s + bs >= len(rows):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    info = {"model": MODELS[tag], "n_examples": len(rows), "epochs": epochs, "steps": step, "lr": lr, "bs": bs, "accum": accum, "r": r, "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "seed": seed, "seconds": round(time.time() - t0, 1), "loss_first": round(sum(losses[:10]) / max(1, len(losses[:10])), 4),
            "loss_last": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4)}
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    del model, opt, sched, params
    release()
    return info


@torch.no_grad()
def apply_damage(model, damage: dict | None) -> None:
    """Deterministic, in-memory damage to a freshly loaded model; the checkpoint on disk is untouched.
    {"type": "noise", "sigma": s, "seed": k}: add Gaussian noise of s x (that matrix's own std) to every
    2-D weight inside the transformer blocks. Embeddings and norms are left alone so the model still
    reads and writes tokens; what is degraded is the computation in between."""
    if not damage:
        return
    if damage["type"] != "noise":
        raise ValueError(f"unknown damage {damage}")
    g = torch.Generator(device="cuda").manual_seed(int(damage.get("seed", 0)))
    for name, p in model.named_parameters():
        if p.ndim == 2 and ".layers." in name:
            noise = torch.randn(p.shape, generator=g, device="cuda", dtype=torch.float32)
            p.add_((noise * (p.float().std() * float(damage["sigma"]))).to(p.dtype))


def release(limit_fraction: float = VRAM_FRACTION) -> None:
    """Free GPU memory deterministically and cap this process's share of the card.

    Earned 2026-11-12: a pool-attempt run grew to 115 GB of committed memory and froze the PC. On
    Windows the NVIDIA driver lends system RAM when VRAM is full, so PyTorch never sees an
    out-of-memory error and never trims its cache, and generation leaves cache objects in reference
    cycles that plain `del` does not free. So: collect cycles, empty the cache, and set a hard cap
    that turns runaway growth into an immediate error instead of a frozen machine."""
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(limit_fraction)
