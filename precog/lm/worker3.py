"""T3a's jobs that worker.py does not offer, each in a fresh process (the orchestrator never imports torch). model.py and
worker.py are not changed: this module imports LM, _chat, release and train_lora from model.py and uses them as they are.

  python -m precog.lm.worker3 <job.json>
    {"kind": "gen_prefix", "tag", "adapter", "questions", "prefixes", "out", "max_new_tokens"}            GPU
        Greedy answers with an assistant-turn prefix (the forced twin-prefix reading). Each prompt is exactly the one
        LM.generate builds for its question (the same tokenizer call), followed by the prefix's own tokens; the output is
        the continuation only. Prompts are sorted and batched as LM.generate does (by prompt text length, 32 at a time) and
        left-padded by the tokenizer, so with every prefix empty the batches are LM.generate's: the answers must then be
        identical to worker.generate's (the pilot's same-layout check).
    {"kind": "train", "tag", "examples", "out_dir", "seed", "epochs", "max_target_tokens", "bs", "accum"}  GPU
        train_lora with another target cut (S+ targets run past its default of 256 tokens) and another physical batch
        (bs rows per backward pass, accum passes per optimizer step; T3a trains every adapter at t3a.TRAIN_BS x
        t3a.TRAIN_ACCUM). Also the VRAM probe: a short training on the longest rows of an arm, which reports the peak.
    {"kind": "tokens", "tag", "pad": [[trace_target, answer_line], ...], "count": [text, ...],
     "prefix": [[full_text, prefix_text], ...], "prompts": [question, ...], "out"}                        CPU
        FRa-pad targets (fork 16): "Working:", k units " .", a newline and the answer line, with k chosen so that the whole
        target has exactly as many tokens as its trace target in this model's tokenizer (train_lora's own call); token
        counts of other targets; whether each prefix's tokens begin the full text's tokens (a prefix tokenized alone
        must be what the model saw at the start of its own answer in training); and each question's prompt length in
        tokens, the chat prompt exactly as train_lora builds it (for the VRAM probe's choice of longest rows).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

FILLER_HEAD, FILLER_UNIT = "Working:", " ."


def filler_target(k: int, answer_line: str) -> str:
    return FILLER_HEAD + FILLER_UNIT * k + "\n" + answer_line


def _gen_prefix(job: dict) -> None:
    import torch
    from .model import LM, _chat, release
    lm = LM(job["tag"], job.get("adapter"))
    tok, qs, pre = lm.tok, job["questions"], job["prefixes"]
    assert len(qs) == len(pre)
    prompts = [_chat(tok, q) for q in qs]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i] + pre[i]))
    out, bs = [""] * len(prompts), int(job.get("bs", 32))
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            ids = [tok(prompts[i])["input_ids"] + (tok(pre[i], add_special_tokens=False)["input_ids"] if pre[i] else []) for i in idx]
            enc = tok.pad({"input_ids": ids}, return_tensors="pt").to(lm.model.device)
            gen = lm.model.generate(**enc, max_new_tokens=int(job["max_new_tokens"]), do_sample=False, pad_token_id=tok.pad_token_id)
            n = enc["input_ids"].shape[1]
            for i, g in zip(idx, gen):
                out[i] = tok.decode(g[n:], skip_special_tokens=True).strip()
            del enc, gen
            release()
    Path(job["out"]).write_text(json.dumps(out), encoding="utf-8")


def _train(job: dict) -> None:
    from .model import train_lora
    info = train_lora(job["tag"], [tuple(e) for e in job["examples"]], Path(job["out_dir"]), seed=job["seed"], epochs=job["epochs"],
                      max_target_tokens=int(job["max_target_tokens"]), bs=int(job["bs"]), accum=int(job["accum"]))
    print("TRAIN_INFO " + json.dumps(info), flush=True)


def _tokens(job: dict) -> None:
    from transformers import AutoTokenizer
    from . import MODELS
    tok = AutoTokenizer.from_pretrained(MODELS[job["tag"]])
    n = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])
    pads = []
    for trace_target, answer_line in job.get("pad", []):
        want = n(trace_target)
        k = max(0, want - n(filler_target(0, answer_line)))
        while k > 0 and n(filler_target(k, answer_line)) > want:
            k -= 1
        while n(filler_target(k, answer_line)) < want:
            k += 1
        t = filler_target(k, answer_line)
        if n(t) != want:
            raise RuntimeError(f"no filler length gives {want} tokens for {trace_target!r}")
        pads.append([t, want])
    pref = []
    for full, prefix in job.get("prefix", []):
        a, b = tok(full, add_special_tokens=False)["input_ids"], tok(prefix, add_special_tokens=False)["input_ids"]
        pref.append(a[:len(b)] == b)
    prompts = []
    if job.get("prompts"):
        from .model import _chat            # the prompt exactly as train_lora builds it
        prompts = [n(_chat(tok, q)) for q in job["prompts"]]
    out = {"pad": pads, "count": [n(t) for t in job.get("count", [])], "prefix": pref, "prompts": prompts}
    Path(job["out"]).write_text(json.dumps(out), encoding="utf-8")


def _main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    {"gen_prefix": _gen_prefix, "train": _train, "tokens": _tokens}[job["kind"]](job)


def _run(job: dict) -> str:
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "job.json"
        jp.write_text(json.dumps(job), encoding="utf-8")
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "precog.lm.worker3", str(jp)],
                           cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"worker3 {job['kind']} failed for {job.get('tag')} (exit code {r.returncode}; a negative or very large "
                               f"code means it was killed or crashed natively):\n{r.stderr[-3000:]}")
        return r.stdout


def generate_prefixed(tag: str, questions: list[str], prefixes: list[str], adapter=None, max_new_tokens: int = 32) -> list[str]:
    """Continuations after an assistant-turn prefix, greedy, in a fresh process."""
    if not questions:
        return []
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.json"
        _run({"kind": "gen_prefix", "tag": tag, "adapter": str(adapter) if adapter else None, "questions": questions,
              "prefixes": prefixes, "out": str(out), "max_new_tokens": max_new_tokens})
        return json.loads(out.read_text(encoding="utf-8"))


def train(tag: str, examples: list[tuple[str, str]], out_dir, seed: int, epochs: int, max_target_tokens: int, bs: int,
          accum: int) -> dict:
    _run({"kind": "train", "tag": tag, "examples": [list(e) for e in examples], "out_dir": str(out_dir), "seed": seed,
          "epochs": epochs, "max_target_tokens": max_target_tokens, "bs": bs, "accum": accum})
    return json.loads(Path(out_dir, "train_info.json").read_text(encoding="utf-8"))


def tokens(tag: str, pad=(), count=(), prefix=(), prompts=()) -> dict:
    """The tokenizer job (CPU, in a fresh process because loading a tokenizer imports torch)."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.json"
        _run({"kind": "tokens", "tag": tag, "pad": [list(x) for x in pad], "count": list(count), "prefix": [list(x) for x in prefix],
              "prompts": list(prompts), "out": str(out)})
        return json.loads(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    _main(sys.argv[1])
