"""GPU work runs here, one job per process, so the OS reclaims every byte when the job ends.

Earned 2026-11-12: in-process cleanup (del, gc, empty_cache) did not reliably free models between
trainings, and on Windows the driver hides the resulting VRAM exhaustion by lending system RAM
until the machine freezes. The orchestrating process therefore never imports torch.

  python -m precog.lm.worker <job.json>
    {"kind": "gen",   "tag", "adapter", "damage", "questions": [...], "out": path, "max_new_tokens"[, "sample"][, "grammar"]}
      writes a list of answers, or {"outputs": [...], "info": [...]} when the job has a grammar
    {"kind": "train", "tag", "examples": [[q, target], ...], "out_dir", "seed", "epochs", "damage"}
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def _main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    from .model import LM, train_lora
    if job["kind"] == "gen":
        lm = LM(job["tag"], job.get("adapter"), job.get("damage"))
        extra = {"sample": job["sample"]} if job.get("sample") else {}         # greedy unless the job asks for sampling
        if job.get("grammar"):                                                  # answers held to a strategy language
            info = []
            outs = lm.generate(job["questions"], max_new_tokens=job.get("max_new_tokens", 300), grammar=job["grammar"],
                               info=info, **extra)
            Path(job["out"]).write_text(json.dumps({"outputs": outs, "info": info}), encoding="utf-8")
            return
        outs = lm.generate(job["questions"], max_new_tokens=job.get("max_new_tokens", 300), **extra)
        Path(job["out"]).write_text(json.dumps(outs), encoding="utf-8")
    elif job["kind"] == "train":
        info = train_lora(job["tag"], [tuple(e) for e in job["examples"]], Path(job["out_dir"]), seed=job["seed"],
                          epochs=job["epochs"], damage=job.get("damage"))
        print("TRAIN_INFO " + json.dumps(info), flush=True)
    else:
        raise ValueError(job["kind"])


def _run(job: dict) -> None:
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "job.json"
        jp.write_text(json.dumps(job), encoding="utf-8")
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "precog.lm.worker", str(jp)],
                           cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"worker {job['kind']} failed for {job.get('tag')} (exit code {r.returncode}; a negative or very large code "
                               f"means it was killed or crashed natively):\n{r.stderr[-3000:]}")
        job["_stdout"] = r.stdout


def generate(tag: str, questions: list[str], adapter=None, damage=None, max_new_tokens: int = 300, sample: dict | None = None,
             grammar: dict | None = None, info: list | None = None) -> list[str]:
    """Answers from one model variant, in a fresh process. Greedy unless `sample` is given; held to a strategy language if
    `grammar` is given, with one record per answer appended to `info` (see LM.generate)."""
    if not questions:
        return []
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.json"
        job = {"kind": "gen", "tag": tag, "adapter": str(adapter) if adapter else None, "damage": damage,
               "questions": questions, "out": str(out), "max_new_tokens": max_new_tokens}
        if sample:
            job["sample"] = sample
        if grammar:
            job["grammar"] = grammar
        _run(job)
        got = json.loads(out.read_text(encoding="utf-8"))
        if grammar:
            if info is not None:
                info.extend(got["info"])
            return got["outputs"]
        return got


def train(tag: str, examples: list[tuple[str, str]], out_dir, seed: int, epochs: int, damage=None) -> dict:
    """One LoRA training in a fresh process; returns its train_info."""
    job = {"kind": "train", "tag": tag, "examples": [list(e) for e in examples], "out_dir": str(out_dir),
           "seed": seed, "epochs": epochs, "damage": damage}
    _run(job)
    return json.loads(Path(out_dir, "train_info.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    _main(sys.argv[1])
