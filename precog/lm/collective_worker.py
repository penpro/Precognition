"""Generation for collective.py in its own process: worker.generate with a chosen batch size, nothing else.

LM.generate takes 32 prompts at a time, and almost every batch runs to the 300-token limit because of one long answer, so the
time goes with the number of batches. model.py and worker.py stay as they are: other studies' records name their code.
The orchestrating process never imports torch.

  python -m precog.lm.collective_worker <job.json>
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def _main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    from .model import LM
    extra = {"sample": job["sample"]} if job["sample"] else {}
    out = LM(job["tag"], job["adapter"]).generate(job["questions"], max_new_tokens=job["max_new_tokens"], bs=job["bs"], **extra)
    Path(job["out"]).write_text(json.dumps(out), encoding="utf-8")


def generate(tag: str, questions: list[str], adapter=None, max_new_tokens: int = 300, sample: dict | None = None, bs: int = 32) -> list[str]:
    if not questions:
        return []
    with tempfile.TemporaryDirectory() as td:
        job, out = Path(td) / "job.json", Path(td) / "out.json"
        job.write_text(json.dumps({"tag": tag, "adapter": str(adapter) if adapter else None, "questions": questions, "sample": sample,
                                   "max_new_tokens": max_new_tokens, "bs": bs, "out": str(out)}), encoding="utf-8")
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "precog.lm.collective_worker", str(job)],
                           cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"generation failed for {tag} (exit code {r.returncode}; a negative or very large code means it was killed "
                               f"or crashed natively):\n{r.stderr[-3000:]}")
        return json.loads(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    _main(sys.argv[1])
