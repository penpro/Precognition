# Precognition

A research harness for one question: **can cheap internal signals from an image model rank candidate
prompts before you pay for a full generation?** It runs on SDXL base 1.0 on a single RTX 4090.

A second track uses the same harness to ask whether two small language models can teach and restore
each other on problems a program can check (`precog/lm/`).

The plan, the review of the original spec and the kill gates are in [`PLAN.md`](PLAN.md). The results
so far, including the negative ones, are in the research log:
[`reports/research-log/research_log.pdf`](reports/research-log/research_log.pdf).

## What it tests

- **Track I (inputs).** Do text-encoder outputs and early cross-attention predict whether an image will
  meet its prompt's requirements (objects, counts, colours, spatial layout)? Each signal is compared
  with simple baselines: a one-shot LLM prompt rewrite, a decoded early-step preview, and just
  finishing more seeds.
- **Track W (weights).** Which text-encoder components matter for which task, and do cheap proxies
  predict the damage from ablating them?

## Gate 0: can the measurements be trusted?

Nothing downstream counts until the harness is reproducible and the automated judge is checked.

| Check | Result |
|---|---|
| Same request twice gives a pixel-identical image | Pass |
| Attention capture on vs off gives a pixel-identical image | Pass (recomputed attention matches the UNet's own output, cosine 1.0) |
| Different seed gives a different image | Pass |
| Evaluator re-run agrees with itself | Deterministic by construction |
| Evaluator agrees with human labels on 200 images | **Not done yet.** The blind labelling sheet is built; every image-track number is still unvalidated until it is |

Measured cost: SDXL 4.6 s/image at 1024 px, 30 steps, 10.8 GB peak VRAM; the evaluator scores an image
in 0.25 s. Baseline (raw prompts, 120 tasks x 2 seeds), fraction of requirements met according to the
unvalidated evaluator: single object 1.00, two objects 0.96, complex 0.90, colour 0.88, spatial 0.73,
binding 0.73, counting 0.35.

Headline findings so far (details and caveats in the research log): a one-shot LLM rewrite gave no
measurable benefit; a decoded early preview beats the internals for objects, colours and counts; the
internals predict spatial layout earlier than the preview can; and no early-screening policy has yet
beaten simply finishing more seeds.

## How to run

Requirements: Python 3.11, an NVIDIA GPU (about 11 GB for SDXL, about 16 GB for the VLM judge), and
these packages:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install diffusers transformers accelerate safetensors pydantic pillow numpy pytest omegaconf scikit-learn scipy
```

Point it at your models with environment variables (see `precog/config.py`): `PRECOG_SDXL_CKPT` for the
SDXL checkpoint, and optionally `PRECOG_DETECTOR`, `PRECOG_VLM` and `PRECOG_DATA` (working data is kept
outside the checkout).

```bash
python -m pytest -q tests                      # CPU only, uses the mock adapter
python -m precog selfcheck                     # Gate 0 reproducibility; exits 1 on failure
python -m precog run --arm A --split all --seeds 0-1 --capture
python -m precog eval                          # detector + VLM judge (separate process from generation)
python -m precog report --out report.html      # gallery with per-requirement verdicts
python -m precog label-sheet --n 200 --out label.html
python -m precog agreement                     # evaluator vs human labels
```

Generation and evaluation are separate commands on purpose: the generator and the judge never share
VRAM. `tools/darktower/` holds the scripts that run jobs on a second GPU machine.
