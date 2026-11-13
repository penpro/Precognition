# Precognition — Project Memory

## What this is
Research harness with two tracks on one codebase. Track I (inputs): can an image model's internal signals
(text-encoder outputs, early cross-attention) rank candidate prompts before paying for a full generation?
Track W (weights): is component importance task-specific, and do cheap proxies predict ablation damage? Plan, claim review
and kill gates: `PLAN.md`. Target model: SDXL base 1.0 (local ComfyUI checkpoint, see `precog/config.py`).

## STOP — check before these operations
- **GPU runs**: `nvidia-smi` first. SDXL peaks at ~10.8 GB; the VLM judge needs ~16 GB. ComfyUI Desktop
  and the UE editor share this card — ask Wes to close them, never kill.
- **Never load generator and judge in one process.** `run` and `eval` are separate commands for that reason.
- **Do not edit `tasks/tasks.jsonl` by hand or change the seed in `precog/tasks.py`** once Stage 1 has
  started: the dev/test split is the experiment.
- `data/` is append-only (SQLite index + content-addressed artifacts). Don't delete rows to "clean up".

## How to run / verify
Layout: this git checkout is `D:\Precognition\Precognition`. The venv, `data/` (SQLite + artifacts), reports,
logs and `results/` live one level up in `D:\Precognition` and are never committed.

All commands from the repo root with `../.venv/Scripts/python.exe -m precog <cmd>`:

| Command | Purpose |
|---|---|
| `selfcheck` | Gate 0 reproducibility: repeat run and capture on/off must be pixel-identical (exit 1 if not) |
| `run --arm A --split all --seeds 0-1 --capture` | generate for the task set (resumable; skips existing) |
| `eval` / `eval --no-vlm` | score every unevaluated image (detector + VLM) |
| `report --out report.html` | gallery with per-requirement verdicts and per-category summary |
| `label-sheet --n 200 --out label.html` | blind human labelling page; download JSON, then `import-labels <file>` |
| `agreement` | evaluator vs human per requirement kind — the Gate 0 number |
| `lint "<prompt>"` | token count / truncation check, no GPU |
| `rewrite --out ../data/arms/B.jsonl` | arm B: one-shot LLM prompt rewrites (then `run --arm B --prompts <file>`) |
| `x1 --seeds 0-1` | combined test X1: mean-ablate each text-encoder component, generate under arm `X1:<component>` |
| `previews --arms A,B` | decode captured early-step latents to preview images (then `eval` scores them) |
| `analyze stage2` / `analyze x1` | predictor-validity analysis; `--out ../results/<name>.json` |

Tests (CPU only, mock adapter): `../.venv/Scripts/python.exe -m pytest -q tests`

## Two-model track (`precog/lm/`, PLAN.md Part III)
Two small LMs teach and restore each other on machine-checkable problems. Data in `../data/lm/` (resumable).
- `python -m precog.lm.round r0|r1|r2|summary [--quick]` — baselines, first exchange, level-2 test.
- `python -m precog.lm.restore [--quick]` — damage one model, restore from partner / own memory / answers only.
- Every GPU job runs in its own subprocess (`worker.py`); the orchestrator must never import torch.
- Research log (LaTeX, living document): `reports/research-log/research_log.tex`; rebuild figures with
  `make_figures.py` (entry 1) and `make_log_figures.py` (later entries), then pdflatex twice.

## DARKTOWER (second GPU box, RTX 3090)
Same conventions as MO57 (`D:\UEProjects\MO57\CLAUDE.md` § The second PC). For this project:
- Worker lives at `D:\Precognition` on DARKTOWER with the same layout as here (code, `.venv`, `data`, `models`, `jobs`,
  `results`). Models were copied over the LAN by `tools/darktower/setup.sh`; it runs with `HF_HUB_OFFLINE=1`.
- `tools/darktower/dispatch.sh submit <name> <job.cmd>` syncs the working tree and starts the job as a scheduled
  task; `status <name>` tails the log; `fetch <remote> <local>` copies results back. Job files: `tools/darktower/jobs/`.
- **One experiment, one machine.** The 3090 passes the self-check but its images are not pixel-identical to the
  4090's (8.7 s/image vs 4.6). DARKTOWER keeps its own `precog.db`; never merge generations from both machines
  into one paired comparison. Effect estimates that are paired within a machine can be pooled afterwards.
- `ssh darktower "nvidia-smi"` first: ComfyUI there holds ~4.5 GB, so the 16 GB judge is a tight fit.

## Earned rules
- SDXL cross-attention gives ~0 mass to the BOS token (verified against the real attention output);
  that is correct for this model, not a capture bug.
- Capture recomputes attention in a forward pre-hook rather than swapping the attention processor,
  because swapping processors changes numerics and breaks the pixel-identity guarantee.
- Never build Python source through a bash heredoc that contains backslash-n escapes: they get collapsed
  into real newlines and break string literals. Use the Write/Edit tools for code.
- VLM inputs must be resized by longest side (`evaluate._fit`). Resizing by width blew a tall crop up to
  768x3840, filled VRAM and stalled evaluation.
- On Windows the NVIDIA driver lends system RAM when VRAM fills, so there is no out-of-memory error, just a
  frozen PC (115 GB commit on 2026-11-12). Cap each process (`set_per_process_memory_fraction`), run one GPU
  job per process, and keep LM training batches small: a 152k vocabulary makes loss tensors ~1.4 GB per 8 rows.
- SDXL conditions on each encoder's *penultimate* hidden state, so ablating CLIP-L's last layer is a
  built-in no-op control in X1.
