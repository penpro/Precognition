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
- PLAN.md Part IV: checking model proposals by running them in hidden worlds. `precog/lm/worlds.py` is the
  CPU-only checker (families, parser, verdict, reference rules, solver); `python -m precog.lm.idea
  select|prep|run|summary [--quick]` is the first reading (stage T2), data in `../data/lm_idea/`.
  `prep` freezes the reference rules in `prereg.json`; a changed `worlds.py` refuses to reuse that folder,
  so do not touch `worlds.py` (not even a comment) once the real `prep` has run. `summary` is CPU-only and
  recomputes everything from the stored raw answers in `reads/`, so its code may change after a run; it
  exits non-zero on an unfinished run unless `--partial`.
  The T2 reading ran on DARKTOWER on 2026-11-21 (`tools/darktower/jobs/idea_t2.cmd`, 5 h): both models PASS, the gain
  is imitation of the taught rule, held-out families show carry-over only (PLAN.md section 21a). Its answers, worlds and
  summary are copied to `../results/lm_idea_darktower/`; DARKTOWER keeps the adapters. Pilot scripts and their
  outputs from 2026-11-20 are in `../results/idea_pilots_2026-11-20/`.
  Tests: `tests/test_worlds.py test_worlds_gaps.py test_idea_pipeline.py test_idea_gaps.py` (171, about four minutes).
  Second stage only if a model's verdict is "two more seeds": `prep`, `run` and `summary` each with `--seeds 5`;
  it writes `summary_5seeds.json` and leaves `summary.json`.
- The inspiration lever (PLAN.md sections 21b, 21c): `python -m precog.lm.inspire search --proposer
  blind|hill|qwen|smol [--budget N] [--temperature T] [--wild W] [--seed S] [--match <model run folder>]` and
  `... report`. Strategies are a tiny scoring language that our own code interprets; model text is parsed or
  rejected, never executed. Two dice controls (blind, hill) share every model run's first population, parents
  and budget; a model is credited only where it beats the better of the two, and an "after N usable proposals"
  curve is read only against a dice control matched to that model run (--match). A run folder refuses other
  code (fingerprint in levers.json). Data in
  `../data/lm_inspire/<run>/` (levers.json, proposals.jsonl, raw_rNNN.json stored before parsing,
  final.json). The randomness switch is `sample={...}` on `LM.generate` / `worker.generate`; absent means greedy.
  The grammar lever (`--grammar`, models only; folder suffix `_g`; PLAN.md 21c): the model writes exactly as without it;
  only an answer the parser cannot read is asked for again (`LM._ask`): "\nAnswer:" is appended (or not, if the parser
  would read it as the end of the model's own trigger: `grammar.ask_text`) and one answer line is drawn with every token
  held to the language (`grammar.Mask`), in at most `inspire.ANSWER_TOKENS` (96) more tokens. Per-answer records (asked,
  why, cut, kept probability, squeezed) are stored in raw_rNNN.json `info` and summarised in final.json `held`. It is
  `grammar=` on `LM.generate` / `worker.generate`; absent changes nothing. The search fingerprint (levers.json) covers
  worlds.py and inspire.py only; each stored round of model outputs records the generation code (grammar.py, model.py,
  worker.py) and torch/transformers versions in `gen`, and a folder refuses to draw a round under another record. Tests:
  `tests/test_grammar.py` (needs both tokenizers in the HF cache; about 80 s).
  The second review (2026-12-05) found that with the real models most asked lines are chosen by the mask, not the
  model: their unusable ideas lie outside the language (nested features, 5+ terms). So a held model whose pooled
  mask-decided share is above 25% is read as "model plus mask repair against dice" (PLAN.md 21c, fork 18); the report
  prints that share and the gate line (mean difference over seeds, 4 decimals). Pilot 2 is in
  `../data/lm_inspire/_pilot2_2026-12-04/`; the replay remakes it at the data root. Pilot 3's job and checks
  (run_pilot3.sh, regen_check.py, round1_check.py, replay_pilot2.py) are in `../results/inspire_pilot3_2026-12-05/`;
  the job checks each held run's round 1 right after its search and stops on a lever fault. Both checks exit 0 same,
  2 differs, 1 crashed. The gate is read from `report --seeds 0-2`. A finished held run is reused as it is, so after any
  change to grammar.py, model.py or worker.py delete every `*_g` folder before rerunning: the job refuses held runs of
  other generation code, and the report marks a setting that mixes generation records (MIXED GENERATION CODE).
  Pilot 3 ran on 2026-12-07 (49 min, every check passed): held Qwen +0.0191 over the better dice on seeds 0-2 (model plus
  mask repair, mask decided 78.9%), held SmolLM2 -0.0166 (61.0%); PLAN.md 21c "Pilot 3". Fork 19 (model or mask) is
  Wes's call before more 4090 time on the lever. Verification, analysis scripts and a copy of the exact code that made
  it: `../results/inspire_pilot3_2026-12-05/read_2026-12-07/` (the code is not in git).
  Form controls (fork 19 option f, PLAN.md 21c "Form controls"): `python -m precog.lm.inspire_form gates|run|read`
  (CPU only). Two proposers with no model (shape, mix) write lines of the form mask repair gave held Qwen's lines; the
  module reuses inspire.py's loop and leaves inspire.py, grammar.py, model.py and worker.py untouched. `gates` (G1 loop
  byte-identical, G2 round-1 parents equal Qwen's, G3 form within 0.04) is written once per form fingerprint; `run`
  does the 400 dice seeds first and checks them against the scratch population, then the passing forms, and prints no
  form score; `read` applies the fixed rule and writes `stage1_<sha8>.json`. The form fingerprint (FORM_SHA) covers
  inspire_form.py above `def _form_sha(`: once form runs exist the constructions are frozen (`gates` refuses other
  form code). Data in `../data/lm_form/`; tests `tests/test_inspire_form.py` (95, about 20 s). Stage 1 (2026-12-08):
  outcome C (mix 0.8398 below the dice bar 0.8462, g +0.0137); files in `../results/form_controls_2026-12-07/`.
  Stage 2 (held Qwen, seeds 3-34, 4090, 2026-12-08) ran from `../results/inspire_stage2_2026-12-08/run_stage2.sh`.
  Each search's output was sealed in `sealed/`, and `read_stage2.py` read only after all 32 runs had finished; it
  replays every run byte for byte with `verify_stage2.py`.
  Outcome S2-3, "No lead over the bar": mean 0.8434, d -0.0028, interval -0.0122 to +0.0066, mask decided 79.8%.
  The inspiration lever is parked, and T3a is next (PLAN.md 21c "Form controls, Stage 2 result", fork 19 closed).
- T3 is redesigned (PLAN.md section 21b: fit-rule traces). Design panel files: `../results/t3_design_2026-12-04/`.
  An unfinished run is summarised into `summary_partial.json`; `summary.json` always means a finished run.
  The gate rules (two parts per gate, three outcomes) are in PLAN.md section 21 and were fixed before any answer was read.
- T3a (PLAN.md 21b, "T3a built up to its 4090 pilot" and "Pilot result"). Built 2026-12-08; the pilot ran the same
  day (2 h 06 min): GO for both models, through the lift clause (worked|new over FRa +0.249 Qwen, +0.179 SmolLM2,
  trained side). Rules fit every trial in only 11% / 6% of outputs, there is no gain on held-out families, and FRa-pad
  is dropped. Results in `../results/t3a_pilot_2026-12-08/`. Modules: `fitrule.py` (FR3
  procedure and trace checker), `solvetrace.py` (S+), `t1b.py` (planted-idea matrix, broken verdicts and broken trace
  checkers, independent prompt reader, hash ledger, tracking file), `worker3.py` (prefixed generation, training with
  another target cut, tokenizer job; `model.py` and `worker.py` untouched), `t3a.py` (arm targets, planted agents,
  pilot). `python -m precog.lm.t3a prep|run|read|agents [--root] [--models qwen,smol] [--no-probe]`, data in
  `../data/lm_t3a_pilot/`. `prep` writes `prereg.json` (go/no-go rule, code hashes, planted agents) before any
  training set and refuses other `worlds.py`/`fitrule.py`/`solvetrace.py` code; `run` is resumable and never retrains
  an adapter for a stored reading; `read` verifies `hashes.jsonl` before any verdict. Pilot adapters and probes train
  at 1 row x 8 passes per optimizer step (`t3a.TRAIN_BS`/`TRAIN_ACCUM` via `worker3.train`): Qwen's FR+ rows do not fit
  the 0.55 VRAM cap at `train_lora`'s default 4 x 2 (first attempt, 2026-12-08). Fork 21 (decided (d)): the DARKTOWER block
  also trains every arm at 1 x 8, and retrains T2's O arm at 1 x 8 rather than reusing T2's 4 x 2 adapters.
  The pilot job (Wes's GPU time,
  about 2 h on the 4090): `bash /d/Precognition/results/t3a_pilot_2026-12-08/run_pilot.sh`, log
  `../t3a_pilot_2026-12-08.log`; it runs the tests first and copies the code it ran with into `code_at_run/`. Tests:
  `tests/test_fitrule.py test_t1b.py test_solvetrace.py test_t3a.py` (62, about 1.5 min, CPU; `conftest.py` makes T2's
  worlds once per session with T2's own code, about 16 s). Open: fork 20 (copier vs the 0.20 drop; T3b's follower test).
  T3a's DARKTOWER block (PLAN.md 21b "T3a DARKTOWER block"; built 2026-12-08, ran on DARKTOWER
  2026-12-09/10 in 16 h; result: T3b's condition met for Qwen, not for SmolLM2; readings, `block.json` and `block_read.txt`
  in `../results/t3a_block_darktower/`, adapters on DARKTOWER): FR+, FRa, S+, solver-taught and format-only, 2 models x 3 seeds (T2's pool_s0-s2), all 30 adapters at
  1 x 8, read on 3,200 fresh dev worlds, plus the forced readings of FR+ and S+. It ends in T2's gates and the T3b
  condition per model. `python -m precog.lm.t3a_block prep|run|read [--root] [--t2 <T2 folder>] [--models] [--no-probe]
  [--quick]`, data `../data/lm_t3a_block/`; it runs on DARKTOWER only (one experiment, one machine). Job:
  `bash tools/darktower/dispatch.sh submit precog_t3a_block tools/darktower/jobs/t3a_block.cmd`, about 20 h on the 3090
  (17-23, estimated from the pilot). The job checks free VRAM, snapshots its code (`tools/darktower/snapshot_code.py`),
  runs the tests and a `--quick` smoke run, then `prep --t2 D:\Precognition\data\lm_idea` (byte-compares T2's worlds and
  training sets), `run` and `read`; results land in `D:\Precognition\results\t3a_block\` there. Tests:
  `tests/test_t3a_block.py` (13, about 3.5 min; fake workers as planted agents, gate code checked number for number against
  `idea.summary`). Re-read on CPU: `... t3a_block read --root ../results/t3a_block_darktower`. `solvetrace.py` is frozen by
  its prereg and `ST.check` can raise on model text: use `t3a_block.s_check`. Open: fork 20 (decides T3b: Qwen's follows
  share 0.396 is under option (a)'s 0.42) and fork 22 (the form-mix line of T3a's arms; CPU).
- Collective evolution (PLAN.md Part V; built 2026-12-11, **not run**: submission and the number of runs are Wes's call,
  fork 23). Five members, ten generations, three arms: `niche` (worth = exam problems only you solve), `score`
  (November's rule), `mute` (niche's rule, nobody teaches). `python -m precog.lm.collective bench|prep|run [--runs N]
  [--quick]` and `python -m precog.lm.collective_read [--partial]` (CPU; replays every decision from stored answers), data
  `../data/lm_collective/`. `prep` freezes the rule, the number of runs and the hashes of collective.py,
  collective_worker.py, tasks.py, loop.py, population.py, model.py, worker.py and worker3.py: while its folder is in use,
  do not edit those. collective_read.py is not frozen. `collective_sim.py` (planted learners; `power`) is CPU only and never a
  result. Job: `tools/darktower/jobs/collective.cmd`. Tests: `tests/test_collective.py` (23, about 10 s).

## DARKTOWER (second GPU box, RTX 3090)
Same conventions as MO57 (`D:\UEProjects\MO57\CLAUDE.md` § The second PC). For this project:
- Worker lives at `D:\Precognition` on DARKTOWER with the same layout as here (code, `.venv`, `data`, `models`, `jobs`,
  `results`). Models were copied over the LAN by `tools/darktower/setup.sh`; it runs with `HF_HUB_OFFLINE=1`.
- `tools/darktower/dispatch.sh submit <name> <job.cmd>` syncs the working tree and starts the job as a scheduled
  task; `status <name> [file]` tails the log (and one more file in `jobs/`, e.g. `idea_t2.out`, where a job's
  progress lines go); `fetch <remote> <local>` copies results back. Job files: `tools/darktower/jobs/`.
  The task name must start with `precog` for `status` to list it.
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
- Qwen2.5-1.5B ships `repetition_penalty: 1.1` in its generation config and `LM.generate` inherits it;
  SmolLM2 ships none. Every stored Qwen result was produced at 1.1. When adding generation options,
  leave the key out unless it is set: passing `None` or 1.0 changes Qwen's behaviour.
- `train_lora` cuts targets at `max_target_tokens` (256) without warning while generation allows 300.
  1.4-2.5% of stored Part III training rows were cut (found 2026-11-20; PLAN.md fork 11).
- In job `.cmd` files test failure with `if not %errorlevel%==0 (` at top level, never `if errorlevel 1`:
  a python that is killed or crashes natively exits with a negative code, which `if errorlevel 1` takes for
  success (the job then walks on to "ALL DONE"). The older job files still use `if errorlevel 1`.
- A statistic used as a pass/fail gate must first be computed for the teacher itself, exactly, on the same
  worlds. The "halving the evidence lowers the score" gate was dropped because the taught tweak rule barely
  has that property (found by review on 2026-11-21, before any run).
- ... and for the planted cheaters, not only the planted follower. A forced-prefix drop above 0.20 was meant to prove
  that a model follows its written rules, but a copier that answers with the names its line mentions drops 0.282 on
  the trained side (relay 0.788, more than the follower). Only the share of forced answers that act on the forced
  rules separates them (follower 1.000, every cheater at most 0.172). Found 2026-12-08 while pinning the planted
  agents; PLAN.md fork 20.
- Before fixing a gate on a few seeds against dice, run the dice population on the CPU (about 1 s per 1,000-proposal
  run once the worlds are cached) and print where the pilot's seeds sit in it. Pilot 3's seeds 0-2 drew a better-dice
  bar of 0.8408 against a 400-seed mean of 0.8462, which moved Qwen's lead from +0.0137 to +0.0191 (found 2026-12-07).
- A three-seed pilot's lead, and every pattern described from it, is a draw, not a property of the proposer. Held
  Qwen's +0.0191 on seeds 0-2 became -0.0028 on seeds 3-34. Its mask-decided lines, as good as its own lines within a
  round at seeds 0-2 (+0.012), were worse at 32 seeds (-0.018, p 0.0002). Before planning on a pilot's described
  pattern, give it a fixed-n confirmation on new seeds (found 2026-12-08).
- A control must differ from the arm in one thing only, and planted learners that learn nothing are the check. The first
  no-exchange control also lacked selection, and credited exchange with what selection did (found 2026-12-11, before any run).
- A model proposer's prompt must give it nothing the blind proposer lacks except the model itself: no
  worked example in the instructions. The first lever smoke run "won" by copying a good example strategy
  written into the language description (found and removed 2026-12-04).
