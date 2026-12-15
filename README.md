# Precognition

This project began with one question about an image model: **can cheap internal signals rank candidate prompts before
you pay for a full generation?** It has since become a series of experiments on small language models that teach,
repair and select each other. Every verdict comes from code: an answer key, a simulator or a checker. No judge model and
no human rating is involved in the language-model work. It all runs on one RTX 4090, with long jobs on a second machine
with an RTX 3090.

Negative results are kept and reported as plainly as positive ones. Gates and rules are written down before the data
they judge exists.

## The five parts at a glance

| Part | Started | Question | Where it stands |
|---|---|---|---|
| I. Image internals | 10 Nov 2026 | Do SDXL's text encoder and early attention predict whether an image will meet its prompt? | Mostly no. The exception is spatial layout. No early-screening policy beat simply finishing more seeds. |
| II. Image weights | 10 Nov 2026 | Which text-encoder parts matter, and do cheap signals predict the damage from removing one? | One of 88 blocks matters, replicated on a second machine. Damage ranking is mostly noise. |
| III. Two models teaching each other | 12 Nov 2026 | Can two small language models improve and repair each other on checkable problems? | Yes, modestly. A partner helps most by solving what the student failed. A competing population of five collapsed into near-copies. |
| IV. Ideas judged by running them | 20 Nov 2026 | Outside arithmetic, can a model learn to find things that work in a world it cannot see? | Models learn taught rules and visible procedures on trained families. Nothing carries over to new kinds of world yet. |
| V. Collective evolution | 11 Dec 2026 | Can a group of separate models, evolved as a group, become more than its best member? | Built and tested on CPU. Not yet run on the models. |

## Part I: can an image model's internals predict the outcome?

**Setup.** SDXL base 1.0 generates images from prompts with checkable requirements: objects, counts, colours, spatial
layout and attribute binding. An object detector and a vision-language model score each image against its checklist.
Signals from inside the model (text-encoder outputs, cross-attention at early iterations) are compared with simple
baselines: a one-shot LLM rewrite of the prompt, a decoded early-step preview, and just finishing more seeds.

**Gate 0, can the measurements be trusted?**

| Check | Result |
|---|---|
| Same request twice gives a pixel-identical image | Pass |
| Attention capture on vs off gives a pixel-identical image | Pass (recomputed attention matches the UNet's own output, cosine 1.0) |
| Different seed gives a different image | Pass |
| Evaluator re-run agrees with itself | Deterministic by construction |
| Evaluator agrees with human labels on 200 images | **Not done.** The blind labelling sheet is built. Every image-track number is unvalidated until it is |

**Findings** (2,160 controlled generations, 3,560 ablation images, a frozen-selector test on 100 unseen prompts):

- A one-shot LLM rewrite of the prompt gave no measurable benefit (-0.02, interval -0.05 to +0.01).
- Trying more seeds is a strong baseline: a random seed scores 0.72, the best of eight 0.94.
- For objects, colours and counts, a decoded early preview predicts the outcome better than the internals do. This was
  replicated on 100 unseen prompts.
- **Spatial layout is the exception.** Attention predicts it from the first iteration, while the preview is at chance until
  iteration 7. This replicated twice, but only as one simple hand-built feature; the fitted model did not transfer.
- No early-screening policy has beaten finishing more seeds at equal compute.

Measured cost: 4.6 s per image at 1024 px and 30 steps, 10.8 GB peak VRAM; the evaluator takes 0.25 s per image.

## Part II: which parts of the text encoder matter?

Each of SDXL's 88 text-encoder blocks was replaced by its average output, and the images were regenerated.

- **One block is critical: the first attention layer of the large encoder.** Removing it costs 0.43 of the checklist
  score. It is the only block that survives correction for 88 comparisons, and it held up on four new seeds on a
  different GPU (6,957 more images).
- An earlier claim of small mid-layer effects was withdrawn: it came from a baseline that scored unusually well on two seeds.
- How much the picture changes is predictable early (rank correlation with the final change: attention at iteration 7
  0.65, the predicted image at iteration 7 0.99). Whether that predicts *task* damage cannot be judged: with one real
  effect among 88, the damage ranking is mostly noise.
- A built-in check passes: ablating CLIP-L's last layer changes nothing, because SDXL never reads that layer.

## Part III: two small language models teaching and repairing each other

Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct, two different model families, work on 10 kinds of problem at 3 levels
of difficulty with code-computed answers (arithmetic, remainders, sorting, string reversal, base conversion, linear
equations, word problems and more). The only channel between them is training data: one model solves fresh problems,
code keeps the solutions whose answer is right, and the other is LoRA-trained on them. Every condition gets the same
number of examples and training steps.

| Question | Answer |
|---|---|
| Can one model teach the other? | Yes, in both directions (+3 and +7 points). But a random sample of the partner's checked work is no better than the model's own. |
| Does a partner add anything over practising alone? | Yes, when it supplies solutions to the problems the student failed: +3 and +5 points after three rounds. One seed. |
| Does improvement compound over rounds? | Weakly. Most of the gain comes in the first two rounds. |
| Does a taught model teach better? | In one direction (+6), though over half of that comes from the teacher practising at all. In the other direction it is worse than a self-trained teacher (-3). |
| Can one model repair a damaged partner? | Its skills, yes: 88% to 107% of the lost accuracy across three damage seeds. Its identity (which answers it gets wrong), only as far as fine-tuning allows, which is not much. |
| Does a competing population of five improve? | Individuals, yes (+9 points on average). The group as a whole, barely (+2, not significant). Survival went by accuracy, so it became five near-copies of the stronger model within three generations. One run. |

## Part IV: judging ideas by running them

Arithmetic has an answer key; a new idea does not. So this part builds small worlds with invented rules that exist
nowhere else ("exactly two of these three key-holders must be on shift", "one runner must hand over directly to
another"). A model reads a table of trials from a hidden world and proposes one action it has not seen tried. Code runs
the action in the hidden world and reports whether it worked. A **twin world** with the same names and trials but a
different hidden rule tells whether the model used the evidence: any habit that ignores outcomes scores the same in both.
Fixed reference programs (a guess, a one-trial tweak, a simple counter, the exact solver) give the lines to beat.

- **T2: does the instrument register a skill that was taught? Yes, for both models** (5 h on the 3090, 3 seeds). Answers
  chosen by a simple one-edit rule teach that rule (+0.13 to +0.20). The exact solver's answers, also given without any
  working, barely teach (+0.02 to +0.05). The gain is imitation: 76% to 83% of the taught models' new answers are ones
  the rule would give. On kinds of world held out of training, nothing new appears.
- **The inspiration lever: can a model propose better search strategies than dice?** Strategies are written in a tiny
  scoring language that our own code interprets, so no model text is ever executed. A three-seed pilot showed Qwen ahead
  of the better of two dice-driven searches (+0.019). On 32 fresh seeds the lead was gone (-0.003, interval -0.012 to
  +0.007). And about 80% of Qwen's answer lines had been decided by the grammar mask that keeps answers in the
  language, not by the model. The lever is parked.
- **T3a: does a visible, checked procedure teach more than the same answers alone? Yes, on trained families** (16 h on the
  3090, 30 adapters). Training on the rules that fit the trials, plus the answer, beats training on the answer alone by
  +0.30 (Qwen) and +0.09 (SmolLM2). The exact solver written out as checked steps beats its bare answers by +0.19 and
  +0.14. There is no gain on held-out families. The written rules are mostly wrong: they fit every trial in only 3% to 13%
  of outputs.
- **Next, T3b**, the loop outside arithmetic: models learning from each other's checked traces. It is not built yet. It
  waits on a decision about how to test that a model actually follows its own written rules (a planted copier passes
  the first test that was proposed).

## Part V: collective evolution

In Part III's population the average member improved but the group did not, because survival rewarded accuracy and the
strongest model's near-copies took over. Re-choosing five of the stored members by what each adds to the group gives
+0.020 on the test (interval +0.005 to +0.037) with no new training. Part V builds on that.

Five members evolve for ten generations; each generation one dies and one is born. No weights pass between members. A
newborn trains from its body's base weights on at most 600 solutions that code has checked. There are three arms:

| Arm | Who survives and breeds | Who teaches the newborn |
|---|---|---|
| niche | whoever solves exam problems that no other member solves | the other parent, plus the dead member that solves most of what the living group has lost |
| score | the most accurate (Part III's rule) | as in niche |
| mute | as in niche | nobody: the parent just gets two more tries |

**Verdict:** collective evolution counts as shown only if three things hold on a test that no decision ever saw: the
niche group beats the mute group (the exchange), it beats its own founders (the evolution), and it beats its own best
member given five tries per problem (the group). Each is one number per run, with a 95% interval over runs.

A simulation with planted learners, fitted to Part III's stored answers, ran the real code before any GPU hour. It changed
the design twice:

- **"Group beats its best member" decides nothing alone.** Two different model families beat one model's retries even
  when nothing is learned. The comparison with the mute arm carries the verdict.
- **The first control was unfair.** It removed selection as well as exchange, and so credited exchange with what selection
  did. It was replaced by the mute arm.

With six runs, the simulation reaches the verdict in 87% of studies where teaching works as planted, and in 4% where
nothing is learned. If real teaching is weaker than planted, six runs will usually say "not shown". Six runs take about
60 hours on the 3090 at the old generation speed; the job measures a faster batch size in its first minutes. Running it
and choosing three or six runs are open decisions.

## What none of this shows

- The image results rest on an evaluator that has not yet been checked against human labels.
- Language-model problems are short and synthetic, and every one has an answer key or a simulator. Nothing here measures
  open-ended growth or anything like general intelligence.
- The models have about 1.5 billion parameters, and there are only two families.
- No model changes its own weights or the training code. A fixed script outside the models runs every step.

## How the work is checked

- **Rules before data.** Each experiment writes its gates, sizes and code hashes into a `prereg.json` before any answer
  exists, and refuses to reuse a folder under different code.
- **Planted agents.** Every gate is first run on stand-ins whose true skill is known: a follower, copiers, cheaters, and
  learners that learn nothing. A gate that a planted cheater passes is redesigned.
- **Stored raw, read later.** Model outputs are stored and hashed before they are scored. The reading is recomputed on CPU
  from the stored outputs alone, and checks the hash ledger first.
- **Fixed-n confirmation.** A pilot's lead is a draw, not a property. Held Qwen's +0.019 on three seeds became -0.003 on
  32 seeds.
- **One GPU job per process.** On Windows the driver lends system RAM when VRAM fills, which freezes the machine instead of
  raising an error. So every GPU job runs in its own capped subprocess, and the orchestrating process never imports torch.
- **No model text is ever executed.** Proposals are parsed into a small language that our own code interprets, or rejected.

## How to run

Requirements: Python 3.11 or later (developed on 3.13) and an NVIDIA GPU: about 11 GB for SDXL, about 16 GB for the
image judge, and well under 14 GB for the language-model work. Packages:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install diffusers transformers accelerate peft safetensors pydantic pillow numpy scipy scikit-learn pytest omegaconf
```

Models and paths come from environment variables (`precog/config.py`, `precog/lm/__init__.py`): `PRECOG_SDXL_CKPT` for
the SDXL checkpoint; optionally `PRECOG_DETECTOR`, `PRECOG_VLM` and `PRECOG_DATA` (working data is kept outside the
checkout, in `../data`); and `PRECOG_LM_QWEN` and `PRECOG_LM_SMOL` for local copies of the two language models
(Hugging Face ids by default).

**Image track (Parts I and II)**

```bash
python -m pytest -q tests/test_core.py         # CPU only, mock adapter
python -m precog selfcheck                     # Gate 0 reproducibility; exits 1 on failure
python -m precog run --arm A --split all --seeds 0-1 --capture
python -m precog eval                          # detector + VLM judge, in a separate process from generation
python -m precog report --out report.html      # gallery with per-requirement verdicts
python -m precog label-sheet --n 200 --out label.html
python -m precog agreement                     # evaluator vs human labels
python -m precog x1 --seeds 0-1                # Part II: ablate each text-encoder block
python -m precog analyze stage2                # predictor validity (also: analyze x1)
```

**Language-model track (Parts III to V).** Every command is resumable and has a `--quick` smoke mode with tiny sizes in its
own folder.

```bash
python -m precog.lm.round r0|r1|r2|r3|summary  # III: baselines, first exchange, does a taught model teach better
python -m precog.lm.restore --damage-seeds 0,1,2
python -m precog.lm.loop --rounds 3            # III: partner filling gaps vs practising alone
python -m precog.lm.population --arm both      # III: population of five
python -m precog.lm.idea select|prep|run|summary         # IV: T2, the hidden-worlds instrument
python -m precog.lm.inspire search --proposer blind|hill|qwen|smol   # IV: the inspiration lever (and: report)
python -m precog.lm.t3a_block prep|run|read              # IV: T3a, visible procedures
python -m precog.lm.collective bench|prep|run --runs 6   # V: collective evolution
python -m precog.lm.collective_read                      # V: the reading, CPU only
python -m precog.lm.collective_sim power                 # V: planted-learner power simulation, CPU only
```

CPU tests for the language-model track are in `tests/`, one file per module (`test_worlds.py`, `test_t3a_block.py`,
`test_collective.py` and others). `tools/darktower/` sends long jobs to the second GPU machine (`dispatch.sh submit`,
`status`, `fetch`). Job files are in `tools/darktower/jobs/`, and each runs its tests and a smoke run before the real work.

## Where to read more

- [`PLAN.md`](PLAN.md): the plan for every part, the review of the original specs, every gate as written before its run,
  the results of Parts IV and V, and the open decisions (section 24).
- [`reports/research-log/research_log.pdf`](reports/research-log/research_log.pdf): the research log, entries 1 to 9
  (Parts I to III, up to 13 November), with figures and an independent re-analysis. Later results are in `PLAN.md`.
