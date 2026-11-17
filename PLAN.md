# Precognition — local plan for the "Model Intent Compiler" spec

Date: 2026-11-10. Sources: ChatGPT specs MIC v0.1.0 (Part I) and NMF v0.1.0 (Part II).

**Status (2026-11-10):** Stage 0 harness built and run on SDXL. Waiting on the human labelling pass for Gate 0.

| Gate 0 item | Result |
|---|---|
| Same request twice is pixel-identical | **Pass** |
| Capture on vs off is pixel-identical | **Pass** (recomputed attention matches the UNet's real attention output, cosine 1.0) |
| Evaluator re-run agrees with itself | Deterministic by construction (argmax-free P(yes) from logits; identical on repeat) |
| Evaluator vs human on 200 images | **Not done** — `label.html` is ready for Wes |

Measured: 4.6 s/image and 10.8 GB peak for SDXL at 1024px, 30 steps; evaluator 0.25 s/image.
Baseline arm A (raw prompts, 120 tasks x 2 seeds), fraction of requirements met by the *unvalidated*
evaluator: single 1.00, two_objects 0.96, complex 0.90, color 0.88, spatial 0.73, binding 0.73, counting 0.35.
Known evaluator weakness from my own spot check of 8 images: counting over-counts when the detector
puts two boxes on one object (1 clear error in 2 counting images checked). Do not tune this by eye;
tune it against the labels.

## 1. Verdict

The spec is a well-hedged but generic scaffold. About 80% of it is infrastructure and caveats; the
research content is one question, and that question is narrower than the spec makes it sound.

- **As a product** (black-box prompt optimizer): low novelty. This is published territory
  (Promptist 2022, OPT2I 2024, and several shipping tools). Worth building only as the harness for the research.
- **As research**: one piece is worth testing — *can cheap internal signals rank candidate prompts
  before paying for a full generation?* Everything else in the white-box section is either already
  known, or has no plausible mechanism (an LLM reading static weights of a 2.6B-parameter UNet).
- **As scoped**: roughly 5x overbuilt for one person on one 4090. FastAPI + React + Postgres + MLflow +
  job manager + 7 docs files come before a single result. This plan cuts all of that until a gate earns it.

My rough odds (judgment, not measurement): the feedback loop beats one-shot LLM rewriting on SDXL ~70%;
internal signals beat text-only prediction ~60%; they also beat the dumb "decode an early preview and
judge it" baseline ~30%; a full white-box optimizer wins at equal GPU-seconds ~20-25%.
A clean negative result is the most likely outcome, and the plan is built so that it arrives cheaply.

## 2. Claim check

### 2.1 The five references (all fetched 2026-11-10)

| Citation | Exists? | What it actually is | Supports the spec? |
|---|---|---|---|
| "MIT CSAIL: Sparks of Weight-Space Programming (2026)" | Yes | A **blog post** dated 2026-11-02 (8 days old, not peer reviewed, self-described "very early results"). LLMs read/edit weights of tiny nets (17k-weight MLPs; 131k weights of a 0.8B LM). No image models, no prompt optimization. | **No.** Its own negative result: a behaviour could not be detected from weights alone, only once attention patterns were supplied. That argues *against* §10.2 weight inspection and for activations. Scale gap to SDXL/FLUX is 4-6 orders of magnitude. |
| "Prompting Hard or Hardly Prompting" (CVPR 2024) | Yes | Gradient-based inversion of an image into a readable prompt (PH2P). | Prior art, not support: Objective B (prompt inversion) is already done white-box. |
| "Dual Inversion…" arXiv 2607.26735 | Yes (ACM MM 2026; label drops the subtitle) | Prompt from VLM+CLIP+LLM, structure from DDIM **noise** inversion. Abstract only was read. | Cuts against the spec: the authors treat gradient prompt inversion as unstable and put the fidelity in the noise, not the wording. |
| Diffusers FLUX pipeline docs | Yes | `prompt_embeds` / `pooled_prompt_embeds` accepted; CLIP-L + T5-XXL encoders. | Yes, narrowly: embedding-space input is mechanically possible. |
| T2I-CompBench (NeurIPS 2023) | Yes | 6,000 compositional prompts + metrics. | Yes: usable task source. |

No citation was fabricated. Two of five are mislabelled in weight (a week-old blog post presented as
"MIT CSAIL" research; an inversion paper that points the other way). "GPT-6 Astra" in the non-goals
was not verified and does not matter.

### 2.2 Technical claims

Prior-art names below are from my own knowledge (cutoff June 2026), not re-fetched this session.

| Spec claim | Assessment |
|---|---|
| Static weight inspection can guide optimization (§10.2) | **Reject.** No mechanism, no supporting evidence, the one cited source contradicts it. Keep only architecture introspection needed to place hooks. |
| Tokenization / truncation awareness helps (§10.3) | **True and trivial.** CLIP's 77-token window silently drops text. This is a free deterministic lint, not research. Ship it in Stage 0. |
| Text-embedding distances predict useful prompt changes (§10.4, Experiment 1) | **Weak prior.** Distance has no direction toward "better", and CLIP text encoders are known to be near bag-of-words on composition. Costs milliseconds to test, so test it, but expect little. |
| Cross-attention carries usable signal (§10.6) | **Best-supported claim.** Attend-and-Excite (2023) showed neglected subject tokens have weak early-step attention and that this predicts omission. But see next row. |
| Routing internals through an LLM to rewrite text is the right use of white-box access (§10.9-10.10) | **The weak point of the whole design.** With white-box access, direct methods exist: attention guidance, embedding optimization (PEZ, DPO-Diff), noise optimization (InitNO, ReNO). The spec's Groups A-D never compare against them. The only defensible reason to go through text is amortization: a readable prompt that works across seeds with zero inference overhead. That must be the stated goal and the baselines must include the direct methods. |
| "Predict useful modifications before generating an image" (ChatGPT's closing pitch) | **Conflates two things.** Only text-encoder features are truly pre-generation. Attention features need the first k denoising steps, i.e. 10-20% of a generation. And at that point there is a dumb competitor: decode the predicted clean image at step k and judge it directly. The spec has no such baseline. |
| Seed is one knob among many (§3.4) | **Understated.** Initial noise fixes much of the layout. Budget-matched "same prompt, N seeds, keep the best" is missing from the comparison groups and is the baseline most likely to embarrass a prompt optimizer on single-image goals. |
| A reusable model-specific rule base / "compiler" (§12) | **Metaphor oversells.** A compiler preserves semantics; this is cached stochastic search. "Magic phrase" findings have historically not survived a model version. Conditional on everything before it. |
| Evaluation by CLIP similarity + VLM critique (§8) | Spec's caveats are correct but it under-ranks the risk. The evaluator is the binding constraint: if evaluator-vs-human disagreement exceeds the effect size between methods, no downstream result means anything. Must be Gate 0, with numbers. |
| Stats: "appropriate tests" (§15.6) | Right in spirit, unspecified. Fixed below: paired by (task, seed), bootstrap over tasks, one pre-registered primary metric. |
| Hardware tiers (§5.6) | Plausible. Gradients through SDXL fit in 24 GB with care; through a 12B FLUX-class model they do not without heavy compromise. |

What the spec gets right and this plan keeps: mock adapter first; provenance on every artifact;
separate dev/selection/held-out seeds; per-requirement scores with hard-constraint ranking; the
ablation ladder in §10.11; equal-compute (not equal-generation-count) comparison; negative results count.

## 3. Local facts (checked 2026-11-10)

- RTX 4090, 24 GB, **19.8 GB in use right now** (ComfyUI Desktop and the UE editor are both running). Runs need those closed; I will ask, never kill.
- Python 3.13.14, Node 24. `uv`, `conda`, `ollama` are not on PATH in Git Bash. 529 GB free on D:.
- HF cache holds only faster-whisper. No diffusers model is cached. ComfyUI Desktop is installed and may already have SDXL/FLUX checkpoints on disk (not located yet) — reuse before downloading.
- Wan2GP is driven through its Gradio UI by Playwright; it cannot expose hooks or embeddings. It is not usable as the research backend. Use diffusers directly in a project venv.
- `D:\Precognition` is empty and not a git repo.

## 4. Decisions

1. **Target model: SDXL base 1.0.** Fits the 4090 with gradients, UNet cross-attention is the best-understood instrumentation target, and it still fails often enough on composition to leave headroom. Cost: results may not transfer to newer DiT/T5 models, where prompt sensitivity is lower. A second model is a Stage 4 replication, not a starting point.
2. **Stack: Python package + CLI + SQLite + content-addressed artifact folder + static HTML report.** No FastAPI, React, Postgres, MLflow, Docker or job manager until Gate 1 passes.
3. **Never co-load generator and judge.** Pipeline runs in phases (generate all → unload → evaluate all) so 24 GB is enough.
4. **Local models only** for optimizer LLM and VLM judge, via the existing `D:\ChatBot` stack.
5. **Primary metric, fixed now:** per-task fraction of requirements satisfied, averaged over 8 held-out seeds, on held-out tasks. Paired bootstrap over tasks, 95% CI.

## 5. Stages and kill gates

### Stage 0 — harness and evaluator validity
Build: schemas, mock adapter, SDXL adapter, SQLite + artifacts, CLI (`gen`, `eval`, `run`, `report`), token-truncation lint, hook framework that logs text-encoder outputs and per-token cross-attention summaries at 3 early steps.
Tasks: 120 (60 dev / 60 test), from T2I-CompBench categories plus ~20 hand-written; each task is a prompt plus a checklist of machine-checkable requirements.
Evaluator: open-vocabulary detector for presence/count/spatial, local VLM yes/no questions for attributes and style. CLIP score recorded but not in the primary metric.

**Gate 0** (all must hold):
- Same request run twice gives a byte-identical image; hooks on vs off gives a byte-identical image.
- Wes labels 200 generated images against their checklists. Evaluator agreement ≥ 0.85 on object presence, ≥ 0.75 on count / attribute binding / spatial. Any category below its bar is removed from the primary metric, in writing, before Stage 1.
- Evaluator re-run on the same images agrees with itself ≥ 0.95.

### Stage 1 — black-box baselines at matched budget
Budget per task: 32 generations of search, then 8 held-out seeds for scoring.

| Arm | Description |
|---|---|
| A | Raw prompt |
| A+ | Raw prompt, best-of-N seeds (single-image objective only) |
| B | One-shot LLM rewrite, no feedback |
| C1 | Random mutation search |
| C2 | LLM-guided search with evaluator feedback |

Every generation logs the cheap internals from Stage 0, so Stage 2's dataset is a free by-product (~15-20k rows).
Estimated cost: ~2,400 images per arm, a few GPU-hours each (estimate; measured in Stage 0).

**Gate 1:** C2 beats B on the primary metric on test tasks by ≥ 5 points with the CI excluding zero. If not, the feedback loop buys nothing on this model, white-box headroom is doubtful, and the project writes that up and stops (or repeats once on SD 1.5).

### Stage 2 — the actual question, answered offline
No new optimizer. On Stage 1 logs, predict per-requirement pass/fail on held-out **tasks** from:

1. prompt text features only (independent sentence encoder)
2. + the model's own text-encoder features (truly pre-generation, ~ms)
3. + early-step cross-attention features (costs k of 30 steps)
4. early-preview baseline: decode predicted clean image at step k, run the evaluator on it (same cost as 3)

Report AUROC and, more importantly, selection regret when picking the best of 8 candidate prompts.

**Gate 2:** tier 3 beats tier 1 by ≥ 0.05 AUROC **and** matches or beats tier 4 at equal compute. If tier 2 alone clears the bar, that is the strongest possible result (free prediction). If only tier 4 works, the finding is "multi-fidelity early stopping is enough; internals add nothing" — publishable, and the white-box optimizer is cancelled.

### Stage 3 — white-box optimizer (only if Gate 2 passes)
D = C2 plus (a) the Stage 2 predictor as a pre-filter (screen 4x the candidates with partial runs, fully generate the top quarter) and (b) attention summaries in the LLM's context. Ablate a and b separately.
Extra comparison arms the spec omitted: an attention-guidance method and embedding-offset optimization, both scored on the same held-out seeds.

**Gate 3:** D dominates C2 on the quality-vs-GPU-seconds curve on test tasks, CI excluding zero.

### Stage 4 — conditional
Replicate on one DiT/T5-class model; only then consider the rule base, web UI, and anything called a compiler.

### Cut or deferred from the spec
Weight statistics (§10.2); Postgres, MLflow, Docker, S3; React UI and SSE API; persistent job manager; evolutionary search (optional arm, not required); activation-patching framework (§10.7-10.8) until Gate 2; Phases 9-10; video/3D/audio.

## 6. Open forks for Wes

1. **SDXL vs a newer model as the testbed.** Recommendation: SDXL, for the reasons in §4.1.
2. **200-image labelling pass.** Gate 0 needs about an hour of your judgment; there is no honest substitute.
3. **Optimizer LLM strength.** A weak local LLM handicaps arms C2 and D equally, so the comparison stays fair, but absolute gains will look smaller than with a frontier model.

---

# Part II — Neural Model Foundry folded in (added 2026-11-10)

Source: ChatGPT spec "Neural Model Foundry v0.1.0" (NMF). The project now has two tracks on one harness:

- **Track I (inputs)** — Part I above: fixed model, find better inputs.
- **Track W (weights)** — this part: fixed task profile, change the model.

## 7. Verdict on the NMF spec

Same pattern as the first spec, more extreme: careful hedging wrapped around a premise the cited
evidence does not support, plus ten phases ending in "recursive improvement".

- **The headline idea (an LLM reasons about weights and edits a multi-billion-parameter model better
  than gradient methods) has essentially no support.** Both cited sources, read in full, say the opposite.
- **The practical idea (a pruned coding specialist) has a strong, cheap competitor the spec never names:**
  just use the next-smaller model in the same family, or quantize. Pruning has to beat both.
- **One piece is worth doing and it is cheap:** measure whether component importance is task-specific
  at all, and whether cheap proxies predict real ablation damage. That is the same statistical question
  as Track I Stage 2, so the two tracks share analysis code and one experiment outright (§10).

My rough odds (judgment, not measurement): a structurally pruned variant lands on the memory/quality
frontier against quantization + smaller sibling ~15%; component importance is meaningfully
task-specific ~50%; LLM-guided selection beats random/proxy-greedy selection ~30%; LLM-guided editing
beats a LoRA fine-tune at equal GPU-seconds ~5-10%.

## 8. NMF claim check

### 8.1 References (fetched 2026-11-10; the two PDFs were read from extracted text)

| Citation | Exists? | What it actually says | Effect on the spec |
|---|---|---|---|
| "Sparks of Weight-Space Programming" (blog, 2026-11-02) | Yes; "GPT-6 Astra" is the model named on the page | The Qwen3.5-0.8B "weight edit" was **not** from reading weights: the model had a Python kernel, practice problems and up to 50 forward passes of the target. The edit removed one direction from two MLP layers. MATH-500 went 7.9% to 48.1% at 50 passes, but only 12.3% / 14.1% at 10 / 25 passes. No LoRA or fine-tuning baseline. One other small LM could not be improved. | This is feedback-driven search that ends in a direction ablation (the same family as "abliteration"), starting from a model with a fault. It is not evidence for reasoning-guided weight engineering, and it was never compared with a gradient baseline. |
| "Replicating Weight-Space Programming", Alan Turing Institute, 17 pp. | Yes | Writing weights reproduces for tiny game networks, but amounts to "compiling hand-designed programs": on a task with no program to compile (digit classification) the written networks scored 50% vs 82% for a trivial template classifier. Reading weights "is mostly reading the input layer" and falls to chance when weights are shuffled. Auditing detects poisoned small models but never finds the trigger. | The spec's summary ("promising but limited… shallow") is accurate but soft. The replication directly undercuts §10 and NMF-006 at any useful scale. |
| Cus-Prun (ACL Findings 2025) | Yes | Neuron-level pruning at a 25% ratio, no post-training, on Llama3-8B / Mistral-12B / Llama2-13B / Llama3-70B base models, multilingual and domain tasks. | Real prior art for specialization-by-pruning, but on 8B+ models and not on coding. Whether it holds at 1-3B is open. |
| Wanda, SliceGPT (ICLR 2024) | Yes (from my knowledge, not re-fetched) | Activation-aware unstructured pruning; row/column deletion. | Usable baselines. Wanda sparsity gives no speed or memory gain on a dense GPU runtime. |
| Jiunsong/SuperGemma-4-12b-abliterated | Yes; 51 downloads/month | Self-reported gains (HumanEval+ 18 to 46, MBPP+ 13 to 81) against a "Gemma 4 12B original" baseline of GPQA 10.0 / MMLU-Pro 17.0. Google's card reports 78.8 / 77.2 for the same model. | The card's baseline is ~60 points below the vendor's, so its evaluation harness is not trustworthy. **Dropped as a target.** |
| google/gemma-4-12B-it | Yes; 11.95B, multimodal, Apache 2.0 | — | 24 GB in bf16 for weights alone: cannot be held editable on this 4090. Deferred indefinitely. |
| nnsight | Yes | PyTorch activation-intervention library. | Optional; plain forward hooks (already built and verified here) cover what is needed. |

### 8.2 Technical claims

| Spec claim | Assessment |
|---|---|
| An LLM agent can propose effective weight modifications from internal measurements (§10, NMF-006) | **Very weak prior.** See both sources above. Kept only as a late, gated arm with LoRA and random baselines at equal GPU-seconds. |
| Capabilities map to identifiable components that can be removed for a specialist (§9) | **Open, and testable cheaply.** If coding-importance and general-importance rankings of components correlate above ~0.9, there is nothing to specialize away. This is Gate W2. |
| Dictionary / semantic probing and a feature catalog are the foundation (§5-6) | **Mostly skip.** The spec itself says correlation is not enough; go straight to causal ablation. Sparse autoencoders are out of scope. |
| Pruning yields a smaller, better specialist (§9.5, NMF-004/008) | **Baseline set is incomplete.** Missing: the smaller sibling model. Added as a required arm. Quantization usually wins the memory axis outright. |
| Unstructured sparsity does not imply speed; abliteration is not pruning (§8.2, §4.3) | Correct. |
| Recursive optimizer improvement (§12, NMF-010) | **Cut.** No design at this scale can separate it from extra compute or selection on noise; the spec's own §12.5 lists why. |
| Evolution controller, six UI workspaces, lineage graph (§11, §17) | **Cut** until a gate shows there is something to evolve. |
| Generated code must run sandboxed (§19.4) | Correct and a real local problem: **neither Docker nor WSL is installed here.** See fork 4. |

## 9. Track W stages and kill gates

Model: **Qwen2.5-Coder-1.5B-Instruct** (fp16 ~3 GB; leaves room for hooks, gradients and LoRA), with
**Qwen2.5-Coder-0.5B-Instruct** as the smaller-sibling baseline. Neither is on disk yet.

### Stage W0 — language-model harness and eval validity
Add an LM adapter beside the SDXL adapter (same store, same provenance, same capture/hook module).
Evals, greedy decoding: coding = HumanEval+ and MBPP+ (execution-based); regression = fixed subsets
for arithmetic reasoning and instruction following. Efficiency = peak VRAM, tokens/s, checkpoint size.

**Gate W0:** same eval run twice gives identical per-item results; paired-bootstrap CI half-width on the
coding score is ≤ 3 points (otherwise enlarge the set before any comparison); sandbox decision made.

### Stage W1 — conventional baselines first (this is the bar)
fp16 original; 8-bit and 4-bit quantized; smaller sibling; LoRA fine-tune at a fixed GPU budget;
Wanda 50% unstructured; structured pruning (layer drop, head and MLP-channel removal) at 10 / 20 / 30%.
Output: one Pareto table (coding score, regression score, peak VRAM, tokens/s).

**Gate W1:** does any structurally pruned variant sit on the frontier against {quantized original,
smaller sibling}? If not, pruning-for-specialization is dominated in this family. Track W continues
only as science (W2), with no "specialist model" deliverable.

### Stage W2 — causal importance vs cheap proxies (twin of Track I Stage 2)
Ablate each layer's attention and MLP block (56 components), then heads inside the top layers.
Record a damage vector: coding loss, regression loss. Then test two things:
1. **Task specificity:** rank correlation between coding-importance and general-importance.
2. **Proxy validity:** do one-forward-pass scores (Wanda-style activation norms, gradient x activation)
   predict measured ablation damage on held-out components? Same AUROC / selection-regret code as Stage 2.

**Gate W2:** rank correlation < 0.9 **and** a proxy that beats random selection on held-out components.
If importance is not task-specific, the specialization premise is dead and W3 is cancelled.

### Stage W3 — LLM-guided selection and editing (only if Gate W2 passes)
Agent with typed tools proposes prune sets or bounded patches under the hypothesis contract.
Baselines at equal GPU-seconds: random, proxy-greedy, LoRA. Held-out eval the agent never sees.

**Gate W3:** agent beats proxy-greedy with CI excluding zero. Beating LoRA is the stretch result.

### Cut or deferred from the NMF spec
SuperGemma and Gemma 4 12B; probe dictionary and feature catalog; sparse autoencoders; evolution
controller and autonomy modes; recursive improvement; UI workspaces; multimodal-pathway removal;
knowledge distillation; the `shared/ mic/ nmf/` repo reorganisation (the existing `precog/` package
stays, with an `lm` adapter added beside `sdxl`).

## 10. Combined tests (where the two tracks genuinely share work)

| ID | Test | Why it is one experiment, not two |
|---|---|---|
| **X1** | **Ablate SDXL's own text encoders, score with the image evaluator.** Layer-level attention/MLP ablation of CLIP-L (12 layers) and OpenCLIP-bigG (32 layers): 88 ablations x 20 dev tasks x 2 seeds, ~4.5 GPU-hours. Then head-level inside the layers that matter. | It is NMF-003 (causal component importance) run on Track I's model with Track I's evaluator, so it needs no new model, eval or sandbox. It also gives Track I *interventional* variation in the internals: if an ablation's effect on early cross-attention predicts its effect on the final image, that is direct evidence for Stage 2; if not, Stage 2's odds drop before Stage 1 is paid for. |
| **X2** | **Compress the judge.** Quantize the Qwen2.5-VL judge to 8-bit and 4-bit and re-score against the Gate 0 human labels. | Uses Track I's human labels as ground truth for a Track W compression measurement. Practical payoff: a judge under ~8 GB can stay loaded next to SDXL, removing the generate/evaluate phase split. |
| **X3** | **One predictor-validity module.** "Does a cheap signal predict the outcome of an expensive intervention on held-out units?" | Identical analysis for Stage 2 (internals to image outcome) and W2 (proxy scores to ablation damage): AUROC, selection regret, paired bootstrap, split by held-out task or component. Written once. |
| **X4** | **One agent-arm protocol.** Hypothesis contract, typed tools, equal-compute baselines, evaluator the agent cannot touch. | Stage 3 and W3 are the same experiment design with different action spaces. |

Not combined on purpose: the coding benchmarks and the image task set stay separate (nothing to share),
and no test requires both the SDXL and LM models loaded together.

## 11. Order of work (single GPU queue)

1. Track I Gate 0: human labelling of 200 images, agreement numbers, threshold tuning.
2. **X1** — runs on what already exists; cheapest test that informs both tracks.
3. Track I Stage 1 (black-box arms) and Track W W0 (LM harness) interleaved.
4. X2 once labels exist. Then Stage 2 / W2 on the shared module (X3).
5. Stage 3 / W3 only for whichever track passed its gate.

## 12. Additional forks for Wes

4. **Sandbox for generated code.** No Docker or WSL here. Options: install WSL (real isolation), or run
   benchmark solutions in a restricted subprocess (temp dir, timeout, no inherited environment), which
   is weaker. Recommendation: install WSL before W0 executes any model-written code.
5. **Agent model for W3 / Stage 3.** The cited results used a frontier model with a code kernel. A local
   model will likely under-perform as the agent; a frontier model is a paid API and needs your approval.
   Not needed until a gate passes.

---

# Part III — Two-model mutual improvement (added 2026-11-12, at Wes's direction)

Direction change: steer the project toward recursive improvement, pictured as two models that improve
each other and then get better at improving each other. Part II cut "recursive improvement" because
the NMF spec's version (an agent editing weights by reasoning) had no measurable design at this scale.
This part restores it in a form that can be measured on one GPU.

## 13. The design

| Choice | Decision | Why |
|---|---|---|
| Who | Two different small open models: Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct | Different families, so each has something to teach; both train on a 4090 in minutes |
| Channel | **Training data only.** The teacher solves fresh problems with worked reasoning; a code checker keeps solutions whose answer is right; the student is LoRA-trained on them | It is the one "models talking to improve each other" mechanism with solid precedent, and every step is checkable. No weight edits by reasoning, no code execution |
| Tasks | 10 families x 3 difficulty levels with code-computed answers (arithmetic, modular, sorting, string ops, linear equations, base conversion, word problems) | Evaluation needs no judge model, so the evaluator-validity problem of Track I does not arise |
| Budget | Same number of training examples and the same LoRA steps for every condition | Otherwise "improvement" is just more compute |
| Splits | dev (selection), test (reporting), final (untouched until the study ends); training pools share no question with any of them | Guards against selecting on noise and against leakage |

## 14. What "better at improving each other" means here

- **Level 1 — improvement.** Student test accuracy after training on the partner's verified solutions,
  minus its base accuracy.
- **Level 2 — better improver.** Take a model's improved version T1 and its original T0. Both teach the
  same base student from the same fresh problem pool at the same budget. The level-2 number is
  (student taught by T1) minus (student taught by T0). Positive means improving the model made it a
  better teacher. This is the quantity the whole direction rests on.
- **Level 3 — compounding.** Repeat: does the level-2 gain persist, grow or vanish over rounds?

## 15. Controls (each one rules out a cheap explanation)

| Control | Rules out |
|---|---|
| Same problems with only the ground-truth answer, no teacher reasoning | "Any verified data helps; the teacher's reasoning adds nothing" |
| Self-training on the student's own verified solutions | "A partner is unnecessary" |
| Partner solutions without the checker | "Verification is unnecessary" |
| Three training seeds per level-2 arm | Selection on training noise |
| Teacher chosen on dev, effect reported on test | Selection on evaluation noise |

## 16. Stages and gates

| Stage | Work | Gate |
|---|---|---|
| R0 | Base accuracy of both models; each attempts problem pool 1 | Eval is deterministic; base accuracy leaves headroom (not near 0 or 1) |
| R1 | First exchange with all four conditions, both directions | Partner-taught student beats its base on test with the interval excluding zero. If the answer-only control does as well, the teacher's role is nil and the design needs a harder channel |
| R2 | Level-2 test, three seeds per arm | T1-taught minus T0-taught, interval excluding zero |
| R3+ | Alternate rounds, track level-2 gain per round | Stop when it is indistinguishable from zero two rounds running |

My rough odds before data (judgment): level 1 positive ~85%; partner reasoning beats answer-only ~50%;
level 2 positive and distinguishable from noise ~30%; level 2 still positive by round 4 ~10%.
The likely shape is a quick gain that saturates as both models converge on the same verified data.

### Results so far and follow-ups (2026-11-13)

First full run (research log, entry 4): R1 positive in both directions (+0.034, +0.069) but not clearly
better than self-training; R2 mixed (+0.052 one way, -0.024 the other); restoration recovers capability
(88-104%) and only part of identity. Running now:

| Run | Machine | Question |
|---|---|---|
| `round r3` + `restore --damage-seeds 0,1,2` | 4090 | Three seeds on every control; taught teacher from other seeds; self-trained teacher as the level-2 control; restoration over three damage seeds with a same-wrong-answer identity measure and an undamaged-fine-tuned ceiling |
| `loop --rounds 3` | DARKTOWER | Does improvement compound over rounds, and does gap-filling from the partner (learn what you failed from the one who solved it) beat self-training at equal budget? Also tracks problems solved by at least one of the pair |

The loop runs entirely on DARKTOWER with its own `data/lm`; do not merge its numbers with the 4090's.

## 17. What this does not test

It is not self-modification: no model changes its own weights or the training code, and a fixed
script outside both models runs every round. A positive level-2 result would show that teaching
skill can be raised through an exchange, on synthetic verifiable tasks, with models of ~1.5B
parameters. It would not show open-ended capability growth. Code lives in `precog/lm/`.
