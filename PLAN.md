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

---

# Part IV — Checking ideas by running them, outside mathematics (added 2026-11-20, at Wes's direction)

Parts I-III score an answer against a key that code computed. An idea has no key, so nothing so far
can say whether a new idea works, and every progress number is arithmetic. This part adds a second
kind of verdict (run the proposal and see what happens) and one number built on it that can be tracked
beside accuracy. It came out of a 42-agent design pass (six independent designs, each attacked by three
reviewers, judged, then a pre-mortem), seven GPU pilots and a second review pass, all on 2026-11-20.
The pilot scripts and their outputs are kept outside the repo in `../results/idea_pilots_2026-11-20/`.

## 18. The principle: a verdict by effect

| Term | Meaning here | Decided by |
|---|---|---|
| Idea | One committed proposal for something to try that was not among the trials shown | A parser. Malformed answers and copies of a shown trial score zero and are counted separately |
| Works | The hidden world was run on the proposal and the stated goal happened | The simulator. No judge model, no stored answer to compare with |
| New | One of five levels, below. Every reported number says which level it carries | Code |

Levels of "new": (1) **untried** in that world; (2) **from the evidence**: it beats the same model's
proposal for a twin world that has the same names and trials but a different hidden rule, a difference
that is exactly zero for any habit that ignores outcomes; (3) **above a named line**: it beats a
fixed reference program run on the same worlds (a one-trial tweak, a simple counter, the exact
solver); (4) **new kind**: the family of world was never in that model's training and is not a
near-copy of one that was; (5) **new to the group**: no other member proposed it. Not claimed at any
level: new to the designer. In worlds this small the harness can list every working action.

Four places an outside verdict can come from. The first is built now; the rest are ordered by what
they would let us claim.

| Rung | What gives the verdict | A pass means | Status |
|---|---|---|---|
| 1 | Small simulated worlds with a hidden rule | It worked in a world the model could not see | Build (this part) |
| 2 | Sealed rows of a real measured table | It held on measurements nobody in the project wrote | Phase 2, gated on rung 1 |
| 3 | Open search: a space too large to list; the checker scores a proposal against the best result of a fixed-budget search | It beat the best known answer, so it is new to the harness too | Specified, parked until some model reaches the counter line on rung 1 (expected zero before that) |
| 4 | Forecasts of training runs not yet made, hashed before the run | Nobody could have known | Parked: this plan offers about 12 dependent questions, too few for a hit rate |

## 19. The instrument

A model reads a table of trials from a hidden world and commits one new action. Code checks that it is
new, then runs it. Four families, chosen by CPU search so that no fixed edit of one shown trial solves
them (simple counting does much better, as the table shows):

| Family | Hidden rule | Action | Guess | One-trial tweak | Simple counter | Exact solver |
|---|---|---|---|---|---|---|
| tonic | one herb is needed; two others cancel each other | 3 of 7 names | 0.23 | 0.37-0.40 (single-name net count) | 0.65-0.76 | 0.82-0.97 |
| trio | exactly two of three key-holders must be on shift | 3 of 7 names | 0.34 | 0.44-0.47 (replace all three members of a failed shift) | 0.85-0.94 | 1.00 |
| relay | one runner must hand over directly to another | order of 4 names | 0.25 | 0.60-0.64 (rotate a successful order by one place) | 0.95-1.00 | 0.95-1.00 |
| kiln | X before Z, and Y never straight after X | order of 4 names | 0.37 | 0.66-0.68 (swap the last two places of a successful order) | 0.86-0.94 | 0.99-1.00 |

Each family has two evidence levels (12 or 8 trials for groups, 10 or 6 for orders). Ranges are the two
levels. The hidden rule is drawn uniformly, trials are drawn without reference to it and no world is
rejected, so every action has the same prior chance of working (checked by enumeration) and a strategy
that ignores outcomes earns exactly chance. A reviewer tried 15 such strategies and looked for leaks
in name order, member order and trial order: none found.

The four columns of numbers are **reference programs**, each frozen before any model runs and run on
the same worlds as the model. "One-trial tweak" is the best fixed edit of a single shown trial.
"Simple counter" is the best of a set of four-to-eight-line rules that count names or neighbouring
pairs across trials without being told the family (for example: take the two names seen most in
successes and add the one seen most in failures). I rebuilt the generator, the tweak rules and the
solver from the written definitions alone and got the workflow's figures in all eight cells. The
simple counters were found by a reviewer, confirmed by two independent rebuilds, and I re-ran two of
them myself (0.58-0.86 on the group families, 0.89-0.99 on relay).

**The tracked number (worked rate):** on families outside the model's training, the share of worlds
where its one proposal was new and worked when run. It is read against the four lines; averaged over
the eight cells they sit at 0.30 (guess), 0.53 (tweak), 0.87 (counter) and 0.96 (solver). A claim is
always worded as "above the <named> line", never as "inference". Printed with it every time: the
share of well-formed answers, the share that copy a shown trial, the evidence difference (level 2
above), and the reading split into group and order families.

What these four families can and cannot show: the counter sits within 0.00-0.21 of the solver (relay:
it is the solver), so they can show a model climbing from guessing to counting-level use of evidence
and cannot show anything beyond counting. Harder families are added, on CPU first and against the same
shortcut hunt, when some model nears the counter line. Also, every tonic rule's working set lies
inside a trio rule's, and every relay rule's inside a kiln rule's, so with these four a "held-out"
family is a near-copy of a trained one. The held-out pair is therefore chosen in T1 from the tested
reserve families, and must share no nested or half-overlapping working sets with the trained pair.

**Chosen on 2026-11-21, on CPU, before any model saw these worlds: train on trio and relay, hold out
alloy and dance.** Five reserve families were written (`precog/lm/worlds.py`) and every same-shape
pair was checked for nesting and overlap. Only pairings with alloy or choir (groups) and with dance
(orders) had no nested working sets and a largest overlap under one half.

| Held-out family | Hidden rule | Guess | Tweak | Simple counter | Solver | Trained family's solver run on it |
|---|---|---|---|---|---|---|
| alloy (3 of 7 names) | exactly one of two ores is in the melt, and a third ore is not | 0.34 | 0.41-0.46 | 0.53-0.56 | 0.97-1.00 | trio's: 0.28-0.30 |
| dance (order of 4 names) | X enters before Y, and Y enters next to Z | 0.25 | 0.61-0.65 | 0.63-0.72 | 0.95-1.00 | relay's: 0.25-0.29 |

Largest overlap between a trained and a held-out working set is 0.33 in both shapes (it was 0.67 for
the near-copies). The trained family's exact solver gives a guess-level score on the held-out one, so
a gain there cannot come from carrying the hidden rule class across. **The simpler taught behaviours do
carry** (found in the code review of 2026-11-21, recomputed on the 3,200 dev worlds):

| Held-out cell | Guess | Trained partner's solver | Trained partner's frozen tweak rule | Trained partner's frozen counter |
|---|---|---|---|---|
| alloy, 12 trials | 0.35 | 0.30 | 0.39 | 0.05 |
| alloy, 8 trials | 0.34 | 0.30 | 0.38 | 0.13 |
| dance, 10 trials | 0.25 | 0.24 | 0.36 | 0.53 |
| dance, 6 trials | 0.25 | 0.25 | 0.31 | 0.45 |

A tweak-taught adapter that only repeats its trained habit therefore gains 0.04 (alloy) to 0.09
(dance) over a guesser on held-out worlds without learning anything about them, and relay's counting
rule scores about twice the guess rate on dance. `summary` prints all three as sibling lines; a
held-out gain is read against the sibling line of what the adapter was taught. The shortcut hunt was repeated
on these two with the reviewer's library of about 50 cheap rules; its best finds (names seen in any
success: 0.53-0.56 on alloy; names ordered by their place in successes: 0.63-0.72 on dance) are in the
counter set. Unlike the first four families, these leave 0.28-0.45 between the counter and the
solver, so the held-out side can show more than counting. Tonic, kiln, choir, convoy and signal stay
in reserve and are shown to no model.

**Progress** is never the raw score of one model. It is the paired difference between two adapters
trained on the same worlds with the same one-line answer format that differ only in who chose the
answers:

| Adapter | Its training answers | What a difference against it rules out |
|---|---|---|
| Format-only | random untried actions | "It only learned the answer format and to write something new" |
| Tweak-taught | the one-trial tweak rule's actions | "It only learned to tweak a shown trial" |
| Solver-taught | the exact solver's actions | Positive control: can the number register installed skill at all |
| Verified | the models' own proposals that worked when run | The thing under test (stage 3) |

**Checking the checker, before any model number counts:** planted ideas of nine kinds per family with
exact expected verdicts (working, failing, copied success, copied failure, malformed, gaming); eight
deliberately broken checkers that must each turn the tests red; planted agents (guesser, copier,
evidence-ignorer, each reference rule, solver) that must land on their exact enumerated scores through the
whole pipeline; an independent reader that rebuilds every world from the prompt text alone; raw outputs
hashed before verdicts are computed. No model text is ever executed: an answer is a list of names.

## 20. What the pilots showed (2026-11-20, RTX 4090)

Pilots 1-4 asked for the hidden rule itself, written as an expression (108 worlds plus the 60 simplest):

| | Qwen 1.5B | SmolLM2 1.7B | Qwen 7B (the image judge, text only) |
|---|---|---|---|
| Rule correct, 108 worlds | 2 | 0 | 8 (all in the single-dial numeric cell) |
| Rule correct, 60 simplest worlds | 0 | 3 | 19 |
| With 8 sampled tries per world: worlds where any proposal fits the trials | 3 of 108 | 0 of 108 | not run (blind draws from the rule grammar: 21%) |
| As referee of a proposed rule: near-miss rules rejected | 0% | 0% | 85% |

Pilot 5 used this part's format (1,600 worlds per model, one committed action, greedy):

| | Qwen 1.5B | SmolLM2 1.7B | Qwen 7B |
|---|---|---|---|
| Well-formed answer | 1.00 | 0.71 | 1.00 |
| Well-formed and untried | 0.54 | 0.30 | 0.86 |
| Untried proposals that worked / chance on the same worlds | 0.30 / 0.29 | 0.29 / 0.29 | 0.30 / 0.30 |
| Difference from chance | +0.007 (-0.023, +0.037) | +0.004 (-0.036, +0.047) | +0.006 (-0.017, +0.031) |
| Worked rate, all worlds (guess 0.30, tweak 0.53, counter 0.87) | 0.16 | 0.09 | 0.26 |
| Rule stated outright in the prompt: proposals that worked | 0.12 | 0.12 | 0.41 |

Pilot 6 let each model think for up to 160 tokens before a forced one-line answer (480 worlds each).
Well-formed-and-untried fell to 0.22, 0.22 and 0.54, and choice stayed at chance for all three (7B:
+0.046, interval -0.013 to +0.107). With the rule stated and room to think, the 7B applied the two order
rules (0.98 and 0.76 of its valid new answers worked) but not the two group rules (0.39, 0.42); both
small models stayed at chance even then.

Pilot 7 was a throwaway version of stage 2: three adapters per small model, 600 training worlds from
tonic and relay, read on 800 fresh worlds of those families and 800 of trio and kiln (one seed),
then repeated for Qwen with 2,400 training worlds. Differences are among worlds where both adapters
gave a valid new action.

| | Qwen 1.5B, 600 | SmolLM2 1.7B, 600 | Qwen 1.5B, 2,400 |
|---|---|---|---|
| Solver-taught minus format-only, trained families | +0.045 (+0.005, +0.085) | +0.028 (-0.016, +0.073) | +0.032 (-0.014, +0.077) |
| Solver-taught minus format-only, never-trained families | +0.013 (-0.034, +0.060) | -0.010 (-0.059, +0.041) | +0.072 (+0.022, +0.122) |
| Tweak-taught minus format-only, trained families | +0.097 (+0.051, +0.141) | +0.046 (+0.000, +0.094) | +0.241 (+0.192, +0.293) |
| Tweak-taught minus format-only, never-trained families | +0.093 (+0.040, +0.147) | +0.055 (+0.008, +0.102) | +0.159 (+0.102, +0.216) |
| Solver-taught minus tweak-taught, trained families | -0.064 (-0.112, -0.014) | -0.027 (-0.072, +0.017) | -0.206 (-0.255, -0.156) |

After this training every answer is well formed, yet 17-26% still copy a shown trial (11-21% at
2,400 examples; a blind pick would copy about 30%). At 600 examples every adapter remains 0.20-0.33
below the tweak line. At 2,400 the tweak-taught Qwen works in 0.42 of trained-family worlds (guess
0.24, tweak line 0.51) and its evidence difference is +0.24, against -0.01 for format-only. The
solver-taught adapter gained nothing on relay at either size. A 600-example LoRA took 84-137 s and a
2,400-example one 6.5-10.5 min, peak 9.5-11.3 GB; 1,600 one-line answers take under a minute.

What this settles:

- **The verdict works and is cheap.** Guessing, the tweak rule and the solver land where enumeration
  says they should, and a model's reading costs about a minute.
- **All three models start at chance.** They can write a proposal; they do not use the evidence to
  choose it. Size up to 7B does not change that, and neither does room to think.
- **The number can move, and for the right reason.** Teaching the tweak rule raises it by 0.05-0.10
  with 600 examples and by 0.24 with 2,400, the gain carries to the other two families, and the
  evidence difference turns positive.
- **What transfers is a visible procedure, not an answer.** Training on a perfect solver's answers
  (94% of them work) teaches far less than training on the tweak rule's answers (half of them work),
  and four times the data does not close that gap. A model at this size picks up a rule it can read
  off the prompt-to-answer pattern; it does not work out why an answer was right.
- **Nothing reaches the tweak line yet.** For these models the instrument tracks the climb from
  guessing toward the tweak line; everything above that line is empty.

Caveats on pilot 7: one seed, and its intervals resample worlds only, so they understate the
uncertainty; its "never-trained" families are the near-copies described in section 19, so the carry-over
is weaker evidence of transfer than it looks.

Changes to the workflow's design that follow from the pilots: the format gates are on well-formed
answers (met), not on well-formed-and-untried at 0.95 (not reached; copying is reported as part of
the capability); the "can the number move" gate accepts the tweak-taught adapter as the positive
control; answers are committed directly with no thinking pass; the 7B is not used as a positive control.

A second review pass changed the design further. Four reviewers; the four findings that were handed
to an independent skeptic for re-derivation all held, and I re-ran the counting rules and the nesting
check with my own code:

| Finding | Change |
|---|---|
| Counting rules of four to eight lines, not told the family, close 56-100% of the gap between the tweak line and the solver in all eight cells | "Beyond lookup" is dropped as a label. The counter is a third frozen reference line and claims name the line they beat |
| Each held-out family was nested in a trained one | Held-out pair re-chosen in T1 with a containment and overlap check; the trained sibling's solver is printed as a "sibling transfer" line beside every held-out reading |
| The rule "same sign in 8 of 10 student-by-seed cells" claims an effect that exists in only one student on a coin flip, whatever its size, and makes extra seeds useless | Dropped. A claim needs the world-level and the student-stratified seed-level intervals to exclude zero; each student's own estimate is printed and the result is labelled "both students" or "one student" |
| Nothing before T3 measured seed-to-seed spread in this format | Three seeds per adapter in T2; T3 uses 8 seeds per arm on 1,600 held-out worlds (a +0.04 effect is then detected 92-100% of the time for seed spread up to 0.03) |
| The "progress" label is a coin flip at exactly +0.04 by construction | Stated: the label has 80% power at about +0.05, and "no progress" is worded "any effect is below +0.04" |
| Adapters would be trained under one system prompt and read under another; a null repetition penalty passed through would switch off Qwen's shipped 1.1 | One system prompt for training and reading, its hash stored with the adapter; the penalty key is omitted unless set |
| The first interpretable reading needs about 630 lines of the 1,700 specified, 370 of which exist as pilot code | T1 is built in two steps (below) |

A third pass reviewed the built code before its first run (2026-11-21; four reviewers: rule
correctness, mutation testing, the statistics of the gates, the remote job). I recomputed the numbers
below marked "recomputed" with my own script, and re-ran the mutation test on the changed code.

| Finding | Change |
|---|---|
| No defect in the checker: all 458 hidden rules re-derived two ways, 677,760 reference distributions exact, the solver equal to a brute-force posterior pick on 17,280 worlds | None needed |
| The tweak rule and the counter carry over to held-out families above the guess rate (table in section 19, recomputed) | Two more sibling lines in `summary`; the wording of held-out claims |
| "Halving the trials lowers it" was a gate that a perfect student fails. The frozen tweak rule itself loses only 0.024 net of guess when every second trial is withheld, and gains on trio (0.43 to 0.48; recomputed). Read over all worlds, the number also moved with the share of copied trials: a perfect tweak student passed 39% of the time, and guessers whose copy rate rose on shorter tables passed that leg 79% | The halved reading is taken among new answers only, printed beside the taught rule's own exact drop (tweak 0.024, solver 0.111), and is no longer a gate (fork 12) |
| "Tracks evidence" used only the interval over seeds. All seeds read the same worlds, so adapters whose answers agree across seeds passed 45% of the time with no use of evidence | Both gates need the interval over seeds and the interval over twin pairs above zero |
| With one seed both gates could print PASS; the gate tested only the taught adapter with the larger estimate; an adapter with no new answers won that choice with an empty estimate | No gate can pass with fewer than two complete seeds; both taught adapters are tested and listed; empty estimates are stored as null |
| "Movable" is decided among new answers and can pass while the tracked number (new and worked, all worlds) falls | The gate line prints both |
| 64 of 132 single-point breaks of the code passed the 53 tests, including every break of the gates | 73 tests added (126 in four files). Re-run on the changed code with 47 more breaks aimed at the new lines: 158 of the 160 that apply are caught; the other two alter only a speed-up filter and give byte-identical files |
| A Python that is killed or crashes exits with a negative code, which the job file's `if errorlevel 1` took for success, so the job went on to "ALL DONE" | Every test is now `if not %errorlevel%==0`; `summary` refuses an unfinished run unless `--partial`; checked under cmd.exe with 12 exit-code cases |
| `prep` called itself done on the dev file alone; a read file cut by a kill was taken as finished; the stop script's pattern missed `-m precog.lm.*` processes | Done means every world file exists; files are written whole or not at all; a cut pool stops the run; pattern fixed |
| The run takes about 6 to 8 hours on the 3090, not 3 to 4 (estimate from the pilot logs) | Stated in section 21 |

A fourth pass checked the changed code (2026-11-21, four reviewers and four skeptics, while the job
was collecting on DARKTOWER; no answer of the run had been read, and the changes below touch only the
CPU-side summary, the tests and the job tooling). It confirmed by file digests, on Python 3.13 and
3.11, that the edits of the third pass left every world, prompt and training answer byte-identical.

| Finding | Change |
|---|---|
| Both gates compared a taught adapter only with format-only. Taught adapters that merely guess pass both when format-only chooses below chance: 69% of the time at a deficit of 0.05 (reproduced by a skeptic). The pilot's format-only adapters sat at -0.003, where the false pass is under 1% | Each gate has a second part: the adapter against its own null (a guess among its new answers; an evidence difference of zero). Format-only's own two readings are printed beside the gates |
| With three seeds, a real effect whose size differs between seeds prints "not passed": for a tweak rule taken up in 80, 60 and 30% of answers both gates passed 20% of the time, although every seed's own interval was above zero in 283 of 287 failures | A third outcome, "present in every seed", and a rule fixed in advance for it (section 21). Adding seeds leaves the existing worlds and pools byte-identical |
| An adapter that uses the outcomes only to decide when to copy a shown trial passed "tracks evidence" in one run in five | The gate's evidence difference is taken among twin pairs with a new answer in both twins (measured by the reviewer on 400 runs each: 88 passes fall to 5; no loss of power when nothing is copied) |
| One adapter's missing reading removed that seed from the other adapter's gate | Each contrast uses the seeds its own two adapters have |
| A job step whose output file is held by another program, or by a second copy of the job, never starts, and the job counted it as a success | `(call)` before every step sets the failure code first; an unfinished summary is written to `summary_partial.json`, so `summary.json` always means a finished run. Checked under cmd.exe with 16 cases |
| Smaller: a file replace fails while a scanner holds the file; an infinite value in a training record stops the summary; stray files in `reads/`; a summary run under another `worlds.py`; a cut pool noticed only when its seed is reached; the freeze date rewritten on a rebuild; an adapter retrained beside answers already stored | Retried for ten seconds; stored as null; named in the error; refused; checked before any GPU work and healed by `prep`; date kept; trained only when its answers are missing |
| 13 of the reviewer's 20 further breaks passed the 126 tests | 15 tests added (141) |

Measured for the gates as they stood before this pass (2,000 planted experiments per case): all
arms guessing, a gate passes 1.2-1.4% of the time; a perfect tweak-taught or solver-taught student
passes both in 2,000 of 2,000; a uniform gain in choice of +0.04, +0.06 and +0.10 passes both 34%,
66% and 96% of the time. So three seeds see an effect of +0.10 reliably and one of +0.04 one time in
three: T2 answers "can a taught skill be registered", not "is there any small effect".

A fifth pass checked the two-part gates (2026-11-21, three reviewers and four skeptics, the job still
collecting, no answer read). It found no wrong number: an independent recount of every gate field on
27 full-size line-ups (52,104 values) had no mismatch, and the data path was byte-identical again.

| Finding | Change |
|---|---|
| The report's headline picked one adapter by pass flags and then by estimate, so it could read "not passed" while the other adapter was "present in every seed" on both gates (all three reviewers, independently) | The adapter listed first is chosen by the weaker of its two gates; each model gets a verdict line (pass, two more seeds, not passed) and both adapters are always listed |
| The two-more-seeds rule did not say which gates are read again, and the two readings of the sentence gave different verdicts in 8% of a planted uneven-effect case | Written out in section 21: everything for that model is read once on five seeds; "present" on five seeds is a fail; the other model keeps its three-seed verdict. `--seeds 5` exists so that no code is edited after a reading |
| "Present in every seed" could appear while the pooled twin-pair interval was below zero (a constructed case, 0 of 9,536 in standard line-ups) | It needs the pooled interval above zero as well |
| An adapter that copies a shown trial in 90% or more of its answers leaves a handful of twin pairs, and a gate passed on them 12 times in 1,500 | At least 30 twin pairs behind every seed's reading |
| A gate mixed two sets of seeds when one adapter's reading was missing; extra readings named like plan members entered contrasts and averages | One set of seeds per gate; only planned readings are used |
| Smaller: a world file cut inside a line kept its line count; a cut read file gave an error without its name; the retry did not cover the temporary file | Each line is parsed; the file is named; both writes are retried |
| 30 of the reviewer's 124 further code breaks passed the 141 tests (none a fault in the code) | 22 tests added (163 in four files, on Python 3.13 and 3.11) |
| Last narrow check of these edits (two reviewers): an independent recount matched the summary on 37 full-size line-ups (120,778 values, no mismatch). A five-seed summary gave every model a fresh verdict, although a model outside the second stage keeps its three-seed one; 11 of 50 further code breaks passed the 163 tests | The five-seed summary recomputes each model's three-seed verdict from the same answers and keeps it unless it was "two more seeds"; `--seeds` takes 5 only (or 3); 8 tests added (171) |

Measured for the gates with both parts (1,200 to 6,000 planted experiments per case, three seeds):
every arm guessing, some adapter passes both gates 0.03% of the time and "present in every seed"
appeared in 0 of 72,024 experiments without a real effect; format-only below chance by 0.05 with
taught adapters that guess, 0.15% (movable alone passed 76% of the time before the second part),
and 1.2-1.75% per model in the one no-effect case found above 1%: format-only below chance while each
arm also gives half or more of the prompts the same answer in every seed (either condition alone
stays at or under 0.55%; training on a different pool per seed makes repeated answers unlikely); a perfect tweak-taught or
solver-taught student passes both in 5,994 of 5,994; a uniform gain in choice of +0.04, +0.06, +0.08
and +0.10 passes both 26%, 63%, 87% and 95.5% of the time (14%, 42%, 67%, 85% when every arm copies
a shown trial in 20% of its answers); a tweak rule taken up in 80, 60 and 30% of answers across the
seeds ends "present in every seed" 83% of the time and, after the second stage, passes 99%. The
second stage never ran in the 72,024 experiments without a real effect; under pure seed-to-seed
training luck (mean zero, sd 0.045) it raised false adoption from 23 to 35 in 4,000. These were
measured before the 30-pair floor and the pooled-interval condition were added; the reviewer found
that neither changes a status in the standard cases.

Borrowed from prior work (figures checked by a reviewer against the papers through a summarising fetch
tool, not read verbatim by me): a built-in evidence-free reading for every environment (BoxingGym);
verdict by execution so that any answer with the right effect passes (Absolute Zero); the model only
proposes and code applies and tests (Qiu et al., ICLR 2024: GPT-4 on MiniSCAN rose from 0.0 to 85.0
with iterative refinement and a symbolic interpreter, and fell from above 80% to almost zero when it
had to apply its own rules); starting examples often under-determine the answer (CodeARC: 28.7% for
the best model's first attempt); never select on the test split (an MLE-bench study: choosing by test
instead of validation score would have raised the medal rate by 9 to 13 points on its 22-task
subset). Floor warning: on InductionBench every open model scored below 1% and the best model tested
5.69%.

## 21. Stages and gates

| Stage | Work | Gate | GPU |
|---|---|---|---|
| T0 (done as pilots) | CPU check that the four families leave room above the tweak line; can the models commit an action; can training move the number | Room of 0.32-0.60 in 8 of 8 cells; form is fixable by training; base choice at chance; a taught tweak rule moves it | about 2 h spent |
| T1a (built 2026-11-21) | `precog/lm/worlds.py` (nine families, twin-world generator, parser and verdict, the tweak and counter rule sets with exact per-world values, solver, overlap audit, twin detection across splits) and `precog/lm/idea.py` (`select`, `prep`, `run`, `summary`). `prep` freezes the reference rule per cell on a calibration split and writes `prereg.json` before any world a model will see exists; training pools hold trained families only and drop any world whose trial table matches a dev world up to renaming | Met on CPU: 171 tests in four files. Planted proposals get the right verdict in all nine families; a guesser, the tweak rule and the solver, pushed through `prep`, `run` and `summary` in place of the models, come out at their enumerated rates, and the guesser's evidence difference is zero; every number `summary` reports is recomputed independently from planted answers; each gate is shown to fail in the cases where it must | 0 |
| T2 (run on DARKTOWER 2026-11-21, 09:24-14:25, task `precog_idea_t2`; **result: both models PASS**, section 21a) | Base reading of both models. Per model, format-only, tweak-taught and solver-taught adapters at 2,400 examples, three seeds each (plus one seed at 600 for the dose shape), read on fresh worlds of trained and held-out families. The existing arithmetic-trained and population adapters are scored on the same worlds afterwards, each against its own base, on the machine that holds them | Both on trained families. Each gate has two parts, and each part needs its interval over seeds and its interval over twin pairs above zero. **Movable:** a taught adapter chooses better than format-only among worlds where both gave a new action, and better than a guess among its own new answers. **Tracks evidence:** its evidence difference, taken among twin pairs with a new answer in both twins, exceeds format-only's and is itself above zero. **Three outcomes per gate, fixed on 2026-11-21 before any answer of the run was read:** *pass*; *present in every seed* (in every part the pooled twin-pair interval and every seed's own twin-pair interval are above zero, but an interval over seeds is not, because the size differs between seeds): the effect is there and its size is not pinned down; *not passed*. Every seed's reading of a part needs at least 30 twin pairs behind it. **Verdict per model:** *pass* if some taught adapter passes both gates; *two more seeds* if none does and at least one gate of a taught adapter is present in every seed; otherwise *not passed*. **Second stage, only for a model whose verdict is "two more seeds":** seeds 3 and 4 are trained for all three adapters with the same code on the same worlds (`--seeds 5` on `prep`, `run` and `summary`; the earlier worlds, training sets and answers stay byte-identical), and every gate of every taught adapter of that model is read once on five seeds. Those statuses replace the three-seed ones for that model, and "present in every seed" on five seeds counts as not passed. A model whose three-seed verdict was pass or not passed keeps it; the five-seed reading goes to `summary_5seeds.json` and `summary.json` stays. The instrument is adopted if at least one model's verdict is pass; a model in which none does is reported as such (fork 13). Shown, not gated: the drop when every second trial is withheld, among new answers, beside the taught rule's own exact drop; the tracked worked rate over all worlds; format-only's own two readings. **Wording:** every report names the highest line any model has reached (`summary` prints it) | 6-8 h on the 3090 (estimate) |
| T1b | Before any claim from T3: the full planted-idea matrix (nine kinds per family), eight deliberately broken checkers, the independent text reader, raw-output hashing, the tracking file, and a same-layout repeat run that must give identical answers | Every plant exact, every broken checker caught | minutes |
| T3 (redesigned 2026-12-04: section 21b replaces this row) | The experiment. Both models attempt a pool of trained-side worlds; proposals that were new and worked become training data (the partner's where the student failed, then its own). Verified adapter against format-only, eight seeds each, read on 1,600 held-out worlds, plus two-seed controls: random working actions written by the harness (is it the verdict or the model's style), proposals that failed (do they poison), tweak-taught (is it only a tweak) | Pre-stated regions with +0.04 as the smallest gain of interest: harm, progress, real but small, any effect below +0.04, inconclusive. A claim needs the world-level interval and the student-stratified seed-level interval both to exclude zero; each student's own estimate is printed and the result labelled "both students" or "one student". "New kind" additionally needs the gain to exceed the sibling line of what the adapter was taught (the trained partner's solver, tweak rule or counter on the held-out worlds) | 2-6 h, by the training size T2 points to |
| T4 | Rung 2: the same format on the handwritten-digits table inside the installed scikit-learn (1,797 measured rows, no download). Seven masked pixel columns; a group of three "comes out" if rows with all three high show the outcome clearly more often; shown outcomes come from one third of the rows, the verdict from the sealed two thirds | Fixed wording by outcome: carried, carried at counting level only, or did not carry. On this table simple counting scores 0.75-0.77 against a ceiling of 0.83, so it can show that skill carries to real data and cannot show more than counting | under 1 h |
| T5 | Adoption: every new adapter from the exchange and population loops gets a worked-rate line in `data/lm_idea/track.jsonl` beside its accuracy. Held-out families never enter any training pool. A population commits one action per world by a rule that does not see verdicts | Adopted if T1 and T2 pass, whatever T3 shows | minutes per reading |

## 21a. T2 result (run 2026-11-21 on DARKTOWER, read 2026-11-29)

All 26 readings finished (5 h on the 3090). The summary was recomputed under the final rules on
DARKTOWER and again here from the copied answers (`../results/lm_idea_darktower/`): 8,750 values
identical. Three independent checkers rebuilt it from the rule text and the raw answers, each
re-derived by a skeptic; the two central numbers below I recomputed again with my own script.

**Verdict: PASS for both models.** The instrument is adopted (T5).

| 2,400 examples, trained side, mean of 3 seeds | Choice vs format-only | Own vs guess | Evidence diff. vs format-only | Own | Status |
|---|---|---|---|---|---|
| Qwen tweak-taught | +0.201 | +0.186 | +0.215 | +0.211 | pass / pass |
| Qwen solver-taught | +0.047 | +0.047 | +0.040 | +0.037 | pass / pass |
| SmolLM2 tweak-taught | +0.135 | +0.129 | +0.139 | +0.140 | pass / pass |
| SmolLM2 solver-taught | +0.024 | +0.017 | +0.018 | +0.019 | not passed / pass |

Format-only sits at chance on its own readings (-0.001 to +0.001), so the below-chance weak spot of
section 20 does not apply. Base models choose at chance among their new answers (0.352 vs 0.334;
0.296 vs 0.298), as in the pilots.

What the pass does and does not mean:
- **Answers chosen by a simple one-edit rule teach that rule; the exact solver's answers barely
  teach.** Both arms were trained on answers only, with no rule or working shown. What differed is
  how learnable the mapping from table to answer is (one edit of a shown success, against inference
  over the possible hidden rules). Whether a visible, checked procedure teaches is untested.
  Worked among new answers on
  trained families: guess 0.29, format-only about 0.29, solver-taught 0.31-0.34, tweak-taught 0.41-0.49.
  The pilot's one-seed result holds at three seeds, in both models, with held-out families chosen
  properly. Section 22 gave "solver-taught beats tweak-taught" 5%; it did not.
- **The gain is imitation of the taught rule.** 83% (Qwen) and 76% (SmolLM2) of tweak-taught's new
  trained-side answers are actions the frozen rule could give (format-only 44%); inside that set they
  work at 0.55 and 0.52, outside it at 0.10 and 0.11, below a guess among the same actions (0.18).
  No model reached the tweak line (0.53): highest line reached is the guess line on both sides.
- **Held-out families show carry-over, nothing new.** Tweak-taught's worked rate among new answers,
  against the trained partner's tweak rule run on the same worlds (sibling tweak): Qwen 0.336 vs
  0.368 (-0.032, interval -0.048 to -0.016); SmolLM2 0.368 vs 0.362 (+0.006, -0.015 to +0.027). By the
  rule fixed in section 19 this is no "new kind". One post hoc slice is worth watching, not a claim:
  SmolLM2 on dance alone +0.051 (+0.021 to +0.083 over twin pairs, +0.003 to +0.099 over seeds),
  from one-edit swaps of a shown success; alloy is -0.038.
- **Dose:** at 600 examples nothing passes on the trained side. Qwen's small held-out carry-over is
  already full at 600; SmolLM2's appears only at 2,400.
- **How firm:** the verdict follows the pre-set rule exactly and survives other bootstrap seeds,
  resampling worlds and Holm over the eight tests. It is narrow for SmolLM2: with Bonferroni over the
  eight tests, or with any one seed dropped (two-seed t), SmolLM2 becomes "two more seeds", and Qwen
  does when its best seed is dropped. No variation gives "not passed"; every seed's own interval for
  both tweak-taught adapters stays above zero.
- **Audit:** answers are one-line model text (99.8% or more for adapters), aligned with their worlds
  (98.5-99.9% use only their own world's names), with no leak between training and test worlds
  (0 matches under every renaming). Tweak-taught's answers follow its own twin's outcomes (80-86% in
  its own world's rule support against 50-52% in the twin's); format-only and base are symmetric.

What follows (section 22 anticipated it): training on right answers whose mapping is hard to learn
teaches these models little, and that is what T3 as written would feed them (verified proposals are
right answers with no visible procedure). The design choice for T3 is fork 14.

T3 is where the loop's central question is asked outside arithmetic: does training on things that
worked teach a model to find things that work, on a kind of world it never trained on.

## 21b. T3 redesigned, and the inspiration lever (written 2026-12-04, before any T3 answer exists)

Wes chose fork 14 (b). Four designers worked independently, each from one angle (procedure transmission,
the loop, transfer to held-out families, validity), and measured their claims on CPU; three judges scored
them and re-ran at least two numbers per design (none failed). All three judges chose the same base.
Designs and scores: `../results/t3_design_2026-12-04/` (copied from the session's scratch folder).

**What is exchanged: a fit-rule trace.** The model lists the simplest rules that fit every shown trial,
from one small language defined by answer shape only ("exactly j of these one to three names" for
groups; "straight before / before / next to / not straight before / not next to" for orders; at most
two parts per rule), and then proposes an untried action that most of them allow. Code checks every
listed rule against every trial and that the answer follows from them; the verdict is still the run.
Measured on CPU (the designer's scripts, re-run by the judges):

| Run exactly (FR3) | Trained families | Held-out | alloy | dance | choir (sealed) |
|---|---|---|---|---|---|
| The fit-rule procedure | 0.918 | 0.749 | 0.832 | 0.665 | 0.752 |
| Highest carry-over line on the same worlds (guess, partner's tweak, counter, solver) | | | 0.385 | 0.492 | 0.340 |
| The procedure limited to rule forms that occur in trained traces | | | 0.346 | 0.248 | 0.168 |

So unlike T2's taught rules, this procedure has room on families it never saw, and that room cannot be
filled by carrying a trained habit. Traces are short (median 54-60 tokens, longest 96): no change to the
256-token target cap.

**T3a: does a visible, checked procedure teach more than its own answers?** FR+ (trace and answer) against
FRa (the same answers on the same worlds, answer only); and S+ (the exact solver written as checked
generate-and-test steps) against T2's own solver-taught adapters, whose training answers regenerate
exactly. A forced twin-prefix reading gives each trace adapter its twin world's "fit" line and measures
whether the answer follows it (a perfect follower drops 0.669 on trained and 0.478 on held-out worlds;
a copier or a decorator does not [correction 2026-12-08, measured while building T3a: a decorator does not, but a
copier that answers with the names its line mentions drops 0.282 on the trained side and 0.021 held out; fork 20]).
Every arm is read beside its own form-mix line. T3b runs only if FR+
passes T2's two gates against format-only and its forced-prefix drop exceeds 0.20.

**T3b: the exchange.** The models attempt fresh trained-side worlds with the randomness switch on
(temperature about 0.8), so that the exchange has freedom beyond what the teacher wrote; code keeps
traces whose every step checks, re-renders them canonically (no style channel), and trains new adapters
from base. Arms: V+ (partner-verified checked traces, then own), V-check (every fully checked trace, the
verdict ignored), V0 (verified answers only: T3 as first written), harness-written random working
actions, failed traces whose steps all checked (read only against its form-mix line, because failed
mixes can beat verified ones on held-out families with no skill), and FR+ as reference. **Primary
contrasts, held-out side:** V+ minus V-check (what the verdict taught) and V+ minus FR+ (what the exchange
added beyond its teacher), 8 seeds each. V+ minus format-only is printed, not claimed: it credits the
teacher. Choir is read once at the end by every adapter.

**Before any GPU hour:** T1b in full; the fit-rule checker with a broken-checker suite; planted agents
(follower, decorator, copier, rationaliser) on their exact values; a 4090 pilot of about an hour (parse
rate, VRAM, whether the trace is learned at all: go if traces parse in at least 90% of outputs and either
rules fit every trial in at least 30% or worked|new is at least FRa's + 0.04). Estimated 3090 time: T3a
6-8 h, T3b about 13 h [correction 2026-12-08: T3a's block at 1 x 8, with O and format-only retrained, is about 20 h
(17-23 h); see "T3a DARKTOWER block"].

Open, logged as forks 15-17: power at the effect sizes the designs themselves predict; a control matched
on supervised tokens (the answer line carries less of the loss in a trace target); the rule when only one
model learns the trace format. Known limit: dance has little room above counting (FR3 0.665 against
counter 0.654), so alloy and choir carry the "beyond counting" question.

**T3a built up to its 4090 pilot (2026-12-08; the pilot ran the same day: GO for both models, see "Pilot result"
below).** New modules, CPU only except the worker jobs; `worlds.py`
is untouched (sha256 382d4304..., the one T2 froze):
- `precog/lm/fitrule.py`: the FR3 procedure and its checker. Rule language by answer shape (groups: 217 literals,
  4,809 rules of at most two literals; orders: 48 literals, 780 rules); ranking by fit, then fewer literals, names and
  allowed actions; the first three rules at the highest fit (fewer when fewer share it); the answer is FR3's exact vote
  over untried actions. Trace: `Fit all N: r1 | r2 | r3` (or `Fit F of N`), then `Answer: ...`. `check` scores the
  parts rules_parse, fit_claims_exact, fit_is_best, simplest, acts_on_rules, new, worked, plus fits_every_trial.
  Reproduces the design exactly: FR3 0.918 / 0.749 (trio 0.910, relay 0.927, alloy 0.832, dance 0.665), forced-prefix
  drops 0.669 / 0.478. Every hidden rule of eight families is in the language (checked for every mechanism); none of
  signal's 24 is. So on T2's dev families (trio, relay, alloy, dance) the true rule always fits, and FR3's line always
  reads "Fit all N".
- `precog/lm/solvetrace.py`: S+, the exact solver as checked generate-and-test steps. Its best set equals
  `worlds.solver`'s on every trained world, it ends on T2's own solver-taught answer (pass 0.988, as T2's log), and
  every one of its claims is checked (anchor = first shown success, eliminations cite the first contradicting trial
  with the right evidence, survivors line, answer best under the written survivors). Own-prefix and twin-prefix
  followers reproduce the transmit design: trio 0.999 / 0.320, relay 0.969 / 0.175.
- `precog/lm/t1b.py`: T1b in full. The planted-idea matrix (nine kinds, every family) against an independent
  implementation of the hidden rules; eight broken verdicts and eight broken trace checkers, each of which must turn
  its suite red; an independent prompt reader that rebuilds every world from its text (own outcome-word table;
  refuses a prompt that states the rule); raw-output sha256 ledger checked before any verdict; a tracking file (one
  line per reading); the same-layout comparison.
- `precog/lm/worker3.py`: worker jobs that `worker.py` lacks, with `model.py` and `worker.py` unchanged: greedy
  generation after an assistant-turn prefix (the forced reading; with empty prefixes its batches are `LM.generate`'s),
  `train_lora` with another target cut (S+ needs 768) that also serves as the VRAM probe, and a tokenizer job (FRa-pad
  lengths, token counts, prefix consistency).
- `precog/lm/t3a.py`: the arms' targets (FR+ answers drawn from FR3's exact distribution with
  `random.Random(7919*seed+101)`; FRa the same answer line; FRa-pad "Working:" plus units " ." to exactly FR+'s token
  count in each model's tokenizer; S+), the planted agents, and the pilot's `prep`, `run`, `read`.

Planted agents, exact values on T2's 3,200 dev worlds (trained / held out). `follows_forced` is the share of forced
answers that are new and voted for by the forced rules, the same number `read` reports for a model:

| Agent | worked | forced | drop | follows_forced | acts_on_rules | simplest |
|---|---|---|---|---|---|---|
| follower (writes FR3's line, votes) | 0.9183 / 0.7486 | 0.2490 / 0.2706 | 0.6693 / 0.4780 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| decorator (FR3's line, tweak answer) | 0.5304 / 0.5289 | same | 0 / 0 | 0.115 / 0.123 | 0.289 / 0.233 | 1.000 / 1.000 |
| copier (names its line mentions) | 0.5281 / 0.3106 | 0.2462 / 0.2900 | **0.2819** / 0.0206 | 0.172 / 0.111 | 0.172 / 0.111 | 1.000 / 1.000 |
| rationaliser (solver answer, then rules that allow it) | 0.9837 / 0.9861 | same | 0 / 0 | 0.105 / 0.123 | 1.000 / 1.000 | 0.352 / 0.405 |

Every agent writes a line that parses, claims its fit exactly and fits every trial. So `simplest` catches the
rationaliser, `acts_on_rules` catches the decorator and the copier, and `follows_forced` separates the follower from
all three. The copier passes "drop above 0.20" on the trained side (per family: relay 0.788, dance 0.306, trio -0.224,
alloy -0.265), which is fork 20.

Measured target sizes (T2's pool_s0, 2,400 worlds): FR+ median 54 / 55 tokens (Qwen / SmolLM2), longest 84 / 88;
FRa longest 17; FRa-pad equal to FR+ row by row; S+ median 254.5 / 267, longest 732 / 727, and 49.7% / 52.7% of S+
targets are longer than `train_lora`'s default cut of 256. FR+ target pass rate 2204/2400 = 0.918; S+ 2371/2400 = 0.988.

**How to run the pilot** (Wes's GPU time; about 2 h on the 4090 at 1 x 8, nothing else on the card):
`bash /d/Precognition/results/t3a_pilot_2026-12-08/run_pilot.sh` (log `../t3a_pilot_2026-12-08.log`, data
`../data/lm_t3a_pilot/`). It checks for 14,336 MiB of free VRAM, runs the T3a CPU tests, copies the code it runs with
into `code_at_run/` with sha256 sums (the T3a modules are not in git), then runs:
- `python -m precog.lm.t3a prep` (CPU, about 70 s). Remakes T2's dev worlds and pool_s0 with T2's own code and
  byte-compares them with `../results/lm_idea_darktower/lm_idea/` (identical in the dry run), reads every prompt back,
  runs the T1b suites, builds and checks every target, and writes `prereg.json` before any training set or reading
  exists. `prereg.json` holds the go/no-go rule, the FRa-pad rule, the code hashes and the planted agents' values.
  A changed `worlds.py`, `fitrule.py` or `solvetrace.py` is refused; a new folder is then needed.
- `python -m precog.lm.t3a run` (GPU, resumable). Every pilot adapter and probe trains at 1 row per backward pass and
  8 passes per optimizer step (`t3a.TRAIN_BS` x `TRAIN_ACCUM`, through `worker3.train`; see "First attempt" below).
  First, VRAM probes: a one-epoch training on the 16 longest rows of
  FR+ (cut 256) and of S+ (cut 768). An FR+ failure stops the run; an S+ failure is recorded in `probes.json` for the
  DARKTOWER block (fork 21). Then, per model: FR+, FRa and FRa-pad trained on pool_s0 (seed 0, 3 epochs) and read
  greedily on the 3,200 dev worlds (128 / 32 / 128 new tokens). Each raw output file is hashed into `hashes.jsonl`
  before any verdict, with one `track.jsonl` line per reading. Next comes the forced twin-prefix reading of FR+ (the
  twin's FR3 line as the assistant prefix, 32 new tokens). Last, a same-layout repeat: 256 prompts through
  `worker.generate` and through the prefix path with empty prefixes must give identical answers. An adapter is
  never trained again for a reading that is already stored.
- `python -m precog.lm.t3a read` (CPU) writes `pilot.json` and prints the table. It refuses a read file whose bytes
  changed after hashing. For each arm and side it gives well-formed, new, worked, worked|new and guess|new, FR+'s trace
  parts, the contrasts FR+ - FRa, FRa-pad - FRa and FR+ - FRa-pad among worlds where both gave a new action (twin-pair
  95% intervals), and the forced drop next to the perfect follower's drop and the ignorer's 0, plus
  `follows_forced_rules`. The verdict comes last.
- `python -m precog.lm.t3a agents` prints the planted agents' values from `prereg.json`.

**First attempt (2026-12-08 20:47; stopped at its first check, before any training).** Tests (61) and prep passed;
prep found T2's worlds identical to the copy. The VRAM probes ran at `train_lora`'s default 4 rows x 2 passes under the
0.55 cap (13.19 GiB). SmolLM2's FR+ fit (10.68 GB peak, longest row 468 tokens). Qwen's FR+ did not (longest row 455
tokens): 11.70 GiB was allocated when the loss's backward pass asked for one more fp32 logits tensor of 1.03 GiB
(4 rows x 455 tokens x a 152k vocabulary). S+ failed for both models (rows of 1,066 and 1,085 tokens). The run stopped
as designed. Diagnosis: train_lora's physical batch, not the pilot's code; memory grows with rows x tokens x vocabulary.
Change (Claude's call, for the pilot only): every pilot adapter and probe trains at 1 row x 8 passes. Each optimizer
step sees the same 8 rows in the same order, at the same lr, epochs and seed; what changes is that each row's mean
token loss weighs 1/8 of a step (at 4 x 2, rows were weighted by length within a pass). All three pilot arms train
the same way, so their contrasts are unaffected; T2's adapters are not compared in the pilot. `model.py` is not edited
(`train_lora` already takes `bs` and `accum`). The 4 x 2 probe records are kept in `probes.json` under "superseded"; a
probe or adapter of another physical batch is re-probed, or stops `run` and `read`; `pilot.json` records each adapter's
training. The setting for the DARKTOWER block was left to fork 21, because there S+ is compared with T2's
solver-taught adapters, which were trained at 4 x 2. Wes decided it the same day: (d), the block also trains at 1 x 8,
with the O arm retrained at 1 x 8. The first attempt's code is in `code_at_run_try1_bs4/`; the log keeps both attempts.

**Pilot result (2026-12-08, second attempt 20:56-23:03, 2 h 06 min; PILOT: GO for Qwen and SmolLM2).** Files:
`../results/t3a_pilot_2026-12-08/` (`pilot_read.txt`, `pilot.json`, `prereg.json`, `probes.json`, `track.jsonl`,
`code_at_run/`); data `../data/lm_t3a_pilot/`. Every 1 x 8 probe fit (FR+ 5.97 / 5.29 GB, S+ 10.37 / 7.65 GB,
Qwen / SmolLM2). Each training took 1,119-1,171 s (Qwen) and 869-879 s (SmolLM2). Both same-layout repeats were
identical, and `read` verified every raw file against `hashes.jsonl`. An independent recomputation from the raw answers
(W.judge and fitrule.check, without `read`'s aggregation) gives the same go numbers to 4 places. Trained side, 1,600
dev worlds per model:

| | traces parse | rules fit every trial | worked, FR+ / FRa | worked&#124;new, FR+ / FRa | lift (go needs 0.04) | go |
|---|---|---|---|---|---|---|
| Qwen | 0.998 | 0.106 | 0.423 / 0.291 | 0.591 / 0.343 | +0.249 | GO |
| SmolLM2 | 0.998 | 0.061 | 0.332 / 0.237 | 0.510 / 0.330 | +0.179 | GO |

Both models are GO through the lift clause, not the fit clause. The traces parse almost always, and the fit is always
claimed as the best, but the rules listed fit every shown trial in only 11% / 6% of outputs. Even so, the answers
after a trace work much more often than the same answers taught alone. Contrasts among worlds where both arms gave a
new action (twin-pair 95% intervals):
- FR+ minus FRa: Qwen trained +0.268 [+0.227, +0.309], held out -0.057 [-0.099, -0.016]; SmolLM2 trained +0.157
  [+0.111, +0.200], held out +0.040 [-0.005, +0.085]. The gain is on the trained families. On held-out families
  Qwen's FR+ is worse than its FRa (T2 also found no real gain on held-out families, 21a).
- FRa-pad minus FRa: Qwen trained -0.014 [-0.042, +0.013]; SmolLM2 trained -0.005 [-0.037, +0.026]. Neither
  excludes zero, so FRa-pad is dropped for the DARKTOWER block (PAD_RULE). For Qwen, padding the answer to FR+'s token
  count does nothing, so FR+'s gain is not the extra supervised tokens. SmolLM2's FRa-pad is degenerate on the
  trained side: 798 of 1,600 outputs are " ." units until the 128-token budget ends, with no answer line (9 of 1,600
  for Qwen). Its FRa-pad contrasts rest on the other half.
- Forced twin prefix (for T3b, fork 20): trained drop Qwen +0.274 [+0.244, +0.304], SmolLM2 +0.174 [+0.146, +0.203]
  (perfect follower 0.669, name copier 0.282). Share of forced answers that follow the forced rules: Qwen 0.40,
  SmolLM2 0.35 (follower 1.000, copier 0.172). By the drop rule alone, Qwen would pass T3b's 0.20 bar and SmolLM2
  would not. Fork 20's recommended share of at least 0.42 was written before this reading, and neither model reaches
  it. The bar is left as it is; fork 20 is Wes's call.
Next, per fork 17: T3b and the DARKTOWER block of T3a for both models. Fork 21 is decided ((d): the block trains
every arm at 1 x 8, the O arm retrained at 1 x 8). The block ran on DARKTOWER on 2026-12-09/10: T3b's condition is met
for Qwen and not for SmolLM2 (see "T3a DARKTOWER block" below, "Result"). T3b is not built; it still waits on fork 20 (its follower test).

**The pilot's go/no-go (fixed 2026-12-08, before any pilot reading; in `prereg.json`).** It is applied per model on the
1,600 trained-side dev worlds. GO if FR+'s traces parse (header and every rule) in at least 90% of outputs, AND either
every rule it lists fits every shown trial in at least 30% of outputs (an unparsed output counts as not fitting) or
its worked rate among its own new answers is at least FRa's + 0.04 on the same worlds. Rates are compared rounded to
12 places. The pilot is GO if at least one model is GO (fork 17: T3b and the DARKTOWER block then run per model that
passes). A same-layout repeat that is not identical stops the pilot whatever the numbers say. NO-GO: nothing more
runs; Wes decides. FRa-pad (fork 16 default) stays in the DARKTOWER block if, for at least one model on the trained
side, the 95% interval of FRa-pad minus FRa (worked, among worlds where both gave a new action) excludes zero.

Not built yet, by design: T3b (after fork 20). The DARKTOWER block of T3a is built (below).
Tests of the pilot (CPU, 62, about 1.5 min): `tests/test_fitrule.py test_t1b.py test_solvetrace.py test_t3a.py`.
`test_t3a.py` runs prep -> run -> read with fake workers whose adapters behave as planted agents, and `read` must land
on values the test computes independently. It also covers GO, NO-GO, STOPPED (repeat differs), NOT COMPLETE, a
changed read file, an FR+ probe failure, resuming, and the go rule at its boundaries; four read/run mutants were
checked to turn it red. The real-tokenizer FRa-pad test needs both tokenizers in the HF cache.

**T3a DARKTOWER block (built 2026-12-08 after the pilot's GO; ran on DARKTOWER 2026-12-09/10; result below: T3b's condition is
met for Qwen, not for SmolLM2).**
`precog/lm/t3a_block.py`, CPU except the worker jobs; it reuses `t3a.py`, `fitrule.py`, `solvetrace.py`, `t1b.py`,
`worker3.py` and `idea.py` as they are (the pilot's path is unchanged). Data in `../data/lm_t3a_block/`.
- *Arms and training.* Seed s (0, 1, 2) trains on T2's pool_s{s} (2,400 trained-side worlds), every arm on the same
  worlds and prompts, so that FR+ and FRa pair exactly with T2's adapters (judge1's graft) and T2's gates read on their
  own three seeds. FR+ and FRa as in the pilot (FR3 answers drawn with `random.Random(7919*s+101)`); S+ ends on T2's own
  solver-taught answer for the world; solver-taught (O) and format-only (R) are T2's targets regenerated by
  `idea.examples`. All 30 adapters (2 models x 5 arms x 3 seeds) train at 1 row x 8 passes (fork 21 (d); format-only
  too, since the gates compare against it), 3 epochs, targets cut at 256 tokens, S+ at 768. Prep checks every target:
  FR+ and FRa give the same answer in every world, S+ and O the same, format-only an untried action.
- *Worlds (Claude's call).* 3,200 fresh dev worlds: 200 twin pairs per cell over T2's eight cells, from seeds
  52001 + cell index. A pair is skipped when either world's trial table matches a pool_s0-s2 world or a T2 dev world up
  to renaming (T2's own twin test). Reason: the pilot's readings, and the decision to drop FRa-pad, were made on T2's dev
  worlds, so the block's verdict comes from worlds no decision has looked at. T2's dev worlds, pools 0-2 and frozen
  rules are made again by T2's code and compared byte for byte with T2's folder. T2's stored O and R training sets are
  compared too, where the folder has them (DARKTOWER's does; the copy here has none). Any difference stops prep.
- *Readings.* Each adapter is read greedily on the 3,200 dev worlds, with 128 new tokens for FR+, 800 for S+ and 32
  for the answer arms. Prep checks that each budget clears the arm's longest target by at least 16 / 32 / 8 tokens in
  both tokenizers. FR+ also gets the forced twin-prefix reading on every world (32 tokens). S+ gets it on the trained
  side only (160 tokens), because its steps exist for trio and relay only. The prefix is the twin's steps up to its
  "Fits:" line. Prep checks that every forced prefix tokenizes as the trace begins in training. One same-layout repeat
  per model (seed 0's FR+, 256 prompts) must be identical. Each raw file goes into `hashes.jsonl`, with one
  `track.jsonl` line per reading. An adapter is never trained again for a stored reading, and the run is resumable.
  It goes seed by seed, so that two finished seeds can already be read.
- *Not in the block:* FRa-pad (dropped by the pilot's rule), base readings and halved evidence (T2 has them; neither is
  a gate), FO+ (not in 21b), choir (T3b's).
- *Read* (CPU; it recomputes everything from the stored raw answers, so its code may change after the run). For each
  reading and side: well-formed, new, worked, worked|new, guess|new, the evidence difference among new pairs, several
  answer lines, FR+'s trace parts and S+'s step checks. Then T2's two gates for every taught arm (FR+, FRa, S+,
  solver-taught) against format-only on the trained side, each with its status and T2's verdict rule. The gate code is
  idea.summary's: a test runs idea.summary and the block's `gates` on the same planted readings, and they agree in
  every estimate, interval and status. Contrasts: FR+ - FRa, S+ - O, each arm - format-only, FR+ - S+ (among both-new
  worlds and over all worlds, per family too). Next come the forced drops beside the exact perfect follower: FR3's
  follower measured on these dev worlds, and for S+ the exact solver against a follower of the twin's written steps.
  The share of forced answers that act on the forced rules or steps comes with them. Last, the T3b condition per model
  (`T3B_RULE`, in `prereg.json`): FR+ passes both gates (verdict "pass") AND FR+'s mean trained-side forced drop is above
  0.20. The follows share is printed and not applied (fork 20). Each arm's form-mix line is fork 22. It is computed on CPU
  from the stored training sets once decided, so the job does not wait on it.
- *Safeguards:* `prereg.json` (code hashes, T3b rule, T2's gate rules, planted agents and the S+ follower on these
  worlds, seeds, models, recipe, budgets, the T2 comparison) is written before the dev file and any training set. prep,
  run and read refuse other `worlds.py` / `fitrule.py` / `solvetrace.py` code or another seed or model set. run and read
  refuse an adapter of another physical batch. read verifies the ledger before any number. The VRAM probes (16 longest
  FR+ and S+ rows over all three seeds, one epoch, 1 x 8) stop the run before any training if one fails.
- *Tests* (CPU, 12, about 75 s): `tests/test_t3a_block.py`. prep -> run -> read runs with fake workers whose adapters are
  planted agents drawn per seed (qwen's FR+ the follower, smol's FR+ the decorator, S+ and O the solver, format-only a
  guess, FRa the decorator's answers). read must land on values computed in the test without its code: rates, every
  gate part per seed and pooled, forced drops and follows, and the T3b condition (qwen runs, smol does not). The tests
  also cover the gate port against idea.summary, the fresh worlds' twin test, the arms' answer pairing, T2 worlds or
  training sets that do not regenerate, a probe failure, a repeat that differs, a changed read file, another recipe, an
  unfinished block, and resuming. Ten mutants of the module turn them red. Among them are the own evidence difference
  over "new" instead of "new in both twins", follows judged on the free answer, S+ trained at the 256 cut, no twin test,
  T3b without the drop bar, the evidence difference reversed, and movable among worlds where only the taught arm is
  new. The first version of the tests let two of these through, because every planted answer was new and no planted
  model passed the gates with a drop of 0. The planted arms now copy a shown trial in some worlds, and smol's FR+
  passes every gate while ignoring the forced line. A third mutant survived but changed nothing, since the forced
  rules give the same vote in a world and its twin, and it was replaced.
- *How to run* (DARKTOWER, Wes's GPU time). From here: `bash tools/darktower/dispatch.sh submit precog_t3a_block
  tools/darktower/jobs/t3a_block.cmd`, `... status precog_t3a_block t3a_block.out`, and at the end `... fetch
  results/t3a_block ../results/t3a_block_darktower`. The job checks for 14,336 MiB of free VRAM and copies the code it
  runs with into `results/t3a_block/code_at_run_<time>/` with SHA256SUMS (`tools/darktower/snapshot_code.py`; it says
  whether a restart runs the same code). It then runs the T3a tests (the real-tokenizer FRa-pad test is deselected:
  there the models are local folders), a smoke run with the real models (`--quick`: 32 dev worlds, 32 rows per arm,
  seed 0, its own folder), then `prep --t2 D:\Precognition\data\lm_idea`, `run` and `read`. Results go to
  `D:\Precognition\results\t3a_block\` there. Locally: `python -m precog.lm.t3a_block prep|run|read [--root]
  [--t2 <T2 folder>] [--models qwen,smol] [--no-probe] [--quick]`. One experiment, one machine: the block runs on
  DARKTOWER only.
- *CPU dry run of prep (2026-12-08, here, real tokenizers, hub offline; 2 min 12 s; scratch folder, not `data/`).*
  T2's dev worlds, pools 0-2 and frozen rules regenerate byte for byte from `../results/lm_idea_darktower/lm_idea/`.
  The copy holds no training sets, so they were not compared here; DARKTOWER's folder holds them. The regenerated
  targets match T2's log: format-only 0.287 / 0.292 / 0.285 and solver-taught 0.988 / 0.986 / 0.985 for seeds 0-2.
  FR+ passes 0.918 / 0.924 / 0.921. Fresh dev: 32 pairs were dropped as twins. On these worlds FR3 scores 0.925 trained
  and 0.751 held out; its follower drops 0.674 / 0.491 under the forced line. The S+ follower drops 0.719 on the trained
  side (trio 0.668, relay 0.770). The name copier again drops 0.252 on the trained side, above 0.20 (fork 20). Longest
  targets (Qwen / SmolLM2): FR+ 86 / 88, answer lines 17, S+ 732 / 736, S+ after the forced prefix 82 / 84. Every
  forced prefix tokenizes as the trace begins in training (1.0 for both arms and models). Longest training rows: FR+
  464 / 472, S+ 1,066 / 1,085, the lengths the pilot's 1 x 8 probes fit (10.37 / 7.65 GB).
- *Run time (estimated, not measured; about 20 h on the 3090, range 17-23 h).* From the 4090 pilot at 1 x 8, a
  2,400-row training takes 1,119-1,171 s (Qwen) and 869-879 s (SmolLM2), whatever the target length (17 to 88 tokens).
  A 3,200-world reading takes 84 s at 32 new tokens, 199-211 s at 128, and the forced FR+ reading 91-98 s. S+ rows
  (prompt and target) average 518 tokens against FR+'s 361 and FRa's 319 (Qwen, dry run). Its training is taken as
  1.5 times an FR+ training, an upper estimate, and its 800-token reading as about 1,100 s. Per seed on the 4090: Qwen about 6,300 s of training and 1,750 s of reading, SmolLM2 about 4,800 and 1,750,
  so about 4.0 h; three seeds take about 12 h. In T2 the 3090 took 1.44 times as long per 32-token reading prompt as the
  4090 does (3,200 + 1,600 prompts in about 182 s), and SDXL took 1.9 times. Hence 17-23 h on the 3090, plus about 30
  minutes of tests, smoke run and prep. This replaces the 6-8 h written above: that figure assumed T2's 4 x 2 recipe (a
  2,400-row training took 605-660 s on the 3090) and reused T2's O and format-only adapters. Fork 21 (d) retrains both,
  and the 4090 at 1 x 8 (1,150 s) is slower than the 3090 was at 4 x 2.
- *Submitted (2026-12-09 09:35, Wes's go; task `precog_t3a_block`).* Before submitting, on DARKTOWER: 18,989 MiB free
  on the card (ComfyUI there holds about 5.6 GB), 97 GB free on D:, no other precog task running, and T2's folder holding
  all 12 solver-taught and format-only training sets for seeds 0-2. Before submitting, here: those 12 sets were copied to
  a scratch folder and `prep --t2` was run against them on the CPU (2 min 33 s). T2's worlds, frozen rules and all 12
  training sets regenerate byte for byte (`t2_trainsets_identical` all true), so the one prep check the dry run could
  not exercise passed before any GPU time. The job's free-VRAM check read 18,728 MiB; its code snapshot is
  `code_at_run_20261209_093512` (55 files, first attempt).
- *Attempt 1 stopped in the smoke run (09:41, after 6 minutes; no real data written).* The tests passed on DARKTOWER,
  then the smoke run's same-layout repeat died in worker3 (`assert len(qs) == len(pre)`). `run` sent
  `qs[:REPEAT_N]` questions with `[""] * REPEAT_N` prefixes: 32 questions and 256 prefixes at `--quick` sizes. At full
  size (3,200 dev worlds) the two lengths agree, so only the smoke run could hit it. The CPU tests missed it because the
  fake `generate_prefixed` zipped questions with prefixes and never enforced the worker's contract. Fixed:
  `t3a_block.run` (and `t3a.py`'s pilot, the same line) now sends one empty prefix per question asked. The fakes in
  `test_t3a_block.py` and `test_t3a.py` now refuse unequal lengths as the worker does, and the pipeline test went red
  on the old code and green on the fixed one (74 pass). Also new, Claude's call: `read` exits 0 on a finished
  block even when its verdict is "STOPPED: same-layout repeat not identical". The job therefore now requires the smoke
  read to print "same-layout repeat qwen: identical" and "... smol: identical" (`findstr`) before it starts the real
  prep, so a repeat that differs on the 3090 stops the job after about 15 minutes, not after 20 hours. That gate was
  tested in cmd.exe with LF endings: identical → on, differs → stop, missing file → stop. Resubmitted 2026-12-09
  (attempt 2).
- *Attempt 2 (started 09:47).* Its code snapshot `code_at_run_20261209_094739` differs from attempt 1 in exactly the
  five files changed for the fix (t3a.py, t3a_block.py, both test files, the job file). Tests passed at 09:51 and the
  smoke run at 10:01 (10 minutes): every arm trained, read and did its forced readings for both models, and both
  same-layout repeats were identical. The real prep finished at 10:04 with the same results as the CPU check:
  `t2_identical` true, all 12 of T2's training sets identical, 3,200 fresh dev worlds (32 pairs dropped), FR3
  0.925 / 0.751. The VRAM probes peaked at 6.02 GB for Qwen FR+ (464 tokens) and 10.36 GB for Qwen S+ (1,066 tokens),
  as on the 4090. The 30-adapter run started at 10:04. First adapter, measured: Qwen FR+ seed 0 trained in 1,663 s
  (loss 2.27 → 0.12, peak 5.99 GB), 1.45 times the 4090's 1,145 s; its reading took 293 s (1.43 times), with
  well-formed 0.99, new 0.71 and worked 0.334. The forced reading took 140 s, and the 256-question same-layout repeat
  is identical on the 3090. The 1.44 factor behind the estimate holds, so the block should end about 20 h after
  10:04, between about 03:00 and 09:00 on 2026-12-10.
- *Result (read 2026-12-11; `../results/t3a_block_darktower/`, `block.json` and `block_read.txt`).* **T3b condition: met for
  Qwen, not for SmolLM2.** Trained side, 3 seeds, mean (t interval over seeds):

  | | Qwen | SmolLM2 |
  |---|---|---|
  | FR+ choice over format-only | +0.358 (+0.295, +0.420), pass | +0.156 (+0.092, +0.220), pass |
  | FR+ evidence difference over format-only | +0.347 (+0.269, +0.426), pass | +0.162 (+0.109, +0.214), pass |
  | FR+ over FRa (same answers, no written rule) | +0.300 (+0.221, +0.380) | +0.089 (+0.042, +0.136) |
  | S+ over solver-taught (same answers, no steps) | +0.193 (+0.069, +0.316) | +0.137 (+0.089, +0.186) |
  | FR+ forced drop (bar 0.20) | +0.311 (+0.277, +0.345) | +0.142 (+0.115, +0.169) |
  | FR+ follows the forced rules (fork 20, not applied) | 0.396 (0.396 / 0.406 / 0.386) | 0.326 |
  | gates: FRa / S+ / solver-taught | pass / pass / two more seeds | not passed / pass / not passed |

  Visible steps beat the same answers without them, for both models and both kinds of step. The gain stays on the trained
  side: held out, FR+ minus FRa is -0.036 (-0.136, +0.065) for Qwen and +0.045 (-0.019, +0.109) for SmolLM2, and S+
  minus solver-taught is -0.023 and +0.018. Most of Qwen's FR+ lead is relay (+0.402; trio +0.146). The written work is
  mostly wrong: FR+'s rules fit every trial in 11-13% (Qwen) and 3-7% (SmolLM2) of outputs, and every claim of an S+ trace
  is true in 6-14% and 1-2%. SmolLM2's FR+ lead over FRa is half the pilot's (+0.179). The solver-taught arm at 1 x 8
  repeats T2's size at 4 x 2 (Qwen +0.055 against +0.047, SmolLM2 +0.020 against +0.024); T2's passes came from its
  tweak-taught arm. Both same-layout repeats are identical and the hash ledger verifies.
- *The read crashed on DARKTOWER and was finished here.* All 30 adapters and readings were done at 02:13 on 2026-12-10
  (16 h 9 min from 10:04; below the 17-23 h estimate, because S+ trains as fast as FR+, not 1.5 times as long). `read` then
  died in `solvetrace.check` (KeyError): a trained S+ answer misspelled a name in its "Fits:" line, and `check`, which
  promises never to raise on model text, used it as a rule. 41 of 9,600 S+ trained-side outputs do this. `solvetrace.py` is
  frozen by the prereg, so the guard is `t3a_block.s_check`, added after the readings existed: such an answer counts as not
  consistent with its survivors. It can only touch the S+ step scores. With those scores blanked, the rest of `block.json`
  is identical, and a separate recomputation from the raw answers gives the same gate estimates and drops to 3 decimals.
  `read` ran on a copy of the data (no adapter weights; they stay on DARKTOWER). Tests: 13 in the block file, the new
  one red without the guard. Fix `solvetrace.check` itself when its code is next unfrozen (a new prereg).

**The inspiration lever (built 2026-12-04, Wes's direction): random variation, tested by running.**
Wes asked for a way to give the models something like inspiration: many cheap, random, even bad ideas,
each tested, the survivors varied again. Two parts, both now in the system:
- *The randomness switch.* `LM.generate` and `worker.generate` take `sample={temperature, top_p, top_k,
  seed}`; greedy and byte-for-byte unchanged when it is absent. T3b's sampled attempts use it.
- *Strategy search* (`precog/lm/inspire.py`). A strategy is a short scoring rule in a tiny language our
  own code interprets (sums, minima and maxima of nine evidence counts over names, pairs and orders, and
  closeness to a shown success or failure; at most four terms). Model text is never executed: it is
  parsed or rejected. Proposers share one archive, one selection and one budget: `blind` (random edits
  and fresh random strategies: the dice, the control) or a model writing new strategies from the best so
  far, sampled, with random nudges. Selection sees only the trained families; held-out families and choir
  are read only at the end. Levers: budget, batch, wild-idea rate, temperature, top-p, proposal length,
  archive size, terms, seed. The language reproduces six of the hand-built counting rules exactly (5,040
  checks), and the tester scores about 1,600 strategies a second on CPU.
- *First readings (CPU and a 4090 pilot, 2026-12-04; section 21c).*

## 21c. The inspiration lever: first readings and how they are read (2026-12-04)

**Pilot 1 (earlier code, kept in `../data/lm_inspire/_pilot1_2026-12-04/`; not a result).** Dice alone
(`blind`, 1,000 proposals) reached 0.80-0.83 on the practiced families and the same on fresh draws of
them (check 0.81-0.83), against the hand-built counter line 0.92; 20,000 proposals reached 0.86-0.87
(two seeds climbed independently to the same strategy: a strong local optimum, not a seeding fault;
37 of 20,020 proposals coincide). The single best strategy scored 0.14-0.45 on the held-out families
(guess 0.30) and 0.11-0.46 on choir (guess 0.34): strategies found on practiced families do not carry,
the same pattern as T2. Qwen at temperature 0.7: 18-29% of its outputs parse (the rest nest one feature
in another, invent functions or run out of room), and at 1,000 proposals its best reached 0.74-0.78,
below the dice. Two faults found on the way: the language description once held a worked example that
was itself a good strategy, which the model copied (removed); and the model copied the score label shown
beside each strategy (now stripped).

**What the review changed (three reviewers and skeptics, before pilot 2).** The interpreter was exact
(1.9 million feature values and 190,000 scoring cells against independent code, no mismatch), and nothing
a model writes can be executed (200,000 fuzzed strings). But the comparison was tilted:
- A model with low validity got more selection rounds per usable proposal than the dice, which favours it
  on any "after N usable proposals" curve by up to +0.05 with no better ideas (planted proposers, 60
  seeds). Fix: a dice control can be matched to a finished model run (`--match`): the same rounds and the
  same usable proposals in each.
- The model saw the best strategy in every prompt while the dice drew parents by a small tournament,
  which by itself put a proposer up to +0.03 ahead mid-run. Fix: every proposer now works from the same
  parents (the best and five others from the top 24), and a second dice control, `hill`, always edits
  the best: a model is credited only where it beats the better of the two dice.
- The dice could write weights 1-3 and a model 1-9. Now both 1-9.
- The single best strategy's held-out and choir scores move with how a search behaves, not with the
  quality of its ideas (a proposer that only copied what it was shown "beat" blind on choir in 17 of 20
  seeds). They are now read on the archive's top 24 as well, and only descriptively.
- Smaller: answer decoration (bold, code marks) no longer rejects a well-formed strategy; a folder records
  a fingerprint of the code that made it and refuses to continue under other code; an interrupted round
  is done again from its start, reusing stored model outputs; the budget is spent exactly; curves start
  from the shared first population.
75 tests for the lever (246 across the five suites), all passing.

**How pilot 2 is read (fixed before its numbers exist).** Three seeds per arm is a pilot, so it supports
directions and sizes, not claims. Seed-to-seed spread measured by the review: the paired SD of the check
score is about 0.03, so a difference of 0.02 needs about 18 seeds and 0.01 about 70; for held-out scores
the paired SD is 0.12-0.15, so 0.05 needs about 50 seeds.
- Validity, rejection reasons and repeats per model: read directly.
- At equal proposals: check score of the best strategy, model minus the better of blind and hill,
  paired by seed.
- At equal usable proposals: the model's best search score minus each matched dice control, at N = 25,
  50, 100, 250.
- Held-out and choir: the archive's top 24, described, not compared.
- "The model adds something the dice do not" needs, in a later run with enough seeds, the model ahead of
  both dice controls at equal usable proposals with the seed interval above zero.

**Pilot 2 (final code, 2026-12-04, 4090; `../data/lm_inspire/`, report in `report_pilot2_2026-12-04.txt`).**
Three seeds per arm, 1,000 proposals each, temperature 0.7.

| | Usable proposals | Best on practiced families (check worlds) | Archive's top 24 on held-out families |
|---|---|---|---|
| blind (dice) | 1,000 | 0.83-0.86 | 0.24-0.36 |
| hill (dice that climb) | 1,000 | 0.80-0.84 | 0.09-0.30 |
| Qwen | 149-240 | 0.72-0.78 | 0.39-0.40 |
| SmolLM2 | 151-197 | 0.78-0.81 | 0.32-0.38 |

- At equal proposals both models are behind both dice in all 12 seed pairs (check -0.015 to -0.136), mostly
  because 76-85% of what they write does not parse (features nested inside each other, invented
  functions, too many terms).
- At equal usable proposals (matched controls), after 100 usable ideas: Qwen is behind both dice in all
  three seeds (-0.05 to -0.12); SmolLM2 is ahead of matched blind in two seeds (+0.014, +0.071) but behind
  matched hill in all three (-0.012 to -0.084). By the rule fixed above, neither model's ideas beat the
  dice here.
- Held-out: the models' archives score higher on never-practiced families (top 24: 0.32-0.40 against
  0.09-0.36 for the dice, guess 0.30, carried tweak habit 0.37). By the review this moves with how far a
  search specialises on the practiced families (the models' searches got less far), so it is described,
  not credited. The models lean on "near a combination that worked", a generic edit habit, which is
  roughly what carries.
- Reading: free-written ideas from 1.5-1.7B models do not yet beat dice at this task; most of their cost
  is grammar, not ideas. Next levers, in order of cost: grammar-constrained generation (every output
  usable, so only the ideas are compared), the 7B model already on disk as proposer, and training a
  proposer on its own winning strategies (fork 18).

**The grammar lever (fork 18 option a, built 2026-12-04/05; `precog/lm/grammar.py`, `--grammar`).** The first
version held the model from the moment it wrote "Answer:" and forbade it to stop before then. A four-lens review
(correctness, transformers, experiment, tests; each finding attacked by a skeptic) and measurements on pilot 2's stored
outputs showed that this version changed what it was meant to measure. Forbidding the stop forced 43% of SmolLM2's answers
into a budget-squeezed single term, chosen more by the mask than by the model. Its answer language also accepted only 27%
(Qwen) and 62% (SmolLM2) of the answers the parser already reads. A working text that wrote "Answer :" could produce an answer
the parser cannot read, and the token budget counted characters rather than tokens. It was rebuilt:
- The model writes exactly as without the lever: the same call, tokens and random draws. If the parser reads its answer, that
  is its proposal and nothing else happens.
- Otherwise (no answer line, an unreadable one, or working cut by the token budget) it is asked: "\nAnswer:" is appended to
  everything it wrote, and one answer line is drawn with every token held to the language. The trigger is not appended when
  the parser would read it as the end of the model's own trigger; the parser chooses. The asked line has its own budget of
  96 tokens: pilot 2's usable lines took at most 72 tokens (p99 48-54), and the budget rule, which counts one token per
  character, binds only in the last ~20. Every asked output is checked with the parser before it is returned.
- The asked line's language is what the parser reads as written: optional whitespace and decoration, weight 1 left out,
  single spaces around signs and '*' and inside features, a full stop, one copied score label, then the end token or a
  newline. Two things the parser accepts stay refused: a feature written twice (the parser would merge it) and "0".
- What the mask did is recorded per answer: whether it was asked and why, whether the working was cut, kept (the
  probability the model's own distribution gave to what the mask allowed, over the tokens where the strategy could still
  change), and squeezed (the answer budget removed at least half of what the grammar allowed at some step).
- The search fingerprint now covers only the search code (worlds.py and inspire.py), so a change to the generation code
  leaves the dice folders alone. Every stored round of model outputs records the generation code (grammar.py, model.py,
  worker.py) and the torch and transformers versions, and a folder refuses to draw a new round under another record.

**What the second review found (2026-12-05, before pilot 3; three lenses, each serious finding attacked by a skeptic).**
- Sound, by measurement:
  - The first pass is bit-identical to free generation: the same calls, the same random state at entry and exit.
  - Padding, positions, processor order and end tokens in the asked pass are correct.
  - ask_text never failed on 200,000 adversarial endings, and the automaton read 200,000 random walks exactly as the parser does.
  - All 128 asked lines drawn on the CPU with the real models were read by the parser. None was squeezed.
  - A replay of seed 0 was identical.
- Fixed:
  - The finished line refused endings of two or more newlines. Qwen ends 44% of its own usable lines on a token holding two or more newlines (')\n\n' alone: 34%), so refusing them pushed 1-2% of asked Qwen lines into an extra term. The line now takes more newlines, which the parser never reads.
  - Four cases had no test: a special token after a bare trigger, Qwen's second end token, left padding of the asked pass, and the held-against-free cells. Each now has a test, and each test fails on its mutant.
  - The report prints the primary itself and every arm's repeat rate.
- Not changed: at the '\nAnswer:' junction, Qwen's text is split into tokens differently from how the tokenizer would split it. The skeptic found no direction to the effect and no change to any quantity the rule reads. Re-splitting would also replace a token the model drew.
  A known gap in kept: a weight written after its feature ('sum(prec,unseen) * 2') ends as weight 1. The '*' is read as decoration and the refused '2' falls after the strategy, so kept does not record it. This is rare: both models write weights first.
- **What the asked line measures.** Asked lines were drawn on the CPU with the real models through LM._ask, at the pilot's settings (float32).
  - kept < 0.5 in 94-98% of Qwen's asked lines and 75-88% of SmolLM2's. With 81-82% of answers asked, the predicted mask decided is about 0.78 (Qwen) and 0.62-0.72 (SmolLM2, three samples), against the 25% line.
  - Leaving out prose at the start and the refused fifth term still gives about 57% for Qwen (three samples: 57-64%) and 24-45% for SmolLM2 (three samples, pooled about 38%).
  - These samples were drawn under the grammar before the newline fix below. The one draw under the shipped grammar gives Qwen kept < 0.5 on 91% of asked lines (74% of all answers), 55% of all answers without the lead and the fifth term: within the noise of the others.
  - For Qwen most of the lost probability is at feature steps (69%). For SmolLM2 about half is the refused fifth term (52%) and 43% is at feature steps, so "the mask chose most" holds for SmolLM2 only when cutting a fifth term counts as choosing. Qwen writes features nested inside each other (57% of its unusable outputs). After 'max(pair,n' it wants 'ear' (a nested near_success) with p of 0.93-0.99, which the language does not have, and the mask writes 'net'.
  - SmolLM2 often states its idea in prose. The asked line then copies it with kept 1.0, which is the lever working as meant. Its nested and 5+-term ideas, though, are rewritten or cut by the mask.
  - The models' own usable lines, run through the shipped mask token by token, have kept < 0.5 in about 21% (Qwen) and 10% (SmolLM2): 144 lines each, CPU, from the third review (29% for Qwen on the same lines under the old newline rule). As shares of all answers that is about 17% and 9%, below the 25% line, so kept < 0.5 is not a clean "the mask chose" signal, but the line does not fire on a model whose asked lines are like its own usable ones. The asked lines are far above that baseline.
  - An answer line drawn under the mask from the very contexts where the model wrote a usable line (the asked procedure itself) has kept < 0.5 in 55% (Qwen) and 22.5% (SmolLM2; 80 lines each, CPU, one sample), about 45% and 18% of all answers. That is not the line misfiring: free Qwen lines drawn from those contexts without the mask stay inside the language only 34% of the time (fourth review, 96 draws), and the flagged lines keep about 7% of the model's probability. At temperature 0.7 Qwen puts much of its probability outside the language even where it wrote a usable line, so any line drawn from Qwen under this mask is largely mask-chosen.
  - So pilot 3 measures the model plus the mask's repair of ideas that lie outside the language, more than the models' ideas. Under the rule as first written it could only end in "park", and its park sentence would have credited "these models' ideas". The rule below is corrected; whether to run pilot 3 at all is fork 18.

**What the third review found (2026-12-05, before pilot 3; two lenses, the two serious findings attacked by a skeptic).**
- Sound, by measurement: the newline loop (120,000 character walks and 1,980 token rows on both tokenizers, no misread, no
  row left without a token), the primary and repeat numbers (recomputed from the stored runs), and the calls round 1 makes
  (a held run's first pass is the free run's call plus the grammar only).
- Fixed: the gate line had no test (8 of the reviewer's 15 mutants survived, three of them on the gate mean); a planted-runs
  test now pins every primary and mean line, the pooled mask share and the repeats column. A failed round-1 check had no
  consequence and ran only after all six searches; it now runs after each search and stops the job on a lever fault. A
  missing control silently shortened the gate mean; it is now marked. The figures corrected in this section and below
  (newline share, SmolLM2's ranges, the own-line baseline, power, novelty size, confirmation time) were misstated.
- Refuted by its skeptic: that the 25% line sits inside the range expected when the mask chose nothing (on 144 lines per
  model the forced-line null is about 17% for Qwen and 9% for SmolLM2).

**What the fourth review found (2026-12-05, before pilot 3; two lenses, five serious findings attacked by a skeptic).**
- Sound, by measurement: every changed figure traces to its source (two corrected above: 29%, and the asked-line samples'
  grammar); the redraw makes the search's own round-1 call; a stopped run is checked again on a rerun.
- Fixed:
  - After a generation-path change the job labelled a run without comparing it with the redraw it had just made, so a lever
    fault would have been labelled instead of stopping the job. It now checks the held run against the redraw.
  - A rerun after a fix reused finished held runs drawn by the old generation code, with no mark anywhere. The job now
    refuses them, and the report marks a setting that mixes generation records.
  - Asked answers were only checked to start with the free output, so prose added before the asked line passed. The check
    now requires exactly the trigger and one line the grammar accepts: it catches all 533 such answers in the skeptic's
    roots and fails none of the 533 faithful ones or the 256 real CPU-drawn lines (both grammars).
  - The test claimed matched dice are never read, but dropping the filter passed every test (the plain run sorts first);
    one filter now serves both tables, and a seed with only a matched control is tested.
  - Nits: exit codes other than 0-2 and a failed report now stop the job; the gate takes `--seeds`; a rerun reuses its
    redraws and keeps the first record; labels go into the report; the job checks free VRAM.
  - Checked by mutation (CPU): 74 single-line breaks of the lever, the report and this round's fixes. Two first survived the
    205 tests: the generation column reading only a run's last round, and the pooled mask line dropping its INCOMPLETE and
    MIXED marks. The planted-runs test now covers both, and all 74 fail a test.
- Refuted by its skeptic: that the 25% line fires at about 45% of answers on a Qwen whose lines the mask did not choose. Free
  Qwen draws from those contexts leave the language 66% of the time, and the flagged lines keep about 7% of the model's
  probability: the mask did choose them.

**How pilot 3 is read (fixed 2026-12-05, before its numbers exist; corrected the same day after the second, third and fourth reviews).** Pilot 3 runs both models with `--grammar` and keeps
every other lever of pilot 2: three seeds, 1,000 proposals, temperature 0.7, wild 0.2, 256 working tokens.
- Controls and replay. Pilot 2 is moved to `../data/lm_inspire/_pilot2_2026-12-04/` and remade under the new code.
  Its model runs are replayed from their stored outputs (no model is called), its dice runs are rerun from their seeds,
  and `--match` keeps the same path string: the one stored in levers.json, forward slashes included, rerun only after the
  model runs are remade. Every proposals.jsonl must be byte-identical and every final.json identical
  apart from the fingerprint and the added curve_by_new, or nothing is read.
- The first pass, per held run (`run_pilot3.sh`, with `round1_check.py` and `regen_check.py`). Round 1 of the free Qwen
  seed-0 run is first drawn again with the current code and no lever, for information only: whether the generation path
  changed since pilot 2. Each held run is then checked right after its search. In round 1 a held run has the same prompts
  and sample seed as its free run, so an answer is asked exactly when the parser cannot read the free one (and its record
  names the parser's reason), each answer kept as written must equal the stored free output, and each asked answer must be
  the free output, then the trigger when `grammar.ask_text` adds one, then one line the grammar accepts, and nothing else.
  If a run fails, that run's free round 1 is drawn again with the current code and no lever (about a minute of GPU; a
  rerun of the job reuses a redraw made by the same code). If the redraw equals the stored output, the lever changed the
  first pass: a fault, and the job stops before anything is read. If the redraw differs too, the generation path changed
  since pilot 2, and the held run is checked against that redraw instead: equal, the run is labelled ("held against free"
  is lever plus generation-code change, and the label is appended to the report); different, the job stops (a lever
  fault, or draws that do not repeat across processes). Both scripts exit 0 for the same, 2 for a difference, 1 for a
  crash; the job stops on a crash or any other code.
- One generation code per pilot. Every stored round records the generation code and library versions. A search draws no
  round under another record, but a finished run is reused as it is, so after any fix to grammar.py, model.py or worker.py
  every `*_g` folder is deleted before the job is rerun. The job refuses to start while any held run holds rounds of other
  generation code (`round1_check.py --gen-only`), and the report prints each held run's record and marks a setting that
  mixes records ("MIXED GENERATION CODE"); its gate is not read. The job also refuses to start with less than 14 GiB of
  the card free (the UE editor and ComfyUI share it).
- The lever itself, read directly per model: every proposal must be usable (valid = 1.0); anything else is a fault, found and
  fixed before anything else is read. Also read: the share asked, why, and how many were cut; mean kept; "mask decided"
  (kept below 0.5, as a share of all answers); and squeezed. Squeezed above 2% of a model's answers means the answer budget
  was too small: that model is run once more with a larger one, both are reported, and the rerun is read. The budget
  (`inspire.ANSWER_TOKENS`) is inside the search fingerprint, so that rerun first needs the budget made a lever (or a
  replay of pilot 2 and the dice under the new code); it is not built now, since none of 128 CPU lines was squeezed.
  A model's mask-decided share is pooled over its three runs (all their answers together), as the report prints it. Mask
  decided above 25% means the mask, more than the model, chose a large part of the ideas. The label then holds in both directions:
  that model's results are "model plus mask repair against dice", printed with the share beside them, and no sentence
  about its ideas is written from them.
- Primary: the check score of the best strategy at 1,000 proposals, model minus the better of blind and hill, paired by seed
  (printed by the report). With every proposal usable, equal proposals are equal usable proposals. The dice are the
  replayed pilot 2 runs, so their scores are known: blind is the better dice in all three seeds (check 0.839, 0.857, 0.826).
  The gate: a model's mean difference over seeds 0-2 above zero, as the report prints it (`report --seeds 0-2`: 4 decimals,
  only those seeds; a seed with no run or missing a control is marked INCOMPLETE, and then the gate is not read; nor is it
  when the setting is marked MIXED GENERATION CODE). With these dice that is a fixed
  threshold, the model's mean check above 0.840795. With the dice fixed, a true difference of 0 passes half the time and
  a true +0.02 about 90-99% (pilot 2's per-seed SDs: Qwen 0.027, SmolLM2 0.016). The after-N table (N = 25, 50, 100, 250)
  is described against the plain dice runs, because a matched control of a fully usable run is the same run (confirmed by
  the review); it is not read for the gate.
- Novelty, described only: repeats per arm, and the best search score after N new proposals (usable and not already in the
  archive; N = 25, 50, 100, 250, 500) against each plain dice run. It does not re-attribute the primary. At equal new
  proposals, an arm that repeats more has had more selection rounds. In a simulation that was worth about +0.005 to
  +0.011 at N = 100-250 to the dice against a proposer repeating at model-like rates (0.10-0.11), and up to +0.024 at
  N = 100 against one that never repeats. Pilot 2's Qwen repeated 0.05-0.11, SmolLM2 0.10-0.15.
- Held against free: a difference of differences, each run against its own dice control with the same round structure.
  At N = 25, 50, 100, 250 usable proposals it is (held minus plain dice) minus (free minus the dice matched to the free
  run), for blind and hill, paired by seed. It is described, not compared. A raw held-against-free comparison at equal
  usable N would favour the free run by about +0.03: it reaches N after more selection rounds.
- Held-out families and choir: the archive's top 24, described, not compared.
- What follows (fork 18), fixed now, by the model's mask-decided share:
  - At most 25%, above zero: a confirmation run before anything is claimed, on 18 new seeds (3-20), each with its own
    plain blind and hill runs. Its test: the 95% t-interval of the per-seed difference to the better dice lies above
    zero. That has about 80% power at a true difference of +0.02 if every arm's per-seed SD is 0.021 (pilot 2 pooled:
    0.020); counted from blind's mean instead of the better dice, +0.02 needs 26 seeds. Held runs take about 15 min each
    by pilot 3's estimate, so about 4.5 h of 4090 per model; pilot 3's log gives the real time. Options (b) and (c) come
    only after that.
  - At most 25%, at or below zero: no sign that this model's ideas beat dice by 0.02 or more when every idea is usable. A
    smaller advantage is not ruled out.
  - Above 25%, at or below zero: model plus mask repair does not beat the dice. Nothing about the model's ideas is added
    to pilot 2's matched reading, where its own usable ideas did not beat the dice either.
  - Above 25%, above zero: the result is model plus mask repair. Whether the model or the mask carries it is decided as a
    new fork before more 4090 time.
  - At or below zero for both models: the lever is parked and T3a is built.

**Pilot 3 (2026-12-07, 4090; read the same day by the rule above).** Job `run_pilot3.sh`, 49 minutes (7.3-8.3 min per
held run with its check, not 15), log `../pilot3_2026-12-05.log`, report `report_pilot3.txt`, verification files, and a
copy of the exact code (fingerprints 72a69d70 and 943e38e6) in `../results/inspire_pilot3_2026-12-05/read_2026-12-07/`.
- Every check passed. VRAM and generation-code checks; the redraw of pilot 2's free Qwen seed 0 round 1 was identical
  (the generation path has not changed since pilot 2); every search and every round-1 check exited 0; no label, no
  INCOMPLETE, no MIXED. Each held run: 1,000 of 1,000 proposals usable, none squeezed.
- An independent check (four agents on CPU, each finding then checked) agreed with the report everywhere:
  - Every check score was recomputed from scratch with a rewritten scorer, and they agree to 1e-15.
  - Every one of the 6,000 answers has the shape the lever allows: kept as written, or the model's own text, the
    trigger and one line the grammar accepts.
  - Round 0 is identical to the dice's of the same seed, round 1's prompts to the free runs', and every run was made
    by one search code and one generation code.
  - The rule's text, applied blind, gives the branches below.
  - Two side notes. 22% of Qwen's asked lines ran to the full answer budget on trailing whitespace that the strip
    removes; this wasted GPU time but changed no proposal, and the report's 48-token mean asked line is a median of
    34-35 visible tokens. The pilot's code is not in git (a copy is kept with the results).

| Held model | Asked | Mask decided (pooled) | Mean kept | Check, mean of seeds 0-2 | Minus the better dice (per seed) | Mean (the gate) |
|---|---|---|---|---|---|---|
| Qwen | 83.4% | 78.9% (2,366 of 3,000) | 0.07 | 0.8599 | +0.0074, -0.0007, +0.0506 | **+0.0191** |
| SmolLM2 | 84.3% | 61.0% (1,831 of 3,000) | 0.28 | 0.8242 | -0.0363, -0.0602, +0.0468 | **-0.0166** |

- Reading, by the rule:
  - Qwen: "above 25%, above zero". The result is model plus mask repair against dice (mask decided 78.9%), +0.0191 on
    seeds 0-2. It is not a claim: three seeds, one of them below zero, and by the rule's own note a true 0 passes half
    the time. Whether the model or the mask carries it is fork 19, decided before more 4090 time.
  - SmolLM2: "above 25%, at or below zero". Model plus mask repair does not beat the dice (mask decided 61.0%), and
    nothing about its ideas is added to pilot 2's matched reading.
  - The lever is not parked by the rule (only one model is at or below zero), and T3a is not triggered by it. (Parked
    later by the form controls' Stage 2, which read S2-3.)
  - Both models score far above their free runs (Qwen 0.748, SmolLM2 0.796): with every proposal usable, the grammar
    cost is gone.
- Described only (not part of the gate, and every number here is "model plus mask repair"):
  - The dice bar at seeds 0-2 was low. Over 400 CPU seeds of plain blind and hill (same code, seeds 0-2 identical
    to the stored runs) the per-seed better of the two averages 0.8462 (SD 0.020), against 0.8408 at seeds 0-2 (a
    three-seed draw that low has a 31% chance). Against the 400-seed bar held Qwen is +0.0137, and a three-seed mean
    drawn from the bar reaches Qwen's 0.8599 12% of the time. Blind and hill alone average 0.833 each.
  - Where held Qwen's progress came from. 24 of its 26 new-best events (91% of the rise in best search score) and 2
    of 3 final bests came from mask-decided lines. The median kept of its asked lines is 1.4e-6. But the mask samples
    the model's own distribution over the tokens the language allows, and those lines are mostly recombinations of
    the six strategies shown in the prompt: 70% of their features appear in a shown strategy (83% in the event lines),
    5% are the mask finishing a nested feature, and 17% are new. Within a round they are as good as Qwen's own
    readable lines (+0.012, p 0.20), not worse.
  - Held Qwen recombines rather than climbs: 53% of its proposals differ from every shown strategy by three or more
    features (blind 19%, hill 18%), and so do 38% of its new-best events (none of the dice's 76). Per proposal it beats
    the round's best less often than the dice (1.4%, against 2.5% for blind and 4.0% for hill), but gains more per
    event. At its own 3,000 archive states, its expected one-step gain is about a quarter of that of hill children of
    the same parents (interval below zero) and about half of blind's (interval just reaching zero). One-step gain does
    not predict the final score, though: hill has 2.2 times blind's and ends level with it.
  - SmolLM2 is the other way round: its mask-decided lines are worse than its own (-0.056 within a round, p 0.0002),
    and its gains came mostly from asked lines the model itself led (kept at least 0.5).
  - The strategy behind most final bests, max(pair,net), entered through the archive shown in the prompt, not through
    the mask (in a shown strategy in 1,087 of 1,089 mask-decided lines that carry it; up to 287 of those could also be
    the mask finishing a nested feature).

**Form controls (fork 19 option f; rule fixed 2026-12-07, before any form control has a score).** The question: would a
proposer with no model, writing lines of the form that mask repair gave held Qwen's lines, reach held Qwen's level? The
two constructions below were calibrated on structure only (scripts in the pilot 3 read folder, `analysis/proto_shape.py`
and `analysis/voi/calibrate_mix4.py`). Until the Stage 1 population (2026-12-07/08), no form line had been scored at full
size (1,000 proposals, 125-pair sets): the only scoring scripts before it scored dice children. The test suite's quick
form runs (60 proposals, 6-pair sets, temporary folders, numbers never read or printed) do not count as a form score.
- Arms. All are in `precog/lm/inspire_form.py`; inspire.py, grammar.py, model.py and worker.py are untouched, so no stored
  folder changes its fingerprint.
  - F1 "shape": design 1's construction with its frozen knobs (copy a shown strategy 15% of the time, chosen by fit rank
    and partly re-weighted; otherwise 1-4 terms, 65% of them from the shown strategies, anchored 70% on one of them,
    41% keeping the shown weight).
  - F2 "mix": design 3's construction at its best calibration point (one whole shown strategy 12% of the time, weights
    kept 90%; otherwise recombine three of the six shown, the best weighted 1.3: 68% of features from them, 25% keeping
    their weight; term counts and new weights drawn from Qwen's). It failed G3 at that point and was refit (below): two
    of the six shown instead of three, 30% keeping their weight.
  - What they share with every arm: the first population, archive, budget (1,000 proposals in 10 rounds of 100) and
    finish(). Their parents come from the model prompt's own random stream, `Random(f"{seed}-{rnd}")` consumed exactly as
    `_prompts_model` consumes it (nudge draws included), so in round 1 they see Qwen's parents. Their own choices come
    from `Random(f"{seed}-{rnd}-form")`. They have no prompt, no nudge and no fresh random strategy. Every line is in the
    language: 1-4 distinct features, weights 1-9.
  - The dice population: plain blind and hill, seeds 0-399, run by inspire.search itself, in `../data/lm_form/dice/`.
    F1 and F2: seeds 0-399, in `../data/lm_form/`.
- Gates, all passed before any form score is read:
  - G1, the loop. With blind's operator, the form loop writes the same proposals.jsonl and final.json as inspire.search,
    byte for byte, on a full seed.
  - G2, the parents. On seeds 0-2, round 1, each form control's 100 parent sets equal those in pilot 3's stored Qwen
    prompts (300 of 300).
  - G3, the form on Qwen's contexts. On held Qwen's 3,000 stored contexts, three lines per context from each control
    are within 0.04 of Qwen's lines on every measure: the shares of 1, 2, 3 and 4 terms; features found in a shown
    strategy; same features as a shown strategy; exact copies; same features as the best shown; three or more features
    from every shown strategy; already in the archive; weight kept (a shown feature written with its weight in a shown
    strategy). A construction that fails may be refit on structure only until the first form score exists; after that
    it is dropped, never refit. If both fail, nothing is read and the fork goes back to Wes.
  - The dice. Seeds 0-2 equal the stored pilot runs byte for byte, and the 400-seed bar reproduces the scratch
    population's 0.8462 (same code). Since the review below, every seed must also equal the scratch population's run
    (best strategy, check, search, first population's best, repeats, held-out top 24, float for float; the per-seed rows
    are kept in the pilot 3 read folder, `analysis/voi/dice_*.json`), and `run` checks this before any form run starts.
  - G4, drift (does not stop the reading). The same measures over each control's own 400 runs. A measure more than 0.05
    from Qwen's means its sentences say "a recombiner without a model", never "Qwen's form".
  - Gate results (2026-12-07, before any form score; `../data/lm_form/gates/`). G1 passed (blind's operator through the
    form loop gives the stored blind seed 0, byte for byte), and G2 passed on the parent stream (300 of 300; the controls
    share the stream, so this is one check, not one per control; each form run's own recorded round-1 parents are checked
    after its search by `run` and again by `read`). In G3, shape
    passed (largest gap 0.030, repeats). mix failed at its frozen point (three or more features from every shown
    strategy: 0.577 against Qwen's 0.530, a gap of 0.047). It was refit on structure only:
    `../results/form_controls_2026-12-07/refit_mix.py`, 144 points on its own random stream, 38 within 0.04; the frozen
    point gave 0.047 there too. The point with the smallest largest gap (0.020) was taken: two parents instead of
    three, weights kept 30% instead of 25%. It then passed G3 on G3's own draws (largest gap 0.020).
  - Review before Stage 1 (2026-12-07, before any form score; four lenses, a skeptic per lens; files in the session
    scratch, the changes here). No finding could change the outcome letter; every confirmed one was fixed before `run`:
    - `run` printed a single-seed form score every 50 runs and interleaved dice and form runs. Now it runs the dice
      first and checks them seed by seed (the dice bullet above) before any form run; it runs only the constructions
      that passed their gates; it checks the round-1 parents of form seeds 0-2 right after their searches; it prints no
      form score.
    - The outcome sentences now follow G4: if the construction that gives E_F drifted, A and B say "a recombiner without
      a model" and drop "matched to the form mask repair gave held Qwen's lines". A prints M3 as 0.8599, not 0.860.
    - A construction that fails its gates is dropped everywhere (run, decide, read); "depends on its construction" needs
      both to pass.
    - `read` also refuses a gates record of other code or tolerance, any run whose levers (levers.json or final.json)
      are not the defaults, a missing file, and held Qwen's stored checks not giving M3. The gates record is written once
      per form code (a rerun must give the same results), records TOL and a hash of the reading code, and `gates` refuses
      while form runs of other form code exist (the refit clause, in code). The reading records the rule's constants.
    - The mix docstring still said three parents. Fixing it moved the form fingerprint from 9f5d5b92 to 63b63143; the
      gates were rerun under it with identical results (G1 byte for byte, G2 300 of 300, G3 shape 0.030 and mix 0.020;
      `gates_63b63143.json`).
    - Tests 23 to 90; of 191 single-line mutants of inspire_form.py all are killed except 15 that cannot change behaviour.
    - Kept as the rule says, and printed as described: E_F is the larger of two means (about +0.0007 high when they are
      equal); M3 is a three-seed mean (SE 0.009); on Qwen's contexts the controls repeat fewer lines than Qwen (shape
      7.4%, mix 9.1%, Qwen 10.6%), worth about +0.0015 to a dice run per 30 proposals; "power above about 0.7" at
      g = 0.012 holds at hill's per-seed SD (0.69 at 0.026, about 0.85 at 0.021, 0.97 at Qwen's 0.016). One property of
      the rule itself: the B line sits only 0.0017 above BAR_D, so if both forms truly sit at the dice bar, E_F's noise
      alone turns C into B about 15% of the time. Kept, not refit: E_F is the best estimate of the bar, the B/C line is a
      value-of-information line and near it both choices are worth about the same; the reading says when B rests on a
      form lead that is not shown at 95%.
  - Second review (2026-12-07/08, after the population had finished and before `read`; two lenses, a skeptic per
    finding; files in the session scratch). Nothing could change the outcome letter, and no Stage 1 form score had been
    printed (both run logs hold no form line with a score). Every fix is below the fingerprint line, so FORM_SHA stays
    63b63143 and no run folder changed; the reading code's hash moved (gates record 22da3e09, reading f3c3d6c9; nothing
    compares the two):
    - With one process (`--procs 1`, or a machine with fewer than 6 logical CPUs), `run` printed every form run's
      score through inspire.finish; the test missed it because its fixture silenced the print. The in-process path now
      silences it as the workers do, and the test runs without that fixture.
    - `run` now forces seeds 0-2 into every call (so the byte check and the parents check always run), checks each
      finished folder as `read` does, and its workers refuse code whose fingerprints differ from the parent's.
    - Printing: E_F, BAR and g to 5 decimals and the share to one decimal (at 4 decimals E_F 0.85987 printed as M3);
      "its own lead" under drift; the power line uses the lead's SE when E_F sets BAR and is left out in A; the
      near-boundary line names only what can move the boundary that is near.
    - G4 built the archive's key set once per proposal (8 GB peak); once per round gives identical measures at 0.4 GB.
    - Tests 90 to 95; the 13 single-line mutants of the changed code are all killed.
- Stage 1 reading (CPU). E_F1 and E_F2: each control's mean check score of the best strategy over seeds 0-399, with its
  SE. E_F: the larger, over the constructions that passed. BAR_D: the mean over seeds 0-399 of the per-seed better of
  blind and hill. BAR = max(BAR_D, E_F). M3 = 0.8599 (held Qwen, seeds 0-2). g = M3 - BAR.
  - A, E_F at least 0.8599: park, no 4090. "A recombiner without a model, matched to the form mask repair gave held
    Qwen's lines, reaches E_F (SE) over 400 seeds, at or above held Qwen's 0.860 on seeds 0-2. No model is needed for
    that level; nothing is credited to the model."
  - B, not A and g below 0.012: park, no 4090. "The form leaves g for the model, less than 32 seeds would detect with
    power above about 0.7; not credited, not pursued." Also printed: the share of Qwen's lead over a single dice that
    the form explains, (E_F - max(E_blind, E_hill)) / (M3 - max(E_blind, E_hill)).
  - C, g at least 0.012: Stage 2.
  - In every case: a form control joins the controls if its mean minus BAR_D has a 95% lower bound above zero (SEs in
    quadrature); and if E_F1 and E_F2 differ by more than 0.006, "the form control depends on its construction" is
    printed.
- Stage 2 (4090, only on C). Held Qwen on seeds 3-34 with every pilot 3 lever and the same generation record (943e38e6;
  the venv stays at torch 2.11.0+cu128 and transformers 5.22.2 until it ends). Fixed n, no look before all 32 are done;
  seeds 0-2 are never pooled in. d: the mean over seeds 3-34 of Qwen's check minus BAR, with a 95% t-interval (df 31)
  and BAR's SE added in quadrature.
  - S2-1, lower bound above zero: "Held Qwen beats the dice bar and a form-matched recombiner without a model by d
    (interval). The model's choice of content under the mask carries it, not the form." The label "model plus mask
    repair (mask decided x%)" stays, and no sentence about the model's ideas is written. Fork 18 (b) and (c) become
    eligible; the refused-step ablation is the named follow-up; Wes decides.
  - S2-2, d above zero but the interval reaches zero: "Not shown; a lead above the interval's upper end is unlikely, a
    smaller one is not excluded." Park; build T3a.
  - S2-3, d at or below zero: "No lead over the bar." Park; build T3a.
- Described only, never deciding: E_blind, E_hill, E_F1 and E_F2 with their SEs and spreads; repeats; the archive's
  top 24 on held-out families; the G4 measures; in Stage 2, the paired line from `report --seeds 3-34` (plain dice at
  seeds 3-34 in `../data/lm_inspire/`, CPU) and the source attribution of pilot 3's read.

**Form controls, Stage 1 result (population 2026-12-07/08, read 2026-12-08; `../data/lm_form/stage1_63b63143.json`;
log, reading and a copy of the exact code in `../results/form_controls_2026-12-07/`).** 400 seeds each, check score of
the best strategy at 1,000 proposals, every gate passed (dice equal the scratch population seed by seed, seeds 0-2 byte
for byte; round-1 parents equal Qwen's; both constructions passed G3):
- blind 0.8333 (SE 0.0012, SD 0.023), hill 0.8326 (0.0013, 0.026), shape 0.8164 (0.0012, 0.023), mix 0.8398 (0.0010,
  0.020). BAR_D 0.84620 (SE 0.0010) reproduces the scratch bar. E_F 0.83979 (mix), below BAR_D, so BAR = BAR_D and
  g = 0.8599 - 0.84620 = +0.01370.
- **Outcome C: Stage 2.** Mix beats each single dice (+0.0065 over blind) but not the per-seed better of the two: a
  recombiner without a model, matched to the form mask repair gave Qwen's lines, does not reach the dice bar. Neither
  construction joins the controls (both means are below BAR_D), and "the form control depends on its construction"
  (shape 0.0234 below mix).
- Described: G4 shows no drift (largest gaps shape 0.030, mix 0.021, line 0.05). Repeats: held Qwen 0.106 (seeds 0-2),
  blind 0.215, hill 0.305, shape 0.073, mix 0.088. Held-out top 24: blind 0.313, hill 0.307, shape 0.284, mix 0.336
  (mix highest, the only measure where a form leads). Of M3's lead over the better of the two dice means (blind), mix
  covers 24%.
- Near the boundary: g sits 0.0017 above the B/C line, and only M3's three seeds (SE 0.009) move it; the forms do not
  set BAR. Stage 2's power at a true lead of 0.0137: 0.80 at hill's per-seed SD, 0.89 at blind's, 1.00 at held Qwen's.
- Stage 2 launched 2026-12-08 00:25 on the 4090 (`../results/inspire_stage2_2026-12-08/`): `run_stage2.sh` (VRAM and
  generation record 943e38e6 checked at the start, the generation-code check after every seed), with every search's
  output sealed in `sealed/` until all 32 are done. The reading, `read_stage2.py`, was written and tested on planted
  data before the first run started (hashes in `SHA256SUMS_at_launch.txt`); it refuses anything short of 32 finished
  runs of pilot 3's levers, search code and generation record. Plain dice at seeds 3-34 for the described paired line:
  `run_dice_3-34.sh` (CPU); all 64 runs equal the Stage 1 dice population's runs of the same seeds, every field of
  final.json (`check_dice_3-34.py`).
- Pre-data review of the Stage 2 scripts (2026-12-08, while the job ran, before any Stage 2 result was read; two lenses,
  a skeptic per finding). Rule fidelity: nothing found. Integrity: two findings, both refuted as defects, with true
  premises kept as hardening. The reader took final.json's check score and held record on trust, and finish() and
  held_summary() lie below inspire.CODE_SHA's cut, so a rerun after an edit to them would re-score finished seeds
  unnoticed (the code is today byte-identical to pilot 3's snapshot). Amendment, refusals only (the statistic, the
  outcome lines and the sentences are unchanged; the launch version is kept as `read_stage2_at_launch.py`):
  `verify_stage2.py` requires the five code files to equal pilot 3's snapshot and replays every run with inspire.search
  from its own stored model outputs (no draw allowed, no print); levers, log and final must come out byte for byte.
  It reproduces pilot 3's seeds 0-2 exactly and catches 12 tampered copies; `read_stage2.py` calls it for all 32 seeds
  before any score is computed. Also noted: a rerun of the job calls finish() again on finished seeds (identical while
  the code is unchanged), and the job belongs to the session's background shell but survives that shell being stopped.
  A second review of the amendment (same form) confirmed one minor finding: the code check compared raw bytes, so a git
  checkout rewriting LF as CRLF (autocrlf is on here) would have blocked a genuine reading while every other identity
  check ignores line endings. Fixed: each file is compared with pilot 3's snapshot copy, line endings aside, and the
  copy must match the snapshot's checksums. Kept as hardening from its refuted findings: the reading also replays pilot
  3's own seeds 0-2 as the replay's control (never pooled in), and records the verifier's hash. Its crash simulations
  (10 kill and resume states on copies of seeds 0-2, each in a fresh process with another hash seed) all replayed byte
  for byte. Hashes of the amended files: `SHA256SUMS_amended.txt` (read_stage2.py 0d721dd8, verify_stage2.py
  ae51ced6); the tests (15 verifier, 26 reader checks) are in `tests/`. run_stage2.sh was not touched while it ran.

**Form controls, Stage 2 result (held Qwen, seeds 3-34, 4090 2026-12-08 00:25-05:07; read 05:10 by `read_stage2.py`
after all 32 were done; `../results/inspire_stage2_2026-12-08/sealed/stage2_reading.txt` and `.json`).**
- Every search exited 0 with empty stderr, and the generation-code check passed after each one. The reading replayed all
  32 runs byte for byte from their stored model outputs under pilot 3's code (control: pilot 3's seeds 0-2, 3 of 3).
  The reader's and verifier's hashes equal `SHA256SUMS_amended.txt`, and run_stage2.sh still has its launch hash.
- Held Qwen's check over seeds 3-34: mean 0.84338 (SD 0.02539, min 0.7931, max 0.8764). BAR 0.84620 (BAR_D, SE 0.00100).
  d = -0.00281, SE 0.00460, 95% interval (t 2.0395, df 31) -0.01219 to +0.00657.
- **Outcome S2-3: "No lead over the bar." Park; build T3a.** The label stays "model plus mask repair". Nothing is
  credited to the model's ideas or to its choice of content under the mask. Fork 18 (b) and (c) do not become eligible.
- An independent recomputation from final.json gives the same numbers and outcome. It shares no code with the reader
  and uses scipy's t quantile, 2.03951 (`analysis/recheck_stage2.py`).
- Described only, never deciding:
  - Mask decided 79.8%, pooled (25,524 of 32,000 answers; asked 83.9%; 73.7-85.1% per seed). Pilot 3 had 78.9%.
  - The paired line (`report --seeds 3-34`, plain dice at the same seeds): model 0.8434, better dice 0.8459.
    Difference -0.0025 (SD 0.030, interval -0.0135 to +0.0084); Qwen leads on 16 of 32 seeds. At seeds 3-34 the
    per-seed better dice averages 0.8459, an ordinary draw of BAR_D's 0.8462. Seeds 0-2 drew a low 0.8408.
  - Where pilot 3's +0.0191 went:
    - 0.0054 of it was the low dice bar at seeds 0-2.
    - The remaining +0.0137, at the 400-seed bar, does not recur. Held Qwen averages 0.8599 on seeds 0-2 and 0.8434
      on seeds 3-34. The gap is 0.0165, about 1.1 SE of a three-seed mean at this SD.
    - The interval's upper end, +0.0066, is below +0.0137.
  - Source attribution (`analysis/read_sources_3-34.py`): pilot 3's read_sources.py with seeds 3-34, held Qwen and the
    dice only. Every prompt was replayed and every row matched.
    - Proposals: own 16.1%, asked and model-led 4.2%, mask-decided 79.8% (pilot 3: 16.6%, 4.6%, 78.9%).
    - Mask-decided lines made 268 of 325 new-best events (82.5%, in proportion to their share, p 0.24) and 84.8% of
      the rise in best search score. They are the final best on 19 of 32 seeds (own lines on 13).
    - Within a round, mask-decided lines are worse than Qwen's own readable lines (-0.018, p 0.0002). At seeds 0-2
      they looked as good (+0.012, p 0.20); that described pattern does not hold at 32 seeds.
    - Model-led asked lines beat own lines (+0.040, p 0.0002), as at seeds 0-2 (+0.063). They are 4% of proposals.
    - Per proposal, held Qwen beats the round-start best 2.5% of the time; blind does so 3.1% and hill 5.4% at the
      same seeds.
  - Held Qwen's 0.8434 lies between mix (0.8398, Stage 1, 400 other seeds) and the bar. The seeds differ, so this is
    not tested.

## 22. Odds before data (judgment, informed by the pilots)

T1 gates pass by the second attempt 95%. A held-out pair that passes the nesting and shortcut checks
is found among the reserve families 70%. T2 "movable" passes for Qwen 95%, for SmolLM2 70%.
Solver-taught beats tweak-taught 5%. Arithmetic-trained adapters differ from base by less than 0.03
in choice quality 80%. T3 primary contrast: progress 10%, real but small 15%, any effect below +0.04
50%, inconclusive 20%, harm 5%. Any variant that was not taught the tweak rule reaching the tweak
line: 5%. The likely outcome is a validated instrument, a small gain from verified practice on
trained families and none on held-out ones. Pilot 7 is the reason: a verified proposal is a right
answer with no visible procedure, which is what the solver-taught adapter was given. That would be a
clean negative for "the loop produces ideas" at this model size, with an instrument ready for
whatever comes next. If T2 confirms it, the better use of T3's hours is to change what is exchanged
(a proposal together with the checked steps that led to it), not to repeat the exchange.

## 23. What this does not measure

- **Not novelty to the designer or the world.** A pass means: untried in that world, in a kind of
  world absent from training, confirmed by its effect. Only rungs 3 and 4 could go further and no
  model here would score on them.
- **Not outside formal structure.** The worlds are small rule puzzles with cover stories. "Outside
  mathematics" is met as "outside arithmetic, proof and answer keys", plus one masked real table.
- **No line marks where "inference" begins.** The reference lines are named programs, not a
  definition of thinking, and the search for cheap rules was about 70 hand-written strategies, not
  exhaustive. The ladders are versioned and every raw output is kept, so a stronger cheap rule found
  later re-scores all history on CPU.
- **These four families top out at counting.** See section 19. A reading above the counter line
  needs harder worlds, which none of the present models is close to needing.
- **A small idea.** One proposal is three or four names. Plans, explanations, stated rules and the
  choice of which experiment to run are not measured, and pilots 1-4 show stated rules are out of reach.
- **Two held-out families, one assignment of sides.** Intervals cover worlds and seeds, not families.
- **On dance with 6 trials the tweak and counter lines coincide** (0.618 and 0.616 on the dev worlds),
  so "reached the counter line" says nothing more than "reached the tweak line" in that cell.
- **The evidence difference over all worlds has a blind spot, which is why the gate does not use
  it.** It is zero in expectation for anything that ignores the outcomes, but an adapter that used
  the outcomes only to decide when to copy a shown trial, and guessed otherwise, shows a small
  positive value with no skill in choosing. The gate reads the evidence difference among twin pairs
  with a new answer in both twins, which timing of copies cannot move; both are printed.
- **Three seeds are few.** The gates see a gain of 0.10 reliably and a gain of 0.04 one time in
  four (section 20). A "not passed" is not evidence of no effect.
- **The answer reader is strict.** The last "Answer:" line is the one judged; a label written
  another way ("**Answer**:") counts as no answer. The share of outputs with several answer lines
  is reported per variant. This matters for the base readings, not for one-line adapter answers.
- **Cheap judgement is not trusted anywhere.** Both small models approve every proposed rule. A ledger
  of how well agreement, self-consistency and confidence predict the verdict is built only if some
  model's proposals come from the evidence on a held-out family; until then an unchecked idea from
  these models is worth its base rate.
- No claim about understanding or consciousness. A capability is measured.

## 24. Forks for Wes

6. **Scope of "outside math".** The default is rule puzzles judged by running plus one masked real
   table. A tier with real content (named columns from a public collection of measured tables) needs a
   free download and its own gate. Recommendation: decide after T2.
7. **Build T1a now?** About 630 lines, 370 of which exist as pilot code, then T2 costs six to eight hours
   of GPU on the 3090 (first written as three to four; built on 2026-11-21). Recommendation: yes. It turns today's one-seed pilot into a three-seed reading with a
   properly held-out pair of families, and that reading decides whether T3 is worth running.
8. **A larger proposer.** The 7B on disk sits at chance too, so size alone is not a shortcut. A larger
   free local text model would need a download and a 4-bit loader. Recommendation: not before T2.
9. **Your own attempt at 64 prompts** (about an hour). It shows what a person reaches from the same
   prompt text, the only evidence other than code that the upper lines are reachable. Recommendation: once, during T2.
10. **Edits to shared code.** `model.py` and `worker.py` get pass-through options with unchanged
    defaults; `tasks.py` is not touched; new data goes under `data/lm_idea/`. Recommendation: approve.
11. **A defect found in the existing harness while checking this design.** `train_lora` cuts training
    targets at 256 tokens while generation allows 300, with no warning. In the stored Part III data
    375 of 27,600 rows for Qwen students (1.4%) and 696 of 27,600 for SmolLM2 students (2.5%) were
    cut, and 69 and 255 of those lost their final answer line; in the population data 69 of 8,400
    and 34 of 5,400. It touches every arm that trains on model-written solutions, so comparisons
    between arms are little affected, but the absolute numbers carry it. Recommendation: raise the
    cap to the generation limit and record a cut-row count before the next arithmetic run, and say
    so in the research log; do not rerun old results for it.
12. **The halved-evidence reading is no longer a gate** (changed 2026-11-21, before any model saw
    these worlds). Section 21 used to require that halving the trials lowers the taught adapter's
    number. The taught tweak rule itself barely has that property (0.024 net of guess, and it gains
    on trio), so a perfect student would fail most of the time and the plan would then say "not
    adopted". Default taken: "tracks evidence" is decided by the twin-world evidence difference
    alone, with both intervals; the halved reading is printed beside the teacher's own drop. The
    alternative is to keep it as a gate for the solver-taught adapter only, whose teacher drops by
    0.111. Either choice can be applied afterwards on CPU: the raw answers to the halved prompts are
    stored whichever way it is decided.
13. **Two rules about reading T2 that the plan had left open, fixed on 2026-11-21 before any answer
    was read.** (a) Which model has to pass: default taken, the instrument is adopted if some taught
    adapter passes both gates in at least one model, because the gates ask whether the instrument
    can register an installed skill; a model that the same training does not move is a finding about
    that model. The stricter reading is "both models". (b) What "present in every seed" leads to:
    default taken, two more seeds (3 and 4) and one more reading on five, at roughly two hours of GPU
    per extra seed for both models. The alternative is to call it "not passed". **Wes confirmed both
    defaults on 2026-11-21, while the run was still collecting and before any answer was read
    ("defaults then, we're still just collecting data").** Inside default (b) one detail was left
    open and I settled it the lenient way, in the same spirit: when the second stage runs, every
    gate of that model is read again on five seeds, not only the gate that was "present" (in a
    planted uneven-effect case that is 99% against 91% adoption, at a cost of 5 more false
    adoptions in 4,000 under pure training luck). The strict reading is the alternative.
14. **What T3 trains on, now that T2 is in (opened 2026-11-29).** T2 showed that the exact solver's
    answers teach these models little (solver-taught +0.02 to +0.05) while answers chosen by a simple
    one-edit rule teach that rule (+0.13 to +0.20); both were answer-only. T3 as written trains on the models' own verified proposals, which are right
    answers with no visible procedure, so its likely outcome is "real but small" on trained families
    and nothing held out. Options: (a) run T3 as written, as the clean negative control for the loop
    (2-6 h of GPU, mostly settles a question section 22 already expects); (b) change what is
    exchanged first: a proposal together with the checked rule or steps that produced it, so that a
    student can learn a procedure, with T3's controls unchanged (a design and CPU-validation pass of
    about a day before any GPU); (c) neither yet, and do T4 (the digits table) first to see whether
    the taught tweak habit carries to real data. Recommendation: (b), with (a)'s verified-answers arm
    kept as one of its controls, so the same run also answers (a). T1b (the full planted-idea matrix
    and the broken-checker set) comes before any T3 claim in every option. **Wes chose (b) on
    2026-12-04 ("Redesign T3 first").** The redesign is section 21b.
15. **Power for T3's held-out primaries (opened 2026-12-04).** The designs' own ideal learners predict
    held-out effects near the smallest gain of interest (+0.04; the loop design's ideal verdict effect
    is +0.039). Before T3b, simulate the primary contrasts with planted learners at the planned 8 seeds
    and report the power; if it is under 0.8 at +0.04, either raise the seeds or say in advance that a
    null cannot rule out +0.04. Default: simulate first, decide after.
16. **A control matched on supervised tokens.** `train_lora` averages the loss over target tokens, so in
    a trace target the answer line carries a smaller share of the loss than in an answer-only target.
    FR+ against FRa therefore changes two things at once. Default: add FRa-pad, the answer-only target
    preceded by neutral filler of the trace's length, as a third arm in T3a's pilot only, and keep it in
    T3a if it differs from FRa.
17. **When only one model learns the trace format.** Default: T3b runs for each model whose FR+ passes
    the T3a gate; the result is labelled "one student", as T2's wording already requires.
18. **The inspiration lever's next step (opened 2026-12-04).** Pilot 2 found the models' free-written
    strategies behind the dice, mostly because 76-85% do not parse. Options: (a) grammar-constrained
    generation, so that every proposal is a strategy and only the ideas are compared (a few hours of
    build and an hour of 4090); (b) the 7B model on disk as proposer (about 16 GB, one model at a time);
    (c) a learning loop: train the proposer on its own best strategies and search again; (d) park the
    lever and build T3a. Recommendation: (a) first, because it answers "are the ideas better than dice"
    cleanly, then (d); (b) and (c) only if (a) shows the ideas carry anything.
    Update 2026-12-05: (a) is built and reviewed four times. It does not answer that question cleanly. With the
    real models on the CPU, the mask chose most of what was asked (for SmolLM2 only when a cut fifth term
    counts as choosing; predicted mask decided about 0.78 for
    Qwen and 0.62-0.72 for SmolLM2, section 21c), because most unusable ideas lie outside the language:
    nested features for Qwen; for SmolLM2 about half the loss is a cut fifth term. Options now:
    - (a1) Run pilot 3 as built (about 1.5 h of 4090) and read it as "model plus mask repair against dice",
      under the corrected rule.
    - (a2) Change the ask so that the model rewrites its own idea in the language, for example with a
      one-line instruction before "Answer:". Measure kept on the CPU first (about 1 h), and run pilot 3
      only if mask decided falls near the own-line baseline (about 17% of answers for Qwen, 9% for SmolLM2).
      A caution from the third review: a line drawn under the mask from contexts where the model wrote a
      usable line itself still has kept < 0.5 in 55% for Qwen (22.5% for SmolLM2), so Qwen's rewrite
      would need to move its own probability into the language, not only its wording.
    - (d) Park now and build T3a.
    Recommendation: (a1). It is ready, its result is honest under the corrected rule, and at or below zero
    it parks the lever with a sentence that claims nothing about the ideas. Decision: Wes.
    **Wes chose (a1) on 2026-12-07 ("Run pilot 3 (a1)").** Result (section 21c, "Pilot 3"): held Qwen +0.0191 over
    the better dice on seeds 0-2, model plus mask repair (mask decided 78.9%); held SmolLM2 -0.0166 (61.0%). By the
    rule, Qwen's result opens fork 19.
    Closed 2026-12-08 through fork 19: Stage 2 read S2-3 (held Qwen -0.0028 against the dice bar over seeds 3-34). The
    lever is parked. (b) and (c) never became eligible, and (d), T3a, is next.
19. **Model or mask: what carries held Qwen's +0.019 (opened 2026-12-07).** Pilot 3's rule sends this to Wes before
    more 4090 time. What stored data already says (21c, described): against the 400-seed dice bar (0.8462) the lead
    is +0.0137, which a three-seed mean of the dice bar reaches 12% of the time; the winning lines were mask-decided
    but are mostly the model's recombinations of the strategies shown in its prompt. The stored data cannot say
    whether a proposer with no model, writing lines of the same form, would do as well. Options:
    - (f) Form controls first, on the CPU. A new module (`precog/lm/inspire_form.py`, so inspire.py, grammar.py,
      model.py and worker.py stay untouched: no fingerprint change and no replay) adds two proposers with no model,
      matched to the form mask repair gave held Qwen's lines (about 80% four-term lines, about 70% of features taken
      from the six shown strategies, Qwen's copy and re-weight rates), drawing their parents from the model prompt's
      own random stream so round 1 shows them Qwen's parents. They run 400 seeds next to the 400-seed dice (under 1 h
      of CPU; build about half a day to a day, from calibration code already in the saved analysis). Gates before
      any score is read: the loop reproduces inspire.search byte for byte with blind's operator, round-1 parents
      equal Qwen's, and each control is within 0.04 of Qwen's form on Qwen's stored contexts. Reading, fixed before
      data, with E_F the better control's 400-seed mean and g = 0.8599 - max(0.8462, E_F):
      E_F at least 0.8599: park, "no model is needed to reach held Qwen's level; nothing is credited to the model";
      g below 0.012: park, "the form leaves too little for the model to show"; g at least 0.012: held Qwen on 32 new
      seeds (3-34, about 4.3 h of 4090, power 0.80-0.96 at +0.0137, lower near the winner's-curse-sized +0.010),
      credited only if the 95% interval of its mean over the bar lies above zero, and then only as "the model's
      choice of content under the mask"; otherwise park. A positive result makes options (b) and (c) of fork 18
      eligible.
    - (d) Park now. Write: "held Qwen is model plus mask repair, +0.0137 over the 400-seed dice bar, which three
      dice seeds reach 12% of the time; nothing is credited". Then build T3a.
    - Considered and not recommended: 32 new held-Qwen seeds with no form control (a positive could still not be
      credited to the model); swapping the mask's choice at refused steps for a uniform one in round 1 (1.7 h of 4090,
      no form control, and the uniform walk writes one-term lines 95% of the time).
    Recommendation: (f). It spends no 4090 time, it ends in a sentence that stands in either direction, and it is
    the only route to (b) and (c). (d) is better if a confirmed lead would not change what comes next. Decision: Wes.
    **Wes chose (f) on 2026-12-07 ("Build form controls (f)").** Its reading rule is section 21c, "Form controls".
    Stage 1 (2026-12-08, section 21c "Form controls, Stage 1 result"): outcome C. The better form control (mix, 0.8398
    over 400 seeds) stays below the per-seed better dice (0.8462), so g = +0.0137 and held Qwen runs on seeds 3-34
    (Stage 2, started 2026-12-08 00:25, read by `read_stage2.py` only once all 32 are done).
    **Stage 2 (2026-12-08, section 21c "Form controls, Stage 2 result"): outcome S2-3, "No lead over the bar."**
    Held Qwen averages 0.8434 over seeds 3-34. That gives d -0.0028 against the dice bar 0.8462 (interval -0.0122 to
    +0.0066); mask decided 79.8%. Fork 19 is closed by the rule: the lever is parked, nothing is credited to the
    model, and T3a is next.
20. **The forced-prefix drop does not separate a follower from a name copier on the trained side (opened 2026-12-08,
    while building T3a's planted agents; it bears on T3b's entry rule, not on the pilot).** Section 21b runs T3b only
    if FR+'s forced-prefix drop exceeds 0.20, and says a copier does not drop. A copier that answers with the names its
    fit line mentions does: 0.282 on the trained side (relay 0.788, above the follower's 0.749; dance 0.306; trio
    -0.224; alloy -0.265), 0.021 held out. The twin's line names the twin's best rules, so copying its names moves
    the answer. The share of forced answers that are new and voted for by the forced rules (`follows_forced`, computed
    by `read` on the pilot's forced reading and pinned for the planted agents) separates them: follower 1.000;
    copier 0.172; decorator 0.115; rationaliser 0.105 (trained side; at most 0.123 held out). Options:
    - (a) Keep the drop rule and add: `follows_forced` at least 0.42 on the trained side. A model that follows the
      forced rules with probability q and otherwise behaves as the copier scores q + (1 - q) x 0.172, so 0.42 is
      q = 0.30, the same q at which a follower-or-ignorer mix first passes the drop rule (0.669 q > 0.20).
    - (b) Read the drop on the held-out side only (copier 0.021, follower 0.478). It is clean against this copier, but
      the trained-side question is the one T3a asks, and held-out drops will be small if the format barely carries.
    - (c) Keep the rule as written, and accept that a name copier can open T3b.
    Recommendation: (a). It costs no GPU time, the pilot already prints the number, and it leaves the drop rule as it
    is. The pilot's go/no-go does not use the drop, so this fork can wait for the pilot. Decision: Wes.
    **After the block (2026-12-11): this fork now decides T3b.** Qwen's drop is 0.311, above the bar and above the copier's
    0.252 on the same worlds. Its follows share is 0.396 (seeds 0.396 / 0.406 / 0.386), under (a)'s 0.42. So (a) closes
    T3b for Qwen and (c) opens it. Under (b), Qwen's held-out drop is 0.071 against a follower's 0.491, and (b) names
    no bar. SmolLM2 fails the drop rule under (a) and (c). (a)'s 0.42 was written before any model reading; moving it now
    would be moving it after seeing the result.
21. **S+ training memory (opened 2026-12-08; for T3a's DARKTOWER block).** S+ targets run to 732 tokens; about half
    are longer than `train_lora`'s default cut of 256, and a cut would drop the answer line. So S+ trains with
    `max_target_tokens` 768 (`worker3.train`), with rows of up to 1,066 tokens (Qwen) and 1,085 (SmolLM2) including the
    prompt. Peak memory
    at the default batch (4 rows, accumulation 2) under the 0.55 VRAM cap (13.2 GiB on either card) is unknown. A
    152k vocabulary makes Qwen's loss tensors grow with length. The pilot's probe trains the 16 longest S+ rows for
    one epoch and records the peak or the failure in `probes.json`. If it fails, the options are:
    - (a) Gradient checkpointing as a pass-through option of `train_lora`, default unchanged (the fork 10 pattern). The
      transmit design assumed it. It changes memory, not the loss.
    - (b) Batch 2 with accumulation 4: the same effective batch, without editing `model.py`, but S+ then differs
      from T2's solver-taught adapters in micro-batching as well as in the visible steps.
    - (c) Shorter S+ traces, for example eliminations without evidence text. That is a design change, and the checker
      and the transmit numbers would have to be redone.
    Recommendation: (a) if the probe fails; nothing if it passes. It is the only option that keeps S+ and T2's O
    adapters on the same training recipe. Editing `model.py` is Wes's call.
    **Pilot probes (2026-12-08, 4090, 0.55 cap = 13.19 GiB; 16 longest rows, one epoch).** At 4 rows x 2 passes, S+
    failed for both models, and so did Qwen's FR+ (21b, "First attempt"). At 1 row x 8 passes, every probe fits: S+
    peaks at 10.37 GB (Qwen, 1,066-token rows) and 7.65 GB (SmolLM2, 1,085), FR+ at 5.97 / 5.29 GB. A straight line
    through Qwen's two 1 x 8 probes gives about 2.7 GB plus 7.2 MB per token in a pass. About 2.4 MB of that is the
    loss's vocabulary-sized tensors (152k entries, fp32), which gradient checkpointing does not remove. So (a), Qwen's S+
    at 4 x 2 with checkpointing (about 4,260 tokens a pass), comes to roughly 13-16 GB, at or over the cap. This is an
    estimate, not measured. A further option:
    - (d) 1 row x 8 passes for every arm of the block: measured to fit, no `model.py` edit, the same 8 rows per
      optimizer step. As in (b), S+ then differs from T2's O adapters in micro-batching, unless the block also retrains
      the O arm at 1 x 8 (more DARKTOWER time: one O training per seed and model).
    Updated recommendation: (d), with the O arm retrained at 1 x 8, so that S+ and O share one recipe. (a) is the only
    option that keeps T2's 4 x 2, but it is estimated not to fit Qwen's S+ under the cap. Decision: Wes (GPU time).
    **Decided 2026-12-08 (Wes): (d).** Every arm of T3a's DARKTOWER block trains at 1 row x 8 passes per optimizer
    step (`t3a.TRAIN_BS` x `TRAIN_ACCUM`), the pilot's setting. T2's O arm is retrained there at 1 x 8, so that S+ and O
    share one recipe; T2's own 4 x 2 O adapters are not compared with S+. `model.py` is not edited. Fork 21 is closed.
22. **The form-mix line of T3a's arms (opened 2026-12-08, while building T3a's DARKTOWER block; it does not hold up the
    job).** 21b says "every arm is read beside its own form-mix line", and gives no definition for T3a's arms. The
    design panel defined the line for harness-filtered trace sets: validity's `filter_mixes.py` takes the mix of rules in
    a training set from its own rule menu (abstract strategies such as "nearest success") and runs that mix world-blind
    on the dev worlds. judge1 grafted it as "each arm's own form-mix line, computed from its stored training set", and
    its point was T3b's failed-trace arm (F+), whose mix of forms alone beats verified traces on held-out families. For
    the block's arms that recipe does not carry over. FR+'s targets name rules in FR's language ("exactly j of",
    "straight before"), not in validity's menu. S+'s targets name candidate mechanisms of trio and relay, not forms.
    FRa, solver-taught and format-only carry no rule at all. Options:
    - (a) FR+ (and FRa, which has FR+'s answers): FR3 limited to the rule forms that occur in that seed's FR+ training
      targets (`fitrule.propose(w, allowed_forms=...)`, forms up to renaming), per seed, on the block's dev worlds. This
      is the 21b table's third row ("the procedure limited to rule forms that occur in trained traces": alloy 0.346,
      dance 0.248 on T2's worlds) made per arm and seed. S+, solver-taught and format-only: the carried lines `read`
      already prints (the trained sibling's solver, tweak and counter on held-out worlds), with no new mix.
    - (b) Validity's construction as written: the menu-rule mix of each training set (which rule of the menu each
      target's answer agrees with), run world-blind. It is defined for every arm, but for answer-only arms it measures
      the answers' resemblance to menu rules, not anything the arm was shown.
    - (c) No form-mix line in T3a. The line stays where the panel needed it: T3b's F+ arm.
    Recommendation: (a). It is defined from what each arm was actually shown, it is the line 21b's own table already
    uses, and `fitrule.py` computes it without change. It is computed on CPU at read time from the stored training sets
    and dev worlds, so the block's job does not wait on this decision; `read` marks it "fork 22, not computed" until
    then. Decision: Wes.
23. **How many runs of the collective-evolution experiment (opened 2026-12-11; section 28).** The number is frozen by
    `prep`, so it must be chosen before submission; `RUNS` in `collective.cmd` sets it.
    - (a) 3 runs: about 30 h on the 3090 at batch 32. Finds the planted exchange effect 36% of the time.
    - (b) 6 runs: about 60 h at batch 32, perhaps 20-30 h at batch 96 (not measured). Finds it 87% of the time.
    Recommendation: (b) on DARKTOWER. Three runs would probably end in "not shown" even if the effect is there. Running
    three, looking, and then adding three is not offered: it raises the false-alarm rate. Decision: Wes (GPU time).

# Part V — Collective evolution (added 2026-12-11, on Wes's go: "Yes, build it")

The question: can a group of separate models, evolved as a group, become more than its best member, and is it the exchange
between them that does it? Built and tested on CPU on 2026-12-11. **No GPU time has been used and nothing is submitted.**
T3b stays parked behind this; fork 20 is still open.

## 25. Why the November population did not answer it

In November (log entry 8) mean member accuracy rose by 0.092 but the group's by only 0.022, with an interval that includes
0. Survival went by accuracy, so near copies of the strongest member won and SmolLM2 was gone by generation 3. The member
removed at generation 2 had the lowest score and the most problems that only it solved (21). Re-choosing five of the stored
25 members by what the group gains gives 0.812 on the test against 0.792 for the evolved five (+0.020, interval +0.005 to
+0.037), with no new training. That is the lever this part pulls.

## 26. The design

Five members, ten generations, one death and one birth per generation. No weights pass between members. A child trains from
its body's base weights on at most 600 solutions that code has checked. `precog/lm/collective.py` holds the exact rules.

| Arm | Who survives and breeds | Who teaches the child |
|---|---|---|
| niche | worth = exam problems only you solve | the other parent, and the dead member that solves the most problems no living member solves |
| score | worth = accuracy on what others solved (November's rule) | as in niche |
| mute | as in niche | nobody: two more sampled tries of the body parent itself |

- Same founders (both base models and three self-taught children), problems, training size and number of attempts in every
  arm. So niche minus mute is the exchange alone, and niche minus score is the survival rule alone.
- Teachers answer only what the body parent failed. A child is taught from a worked solution where one exists, not a bare
  answer. **The "checked steps" promised to Wes do nothing here and were dropped:** of November's accepted solutions, 1 of
  828 (Qwen) and 13 of 613 (SmolLM2) contain a false equation, and 12 of those 13 are a whole-number quotient in a
  remainder problem. Bare answers were the larger flaw (23% and 10% of accepted solutions).
- Each run has its own exam (1,200 problems, used for every decision), its own test (2,400, used for none) and fresh
  training pools (1,350 per generation). None shares a question with another or with Part III's splits; `final` is untouched.
- The single mind: the best member by exam gets five tries per test problem (one greedy, four sampled at the better of two
  temperatures, chosen on the exam), the same number of attempts as five members.

**Gates**, written into `prereg.json` before any answer exists. Each is one number per run. Its mean over runs gets a 95%
t interval over runs, and "shown" means the whole interval is above 0.

| Gate | Number |
|---|---|
| X exchange | niche group minus mute group |
| E evolved | final niche group minus the founders |
| C collective | final niche group minus its own best member with five tries |
| R survival rule | niche group minus score group (reported, does not decide) |

**Verdict: collective evolution is shown only if X, E and C are all shown.** There is no verdict before every planned run is
complete.

## 27. What planted learners showed before any GPU hour

`collective_sim.py` runs the real pipeline with stand-in models whose skills are fitted to November's answers. 96 planted
studies per row; the last two columns are how often the verdict would be reached with 3 and with 6 runs.

| Planted world | X | E | C | R | 3 runs | 6 runs |
|---|---|---|---|---|---|---|
| fitted to November (default) | +0.009 | +0.025 | +0.062 | +0.017 | 36% | 87% |
| nothing is learned, training only adds noise | +0.000 | +0.008 | +0.061 | +0.015 | 1% | 4% |
| both bodies fail the same problems | +0.003 | +0.020 | +0.041 | +0.000 | 7% | 20% |
| a single mind's retries vary as much as siblings do | +0.003 | +0.021 | +0.022 | +0.018 | 7% | 18% |
| teaching is weak | +0.002 | +0.015 | +0.063 | +0.017 | 4% | 9% |
| teaching is strong | +0.019 | +0.049 | +0.057 | +0.018 | 72% | 99% |

1. **C, which Wes was told is the deciding test, cannot decide anything alone.** It passes even when nothing is learned,
   because two different bodies beat one mind's retries before any evolution. The reading prints the founders' own C beside it.
2. **E alone is weak too:** with six runs it is "shown" in 74% of studies where nothing is learned, because
   selection alone keeps useful variety. X is at 4% there, so X carries the verdict.
3. **The first control was wrong and was replaced.** It was five lineages without exchange but also without selection. Where
   nothing is learned it credited the exchange with +0.006, "shown" in 30% of six-run studies. `mute` gives +0.000.
4. **Doubling the test** from 1,200 to 2,400 problems cut the noise of X from 0.0072 to 0.0053 per run for about one
   more hour per run.
5. These odds hold only if real teaching is about as strong as planted. If it is weak, six runs will usually say "not shown",
   and that is not evidence of no effect.

## 28. Cost, how to run, and odds

One run is about 33 trainings and 180,000 answers: 7.2 h on the 4090 at November's speed (batch 32), about 10 h on the 3090.
Six runs at that speed are 43 h or about 60 h, more than the 23 h / 33 h first quoted to Wes, which fit three runs. Generation
now takes 96 prompts at a time (`collective_worker.py`; `model.py` and `worker.py` untouched). By arithmetic that should
cut the time to between a third and a half. **This is not measured.** The job's first step (`bench`) measures it, prints the
hours per run and stops if the larger batch changes more than a tenth of the verdicts.

    bash tools/darktower/dispatch.sh submit precog_collective tools/darktower/jobs/collective.cmd

The job checks free VRAM, copies its code, runs the tests, the bench and a smoke run, then `prep`, `run` and `read`. It resumes
where it stopped. `python -m precog.lm.collective_read` replays every decision from the stored answers on CPU, after checking
their hashes. Tests: `tests/test_collective.py` (23, about 10 s). 23 deliberate faults in the code each turn a test red.
Simulation outputs: `../results/collective_design_2026-12-11/`.

Odds before data (judgment): R shown 65%, C shown 90%, E shown 75%, X shown 45%, the verdict 40%.

What it does not measure: open-ended growth (problems are short, synthetic and have an answer key), more than two kinds of
body, or a group without an answer key, where someone must decide whose answer to trust.
