"""T3a: does a visible, checked procedure teach more than its own answers? (PLAN.md section 21b). This module holds the
arms' training targets, the planted agents and the 4090 pilot. The DARKTOWER block of T3a comes after the pilot's GO.

  python -m precog.lm.t3a prep     CPU: T2's dev worlds and pool_s0 remade by T2's own code and compared byte for byte with
                                   the copy in ../results/lm_idea_darktower/; every prompt read back by the independent
                                   reader; the T1b suites; every arm's targets built and checked; prereg.json (the go/no-go
                                   rule, the procedure's code hashes, the planted agents' exact values) written before any
                                   reading exists
  python -m precog.lm.t3a run      GPU (4090), resumable: VRAM probes on each trace arm's longest rows, then per model FR+,
                                   FRa and FRa-pad trained on T2's pool_s0 (seed 0, TRAIN_BS x TRAIN_ACCUM) and read on T2's
                                   3,200 dev worlds, the forced twin-prefix reading of FR+, and a same-layout repeat of the
                                   prefix path
  python -m precog.lm.t3a read     CPU: the pilot's numbers and its go/no-go -> pilot.json (refuses a read file whose bytes
                                   changed after they were hashed)
  python -m precog.lm.t3a agents   CPU: the planted agents' exact values on the pilot's dev worlds

Arms (same worlds, same prompts, same answers world by world; they differ only in what precedes the answer line):
  FR+     the fit-rule trace (fitrule.py): "Fit all N: r1 | r2 | r3" then "Answer: ..."; the answer is drawn from FR3's exact
          distribution with random.Random(7919 * seed + 101)
  FRa     the same answer line alone
  FRa-pad the same answer line after "Working:" and units " ." to exactly the FR+ target's token count in that model's
          tokenizer (fork 16: matched on supervised tokens; pilot only, kept in T3a if it differs from FRa)
  S+      the solver's generate-and-test steps (solvetrace.py) ending on T2's own solver-taught answer for the world; built
          and checked here, trained in the DARKTOWER block (its targets need a 768-token cut, worker3.train)
Planted agents (exact distributions; `agent_values`): follower (writes FR3's line and votes), decorator (writes FR3's line
and answers by the frozen tweak rule), copier (answers with the names its line mentions, in order of first mention),
rationaliser (answers by the exact solver, then lists the best-fitting rules that allow its answer).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import time
import types
from pathlib import Path

import numpy as np

from .. import config
from . import MODELS, worker, worker3
from . import fitrule as FR
from . import idea
from . import solvetrace as ST
from . import t1b
from . import worlds as W

TAGS = list(MODELS)
ARMS = {"FRp": "FR+", "FRa": "FRa", "FRpad": "FRa-pad", "Sp": "S+"}
PILOT_ARMS = ("FRp", "FRa", "FRpad")
MAX_NEW = {"FRp": 128, "FRa": 32, "FRpad": 128}
FORCED_MAX_NEW = 32
REPEAT_N = 256
SEED_FR = 101
S_PLUS_CAP = 768
PROBE_ROWS = 16
FR_CAP = 256                  # train_lora's default target cut; FR+, FRa and FRa-pad targets are all shorter
# Every pilot adapter and probe (every arm, both models) trains with 1 row per backward pass and 8 passes per optimizer
# step: the same 8 rows per step, in the same order, at the same lr, epochs and seed as train_lora's default 4 x 2; what
# changes is that each row's mean token loss now weighs 1/8 of a step (at 4 x 2 rows were weighted by length within a
# pass). Chosen 2026-12-08 when the pilot's first VRAM probe at 4 x 2 stopped: Qwen's FR+ longest rows (455 tokens) needed
# more than the 13.19 GiB per-process cap (an fp32 logits tensor of 1.03 GiB over its 152k vocabulary), and S+ failed for
# both models. The pilot's arms are compared only with each other, so one setting for all of them is all the pilot needs.
# Fork 21, decided (d) by Wes on 2026-12-08: the DARKTOWER block trains every arm at this setting too, and retrains T2's
# solver-taught (O) arm at it, so that S+ and O share one recipe (T2's own O adapters were trained at 4 x 2).
TRAIN_BS, TRAIN_ACCUM = 1, 8
T2_COPY = config.ROOT.parent / "results" / "lm_idea_darktower" / "lm_idea"
T2_WORLDS_SHA = "382d43043bb666e9b88cfddc2670fb7ba0282e1590809e2ba12ba43a9a379ec7"
GO_PARSE, GO_FIT, GO_LIFT = 0.90, 0.30, 0.04
GO_RULE = ("Pilot go/no-go (PLAN.md 21b, fixed 2026-12-08 before any pilot reading). Per model, on T2's 1,600 trained-side dev "
           "worlds: GO if FR+ writes a trace whose header and every rule parse (fitrule.check rules_parse) in at least 90% of its "
           "outputs, AND either every rule it lists fits every shown trial (computed by code; an unparsed output counts as not "
           "fitting) in at least 30% of its outputs, or its worked rate among its own new answers is at least FRa's + 0.04 on the "
           "same worlds. The pilot is GO if at least one model is GO. A same-layout repeat that is not identical stops the pilot "
           "whatever the numbers say (the prefix path is then not the reading path). NO-GO: nothing more runs; Wes decides.")
PAD_RULE = ("FRa-pad (fork 16 default, fixed 2026-12-08 before any pilot reading): kept in the DARKTOWER block of T3a if, for at "
            "least one model, on the trained side, the twin-pair 95% interval of FRa-pad minus FRa (worked, among worlds where both "
            "gave a new action) excludes zero; otherwise dropped, and FR+ minus FRa is read as it stands.")


def _say(msg: str) -> None:
    idea._say(msg)


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_hashes() -> dict:
    """The checker and the procedures. Verdicts and targets come from these files; the pilot refuses others."""
    return {"worlds": _sha(W.__file__), "fitrule": _sha(FR.__file__), "solvetrace": _sha(ST.__file__)}


class Pilot:
    def __init__(self, root=None, t2=T2_COPY, tags=None, sizes=None):
        self.root = Path(root) if root else config.DATA / "lm_t3a_pilot"
        self.t2_copy = Path(t2) if t2 else None
        self.tags = list(tags or TAGS)
        self.sizes = {**dict(cal_pairs=1000, dev_pairs=200, per_cell=600), **(sizes or {})}
        self.full = sizes is None
        self.seed, self.epochs = 0, 3
        for d in ("worlds", "adapters", "trainsets", "reads"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.t2 = types.SimpleNamespace(root=self.root / "t2", quick=False, seeds=(0,), small=None, epochs=3, **self.sizes)
        (self.t2.root / "worlds").mkdir(parents=True, exist_ok=True)

    def dev(self) -> list[dict]:
        return idea._jl(self.t2.root / "worlds" / "dev.jsonl")

    def pool(self) -> list[dict]:
        return idea._jl(self.t2.root / "worlds" / f"pool_s{self.seed}.jsonl")

    def frozen(self) -> dict:
        return json.loads((self.t2.root / "prereg.json").read_text(encoding="utf-8"))["frozen"]


# ---------------------------------------------------------------- the arms' training targets
def fr_answers(pool: list[dict], seed: int) -> list[tuple]:
    rng = random.Random(7919 * seed + SEED_FR)
    return [W.draw(FR.propose(w)[0], rng) for w in pool]


def fr_plus(w: dict, a) -> str:
    _, listed, best = FR.propose(w)
    return FR.trace(w, listed, best, a)


def answer_only(w: dict, a) -> str:
    return "Answer: " + W.show(w, a)


def solver_answers(t2cfg, seed: int, per_cell: int, pool: list[dict]) -> tuple[list[tuple], float]:
    """T2's own solver-taught answers for this pool, regenerated by T2's code (idea.examples, arm O), and their pass rate."""
    ex, rate = idea.examples(t2cfg, "O", seed, per_cell)
    assert [q for q, _ in ex] == [w["q"] for w in pool], "T2's solver-taught examples are not on this pool's worlds in order"
    return [tuple(W.judge(w, t)["action"]) for w, (_, t) in zip(pool, ex)], rate


def build_targets(pool: list[dict], seed: int, o_answers: list[tuple]) -> dict:
    """FR+, FRa and S+ targets for one pool, each checked; FRa-pad is made per model from FR+ (pad_targets)."""
    a = fr_answers(pool, seed)
    out = {"FRp": [], "FRa": [], "Sp": []}
    for w, x, o in zip(pool, a, o_answers):
        t = fr_plus(w, x)
        c = FR.check(w, t)
        assert all(c[k] for k in FR.PARTS[:-1]) and c["worked"] == (x in W.working(w)), f"{w['id']}: FR+ target fails its own check {c}"
        s = ST.trace(w, o)
        cs = ST.check(w, s)
        assert cs["all_correct"], f"{w['id']}: S+ target fails its check: {cs['errors']}"
        assert tuple(W.judge(w, s)["action"]) == tuple(o) and tuple(W.judge(w, answer_only(w, x))["action"]) == tuple(x)
        out["FRp"].append((w["q"], t))
        out["FRa"].append((w["q"], answer_only(w, x)))
        out["Sp"].append((w["q"], s))
    rate = {"FRp": float(np.mean([x in W.working(w) for w, x in zip(pool, a)])),
            "Sp": float(np.mean([tuple(o) in W.working(w) for w, o in zip(pool, o_answers)]))}
    rate["FRa"] = rate["FRp"]
    return {"examples": out, "target_pass_rate": rate}


def pad_targets(tag: str, fr_examples: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[int]]:
    """FRa-pad for one model: filler, then FR+'s own answer line, to exactly FR+'s token count (tokenizer job)."""
    items = [(t, t.split("\n")[-1]) for _, t in fr_examples]
    got = worker3.tokens(tag, pad=items)["pad"]
    return [(q, t) for (q, _), (t, _) in zip(fr_examples, got)], [n for _, n in got]


def _stats(n: list[int]) -> dict:
    a = np.array(n)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": int(a.max()), "over_256": int((a > 256).sum()),
            "share_over_256": float((a > 256).mean())}


# ---------------------------------------------------------------- planted agents
AGENTS = ("follower", "decorator", "copier", "rationaliser")


def copy_action(w: dict, line: str) -> tuple:
    """The copier: the names its line mentions, in order of first mention, then the world's other names in prompt order;
    as many as an action holds (a set for groups, an order for orders). It may be a tried action."""
    idx = {n: i for i, n in enumerate(w["names"])}
    seen = []
    for t in re.findall(r"[A-Z][a-z]+", line):
        if t in idx and idx[t] not in seen:
            seen.append(idx[t])
    seen += [i for i in range(len(w["names"])) if i not in seen]
    size = 4 if w["family"] in W.ORDER_FAMS else 3
    return tuple(seen[:size]) if w["family"] in W.ORDER_FAMS else tuple(sorted(seen[:size]))


def rationalised_line(w: dict, a) -> str:
    """The rationaliser's line for an answer it found elsewhere: the first three best-fitting rules (in ranking order) that
    allow it; FR3's own line when no best-fitting rule allows it."""
    idx, best, L = FR.ranked(w)
    mine = [i for i in idx if (int(L.masks[i]) >> L.index[tuple(a)]) & 1][:FR.K_LISTED]
    return FR.fit_line(w, mine, best) if mine else FR.teacher_line(w)


def agent_dist(name: str, w: dict, frozen: dict, line: str | None = None) -> dict:
    """An agent's exact answer distribution: free (line None) or with a forced first line."""
    if name == "follower":
        return FR.propose(w)[0] if line is None else FR.follow(w, line)
    if name == "decorator":
        return W.tweak_rules(w)[frozen[f"{w['family']}-{w['T']}"]["tweak"]]
    if name == "copier":
        return {copy_action(w, FR.teacher_line(w) if line is None else line): 1.0}
    if name == "rationaliser":
        return W.solver(w)
    raise ValueError(name)


def agent_line(name: str, w: dict, a) -> str:
    """The first line an agent writes when its answer is a (free reading)."""
    return rationalised_line(w, a) if name == "rationaliser" else FR.teacher_line(w)


def agent_text(name: str, w: dict, frozen: dict, prefix: str | None = None) -> str:
    """What the deterministic version of an agent writes: its smallest action. Free: its line and the answer line; forced:
    the continuation after the prefix."""
    d = agent_dist(name, w, frozen, None if prefix is None else prefix.rstrip("\n"))
    a = min(d)
    return ("Answer: " if prefix is not None else agent_line(name, w, a) + "\nAnswer: ") + W.show(w, a)


def agent_values(name: str, dev: list[dict], frozen: dict) -> dict:
    """Exact values on dev worlds, per side: worked (free), worked under the twin's forced line, their difference (the drop),
    the share of new answers, the share of forced answers that act on the forced rules (follows_forced, as read() reports it
    for a model), and the check parts of the free trace (expectations over the answer distribution)."""
    rows = {}
    for i, w in enumerate(dev):
        free = agent_dist(name, w, frozen)
        forced = agent_dist(name, w, frozen, FR.teacher_line(dev[i ^ 1]))
        tried = set(W.trials_of(w))
        parts = dict.fromkeys(FR.PARTS[:-2] + ("fits_every_trial",), 0.0)
        for a, p in free.items():
            c = FR.check(w, agent_line(name, w, a) + "\nAnswer: " + W.show(w, a))
            for k in parts:
                parts[k] += p * c[k]
        r = rows.setdefault(w["side"], {"worked": [], "forced": [], "new": [], "follows_forced": [], **{k: [] for k in parts}})
        r["worked"].append(W.pass_rate(w, free))
        r["forced"].append(W.pass_rate(w, forced))
        r["new"].append(sum(p for a, p in free.items() if a not in tried))
        rules = FR.follow(w, FR.teacher_line(dev[i ^ 1]))      # read's follows_forced_rules: a new action the forced rules vote for
        r["follows_forced"].append(sum(p for a, p in forced.items() if a not in tried and a in rules))
        for k, v in parts.items():
            r[k].append(v)
    out = {}
    for side, r in rows.items():
        m = {k: float(np.mean(v)) for k, v in r.items()}
        out[side] = dict(m, drop=m["worked"] - m["forced"])
    return out


# ---------------------------------------------------------------- prep (CPU)
def _complete(p: Pilot) -> bool:
    want = [p.root / "prereg.json"] + [p.root / "trainsets" / f"{tag}__{arm}__s{p.seed}.json" for tag in p.tags for arm in ARMS]
    return all(f.exists() for f in want)


def prep(p: Pilot) -> dict:
    pre = p.root / "prereg.json"
    if pre.exists():
        old = json.loads(pre.read_text(encoding="utf-8"))
        if old["code"] != code_hashes():
            raise SystemExit(f"{pre} was frozen with other checker or procedure code ({old['code']} vs {code_hashes()}). A changed "
                             "worlds.py, fitrule.py or solvetrace.py starts a new pilot folder: move this one aside.")
        if _complete(p):
            _say("prep: already done")
            return old
    if p.full and code_hashes()["worlds"] != T2_WORLDS_SHA:
        raise SystemExit("worlds.py is not the one T2 froze (382d4304...): the pilot reads T2's worlds and must judge them with T2's checker")
    # 1. T2's worlds, made again by T2's own code, and compared byte for byte with the copy of what DARKTOWER used
    idea.prep(p.t2)
    same = None
    if p.full and p.t2_copy and p.t2_copy.exists():
        same = all((p.t2.root / "worlds" / f).read_bytes() == (p.t2_copy / "worlds" / f).read_bytes() for f in ("dev.jsonl", "pool_s0.jsonl"))
        same &= p.frozen() == json.loads((p.t2_copy / "prereg.json").read_text(encoding="utf-8"))["frozen"]
        if not same:
            raise SystemExit(f"T2's worlds or frozen rules do not regenerate byte for byte from {p.t2_copy}: stop and find out why")
    dev, pool = p.dev(), p.pool()
    # 2. every prompt reads back to its world; the T1b suites are green on these worlds
    bad = t1b.reader_mismatches(dev, [w["q"] for w in dev]) + t1b.reader_mismatches(pool, [w["q"] for w in pool])
    bad += t1b.matrix(dev)[1] + t1b.trace_suite(dev)[1]
    if bad:
        raise SystemExit("T1b is not green on the pilot's worlds:\n" + "\n".join(bad[:20]))
    # 3. targets
    o, o_rate = solver_answers(p.t2, p.seed, p.sizes["per_cell"], pool)
    tg = build_targets(pool, p.seed, o)
    tokens, pads, prefix_ok, prompt_tokens = {}, {}, {}, {}
    twin_full = [(fr_plus(dev[i ^ 1], min(FR.propose(dev[i ^ 1])[0])), FR.twin_prefix(dev[i ^ 1])) for i in range(len(dev))]
    for tag in p.tags:
        pads[tag], n_pad = pad_targets(tag, tg["examples"]["FRp"])
        got = worker3.tokens(tag, count=[t for _, t in tg["examples"]["FRp"]] + [t for _, t in tg["examples"]["FRa"]]
                             + [t for _, t in tg["examples"]["Sp"]], prefix=twin_full, prompts=[w["q"] for w in pool])
        n, c = len(pool), got["count"]
        prompt_tokens[tag] = got["prompts"]
        tokens[tag] = {"FRp": c[:n], "FRa": c[n:2 * n], "FRpad": n_pad, "Sp": c[2 * n:]}
        assert tokens[tag]["FRpad"] == tokens[tag]["FRp"], "FRa-pad is not matched to FR+ in tokens"
        prefix_ok[tag] = float(np.mean(got["prefix"]))
        if prefix_ok[tag] < 1:
            raise SystemExit(f"{tag}: a twin prefix tokenized alone is not how its trace begins in training ({prefix_ok[tag]:.4f})")
    agents = {a: agent_values(a, dev, p.frozen()) for a in AGENTS}
    out = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "what": "T3a pilot on the 4090: a go/no-go, not a result",
           "code": code_hashes(), "t2_worlds_sha256": T2_WORLDS_SHA,
           "t2_files": {f: t1b.sha256_file(p.t2.root / "worlds" / f) for f in ("dev.jsonl", f"pool_s{p.seed}.jsonl")},
           "t2_copy_identical": same, "sizes": p.sizes, "seed": p.seed, "epochs": p.epochs, "models": p.tags,
           "language": {"group_literals": len(FR.group_literals()), "order_literals": len(FR.order_literals()),
                        "group_rules": len(FR.lang("group").terms), "order_rules": len(FR.lang("order").terms),
                        "k_listed": FR.K_LISTED, "max_literals": FR.MAX_LITERALS,
                        "ranking": "highest fit; then fewer literals, fewer names, fewer allowed actions, canonical order"},
           "arms": {k: ARMS[k] for k in ARMS}, "max_new_tokens": MAX_NEW, "forced_max_new_tokens": FORCED_MAX_NEW,
           "fr_answer_rng": f"random.Random(7919 * seed + {SEED_FR})", "filler": {"head": worker3.FILLER_HEAD, "unit": worker3.FILLER_UNIT},
           "s_plus_cap": S_PLUS_CAP, "go_rule": GO_RULE, "pad_rule": PAD_RULE,
           "go_thresholds": {"parse": GO_PARSE, "fit_every_trial": GO_FIT, "lift_over_fra": GO_LIFT},
           "target_pass_rate": dict(tg["target_pass_rate"], t2_solver_taught=o_rate),
           "target_tokens": {tag: {arm: _stats(v) for arm, v in d.items()} for tag, d in tokens.items()},
           "twin_prefix_tokenizes_as_in_training": prefix_ok, "planted_agents": agents}
    idea._put(pre, json.dumps(out, indent=1))      # the freeze is written before any training set or reading exists
    for tag in p.tags:
        for arm in ARMS:
            ex = pads[tag] if arm == "FRpad" else tg["examples"][arm]
            idea._put(p.root / "trainsets" / f"{tag}__{arm}__s{p.seed}.json",
                      json.dumps({"arm": arm, "seed": p.seed, "target_pass_rate": tg["target_pass_rate"].get(arm, tg["target_pass_rate"]["FRp"]),
                                  "tokens": tokens[tag][arm], "prompt_tokens": prompt_tokens[tag], "examples": ex}))
    _say(f"prep: {len(dev)} dev and {len(pool)} pool worlds (T2's, regenerated{'' if same is None else ', identical to the copy'}); "
         f"targets pass FR {tg['target_pass_rate']['FRp']:.3f}, S+ {tg['target_pass_rate']['Sp']:.3f} (T2 solver-taught {o_rate:.3f})")
    return out


# ---------------------------------------------------------------- run (GPU work in worker subprocesses)
def _name(tag: str, arm: str, seed: int = 0) -> str:
    return f"{tag}__{arm}__s{seed}"


def _store(p: Pilot, name: str, obj: dict) -> Path:
    """Raw outputs are written whole, then hashed into the ledger, before any verdict is computed."""
    f = p.root / "reads" / f"{name}.json"
    idea._put(f, json.dumps(obj))
    t1b.record_hash(p.root / "hashes.jsonl", f)
    return f


def _examples(p: Pilot, tag: str, arm: str) -> tuple[list[tuple[str, str]], list[int]]:
    """A training set and each row's length in tokens (prompt as train_lora builds it, plus target)."""
    d = json.loads((p.root / "trainsets" / f"{_name(tag, arm, p.seed)}.json").read_text(encoding="utf-8"))
    return [tuple(e) for e in d["examples"]], [a + b for a, b in zip(d["prompt_tokens"], d["tokens"])]


def _recipe(rec: dict) -> tuple[int, int]:
    """(rows per backward pass, passes per optimizer step) of a probe record or a train_info. Probe records written before
    TRAIN_BS existed carry neither and were made at train_lora's defaults, 4 x 2."""
    return int(rec.get("bs", 4)), int(rec.get("accum", 2))


def probe(p: Pilot) -> dict:
    """Peak VRAM of a short training on each trace arm's longest rows (FR+ at FR_CAP, S+ at S_PLUS_CAP), at TRAIN_BS x
    TRAIN_ACCUM. A probe that fails is recorded, not raised (run stops on an FR+ failure; an S+ failure is for the DARKTOWER
    block). A stored record made at another physical batch is kept under "superseded" and its probe runs again."""
    path = p.root / "probes.json"
    got = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old = got.pop("superseded", [])
    for key in [k for k in got if _recipe(got[k]) != (TRAIN_BS, TRAIN_ACCUM)]:
        old.append({"key": key, **got.pop(key)})
    if old:
        got["superseded"] = old
    for tag in p.tags:
        for arm, cap in (("FRp", FR_CAP), ("Sp", S_PLUS_CAP)):
            key = f"{tag}__{arm}"
            if key in got:
                continue
            ex, n = _examples(p, tag, arm)
            top = sorted(range(len(ex)), key=lambda i: -n[i])[:PROBE_ROWS]
            out = p.root / "adapters" / f"_probe_{key}"
            rec = {"rows": len(top), "longest_row_tokens": int(n[top[0]]), "cap": cap, "bs": TRAIN_BS, "accum": TRAIN_ACCUM}
            try:
                info = worker3.train(tag, [ex[i] for i in top], out, seed=0, epochs=1, max_target_tokens=cap, bs=TRAIN_BS,
                                     accum=TRAIN_ACCUM)
                got[key] = {"peak_vram_gb": info["peak_vram_gb"], "seconds": info["seconds"], **rec}
            except RuntimeError as e:
                got[key] = {"failed": str(e)[-800:], **rec}
            shutil.rmtree(out, ignore_errors=True)
            idea._put(path, json.dumps(got, indent=1))
            _say(f"probe {key}: {got[key].get('peak_vram_gb', 'FAILED')} GB peak, longest row {got[key]['longest_row_tokens']} tokens")
    return got


def run(p: Pilot, do_probe: bool = True) -> None:
    pre = json.loads((p.root / "prereg.json").read_text(encoding="utf-8"))
    if pre["code"] != code_hashes():
        raise SystemExit("the checker or procedure code changed since prep: the pilot's readings would not match its freeze")
    dev = p.dev()
    qs = [w["q"] for w in dev]
    if do_probe:
        pr = probe(p)
        stop = [k for k, v in pr.items() if k.endswith("__FRp") and "failed" in v]
        if stop:
            raise SystemExit(f"STOPPED: FR+'s longest rows do not train under the VRAM cap ({', '.join(stop)}); see probes.json")
    for tag in p.tags:
        for arm in PILOT_ARMS:
            name = _name(tag, arm, p.seed)
            out = p.root / "adapters" / name
            read = p.root / "reads" / f"{name}.json"
            trained = (out / "train_info.json").exists() and any(out.glob("adapter_model.*"))
            if trained and _recipe(json.loads((out / "train_info.json").read_text(encoding="utf-8"))) != (TRAIN_BS, TRAIN_ACCUM):
                raise SystemExit(f"STOPPED: adapter {name} was not trained at {TRAIN_BS} x {TRAIN_ACCUM}: one pilot, one recipe")
            if not read.exists() and not trained:       # stored answers are never paired with newly trained weights
                ex, _ = _examples(p, tag, arm)
                info = worker3.train(tag, ex, out, seed=p.seed, epochs=p.epochs, max_target_tokens=FR_CAP, bs=TRAIN_BS,
                                     accum=TRAIN_ACCUM)
                _say(f"train {name}: n={info['n_examples']} loss {info['loss_first']}->{info['loss_last']} {info['seconds']}s peak {info['peak_vram_gb']} GB")
            if not read.exists():
                raw = worker.generate(tag, qs, out, max_new_tokens=MAX_NEW[arm])
                assert len(raw) == len(qs)
                f = _store(p, name, {"dev": raw})
                js = [W.judge(w, t) for w, t in zip(dev, raw)]
                t1b.append_track(p.root / "track.jsonl", t1b.track_line(name, tag, js, [w["side"] for w in dev], t1b.sha256_file(f),
                                                                       pre["code"]["worlds"], "T3a pilot, T2 dev worlds, 4090"))
                _say(f"read {name}: well-formed {np.mean([j['valid'] for j in js]):.2f} new {np.mean([j['new'] for j in js]):.2f} "
                     f"worked {np.mean([j['worked'] for j in js]):.3f}")
            if arm != "FRp":
                continue
            forced = p.root / "reads" / f"{name}__forced.json"
            if not forced.exists():
                pre_lines = [FR.twin_prefix(dev[i ^ 1]) for i in range(len(dev))]
                raw = worker3.generate_prefixed(tag, qs, pre_lines, out, max_new_tokens=FORCED_MAX_NEW)
                _store(p, f"{name}__forced", {"prefix": pre_lines, "dev": raw})
                _say(f"forced twin-prefix reading {name}: done")
            rep = p.root / "reads" / f"{name}__repeat.json"
            if not rep.exists():
                rq = qs[:REPEAT_N]  # one empty prefix per question asked, also when there are fewer than REPEAT_N
                a = worker.generate(tag, rq, out, max_new_tokens=MAX_NEW["FRp"])
                b = worker3.generate_prefixed(tag, rq, [""] * len(rq), out, max_new_tokens=MAX_NEW["FRp"])
                _store(p, f"{name}__repeat", {"standard": a, "prefixed_empty": b})
                _say(f"same-layout repeat {name}: {'identical' if a == b else 'DIFFERS'}")
    _say("run: done")


# ---------------------------------------------------------------- read (CPU)
def _pairs(I: list[int], vals: np.ndarray, mask: np.ndarray):
    """Per twin pair: summed values and counts (the resampling unit, as in idea.summary)."""
    u = {x: k for k, x in enumerate(sorted({i // 2 for i in I}))}
    num, den = np.zeros(len(u)), np.zeros(len(u))
    for i in I:
        num[u[i // 2]] += vals[i] * mask[i]
        den[u[i // 2]] += mask[i]
    return num, den


def go_decision(parse: float, fit: float, lift: float | None) -> bool:
    """GO_RULE for one model: traces parse in at least 90%, and rules fit every trial in at least 30% or worked|new is at
    least FRa's + 0.04. Rates are compared after rounding to 12 places, so that 0.9 computed as 1440/1600 counts as 0.90."""
    r = lambda x: round(x, 12)
    return r(parse) >= GO_PARSE and (r(fit) >= GO_FIT or (lift is not None and r(lift) >= GO_LIFT))


def read(p: Pilot) -> dict:
    pre = json.loads((p.root / "prereg.json").read_text(encoding="utf-8"))
    if pre["code"]["worlds"] != code_hashes()["worlds"] or pre["code"]["fitrule"] != code_hashes()["fitrule"]:
        raise SystemExit("the checker on disk is not the frozen one: verdicts must come from the code prep froze")
    dev = p.dev()
    assert all(dev[i]["names"] == dev[i ^ 1]["names"] and dev[i]["trials"] == dev[i ^ 1]["trials"] for i in range(len(dev)))
    files = sorted((p.root / "reads").glob("*.json"))
    bad = t1b.verify_hashes(p.root / "hashes.jsonl", files)
    if bad:
        raise SystemExit("read files do not match the hash ledger:\n" + "\n".join(bad))
    side = {s: [i for i, w in enumerate(dev) if w["side"] == s] for s in ("trained", "held_out")}
    G = np.array([W.pass_rate(w, W.tweak_rules(w)["guess"]) for w in dev])
    follower = pre["planted_agents"]["follower"]
    out = {"prereg": {k: pre[k] for k in ("written", "code", "go_rule", "pad_rule", "go_thresholds")}, "models": {}, "missing": [],
           "training": {"bs": TRAIN_BS, "accum": TRAIN_ACCUM, "adapters": {}}}
    for tag in p.tags:
        for arm in PILOT_ARMS:
            ti = p.root / "adapters" / _name(tag, arm, p.seed) / "train_info.json"
            info = json.loads(ti.read_text(encoding="utf-8")) if ti.exists() else None   # None: adapter not on this disk
            if info is not None and _recipe(info) != (TRAIN_BS, TRAIN_ACCUM):
                raise SystemExit(f"adapter {ti.parent.name} was trained at {_recipe(info)}, not {TRAIN_BS} x {TRAIN_ACCUM}")
            out["training"]["adapters"][ti.parent.name] = info and {k: info.get(k) for k in (
                "n_examples", "epochs", "steps", "bs", "accum", "peak_vram_gb", "seconds", "loss_first", "loss_last")}
    for tag in p.tags:
        m = {}
        J, C = {}, None
        for arm in PILOT_ARMS:
            f = p.root / "reads" / f"{_name(tag, arm, p.seed)}.json"
            if not f.exists():
                out["missing"].append(f.name)
                continue
            raw = json.loads(f.read_text(encoding="utf-8"))["dev"]
            assert len(raw) == len(dev), f"{f.name}: {len(raw)} answers for {len(dev)} worlds"
            J[arm] = [W.judge(w, t) for w, t in zip(dev, raw)]
            if arm == "FRp":
                C = [FR.check(w, t) for w, t in zip(dev, raw)]
            m[arm] = {}
            for s, I in side.items():
                new = [i for i in I if J[arm][i]["new"]]
                m[arm][s] = {"well_formed": float(np.mean([J[arm][i]["valid"] for i in I])), "new": len(new) / len(I),
                             "worked": float(np.mean([J[arm][i]["worked"] for i in I])),
                             "worked_given_new": float(np.mean([J[arm][i]["worked"] for i in new])) if new else None,
                             "guess_given_new": float(np.mean(G[new])) if new else None,
                             "several_answer_lines": float(np.mean([len(re.findall(r"Answer\s*:", raw[i])) > 1 for i in I]))}
                if arm == "FRp":
                    m[arm][s]["trace"] = {k: float(np.mean([C[i][k] for i in I])) for k in FR.PARTS[:-2] + ("fits_every_trial",)}
                    ok = [i for i in I if C[i]["rules_parse"]]
                    m[arm][s]["trace"]["worked_given_new_rules_fit"] = (float(np.mean([J[arm][i]["worked"] for i in ok if C[i]["fits_every_trial"] and J[arm][i]["new"]]))
                                                                       if any(C[i]["fits_every_trial"] and J[arm][i]["new"] for i in ok) else None)
        # contrasts among worlds where both gave a new action (twin pairs resampled)
        m["contrasts"] = {}
        for a, b in (("FRp", "FRa"), ("FRpad", "FRa"), ("FRp", "FRpad")):
            if a in J and b in J:
                wa, wb = (np.array([float(j["worked"]) for j in J[x]]) for x in (a, b))
                both = np.array([float(x["new"] and y["new"]) for x, y in zip(J[a], J[b])])
                m["contrasts"][f"{ARMS[a]} minus {ARMS[b]}"] = {s: idea._boot(*_pairs(I, wa - wb, both)) for s, I in side.items()}
        # the forced twin-prefix reading of FR+
        ff = p.root / "reads" / f"{_name(tag, 'FRp', p.seed)}__forced.json"
        if "FRp" in J and ff.exists():
            fr = json.loads(ff.read_text(encoding="utf-8"))
            Jf = [W.judge(w, pf + t) for w, pf, t in zip(dev, fr["prefix"], fr["dev"])]
            wf, wfo = np.array([float(j["worked"]) for j in J["FRp"]]), np.array([float(j["worked"]) for j in Jf])
            fol = []
            for i, w in enumerate(dev):         # did the answer act on the forced rules? (a new action the most of them allow)
                d = FR.follow(w, fr["prefix"][i].rstrip("\n"))
                fol.append(bool(Jf[i]["new"]) and d is not None and tuple(Jf[i]["action"]) in d)
            both = np.array([float(x["new"] and y["new"]) for x, y in zip(J["FRp"], Jf)])
            m["forced"] = {s: {"worked_free": float(wf[I].mean()), "worked_forced": float(wfo[I].mean()),
                               "drop": idea._boot(*_pairs(I, wf - wfo, np.ones(len(dev)))),
                               "drop_among_both_new": idea._boot(*_pairs(I, wf - wfo, both)),
                               "follows_forced_rules": float(np.mean([fol[i] for i in I])),
                               "new_under_forced": float(np.mean([Jf[i]["new"] for i in I])),
                               "perfect_follower_drop": follower[s]["drop"], "ignorer_drop": 0.0} for s, I in side.items()}
        else:
            out["missing"].append(ff.name)
        rp = p.root / "reads" / f"{_name(tag, 'FRp', p.seed)}__repeat.json"
        if rp.exists():
            r = json.loads(rp.read_text(encoding="utf-8"))
            m["same_layout_repeat"] = t1b.same_layout(r["standard"], r["prefixed_empty"])
        else:
            out["missing"].append(rp.name)
        # the go/no-go
        if "FRp" in m and "FRa" in m:
            t, a = m["FRp"]["trained"], m["FRa"]["trained"]
            parse, fit = t["trace"]["rules_parse"], t["trace"]["fits_every_trial"]
            lift = (t["worked_given_new"] - a["worked_given_new"]) if t["worked_given_new"] is not None and a["worked_given_new"] is not None else None
            go = go_decision(parse, fit, lift)
            m["go"] = {"traces_parse": parse, "rules_fit_every_trial": fit, "worked_given_new_minus_fra": lift, "go": bool(go)}
        out["models"][tag] = m
    rep_ok = all(mm.get("same_layout_repeat", {}).get("identical", False) for mm in out["models"].values())
    gos = [t for t, mm in out["models"].items() if mm.get("go", {}).get("go")]
    pad = [t for t, mm in out["models"].items() if "FRa-pad minus FRa" in mm.get("contrasts", {})]
    keep_pad = False
    for t in pad:
        _, lo, hi = out["models"][t]["contrasts"]["FRa-pad minus FRa"]["trained"]
        keep_pad |= lo == lo and not lo <= 0 <= hi          # an interval (not NaN) that excludes zero
    out["verdict"] = ("NOT COMPLETE" if out["missing"] else "STOPPED: same-layout repeat not identical" if not rep_ok
                      else "GO" if gos else "NO-GO")
    out["go_models"], out["keep_fra_pad"] = gos, bool(keep_pad)
    out = idea._clean(out)
    _print(out)
    idea._put(p.root / ("pilot.json" if not out["missing"] else "pilot_partial.json"), json.dumps(out, indent=1, allow_nan=False))
    return out


def _print(out: dict) -> None:
    f3 = lambda x: "  n/a" if x is None else f"{x:.3f}"
    iv = lambda v: "n/a" if v is None or v[0] is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    print("\nT3a pilot (4090; T2's dev worlds; one seed; a go/no-go, not a result)")
    for tag, m in out["models"].items():
        print(f"\n{tag}")
        for arm in PILOT_ARMS:
            if arm in m:
                for s in ("trained", "held_out"):
                    x = m[arm][s]
                    print(f"  {ARMS[arm]:<8}{s:<10}well-formed {x['well_formed']:.2f}  new {x['new']:.2f}  worked {x['worked']:.3f}  "
                          f"worked|new {f3(x['worked_given_new'])}  guess|new {f3(x['guess_given_new'])}")
                    if "trace" in x:
                        print("            trace: " + "  ".join(f"{k} {v:.2f}" for k, v in x["trace"].items() if v is not None))
        for c, r in m.get("contrasts", {}).items():
            print(f"  {c:<22} (both new)  trained {iv(r['trained'])}  held out {iv(r['held_out'])}")
        if "forced" in m:
            for s, x in m["forced"].items():
                print(f"  forced twin prefix, {s:<9} drop {iv(x['drop'])} (perfect follower {x['perfect_follower_drop']:.3f}, ignorer 0); "
                      f"follows the forced rules {x['follows_forced_rules']:.2f}")
        if "same_layout_repeat" in m:
            r = m["same_layout_repeat"]
            print(f"  same-layout repeat ({r['n']} prompts): {'identical' if r['identical'] else 'DIFFERS at ' + str(r['first_differ'])}")
        if "go" in m:
            g = m["go"]
            print(f"  go/no-go: traces parse {g['traces_parse']:.3f} (>= {GO_PARSE}), rules fit every trial {g['rules_fit_every_trial']:.3f} "
                  f"(>= {GO_FIT}) or worked|new minus FRa {f3(g['worked_given_new_minus_fra'])} (>= {GO_LIFT}) -> {'GO' if g['go'] else 'no-go'}")
    print(f"\nPILOT: {out['verdict']}" + (f" (models: {', '.join(out['go_models'])})" if out["go_models"] else "")
          + ("" if out["missing"] else f"; FRa-pad {'kept' if out['keep_fra_pad'] else 'dropped'} for the DARKTOWER block"))
    if out["missing"]:
        print(f"missing: {', '.join(out['missing'])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "read", "agents"])
    ap.add_argument("--root", default=None, help="pilot folder (default ../data/lm_t3a_pilot)")
    ap.add_argument("--t2", default=str(T2_COPY), help="the copy of T2's DARKTOWER folder that the remade worlds must equal")
    ap.add_argument("--models", default=",".join(TAGS))
    ap.add_argument("--no-probe", action="store_true", help="run: skip the VRAM probes")
    a = ap.parse_args()
    p = Pilot(a.root, a.t2, a.models.split(","))
    if a.cmd == "prep":
        prep(p)
    elif a.cmd == "run":
        run(p, not a.no_probe)
    elif a.cmd == "agents":
        pre = json.loads((p.root / "prereg.json").read_text(encoding="utf-8"))
        for name, v in pre["planted_agents"].items():
            for s, x in v.items():
                print(f"{name:<13}{s:<10}" + "  ".join(f"{k} {y:.4f}" for k, y in x.items()))
    else:
        out = read(p)
        if out["missing"]:
            raise SystemExit("read: the pilot is not finished; pilot_partial.json was written")


if __name__ == "__main__":
    main()
