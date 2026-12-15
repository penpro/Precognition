"""Form controls for the inspiration lever: proposers with no model that write lines of the form mask repair gave held
Qwen's lines (PLAN.md section 21c "Form controls", fork 19 option f).

Pilot 3's held Qwen beat the better dice by +0.0191 on seeds 0-2, but the grammar mask decided 79% of its answers. Its
lines are mostly recombinations of the six strategies its prompt showed: about 80% have four terms and about 70% of
their features come from the shown strategies. Two constructions with no model copy that form, calibrated on
structure only (no form line was scored before the reading rule was fixed):
  shape   copy a shown strategy by its fit rank (and re-weight some of its terms), or write 1-4 terms, most of them
          taken from the shown strategies and anchored on one of them      (design 1, analysis/proto_shape.py)
  mix     one whole shown strategy, or a recombination of two of the six shown strategies, the best one favoured,
          with Qwen's term counts and weights          (design 3, analysis/voi/calibrate_mix4.py; refit on structure
          after it failed G3 at three parents: results/form_controls_2026-12-07/refit_mix.py)
Both work from the parents the model's prompt would show: Random(f"{seed}-{rnd}") is consumed exactly as
inspire._prompts_model consumes it (nudge draws included), so in round 1 they see held Qwen's parents. Their own choices
come from Random(f"{seed}-{rnd}-form"). Everything else is inspire's: the first population, archive, world sets, budget
and finish(). inspire.py is not edited, so no stored folder changes its fingerprint; this module has its own
(form_sha256 in levers.json), and a folder refuses other form code.

  python -m precog.lm.inspire_form gates                 G1 loop, G2 parents, G3 form on Qwen's stored contexts (CPU)
  python -m precog.lm.inspire_form run --seeds 0-399     the dice population first, checked seed by seed against the
                                                         scratch population; then the constructions that passed their
                                                         gates (CPU, resumable). No form score is printed before `read`.
  python -m precog.lm.inspire_form read                  the Stage 1 reading, by the rule fixed in PLAN.md 21c
Data: ../data/lm_form/ (dice population in dice/, gate records in gates/).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

from .. import config
from . import inspire as I
from .grammar import Grammar

FORMS = ("shape", "mix")

# ---------------------------------------------------------------- the two constructions, frozen (structure only)
# design 1: proto_shape_knobs.json (measured from held Qwen's 3,000 proposals; copy and anchor chosen on structure)
SHAPE = {"copy": 0.15, "exact": 0.4632352941176471,
         "rank": [0.28308823529411764, 0.15257352941176472, 0.10661764705882353, 0.09375, 0.13419117647058823,
                  0.22977941176470587],
         "k": {1: 0.2328767123287671, 2: 0.3184931506849315, 3: 0.25, 4: 0.19863013698630136},
         "nterm": [0.02768729641693811, 0.050488599348534204, 0.14291530944625408, 0.7789087947882736],
         "p_shown": 0.6472674869748365, "keep_w": 0.41068676143175203, "anchor": 0.7}
# design 3: calibrate_mix4.json's target distributions measured from held Qwen; its best grid point (copy 0.25, npar 3)
# failed G3 (three or more features from every shown strategy +0.047), so copy and npar were refit on structure only,
# before any form score existed (refit_mix.py: 144 points on its own random stream, the smallest largest gap 0.020)
MIX = {"A": 0.68, "copy": 0.3, "p0": 0.12, "c0": 0.9, "beta0": 1.3, "npar": 2, "beta": 1.0,
       "k": {1: 0.025, 2: 0.043, 3: 0.13, 4: 0.802},
       "new_neg": 0.12,
       "new_abs": {1: 0.188, 2: 0.184, 3: 0.17, 4: 0.129, 5: 0.12, 6: 0.064, 7: 0.054, 8: 0.056, 9: 0.036},
       "re_sign": 0.868,
       "re_abs": {1: 0.105, 2: 0.171, 3: 0.172, 4: 0.161, 5: 0.122, 6: 0.1, 7: 0.075, 8: 0.049, 9: 0.043}}


def _by_prompt(shown: list[dict]) -> list[dict]:
    """The parents in the order the model's prompt lists them: worst first (inspire.prompt sorts (fit, text))."""
    return sorted(shown, key=lambda r: (r["fit"], r["text"]))


def shape_child(shown: list[dict], rng: random.Random, K: dict = SHAPE, terms: int = 4) -> dict:
    """shown: the six parents as inspire._parents gives them. Ranks are by fit, best first (the prompt's order reversed)."""
    shown = _by_prompt(shown)
    rk = shown[::-1]
    sts = [dict(sorted(r["st"].items())) for r in shown]
    rks = sts[::-1]
    if rng.random() < K["copy"]:
        j = rng.choices(range(len(rk)), weights=K["rank"][:len(rk)])[0]
        st = dict(rks[j])
        if rng.random() >= K["exact"]:
            ks = sorted(K["k"])
            k = min(len(st), rng.choices(ks, weights=[K["k"][x] for x in ks])[0])
            for i in rng.sample(sorted(st), k):
                st[i] = rng.choice([w for w in I.BLIND_WEIGHTS if w != st[i]])
        return st
    n = rng.choices(range(1, terms + 1), weights=K["nterm"][:terms])[0]
    pool = [(i, w) for s in sts for i, w in s.items()]
    union = {i for s in sts for i in s}
    anchor = list(rks[rng.choices(range(len(rk)), weights=K["rank"][:len(rk)])[0]].items())
    st = {}
    while len(st) < n:
        cand = [(i, w) for i, w in pool if i not in st]
        acand = [(i, w) for i, w in anchor if i not in st]
        if cand and rng.random() < K["p_shown"]:
            if acand and rng.random() < K["anchor"]:
                cand = acand
            i, w = rng.choice(cand)
            if rng.random() >= K["keep_w"]:
                w = rng.choice([x for x in I.BLIND_WEIGHTS if x != w])
        else:
            fresh = [i for i in range(len(I.TERMS)) if i not in union and i not in st] or \
                    [i for i in range(len(I.TERMS)) if i not in st]
            i, w = rng.choice(fresh), rng.choice(I.BLIND_WEIGHTS)
        st[i] = w
    return st


def _draw(dist: dict, rng: random.Random) -> int:
    keys = list(dist)
    return rng.choices(keys, [dist[k] for k in keys])[0]


def _mix_base(parents: list[dict], rng: random.Random, beta: float, beta0: float, M: dict, terms: int) -> dict:
    """parents: {term: weight} dicts, the first one the best (when it is among them). One whole parent (chance p0), or k
    terms drawn from the pooled terms of all of them (the first one's weighted beta) or new features."""
    sgn = lambda w: 1 if w > 0 else -1
    if rng.random() < M["p0"]:
        j = rng.choices(range(len(parents)), [beta0 if j == 0 else 1.0 for j in range(len(parents))])[0]
        out = {}
        for i, w in parents[j].items():
            if rng.random() < M["c0"]:
                out[i] = w
            else:
                sign = sgn(w) if rng.random() < M["re_sign"] else -sgn(w)
                out[i] = sign * _draw(M["re_abs"], rng)
        return out
    k = min(_draw(M["k"], rng), terms)
    pool = [(i, w, j == 0) for j, p in enumerate(parents) for i, w in p.items()]
    union = {i for i, _, _ in pool}
    child = {}
    for _ in range(k):
        cands = [(i, w, b) for i, w, b in pool if i not in child]
        if cands and rng.random() < M["A"]:
            i, w, _ = rng.choices(cands, [beta if b else 1.0 for _, _, b in cands])[0]
            if rng.random() >= M["copy"]:                    # the copied feature is re-weighted
                sign = sgn(w) if rng.random() < M["re_sign"] else -sgn(w)
                w = sign * _draw(M["re_abs"], rng)
            child[i] = w
            continue
        fresh = [j for j in range(len(I.TERMS)) if j not in union and j not in child]
        i = rng.choice(fresh)
        child[i] = (-1 if rng.random() < M["new_neg"] else 1) * _draw(M["new_abs"], rng)
    return {i: w for i, w in child.items() if w}


def mix_child(shown: list[dict], rng: random.Random, M: dict = MIX, terms: int = 4) -> dict:
    """shown: the six parents as inspire._parents gives them (the best first). npar of them (two, MIX["npar"]) are drawn,
    the best weighted beta0 (weighted sampling without replacement), and recombined; the others keep the prompt's order."""
    best, rest = shown[0], _by_prompt(shown[1:])
    parents = [dict(sorted(r["st"].items())) for r in [best] + rest]
    npar, beta0 = M["npar"], M["beta0"]
    if npar < len(parents):
        keys = sorted(range(len(parents)), key=lambda j: -rng.random() ** (1.0 / (beta0 if j == 0 else 1.0)))
        pick = sorted(keys[:npar])
        sub = [parents[j] for j in pick]
        if 0 not in pick:
            return _mix_base(sub, rng, 1.0, 1.0, M, terms)
        return _mix_base(sub, rng, M["beta"], beta0, M, terms)
    return _mix_base(parents, rng, M["beta"], beta0, M, terms)


CHILD = {"shape": shape_child, "mix": mix_child}
GRAMMAR = Grammar(I.grammar_spec(4))


def in_language(st: dict, terms: int = 4) -> bool:
    """Read back by the parser unchanged, and accepted by the grammar the held models were held to."""
    s = GRAMMAR.run(GRAMMAR.start, I.fmt(st))
    return I.parse(I.fmt(st), terms)[0] == st and s is not None and GRAMMAR.accepting(s)


# ---------------------------------------------------------------- the search, as inspire's
class FormCfg:
    """The levers of a form-control run. The model's: wild is the share of nudged prompts in the parent stream (the form
    controls draw the nudges and do not use them); the rest as inspire.Cfg."""

    def __init__(self, form: str, seed: int = 0, budget: int = 1000, batch: int = 100, wild: float = 0.2, archive: int = 24,
                 terms: int = 4, pairs: int = 125, first: int = 20, quick: bool = False):
        if form not in FORMS:
            raise ValueError(f"unknown form control {form}")
        if not (0 <= wild <= 1 and budget > 0 and batch > 0 and 1 <= terms <= 4):
            raise ValueError("levers out of range: 0 <= wild <= 1, budget and batch > 0, 1 <= terms <= 4")
        self.proposer, self.form, self.seed, self.budget, self.batch, self.wild = form, form, seed, budget, batch, wild
        self.archive, self.terms, self.pairs, self.first, self.quick = archive, terms, pairs, first, quick
        self.grammar, self.match = False, ""
        if quick:
            self.budget, self.batch, self.pairs, self.first = min(budget, 60), min(batch, 20), min(pairs, 6), min(first, 8)
        self.root = config.DATA / ("lm_form_quick" if quick else "lm_form")
        self.dir = self.root / f"{form}_s{seed}_b{self.budget}_w{wild:g}"

    def levers(self) -> dict:
        out = {k: getattr(self, k) for k in ("proposer", "budget", "batch", "wild", "archive", "terms", "seed", "pairs", "first")}
        return dict(out, form_sha256=FORM_SHA)


def stream(cfg, archive: dict, rng: random.Random, n: int) -> list[tuple[list[dict], str | None]]:
    """The parents (and the nudge) of n model prompts, drawn exactly as inspire._prompts_model draws them."""
    top = I._top(archive, cfg.archive)
    out = []
    for _ in range(n):
        shown = I._parents(top, rng)
        nudge = None
        if rng.random() < cfg.wild:
            nudge = rng.choice(I.NUDGES).format(stat=rng.choice(I.STATS), term=I.term_text(rng.randrange(len(I.TERMS))))
        out.append((shown, nudge))
    return out


def first_population(cfg) -> list[dict]:
    """Round 0, as inspire.search draws it: the same for every proposer, chosen by the seed alone."""
    rng = random.Random(cfg.seed)
    return [I.random_strategy(rng, cfg.terms) for _ in range(cfg.first)]


def search(cfg, operator=None) -> dict:
    """Run (or resume) one search, the same loop as inspire.search. operator(cfg, archive, rng, n) -> strategies replaces
    the form construction (the loop guard G1 runs blind's through it); a form run also records each proposal's parents."""
    cfg.dir.mkdir(parents=True, exist_ok=True)
    conf = cfg.dir / "levers.json"
    want = dict(cfg.levers(), code_sha256=I.CODE_SHA)
    if conf.exists():
        got = json.loads(conf.read_text(encoding="utf-8"))
        if got != want:
            raise AssertionError(f"{cfg.dir} was started with other levers or other code; a change starts a new folder")
    else:
        I._put(conf, json.dumps(want, indent=1))
    rounds = math.ceil(cfg.budget / cfg.batch)
    sizes = [cfg.batch] * (rounds - 1) + [cfg.budget - cfg.batch * (rounds - 1)]
    ws = I.WorldSet(I.make_set("search", cfg.pairs))
    log = cfg.dir / "proposals.jsonl"
    rows = []
    if log.exists():
        for x in log.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(x))
            except ValueError:                   # a line cut by a kill: its round is not complete
                break
        want_rows = lambda k: cfg.first if k == 0 else sizes[k - 1]
        while rows and sum(r["round"] == rows[-1]["round"] for r in rows) != want_rows(rows[-1]["round"]):
            last = rows[-1]["round"]
            rows = [r for r in rows if r["round"] != last]
        I._put(log, "".join(json.dumps(r) + "\n" for r in rows))
    archive = {}
    for r in rows:
        if r["text"] is not None and r["text"] not in archive:
            archive[r["text"]] = {"text": r["text"], "st": {int(k): v for k, v in r["st"].items()}, "fit": r["fit"], "round": r["round"]}
    done = max([r["round"] for r in rows], default=-1)

    def add(rnd: int, items: list[tuple[dict, list | None]]) -> None:
        fresh = [st for st, _ in items if I.fmt(st) not in archive]
        fits = dict(zip([I.fmt(st) for st in fresh], ws.score(fresh))) if fresh else {}
        out = []
        for st, parents in items:
            text = I.fmt(st)
            seen = text in archive
            fit = archive[text]["fit"] if seen else fits.get(text)
            row = {"round": rnd, "text": text, "st": {str(k): v for k, v in st.items()}, "reason": "ok", "repeat": seen,
                   "fit": float(fit)}
            if parents is not None:
                row["parents"] = parents
            if not seen:
                archive[text] = {"text": text, "st": st, "fit": float(fit), "round": rnd}
            out.append(row)
        with log.open("a", encoding="utf-8") as fh:
            for row in out:
                fh.write(json.dumps(row) + "\n")

    if done < 0:
        add(0, [(st, None) for st in first_population(cfg)])
        done = 0
    for rnd in range(done + 1, rounds + 1):
        rng = random.Random(f"{cfg.seed}-{rnd}")
        if operator is not None:
            items = [(st, None) for st in operator(cfg, archive, rng, sizes[rnd - 1])]
        else:
            frng = random.Random(f"{cfg.seed}-{rnd}-form")
            items = []
            for shown, _ in stream(cfg, archive, rng, sizes[rnd - 1]):
                st = CHILD[cfg.form](shown, frng, terms=cfg.terms)
                if not in_language(st, cfg.terms):
                    raise AssertionError(f"{cfg.form} wrote a line outside the language: {st}")
                items.append((st, [r["text"] for r in shown]))
        add(rnd, items)
    return I.finish(cfg, archive)


def _form_sha() -> str:
    """This file above here (the constructions, the parent stream and the loop) and inspire's own fingerprint."""
    me = Path(__file__).read_bytes().replace(b"\r\n", b"\n").split(b"\ndef _form_sha(")[0]
    return hashlib.sha256(I.CODE_SHA.encode() + b"\0" + me).hexdigest()


FORM_SHA = _form_sha()


def _reading_sha() -> str:
    """This file from `def _form_sha(` on: the gates, the reading and the rule's constants. Recorded with the gates and the
    reading, not a fingerprint: wording below may change after the runs, and PLAN.md 21c fixes the constants."""
    me = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(me[me.index(b"\ndef _form_sha("):]).hexdigest()


# ---------------------------------------------------------------- the rule's constants (PLAN.md 21c, fixed 2026-12-07)
M3 = 0.8599            # held Qwen, mean check over seeds 0-2 (pilot 3)
BAR_SCRATCH = 0.8462   # the 400-seed better-dice bar from the scratch population (pilot 3 read), to be reproduced
TOL = 0.04             # G3: every form measure within this of Qwen's, on Qwen's stored contexts
DRIFT = 0.05           # G4: own runs; beyond it the sentences say "a recombiner without a model"
G_MIN = 0.012          # below it the form leaves too little for 32 seeds to show
SPLIT = 0.006          # E_F1 and E_F2 further apart: "the form control depends on its construction"
SEEDS = range(400)
QWEN = [f"qwen_s{s}_b1000_t0.7_w0.2_g" for s in range(3)]
MEASURES = ("t1", "t2", "t3", "t4", "from_shown", "same_feat", "exact", "same_best", "dist3", "repeat", "weight_kept")
# The scratch dice population of the pilot 3 read (dice_population.py: inspire.search itself, the same code), which the
# dice population here must reproduce seed by seed. Its per-seed rows are kept in results/, not in the scratch folder.
SCRATCH = config.ROOT.parent / "results" / "inspire_pilot3_2026-12-05" / "read_2026-12-07" / "analysis" / "voi"
SCRATCH_FILES = ("dice_0-100.json", "dice_100-200.json", "dice_200-300.json", "dice_300-400.json")


def _rule() -> dict:
    return {"M3": M3, "BAR_SCRATCH": BAR_SCRATCH, "TOL": TOL, "DRIFT": DRIFT, "G_MIN": G_MIN, "SPLIT": SPLIT,
            "seeds": [SEEDS.start, SEEDS.stop]}


def measures(items: list[tuple[dict, list[dict], set]]) -> dict:
    """The form of lines, each with its six shown parents (best first) and the archive's texts before its round.
    Shares of lines unless said: 1-4 terms; from_shown and weight_kept are shares of features."""
    n = len(items)
    c = dict.fromkeys(MEASURES, 0)
    feats = shown_feats = 0
    for st, shown, before in items:
        fs = set(st)
        sets = [set(p["st"]) for p in shown]
        union = set().union(*sets)
        c[f"t{len(st)}"] += 1
        c["same_feat"] += any(fs == s for s in sets)
        c["exact"] += any(st == {int(k): v for k, v in p["st"].items()} for p in shown)
        c["same_best"] += fs == sets[0]
        c["dist3"] += min(len(fs ^ s) for s in sets) >= 3
        c["repeat"] += I.fmt(st) in before
        for i, w in st.items():
            feats += 1
            if i in union:
                shown_feats += 1
                c["weight_kept"] += any(p["st"].get(i) == w for p in shown)
    out = {k: c[k] / n for k in MEASURES if k not in ("from_shown", "weight_kept")}
    out["from_shown"] = shown_feats / feats
    out["weight_kept"] = c["weight_kept"] / max(1, shown_feats)
    return {k: out[k] for k in MEASURES}


def compare(ref: dict, m: dict, tol: float) -> dict:
    """m against Qwen's measures: every gap, the largest, whether all are within tol, and which are not."""
    gap = {k: m[k] - ref[k] for k in MEASURES}
    off = [k for k, v in gap.items() if abs(v) > tol]
    return {"measures": m, "gap": gap, "largest": max(abs(v) for v in gap.values()), "passed": not off, "off": off}


def _rows(d: Path) -> list[dict]:
    return [json.loads(x) for x in (d / "proposals.jsonl").read_text(encoding="utf-8").splitlines()]


def _archive_before(rows: list[dict], rnd: int) -> dict:
    archive = {}
    for r in rows:
        if r["round"] < rnd and r["text"] is not None and r["text"] not in archive:
            archive[r["text"]] = {"text": r["text"], "st": {int(k): v for k, v in r["st"].items()}, "fit": r["fit"], "round": r["round"]}
    return archive


def qwen_contexts(root: Path) -> list[tuple[dict, list[dict], set]]:
    """Held Qwen's 3,000 proposals of pilot 3, each with the parents its prompt showed (drawn again from the stream and the
    archive rebuilt from the earlier rows; every prompt must come out byte for byte as stored) and the archive before its
    round."""
    out = []
    for name in QWEN:
        d = root / name
        lev = json.loads((d / "levers.json").read_text(encoding="utf-8"))
        rows = _rows(d)
        for rnd in range(1, 11):
            raw = json.loads((d / f"raw_r{rnd:03d}.json").read_text(encoding="utf-8"))
            archive = _archive_before(rows, rnd)
            got = stream(argparse.Namespace(archive=lev["archive"], wild=lev["wild"]), archive,
                         random.Random(f"{lev['seed']}-{rnd}"), len(raw["prompts"]))
            mine = [I.prompt([(r["fit"], r["text"]) for r in shown], lev["terms"], nudge) for shown, nudge in got]
            if mine != raw["prompts"]:
                raise AssertionError(f"{name} round {rnd}: the stream does not give the stored prompts")
            props = [r for r in rows if r["round"] == rnd]
            before = set(archive)                       # one set per round, shared by its lines (read only)
            out += [({int(k): v for k, v in r["st"].items()}, shown, before) for r, (shown, _) in zip(props, got)]
    return out


def own_contexts(d: Path) -> list[tuple[dict, list[dict], set]]:
    """A form run's own proposals with the parents it recorded and the archive before each round."""
    rows = _rows(d)
    out = []
    for rnd in sorted({r["round"] for r in rows if r["round"] > 0}):
        archive = _archive_before(rows, rnd)
        before = set(archive)                           # one set per round, shared by its lines (read only)
        for r in rows:
            if r["round"] == rnd:
                out.append(({int(k): v for k, v in r["st"].items()}, [archive[t] for t in r["parents"]], before))
    return out


def _fast() -> None:
    """Build each world set once per process (as the dice-population script of the pilot 3 read did). Outputs are
    unchanged: G1 and the dice check compare them byte for byte with runs made without this."""
    sets, wss = {}, {}
    make, WS = I.make_set, I.WorldSet

    def make_set(name, pairs):
        return sets.setdefault((name, pairs), make(name, pairs))

    def world_set(worlds):
        if id(worlds) not in wss:
            wss[id(worlds)] = WS(worlds)
        return wss[id(worlds)]

    I.make_set, I.WorldSet, I._say = make_set, world_set, (lambda msg: None)


def _same(a: Path, b: Path, files=("levers.json", "proposals.jsonl", "final.json")) -> bool:
    return all((a / f).read_bytes() == (b / f).read_bytes() for f in files)


def _dice_operator(cfg, archive, rng, n):
    return I._children_dice(cfg, archive, rng, n)


def _form_folders(root: Path) -> list[Path]:
    return sorted(d for f in FORMS for d in root.glob(f"{f}_s*") if (d / "levers.json").exists())


def gates(stored: Path | None = None) -> dict:
    """G1 (the loop), G2 (round-1 parents) and G3 (form on Qwen's stored contexts); written once to
    gates/gates_<form sha>.json. Refuses while form runs of other form code exist: PLAN.md 21c lets a construction be refit
    only until the first form score exists."""
    stored = stored or config.DATA / "lm_inspire"
    root = config.DATA / "lm_form"
    other = [d for d in _form_folders(root)
             if json.loads((d / "levers.json").read_text(encoding="utf-8")).get("form_sha256") != FORM_SHA]
    if other:
        raise SystemExit(f"{len(other)} form runs (first: {other[0]}) were made by other form code. A construction may be refit "
                         "only until the first form score exists, never after (PLAN.md 21c); the gates are not run over them.")
    out = {"form_sha256": FORM_SHA, "code_sha256": I.CODE_SHA, "reading_sha256": _reading_sha(), "TOL": TOL}
    # G1: blind's operator through this loop gives inspire.search's files, byte for byte, on a full seed
    cfg = I.Cfg("blind", budget=1000, batch=100, wild=0.2, seed=0)
    ref = cfg.dir if (cfg.dir / "final.json").exists() else None
    if ref is None:
        raise SystemExit(f"{cfg.dir} (made by inspire.search) is needed for G1")
    cfg.dir = root / "gates" / f"g1_{FORM_SHA[:8]}" / ref.name
    if not (cfg.dir / "final.json").exists():
        search(cfg, operator=_dice_operator)
    out["G1"] = _same(cfg.dir, ref)
    # G2: in round 1 the parent stream's parents and nudges make exactly the prompts held Qwen was shown. The stream reads
    # only the archive and wild levers, which every construction shares, so it is checked once here; each run's own
    # recorded round-1 parents are checked after its search (run) and again by read().
    g2 = 0
    for s in range(3):
        f = FormCfg(FORMS[0], seed=s)
        archive = {}
        for st in first_population(f):
            archive.setdefault(I.fmt(st), {"text": I.fmt(st), "st": st, "fit": None, "round": 0})
        for r in _rows(stored / QWEN[s]):
            if r["round"] == 0:
                archive[r["text"]]["fit"] = r["fit"]          # a KeyError here: Qwen's first population is not this one
        got = stream(f, archive, random.Random(f"{s}-1"), 100)
        mine = [I.prompt([(r["fit"], r["text"]) for r in shown], f.terms, nudge) for shown, nudge in got]
        raw = json.loads((stored / QWEN[s] / "raw_r001.json").read_text(encoding="utf-8"))["prompts"]
        g2 += sum(a == b for a, b in zip(mine, raw)) if len(mine) == len(raw) else 0
    out["G2"] = {"same": g2, "of": 300, "passed": g2 == 300}
    # G3: three lines per context from each construction, against Qwen's own lines, on Qwen's 3,000 contexts
    ctx = qwen_contexts(stored)
    out["qwen"] = measures(ctx)
    out["G3"] = {}
    for form in FORMS:
        rng = random.Random(f"g3-{form}")
        items = []
        for _, shown, before in ctx:
            for _ in range(3):
                st = CHILD[form](shown, rng)
                if not in_language(st):
                    raise AssertionError(f"{form} wrote {st}, outside the language")
                items.append((st, shown, before))
        out["G3"][form] = compare(out["qwen"], measures(items), TOL)
    out["passed"] = {form: out["G1"] and out["G2"]["passed"] and out["G3"][form]["passed"] for form in FORMS}
    d = root / "gates"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"gates_{FORM_SHA[:8]}.json"
    if path.exists():                                       # written once: a rerun must find the same results
        old = json.loads(path.read_text(encoding="utf-8"))
        keys = ("G1", "G2", "qwen", "G3", "passed", "TOL")
        if {k: old.get(k) for k in keys} != json.loads(json.dumps({k: out[k] for k in keys})):
            raise SystemExit(f"{path} exists with other results; the gates are run once per form code (PLAN.md 21c)")
        return old
    I._put(path, json.dumps(out, indent=1))
    return out


def _gates_record() -> dict:
    """The gates record of this form code, which every later step needs: G1 passed and at least one construction passed."""
    p = config.DATA / "lm_form" / "gates" / f"gates_{FORM_SHA[:8]}.json"
    if not p.exists():
        raise SystemExit(f"{p} is missing: run `gates` first; nothing is read")
    g = json.loads(p.read_text(encoding="utf-8"))
    if (g.get("form_sha256"), g.get("code_sha256"), g.get("TOL")) != (FORM_SHA, I.CODE_SHA, TOL):
        raise SystemExit(f"{p} was written by other code or at another tolerance: nothing is read")
    if not g["G1"]:
        raise SystemExit("G1 failed: nothing is read")
    if not any(g["passed"].values()):
        raise SystemExit("no construction passed G2 and G3: nothing is read; the fork goes back to Wes")
    return g


# ---------------------------------------------------------------- the population and the reading
def _dice_cfg(proposer: str, seed: int, quick: bool = False):
    cfg = I.Cfg(proposer, budget=1000, batch=100, wild=0.2, seed=seed, quick=quick)
    cfg.dir = config.DATA / ("lm_form_quick" if quick else "lm_form") / "dice" / cfg.dir.name
    return cfg


def _cfg(kind: str, seed: int, quick: bool = False):
    return _dice_cfg(kind, seed, quick) if kind in I.DICE else FormCfg(kind, seed=seed, quick=quick)


def _finished(cfg) -> dict:
    """The final record of a full run made with exactly these levers under this code; otherwise nothing is read."""
    lev = json.loads((cfg.dir / "levers.json").read_text(encoding="utf-8"))
    fin = json.loads((cfg.dir / "final.json").read_text(encoding="utf-8"))
    if lev != dict(cfg.levers(), code_sha256=I.CODE_SHA) or fin["levers"] != cfg.levers() or fin["code_sha256"] != I.CODE_SHA:
        raise SystemExit(f"{cfg.dir} was made by other code or other levers: nothing is read")
    if fin["proposals"] != cfg.budget:
        raise SystemExit(f"{cfg.dir} is not a full run: nothing is read")
    return fin


def _scratch_rows(scratch: Path) -> dict:
    rows = [r for f in SCRATCH_FILES for r in json.loads((scratch / f).read_text(encoding="utf-8"))]
    return {(r["proposer"], r["seed"]): r for r in rows}


def dice_gate(seeds, stored: Path | None = None, scratch: Path | None = None, quick: bool = False) -> None:
    """The dice: each seed's run equals the scratch population's (best strategy, check, search, the first population's best,
    repeats, held-out top 24; the same code gives the same floats), and seeds 0-2 equal the stored pilot runs byte for byte.
    Stops at the first difference."""
    stored = stored or config.DATA / "lm_inspire"
    ref = _scratch_rows(scratch or SCRATCH)
    for kind in I.DICE:
        for s in seeds:
            cfg = _dice_cfg(kind, s, quick)
            fin = _finished(cfg)
            r = ref.get((kind, s))
            got = (fin["best"], fin["sets"]["check"]["worked"], fin["sets"]["search"]["worked"], fin["first_population_best"],
                   fin["repeats"], fin["sets"]["held_out"]["top24_worked"])
            if r is None or got != (r["best"], r["check"], r["search"], r["first_best"], r["repeats"], r["held_top24"]):
                raise SystemExit(f"{kind} seed {s} differs from the scratch dice population: nothing is read")
            if s < 3 and not _same(cfg.dir, stored / cfg.dir.name):
                raise SystemExit(f"{kind} seed {s} differs from the stored pilot run: nothing is read")


def _qwen_round1(stored: Path, s: int, n: int) -> list[list[str]]:
    """The parents of held Qwen's first n round-1 prompts on seed s, drawn again from its stored round 0."""
    d = stored / QWEN[s]
    lev = json.loads((d / "levers.json").read_text(encoding="utf-8"))
    got = stream(argparse.Namespace(archive=lev["archive"], wild=lev["wild"]), _archive_before(_rows(d), 1),
                 random.Random(f"{s}-1"), n)
    return [[r["text"] for r in shown] for shown, _ in got]


def parents_gate(form: str, s: int, stored: Path | None = None, quick: bool = False) -> None:
    """G2 on a run itself: the parents a form run recorded in round 1 are those held Qwen's prompts showed."""
    stored = stored or config.DATA / "lm_inspire"
    got = [r["parents"] for r in _rows(FormCfg(form, seed=s, quick=quick).dir) if r["round"] == 1]
    if not got or got != _qwen_round1(stored, s, len(got)):
        raise SystemExit(f"{form} seed {s}: round 1 did not see held Qwen's parents: nothing is read")


def _one(job: tuple[str, int, bool]) -> str:
    kind, seed, quick = job
    cfg = _cfg(kind, seed, quick)
    if not (cfg.dir / "final.json").exists():
        if kind in I.DICE:
            I.search(cfg)
        else:
            say, I._say = I._say, (lambda msg: None)    # inspire.finish prints a run's scores: never a form run's
            try:
                search(cfg)
            finally:
                I._say = say
    _finished(cfg)                              # a folder left by other code or levers stops the run here, as in read()
    if kind in FORMS:
        return cfg.dir.name                     # no form score is shown before the reading
    fin = json.loads((cfg.dir / "final.json").read_text(encoding="utf-8"))
    return f"{cfg.dir.name}: check {fin['sets']['check']['worked']:.4f}"


def _shas() -> tuple[str, str, str]:
    return FORM_SHA, I.CODE_SHA, _reading_sha()


def _init(want: tuple[str, str, str] | None = None) -> None:
    """A worker: the cached world sets, and the same code as the process that started it (workers are spawned and import
    this file from disk again, so an edit made while a run is going would otherwise go unnoticed)."""
    if want is not None and _shas() != tuple(want):
        raise RuntimeError("a worker imported other code than the run that started it; nothing more is run")
    _fast()


def _each(jobs: list, procs: int):
    if procs <= 1:
        yield from map(_one, jobs)
        return
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=procs, initializer=_init, initargs=(_shas(),)) as ex:
        yield from ex.map(_one, jobs, chunksize=4)


def _batch(what: str, jobs: list, procs: int) -> None:
    t0 = time.time()
    for done, msg in enumerate(_each(jobs, procs), 1):
        if done % 50 == 0 or done == len(jobs):
            print(f"{time.strftime('%H:%M:%S')} {what}: {done}/{len(jobs)} runs ({time.time() - t0:.0f} s)  last: {msg}", flush=True)


def run(seeds: list[int], procs: int, stored: Path | None = None, scratch: Path | None = None, quick: bool = False) -> None:
    """The dice population first, checked against the scratch population (and the stored pilot runs on seeds 0-2); then the
    constructions that passed their gates, seeds 0-2 first, each checked for held Qwen's round-1 parents. No form score is
    printed: the first one read is the reading's. Resumable: a finished run is not run again, but it is checked. Seeds 0-2
    are always included, so their checks come first whatever range is asked for."""
    g = _gates_record()
    passing = [f for f in FORMS if g["passed"][f]]
    seeds = sorted(set(seeds) | {0, 1, 2})
    _batch("dice", [(k, s, quick) for s in seeds for k in I.DICE], procs)
    dice_gate(seeds, stored, scratch, quick)
    print(f"the dice equal the scratch population on seeds {seeds[0]}-{seeds[-1]} ({len(seeds)} seeds) and the stored "
          "pilot runs on seeds 0-2", flush=True)
    _batch("form", [(f, s, quick) for s in (0, 1, 2) for f in passing], procs)
    for f in passing:
        for s in (0, 1, 2):
            parents_gate(f, s, stored, quick)
    print(f"round 1 of {', '.join(passing)} on seeds 0-2 saw held Qwen's parents", flush=True)
    _batch("form", [(f, s, quick) for s in seeds if s >= 3 for f in passing], procs)


def _mean_se(xs: list[float]) -> tuple[float, float, float]:
    return statistics.fmean(xs), statistics.stdev(xs) / math.sqrt(len(xs)), statistics.stdev(xs)


def decide(check: dict, passing: list[str], seeds: list[int]) -> dict:
    """The Stage 1 numbers and outcome (PLAN.md 21c) from each run's check score, check[(kind, seed)]. A construction that
    failed its gates is dropped: only the dice and the passing constructions are read."""
    bar = [max(check["blind", s], check["hill", s]) for s in seeds]
    BAR_D, SE_BAR, SD_BAR = _mean_se(bar)
    E = {k: _mean_se([check[k, s] for s in seeds]) for k in I.DICE + tuple(passing)}
    E_F = max(E[f][0] for f in passing)
    BAR = max(BAR_D, E_F)
    gap = M3 - BAR
    outcome = "A" if E_F >= M3 else "B" if gap < G_MIN else "C"
    single = max(E["blind"][0], E["hill"][0])
    return {"passing": list(passing), "E": {k: {"mean": v[0], "se": v[1], "sd": v[2]} for k, v in E.items()},
            "BAR_D": BAR_D, "SE_BAR": SE_BAR, "SD_BAR": SD_BAR, "E_F": E_F, "BAR": BAR, "M3": M3, "g": gap, "outcome": outcome,
            "share_explained": (E_F - single) / (M3 - single),
            "joins": {f: E[f][0] - BAR_D - 1.96 * math.hypot(E[f][1], SE_BAR) > 0 for f in passing},
            "split": len(passing) == 2 and abs(E[passing[0]][0] - E[passing[1]][0]) > SPLIT}


def read(stored: Path | None = None, scratch: Path | None = None) -> dict:
    """Stage 1, by the rule in PLAN.md 21c. Refuses to read unless the gates passed and every run is a full run of the
    default levers under this code; the dice must reproduce the scratch population seed by seed (and the stored pilot runs
    on seeds 0-2), and the bar must come to the scratch population's 0.8462."""
    try:
        return _read(stored or config.DATA / "lm_inspire", scratch or SCRATCH)
    except FileNotFoundError as e:
        raise SystemExit(f"{e.filename} is missing: nothing is read")


def _read(stored: Path, scratch: Path) -> dict:
    root = config.DATA / "lm_form"
    g = _gates_record()
    passing = [f for f in FORMS if g["passed"][f]]
    for f in passing:                       # G2 on the runs themselves
        for s in range(3):
            parents_gate(f, s, stored)
    check = {}
    for kind in I.DICE + tuple(passing):
        for s in SEEDS:
            check[kind, s] = _finished(_cfg(kind, s))["sets"]["check"]["worked"]
    dice_gate(SEEDS, stored, scratch)
    qwen = [json.loads((stored / name / "final.json").read_text(encoding="utf-8")) for name in QWEN]
    q = [f["sets"]["check"]["worked"] for f in qwen]
    if round(statistics.fmean(q), 4) != M3:
        raise SystemExit(f"held Qwen's stored check scores give {statistics.fmean(q):.6f}, not M3 {M3}: nothing is read")
    out = decide(check, passing, list(SEEDS))
    if round(out["BAR_D"], 4) != BAR_SCRATCH:
        raise SystemExit(f"the dice bar {out['BAR_D']:.6f} does not reproduce the scratch population's {BAR_SCRATCH}: nothing is read")
    out.update(form_sha256=FORM_SHA, code_sha256=I.CODE_SHA, reading_sha256=_reading_sha(), rule=_rule(),
               G3_largest={f: g["G3"][f]["largest"] for f in FORMS},
               qwen={"check": q, "sd": statistics.stdev(q), "repeats": statistics.fmean(f["repeats"] for f in qwen)},
               qwen_form=g["qwen"])
    # G4: the form in each passing control's own runs
    out["G4"] = {f: compare(g["qwen"], measures([x for s in SEEDS for x in own_contexts(FormCfg(f, seed=s).dir)]), DRIFT)
                 for f in passing}
    fins = {k: [json.loads((_cfg(k, s).dir / "final.json").read_text(encoding="utf-8")) for s in SEEDS] for k in I.DICE + tuple(passing)}
    out["described"] = {k: {"repeats": statistics.fmean(f["repeats"] for f in v),
                            "held_out_top24": statistics.fmean(f["sets"]["held_out"]["top24_worked"] for f in v)}
                        for k, v in fins.items()}
    I._put(root / f"stage1_{FORM_SHA[:8]}.json", json.dumps(out, indent=1))
    return out


def _power(d: float, sd: float, se_bar: float, n: int = 32, t: float = 2.0395) -> float:
    """Stage 2's chance that the 95% t-interval's lower bound (df 31) clears zero at a true lead d over BAR, with per-seed SD
    sd and BAR's SE in quadrature (normal approximation)."""
    return 1 - statistics.NormalDist().cdf(t - d / math.sqrt(sd ** 2 / n + se_bar ** 2))


def say_reading(r: dict) -> str:
    E, P = r["E"], r["passing"]
    n = r["rule"]["seeds"][1] - r["rule"]["seeds"][0]
    lead = max(P, key=lambda f: E[f]["mean"])          # the construction that gives E_F
    drift = r["G4"][lead]["off"]
    lines = [f"Stage 1 of the form controls (PLAN.md 21c), {n} seeds, check score of the best strategy at 1,000 proposals:"]
    for k in I.DICE + FORMS:
        if k in E:
            lines.append(f"  {k:<6} mean {E[k]['mean']:.4f}  SE {E[k]['se']:.4f}  SD {E[k]['sd']:.4f}"
                         + ("" if k in I.DICE else f"   G3 largest gap {r['G3_largest'][k]:.3f}"))
        else:
            lines.append(f"  {k:<6} failed its gates (G3 largest gap {r['G3_largest'][k]:.3f}): dropped, not read")
    # five decimals for the numbers the outcome is decided on, so that none reads as the other side of a boundary
    lines.append(f"  better dice per seed (BAR_D) {r['BAR_D']:.5f}  SE {r['SE_BAR']:.4f};  E_F {r['E_F']:.5f} ({lead});  "
                 f"BAR {r['BAR']:.5f};  M3 {r['M3']:.4f};  g {r['g']:+.5f}")
    if drift:           # G4: a control whose own runs left Qwen's form is not called Qwen's form
        a_who, b_who, b_it = "A recombiner without a model", "A recombiner without a model leaves", "It explains"
    else:
        a_who = "A recombiner without a model, matched to the form mask repair gave held Qwen's lines,"
        b_who, b_it = "The form leaves", "The form explains"
    say = {"A": f"park, no 4090. {a_who} reaches {r['E_F']:.5f} (SE {E[lead]['se']:.4f}) over {n} seeds, at or above held "
                f"Qwen's {r['M3']:.4f} on seeds 0-2. No model is needed for that level; nothing is credited to the model.",
           "B": f"park, no 4090. {b_who} {r['g']:+.5f} for the model, less than 32 seeds would detect with power above about "
                f"0.7; not credited, not pursued. {b_it} {r['share_explained']:.1%} of Qwen's lead over a single dice.",
           "C": "Stage 2: held Qwen on seeds 3-34 (about 4.3 h of 4090), read against BAR."}
    lines.append(f"  outcome {r['outcome']}: {say[r['outcome']]}")
    if drift:
        lines.append(f"  {lead} (which gives E_F) drifted from held Qwen's form in its own runs on {', '.join(drift)} (G4): "
                     "it is 'a recombiner without a model', never 'Qwen's form'")
    if r["outcome"] == "B" and r["E_F"] > r["BAR_D"] and not r["joins"][lead]:
        lines.append(f"  E_F - BAR_D = {r['E_F'] - r['BAR_D']:+.5f}: E_F's lead over the dice bar is not shown at 95%; "
                     "the rule sets BAR with E_F as it stands")
    for f in P:
        lines.append(f"  {f} joins the controls: {'yes' if r['joins'][f] else 'no'} (mean minus BAR_D, 95% lower bound above zero)")
    if r["split"]:
        lines.append(f"  the form control depends on its construction (E_F1 and E_F2 differ by more than {r['rule']['SPLIT']})")
    lines.append("  described (not deciding):")
    for f in P:
        G = r["G4"][f]
        lines.append(f"    G4 {f}, own runs against Qwen's lines: largest gap {G['largest']:.3f}  "
                     + "  ".join(f"{k} {v:+.3f}" for k, v in G["gap"].items()))
    lines.append("    Qwen's form (G3 contexts): " + "  ".join(f"{k} {v:.3f}" for k, v in r["qwen_form"].items())
                 + "   (repeat: already in the archive before its round)")
    D = r["described"]
    lines.append(f"    repeats (share of usable proposals already in the archive, duplicates within a round included): held Qwen "
                 f"{r['qwen']['repeats']:.3f} (seeds 0-2), " + ", ".join(f"{k} {v['repeats']:.3f}" for k, v in D.items()))
    lines.append("    held-out top 24: " + ", ".join(f"{k} {v['held_out_top24']:.3f}" for k, v in D.items()))
    if len(P) == 2:
        bias = math.hypot(E[P[0]]["se"], E[P[1]]["se"]) / math.sqrt(2 * math.pi)
        lines.append(f"    E_F is the larger of two means: with equal true means it reads about {bias:+.4f} high")
    q_se = r["qwen"]["sd"] / math.sqrt(len(r["qwen"]["check"]))
    lines.append(f"    M3 is a mean of three seeds (SE {q_se:.4f})")
    form_bar = r["E_F"] > r["BAR_D"]                   # BAR is E_F: its SE is the leading construction's
    if r["outcome"] != "A":
        se_bar = E[lead]["se"] if form_bar else r["SE_BAR"]
        pw = [(f"hill's {E['hill']['sd']:.3f}", E["hill"]["sd"]), (f"blind's {E['blind']['sd']:.3f}", E["blind"]["sd"]),
              (f"held Qwen's {r['qwen']['sd']:.3f} (seeds 0-2)", r["qwen"]["sd"])]
        lines.append(f"    Stage 2's power with 32 seeds at a true lead of {r['g']:.4f} over BAR (BAR's SE {se_bar:.4f}, normal "
                     "approximation): " + ", ".join(f"{_power(r['g'], sd, se_bar):.2f} at per-seed SD {name}" for name, sd in pw))
    near = []
    if abs(r["E_F"] - r["M3"]) < 0.002:
        near.append(f"E_F is within 0.002 of M3: M3's three seeds (SE {q_se:.4f}) are the larger uncertainty; E_F also leans "
                    "up a little (the larger of two means, and fewer repeats than Qwen leave more new lines in the same budget)")
    if abs(r["g"] - r["rule"]["G_MIN"]) < 0.002:
        near.append(f"g is within 0.002 of the B/C line: M3's three seeds (SE {q_se:.4f}) move it"
                    + ("; so do E_F's lean up (the larger of two means, fewer repeats than Qwen)" if form_bar
                       else "; E_F does not set BAR, so nothing about the forms does"))
    lines += [f"    near a boundary: {x}" for x in near]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m precog.lm.inspire_form")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gates")
    r = sub.add_parser("run")
    r.add_argument("--seeds", default="0-399")
    r.add_argument("--procs", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 3)))
    sub.add_parser("read")
    a = ap.parse_args()
    if a.cmd == "gates":
        _fast()
        g = gates()
        print(json.dumps({k: g[k] for k in ("G1", "G2", "passed")}, indent=1))
        for f in FORMS:
            print(f"G3 {f}: largest gap {g['G3'][f]['largest']:.3f}  " + "  ".join(f"{k} {v:+.3f}" for k, v in g["G3"][f]["gap"].items()))
        print("Qwen: " + "  ".join(f"{k} {v:.3f}" for k, v in g["qwen"].items()))
    elif a.cmd == "run":
        lo, _, hi = a.seeds.partition("-")
        run(list(range(int(lo), int(hi or lo) + 1)), a.procs)
    else:
        print(say_reading(read()))


if __name__ == "__main__":
    main()
