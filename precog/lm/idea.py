"""Checking proposals by running them: the first reading (PLAN.md Part IV, stage T2).

A model reads a table of trials from a hidden world and commits one new action; code runs it (precog.lm.worlds).
This module asks whether the worked rate can be moved by training, and what moves it.

  python -m precog.lm.idea select             CPU: every family's reference lines and how alike the families are
  python -m precog.lm.idea prep [--quick]     CPU: freeze the reference rules on a calibration split, write prereg.json, make the worlds
  python -m precog.lm.idea run [--quick]      GPU: base reading, then train and read every adapter (resumable)
  python -m precog.lm.idea summary [--quick]  CPU: verdicts, reference lines, contrasts and the two gates -> summary.json
                                              (recomputed from the stored raw answers; refuses an unfinished run unless --partial)

Trained families: trio, relay. Held-out families: alloy, dance (no nested or half-overlapping working sets with the
trained pair; the trained families' solvers score at the guess level on them). Three adapters per model and seed are
trained on the SAME worlds with the same one-line answer format and differ only in who chose the answers:
  R  format-only    a random untried action
  L  tweak-taught   the frozen tweak rule's action
  O  solver-taught  the exact solver's action
Each seed draws its own training worlds, so seed-to-seed spread includes the data draw. Everything in one run
comes from one machine. The orchestrator never imports torch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np

from .. import config
from . import MODELS, worker
from . import worlds as W

TAGS = list(MODELS)
TRAINED, HELD = ("trio", "relay"), ("alloy", "dance")
ARMS = {"R": "format-only", "L": "tweak-taught", "O": "solver-taught"}
SEED_CAL, SEED_DEV, SEED_POOL = 9001, 9101, 9201
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
LINE_KEYS = ("guess", "tweak", "counter", "solver", "sibling", "sibling_tweak", "sibling_counter")
MIN_PAIRS = 30          # twin pairs behind one seed's reading of a gate part; with fewer the gate is "not passed"
RULES = ("Gates, trained side, per taught adapter (PLAN.md section 21, fixed 2026-11-21 before any answer was read). "
         "movable = [choice among worlds where the adapter and format-only both gave a new action, adapter minus format-only] AND "
         "[the adapter's own worked|new minus guess|new]. tracks evidence = [evidence difference among twin pairs with a new answer in "
         "both twins, adapter minus format-only] AND [the adapter's own]. A part holds when its t interval over seeds and its twin-pair "
         "interval are both above zero; every seed needs at least 30 twin pairs behind it and there must be two seeds. Status: pass (all "
         "parts hold); present in every seed (the pooled twin-pair interval and every seed's own twin-pair interval are above zero in "
         "every part); not passed. Model verdict: pass (some taught adapter passes both gates); two more seeds (none does and some gate "
         "of a taught adapter is present in every seed; three-seed readings only); not passed. A reading on more than three seeds is the "
         "second stage: it sets the verdict only of a model whose three-seed verdict was two more seeds; any other model keeps its "
         "three-seed verdict. Halved evidence is shown and is not a gate.")


class Cfg:
    def __init__(self, quick: bool, seeds: int | None = None):
        self.quick = quick
        self.root = config.DATA / ("lm_idea_quick" if quick else "lm_idea")
        self.cal_pairs = 40 if quick else 1000        # per cell, CPU only, never shown to a model
        self.dev_pairs = 6 if quick else 200          # per cell
        self.per_cell = 16 if quick else 600          # training worlds per trained cell and seed
        self.small = None if quick else 150           # second, smaller training size (seed 0 only) for the dose shape
        # Three seeds are the plan. More (--seeds 5) only for the second stage that PLAN.md section 21 fixes in advance: the
        # same code and worlds, seeds added at the end, and a summary file of its own so the three-seed reading stays on disk.
        self.seeds = (0,) if quick else tuple(range(seeds)) if seeds else (0, 1, 2)
        self.label = "" if quick or len(self.seeds) <= 3 else f"_{len(self.seeds)}seeds"
        self.epochs = 1 if quick else 3
        for d in ("worlds", "adapters", "trainsets", "reads"):
            (self.root / d).mkdir(parents=True, exist_ok=True)


def _say(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def _jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _put(path: Path, text: str) -> None:
    """Write a whole file or nothing: a job killed mid-write must not leave a cut file that a restart takes as done."""
    tmp = path.with_name(path.name + ".tmp")
    for attempt in range(40):               # another program (a scanner, an indexer, a reader) may hold either file for a moment
        try:
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.25)


def _save(path: Path, rows: list[dict]) -> None:
    _put(path, "\n".join(json.dumps(r) for r in rows) + "\n")


def _clean(x):
    """NaN and infinity are not JSON: store them as null."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _source_hash() -> str:
    return hashlib.sha256(Path(W.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _pairs(fam: str, T: int, n_pairs: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [w for _ in range(n_pairs) for w in W.make_pair(fam, T, rng)]


def _cell(w: dict) -> str:
    return f"{w['family']}-{w['T']}"


# ---------------------------------------------------------------- select (CPU, for the record)
def select(n_pairs: int = 500) -> None:
    mean = lambda x: sum(x) / len(x)
    print(f"{'cell':<11}{'guess':>7}{'tweak':>7}{'counter':>8}{'solver':>7}   frozen tweak / frozen counter (chosen on one half, read on the other)")
    for k, (fam, T) in enumerate(W.cells(W.MECHS)):
        rows = [({a: W.pass_rate(w, d) for a, d in W.tweak_rules(w).items()}, {a: W.pass_rate(w, d) for a, d in W.count_rules(w).items()},
                 W.pass_rate(w, W.solver(w))) for w in _pairs(fam, T, n_pairs, 7000 + k)]
        h = len(rows) // 2
        ft = max(rows[0][0], key=lambda r: mean([x[0][r] for x in rows[:h]]))
        fc = max(rows[0][1], key=lambda r: mean([x[1][r] for x in rows[:h]]))
        print(f"{fam + '-' + str(T):<11}{mean([x[0]['guess'] for x in rows[h:]]):>7.3f}{mean([x[0][ft] for x in rows[h:]]):>7.3f}"
              f"{mean([x[1][fc] for x in rows[h:]]):>8.3f}{mean([x[2] for x in rows[h:]]):>7.3f}   {ft} / {fc}")
    print("\nhow alike are the trained and held-out families (same answer shape)?")
    for a, b in zip(TRAINED, HELD):
        o = W.overlap(a, b)
        sib = mean([W.pass_rate(w, W.solver(w, a)) for T in W.LEVELS[b] for w in _pairs(b, T, 200, 7500)])
        gue = mean([W.pass_rate(w, W.tweak_rules(w)["guess"]) for T in W.LEVELS[b] for w in _pairs(b, T, 200, 7500)])
        print(f"  {a} -> {b}: nested either way {o['a_inside_b'] or o['b_inside_a']}, largest overlap {o['max_jaccard']:.2f}, "
              f"{a}'s solver on {b} worlds {sib:.3f} (guess {gue:.3f})")


# ---------------------------------------------------------------- prep (CPU)
def _bad_worlds(cfg: Cfg) -> list[str]:
    """Names of world files that are missing, do not hold the number of worlds they should, or hold a line that is not a world."""
    want = {"dev.jsonl": 2 * cfg.dev_pairs * len(W.cells(TRAINED + HELD))}
    want.update({f"pool_s{s}.jsonl": cfg.per_cell * len(W.cells(TRAINED)) for s in cfg.seeds})
    bad = []
    for name, n in want.items():
        f = cfg.root / "worlds" / name
        try:
            whole = f.exists() and len(_jl(f)) == n
        except ValueError:                  # a line cut short or damaged (JSONDecodeError and UnicodeDecodeError are ValueErrors)
            whole = False
        if not whole:
            bad.append(name)
    return bad


def prep(cfg: Cfg) -> None:
    pre = cfg.root / "prereg.json"
    old = None
    if pre.exists():
        old = json.loads(pre.read_text(encoding="utf-8"))
        if old["worlds_sha256"] != _source_hash() and not cfg.quick:
            raise SystemExit(f"{pre} was frozen with a different worlds.py. A changed generator, parser or rule set starts a new series: "
                             "move the old folder aside instead of mixing readings.")
        if old["worlds_sha256"] == _source_hash() and not _bad_worlds(cfg):
            _say("prep: already done")
            return
        if cfg.quick:                       # a smoke-test folder is never a result: start it again from nothing
            shutil.rmtree(cfg.root)
            cfg.__init__(True)
            old = None
    allc = W.cells(TRAINED + HELD)
    frozen, scale = {}, {}
    for k, (fam, T) in enumerate(allc):
        rows = _pairs(fam, T, cfg.cal_pairs, SEED_CAL + k)
        tw = [{a: W.pass_rate(w, d) for a, d in W.tweak_rules(w).items()} for w in rows]
        ct = [{a: W.pass_rate(w, d) for a, d in W.count_rules(w).items()} for w in rows]
        m = lambda rs, a: float(np.mean([r[a] for r in rs]))
        ft, fc = max(tw[0], key=lambda a: m(tw, a)), max(ct[0], key=lambda a: m(ct, a))
        frozen[f"{fam}-{T}"] = {"tweak": ft, "counter": fc}
        scale[f"{fam}-{T}"] = {"guess": m(tw, "guess"), "tweak": m(tw, ft), "counter": m(ct, fc),
                               "solver": float(np.mean([W.pass_rate(w, W.solver(w)) for w in rows]))}
        _say(f"calibration {fam}-{T}: guess {scale[f'{fam}-{T}']['guess']:.3f}  tweak {ft} {scale[f'{fam}-{T}']['tweak']:.3f}  "
             f"counter {fc} {scale[f'{fam}-{T}']['counter']:.3f}  solver {scale[f'{fam}-{T}']['solver']:.3f}")
    # the freeze is written before any world a model will see exists
    fresh = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "worlds_sha256": _source_hash(), "trained": TRAINED, "held_out": HELD,
             "levels": {f: W.LEVELS[f] for f in TRAINED + HELD}, "seeds": cfg.seeds, "per_cell": cfg.per_cell, "small": cfg.small,
             "dev_pairs": cfg.dev_pairs, "cal_pairs": cfg.cal_pairs, "epochs": cfg.epochs, "frozen": frozen,
             "calibration_scale": scale, "world_seeds": {"cal": SEED_CAL, "dev": SEED_DEV, "pool": SEED_POOL}}
    if old is not None:
        # Same checker, but a world file was missing or cut (or seeds were added): the worlds are made again, byte for byte the
        # same for the same seeds, and the freeze keeps its first date. It must not look younger than readings that exist.
        assert old["frozen"] == frozen, "the reference rules came out differently from the frozen ones"
        fresh = dict(fresh, written=old["written"], worlds_rebuilt=time.strftime("%Y-%m-%d %H:%M:%S"))
    _put(pre, json.dumps(fresh, indent=1))
    dev = []
    for k, (fam, T) in enumerate(allc):
        for i, w in enumerate(_pairs(fam, T, cfg.dev_pairs, SEED_DEV + k)):
            dev.append(dict(w, id=f"dev-{fam}-{T}-{i}", side="trained" if fam in TRAINED else "held_out", q=W.render(w)))
    _save(cfg.root / "worlds" / "dev.jsonl", dev)
    # training pools: trained families only; a world whose trial table matches a dev world up to renaming is dropped
    sig, keys = {}, {}
    for w in dev:
        sig.setdefault(W.evidence_sig(w), []).append(w)

    def dev_key(d: dict) -> tuple:
        if d["id"] not in keys:
            keys[d["id"]] = W.evidence_key(d)
        return keys[d["id"]]
    dropped = 0
    for s in cfg.seeds:
        pool = []
        for k, (fam, T) in enumerate(W.cells(TRAINED)):
            rng, got = random.Random(SEED_POOL + 100 * s + k), []
            while len(got) < cfg.per_cell:
                for w in W.make_pair(fam, T, rng):
                    twins = sig.get(W.evidence_sig(w), [])
                    if twins and W.evidence_key(w) in {dev_key(d) for d in twins}:
                        dropped += 1
                        continue
                    got.append(w)
            pool += [dict(w, id=f"pool{s}-{fam}-{T}-{i}", q=W.render(w)) for i, w in enumerate(got[:cfg.per_cell])]
        _save(cfg.root / "worlds" / f"pool_s{s}.jsonl", pool)
    _say(f"prep: {len(dev)} dev worlds, {len(cfg.seeds)} pools of {cfg.per_cell} worlds per trained cell, {dropped} pool worlds dropped as twins of dev worlds")


def examples(cfg: Cfg, arm: str, seed: int, per_cell: int) -> tuple[list[tuple[str, str]], float]:
    """(prompt, one-line answer) pairs for one adapter, and the share of those answers that work when run."""
    frozen = json.loads((cfg.root / "prereg.json").read_text(encoding="utf-8"))["frozen"]
    rng = random.Random(7919 * seed + list(ARMS).index(arm) + 1)
    count, ex, ok = {}, [], []
    for w in _jl(cfg.root / "worlds" / f"pool_s{seed}.jsonl"):
        count[_cell(w)] = count.get(_cell(w), 0) + 1
        if count[_cell(w)] > per_cell:
            continue
        dist = {"R": lambda: W.tweak_rules(w)["guess"], "L": lambda: W.tweak_rules(w)[frozen[_cell(w)]["tweak"]], "O": lambda: W.solver(w)}[arm]()
        a = W.draw(dist, rng)
        ok.append(a in W.working(w))
        ex.append((w["q"], "Answer: " + W.show(w, a)))
    return ex, float(np.mean(ok))


# ---------------------------------------------------------------- run (GPU work happens in worker subprocesses)
def _name(tag: str, arm: str, n: int, seed: int) -> str:
    return f"{tag}__{arm}__n{n}__s{seed}"


def _read(cfg: Cfg, tag: str, variant: str | None, dev: list[dict]) -> None:
    v = variant or f"{tag}__base"
    out = cfg.root / "reads" / f"{v}.json"
    if out.exists():
        return
    half = [W.halved(w) for w in dev if w["side"] == "trained"]
    qs = [w["q"] for w in dev] + [W.render(w) for w in half]
    # a base model shows its working before the answer line; a trained adapter answers in one line
    raw = worker.generate(tag, qs, cfg.root / "adapters" / variant if variant else None, max_new_tokens=32 if variant else 300)
    assert len(raw) == len(qs), f"{v}: {len(raw)} answers for {len(qs)} prompts"
    _put(out, json.dumps({"dev": raw[:len(dev)], "half": raw[len(dev):]}))      # raw outputs are stored before any verdict
    done = [W.judge(w, t) for w, t in zip(dev, raw)]
    _say(f"read {v}: well-formed {np.mean([j['valid'] for j in done]):.2f}  new {np.mean([j['new'] for j in done]):.2f}  "
         f"worked {np.mean([j['worked'] for j in done]):.3f}")


def _plan(cfg: Cfg) -> list[tuple[int, int]]:
    """(seed, training worlds per trained cell) for every set of adapters: the full size at every seed, the small size at seed 0."""
    return [(s, cfg.per_cell) for s in cfg.seeds] + ([(0, cfg.small)] if cfg.small else [])


def planned(cfg: Cfg) -> list[str]:
    """Every reading a finished run holds."""
    n_cells = len(W.cells(TRAINED))
    return [f"{tag}__base" for tag in TAGS] + [_name(tag, arm, per_cell * n_cells, seed) for seed, per_cell in _plan(cfg) for tag in TAGS for arm in ARMS]


def run(cfg: Cfg, drop_adapters: bool = False) -> None:
    bad = _bad_worlds(cfg)                  # before any GPU work, not when the last seed is reached
    assert not bad, f"world files missing or cut: {', '.join(bad)}. Run prep again: it makes the same worlds."
    dev = _jl(cfg.root / "worlds" / "dev.jsonl")
    n_cells = len(W.cells(TRAINED))
    for tag in TAGS:
        _read(cfg, tag, None, dev)
    for seed, per_cell in _plan(cfg):
        for tag in TAGS:
            for arm in ARMS:
                name = _name(tag, arm, per_cell * n_cells, seed)
                out = cfg.root / "adapters" / name
                read = (cfg.root / "reads" / f"{name}.json").exists()
                trained = (out / "train_info.json").exists() and any(out.glob("adapter_model.*"))
                # Train only when the answers are missing and no finished adapter is there to give them. Stored answers are
                # never paired with newly trained weights (for example after the adapters folder was cleared to free disk).
                if not read and not trained:
                    ex, rate = examples(cfg, arm, seed, per_cell)
                    assert len(ex) == per_cell * n_cells, f"{name}: {len(ex)} training worlds, {per_cell * n_cells} expected (is pool_s{seed}.jsonl complete?)"
                    _put(cfg.root / "trainsets" / f"{name}.json", json.dumps({"arm": arm, "seed": seed, "target_pass_rate": rate, "examples": ex}))
                    info = worker.train(tag, ex, out, seed=seed, epochs=cfg.epochs)
                    _say(f"train {name}: n={info['n_examples']} target pass {rate:.3f} loss {info['loss_first']}->{info['loss_last']} "
                         f"{info['seconds']}s peak {info['peak_vram_gb']} GB")
                _read(cfg, tag, name, dev)
                if drop_adapters:           # the weights are not needed once the raw answers are stored; train_info.json stays
                    for f in out.glob("adapter_model.*"):
                        f.unlink()
    _say("run: done")


# ---------------------------------------------------------------- summary (CPU)
def _boot(num: np.ndarray, den: np.ndarray, n: int = 4000) -> list[float]:
    """Ratio estimate sum(num)/sum(den) with a 95% interval from resampling twin pairs (rows of num and den)."""
    if den.sum() == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(num), size=(n, len(num)))
    d = den[idx].sum(1)
    b = np.sort(num[idx].sum(1)[d > 0] / d[d > 0])
    return [float(num.sum() / den.sum()), float(b[int(0.025 * len(b))]), float(b[int(0.975 * len(b)) - 1])]


def _boot_diff(n1: np.ndarray, d1: np.ndarray, n2: np.ndarray, d2: np.ndarray, n: int = 4000) -> list[float]:
    """sum(n1)/sum(d1) - sum(n2)/sum(d2) with a 95% interval from resampling twin pairs (the same pairs in both terms)."""
    if d1.sum() == 0 or d2.sum() == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(n1), size=(n, len(n1)))
    a, b = d1[idx].sum(1), d2[idx].sum(1)
    ok = (a > 0) & (b > 0)
    v = np.sort(n1[idx].sum(1)[ok] / a[ok] - n2[idx].sum(1)[ok] / b[ok])
    return [float(n1.sum() / d1.sum() - n2.sum() / d2.sum()), float(v[int(0.025 * len(v))]), float(v[int(0.975 * len(v)) - 1])]


def _seed_t(vals: list[float]):
    """Mean of per-seed values with a t interval over seeds (None when there is one seed)."""
    k = len(vals)
    if k < 2:
        return [float(np.mean(vals)), None, None]
    half = T975[k - 1] * float(np.std(vals, ddof=1)) / k ** 0.5
    return [float(np.mean(vals)), float(np.mean(vals) - half), float(np.mean(vals) + half)]


def _gate_status(parts: list, k: int) -> str:
    """The outcome of one gate from its parts (each: by_seeds, by_worlds, per_seed_world, per_seed_pairs) read on k seeds."""
    pos = lambda b: b is not None and b == b and b > 0
    # two seeds at least, and enough twin pairs behind every seed's reading: an adapter that copies a shown trial
    # nearly always leaves a handful of pairs, and a handful is not an interval
    if k < 2 or any(m < MIN_PAIRS for x in parts for m in x["per_seed_pairs"]):
        return "not passed"
    if all(pos(x["by_seeds"][1]) and pos(x["by_worlds"][1]) for x in parts):
        return "pass"
    if all(pos(x["by_worlds"][1]) and all(pos(lo) for lo, _ in x["per_seed_world"]) for x in parts):
        return "present in every seed"
    return "not passed"


def _verdict(levels, three_seeds: bool) -> str:
    """A model's verdict from the (movable, tracks evidence) levels of its taught adapters: 2 pass, 1 present in every seed,
    0 not passed. "two more seeds" exists on a three-seed reading only."""
    levels = list(levels)
    if any(min(x) == 2 for x in levels):
        return "pass"
    if three_seeds and any(1 in x for x in levels):
        return "two more seeds"
    return "not passed"


def summary(cfg: Cfg) -> dict:
    pre = json.loads((cfg.root / "prereg.json").read_text(encoding="utf-8"))
    if pre["worlds_sha256"] != _source_hash():
        raise SystemExit(f"{cfg.root / 'prereg.json'} was frozen with a different worlds.py than the one on disk now. Every verdict "
                         "would come from another checker than the frozen one: run summary with the frozen version.")
    dev = _jl(cfg.root / "worlds" / "dev.jsonl")
    half_ids = [i for i, w in enumerate(dev) if w["side"] == "trained"]
    assert all(dev[i]["names"] == dev[i ^ 1]["names"] and dev[i]["trials"] == dev[i ^ 1]["trials"] for i in range(len(dev))), "twins must be neighbours in dev.jsonl"
    assert all(half_ids[k ^ 1] == half_ids[k] ^ 1 for k in range(len(half_ids))), "twins must be neighbours among the trained-side worlds too"
    half = [W.halved(dev[i]) for i in half_ids]
    sib = dict(zip(HELD, TRAINED))

    def lines(w: dict, cell: str) -> dict:
        tw, ct = W.tweak_rules(w), W.count_rules(w)
        d = {"guess": W.pass_rate(w, tw["guess"]), "tweak": W.pass_rate(w, tw[pre["frozen"][cell]["tweak"]]),
             "counter": W.pass_rate(w, ct[pre["frozen"][cell]["counter"]]), "solver": W.pass_rate(w, W.solver(w))}
        if w["family"] in sib:
            # What the trained family's own solver and frozen rules score here, knowing nothing about this family.
            # These are what the three taught behaviours carry over; a held-out gain has to clear its own one.
            fz = pre["frozen"][f"{sib[w['family']]}-{w['T']}"]
            d.update(sibling=W.pass_rate(w, W.solver(w, sib[w["family"]])), sibling_tweak=W.pass_rate(w, tw[fz["tweak"]]),
                     sibling_counter=W.pass_rate(w, ct[fz["counter"]]))
        return d
    L = [lines(w, _cell(w)) for w in dev]
    Lh = [lines(w, _cell(dev[i])) for w, i in zip(half, half_ids)]
    groups = {"trained": [i for i, w in enumerate(dev) if w["side"] == "trained"], "held_out": [i for i, w in enumerate(dev) if w["side"] == "held_out"]}
    groups.update({f: [i for i, w in enumerate(dev) if w["family"] == f] for f in TRAINED + HELD})
    out = {"prereg": {k: pre[k] for k in ("written", "trained", "held_out", "frozen", "worlds_sha256")},
           "lines": {g: {k: float(np.mean([L[i][k] for i in I if k in L[i]])) for k in LINE_KEYS if any(k in L[i] for i in I)} for g, I in groups.items()},
           "variants": {}, "contrasts": {}, "own": {}, "gates": {}}

    J, Jh, info, several = {}, {}, {}, {}
    for f in sorted((cfg.root / "reads").glob("*.json")):
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            raise SystemExit(f"{f} cannot be read as JSON (cut or damaged). Copy it again or move it out of reads/.")
        if not (isinstance(raw, dict) and "dev" in raw and "half" in raw):
            raise SystemExit(f"{f} is not a reading (it has no 'dev' and 'half' lists). Move it out of reads/.")
        assert len(raw["dev"]) == len(dev) and len(raw["half"]) == len(half), f"{f.name}: wrong number of stored answers"
        J[f.stem] = [W.judge(w, t) for w, t in zip(dev, raw["dev"])]
        Jh[f.stem] = [W.judge(w, t) for w, t in zip(half, raw["half"])]
        several[f.stem] = [len(re.findall(r"Answer\s*:", t)) > 1 for t in raw["dev"]]       # the last answer line is the one judged
        ti = cfg.root / "adapters" / f.stem / "train_info.json"
        info[f.stem] = json.loads(ti.read_text(encoding="utf-8")) if ti.exists() else None
    plan = set(planned(cfg))
    out["missing"] = [v for v in planned(cfg) if v not in J]
    out["not_planned"] = [v for v in J if v not in plan]            # shown in the tables, used by no contrast, gate or average

    def twin_works(j: list[dict], i: int) -> bool:
        a = j[i ^ 1]["action"]      # the proposal made for the twin world: same names and trials, another hidden rule
        return bool(a is not None and tuple(a) not in set(W.trials_of(dev[i])) and tuple(a) in W.working(dev[i]))

    # Per variant, one number per dev world: worked; new; "ed" = worked here minus "the twin's proposal works here";
    # "pair_new" = a new answer here AND in the twin world. The evidence difference among such pairs cannot be moved by
    # WHEN an adapter copies a shown trial, only by WHAT it proposes when it proposes something new.
    Arr = {}
    for v, j in J.items():
        wk, nw = (np.array([float(x[k]) for x in j]) for k in ("worked", "new"))
        Arr[v] = {"worked": wk, "new": nw, "ed": wk - np.array([float(twin_works(j, i)) for i in range(len(dev))]),
                  "pair_new": np.array([nw[i] * nw[i ^ 1] for i in range(len(dev))])}
        out["variants"][v] = {}
        for g, I in groups.items():
            why = {}
            for i in I:
                if not j[i]["valid"]:
                    why[j[i]["reason"]] = why.get(j[i]["reason"], 0) + 1
            ok = [i for i in I if j[i]["new"]]
            out["variants"][v][g] = {
                "n": len(I), "well_formed": float(np.mean([j[i]["valid"] for i in I])), "new": float(np.mean([j[i]["new"] for i in I])),
                "copied_a_trial": float(np.mean([j[i]["valid"] and not j[i]["new"] for i in I])),
                "several_answer_lines": float(np.mean([several[v][i] for i in I])),
                "worked": float(np.mean([j[i]["worked"] for i in I])),
                "worked_given_new": float(np.mean([j[i]["worked"] for i in ok])) if ok else None,
                "guess_given_new": float(np.mean([L[i]["guess"] for i in ok])) if ok else None,
                "evidence_difference": float(np.mean([j[i]["worked"] for i in I]) - np.mean([twin_works(j, i) for i in I])),
                "evidence_difference_new_pairs": (float((Arr[v]["ed"] * Arr[v]["pair_new"])[I].sum() / Arr[v]["pair_new"][I].sum())
                                                  if Arr[v]["pair_new"][I].sum() else None),
                "not_well_formed": why}
        if info[v]:
            out["variants"][v]["train"] = {k: info[v].get(k) for k in ("n_examples", "seconds", "peak_vram_gb", "loss_first", "loss_last")}

    def pair_rows(I: list[int], vals: np.ndarray, mask: np.ndarray):
        """Sum values and counts inside each twin pair, so that pairs are the resampling unit."""
        p = np.array([i // 2 for i in I])
        u = {x: k for k, x in enumerate(sorted(set(p)))}
        num, den = np.zeros(len(u)), np.zeros(len(u))
        for i, x in zip(I, p):
            num[u[x]] += vals[i] * mask[i]
            den[u[x]] += mask[i]
        return num, den

    def ratio(parts: list) -> dict:
        """One statistic from per-seed (numerator, denominator) rows by twin pair: the pooled estimate with its interval over
        twin pairs, the mean of the seeds with its t interval, and each seed's own value and own twin-pair interval."""
        per = [float(n.sum() / d.sum()) if d.sum() else float("nan") for n, d in parts]
        return {"by_worlds": _boot(sum(n for n, _ in parts), sum(d for _, d in parts)), "by_seeds": _seed_t(per), "per_seed": per,
                "per_seed_world": [_boot(n, d)[1:] for n, d in parts], "per_seed_pairs": [int((d > 0).sum()) for _, d in parts]}

    def ratio_diff(parts: list) -> dict:
        """The same for a difference of two ratios over the same twin pairs: per seed (n1, d1, n2, d2)."""
        per = [float(p[0].sum() / p[1].sum() - p[2].sum() / p[3].sum()) if p[1].sum() and p[3].sum() else float("nan") for p in parts]
        return {"by_worlds": _boot_diff(*[sum(p[k] for p in parts) for k in range(4)]), "by_seeds": _seed_t(per), "per_seed": per,
                "per_seed_world": [_boot_diff(*p)[1:] for p in parts],
                "per_seed_pairs": [int(min((p[1] > 0).sum(), (p[3] > 0).sum())) for p in parts]}

    n_cells = len(W.cells(TRAINED))
    n_full = cfg.per_cell * n_cells
    ones, G = np.ones(len(dev)), np.array([x["guess"] for x in L])
    # only planned readings: an extra reading named like a plan member at another seed is shown and used by nothing
    seeds_of = lambda tag, arm, n: [s for s in cfg.seeds if _name(tag, arm, n, s) in J and _name(tag, arm, n, s) in plan]

    def own_parts(tag: str, a: str, n: int, seeds: list, I: list) -> dict:
        """An adapter against its own null on the worlds I: a guess among its new answers, and no use of the outcomes."""
        xs = [Arr[_name(tag, a, n, s)] for s in seeds]
        return {"choice_minus_guess": ratio([pair_rows(I, p["worked"] - G, p["new"]) for p in xs]),
                "evidence_difference_new_pairs": ratio([pair_rows(I, p["ed"], p["pair_new"]) for p in xs])}

    def gate_statuses(tag: str, a: str, seeds: list) -> tuple:
        """Both gates of one taught adapter read on the given seeds only, trained side: (movable, tracks evidence)."""
        if len(seeds) < 2:
            return "not passed", "not passed"
        I = groups["trained"]
        xa, xb = [Arr[_name(tag, a, n_full, s)] for s in seeds], [Arr[_name(tag, "R", n_full, s)] for s in seeds]
        own = own_parts(tag, a, n_full, seeds, I)
        bn = ratio([pair_rows(I, p["worked"] - q["worked"], p["new"] * q["new"]) for p, q in zip(xa, xb)])
        ed = ratio_diff([pair_rows(I, p["ed"], p["pair_new"]) + pair_rows(I, q["ed"], q["pair_new"]) for p, q in zip(xa, xb)])
        return (_gate_status([bn, own["choice_minus_guess"]], len(seeds)),
                _gate_status([ed, own["evidence_difference_new_pairs"]], len(seeds)))
    for tag in TAGS:
        for n in sorted({n_full} | ({cfg.small * n_cells} if cfg.small else set())):
            for a, b in (("L", "R"), ("O", "R"), ("O", "L")):
                have = [s for s in seeds_of(tag, a, n) if s in seeds_of(tag, b, n)]       # a contrast needs its own two adapters, nothing else
                if not have:
                    continue
                key = f"{tag} {ARMS[a]} minus {ARMS[b]}, {n} examples"
                out["contrasts"][key] = {"seeds": have}
                xa, xb = [Arr[_name(tag, a, n, s)] for s in have], [Arr[_name(tag, b, n, s)] for s in have]
                for g, I in groups.items():
                    out["contrasts"][key][g] = {
                        "all_worlds": ratio([pair_rows(I, p["worked"] - q["worked"], ones) for p, q in zip(xa, xb)]),
                        "both_new": ratio([pair_rows(I, p["worked"] - q["worked"], p["new"] * q["new"]) for p, q in zip(xa, xb)]),
                        "evidence_difference": ratio([pair_rows(I, p["ed"] - q["ed"], ones) for p, q in zip(xa, xb)]),
                        "evidence_difference_new_pairs": ratio_diff([pair_rows(I, p["ed"], p["pair_new"]) + pair_rows(I, q["ed"], q["pair_new"])
                                                                     for p, q in zip(xa, xb)])}
            for a in ARMS:
                mine = seeds_of(tag, a, n)
                if mine:
                    out["own"][f"{tag} {ARMS[a]}, {n} examples"] = dict({"seeds": mine}, **{g: own_parts(tag, a, n, mine, I) for g, I in groups.items()})
        # Halved evidence: the same adapters on the same trained-side worlds with every second trial withheld.
        # Read among NEW answers (worked | new, minus guess | new). The rate over all worlds moves with the share of
        # copied trials, and that share changes when trials are withheld whether or not the choice uses the evidence.
        gF, gH = np.array([L[i]["guess"] for i in half_ids]), np.array([x["guess"] for x in Lh])
        K, one = list(range(len(half_ids))), np.ones(len(half_ids))        # positions in the halved list; twins are neighbours there
        for a, ref in (("L", "tweak"), ("O", "solver")):
            mine = seeds_of(tag, a, n_full)
            per, per_net, per_new, acc = [], [], [], [0, 0, 0, 0]
            for s in mine:
                v = _name(tag, a, n_full, s)
                full, nf = (np.array([float(J[v][i][k]) for i in half_ids]) for k in ("worked", "new"))
                hv, nh = (np.array([float(x[k]) for x in Jh[v]]) for k in ("worked", "new"))
                per.append(float(full.mean() - hv.mean()))
                per_net.append(float((full.mean() - gF.mean()) - (hv.mean() - gH.mean())))
                qf = float((full - gF * nf).sum() / nf.sum()) if nf.sum() else float("nan")
                qh = float((hv - gH * nh).sum() / nh.sum()) if nh.sum() else float("nan")
                per_new.append(qf - qh)
                acc = [acc[0] + pair_rows(K, full - gF * nf, one)[0], acc[1] + pair_rows(K, nf, one)[0],
                       acc[2] + pair_rows(K, hv - gH * nh, one)[0], acc[3] + pair_rows(K, nh, one)[0]]
            if per:
                out["contrasts"][f"{tag} {ARMS[a]}: full minus halved evidence, {n_full} examples"] = {
                    "seeds": mine, "worked": {"by_seeds": _seed_t(per), "per_seed": per},
                    "worked_net_of_guess": {"by_seeds": _seed_t(per_net), "per_seed": per_net},
                    "among_new_net_of_guess": {"by_worlds": _boot_diff(*acc), "by_seeds": _seed_t(per_new), "per_seed": per_new},
                    # what the teacher itself does on these worlds, exactly: the drop a perfect student would show
                    "taught_rule_exact_drop_net_of_guess": float((np.mean([L[i][ref] for i in half_ids]) - gF.mean())
                                                                 - (np.mean([x[ref] for x in Lh]) - gH.mean()))}

        # The two gates, for every taught adapter, on the trained side. A gate has two parts and each part needs BOTH of its
        # intervals above zero: over seeds (training noise) and over twin pairs (which worlds happened to be drawn).
        #   movable          choice among worlds where both gave a new action, against format-only
        #                    AND the adapter's own worked | new minus guess | new (a guesser beats a format-only adapter
        #                    that happens to choose below chance; it does not beat a guess)
        #   tracks evidence  evidence difference among twin pairs with a new answer in both twins, against format-only
        #                    AND the adapter's own (zero in expectation for anything that ignores the outcomes)
        # "present in every seed": every seed's own twin-pair interval is above zero in every part, but an interval over seeds is
        # not, because the effect differs in size between seeds. That is an effect whose size is not pinned down, not a failure:
        # PLAN.md section 21 says what follows (two more seeds, read again).
        # The halved-evidence drop is shown beside the teacher's own exact drop and is not a gate: the frozen tweak
        # rule itself loses almost nothing when half the trials are withheld, so a perfect student would fail it.
        status = _gate_status
        view = lambda x: {"estimate": x["by_seeds"][0], "seed_interval": x["by_seeds"][1:], "pooled_estimate": x["by_worlds"][0],
                          "world_interval": x["by_worlds"][1:], "per_seed": x["per_seed"], "per_seed_world_interval": x["per_seed_world"],
                          "per_seed_pairs": x["per_seed_pairs"]}
        cand = {}
        for a in ("L", "O"):
            c = out["contrasts"].get(f"{tag} {ARMS[a]} minus {ARMS['R']}, {n_full} examples")
            if not c:
                continue
            # the adapter's own readings on the seeds of its contrast with format-only, so that one gate reads one set of seeds
            x, own, k = c["trained"], own_parts(tag, a, n_full, c["seeds"], groups["trained"]), len(c["seeds"])
            mv = status([x["both_new"], own["choice_minus_guess"]], k)
            ev = status([x["evidence_difference_new_pairs"], own["evidence_difference_new_pairs"]], k)
            hv = out["contrasts"].get(f"{tag} {ARMS[a]}: full minus halved evidence, {n_full} examples")
            cand[a] = {"seeds": c["seeds"],
                       "movable": view(x["both_new"]), "own_choice_minus_guess": view(own["choice_minus_guess"]),
                       "movable_status": mv, "movable_pass": mv == "pass",
                       "evidence": view(x["evidence_difference_new_pairs"]), "own_evidence_difference": view(own["evidence_difference_new_pairs"]),
                       "tracks_evidence_status": ev, "tracks_evidence_pass": ev == "pass",
                       "worked_rate_minus_format_only_all_worlds": x["all_worlds"]["by_seeds"],
                       "halved_evidence_drop_net_of_guess": hv["worked_net_of_guess"]["by_seeds"] if hv else None,
                       "halved_evidence_drop_among_new_net_of_guess": hv["among_new_net_of_guess"] if hv else None,
                       "taught_rule_exact_drop_net_of_guess": hv["taught_rule_exact_drop_net_of_guess"] if hv else None}
        if cand:
            level = {"pass": 2, "present in every seed": 1, "not passed": 0}
            lv = {a: (level[c["movable_status"]], level[c["tracks_evidence_status"]]) for a, c in cand.items()}

            def rank(a: str) -> tuple:
                e = cand[a]["movable"]["estimate"]
                # The weaker of its two gates first, so that an adapter with something on both gates is never hidden behind one
                # with a larger estimate and nothing; then both gates together; then movable; then the estimate.
                return (min(lv[a]), sum(lv[a]), lv[a][0], -9.0 if e is None or e != e else e)       # an adapter with no estimate never wins
            best = max(cand, key=rank)        # every taught adapter is tested and listed; this one heads the report
            # The model's verdict (PLAN.md section 21). A second stage, read on five seeds, has only "pass" and "not passed".
            verdict = _verdict(lv.values(), len(cfg.seeds) <= 3)
            stage = {}
            if len(cfg.seeds) > 3:
                # The second stage is only for a model whose THREE-seed verdict was "two more seeds". Any other model keeps
                # its three-seed verdict, whatever five seeds would say: that reading is shown and decides nothing.
                lv3 = [tuple(level[x] for x in gate_statuses(tag, a, [s for s in c["seeds"] if s in (0, 1, 2)])) for a, c in cand.items()]
                three = _verdict(lv3, True)
                stage = {"three_seed_verdict": three, "five_seed_reading": verdict}
                verdict = verdict if three == "two more seeds" else three
            fo = out["own"].get(f"{tag} {ARMS['R']}, {n_full} examples", {}).get("trained")
            out["gates"][tag] = dict(
                cand[best], verdict=verdict, **stage, taught_adapter=ARMS[best], each_taught_adapter={ARMS[a]: c for a, c in cand.items()},
                format_only=None if not fo else {"choice_minus_guess": view(fo["choice_minus_guess"]),
                                                 "evidence_difference_new_pairs": view(fo["evidence_difference_new_pairs"])},
                note="" if len(cand[best]["seeds"]) >= 2 else "fewer than two complete seeds: no interval over seeds, so neither gate can pass")

    # The highest reference line each kind of variant reaches, its seeds averaged (PLAN.md section 21: every report names it).
    kinds = {}
    for v in J:
        m = re.match(r"(.*)__s\d+$", v)
        kinds.setdefault(m.group(1) if m and v in plan else v, []).append(v)        # a reading outside the plan stays on its own
    out["reached"] = {}
    for g in ("trained", "held_out"):
        ref = sorted((out["lines"][g][k], k) for k in ("guess", "tweak", "counter", "solver"))
        rows = {}
        for kind, vs in kinds.items():
            x = float(np.mean([out["variants"][v][g]["worked"] for v in vs]))
            at = [k for val, k in ref if x >= val]
            rows[kind] = {"worked": x, "readings": len(vs), "line": at[-1] if at else "below guess"}
        top = max(rows, key=lambda k: rows[k]["worked"]) if rows else None
        out["reached"][g] = {"by_kind": rows, "highest": dict(rows[top], kind=top) if top else None}
    out["rules"] = RULES
    out = _clean(out)

    def f3(x) -> str:
        if x is None or x != x:
            return "  n/a "
        return f"{x:+.3f}" if x == 0 or abs(x) >= 0.0005 else f"{x:+.0e}"      # a bound just above zero must not print as +0.000
    iv = lambda v: (f"{f3(v['estimate'])} ({f3(v['seed_interval'][0])}, {f3(v['seed_interval'][1])}) "
                    f"[{f3(v['world_interval'][0])}, {f3(v['world_interval'][1])}]")
    wide = max([26] + [len(v) + 2 for v in out["variants"]])
    print("\nreference lines on the dev worlds:")
    for g, d in out["lines"].items():
        print(f"  {g:<9}" + "  ".join(f"{k} {v:.3f}" for k, v in d.items()))
    print(f"\n{'variant':<{wide}}{'side':<10}{'well-formed':>12}{'new':>6}{'worked':>8}{'worked|new':>11}{'guess|new':>10}{'evidence diff':>14}{'in new pairs':>13}")
    for v, r in out["variants"].items():
        for g in ("trained", "held_out"):
            x = r[g]
            wn, gn = ("n/a" if x[k] is None else f"{x[k]:.3f}" for k in ("worked_given_new", "guess_given_new"))
            print(f"{v:<{wide}}{g:<10}{x['well_formed']:>12.2f}{x['new']:>6.2f}{x['worked']:>8.3f}{wn:>11}{gn:>10}{x['evidence_difference']:>+14.3f}"
                  f"{f3(x['evidence_difference_new_pairs']):>13}")
    print("\ncontrasts among worlds where both adapters gave a new action: mean of seeds (t interval over seeds) [interval over twin pairs]")
    for c, r in out["contrasts"].items():
        for g in ("trained", "held_out"):
            if g in r:
                s, w = r[g]["both_new"]["by_seeds"], r[g]["both_new"]["by_worlds"]
                print(f"  {c:<54}{g:<10}{f3(s[0])} ({f3(s[1])}, {f3(s[2])}) [{f3(w[1])}, {f3(w[2])}]")
        if "worked" in r:
            s, w = r["among_new_net_of_guess"]["by_seeds"], r["among_new_net_of_guess"]["by_worlds"]
            print(f"  {c:<62}{f3(r['worked']['by_seeds'][0])} raw; among new answers, net of guess {f3(s[0])} ({f3(s[1])}, {f3(s[2])}) "
                  f"[{f3(w[1])}, {f3(w[2])}]; the taught rule itself {f3(r['taught_rule_exact_drop_net_of_guess'])}")
    word = lambda s: "PASS" if s == "pass" else s
    print("\ngates (trained side). Each reading: mean of seeds (t interval over seeds) [interval over twin pairs, which is around the pooled estimate].")
    print("A gate passes when its contrast against format-only AND the adapter's own reading against its null have both intervals above zero.")
    print("'present in every seed': every seed's own twin-pair interval is above zero, the interval over seeds is not. Halved evidence is not a gate.")
    says = {"pass": "PASS (a taught adapter passes both gates)", "not passed": "not passed",
            "two more seeds": "TWO MORE SEEDS (no adapter passes both gates and a gate is present in every seed: PLAN.md section 21)"}
    for tag, gt in out["gates"].items():
        kept = ""
        if gt.get("three_seed_verdict") not in (None, "two more seeds"):
            kept = (" (kept from three seeds: the second stage is only for a model whose verdict was two more seeds; "
                    f"these seeds alone would read '{gt['five_seed_reading']}')")
        print(f"  {tag}: verdict {says[gt['verdict']]}{kept}; first listed {gt['taught_adapter']}: movable {word(gt['movable_status'])}, "
              f"tracks evidence {word(gt['tracks_evidence_status'])}  {gt['note']}")
        for arm, c in gt["each_taught_adapter"].items():
            print(f"    {arm}, seeds {c['seeds']}")
            print(f"      movable: choice among new answers, against format-only {iv(c['movable'])}; against a guess {iv(c['own_choice_minus_guess'])}"
                  f"  -> {word(c['movable_status'])}")
            print(f"      tracks evidence: evidence difference in new pairs, against format-only {iv(c['evidence'])}; its own {iv(c['own_evidence_difference'])}"
                  f"  -> {word(c['tracks_evidence_status'])}")
            print(f"      tracked number (new and worked, all worlds), against format-only {f3(c['worked_rate_minus_format_only_all_worlds'][0])}")
        if gt["format_only"]:
            fo = gt["format_only"]
            print(f"    format-only itself: choice against a guess {iv(fo['choice_minus_guess'])}; evidence difference in new pairs {iv(fo['evidence_difference_new_pairs'])}")
    print("\nhighest reference line reached (worked rate over all worlds, seeds averaged):")
    for g, r in out["reached"].items():
        h = r["highest"]
        if h:
            print(f"  {g:<9}{h['line']} line, by {h['kind']} (worked {h['worked']:.3f}, {h['readings']} reading{'s' if h['readings'] > 1 else ''})")
    if out["not_planned"]:
        print(f"\nreadings that are not part of the plan (shown above, used by no contrast or gate): {', '.join(out['not_planned'])}")
    if out["missing"]:
        print(f"\nNOT COMPLETE: {len(out['missing'])} of {len(planned(cfg))} planned readings are missing: {', '.join(out['missing'][:6])}"
              f"{' ...' if len(out['missing']) > 6 else ''}")
    # Written last, so a file that cannot be replaced never hides the report. summary.json always means a finished run.
    # A second-stage reading (more than three seeds) has a file of its own; the three-seed summary stays on disk.
    _put(cfg.root / f"summary{cfg.label}{'_partial' if out['missing'] else ''}.json", json.dumps(out, indent=1, allow_nan=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "prep", "run", "summary"])
    ap.add_argument("--quick", action="store_true", help="tiny sizes in a separate folder: a smoke test, not a result")
    ap.add_argument("--drop-adapters", action="store_true", help="delete each adapter's weights after its answers are stored (saves disk)")
    ap.add_argument("--partial", action="store_true", help="summary: accept a run that is not finished (exit code 0 with readings missing)")
    ap.add_argument("--seeds", type=int, default=None, help="prep, run, summary: seeds 0..N-1 instead of the planned three. Only for the "
                    "second stage fixed in PLAN.md section 21 (--seeds 5); give it to all three commands")
    a = ap.parse_args()
    if a.cmd == "select":
        return select()
    if a.seeds is not None and (a.quick or a.seeds not in (3, 5)):
        raise SystemExit("--seeds is for the second stage of PLAN.md section 21 only: 5 (or 3, the plan itself). It is not for --quick.")
    cfg = Cfg(a.quick, a.seeds)
    if a.cmd == "run":
        return run(cfg, a.drop_adapters)
    if a.cmd == "prep":
        return prep(cfg)
    out = summary(cfg)
    if out["missing"] and not a.partial:
        raise SystemExit(f"summary: the run is not finished ({len(out['missing'])} planned readings missing). This is not a result; "
                         "pass --partial to look at it anyway.")


if __name__ == "__main__":
    main()
