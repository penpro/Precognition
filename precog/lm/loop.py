"""Multi-round loop: does improvement compound, and does a second model add anything to it?

Rounds 1..K. In every round each model's CURRENT version attempts a fresh pool of problems, a code
checker keeps the solutions whose answer is right, and a new version of each model is LoRA-trained
from its base weights on a fixed number of those verified solutions. The new version then attempts
the next pool. Two arms, run side by side with the same budget:

  self    a model trains only on its own verified solutions (expert iteration, one mind)
  mutual  a model first takes the partner's verified solutions to problems it FAILED itself
          (gap filling: learn what you cannot do from the one who can), then fills up with its own

Both arms pick examples evenly across the 30 task cells, so neither is just drilling easy problems.
What the comparison shows:
  - compounding: does accuracy keep rising from round to round, or stall after one step?
  - the value of the second mind: mutual minus self, per model and per round
  - the pair as a whole: share of test problems that at least one of the two models solves

Selection never looks at an evaluation split; test is only reported. One seed per cell of the design.
Usage:  python -m precog.lm.loop [--rounds 3] [--quick]     (resumable; summary in loop_summary.json)
"""
from __future__ import annotations

import argparse
import json
import math
import random

import numpy as np

from . import tasks
from .round import TAGS, Cfg, _boot_diff, acc, attempts, run_model, train

ARMS = ("self", "mutual")
POOL0 = 2  # round k uses pool POOL0 + k, so pools 1 and 2 of the first experiment are never reused


def _cell(r: dict) -> str:
    return f"{r['family']}-{r['level']}"


def balanced(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Up to n rows, spread evenly over task cells; leftover budget is filled at random."""
    if len(rows) <= n:
        return list(rows)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(_cell(r), []).append(r)
    quota = math.ceil(n / len(tasks.FAMILIES) / len(tasks.LEVELS))
    picked, rest = [], []
    for c in sorted(by):
        rng.shuffle(by[c])
        picked += by[c][:quota]
        rest += by[c][quota:]
    if len(picked) > n:
        return rng.sample(picked, n)
    return picked + rng.sample(rest, min(n - len(picked), len(rest)))


def build_set(arm: str, own: list[dict], partner: list[dict], n: int, rng: random.Random) -> tuple[list[dict], dict]:
    """own / partner: all attempts (verified or not) on the same pool by the two current versions."""
    own_ok = [r for r in own if r["ok"]]
    if arm == "self":
        chosen = balanced(own_ok, n, rng)
        return chosen, {"from_partner_gap": 0, "from_own": len(chosen)}
    failed = {r["q"] for r in own if not r["ok"]}
    gap = balanced([r for r in partner if r["ok"] and r["q"] in failed], n, rng)
    fill = balanced(own_ok, n - len(gap), rng) if len(gap) < n else []
    return gap + fill, {"from_partner_gap": len(gap), "from_own": len(fill)}


def run(cfg: Cfg, rounds: int) -> dict:
    cur = {arm: {t: None for t in TAGS} for arm in ARMS}  # current variant name per arm and model
    for t in TAGS:
        run_model(cfg, t, None, splits=("dev", "test"), pools=(POOL0 + 1,))
    log = []
    for k in range(1, rounds + 1):
        pid = POOL0 + k
        nxt = {}
        for arm in ARMS:
            att = {t: attempts(cfg, t, cur[arm][t], pid) for t in TAGS}
            for S in TAGS:
                T = [t for t in TAGS if t != S][0]
                name = f"loop_{arm}_{S}_k{k}"
                chosen, comp = build_set(arm, att[S], att[T], cfg.n_train, random.Random(9000 + k))
                cells = {}
                for r in chosen:
                    cells[_cell(r)] = cells.get(_cell(r), 0) + 1
                meta = {"round": k, "arm": arm, "student": S, "pool": pid, "n": len(chosen), **comp,
                        "teacher_versions": {t: cur[arm][t] or "base" for t in TAGS},
                        "own_verified_rate": round(float(np.mean([r["ok"] for r in att[S]])), 4),
                        "cells_covered": len(cells), "min_per_cell": min(cells.values()) if cells else 0}
                train(cfg, S, name, [(r["q"], r["out"]) for r in chosen], seed=0, meta=meta)
                log.append(dict(meta, name=name))
                nxt[(arm, S)] = name
        for arm in ARMS:
            for S in TAGS:
                # one model load does this version's evaluation and its attempts on the next round's pool
                run_model(cfg, S, nxt[(arm, S)], splits=("dev", "test"), pools=(pid + 1,) if k < rounds else ())
                cur[arm][S] = nxt[(arm, S)]
    return summary(cfg, rounds, log)


def summary(cfg: Cfg, rounds: int, log: list[dict] | None = None) -> dict:
    def corr(tag, variant):
        return np.array(acc(cfg, tag, variant, "test")["correct"], float)

    out = {"rounds": rounds, "n_train": cfg.n_train, "pool_per_cell": cfg.pool_per_cell, "test_acc": {}, "by_round": {},
           "trainsets": log or []}
    base = {t: corr(t, None) for t in TAGS}
    hard = {t: [c for c, v in acc(cfg, t, None, "test")["by_cell"].items() if v <= 0.2] for t in TAGS}
    out["hard_cells_at_start"] = hard
    for arm in ARMS:
        for t in TAGS:
            out["test_acc"][f"{arm}:{t}"] = [round(float(base[t].mean()), 4)] + [
                round(float(corr(t, f"loop_{arm}_{t}_k{k}").mean()), 4) for k in range(1, rounds + 1)]
            out["test_acc"][f"{arm}:{t}:hard_cells"] = [
                round(float(np.mean([acc(cfg, t, v, "test")["by_cell"][c] for c in hard[t]])), 4) if hard[t] else None
                for v in [None] + [f"loop_{arm}_{t}_k{k}" for k in range(1, rounds + 1)]]
        out["test_acc"][f"{arm}:either_model"] = [round(float(np.maximum(*[base[t] for t in TAGS]).mean()), 4)] + [
            round(float(np.maximum(*[corr(t, f"loop_{arm}_{t}_k{k}") for t in TAGS]).mean()), 4) for k in range(1, rounds + 1)]
    for k in range(1, rounds + 1):
        R = {}
        for t in TAGS:
            m, s = corr(t, f"loop_mutual_{t}_k{k}"), corr(t, f"loop_self_{t}_k{k}")
            R[f"{t}: mutual minus self"] = _boot_diff(m, s)
            R[f"{t}: mutual minus base"] = _boot_diff(m, base[t])
            R[f"{t}: self minus base"] = _boot_diff(s, base[t])
            if k > 1:
                for arm, x in (("mutual", m), ("self", s)):
                    R[f"{t}: {arm} round {k} minus round {k - 1}"] = _boot_diff(x, corr(t, f"loop_{arm}_{t}_k{k - 1}"))
        em = np.maximum(*[corr(t, f"loop_mutual_{t}_k{k}") for t in TAGS])
        es = np.maximum(*[corr(t, f"loop_self_{t}_k{k}") for t in TAGS])
        R["either model: mutual minus self"] = _boot_diff(em, es)
        out["by_round"][str(k)] = R
    (cfg.root / "loop_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="precog.lm.loop")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(run(Cfg(a.quick), a.rounds), indent=1))


if __name__ == "__main__":
    main()
