"""A population of five: peers examine each other, the weakest is replaced by a child of the top two.

Slots hold individuals: a base model plus (usually) an adapter. Each generation:
  1. exam     every living individual has answered the same arena problems. An arena problem counts
              for individual j only if at least one OTHER living individual solved it: peers can only
              "ask" what one of them can answer. j's score is its accuracy on those problems.
  2. death    the lowest score leaves the population.
  3. birth    the top two attempt a fresh pool of problems. The child takes the body (base weights) of
              one parent at random and is trained on verified solutions from both: first the other
              parent's solutions to problems its own-body parent failed, then that parent's own work.
              Inheritance is by verified knowledge only; no adapter weights are copied.
  4. the child sits the arena and joins.

Control arm "drift": identical, but the one who dies and the two parents are drawn at random. Any gain
that drift shows too is the effect of repeated training, not of selection.

Tracked per generation, on the test split (never used for any decision):
  mean and best accuracy, accuracy of the population as a whole (solved by at least one member),
  diversity (how often two members differ on whether they solve an arena problem), and which bodies survive.
The arena is a pool of generated problems, not dev or test, so selection cannot leak into the report.

Everything is cached and every decision is deterministic given the cache, so rerunning resumes.
Usage:  python -m precog.lm.population [--generations 10] [--arm select|drift|both] [--quick]
"""
from __future__ import annotations

import argparse
import itertools
import json
import random

import numpy as np

from .. import config
from . import tasks
from .loop import build_set
from .round import TAGS, Cfg, acc, attempts, run_model, train

SLOTS = 5
ARENA = 20      # pool id of the exam
FOUNDER0 = 20   # founders use pools 21..23; generation g uses pool 23 + g


class PopCfg(Cfg):
    def __init__(self, quick: bool):
        super().__init__(quick)
        self.root = config.DATA / ("lm_pop_quick" if quick else "lm_pop")
        self.pool_per_cell = 6 if quick else 50   # 1,500 problems per pool: a generation must stay cheap
        self.n_train = 40 if quick else 600
        for d in ("evals", "attempts", "adapters", "trainsets"):
            (self.root / d).mkdir(parents=True, exist_ok=True)


def ind(base: str, variant: str | None = None, parents=(), born: int = -1) -> dict:
    return {"id": variant or f"{base}:base", "base": base, "variant": variant, "parents": list(parents), "born": born}


def arena_ok(cfg: Cfg, i: dict) -> np.ndarray:
    return np.array([r["ok"] for r in attempts(cfg, i["base"], i["variant"], ARENA)], bool)


def peer_scores(oks: list[np.ndarray]) -> list[float]:
    """Accuracy of each member on the problems that at least one other member solved."""
    out = []
    for j, ok in enumerate(oks):
        asked = np.any([o for k, o in enumerate(oks) if k != j], axis=0)
        out.append(float(ok[asked].mean()) if asked.any() else 0.0)
    return out


def diversity(oks: list[np.ndarray]) -> float:
    return float(np.mean([(a != b).mean() for a, b in itertools.combinations(oks, 2)]))


def birth(cfg: Cfg, name: str, p1: dict, p2: dict, pool_id: int, rng: random.Random, born: int, seed: int,
          body: dict | None = None) -> dict:
    """Child of p1 and p2. Returns the individual; trains and examines it if not cached."""
    body = body or rng.choice([p1, p2])
    other = p2 if body is p1 else p1
    for p in (p1, p2):
        run_model(cfg, p["base"], p["variant"], pools=(pool_id,))
    own = attempts(cfg, body["base"], body["variant"], pool_id)
    par = attempts(cfg, other["base"], other["variant"], pool_id)
    chosen, comp = build_set("mutual", own, par, cfg.n_train, rng)
    meta = {"born": born, "body": body["base"], "body_parent": body["id"], "other_parent": other["id"], "pool": pool_id,
            "n": len(chosen), **comp}
    train(cfg, body["base"], name, [(r["q"], r["out"]) for r in chosen], seed=seed, meta=meta)
    run_model(cfg, body["base"], name, splits=("dev", "test"), pools=(ARENA,))
    return ind(body["base"], name, (p1["id"], p2["id"]), born)


def founders(cfg: Cfg) -> list[dict]:
    """Two base models and three first children of them. Shared by both arms."""
    b = {t: ind(t) for t in TAGS}
    for t in TAGS:
        run_model(cfg, t, None, splits=("dev", "test"), pools=(ARENA,))
    a, c = TAGS
    pop = [b[a], b[c]]
    for k, (p1, p2) in enumerate(((b[a], b[c]), (b[c], b[a]), (b[a], b[c]))):
        # the first two founders get one body each; the third is a coin flip
        pop.append(birth(cfg, f"pop_f{k}", p1, p2, FOUNDER0 + 1 + k, random.Random(500 + k), born=0, seed=k,
                         body=p1 if k < 2 else None))
    return pop


def snapshot(cfg: Cfg, pop: list[dict]) -> dict:
    oks = [arena_ok(cfg, i) for i in pop]
    test = [np.array(acc(cfg, i["base"], i["variant"], "test")["correct"], float) for i in pop]
    return {"members": [i["id"] for i in pop], "bodies": {t: sum(i["base"] == t for i in pop) for t in TAGS},
            "peer_score": [round(s, 4) for s in peer_scores(oks)],
            "arena_acc": [round(float(o.mean()), 4) for o in oks],
            "test_acc": [round(float(t.mean()), 4) for t in test],
            "test_mean": round(float(np.mean([t.mean() for t in test])), 4),
            "test_best": round(float(max(t.mean() for t in test)), 4),
            "test_any_member": round(float(np.max(test, axis=0).mean()), 4),
            "arena_any_member": round(float(np.any(oks, axis=0).mean()), 4),
            "diversity": round(diversity(oks), 4)}


def choose(arm: str, scores: list[float], rng: random.Random) -> tuple[int, int, int]:
    """(index that dies, first parent, second parent)."""
    order = sorted(range(len(scores)), key=lambda j: (-scores[j], j))
    if arm == "select":
        return order[-1], order[0], order[1]
    dies = rng.randrange(len(scores))
    p1, p2 = rng.sample([j for j in range(len(scores)) if j != dies], 2)
    return dies, p1, p2


def evolve(cfg: Cfg, arm: str, generations: int) -> dict:
    pop = founders(cfg)
    hist = [dict(snapshot(cfg, pop), generation=0)]
    print(f"[{arm}] gen 0: mean {hist[0]['test_mean']} best {hist[0]['test_best']} any {hist[0]['test_any_member']}", flush=True)
    for g in range(1, generations + 1):
        rng = random.Random(7000 + g + (0 if arm == "select" else 100_000))
        scores = peer_scores([arena_ok(cfg, i) for i in pop])
        dies, a, b = choose(arm, scores, rng)
        child = birth(cfg, f"pop_{arm}_g{g}", pop[a], pop[b], FOUNDER0 + 3 + g, rng, born=g, seed=g)
        event = {"died": pop[dies]["id"], "parents": [pop[a]["id"], pop[b]["id"]], "child": child["id"], "child_body": child["base"],
                 "child_test_acc": round(acc(cfg, child["base"], child["variant"], "test")["acc"], 4)}
        pop = [i for j, i in enumerate(pop) if j != dies] + [child]
        hist.append(dict(snapshot(cfg, pop), generation=g, **event))
        print(f"[{arm}] gen {g}: died {event['died']}  child {event['child_test_acc']}  mean {hist[-1]['test_mean']} "
              f"best {hist[-1]['test_best']} any {hist[-1]['test_any_member']} div {hist[-1]['diversity']} "
              f"bodies {hist[-1]['bodies']}", flush=True)
        (cfg.root / f"pop_{arm}.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    return {"arm": arm, "history": hist}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="precog.lm.population")
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--arm", choices=["select", "drift", "both"], default="both")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    cfg = PopCfg(a.quick)
    out = {arm: evolve(cfg, arm, a.generations) for arm in (("select", "drift") if a.arm == "both" else (a.arm,))}
    (cfg.root / "pop_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: [{x: h[x] for x in ("generation", "test_mean", "test_best", "test_any_member", "diversity", "bodies")}
                          for h in v["history"]] for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
