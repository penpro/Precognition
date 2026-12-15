"""Planted learners for collective.py: the real pipeline with stand-ins for the GPU workers. CPU only, never a result.

Used for two things: to know, before any GPU hour, how often the preregistered reading would find an effect of a given size
(`power`), and by the tests, where what each member can do is planted and the reading must land on it.

A planted member solves problem q when its skill in q's cell exceeds a hidden difficulty, which is part shared by everyone,
part shared by members of one body, part its own. The three weights are fitted to the stored answers of 13 November (Qwen and
SmolLM2 disagree on 0.249 of exam problems; two children of one body on 0.084 to 0.096). Base skills are the two base models'
measured accuracy per cell. A child gains in a cell with the examples it saw there; `gap` examples (problems its body fails)
teach more than `own` ones. The gains are chosen so that the planted founders and groups look like November's.

  python -m precog.lm.collective_sim look             planted founders and arms beside November's numbers
  python -m precog.lm.collective_sim power [--reps K] [--procs P]
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import re
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np

from . import collective as C
from . import collective_read as R
from . import collective_worker, tasks, worker, worker3

N01 = NormalDist()
# accuracy of the two base models per cell on the 600 test problems of Part III (../data/lm_pop/evals), levels 1-3
BASE = {"qwen": dict(add=(1.0, .95, .95), sub=(.95, .8, .75), mul=(.85, .85, .35), mod=(.95, .7, .15), sort=(.95, .9, .55),
                     count=(.45, .5, .4), reverse=(.05, 0, 0), linear=(1.0, 1.0, .85), binary=(.65, .1, 0), word=(1.0, 1.0, .9)),
        "smol": dict(add=(1.0, .8, .65), sub=(1.0, .95, .7), mul=(.95, .35, .45), mod=(.85, .3, 0), sort=(.9, .45, 0),
                     count=(.15, .2, .55), reverse=(.05, 0, 0), linear=(1.0, 1.0, .7), binary=(.25, 0, 0), word=(1.0, .65, .25))}
DEFAULT = dict(w_all=0.70, w_body=0.63, own=dict(qwen=0.05, smol=0.15), gap=dict(qwen=0.35, smol=0.55), noise=0.15, retry=0.80, heat=0.15)


def normal(*key) -> float:
    h = int.from_bytes(hashlib.blake2b("|".join(map(str, key)).encode(), digest_size=8).digest(), "big")
    return N01.inv_cdf((h + 0.5) / 2 ** 64)


class Planted:
    """Stands in for collective_worker.generate, worker.train and worker3.tokens. `world` varies the hidden draws between repetitions."""

    def __init__(self, world=0, **kw):
        self.world, self.k = world, {**DEFAULT, **kw}
        self.item: dict[str, dict] = {}
        self.skill = {f"{t}-base": {(f, lv): N01.inv_cdf(min(.985, max(.004, p))) for f, v in fam.items() for lv, p in zip((1, 2, 3), v)}
                      for t, fam in BASE.items()}
        self.w_own = math.sqrt(1 - self.k["w_all"] ** 2 - self.k["w_body"] ** 2)
        self.calls: list[tuple] = []
        self._make = tasks._make

    def make(self, *a, **kw):
        items = self._make(*a, **kw)
        self.item.update({it["q"]: it for it in items})
        return items

    def solves(self, mid: str, q: str, sample: dict | None = None) -> bool:
        it, k = self.item[q], self.k
        own = normal(self.world, "own", mid, q)
        s = self.skill[mid][(it["family"], it["level"])]
        if sample:
            own = k["retry"] * own + math.sqrt(1 - k["retry"] ** 2) * normal(self.world, "try", mid, q, sample["seed"])
            s -= k["heat"] * sample["temperature"]
        return s > k["w_all"] * normal(self.world, "all", q) + k["w_body"] * normal(self.world, mid.split("-")[0], q) + self.w_own * own

    def generate(self, tag, questions, adapter=None, max_new_tokens=300, sample=None, bs=32):
        mid = Path(adapter).name if adapter else f"{tag}-base"
        assert mid.startswith(tag + "-")
        self.calls.append(("gen", mid, len(questions), bool(sample)))
        out = []
        for q in questions:
            a = self.item[q]["a"]
            if self.solves(mid, q, sample):
                out.append(a if normal("bare", mid, q) < -0.7 else f"First we work through the parts of it.\nAnswer: {a}")
            else:
                out.append("First we work through the parts of it.\nAnswer: none")
        return out

    def train(self, tag, examples, out_dir, seed, epochs, damage=None):
        mid, k = Path(out_dir).name, self.k
        seen: dict = {}
        for q, _ in examples:
            c = (self.item[q]["family"], self.item[q]["level"])
            n = seen.setdefault(c, [0, 0])
            n[0 if self.solves(f"{tag}-base", q) else 1] += 1
        quota = max(1.0, len(examples) / 30)
        self.skill[mid] = {c: s + k["own"][tag] * min(1, seen.get(c, (0, 0))[0] / quota) + k["gap"][tag] * min(1, seen.get(c, (0, 0))[1] / quota)
                           + k["noise"] * normal(self.world, "noise", mid, c) for c, s in self.skill[f"{tag}-base"].items()}
        self.calls.append(("train", mid, len(examples)))
        info = {"seconds": 0, "n_examples": len(examples)}
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "train_info.json").write_text(json.dumps(info))
        return info

    def tokens(self, tag, pad=(), count=(), prefix=(), prompts=()):
        return {"count": [len(re.findall(r"\w+", t)) for t in count]}

    @contextlib.contextmanager
    def installed(self):
        saved = (collective_worker.generate, worker.train, worker3.tokens, tasks._make)
        collective_worker.generate, worker.train, worker3.tokens, tasks._make = self.generate, self.train, self.tokens, self.make
        try:
            yield self
        finally:
            collective_worker.generate, worker.train, worker3.tokens, tasks._make = saved


def rep(args) -> dict:
    """One planted run through the real pipeline (its own hidden draws and its own run number, so its own problems)."""
    k, kw, sizes = args
    td = Path(tempfile.mkdtemp(prefix="collective_sim_"))
    try:
        p = Planted(world=k, **kw)
        with p.installed(), contextlib.redirect_stdout(io.StringIO()):
            return R.run_numbers(C.one_run(C.Study(td, 1, sizes), k % 300))
    finally:
        shutil.rmtree(td, ignore_errors=True)


SCENES = {
    "as fitted": {},
    "nothing is learned (training only adds noise)": dict(own=dict(qwen=0, smol=0), gap=dict(qwen=0, smol=0)),
    "one mind could do it all (bodies fail the same problems)": dict(w_all=0.966, w_body=0.0),
    "one mind's retries vary as much as two siblings do": dict(retry=0.0, heat=0.0),
    "weak teaching": dict(gap=dict(qwen=0.15, smol=0.25)),
    "strong teaching": dict(gap=dict(qwen=0.8, smol=1.1)),
}


def chance(x: np.ndarray, n: int, draws: int = 4000, seed: int = 0) -> tuple[float, float]:
    """How often a study of n runs, drawn from these simulated runs, ends as 'shown' and as 'reversed'."""
    g = np.random.default_rng(seed)
    s = x[g.integers(0, len(x), (draws, n))]
    h = R.T975[n - 1] * s.std(axis=1, ddof=1) / n ** 0.5
    return float((s.mean(axis=1) - h > 0).mean()), float((s.mean(axis=1) + h < 0).mean())


def power(reps: int, procs: int, sizes: dict | None = None) -> dict:
    out = {}
    with ProcessPoolExecutor(procs) as ex:
        for name, kw in SCENES.items():
            xs = list(ex.map(rep, [(k, kw, sizes or C.FULL) for k in range(reps)], chunksize=2))
            d = out[name] = {"founders_group": float(np.mean([x["founders"]["group"] for x in xs])),
                             "arms": {a: {f: float(np.mean([x["arms"][a][f] for x in xs])) for f in ("group", "mean_member", "best_member",
                                      "best_member_five_tries", "diversity", "new_since_founders", "lost_since_founders")} |
                                      {"all_one_body": float(np.mean([max(x["arms"][a]["bodies"].values()) == 5 for x in xs]))} for a in C.ARMS}}
            print(f"\n{name} ({reps} planted runs): founders' group {d['founders_group']:.3f}")
            for a, v in d["arms"].items():
                print(f"   {a:6} group {v['group']:.3f}  mean {v['mean_member']:.3f}  best {v['best_member']:.3f}  best x5 {v['best_member_five_tries']:.3f}"
                      f"  differ {v['diversity']:.3f}  new {v['new_since_founders']:.0f} lost {v['lost_since_founders']:.0f}  one body {v['all_one_body']:.2f}")
            both = np.array([[y[g] for g in "XEC"] for y in xs])
            g0 = np.random.default_rng(0)
            for n in (3, 4, 5, 6, 8):
                s = both[g0.integers(0, len(both), (4000, n))]
                low = s.mean(axis=1) - R.T975[n - 1] * s.std(axis=1, ddof=1) / n ** 0.5
                d.setdefault("verdict", {})[n] = float((low > 0).all(axis=1).mean())
            print("   VERDICT shown with n runs: " + "  ".join(f"{n}: {v:.2f}" for n, v in d["verdict"].items()))
            for g in R.GATES:
                x = np.array([y[g] for y in xs])
                d[g] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "shown": {n: chance(x, n) for n in (3, 4, 5, 6, 8)}}
                print(f"   {g} {x.mean():+.4f} sd {x.std(ddof=1):.4f}  shown/reversed with n runs: " +
                      "  ".join(f"{n}: {a:.2f}/{b:.2f}" for n, (a, b) in d[g]["shown"].items()), flush=True)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="precog.lm.collective_sim")
    ap.add_argument("cmd", choices=("look", "power"))
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--gens", type=int, default=C.FULL["gens"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "look":
        print(json.dumps(rep((0, {}, C.FULL)), indent=1))
        return
    d = power(a.reps, a.procs, dict(C.FULL, gens=a.gens))
    if a.out:
        Path(a.out).write_text(json.dumps(d, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
