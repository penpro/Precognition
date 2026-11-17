"""Two-model improvement loop: rounds, controls and the level-2 test.

Channel of improvement: training data only. A teacher solves fresh problems with worked reasoning; a
code checker keeps the solutions whose final answer is right; the student is LoRA-trained on them
at a fixed budget. Nothing else passes between the models, and neither sees any evaluation item.

  r0  baselines: each base model on dev and test, and its attempts on problem pool 1
  r1  first exchange. For each student S with partner T, four trainings on the SAME number of examples:
        partner             T's verified worked solutions
        gt_same             the same problems with only the ground-truth answer (no teacher reasoning)
        self                S's own verified worked solutions (self-training control)
        partner_unverified  T's solutions without the checker (value of verification)
  r2  level-2 test ("better at improving each other"). Each model's best r1 variant (chosen on dev)
      becomes teacher T1. T0 and T1 both attempt fresh pool 2; the base student is trained on each
      teacher's verified solutions, 3 training seeds each. If T1 teaches better than T0 at equal
      budget, the improvement made the model a better improver.
  summary  one JSON with accuracies on test, teacher yields, seed spread and paired intervals.

Selection uses dev, reporting uses test, and the "final" split is never read here.
Usage:  python -m precog.lm.round r0|r1|r2|r3|summary [--quick]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .. import config
from . import tasks
from . import MODELS, worker

TAGS = list(MODELS)


class Cfg:
    def __init__(self, quick: bool):
        self.root = config.DATA / ("lm_quick" if quick else "lm")
        self.eval_per_cell = 2 if quick else 20
        self.pool_per_cell = 6 if quick else 150
        self.n_train = 40 if quick else 1200
        self.epochs = 1 if quick else 3
        self.seeds = (0,) if quick else (0, 1, 2)
        for d in ("evals", "attempts", "adapters", "trainsets"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.sets = tasks.eval_sets(self.eval_per_cell)


def _jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _adapter(cfg: Cfg, name: str | None):
    return None if name is None else cfg.root / "adapters" / name


def run_model(cfg: Cfg, tag: str, variant: str | None, splits=(), pools=()) -> None:
    """Load one model variant once and do every evaluation / attempt run still missing for it."""
    v = variant or "base"
    todo_e = [s for s in splits if not (cfg.root / "evals" / f"{tag}__{v}__{s}.json").exists()]
    todo_p = [p for p in pools if not (cfg.root / "attempts" / f"{tag}__{v}__pool{p}.jsonl").exists()]
    if not todo_e and not todo_p:
        return
    # one worker process answers everything this variant still owes, then exits and frees the GPU
    jobs = [("e", s, cfg.sets[s]) for s in todo_e] + [("p", p, tasks.pool(p, cfg.pool_per_cell)) for p in todo_p]
    flat = worker.generate(tag, [it["q"] for _, _, items in jobs for it in items], _adapter(cfg, variant))
    got, k = {}, 0
    for kind, key, items in jobs:
        got[(kind, key)] = flat[k:k + len(items)]
        k += len(items)
    for s in todo_e:
        items = cfg.sets[s]
        outs = got[("e", s)]
        ok = [bool(tasks.correct(it, o)) for it, o in zip(items, outs)]
        cells = {}
        for it, c in zip(items, ok):
            cells.setdefault(f"{it['family']}-{it['level']}", []).append(c)
        res = {"model": tag, "variant": v, "split": s, "n": len(items), "acc": float(np.mean(ok)),
               "by_cell": {k: float(np.mean(c)) for k, c in cells.items()}, "correct": ok,
               "no_answer": float(np.mean([tasks.extract(o) is None for o in outs]))}
        (cfg.root / "evals" / f"{tag}__{v}__{s}.json").write_text(json.dumps(res), encoding="utf-8")
        print(f"eval {tag}/{v}/{s}: acc={res['acc']:.3f} no_answer={res['no_answer']:.3f}", flush=True)
    for p in todo_p:
        items = tasks.pool(p, cfg.pool_per_cell)
        outs = got[("p", p)]
        rows = [dict(it, out=o, ok=bool(tasks.correct(it, o))) for it, o in zip(items, outs)]
        (cfg.root / "attempts" / f"{tag}__{v}__pool{p}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(f"attempts {tag}/{v}/pool{p}: verified {sum(r['ok'] for r in rows)}/{len(rows)}", flush=True)


def attempts(cfg: Cfg, tag: str, variant: str | None, p: int) -> list[dict]:
    return _jl(cfg.root / "attempts" / f"{tag}__{variant or 'base'}__pool{p}.jsonl")


def train(cfg: Cfg, student: str, name: str, examples: list[tuple[str, str]], seed: int, meta: dict) -> None:
    out = cfg.root / "adapters" / name
    if (out / "train_info.json").exists():
        return
    (cfg.root / "trainsets" / f"{name}.json").write_text(json.dumps({"meta": meta, "examples": examples}), encoding="utf-8")
    info = worker.train(student, examples, out, seed=seed, epochs=cfg.epochs)
    print(f"train {name}: n={info['n_examples']} steps={info['steps']} loss {info['loss_first']}->{info['loss_last']} "
          f"{info['seconds']}s", flush=True)


def acc(cfg: Cfg, tag: str, variant: str | None, split: str) -> dict:
    return json.loads((cfg.root / "evals" / f"{tag}__{variant or 'base'}__{split}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- stages
def r0(cfg: Cfg) -> None:
    for tag in TAGS:
        run_model(cfg, tag, None, splits=("dev", "test"), pools=(1,))


def _n(cfg: Cfg, *sets) -> int:
    return min([cfg.n_train] + [len(s) for s in sets])


def r1(cfg: Cfg) -> None:
    r0(cfg)
    att = {t: attempts(cfg, t, None, 1) for t in TAGS}
    ok = {t: [r for r in att[t] if r["ok"]] for t in TAGS}
    n = _n(cfg, *ok.values())
    for S in TAGS:
        T = [t for t in TAGS if t != S][0]
        rng = random.Random(1234)
        partner = rng.sample(ok[T], n)
        sets = {
            "partner": [(r["q"], r["out"]) for r in partner],
            "gt_same": [(r["q"], f"Answer: {r['a']}") for r in partner],
            "self": [(r["q"], r["out"]) for r in rng.sample(ok[S], n)],
            "partner_unverified": [(r["q"], r["out"]) for r in rng.sample(att[T], n)],
        }
        for cond, ex in sets.items():
            for seed in cfg.seeds:
                train(cfg, S, f"r1_{S}_{cond}_s{seed}", ex, seed, {"round": 1, "student": S, "teacher": T, "cond": cond, "n": n})
        for cond in sets:
            for seed in cfg.seeds:
                run_model(cfg, S, f"r1_{S}_{cond}_s{seed}", splits=("dev", "test"))


def best_r1(cfg: Cfg, tag: str) -> str | None:
    """Best round-1 variant by DEV accuracy; None (the base model) if nothing beat the base on dev."""
    cands = sorted(p.name for p in (cfg.root / "adapters").glob(f"r1_{tag}_*_s0"))
    best, best_acc = None, acc(cfg, tag, None, "dev")["acc"]
    for c in cands:
        a = acc(cfg, tag, c, "dev")["acc"]
        if a > best_acc:
            best, best_acc = c, a
    return best


def r2(cfg: Cfg) -> None:
    r1(cfg)
    t1 = {t: best_r1(cfg, t) for t in TAGS}
    (cfg.root / "r2_teachers.json").write_text(json.dumps(t1, indent=1), encoding="utf-8")
    for t in TAGS:
        run_model(cfg, t, None, pools=(2,))
        if t1[t]:
            run_model(cfg, t, t1[t], pools=(2,))
    ok = {}
    for t in TAGS:
        ok[(t, 0)] = [r for r in attempts(cfg, t, None, 2) if r["ok"]]
        ok[(t, 1)] = [r for r in attempts(cfg, t, t1[t], 2) if r["ok"]] if t1[t] else None
    n = _n(cfg, *[v for v in ok.values() if v is not None])
    for S in TAGS:
        T = [t for t in TAGS if t != S][0]
        for gen in (0, 1):
            if ok[(T, gen)] is None:
                continue
            ex = [(r["q"], r["out"]) for r in random.Random(4321).sample(ok[(T, gen)], n)]
            for seed in cfg.seeds:
                name = f"r2_{S}_from_{T}{gen}_s{seed}"
                train(cfg, S, name, ex, seed, {"round": 2, "student": S, "teacher": T, "teacher_gen": gen,
                                               "teacher_variant": t1[T] if gen else "base", "n": n})
                run_model(cfg, S, name, splits=("dev", "test"))


R3_TEACHERS = {"p1": "r1_{T}_partner_s1", "p2": "r1_{T}_partner_s2", "self": "r1_{T}_self_s0"}


def r3(cfg: Cfg) -> None:
    """Follow-ups to the level-2 test, same pool 2 and same budget as r2:
      p1, p2  the taught teacher from the other two training seeds (is the r2 result teacher-seed noise?)
      self    a teacher that was trained on its OWN verified work instead of the partner's
              (does being taught by the other model matter, or does any fine-tuning make a better teacher?)"""
    r2(cfg)
    for S in TAGS:
        T = [t for t in TAGS if t != S][0]
        n = json.loads((cfg.root / "trainsets" / f"r2_{S}_from_{T}0_s0.json").read_text(encoding="utf-8"))["meta"]["n"]
        for key, pat in R3_TEACHERS.items():
            variant = pat.format(T=T)
            run_model(cfg, T, variant, pools=(2,))
            ok = [r for r in attempts(cfg, T, variant, 2) if r["ok"]]
            ex = [(r["q"], r["out"]) for r in random.Random(4321).sample(ok, min(n, len(ok)))]
            for seed in (cfg.seeds if key == "self" else cfg.seeds[:1]):
                name = f"r3_{S}_from_{T}-{key}_s{seed}"
                train(cfg, S, name, ex, seed, {"round": 3, "student": S, "teacher": T, "teacher_variant": variant, "n": len(ex)})
                run_model(cfg, S, name, splits=("dev", "test"))


def _boot_diff(a: np.ndarray, b: np.ndarray, n=5000, seed=0) -> list[float]:
    """Paired item-bootstrap interval for mean(a) - mean(b); a, b are per-item scores on the same items."""
    rng = np.random.default_rng(seed)
    d = a - b
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def summary(cfg: Cfg) -> dict:
    out = {"config": {"eval_items": len(cfg.sets["test"]), "pool_per_cell": cfg.pool_per_cell, "n_train_cap": cfg.n_train,
                      "epochs": cfg.epochs, "seeds": list(cfg.seeds)}, "models": MODELS, "base": {}, "r1": {}, "r2": {}}
    for t in TAGS:
        out["base"][t] = {s: round(acc(cfg, t, None, s)["acc"], 4) for s in ("dev", "test")}
        p = cfg.root / "attempts" / f"{t}__base__pool1.jsonl"
        if p.exists():
            rows = _jl(p)
            out["base"][t]["pool1_verified"] = round(float(np.mean([r["ok"] for r in rows])), 4)
    for S in TAGS:
        base = np.array(acc(cfg, S, None, "test")["correct"], float)
        for cond in ("partner", "gt_same", "self", "partner_unverified"):
            runs = sorted((cfg.root / "evals").glob(f"{S}__r1_{S}_{cond}_s*__test.json"))
            if not runs:
                continue
            per = np.array([json.loads(p.read_text())["correct"] for p in runs], float)
            out["r1"][f"{S}:{cond}"] = {"test_acc_by_seed": [round(float(x), 4) for x in per.mean(1)],
                                        "dev_acc_by_seed": [round(acc(cfg, S, p.name.split("__")[1], "dev")["acc"], 4) for p in runs],
                                        "minus_base": _boot_diff(per.mean(0), base)}
        if f"{S}:partner" in out["r1"]:
            g = lambda c: np.array([json.loads(p.read_text())["correct"] for p in
                                    sorted((cfg.root / "evals").glob(f"{S}__r1_{S}_{c}_s*__test.json"))], float).mean(0)
            for other in ("gt_same", "self", "partner_unverified"):
                if f"{S}:{other}" in out["r1"]:
                    out["r1"][f"{S}:partner_minus_{other}"] = _boot_diff(g("partner"), g(other))
    tfile = cfg.root / "r2_teachers.json"
    if tfile.exists():
        t1 = json.loads(tfile.read_text())
        out["r2"]["teachers"] = t1
        for S in TAGS:
            T = [t for t in TAGS if t != S][0]
            per = {}
            for gen in (0, 1):
                runs = sorted((cfg.root / "evals").glob(f"{S}__r2_{S}_from_{T}{gen}_s*__test.json"))
                if runs:
                    per[gen] = np.array([json.loads(p.read_text())["correct"] for p in runs], float)
                    v = "base" if gen == 0 else t1[T]
                    rows = _jl(cfg.root / "attempts" / f"{T}__{v}__pool2.jsonl")
                    out["r2"][f"{S}_taught_by_{T}{gen}"] = {
                        "test_acc_by_seed": [round(float(x), 4) for x in per[gen].mean(1)],
                        "teacher_variant": v, "teacher_pool2_verified": round(float(np.mean([r["ok"] for r in rows])), 4)}
            if 0 in per and 1 in per:
                # the level-2 number: improved teacher minus original teacher, same student, same budget
                out["r2"][f"LEVEL2 {S}: taught by {T}1 minus taught by {T}0"] = _boot_diff(per[1].mean(0), per[0].mean(0))
    out["r3"] = {}
    for S in TAGS:
        T = [t for t in TAGS if t != S][0]
        ld = lambda pat: np.array([json.loads(p.read_text())["correct"] for p in sorted((cfg.root / "evals").glob(pat))], float)
        g0, g1 = ld(f"{S}__r2_{S}_from_{T}0_s*__test.json"), ld(f"{S}__r2_{S}_from_{T}1_s*__test.json")
        got = {}
        for key, pat in R3_TEACHERS.items():
            per = ld(f"{S}__r3_{S}_from_{T}-{key}_s*__test.json")
            if not len(per):
                continue
            got[key] = per
            ap = cfg.root / "attempts" / f"{T}__{pat.format(T=T)}__pool2.jsonl"
            out["r3"][f"{S}_taught_by_{T}-{key}"] = {
                "test_acc_by_seed": [round(float(x), 4) for x in per.mean(1)], "teacher_variant": pat.format(T=T),
                "teacher_pool2_verified": round(float(np.mean([r["ok"] for r in _jl(ap)])), 4)}
        if len(g0) and len(g1) and "p1" in got and "p2" in got:
            # three taught teachers (one per teacher seed), one student seed each, against the untaught teacher
            three = np.stack([g1[0], got["p1"][0], got["p2"][0]])
            out["r3"][f"LEVEL2 {S}: three taught-teacher seeds minus untaught"] = _boot_diff(three.mean(0), g0.mean(0))
            out["r3"][f"{S}: taught-teacher test acc by teacher seed"] = [round(float(x), 4) for x in three.mean(1)]
        if len(g0) and len(g1) and "self" in got:
            out["r3"][f"{S}: self-trained teacher minus untaught"] = _boot_diff(got["self"].mean(0), g0.mean(0))
            out["r3"][f"{S}: partner-taught teacher minus self-trained teacher"] = _boot_diff(g1.mean(0), got["self"].mean(0))
    (cfg.root / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="precog.lm.round")
    ap.add_argument("stage", choices=["r0", "r1", "r2", "r3", "summary"])
    ap.add_argument("--quick", action="store_true", help="tiny sizes in a separate folder, for smoke tests")
    a = ap.parse_args(argv)
    cfg = Cfg(a.quick)
    if a.stage != "summary":
        {"r0": r0, "r1": r1, "r2": r2, "r3": r3}[a.stage](cfg)
    print(json.dumps(summary(cfg), indent=1))


if __name__ == "__main__":
    main()
