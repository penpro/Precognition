"""Mutual restoration: can one model bring a damaged partner back?

For each model S (the patient) with partner T (intact):
  1. fingerprint the original S: its answer to every dev and test item
  2. damage S in memory (weight noise), calibrated so its dev accuracy falls to about half
  3. restore the damaged S by LoRA training, same budget each, from:
        partner   T's verified worked solutions                      (restoration by the other mind)
        memory    S's own verified solutions recorded before damage  (restoration from a behavioural backup)
        gt        the partner's problems with only the right answer  (control: data without a teacher)
  4. measure two different things on the test split:
        capability recovered = (restored - damaged) / (original - damaged) accuracy
        identity recovered   = share of test items where the restored model gives the SAME answer the
                               original gave (right or wrong), compared with how often the intact
                               partner T gives the same answer as the original S
     A model can get its score back while becoming a copy of its teacher. The second number shows which.

Run after `precog.lm.round r1` (needs both base models' pool-1 attempts).
Usage:  python -m precog.lm.restore [--quick] [--damage-seeds 0,1,2]
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np

from . import tasks
from . import worker
from .round import TAGS, Cfg, _boot_diff, attempts

SIGMAS = (0.08, 0.11, 0.14, 0.17, 0.2, 0.25, 0.3, 0.45)  # damage turns on steeply between 0.1 and 0.2


def fingerprint(cfg: Cfg, tag: str, name: str, splits, adapter=None, damage=None) -> dict:
    """Answers and correctness per item, cached. `name` identifies the variant."""
    out = {}
    todo = [s for s in splits if not (cfg.root / "restore" / f"fp__{tag}__{name}__{s}.json").exists()]
    flat = worker.generate(tag, [it["q"] for s in todo for it in cfg.sets[s]], adapter, damage)
    k = 0
    for s in splits:
        p = cfg.root / "restore" / f"fp__{tag}__{name}__{s}.json"
        if s in todo:
            items = cfg.sets[s]
            outs = flat[k:k + len(items)]
            k += len(items)
            ans = [tasks.canonical(it, o) for it, o in zip(items, outs)]
            ok = [bool(tasks.correct(it, o)) for it, o in zip(items, outs)]
            p.write_text(json.dumps({"answers": [list(a) if isinstance(a, tuple) else a for a in ans], "correct": ok,
                                     "acc": float(np.mean(ok))}), encoding="utf-8")
            print(f"fingerprint {tag}/{name}/{s}: acc={np.mean(ok):.3f}", flush=True)
        out[s] = json.loads(p.read_text(encoding="utf-8"))
    return out


def same(a: dict, b: dict) -> np.ndarray:
    """Per item: did the two models give the same (readable) answer?"""
    return np.array([x is not None and x == y for x, y in zip(a["answers"], b["answers"])], float)


def same_wrong(x: dict, orig: dict) -> float:
    """Stricter identity: over the items the ORIGINAL got wrong (with a readable answer), how often does x
    give the very same wrong answer? Shared mistakes are a fingerprint that accuracy cannot inflate."""
    idx = [i for i, (a, c) in enumerate(zip(orig["answers"], orig["correct"])) if a is not None and not c]
    return round(float(np.mean([x["answers"][i] == orig["answers"][i] for i in idx])), 4)


def kappa(x: dict, orig: dict) -> float:
    """Chance-corrected agreement on WHICH items are solved."""
    a, b = np.array(orig["correct"], float), np.array(x["correct"], float)
    po, pe = (a == b).mean(), a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return round(float((po - pe) / (1 - pe)), 4)


def run(cfg: Cfg, damage_seeds=(0,)) -> dict:
    (cfg.root / "restore").mkdir(exist_ok=True)
    res = {"sigmas_tried": list(SIGMAS), "patients": {}}
    base = {t: fingerprint(cfg, t, "original", ("dev", "test")) for t in TAGS}
    for S in TAGS:
        T = [t for t in TAGS if t != S][0]
        # ---- calibrate damage on dev: closest to half the original accuracy
        target, cal = base[S]["dev"]["acc"] / 2, {}
        for sg in SIGMAS:
            cal[sg] = fingerprint(cfg, S, f"damaged_s{sg}", ("dev",), damage={"type": "noise", "sigma": sg, "seed": 0})["dev"]["acc"]
            if cal[sg] < target * 0.6:
                break  # already well past the target; stronger noise is pointless
        sigma = min(cal, key=lambda k: abs(cal[k] - target))
        # ceiling for the identity measures: the UNDAMAGED model after the same kind of fine-tuning
        refs = {}
        for cond in ("partner", "self"):
            ad = cfg.root / "adapters" / f"r1_{S}_{cond}_s0"
            if (ad / "train_info.json").exists():
                refs[cond] = fingerprint(cfg, S, f"undamaged_r1_{cond}", ("test",), adapter=ad)["test"]
        by_seed = {d: _one(cfg, S, T, sigma, d, base, cal, refs) for d in damage_seeds}
        P = dict(by_seed[damage_seeds[0]])
        if len(damage_seeds) > 1:
            keys = ("test_acc", "capability_recovered", "same_answer_as_original", "same_wrong_answer_as_original",
                    "kappa_with_original")
            P["by_damage_seed"] = {str(k): v for k, v in by_seed.items()}
            P["mean_over_damage_seeds"] = {
                m: {k: round(float(np.mean([by_seed[d]["methods"][m][k] for d in damage_seeds])), 4) for k in keys}
                for m in ("partner", "memory", "gt")}
            P["mean_over_damage_seeds"]["damaged_test_acc"] = round(
                float(np.mean([by_seed[d]["damaged_test_acc"] for d in damage_seeds])), 4)
        res["patients"][S] = P
    (cfg.root / "restore_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def _one(cfg: Cfg, S: str, T: str, sigma: float, dseed: int, base: dict, cal: dict, refs: dict) -> dict:
    """One patient, one damage seed. Seed 0 keeps the original file names so earlier work is reused."""
    if True:
        sfx = "" if dseed == 0 else f"_d{dseed}"
        dmg = {"type": "noise", "sigma": sigma, "seed": dseed}
        damaged = fingerprint(cfg, S, f"damaged_s{sigma}{sfx}", ("dev", "test"), damage=dmg)
        # ---- restoration sets, equal size
        okT = [r for r in attempts(cfg, T, None, 1) if r["ok"]]
        okS = [r for r in attempts(cfg, S, None, 1) if r["ok"]]
        n = min(cfg.n_train, len(okT), len(okS))
        rng = random.Random(77)
        partner = rng.sample(okT, n)
        sets = {"partner": [(r["q"], r["out"]) for r in partner],
                "memory": [(r["q"], r["out"]) for r in rng.sample(okS, n)],
                "gt": [(r["q"], f"Answer: {r['a']}") for r in partner]}
        P = {"partner": T, "sigma": sigma, "calibration_dev_acc": cal, "n_train": n,
             "original_test_acc": base[S]["test"]["acc"], "damaged_test_acc": damaged["test"]["acc"],
             "partner_test_acc": base[T]["test"]["acc"],
             "damage_seed": dseed,
             "identity_reference": {
                 "damaged_same_as_original": round(float(same(damaged["test"], base[S]["test"]).mean()), 4),
                 "intact_partner_same_as_original": round(float(same(base[T]["test"], base[S]["test"]).mean()), 4),
                 "same_answer_undamaged_finetuned": {c: round(float(same(r, base[S]["test"]).mean()), 4) for c, r in refs.items()},
                 "same_wrong_answer": dict({"damaged": same_wrong(damaged["test"], base[S]["test"]),
                                            "intact_partner": same_wrong(base[T]["test"], base[S]["test"])},
                                           **{f"undamaged_finetuned_{c}": same_wrong(r, base[S]["test"]) for c, r in refs.items()}),
                 "kappa": dict({"damaged": kappa(damaged["test"], base[S]["test"]),
                                "intact_partner": kappa(base[T]["test"], base[S]["test"])},
                               **{f"undamaged_finetuned_{c}": kappa(r, base[S]["test"]) for c, r in refs.items()})},
             "methods": {}}
        o = np.array(base[S]["test"]["correct"], float)
        d = np.array(damaged["test"]["correct"], float)
        for method, ex in sets.items():
            name = f"restore_{S}_{method}_s{sigma}{sfx}"
            adir = cfg.root / "adapters" / name
            if not (adir / "train_info.json").exists():
                info = worker.train(S, ex, adir, seed=0, epochs=cfg.epochs, damage=dmg)
                print(f"train {name}: loss {info['loss_first']}->{info['loss_last']} {info['seconds']}s", flush=True)
            fp = fingerprint(cfg, S, name, ("dev", "test"), adapter=adir, damage=dmg)
            r = np.array(fp["test"]["correct"], float)
            gap = o.mean() - d.mean()
            P["methods"][method] = {
                "test_acc": round(float(r.mean()), 4),
                "capability_recovered": round(float((r.mean() - d.mean()) / gap), 3) if gap > 0.02 else None,
                "restored_minus_damaged": _boot_diff(r, d),
                "restored_minus_original": _boot_diff(r, o),
                "same_answer_as_original": round(float(same(fp["test"], base[S]["test"]).mean()), 4),
                "same_wrong_answer_as_original": same_wrong(fp["test"], base[S]["test"]),
                "kappa_with_original": kappa(fp["test"], base[S]["test"]),
                "same_answer_as_partner": round(float(same(fp["test"], base[T]["test"]).mean()), 4)}
        return P


def main(argv=None):
    ap = argparse.ArgumentParser(prog="precog.lm.restore")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--damage-seeds", default="0", help="comma list; sigma is calibrated on seed 0 only")
    a = ap.parse_args(argv)
    print(json.dumps(run(Cfg(a.quick), tuple(int(x) for x in a.damage_seeds.split(","))), indent=1))


if __name__ == "__main__":
    main()
