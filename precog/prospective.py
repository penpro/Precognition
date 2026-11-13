"""Prospective test of early selectors (the next step recommended by the 2026-11-12 independent review).

1. `freeze`  — fit the selectors on ALL base-set data (arms A and B) and write them to one file.
               After this point the selectors are never refitted.
2. `evaluate` — apply the frozen file to generations of prompts the selectors have never seen and
               report (a) per-kind AUROC, (b) seed selection against random, complete-best-of-k and
               the oracle, on both endpoints (fraction of requirements met; all requirements pass).

Selectors (fixed in advance):
  attn3 / attn6   logistic regression per requirement kind on cross-attention features available by
                  step index 3 / 6 (capture steps 0,3 and 0,3,6 only, so base and new data match)
  preview3 / 6    the evaluator's score on the decoded early preview; nothing is fitted
  agree3 / 6      spatial only: the raw attention-centroid agreement feature; nothing is fitted
Step indices are zero-based: index s is the (s+1)-th of 30 denoising iterations.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import analysis
from .analysis import KINDS, N_MAP, STEP_BLOCK
from .store import Store

TRAIN_STEPS = {3: [0, 3], 6: [0, 3, 6]}


def _blocks(x_attn: np.ndarray, steps: list[int], want: list[int]) -> np.ndarray:
    """Attention feature blocks for exactly the steps in `want`, plus the two span-missing flags."""
    parts = [x_attn[steps.index(s) * STEP_BLOCK:(steps.index(s) + 1) * STEP_BLOCK] for s in want]
    return np.concatenate(parts + [x_attn[-2:]])


def freeze(store: Store, out: Path, arms=("A", "B")) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = analysis.build_dataset(store, arms)
    arrays, meta = {}, {"arms": list(arms), "n_rows": len(rows), "evaluator": analysis.latest_evaluator(store), "models": {}}
    for kind in KINDS:
        rk = [r for r in rows if r["kind"] == kind]
        y = np.array([r["y"] for r in rk])
        for upto, want in TRAIN_STEPS.items():
            X = np.stack([_blocks(r["x_attn"], r["steps"], want) for r in rk])
            sc = StandardScaler().fit(X)
            lr = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(X), y)
            key = f"{kind}_attn{upto}"
            arrays[key + "_mean"], arrays[key + "_scale"] = sc.mean_, sc.scale_
            arrays[key + "_coef"], arrays[key + "_icpt"] = lr.coef_[0], lr.intercept_
            meta["models"][key] = {"n": len(rk), "tasks": len({r["task"] for r in rk}), "steps": want}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    meta["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def _apply(frozen, key: str, X: np.ndarray) -> np.ndarray:
    z = ((X - frozen[key + "_mean"]) / frozen[key + "_scale"]) @ frozen[key + "_coef"] + frozen[key + "_icpt"][0]
    return 1.0 / (1.0 + np.exp(-z))


def _boot_mean(v: np.ndarray, groups: np.ndarray, n=2000, seed=0) -> list[float]:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    per = np.array([v[groups == g].mean() for g in ug])
    bs = [rng.choice(per, len(per)).mean() for _ in range(n)]
    return [round(float(v.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def evaluate(store: Store, frozen_path: Path, task_prefix: str, arm: str = "A", seeds=range(0, 8),
             costs: dict | None = None) -> dict:
    frozen = np.load(frozen_path)
    rows = [r for r in analysis.build_dataset(store, (arm,), seeds) if r["task"].startswith(task_prefix)]
    if not rows:
        return {"error": f"no rows for tasks starting with {task_prefix!r}"}
    out = {"evaluator": analysis.latest_evaluator(store), "frozen_sha256": hashlib.sha256(Path(frozen_path).read_bytes()).hexdigest(),
           "task_prefix": task_prefix, "n_rows": len(rows), "tasks": len({r["task"] for r in rows}), "auroc": {}}

    # ---- per-requirement predictions from each frozen selector
    for r in rows:
        r["pred"] = {}
        for upto, want in TRAIN_STEPS.items():
            r["pred"][f"attn{upto}"] = float(_apply(frozen, f"{r['kind']}_attn{upto}", _blocks(r["x_attn"], r["steps"], want)[None])[0])
            pv = r["preview"].get(upto)
            if pv is not None:
                r["pred"][f"preview{upto}"] = float(pv[0] if r["kind"] == "count" or pv[1] is None else pv[1])
            if r["kind"] == "spatial":
                r["pred"][f"agree{upto}"] = float(r["x_attn"][r["steps"].index(upto) * STEP_BLOCK + 2 * N_MAP + 3])
    for kind in KINDS:
        rk = [r for r in rows if r["kind"] == kind]
        if len(rk) < 30:
            continue
        y, groups = np.array([r["y"] for r in rk]), np.array([r["task"] for r in rk])
        names = sorted({k for r in rk for k in r["pred"]})
        preds = {k: np.array([r["pred"][k] for r in rk]) for k in names if all(k in r["pred"] for r in rk)}
        res = {"n": len(rk), "tasks": int(len(np.unique(groups))), "pass_rate": round(float(y.mean()), 3)}
        res.update(analysis.boot(y, preds, groups))
        res["paired"] = {f"attn{u}_minus_preview{u}": analysis.paired_diff(y, preds[f"attn{u}"], preds[f"preview{u}"], groups)
                         for u in TRAIN_STEPS if f"preview{u}" in preds}
        out["auroc"][kind] = res

    # ---- seed selection, all task cells, both endpoints
    V = analysis.verdicts(store, out["evaluator"])
    tmap = {t.id: t for t in analysis.tasks_mod.load_all()}
    gen = {}
    for r in rows:
        g = gen.setdefault(r["gen_id"], {"task": r["task"], "seed": r["seed"], "pred": defaultdict(list)})
        for k, p in r["pred"].items():
            if not k.startswith("agree"):
                g["pred"][k].append(p)
    for g in store.q("SELECT id, image_sha, task_id FROM generations WHERE id IN (%s)" % ",".join(map(str, gen))):
        v = [V[(g["image_sha"], g["task_id"], r.id)][0] for r in tmap[g["task_id"]].requirements
             if (g["image_sha"], g["task_id"], r.id) in V]
        gen[g["id"]]["frac"], gen[g["id"]]["allpass"] = float(np.mean(v)), float(all(v))
    cells = defaultdict(list)
    for g in gen.values():
        cells[g["task"]].append(g)
    cells = {t: sorted(c, key=lambda g: g["seed"]) for t, c in cells.items() if len(c) == len(list(seeds))}
    tasks_ = np.array(sorted(cells))
    sel = {}
    for endpoint in ("frac", "allpass"):
        pol = defaultdict(list)
        for t in tasks_:
            c = cells[t]
            ys = np.array([g[endpoint] for g in c])
            fr = np.array([g["frac"] for g in c])  # complete-best-of-k always picks by the fraction score
            pol["random"].append(ys.mean())
            pol["oracle_best8"].append(ys[np.flatnonzero(fr == fr.max())].mean())
            for k in (2, 3, 4):
                pol[f"best{k}"].append(np.mean([ys[list(cmb)][np.flatnonzero(fr[list(cmb)] == fr[list(cmb)].max())].mean()
                                                for cmb in itertools.combinations(range(len(ys)), k)]))
            for name in ("attn3", "attn6", "preview3", "preview6"):
                if all(name in g["pred"] for g in c):
                    ps = np.array([np.mean(g["pred"][name]) for g in c])
                    pol[f"screen8_{name}"].append(ys[np.flatnonzero(np.isclose(ps, ps.max(), rtol=1e-6, atol=1e-9))].mean())
        res = {k: _boot_mean(np.array(v), tasks_) for k, v in pol.items()}
        for name in ("attn3", "attn6", "preview3", "preview6"):
            if f"screen8_{name}" in pol:
                for ref in ("random", "best2", "best3"):
                    res[f"screen8_{name}_minus_{ref}"] = _boot_mean(np.array(pol[f"screen8_{name}"]) - np.array(pol[ref]), tasks_)
        sel[endpoint] = res
    out["seed_selection"] = {"cells": len(tasks_), **sel}

    # ---- cost of each policy in seconds, from measured phase timings on this machine
    if costs:
        full, judge, dec = costs["full_s"], costs.get("judge_s", 0.25), costs["decode_s"]
        c = {"random": full, "oracle_best8": 8 * (full + judge)}
        for k in (2, 3, 4):
            c[f"best{k}"] = k * (full + judge)
        for u in (3, 6):
            part = costs["partial_s"][str(u)]
            finish = full - part  # resuming the chosen seed from its kept latents
            c[f"screen8_attn{u}"] = 8 * costs.get("partial_capture_s", costs["partial_s"])[str(u)] + finish
            c[f"screen8_preview{u}"] = 8 * (part + dec + judge) + finish
        out["cost_seconds"] = {k: round(v, 2) for k, v in c.items()}
        out["cost_generations"] = {k: round(v / full, 2) for k, v in c.items()}
        out["cost_inputs"] = costs
    return out
