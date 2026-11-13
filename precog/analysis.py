"""Shared predictor-validity analysis (plan item X3) and the X1 ablation analysis.

One question, asked of both tracks: does a cheap signal predict the outcome of an expensive
run on *held-out* units? Units are tasks here (GroupKFold by task), components in X1.
Everything reported is out-of-fold, with bootstrap intervals resampled over tasks.
"""
from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache

import numpy as np

from . import config, tasks as tasks_mod
from .store import Store

KINDS = ("presence", "count", "color", "spatial")
RELS = ("left of", "right of", "above", "below")


# ---------------------------------------------------------------- loading
def latest_evaluator(store: Store) -> str:
    return store.q("SELECT evaluator FROM evaluations WHERE evaluator != 'mock' ORDER BY id DESC LIMIT 1")[0]["evaluator"]


def verdicts(store: Store, evaluator: str) -> dict:
    return {(e["image_sha"], e["task_id"], e["req_id"]): (e["passed"], e["score"])
            for e in store.q("SELECT * FROM evaluations WHERE evaluator=?", (evaluator,))}


@lru_cache(maxsize=1)
def _tok():
    from transformers import CLIPTokenizer
    return CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")


def token_span(prompt: str, phrase: str) -> list[int] | None:
    """Positions (in the 77-token sequence, BOS at 0) of phrase inside prompt; tries the plural too."""
    tok = _tok()
    ids = tok(prompt, add_special_tokens=False)["input_ids"][:75]
    for cand in (phrase, tasks_mod._pl(phrase)):
        sub = tok(cand, add_special_tokens=False)["input_ids"]
        for i in range(len(ids) - len(sub) + 1):
            if ids[i:i + len(sub)] == sub:
                return [i + 1 + j for j in range(len(sub))]
    return None


@lru_cache(maxsize=4096)
def _npz(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files if k != "layers"}


# ---------------------------------------------------------------- features
_G = np.mgrid[0:16, 0:16] / 15.0


def map_feats(m: np.ndarray) -> list[float]:
    m = m.astype(np.float64)
    p = m / (m.sum() + 1e-12)
    cx, cy = float((p * _G[1]).sum()), float((p * _G[0]).sum())
    spread = float(np.sqrt((p * ((_G[1] - cx) ** 2 + (_G[0] - cy) ** 2)).sum()))
    ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(p.size))
    return [float(m.mean()), float(m.max()), float(m.max() / (m.mean() + 1e-12)), ent, cx, cy, spread]


N_MAP = 7


def attention_features(attn: np.ndarray, prompt: str, req) -> np.ndarray:
    """Fixed-length vector for one (generation, requirement). attn: (S, 77, 16, 16)."""
    S = attn.shape[0]
    a_span = token_span(prompt, req.obj) if req.obj else None
    second = req.color if req.kind == "color" else req.obj2 if req.kind == "spatial" else None
    b_span = token_span(prompt, second) if second else None
    out = []
    for s in range(S):
        a = attn[s, a_span].mean(0) if a_span else None
        b = attn[s, b_span].mean(0) if b_span else None
        fa = map_feats(a) if a is not None else [0.0] * N_MAP
        fb = map_feats(b) if b is not None else [0.0] * N_MAP
        rel = [0.0, 0.0, 0.0, 0.0]
        if a is not None and b is not None:
            af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
            cos = float(af @ bf / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
            dx, dy = fa[4] - fb[4], fa[5] - fb[5]
            agree = {"left of": -dx, "right of": dx, "above": -dy, "below": dy}.get(req.rel, 0.0)
            rel = [cos, dx, dy, agree]
        out += fa + fb + rel
    out += [float(a_span is None), float(second is not None and b_span is None)]
    return np.array(out, dtype=np.float64)


def text_features(task, req, arm: str, n_tokens: int) -> np.ndarray:
    """Tier 1: what is knowable from the request text alone, no model internals."""
    f = [n_tokens / 75.0, float(arm == "B"), float(req.n or 0), len(task.requirements) / 5.0]
    f += [float(req.rel == r) for r in RELS]
    f += [float(req.color == c) for c in tasks_mod.COLORS]
    f += [float(task.category == c) for c in ("single", "two_objects", "counting", "color", "binding", "spatial", "complex")]
    # object identity (review 2026-11-12: the first baseline had no lexical content at all, which made
    # every comparison against it look better than it should)
    f += [float(req.obj == o) for o in tasks_mod.OBJECTS] + [float(req.obj2 == o) for o in tasks_mod.OBJECTS]
    return np.array(f, dtype=np.float64)


# ---------------------------------------------------------------- dataset
def build_dataset(store: Store, arms=("A", "B"), seeds=range(2, 10)) -> list[dict]:
    """One row per (generation, requirement) for requirement kinds that name an object."""
    tmap = {t.id: t for t in tasks_mod.load_all()}
    ev = latest_evaluator(store)
    V = verdicts(store, ev)
    prev = {}
    try:
        for p in store.q("SELECT gen_id, step, image_sha FROM previews"):
            prev[(p["gen_id"], p["step"])] = p["image_sha"]
    except Exception:
        pass
    rows = []
    q = "SELECT * FROM generations WHERE arm IN (%s) AND capture_sha IS NOT NULL" % ",".join("?" * len(arms))
    seen = set()
    for g in store.q(q, tuple(arms)):
        req0 = json.loads(g["request"])
        if req0["seed"] not in seeds or g["task_id"] not in tmap:
            continue
        if (g["req_key"], g["arm"]) in seen:
            continue
        seen.add((g["req_key"], g["arm"]))
        t = tmap[g["task_id"]]
        cap = _npz(str(store.arrays_path(g["capture_sha"])))
        emb = _npz(str(store.arrays_path(g["embed_sha"])))
        ntok = len(_tok()(req0["prompt"], add_special_tokens=False)["input_ids"])
        for r in t.requirements:
            if r.kind not in KINDS:
                continue
            v = V.get((g["image_sha"], t.id, r.id))
            if v is None:
                continue
            span = token_span(req0["prompt"], r.obj)
            tok_emb = emb["prompt_embeds"][span].astype(np.float32).mean(0) if span else np.zeros(2048, np.float32)
            row = {"gen_id": g["id"], "task": t.id, "arm": g["arm"], "seed": req0["seed"], "kind": r.kind,
                   "req": r.id, "y": int(v[0]),
                   "x_text": text_features(t, r, g["arm"], ntok),
                   "x_pooled": emb["pooled"].astype(np.float32), "x_tok": tok_emb,
                   "x_attn": attention_features(cap["attn"].astype(np.float32), req0["prompt"], r),
                   "preview": {}, "steps": cap["steps"].tolist()}
            for step in cap["steps"].tolist():
                sha = prev.get((g["id"], step))
                pv = V.get((sha, t.id, r.id)) if sha else None
                if pv is not None:
                    row["preview"][step] = (pv[0], pv[1])
            rows.append(row)
    return rows


# ---------------------------------------------------------------- CV + bootstrap
def _oof(X, y, groups, emb=(), k=10):
    """Out-of-fold predictions, folds split by task. `emb` holds raw embedding blocks; each is
    reduced by a PCA fitted on the training fold only, so held-out tasks never shape the axes."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        if len(set(y[tr])) < 2:
            oof[te] = y[tr].mean()
            continue
        Xtr, Xte = [X[tr]], [X[te]]
        for E in emb:
            mu = E[tr].mean(0)
            kk = min(k, E.shape[1], max(1, len(tr) - 1))
            _, _, vt = np.linalg.svd((E[tr] - mu).astype(np.float64), full_matrices=False)
            Xtr.append((E[tr] - mu) @ vt[:kk].T)
            Xte.append((E[te] - mu) @ vt[:kk].T)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        clf.fit(np.hstack(Xtr), y[tr])
        oof[te] = clf.predict_proba(np.hstack(Xte))[:, 1]
    return oof


def paired_diff(y, pa, pb, groups, n=1000, seed=1) -> list[float]:
    """AUROC(pa) - AUROC(pb) with a task-bootstrap interval. Use this, not overlapping marginal
    intervals, to compare two predictors."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    d = []
    for _ in range(n):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        d.append(_auc(y[take], pa[take]) - _auc(y[take], pb[take]))
    return [round(_auc(y, pa) - _auc(y, pb), 3), round(float(np.nanpercentile(d, 2.5)), 3),
            round(float(np.nanpercentile(d, 97.5)), 3)]


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def boot(y, preds: dict[str, np.ndarray], groups, n=1000, seed=0) -> dict:
    """AUROC per predictor and paired differences vs the first, resampling whole tasks."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    names = list(preds)
    draws = {k: [] for k in names}
    for _ in range(n):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        for k in names:
            draws[k].append(_auc(y[take], preds[k][take]))
    out = {}
    base = np.array(draws[names[0]])
    for k in names:
        d = np.array(draws[k])
        out[k] = {"auc": round(_auc(y, preds[k]), 3), "ci": [round(float(np.nanpercentile(d, 2.5)), 3),
                                                             round(float(np.nanpercentile(d, 97.5)), 3)]}
        if k != names[0]:
            diff = d - base
            out[k]["delta_vs_" + names[0]] = [round(float(np.nanmean(diff)), 3),
                                              round(float(np.nanpercentile(diff, 2.5)), 3),
                                              round(float(np.nanpercentile(diff, 97.5)), 3)]
    return out


def _attn_upto(Xa: np.ndarray, steps: list[int], step: int) -> np.ndarray:
    """Attention features available by `step` (inclusive), plus the two span-missing flags."""
    n = sum(1 for s in steps if s <= step)
    return np.hstack([Xa[:, :n * (2 * N_MAP + 4)], Xa[:, -2:]])


def stage2(store: Store, arms=("A", "B")) -> dict:
    """Predictor validity per requirement kind. Every predictor labelled with a step uses only
    information available by that step. Step indices are zero-based: index s is the (s+1)-th
    denoising iteration, so a preview at index 6 costs 7/30 of a generation."""
    rows = build_dataset(store, arms)
    res = {"evaluator": latest_evaluator(store), "n_rows": len(rows), "arms": list(arms), "by_kind": {}}
    allp = defaultdict(dict)
    for kind in KINDS:
        rk = [r for r in rows if r["kind"] == kind]
        if len(rk) < 100:
            continue
        steps = rk[0]["steps"]
        y = np.array([r["y"] for r in rk])
        groups = np.array([r["task"] for r in rk])
        Xt = np.stack([r["x_text"] for r in rk])
        E = (np.stack([r["x_pooled"] for r in rk]), np.stack([r["x_tok"] for r in rk]))
        Xa = np.stack([r["x_attn"] for r in rk])
        preds = {"t1_text": _oof(Xt, y, groups), "t2_text+encoder": _oof(Xt, y, groups, E)}
        diffs = {}
        for step in steps:
            A = _attn_upto(Xa, steps, step)
            preds[f"attn_upto{step}"] = _oof(A, y, groups)
            preds[f"text+attn_upto{step}"] = _oof(np.hstack([Xt, A]), y, groups)
            if all(step in r["preview"] for r in rk):
                # count verdicts store the number of boxes found as "score", which is not monotone in
                # passing, so for count the preview predictor is the preview's pass/fail verdict.
                ps = np.array([r["preview"][step][0] if kind == "count" or r["preview"][step][1] is None
                               else r["preview"][step][1] for r in rk], float)
                preds[f"preview_step{step}"] = ps
                preds[f"all_upto{step}+preview"] = _oof(np.hstack([Xt, A, ps[:, None]]), y, groups, E)
                diffs[f"attn_upto{step}_minus_preview"] = paired_diff(y, preds[f"attn_upto{step}"], ps, groups)
                diffs[f"all+preview_minus_preview_step{step}"] = paired_diff(y, preds[f"all_upto{step}+preview"], ps, groups)
        res["by_kind"][kind] = {"n": len(rk), "tasks": int(len(np.unique(groups))), "pass_rate": round(float(y.mean()), 3),
                                **boot(y, preds, groups), "paired": diffs}
        for i, r in enumerate(rk):
            for k, p in preds.items():
                allp[k][(r["gen_id"], r["req"])] = p[i]
    res["seed_selection"] = seed_selection(rows, allp)
    return res


def seed_selection(rows, allp) -> dict:
    """Use case: screen 8 seeds of one prompt with a partial run, finish only the predicted best.
    Reports mean final score of the chosen seed vs random seed vs oracle, per predictor."""
    per_gen = defaultdict(lambda: {"y": [], "p": defaultdict(list)})
    meta = {}
    for r in rows:
        g = per_gen[r["gen_id"]]
        g["y"].append(r["y"])
        meta[r["gen_id"]] = (r["task"], r["arm"])
        for k, d in allp.items():
            if (r["gen_id"], r["req"]) in d:
                g["p"][k].append(d[(r["gen_id"], r["req"])])
    cells = defaultdict(list)
    for gid, g in per_gen.items():
        cells[meta[gid]].append((np.mean(g["y"]), {k: np.mean(v) for k, v in g["p"].items()}))
    out = {}
    names = sorted({k for c in cells.values() for _, p in c for k in p})
    for k in names:
        chosen, rand, oracle, varies = [], [], [], []
        for c in cells.values():
            if len(c) < 4 or any(k not in p for _, p in c):
                continue
            ys = np.array([y for y, _ in c])
            ps = np.array([p[k] for _, p in c], dtype=np.float64)
            # ties within tolerance are averaged: a predictor that cannot tell seeds apart (text-only
            # features are identical across seeds of one prompt) must score exactly like random
            top = np.flatnonzero(np.isclose(ps, ps.max(), rtol=1e-6, atol=1e-9))
            chosen.append(ys[top].mean())
            rand.append(ys.mean())
            oracle.append(ys.max())
            varies.append(ys.max() != ys.min())
        if chosen:
            chosen, rand, oracle, varies = map(np.array, (chosen, rand, oracle, varies))

            def summ(m):
                c_, r_, o_ = float(chosen[m].mean()), float(rand[m].mean()), float(oracle[m].mean())
                return {"cells": int(m.sum()), "random": round(r_, 3), "chosen": round(c_, 3), "oracle": round(o_, 3),
                        "gap_closed": round((c_ - r_) / (o_ - r_ + 1e-12), 3)}

            # "all" is the deployment-relevant number; "varying" (cells where seeds disagree) shows headroom
            out[k] = {"all": summ(np.ones(len(chosen), bool)), "varying": summ(varies)}
    return out


# ---------------------------------------------------------------- X1
def _img_small(store: Store, sha: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(store.image_path(sha)).convert("RGB").resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).statistic) if ok.sum() > 3 else float("nan")


def x1(store: Store) -> dict:
    """Per text-encoder component: evaluator damage, evaluator-free image change, and the cheap
    proxies (embedding change, early attention change, early latent change) that might predict them."""
    tmap = {t.id: t for t in tasks_mod.load_all()}
    ev = latest_evaluator(store)
    V = verdicts(store, ev)
    gens = defaultdict(dict)
    for g in store.q("SELECT * FROM generations WHERE arm LIKE 'X1:%' ORDER BY id"):
        seed = json.loads(g["request"])["seed"]
        gens[g["arm"]][(g["task_id"], seed)] = g

    def frac(g):
        t = tmap[g["task_id"]]
        v = [V[(g["image_sha"], t.id, r.id)][0] for r in t.requirements if (g["image_sha"], t.id, r.id) in V]
        return float(np.mean(v)) if v else float("nan")

    base = gens.get("X1:none", {})
    comps, samples = {}, []
    for arm, cells in sorted(gens.items()):
        if arm == "X1:none":
            continue
        rec = defaultdict(list)
        for key, g in cells.items():
            b = base.get(key)
            if b is None:
                continue
            t = tmap[g["task_id"]]
            prompt = json.loads(g["request"])["prompt"]
            cb, cg = _npz(str(store.arrays_path(b["capture_sha"]))), _npz(str(store.arrays_path(g["capture_sha"])))
            eb, eg = _npz(str(store.arrays_path(b["embed_sha"]))), _npz(str(store.arrays_path(g["embed_sha"])))
            pe_b, pe_g = eb["prompt_embeds"].astype(np.float32), eg["prompt_embeds"].astype(np.float32)
            spans = [s for s in (token_span(prompt, o) for o in sorted({o for r in t.requirements for o in (r.obj, r.obj2) if o})) if s]
            pos = sorted({i for s in spans for i in s}) or list(range(1, 12))
            ab, ag = cb["attn"].astype(np.float32)[:, pos], cg["attn"].astype(np.float32)[:, pos]
            s = {"arm": arm, "task": key[0], "seed": key[1],
                 "damage": frac(b) - frac(g),
                 "img_change": float(np.sqrt(((_img_small(store, b["image_sha"]) - _img_small(store, g["image_sha"])) ** 2).mean())),
                 "identical": float(b["image_sha"] == g["image_sha"]),
                 "embed_change": float(np.linalg.norm(pe_g - pe_b) / (np.linalg.norm(pe_b) + 1e-12)),
                 "pooled_change": float(np.linalg.norm(eg["pooled"].astype(np.float32) - eb["pooled"].astype(np.float32))
                                        / (np.linalg.norm(eb["pooled"].astype(np.float32)) + 1e-12))}
            for i, step in enumerate(cb["steps"].tolist()):
                s[f"attn_change_s{step}"] = float(np.abs(ag[i] - ab[i]).sum() / (np.abs(ab[i]).sum() + 1e-12))
                if "x0" in cb and "x0" in cg:
                    xb, xg = cb["x0"][i].astype(np.float32), cg["x0"][i].astype(np.float32)
                    s[f"x0_change_s{step}"] = float(np.linalg.norm(xg - xb) / (np.linalg.norm(xb) + 1e-12))
            samples.append(s)
            for k, v in s.items():
                if isinstance(v, float):
                    rec[k].append(v)
        if rec:
            comps[arm] = {k: round(float(np.nanmean(v)), 4) for k, v in rec.items()} | {"n": len(rec["damage"])}
            # bootstrap over tasks for the damage estimate
            by_task = defaultdict(list)
            for s in samples:
                if s["arm"] == arm:
                    by_task[s["task"]].append(s["damage"])
            tm = np.array([np.nanmean(v) for v in by_task.values()])
            rng = np.random.default_rng(0)
            bs = [np.nanmean(rng.choice(tm, len(tm))) for _ in range(1000)]
            comps[arm]["damage_ci"] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
            comps[arm]["_tm"] = tm
    # Multiplicity (review 2026-11-12): 88 contrasts share one baseline, so pointwise intervals overstate
    # discoveries. Exact two-sided task sign-flip p per component, then Holm across all components.
    ps = {}
    for arm, c in comps.items():
        tm = c.pop("_tm")
        tm = tm[np.isfinite(tm)]
        if len(tm) and len(tm) <= 22:
            signs = ((np.arange(2 ** len(tm))[:, None] >> np.arange(len(tm))) & 1) * 2.0 - 1.0
            ps[arm] = float((np.abs(signs @ tm) >= abs(tm.sum()) - 1e-12).mean())
            c["p_signflip"] = ps[arm]
    order = sorted(ps, key=ps.get)
    running = 0.0
    for i, arm in enumerate(order):
        running = max(running, min(1.0, ps[arm] * (len(order) - i)))
        comps[arm]["p_holm"] = round(running, 5)
    proxies = sorted({k for s in samples for k in s if k.endswith(("_change", "_s0", "_s3", "_s6")) and k != "img_change"})
    names = list(comps)
    out = {"evaluator": ev, "components": comps, "n_components": len(comps), "proxy_validity": {}}
    for p in proxies:
        out["proxy_validity"][p] = {
            "component_level_vs_img_change": round(_spearman([comps[a].get(p, np.nan) for a in names], [comps[a]["img_change"] for a in names]), 3),
            "component_level_vs_damage": round(_spearman([comps[a].get(p, np.nan) for a in names], [comps[a]["damage"] for a in names]), 3),
            "sample_level_vs_img_change": round(_spearman([s.get(p, np.nan) for s in samples], [s["img_change"] for s in samples]), 3),
            "sample_level_vs_damage": round(_spearman([s.get(p, np.nan) for s in samples], [s["damage"] for s in samples]), 3)}
    out["img_change_vs_damage_component_level"] = round(_spearman([comps[a]["img_change"] for a in names], [comps[a]["damage"] for a in names]), 3)
    return out


# ---------------------------------------------------------------- spatial lead, step by step
STEP_BLOCK = 2 * N_MAP + 4  # per captured step: map features for both objects + 4 relation features


def spatial_by_step(store: Store, arms=("A",), seeds=range(0, 8)) -> dict:
    """Follow-up to the early-findings spatial lead: for the spatial requirement only, how early
    does attention know the layout, and how does it compare with the decoded preview at the same
    step? Reports AUROC on held-out tasks for attention at each single step, attention up to each
    step, and the preview at each step."""
    rows = [r for r in build_dataset(store, arms, seeds) if r["kind"] == "spatial"]
    if not rows:
        return {"error": "no spatial rows"}
    steps = rows[0]["steps"]
    rows = [r for r in rows if r["steps"] == steps]
    y = np.array([r["y"] for r in rows])
    groups = np.array([r["task"] for r in rows])
    Xa = np.stack([r["x_attn"] for r in rows])
    preds = {"chance_text_only": _oof(np.stack([r["x_text"] for r in rows]), y, groups)}
    for i, s in enumerate(steps):
        preds[f"attn_step{s}"] = _oof(Xa[:, i * STEP_BLOCK:(i + 1) * STEP_BLOCK], y, groups)
        preds[f"attn_upto{s}"] = _oof(Xa[:, :(i + 1) * STEP_BLOCK], y, groups)
        # the hand-built "agreement" feature alone: does the attention centroid offset already
        # point the way the prompt asked? No fitting involved, so it cannot overfit.
        preds[f"attn_agree_raw_step{s}"] = Xa[:, i * STEP_BLOCK + 2 * N_MAP + 3]
        if all(s in r["preview"] for r in rows):
            preds[f"preview_step{s}"] = np.array([float(r["preview"][s][0]) for r in rows])
    out = {"evaluator": latest_evaluator(store), "n": len(rows), "tasks": int(len(np.unique(groups))),
           "pass_rate": round(float(y.mean()), 3), "steps": steps, "arms": list(arms), **boot(y, preds, groups)}
    # paired comparison at each step: attention-up-to-step minus preview-at-step
    rng = np.random.default_rng(1)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    out["attn_minus_preview"] = {}
    for s in steps:
        if f"preview_step{s}" not in preds:
            continue
        d = []
        for _ in range(1000):
            take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
            d.append(_auc(y[take], preds[f"attn_upto{s}"][take]) - _auc(y[take], preds[f"preview_step{s}"][take]))
        out["attn_minus_preview"][str(s)] = [round(float(np.nanmean(d)), 3), round(float(np.nanpercentile(d, 2.5)), 3),
                                             round(float(np.nanpercentile(d, 97.5)), 3)]
    return out
