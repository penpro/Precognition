"""Builds every figure and number used by research_log.tex from the live database.
Run from the repo root:  ../.venv/Scripts/python.exe reports/research-log/make_figures.py
CPU only. Writes PNGs to reports/research-log/fig/ and numbers.json beside this file.
"""
from __future__ import annotations

import itertools
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
warnings.filterwarnings("ignore")

from precog import analysis, config, tasks  # noqa: E402
from precog.store import Store  # noqa: E402

FIG = HERE / "fig"
FIG.mkdir(exist_ok=True)
store = Store(config.DATA)
T = {t.id: t for t in tasks.load()}
EV = analysis.latest_evaluator(store)
V = analysis.verdicts(store, EV)
NUM: dict = {"evaluator": EV}

# palette: validated categorical slots 1-3 on the light surface; text always in ink tokens
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def gens(arm_like: str):
    return store.q("SELECT * FROM generations WHERE arm LIKE ? ORDER BY id", (arm_like,))


def frac(g):
    t = T[g["task_id"]]
    v = [V[(g["image_sha"], t.id, r.id)][0] for r in t.requirements if (g["image_sha"], t.id, r.id) in V]
    return float(np.mean(v)) if v else float("nan")


# ------------------------------------------------------------------ A vs B
per = defaultdict(list)
for arm in ("A", "B"):
    for g in gens(arm):
        if json.loads(g["request"])["seed"] >= 2:
            per[(arm, g["task_id"])].append(frac(g))
ids = sorted({t for (_, t) in per if ("A", t) in per and ("B", t) in per})
rng = np.random.default_rng(0)
CATS = ["single", "two_objects", "color", "complex", "binding", "spatial", "counting"]
LABEL = {"single": "Single object", "two_objects": "Two objects", "color": "Colour", "complex": "Complex scene",
         "binding": "Colour binding", "spatial": "Spatial relation", "counting": "Counting"}


def ab(sel):
    a = np.array([np.mean(per[("A", t)]) for t in sel])
    b = np.array([np.mean(per[("B", t)]) for t in sel])
    d = b - a
    bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    return {"n": len(sel), "A": float(a.mean()), "B": float(b.mean()), "diff": float(d.mean()),
            "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}


NUM["ab"] = {"all": ab(ids)} | {c: ab([t for t in ids if T[t].category == c]) for c in CATS}
NUM["counts"] = {r["a"]: r["n"] for r in store.q(
    "SELECT CASE WHEN arm LIKE 'X1:%' THEN 'X1' ELSE arm END a, COUNT(*) n FROM generations GROUP BY a")}
NUM["counts"]["previews"] = store.q("SELECT COUNT(*) n FROM previews")[0]["n"]
NUM["counts"]["evaluated_images"] = store.q("SELECT COUNT(DISTINCT image_sha) n FROM evaluations WHERE evaluator=?", (EV,))[0]["n"]
NUM["seconds_per_image"] = store.q("SELECT AVG(seconds) s FROM generations WHERE arm IN ('A','B')")[0]["s"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True, gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.06})
rows = CATS + ["all"]
y = np.arange(len(rows))[::-1].astype(float)
y[-1] -= 0.35  # set the overall row apart
h = 0.34
for off, arm, col, lab in ((h / 2 + 0.02, "A", BLUE, "Raw prompt"), (-h / 2 - 0.02, "B", ORANGE, "LLM rewrite")):
    vals = [NUM["ab"][c][arm] for c in rows]
    ax1.barh(y + off, vals, height=h, color=col, label=lab)
    for yy, v in zip(y + off, vals):
        ax1.text(v + 0.012, yy, f"{v:.2f}", va="center", fontsize=7.5, color=INK2)
ax1.set_yticks(y, [LABEL[c] for c in CATS] + ["All tasks"])
ax1.set_xlim(0, 1.12)
ax1.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax1.set_xlabel("Fraction of requirements met")
ax1.xaxis.grid(True, color=GRID, lw=0.8)
ax1.set_axisbelow(True)
ax1.tick_params(length=0)
ax1.set_ylim(y.min() - 0.6, y.max() + 0.6)
fig.legend(*ax1.get_legend_handles_labels(), loc="upper left", ncol=2, fontsize=8, handlelength=1.2, bbox_to_anchor=(0.12, 1.0))
for r_, y_ in zip(rows, y):
    s_ = NUM["ab"][r_]
    ax2.plot([s_["lo"], s_["hi"]], [y_, y_], color=INK2, lw=2, solid_capstyle="round")
    ax2.plot(s_["diff"], y_, "o", ms=7, color=ORANGE, mec=SURF, mew=1.5)
ax2.axvline(0, color=AXIS, lw=1)
ax2.set_xlabel("Rewrite minus raw (95% interval)")
ax2.xaxis.grid(True, color=GRID, lw=0.8)
ax2.set_axisbelow(True)
ax2.tick_params(length=0)
ax2.spines["left"].set_visible(False)
ax2.set_xlim(-0.2, 0.2)
save(fig, "ab")

# ------------------------------------------------------------------ predictor validity
S2 = json.loads((config.DATA.parent / "results" / "stage2_v2.json").read_text())
NUM["stage2"] = S2
# step labels are 1-based iteration counts: capture index 3 is the 4th of 30 iterations, index 6 the 7th
ROWS = [("t2_text+encoder", "Text + text-encoder features (before generation)", BLUE),
        ("attn_upto3", "Cross-attention through iteration 4", BLUE),
        ("attn_upto6", "Cross-attention through iteration 7", BLUE),
        ("preview_step3", "Early preview at iteration 4", ORANGE),
        ("preview_step6", "Early preview at iteration 7", ORANGE),
        ("all_upto6+preview", "Preview at 7 + all internals", AQUA)]
KIND_LABEL = {"presence": "Object present", "color": "Colour correct", "count": "Count correct", "spatial": "Spatial relation"}
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.9), sharey=True, gridspec_kw={"wspace": 0.1})
for ax, kind in zip(axes, ("presence", "color", "count", "spatial")):
    k = S2["by_kind"][kind]
    for i, (key, lab, col) in enumerate(ROWS):
        yv = len(ROWS) - 1 - i
        ax.plot(k[key]["ci"], [yv, yv], color=INK2, lw=1.8, solid_capstyle="round")
        ax.plot(k[key]["auc"], yv, "o", ms=7, color=col, mec=SURF, mew=1.5)
        ax.text(min(k[key]["ci"][1] + 0.02, 0.93), yv + 0.28, f"{k[key]['auc']:.2f}", fontsize=7, color=INK2, ha="center")
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.set_xlim(0.28, 0.95)
    ax.set_xticks([0.5, 0.7, 0.9])
    ax.set_ylim(-0.6, len(ROWS) - 0.3)
    ax.set_title(f"{KIND_LABEL[kind]}\n{k['tasks']} tasks, {k['n']} checks", fontsize=8.5, color=INK, loc="left")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
axes[0].set_yticks(range(len(ROWS))[::-1], [r[1] for r in ROWS])
fig.supxlabel("AUROC on held-out tasks (0.5 = chance, bar = 95% interval)", fontsize=8.5, color=INK2, y=-0.06)
handles = [plt.Line2D([], [], marker="o", ls="", ms=7, color=c, label=l) for c, l in
           ((BLUE, "Model internals"), (ORANGE, "Decoded early preview"), (AQUA, "Both combined"))]
fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.13))
save(fig, "auroc")

# ------------------------------------------------------------------ seed selection at equal compute
rows = analysis.build_dataset(store, ("A", "B"))
pg = defaultdict(lambda: {"y": [], "p3": [], "p6": []})
meta = {}
for r in rows:
    g = pg[r["gen_id"]]
    g["y"].append(r["y"])
    meta[r["gen_id"]] = (r["task"], r["arm"])
    for st in (3, 6):
        pv = r["preview"].get(st)
        if pv is not None:
            g[f"p{st}"].append(pv[0] if r["kind"] == "count" or pv[1] is None else pv[1])
cells = defaultdict(list)
for gid, g in pg.items():
    cells[meta[gid]].append((np.mean(g["y"]), np.mean(g["p3"]), np.mean(g["p6"])))
# ALL prompt-and-arm cells are kept (review 2026-11-12: dropping cells where seeds agree conditions on
# the outcome and overstates the gain). "varying" is reported separately as a headroom diagnostic.
sel = {"random": [], "p3": [], "p6": [], "oracle": [], "varies": []} | {f"best{k}": [] for k in (2, 3, 4)}
for c in cells.values():
    ys = np.array([x[0] for x in c])
    if len(c) < 8:
        continue
    sel["random"].append(ys.mean())
    sel["oracle"].append(ys.max())
    sel["varies"].append(ys.max() != ys.min())
    for key, j in (("p3", 1), ("p6", 2)):
        ps = np.array([x[j] for x in c])
        sel[key].append(ys[np.flatnonzero(np.isclose(ps, ps.max(), rtol=1e-6, atol=1e-9))].mean())
    for k in (2, 3, 4):
        sel[f"best{k}"].append(np.mean([ys[list(cmb)].max() for cmb in itertools.combinations(range(len(ys)), k)]))
vary = np.array(sel.pop("varies"))
SEL = {k: float(np.mean(v)) for k, v in sel.items()} | {"cells": len(sel["random"])}
SEL["varying"] = {k: float(np.array(v)[vary].mean()) for k, v in sel.items()} | {"cells": int(vary.sum())}
SEL["a3"] = S2["seed_selection"]["attn_upto3"]["all"]["chosen"]
SEL["a6"] = S2["seed_selection"]["attn_upto6"]["all"]["chosen"]
# paired task-bootstrap interval for preview screening minus complete best-of-3
task_of = [k[0] for k, c in cells.items() if len(c) >= 8]
d = np.array(sel["p6"]) - np.array(sel["best3"])
per_task = np.array([d[[i for i, t in enumerate(task_of) if t == u]].mean() for u in sorted(set(task_of))])
bs = [rng.choice(per_task, len(per_task)).mean() for _ in range(5000)]
SEL["p6_minus_best3"] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
# Costs from phase timings MEASURED on this GPU (precog timing), in full-generation equivalents.
# Still a replay, not an executed policy: no stop-and-resume run was timed end to end.
TM = json.loads((config.DATA.parent / "results" / "timing_4090.json").read_text())
JUDGE = 0.25  # s per image, from the eval log (240 images in 59 s)
F = TM["full_s"]
SEL["cost"] = {"random": 1.0, "oracle": 8 * (F + JUDGE) / F} | {f"best{k}": k * (F + JUDGE) / F for k in (2, 3, 4)}
for s in (3, 6):
    part, partc = TM["partial_s"][str(s)], TM["partial_capture_s"][str(s)]
    SEL["cost"][f"p{s}"] = (8 * (part + TM["decode_s"] + JUDGE) + F - part) / F
    SEL["cost"][f"a{s}"] = (8 * partc + F - part) / F
SEL["timing"] = TM
NUM["seed_selection"] = SEL

fig, ax = plt.subplots(figsize=(5.6, 3.0))
full = ["random", "best2", "best3", "best4", "oracle"]
ax.plot([SEL["cost"][k] for k in full], [SEL[k] for k in full], "-", color=BLUE, lw=2, zorder=2)
ax.plot([SEL["cost"][k] for k in full], [SEL[k] for k in full], "o", ms=8, color=BLUE, mec=SURF, mew=2, zorder=3,
        label="Finish k seeds, keep the best")
names = {"random": "1 seed", "best2": "best of 2", "best3": "best of 3", "best4": "best of 4", "oracle": "best of 8"}
for k in full:
    ax.annotate(f"{names[k]}\n{SEL[k]:.2f}", (SEL["cost"][k], SEL[k]), textcoords="offset points",
                xytext=(-6, 10) if k == "random" else (-8, 8), fontsize=7.5, color=INK2,
                ha="right")
for k, lab, col, leg in (("p3", "iteration 4", ORANGE, "Screen 8 seeds by early preview, finish one"),
                         ("p6", "iteration 7", ORANGE, None),
                         ("a3", "iteration 4", AQUA, "Screen 8 seeds by attention, finish one"),
                         ("a6", "iteration 7", AQUA, None)):
    ax.plot(SEL["cost"][k], SEL[k], "o", ms=9, color=col, mec=SURF, mew=2, zorder=4, label=leg)
    off, ha = {"p3": ((12, -2), "left"), "p6": ((12, -6), "left"), "a3": ((-16, -28), "center"), "a6": ((18, -28), "center")}[k]
    ax.annotate(f"{lab}\n{SEL[k]:.2f}", (SEL["cost"][k], SEL[k]), textcoords="offset points", xytext=off,
                fontsize=7.5, color=INK2, ha=ha, va="center" if k in ("p3", "p6") else "baseline")
ax.set_xlabel("Compute spent, in full-generation equivalents")
ax.set_ylabel("Fraction of requirements met")
ax.set_xlim(0.2, 9.2)
ax.set_ylim(0.66, 0.97)
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=1, fontsize=8, bbox_to_anchor=(0.5, 1.2))
save(fig, "seeds")

# ------------------------------------------------------------------ preview strip
prev = {(p["gen_id"], p["step"]): p["image_sha"] for p in store.q("SELECT * FROM previews")}
want = [("counting-04", 3), ("binding-06", 2), ("spatial-02", 4), ("complex-00", 2)]
picked = []
for tid, seed in want:
    for g in gens("A"):
        if g["task_id"] == tid and json.loads(g["request"])["seed"] == seed and (g["id"], 6) in prev:
            picked.append(g)
            break
NUM["strip"] = []
fig, axes = plt.subplots(len(picked), 3, figsize=(5.4, 2.0 * len(picked)), gridspec_kw={"wspace": 0.03, "hspace": 0.32})
for i, g in enumerate(picked):
    t = T[g["task_id"]]
    for j, (sha, lab) in enumerate(((prev[(g["id"], 3)], "Iteration 4"), (prev[(g["id"], 6)], "Iteration 7"),
                                    (g["image_sha"], "Final"))):
        ax = axes[i, j]
        ax.imshow(Image.open(store.image_path(sha)).resize((384, 384)))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ok = [V.get((sha, t.id, r.id), (None,))[0] for r in t.requirements]
        ax.set_xlabel(f"{lab}: {sum(o == 1 for o in ok)}/{len(ok)} pass", fontsize=7.5, color=INK2, labelpad=2)
    axes[i, 0].set_title(f"Prompt: {t.prompt}", fontsize=8, color=INK, loc="left", pad=3)
    NUM["strip"].append({"task": t.id, "prompt": t.prompt})
save(fig, "previews")

# ------------------------------------------------------------------ attention maps for one spatial task
sp = next(g for g in gens("A") if g["task_id"].startswith("spatial") and json.loads(g["request"])["seed"] == 2
          and T[g["task_id"]].split == "dev")
t = T[sp["task_id"]]
req = next(r for r in t.requirements if r.kind == "spatial")
cap = np.load(store.arrays_path(sp["capture_sha"]))
attn = cap["attn"].astype(np.float32)
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), gridspec_kw={"wspace": 0.05})
img = Image.open(store.image_path(sp["image_sha"])).resize((384, 384))
for ax, (word, step_i) in zip(axes[:3], ((req.obj, 0), (req.obj, 2), (req.obj2, 2))):
    m = attn[step_i, analysis.token_span(t.prompt, word)].mean(0)
    ax.imshow(m, cmap="Blues", interpolation="bilinear")
    ax.set_title(f'"{word}", iteration {int(cap["steps"][step_i]) + 1}', fontsize=8, color=INK2)
axes[3].imshow(img)
axes[3].set_title("Final image", fontsize=8, color=INK2)
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.suptitle(f"Prompt: {t.prompt}", fontsize=8.5, color=INK, y=1.08)
NUM["attn_example"] = {"task": t.id, "prompt": t.prompt}
save(fig, "attnmaps")

# ------------------------------------------------------------------ X1 (partial, evaluator-free)
X = analysis.x1(store)
comps = {a: c for a, c in X["components"].items() if c["n"] == 40}
NUM["x1"] = {"complete": len(comps), "total": 88, "proxy_validity": X["proxy_validity"],
             "control_identical": {a: comps[a]["identical"] for a in comps if a.startswith("X1:e0.l11")},
             "components": {a: {k: comps[a][k] for k in ("img_change", "embed_change", "identical")} for a in comps}}
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [12, 32], "wspace": 0.08}, sharey=True)
for ax, enc, nl, name in ((axes[0], 0, 12, "CLIP-L (12 layers)"), (axes[1], 1, 32, "OpenCLIP-bigG (32 layers)")):
    for comp, col, lab in (("attn", BLUE, "Attention block"), ("mlp", ORANGE, "MLP block")):
        xs = [l for l in range(nl) if f"X1:e{enc}.l{l:02d}.{comp}" in comps]
        ys = [comps[f"X1:e{enc}.l{l:02d}.{comp}"]["img_change"] for l in xs]
        if xs:
            ax.plot(xs, ys, "-", color=col, lw=2)
            ax.plot(xs, ys, "o", ms=6, color=col, mec=SURF, mew=1.5, label=lab)
    ax.set_title(name, fontsize=8.5, color=INK, loc="left")
    ax.set_xlim(-0.7, nl - 0.3)
    ax.set_xticks(range(0, nl, 2 if nl == 12 else 4))
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("Layer ablated")
axes[0].set_ylabel("Change in final image (RMS, 0-1)")
axes[0].set_ylim(bottom=-0.005)
axes[1].spines["left"].set_visible(False)
axes[1].legend(loc="upper right", fontsize=8)
save(fig, "x1_layers")

samples_proxy = X["proxy_validity"]
names = list(comps)
fig, ax = plt.subplots(figsize=(3.4, 2.7))
ex = [comps[a]["embed_change"] for a in names]
ey = [comps[a]["img_change"] for a in names]
ax.plot(ex, ey, "o", ms=6, color=BLUE, mec=SURF, mew=1.2)
ax.set_xlabel("Relative change in text embedding")
ax.set_ylabel("Change in final image (RMS)")
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
save(fig, "x1_proxy")

(HERE / "numbers.json").write_text(json.dumps(NUM, indent=1), encoding="utf-8")
print(json.dumps({k: NUM[k] for k in ("counts", "seed_selection", "seconds_per_image")}, indent=1))
print("x1 complete", NUM["x1"]["complete"], "control", NUM["x1"]["control_identical"])
print(json.dumps(NUM["x1"]["proxy_validity"], indent=None))
print("strip", [g["task_id"] for g in picked], "attn", NUM["attn_example"])
