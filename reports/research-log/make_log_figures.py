"""Figures for the research-log entries added after the early findings.
Run from the repo root:  ../.venv/Scripts/python.exe reports/research-log/make_log_figures.py
CPU only. Reads ../results/*.json and ../data/lm/evals/*.json; writes PNGs to reports/research-log/fig/.
The LM figure shows whatever variants have been evaluated so far, so it can be rebuilt as the run proceeds.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2]  # D:\Precognition
FIG = HERE / "fig"
BLUE, ORANGE, GREEN, GREY = "#2F6DB5", "#D9772B", "#3D8F5A", "#8A8983"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def spatial():
    s = json.loads((WORK / "results" / "spatial_ext_darktower.json").read_text())
    steps = s["steps"]
    x = [k + 1 for k in steps]  # capture index -> iteration
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for key, label, col in (("attn_agree_raw_step", "Attention: one raw feature, nothing fitted", GREEN),
                            ("attn_upto", "Attention: fitted model", BLUE),
                            ("preview_step", "Decoded preview", ORANGE)):
        y = [s[f"{key}{k}"]["auc"] for k in steps]
        lo = [s[f"{key}{k}"]["ci"][0] for k in steps]
        hi = [s[f"{key}{k}"]["ci"][1] for k in steps]
        ax.plot(x, y, "-o", color=col, label=label, lw=2, ms=5)
        ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
    ax.axhline(0.5, color=GREY, lw=1, ls="--")
    ax.set_xticks(x)
    ax.set_xlabel("Iteration (of 30)")
    ax.set_ylabel("AUROC, held-out prompts")
    ax.set_ylim(0.45, 0.9)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "spatial_steps.png", dpi=200)
    plt.close(fig)


def lm():
    ev = WORK / "data" / "lm" / "evals"
    def acc(model, variant):
        p = ev / f"{model}__{variant}__test.json"
        return json.loads(p.read_text())["acc"] if p.exists() else None
    conds = (("base", "Before"), ("partner", "Partner's\nverified work"), ("self", "Own\nverified work"),
             ("gt_same", "Answers only,\nno working"), ("partner_unverified", "Partner's work,\nunchecked"))
    names = {"qwen": "Qwen2.5-1.5B (student)", "smol": "SmolLM2-1.7B (student)"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    out = {}
    for ax, m in zip(axes, names):
        base = acc(m, "base")
        ax.set_xlim(-0.6, len(conds) - 0.4)
        for i, (c, label) in enumerate(conds):
            vals = [base] if c == "base" else [acc(m, f"r1_{m}_{c}_s{k}") for k in range(3)]
            vals = [v for v in vals if v is not None]
            if not vals:
                ax.text(i, 0.42, "pending", ha="center", fontsize=7.5, color=GREY, rotation=90)
                continue
            y = float(np.mean(vals))
            ax.bar(i, y, color=GREY if c == "base" else BLUE if c == "partner" else ORANGE, width=0.65)
            ax.plot([i] * len(vals), vals, "k.", ms=5)
            ax.text(i, y + 0.012, f"{y:.3f}", ha="center", fontsize=8.5)
            out.setdefault(m, {})[c] = [round(v, 4) for v in vals]
        if base is not None:
            ax.axhline(base, color=GREY, lw=1, ls="--")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([l for _, l in conds], fontsize=7)
        ax.set_title(names[m], fontsize=10)
        ax.set_ylim(0.4, 0.75)
    axes[0].set_ylabel("Test accuracy (600 problems)")
    fig.tight_layout()
    fig.savefig(FIG / "lm_r1.png", dpi=200)
    plt.close(fig)
    (HERE / "lm_numbers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


def loop():
    """Multi-round loop (run on the second machine): test accuracy by round, both arms."""
    s = json.loads((WORK / "results" / "lm_loop_summary.json").read_text(encoding="utf-8"))
    names = {"qwen": "Qwen2.5-1.5B", "smol": "SmolLM2-1.7B", "either_model": "Either model solves it"}
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    for ax, m in zip(axes, names):
        for arm, colour, label in (("self", "#888888", "own checked work only"),
                                   ("mutual", "#1f6fb4", "partner fills the gaps")):
            y = s["test_acc"][f"{arm}:{m}"]
            ax.plot(range(len(y)), y, marker="o", color=colour, label=label)
        ax.set_xticks(range(s["rounds"] + 1))
        ax.set_xlabel("Round (0 = untrained)")
        ax.set_title(names[m], fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Test accuracy (600 problems)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "lm_loop.png", dpi=200)
    plt.close(fig)


def population():
    """Population of five: selection against random replacement, by generation."""
    panels = (("test_mean", "Average member"), ("test_any_member", "Group (any member solves it)"),
              ("diversity", "Diversity between members"), (None, "Members with the Qwen body"))
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.9))
    for arm, colour, label in (("drift", "#888888", "random replacement"), ("select", "#1f6fb4", "weakest dies, top two breed")):
        h = json.loads((WORK / "data" / "lm_pop" / f"pop_{arm}.json").read_text(encoding="utf-8"))
        for ax, (key, title) in zip(axes, panels):
            y = [g[key] if key else g["bodies"]["qwen"] for g in h]
            ax.plot(range(len(y)), y, marker="o", ms=3, color=colour, label=label)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Generation")
            ax.grid(alpha=0.25)
    axes[0].set_ylabel("Test accuracy")
    axes[0].legend(fontsize=6.5, frameon=False)
    axes[3].set_ylim(-0.3, 5.3)
    fig.tight_layout()
    fig.savefig(FIG / "lm_pop.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    spatial()
    lm()
    loop()
    population()
