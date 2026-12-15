"""Reading of the collective-evolution experiment (collective.py; PLAN.md Part V). CPU only.

It replays every decision from the stored answers (who died, who bred, who was recalled, every training set) and then
applies RULE, which prep wrote into prereg.json before any answer existed. This file is not frozen, so that a fault in the
reading can be mended without touching the evolution; the prereg keeps its hash, and a reading by other code says so.

  python -m precog.lm.collective_read [--root R] [--quick] [--partial]
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from . import collective as C
from . import population, t1b

GATES = {
    "X": ("exchange", "niche minus mute: the same survival rule, births and attempts, but nobody teaches anybody"),
    "E": ("evolved", "the final niche group minus the five founders"),
    "C": ("collective", "the final niche group minus its own best member given as many tries as the group has members"),
    "R": ("survival rule", "niche minus score: worth by what only you solve, against worth by accuracy"),
}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201}
RULE = {
    "score": "Group score: the share of the run's test problems that at least one of the five members solves (one greedy answer "
             "each). The test is never used for a decision.",
    "gates": {k: v[1] for k, v in GATES.items()},
    "interval": "Each gate is one number per run. Its mean over all planned runs gets a 95% t interval over runs. Shown: the whole "
                "interval is above 0. Reversed: all of it is below 0. Otherwise not shown, which is not evidence of no effect.",
    "verdict": "Collective evolution is shown only if X, E and C are all shown. X carries it: planted learners that learn nothing pass "
               "C always (two different bodies beat one mind's tries before any evolution) and E often (selection alone keeps useful "
               "variety), but X at its nominal rate. R is reported beside the verdict and does not decide it.",
    "only_when_complete": "No verdict before every planned run is complete. --partial prints numbers and no verdict.",
    "limits": "A checker that knows the right answer picks it, for the group and for the single member alike. Problems are short and "
              "synthetic, bodies are two, and nothing here measures open-ended growth.",
}


def group(oks: list[np.ndarray]) -> np.ndarray:
    return np.any(oks, axis=0)


def interval(x: list[float]) -> dict:
    n, m = len(x), float(np.mean(x))
    if n < 2:
        return {"mean": m, "low": None, "high": None, "status": "not shown", "per_run": list(map(float, x))}
    h = T975[n - 1] * float(np.std(x, ddof=1)) / n ** 0.5
    return {"mean": m, "low": m - h, "high": m + h, "per_run": list(map(float, x)),
            "status": "shown" if m - h > 0 else "reversed" if m + h < 0 else "not shown"}


def run_numbers(x: dict) -> dict:
    """The gate numbers and the descriptive ones of one replayed run."""
    f = group(x["founders_test"])
    G = {a: group(x["arms"][a]["test"]) for a in C.ARMS}
    solo = {a: float(x["arms"][a]["single"]["ok"].mean()) for a in C.ARMS}
    out = {"C": float(G["niche"].mean()) - solo["niche"], "E": float(G["niche"].mean() - f.mean()),
           "X": float(G["niche"].mean() - G["mute"].mean()), "R": float(G["niche"].mean() - G["score"].mean()),
           "niche_minus_best_single_of_any_arm": float(G["niche"].mean()) - max(solo.values()),
           "founders": {"group": float(f.mean()), "mean_member": float(np.mean(x["founders_test"])),
                        "best_member": float(max(t.mean() for t in x["founders_test"])), "diversity": population.diversity(x["founders_test"]),
                        "best_member_five_tries": float(x["founders_single"]["ok"].mean())},
           "arms": {}}
    for a in C.ARMS:
        t, log = x["arms"][a]["test"], x["arms"][a]["log"]
        gap = sum(i["from_partner_gap"] for i in log)
        out["arms"][a] = {
            "group": float(G[a].mean()), "mean_member": float(np.mean(t)), "best_member": float(max(o.mean() for o in t)),
            "best_member_five_tries": solo[a], "diversity": population.diversity(t),
            "bodies": {b: sum(m["base"] == b for m in x["arms"][a]["final"]) for b in C.TAGS},
            "new_since_founders": int((G[a] & ~f).sum()), "lost_since_founders": int((f & ~G[a]).sum()),
            "gap_examples": gap, "gap_from_second_voice": sum(i["from_voice"][1] for i in log) / max(1, gap),
            "worked_share": sum(i["worked"] for i in log) / max(1, sum(i["n"] for i in log))}
    return out


def read(root=None, quick: bool = False, partial: bool = False) -> dict:
    root = C.load(root, quick).root
    pre = json.loads((root / "prereg.json").read_text(encoding="utf-8"))
    st = C.Study(root, pre["plan"]["runs"], pre["plan"]["sizes"], readonly=True)
    C.check(st, pre)
    bad = t1b.verify_hashes(st.ledger, sorted((root / "answers").glob("*.json")))
    if bad:
        raise SystemExit("stored answers do not match the hash ledger:\n" + "\n".join(bad[:20]))
    now = C.code_hashes(("collective_read",))
    out = {"plan": pre["plan"], "written": pre["written"], "rule": pre["rule"], "reading_code_is_the_preregistered_one": now == pre["read_code"],
           "rule_is_the_preregistered_one": json.loads(json.dumps(RULE)) == pre["rule"], "runs": {}, "missing": {}}
    for r in range(st.runs):
        try:
            out["runs"][str(r)] = run_numbers(C.one_run(st, r))
        except C.Missing as e:
            out["missing"][str(r)] = str(e)
    done = list(out["runs"].values())
    out["gates"] = {k: interval([x[k] for x in done]) for k in GATES} if done else {}
    out["beside"] = {"niche_minus_best_single_of_any_arm": interval([x["niche_minus_best_single_of_any_arm"] for x in done]),
                     "founders_minus_best_founder_five_tries": interval([x["founders"]["group"] - x["founders"]["best_member_five_tries"]
                                                                         for x in done])} if done else {}
    out["verdict"] = verdict(out)
    C._put(root / ("collective_partial.json" if out["missing"] else "collective.json"), json.dumps(out, indent=1))
    show(out, partial)
    return out


def verdict(out: dict) -> str:
    if out["missing"]:
        return f"NOT COMPLETE: {len(out['runs'])} of {out['plan']['runs']} runs"
    s = {k: v["status"] for k, v in out["gates"].items()}
    if all(s[k] == "shown" for k in "XEC"):
        return "COLLECTIVE EVOLUTION SHOWN on problems code can check" + (
            "; the new survival rule beats the old one" if s["R"] == "shown" else "; no survival rule is credited")
    return "collective evolution not shown: " + ", ".join(f"{GATES[k][0]} {s[k]}" for k in "XEC")


def show(out: dict, partial: bool = False) -> None:
    n = lambda v: "  n/a " if v is None else f"{v:+.3f}"
    print(f"Collective evolution: {len(out['runs'])} of {out['plan']['runs']} runs, frozen {out['written']}")
    if not out["reading_code_is_the_preregistered_one"]:
        print("NOTE: collective_read.py has changed since the prereg" + ("" if out["rule_is_the_preregistered_one"] else ", AND SO HAS THE RULE"))
    if out["missing"] and not partial:
        print(f"{out['verdict']}\nmissing: {out['missing']}\nNo numbers before every run is complete (--partial prints them, with no verdict).")
        return
    print(f"\n{'':9}{'group':>8}{'mean':>8}{'best':>8}{'best x5':>9}{'differ':>8}{'new':>6}{'lost':>6}  bodies {'/'.join(C.TAGS)}")
    for r, x in out["runs"].items():
        f = x["founders"]
        print(f"run {r}\n founders{f['group']:8.3f}{f['mean_member']:8.3f}{f['best_member']:8.3f}{f['best_member_five_tries']:9.3f}{f['diversity']:8.3f}")
        for a, v in x["arms"].items():
            print(f" {a:8}{v['group']:8.3f}{v['mean_member']:8.3f}{v['best_member']:8.3f}{v['best_member_five_tries']:9.3f}{v['diversity']:8.3f}"
                  f"{v['new_since_founders']:6d}{v['lost_since_founders']:6d}  {'/'.join(str(v['bodies'][t]) for t in C.TAGS)}")
    print("\ngates: mean over runs (95% t interval over runs), per run")
    for k, g in out["gates"].items():
        print(f"  {k} {GATES[k][0]:14}{n(g['mean'])} ({n(g['low'])}, {n(g['high'])})  {' '.join(n(v) for v in g['per_run'])}  "
              f"{'' if out['missing'] else g['status']}")
        print(f"      {GATES[k][1]}")
    for k, b in out["beside"].items():
        print(f"  beside C, {k.replace('_', ' ')}: {n(b['mean'])} ({n(b['low'])}, {n(b['high'])})")
    print(f"\n{out['verdict']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="precog.lm.collective_read")
    ap.add_argument("--root", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--partial", action="store_true", help="print the numbers of the finished runs, without a verdict")
    a = ap.parse_args(argv)
    raise SystemExit(1 if read(a.root, a.quick, a.partial)["missing"] else 0)


if __name__ == "__main__":
    main()
