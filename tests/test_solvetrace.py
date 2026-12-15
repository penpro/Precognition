"""S+, the solver as a checked generate-and-test trace (precog/lm/solvetrace.py; PLAN.md section 21b). CPU only."""
import re

import pytest

from precog.lm import solvetrace as ST
from precog.lm import t3a
from precog.lm import worlds as W


def _trained(ws):
    return [w for w in ws if w["family"] in ST.CLASSES]


def test_the_traces_best_set_is_the_exact_solvers_on_every_trained_world(t2):
    for w in _trained(t2.dev) + t2.pool:
        best, _ = ST.pickset(w, ST.steps(w)[2])
        assert set(best) == {a for a, p in W.solver(w).items() if p > 0}, w["id"]


def test_t2s_solver_taught_answers_are_regenerated_and_every_s_plus_trace_checks(t2):
    o, rate = t3a.solver_answers(t2.cfg, 0, t2.cfg.per_cell, t2.pool)
    assert rate == pytest.approx(0.988, abs=5e-4)                   # T2's log, seed 0, arm O
    for w, a in zip(t2.pool, o):
        c = ST.check(w, ST.trace(w, a))
        assert c["all_correct"] and c["complete"] and c["consistent"], (w["id"], c["errors"])
        assert tuple(W.judge(w, ST.trace(w, a))["action"]) == tuple(a)


def test_the_trace_refuses_an_answer_outside_the_best_set(t2):
    for w in _trained(t2.dev)[:200]:
        best = set(ST.pickset(w, ST.steps(w)[2])[0])
        other = [a for a in W.split(w)[0] if a not in best]
        if other:
            with pytest.raises(AssertionError):
                ST.trace(w, other[0])
            return
    pytest.fail("no world with an untried action outside the best set")


def _lines(text):
    return text.split("\n")


def corruptions(w, text):
    """Each a single false claim in a correct trace, where the world allows it."""
    L = _lines(text)
    cls, noun = w["family"], ST.NOUN[w["family"]]
    cand = [k for k, x in enumerate(L) if re.match(r"^[A-Za-z >]+: (fits|\d+ .*)$", x) and not x.startswith("Fits:")]
    elim = [k for k in cand if not L[k].endswith(": fits")]
    fits = [k for k in cand if L[k].endswith(": fits")]
    out = {}
    if elim:
        k = elim[0]
        head, rest = L[k].split(": ", 1)
        j = int(rest.split(" ", 1)[0])
        other = next(x for x in range(1, len(w["trials"]) + 1) if x != j)
        out["wrong_trial"] = _lines(text)[:k] + [f"{head}: {other} {rest.split(' ', 1)[1]}"] + L[k + 1:]
        ev = rest.split(" ", 1)[1]
        swapped = (re.sub(r"has (\d)", lambda m: f"has {(int(m.group(1)) + 1) % 4}", ev) if cls == "trio"
                   else ev.replace("lacks it", "HAS").replace("has it", "lacks it").replace("HAS", "has it"))
        out["wrong_evidence"] = L[:k] + [f"{head}: {j} {swapped}"] + L[k + 1:]
        out["dropped_candidate"] = L[:k] + L[k + 1:]
        fl = next(i for i, x in enumerate(L) if x.startswith("Fits:"))       # an eliminated candidate claimed to fit, in both places
        out["false_fit"] = L[:k] + [f"{head}: fits"] + L[k + 1:fl] + [L[fl].replace("Fits: none", "Fits:") + f"; {head}"] + L[fl + 1:]
    if fits:
        k = fits[0]
        head = L[k].split(": ", 1)[0]
        out["hidden_fit"] = L[:k] + [f"{head}: 1 has 0, {ST._bad(cls)}" if cls == "trio" else f"{head}: 1 lacks it, {ST._bad(cls)}"] + L[k + 1:]
        fl = next(i for i, x in enumerate(L) if x.startswith("Fits:"))
        surv = [p.strip() for p in L[fl].split(":", 1)[1].split(";")]
        out["survivor_left_off"] = L[:fl] + ["Fits: " + ("; ".join(surv[1:]) or "none")] + L[fl + 1:]
    i0 = ST.steps(w)[0]
    later = [i for i, o in enumerate(w["outs"]) if o and i != i0]
    if i0 is not None and later:
        out["later_anchor"] = L[:1] + [L[1].replace(f"{noun.capitalize()} {i0 + 1} ", f"{noun.capitalize()} {later[0] + 1} ", 1)] + L[2:]
    tried = W.trials_of(w)[0]
    out["tried_answer"] = L[:-1] + [f"Answer: {W.show(w, tried)}"]
    best = set(ST.pickset(w, ST.steps(w)[2])[0])
    other = [a for a in W.split(w)[0] if a not in best]
    if other:
        out["answer_not_best"] = L[:-1] + [f"Answer: {W.show(w, other[0])}"]
    return {k: "\n".join(v) for k, v in out.items()}


def test_every_single_false_claim_is_caught(t2):
    seen = {}
    for w in _trained(t2.dev)[::3]:
        a = min(ST.pickset(w, ST.steps(w)[2])[0])
        text = ST.trace(w, a)
        assert ST.check(w, text)["all_correct"]
        for name, bad in corruptions(w, text).items():
            c = ST.check(w, bad)
            assert not c["all_correct"], (w["id"], name, bad)
            seen[name] = seen.get(name, 0) + 1
    want = {"wrong_trial", "wrong_evidence", "dropped_candidate", "false_fit", "hidden_fit", "survivor_left_off", "later_anchor",
            "tried_answer", "answer_not_best"}
    assert set(seen) == want and min(seen.values()) >= 5, seen


def test_check_never_raises_on_junk(t2):
    w = _trained(t2.dev)[0]
    for junk in ["", "Answer:", "Fits: none", ":\n:\n1 2 3: 9 has 9, x", "Shift 99 opens: Zed.\nAnswer: Zed", "a" * 5000]:
        r = ST.check(w, junk)
        assert not r["all_correct"]


def test_the_twin_prefix_names_no_answer_and_a_perfect_follower_reproduces_the_design(t2):
    dev = t2.dev
    for i, w in enumerate(dev):
        if w["family"] in ST.CLASSES:
            p = ST.twin_prefix(dev[i ^ 1])
            assert "Fits:" not in p and "Answer" not in p and "New " not in p and p.endswith("\n")
    got = {}
    for f in ST.CLASSES:
        own = [W.pass_rate(w, ST.follow(w, ST.twin_prefix(w))) for w in dev if w["family"] == f]
        twin = [W.pass_rate(w, ST.follow(w, ST.twin_prefix(dev[i ^ 1]))) for i, w in enumerate(dev) if w["family"] == f]
        got[f] = (sum(own) / len(own), sum(twin) / len(twin))
    # ../results/t3_design_2026-12-04/transmit/out/prefill.json: S own-prefix and twin-prefix follower
    assert got["trio"] == pytest.approx((0.999, 0.320), abs=5e-4)
    assert got["relay"] == pytest.approx((0.969, 0.175), abs=5e-4)
