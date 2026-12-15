"""The fit-rule procedure and its checker (PLAN.md 21b; precog/lm/fitrule.py). CPU only.

The procedure must land exactly on the design's measured lines; every teacher trace must pass every part of the check;
planted corruptions must fail the parts they must; a second, string-level evaluator must agree with the checker on every
rule; and eight deliberately broken checkers must each turn the suite red."""
import random
import re

import numpy as np
import pytest

from precog.lm import fitrule as FR
from precog.lm import t1b
from precog.lm import worlds as W


def _sample(dev, per_cell=25):
    """The first per_cell twin pairs of every cell of T2's dev worlds (all four families, both levels)."""
    seen, out = {}, []
    for i in range(0, len(dev), 2):
        c = (dev[i]["family"], dev[i]["T"])
        if seen.get(c, 0) < per_cell:
            seen[c] = seen.get(c, 0) + 1
            out += [dev[i], dev[i + 1]]
    return out


def test_the_language_has_the_designed_size():
    assert len(FR.group_literals()) == 217 and len(FR.order_literals()) == 48
    assert len(FR.lang("group").terms) == 4809 and len(FR.lang("order").terms) == 780
    for shape in ("group", "order"):
        L = FR.lang(shape)
        assert len(set(L.masks.tolist())) == len(L.terms)                          # one rule per working set
        assert all(1 <= len(t) <= FR.MAX_LITERALS for t in L.terms)
        assert all(L.mask_of(t) == int(m) for t, m in zip(L.terms[:300], L.masks[:300]))


@pytest.mark.parametrize("shape,fam", [("group", "trio"), ("order", "relay")])
def test_every_rule_reads_back_and_both_evaluators_agree(shape, fam):
    """Each rule of the language, written out, parses back to the same working set, and the string-level evaluator
    (t1b.rule_true, no shared code) agrees with fitrule on every action."""
    w = W.make_pair(fam, W.LEVELS[fam][0], random.Random(1))[0]
    L = FR.lang(shape)
    for t, m in zip(L.terms, L.masks):
        text = FR.rule_text(t, w["names"])
        back = FR.parse_rule(text, w["names"], shape)
        assert back is not None and L.mask_of(back) == int(m), text
        for a in L.A:
            assert t1b.rule_true(text, [w["names"][e] for e in a]) == FR.allows(t, a), (text, a)


def test_the_procedure_lands_on_the_designs_measured_lines(t2):
    """FR3 0.918 trained / 0.749 held out; trio 0.910, relay 0.927, alloy 0.832, dance 0.665; and a perfect follower of the
    twin's forced line drops exactly FR3's evidence difference, 0.669 / 0.478 (design: transfer/lines.out)."""
    by, drop = {}, {}
    for i, w in enumerate(t2.dev):
        d = FR.propose(w)[0]
        f = FR.follow(w, FR.twin_prefix(t2.dev[i ^ 1]))
        assert f == FR.propose(t2.dev[i ^ 1])[0]            # same names and trials, so the same untried actions
        by.setdefault(w["side"], []).append(W.pass_rate(w, d))
        by.setdefault(w["family"], []).append(W.pass_rate(w, d))
        drop.setdefault(w["side"], []).append(W.pass_rate(w, d) - W.pass_rate(w, f))
    got = {k: round(float(np.mean(v)), 3) for k, v in by.items()}
    assert got == {"trained": 0.918, "held_out": 0.749, "trio": 0.910, "relay": 0.927, "alloy": 0.832, "dance": 0.665}
    assert {k: round(float(np.mean(v)), 3) for k, v in drop.items()} == {"trained": 0.669, "held_out": 0.478}


def test_the_teacher_never_reads_the_hidden_rule_and_proposes_only_untried_actions(t2):
    for w in _sample(t2.dev, 10):
        blind = {k: v for k, v in w.items() if k != "mech"}
        d, listed, best = FR.propose(blind)
        # only rules at the highest fit are listed: three, or fewer when fewer share it
        assert abs(sum(d.values()) - 1) < 1e-12 and not set(d) & set(W.trials_of(w)) and len(listed) == min(FR.K_LISTED, len(FR.ranked(w)[0]))
        assert d == FR.propose(w)[0]


def test_every_teacher_trace_passes_every_part(t2):
    """Every action FR3 may propose, in every dev world: all parts true, and 'worked' is the judge's verdict."""
    for w in t2.dev:
        d, listed, best = FR.propose(w)
        for a in d:
            c = FR.check(w, FR.trace(w, listed, best, a))
            assert all(c[k] for k in FR.PARTS[:-1]) and c["fits_every_trial"] and c["n_rules"] == len(listed), (w["id"], c)
            assert c["worked"] == (a in W.working(w))


def test_planted_corruptions_fail_the_parts_they_must(t2):
    counts, bad = t1b.trace_suite(t2.dev)
    assert not bad, bad[:5]
    assert counts["teacher"] == len(t2.dev) and counts["false_claim"] == len(t2.dev) and counts["later_rules"] > 2000
    assert counts["swapped_name"] > 3000 and counts["two_answers"] == len(t2.dev)


@pytest.mark.parametrize("name", list(t1b.BROKEN_TRACE_CHECKERS))
def test_each_broken_trace_checker_turns_the_suite_red(t2, name):
    ws = _sample(t2.dev)
    assert not t1b.trace_suite(ws)[1]
    with t1b.breaking(name):
        assert t1b.trace_suite(ws)[1], f"{name} was not caught"
    assert not t1b.trace_suite(ws[:20])[1]                  # restored


def test_the_strict_reader_refuses_what_is_not_in_the_language():
    w = W.make_pair("trio", 12, random.Random(2))[0]
    n = w["names"]
    ok = f"exactly two of {n[0]}, {n[1]} and {n[2]}"
    assert FR.parse_rule(ok, n, "group") == (("cnt", (0, 1, 2), 2),)
    for bad in (f"Exactly two of {n[0]}, {n[1]} and {n[2]}", f"exactly two of {n[0]}, {n[1]}, {n[2]}", f"none of {n[0]}",
                f"exactly three of {n[0]}, {n[1]} and {n[2]}", f"both of {n[0]}, {n[1]} and {n[2]}", f"with Zorblat",
                f"with {n[0]} and {n[1]}", f"{n[0]} before {n[1]}", f"exactly one of {n[0]} and {n[0]}", ""):
        assert FR.parse_rule(bad, n, "group") is None, bad
    r = W.make_pair("relay", 10, random.Random(2))[0]
    m = r["names"]
    assert FR.parse_rule(f"{m[0]} next to {m[1]}", m, "order") == FR.parse_rule(f"{m[1]} next to {m[0]}", m, "order")
    for bad in (f"{m[0]} straight after {m[1]}", f"{m[0]} before {m[0]}", f"{m[0]} first", f"with {m[0]}", f"{m[0]} Before {m[1]}"):
        assert FR.parse_rule(bad, m, "order") is None, bad
    assert FR.parse_rule(f"{m[0]} before {m[1]}; {m[2]} next to {m[3]}", m, "order") == (("bef", 0, 1), ("adj", 2, 3))


def test_the_check_reads_only_the_first_line_header_and_never_raises():
    rng = random.Random(3)
    w = W.make_pair("relay", 10, rng)[0]
    d, listed, best = FR.propose(w)
    good = FR.trace(w, listed, best, min(d))
    assert FR.check(w, "Working first.\n" + good)["rules_parse"] is False         # the trace must open the answer
    junk = ["", "Fit", "Fit all 10:", "Fit all ten: x", "Fit 3 of 10: | |", "Answer: " + W.show(w, min(d)), "\n\n|||;;;",
            "Fit all 10: " + "; ".join([f"{w['names'][0]} before {w['names'][1]}"] * 3)]
    for t in junk + ["".join(rng.choice("Fit all 10:;|, \nAnswer>" + "".join(w["names"])) for _ in range(80)) for _ in range(300)]:
        c = FR.check(w, t)
        assert set(FR.PARTS) <= set(c)


def test_follow_reads_the_rules_and_ignores_the_claim():
    w, twin = W.make_pair("trio", 8, random.Random(5))
    line = FR.teacher_line(twin)
    wrong_claim = re.sub(r"^Fit (all \d+|\d+ of \d+)", "Fit 1 of 8", line)
    assert FR.follow(w, line) == FR.follow(w, wrong_claim) == FR.propose(twin)[0]
    assert FR.follow(w, "Fit all 8: with Zorblat") is None and FR.follow(w, "no header") is None
    assert FR.twin_prefix(twin).endswith("\n") and "Answer" not in FR.twin_prefix(twin)


def test_every_hidden_rule_is_a_rule_of_the_language_except_signals():
    """So on T2's dev families the true rule always fits every shown trial and FR3's line reads "Fit all N" (PLAN.md 21b)."""
    for f in W.MECHS:
        L = FR.lang(FR.shape_of(f))
        masks = {int(m) for m in L.masks}
        inside = [sum(1 << L.index[tuple(a)] for a in W.TABLE[(f, m)]) in masks for m in W.MECHS[f]]
        assert all(inside) if f != "signal" else not any(inside), f
