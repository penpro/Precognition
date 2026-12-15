"""Tests that kill the worlds.py mutants which survive tests/test_worlds.py + tests/test_idea_pipeline.py.
Written by the mutation-testing review; every test here passes on the unmutated code."""
import random

import pytest

from precog.lm import worlds as W
from precog.lm.idea import HELD, TRAINED

FAMS = list(W.MECHS)


def _worlds(fam, n=30, seed=1):
    rng = random.Random(seed)
    return [w for T in W.LEVELS[fam] for _ in range(n) for w in W.make_pair(fam, T, rng)]


def test_the_last_answer_line_is_the_one_judged():
    for fam in FAMS:
        for w in _worlds(fam, 5):
            un = W.split(w)[0]
            good = [a for a in un if a in W.working(w)]
            bad = [a for a in un if a not in W.working(w)]
            if good and bad:
                j = W.judge(w, "Answer: " + W.show(w, good[0]) + "\nOn reflection.\nAnswer: " + W.show(w, bad[0]))
                assert j["valid"] and j["new"] and not j["worked"] and j["action"] == list(bad[0])
                j = W.judge(w, "Answer: " + W.show(w, bad[0]) + "\nOn reflection.\nAnswer: " + W.show(w, good[0]))
                assert j["worked"] and j["action"] == list(good[0])


def test_extra_names_are_not_trimmed_in_order_families():
    for fam in W.ORDER_FAMS:
        for w in _worlds(fam, 3):
            a = W.split(w)[0][0]
            for text in ("Answer: " + W.show(w, a) + " > " + w["names"][a[0]],            # a fifth name
                         "Answer: " + W.show(w, a) + ", " + W.show(w, a[::-1])):           # two orders on one line
                j = W.judge(w, text)
                assert not j["valid"] and not j["worked"] and j["reason"] == "wrong_size", (text, j)


def test_hidden_rules_match_their_written_definitions():
    """Rows worked out by hand from the sentences in SKIN, not from works()."""
    rows = [  # trio, keys 0 1 2: exactly two of them
        ("trio", (0, 1, 2), (0, 1, 5), True), ("trio", (0, 1, 2), (1, 2, 6), True), ("trio", (0, 1, 2), (0, 1, 2), False),
        ("trio", (0, 1, 2), (0, 4, 5), False), ("trio", (0, 1, 2), (3, 4, 5), False),
        # relay, x=0 y=1: 1 immediately after 0
        ("relay", (0, 1), (2, 0, 1, 3), True), ("relay", (0, 1), (0, 1, 2, 3), True), ("relay", (0, 1), (1, 0, 2, 3), False),
        ("relay", (0, 1), (0, 2, 1, 3), False), ("relay", (0, 1), (0, 2, 3, 1), False),
        # alloy, a=0 b=1 c=2: exactly one of 0 and 1, and 2 absent
        ("alloy", (0, 1, 2), (0, 3, 4), True), ("alloy", (0, 1, 2), (1, 5, 6), True), ("alloy", (0, 1, 2), (0, 1, 3), False),
        ("alloy", (0, 1, 2), (3, 4, 5), False), ("alloy", (0, 1, 2), (0, 2, 3), False),
        # dance, x=0 y=1 z=2: 0 before 1, and 1 next to 2
        ("dance", (0, 1, 2), (0, 1, 2, 3), True), ("dance", (0, 1, 2), (0, 2, 1, 3), True), ("dance", (0, 1, 2), (3, 0, 2, 1), True),
        ("dance", (0, 1, 2), (1, 2, 0, 3), False), ("dance", (0, 1, 2), (0, 1, 3, 2), False), ("dance", (0, 1, 2), (2, 0, 3, 1), False),
        # reserve families
        ("tonic", (0, 1, 2), (0, 1, 3), True), ("tonic", (0, 1, 2), (0, 1, 2), False), ("tonic", (0, 1, 2), (0, 3, 4), False), ("tonic", (0, 1, 2), (1, 3, 4), False),
        ("choir", ((0, 1), (2, 3)), (0, 2, 4), True), ("choir", ((0, 1), (2, 3)), (0, 1, 2), False), ("choir", ((0, 1), (2, 3)), (0, 4, 5), False),
        ("kiln", (0, 1, 2), (0, 1, 2, 3), True), ("kiln", (0, 1, 2), (0, 2, 1, 3), False), ("kiln", (0, 1, 2), (2, 0, 1, 3), True), ("kiln", (0, 1, 2), (1, 0, 3, 2), False),
        ("convoy", (0, 1, 2), (0, 1, 3, 2), True), ("convoy", (0, 1, 2), (0, 1, 2, 3), False), ("convoy", (0, 1, 2), (1, 3, 2, 0), False),
        ("signal", (0, 1, 2), (0, 1, 3, 2), True), ("signal", (0, 1, 2), (0, 3, 2, 1), True), ("signal", (0, 1, 2), (0, 2, 3, 1), False), ("signal", (0, 1, 2), (1, 0, 2, 3), False),
    ]
    for fam, m, a, want in rows:
        assert W.works(fam, m, a) == want, (fam, m, a)
        assert (a in W.TABLE[(fam, m)]) == want
    # how many actions work under one rule, counted by hand (trio: 3 pairs x 4 outsiders; relay: 3! with xy glued; ...)
    assert {f: {len(W.TABLE[(f, m)]) for m in W.MECHS[f]} for f in FAMS} == {
        "tonic": {8}, "trio": {12}, "alloy": {12}, "choir": {12}, "relay": {6}, "kiln": {9}, "convoy": {6}, "signal": {8}, "dance": {6}}


def test_top_keeps_the_highest_score():
    assert W._top(["a", "b", "c"], [1, 3, 2]) == {"b": 1.0}
    assert W._top(["a", "b", "c"], [3, 1, 3]) == {"a": 0.5, "c": 0.5}


@pytest.mark.parametrize("fam", list(TRAINED + HELD))
def test_reference_lines_sit_where_the_plan_says(fam):
    """PLAN.md section 19 gives each family's four lines (computed there by independent rebuilds). 300 pairs per level."""
    plan = {"trio": (0.34, (0.44, 0.47), (0.85, 0.94), (1.00, 1.00)), "relay": (0.25, (0.60, 0.64), (0.95, 1.00), (0.95, 1.00)),
            "alloy": (0.34, (0.41, 0.46), (0.53, 0.56), (0.97, 1.00)), "dance": (0.25, (0.61, 0.65), (0.63, 0.72), (0.95, 1.00))}[fam]
    mean = lambda xs: sum(xs) / len(xs)
    for T in W.LEVELS[fam]:
        rng = random.Random(4000 + T)
        ws = [w for _ in range(300) for w in W.make_pair(fam, T, rng)]
        tw = [{a: W.pass_rate(w, d) for a, d in W.tweak_rules(w).items()} for w in ws]
        ct = [{a: W.pass_rate(w, d) for a, d in W.count_rules(w).items()} for w in ws]
        tweak = max(mean([r[a] for r in tw]) for a in tw[0])
        counter = max(mean([r[a] for r in ct]) for a in ct[0])
        solver = mean([W.pass_rate(w, W.solver(w)) for w in ws])
        assert abs(mean([r["guess"] for r in tw]) - plan[0]) < 0.02
        for got, (lo, hi) in ((tweak, plan[1]), (counter, plan[2]), (solver, plan[3])):
            assert lo - 0.05 <= got <= hi + 0.05, (fam, T, tweak, counter, solver)


@pytest.mark.parametrize("fam", FAMS)
def test_solver_is_the_exact_posterior_pick(fam):
    """Recomputed from works() alone: the rules that fit every shown trial, and the untried actions most of them allow."""
    for w in _worlds(fam, 12, seed=4):
        tr, un = W.trials_of(w), W.split(w)[0]
        fits = [m for m in W.MECHS[fam] if all(W.works(fam, m, t) == o for t, o in zip(tr, w["outs"]))]
        assert fits                                   # the true rule always fits
        post = {a: sum(W.works(fam, m, a) for m in fits) for a in un}
        d = W.solver(w)
        assert set(d) == {a for a in un if post[a] == max(post.values())}
        assert abs(sum(d.values()) - 1) < 1e-9 and len(set(d.values())) == 1


@pytest.mark.parametrize("fam", FAMS)
def test_every_reference_rule_proposes_only_untried_actions(fam):
    for w in _worlds(fam, 10, seed=6):
        tried = set(W.trials_of(w))
        rules = dict(W.tweak_rules(w), **W.count_rules(w), solver=W.solver(w))
        for name, d in rules.items():
            assert d and not set(d) & tried and set(d) <= set(W.ACTS[fam]) and abs(sum(d.values()) - 1) < 1e-9, (fam, name)


@pytest.mark.parametrize("fam", FAMS)
def test_twins_never_share_a_working_set_and_trials_never_repeat(fam):
    rng = random.Random(21)
    for T in W.LEVELS[fam]:
        for _ in range(300):
            a, b = W.make_pair(fam, T, rng)
            assert W.working(a) != W.working(b)
            assert len({tuple(t) for t in a["trials"]}) == T == len(a["trials"]) == len(a["outs"])


@pytest.mark.parametrize("fam", FAMS)
def test_halved_world_keeps_each_kept_trial_with_its_own_outcome(fam):
    for w in _worlds(fam, 5):
        h = W.halved(w)
        assert h["trials"] == w["trials"][::2] and h["outs"] == w["outs"][::2] and h["T"] == len(h["trials"])
        assert all((tuple(t) in W.working(h)) == o for t, o in zip(h["trials"], h["outs"]))


@pytest.mark.parametrize("fam", FAMS)
def test_evidence_key_ignores_names_and_row_order_and_sees_every_outcome(fam):
    rng = random.Random(8)
    order = fam in W.ORDER_FAMS
    for T in W.LEVELS[fam]:
        a, _ = W.make_pair(fam, T, rng)
        perm = list(range(len(a["names"])))
        rng.shuffle(perm)
        rows = list(zip(a["trials"], a["outs"]))
        rng.shuffle(rows)
        ren = dict(a, trials=[[perm[e] for e in t] if order else sorted(perm[e] for e in t) for t, _ in rows], outs=[o for _, o in rows])
        assert W.evidence_key(ren) == W.evidence_key(a) and W.evidence_sig(ren) == W.evidence_sig(a)
        for i in (0, T - 1):                          # one flipped outcome is different evidence
            flip = dict(a, outs=[o != (k == i) for k, o in enumerate(a["outs"])])
            assert W.evidence_key(flip) != W.evidence_key(a)
