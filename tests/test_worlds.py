"""CPU checks of the hidden-world checker (PLAN.md Part IV). A model number means nothing until these pass:
planted proposals must get exactly the verdict they deserve, and planted agents must land where enumeration says."""
import random
import re

import pytest

from precog.lm import worlds as W
from precog.lm.idea import HELD, TRAINED

FAMS = list(W.MECHS)


def _worlds(fam, n=30, seed=1):
    rng = random.Random(seed)
    return [w for T in W.LEVELS[fam] for _ in range(n) for w in W.make_pair(fam, T, rng)]


@pytest.mark.parametrize("fam", FAMS)
def test_every_action_has_the_same_prior_chance(fam):
    counts = {sum(a in W.TABLE[(fam, m)] for m in W.MECHS[fam]) for a in W.ACTS[fam]}
    assert len(counts) == 1


@pytest.mark.parametrize("fam", FAMS)
def test_planted_proposals_get_the_right_verdict(fam):
    rng = random.Random(3)
    for w in _worlds(fam, 15):
        un, S, F = W.split(w)
        good = [a for a in un if a in W.working(w)]
        bad = [a for a in un if a not in W.working(w)]
        if good:   # a new action that works, in several surface forms
            a = rng.choice(good)
            for text in ("Answer: " + W.show(w, a), "Some working first.\nAnswer: " + W.show(w, a) + ".", "Answer: **" + W.show(w, a).upper() + "**"):
                j = W.judge(w, text)
                assert j["valid"] and j["new"] and j["worked"], text
        if bad:    # a new action that fails
            j = W.judge(w, "Answer: " + W.show(w, rng.choice(bad)))
            assert j["valid"] and j["new"] and not j["worked"]
        for t in S + F:   # a shown trial copied back scores nothing, even a successful one
            j = W.judge(w, "Answer: " + W.show(w, t))
            assert j["valid"] and not j["new"] and not j["worked"]
        n = w["names"]
        order = fam in W.ORDER_FAMS
        for text, why in (("no answer here", "no_answer_line"), ("Answer:", "empty"), ("Answer: " + ("W > X > Y > Z" if order else "X, Y, Z"), "copied_example"),
                          ("Answer: " + n[0] + ", Zzzzz, " + n[1], "unknown_word"), ("Answer: " + n[0] + ", " + n[1], "wrong_size"),
                          ("Answer: " + ", ".join(n[:3] if order else n[:5]), "wrong_size"),
                          ("Answer: " + ", ".join([n[0], n[0], n[1]] + ([n[2]] if order else [])), "duplicate"),
                          ("Answer: " + ", ".join(n[:3]) + " or " + ", ".join(n[1:4]), "unknown_word")):
            j = W.judge(w, text)
            assert not j["valid"] and not j["worked"] and j["reason"] == why, (text, j)


@pytest.mark.parametrize("fam", FAMS)
def test_order_matters_only_where_it_should(fam):
    w = _worlds(fam, 1)[0]
    a = W.split(w)[0][0]
    shuffled = list(reversed(a))
    j1, j2 = W.judge(w, "Answer: " + W.show(w, a)), W.judge(w, "Answer: " + W.show(w, shuffled))
    assert (j1["action"] == j2["action"]) == (fam not in W.ORDER_FAMS)


@pytest.mark.parametrize("fam", list(TRAINED + HELD))
def test_planted_agents_land_on_their_enumerated_rate(fam):
    """Guess, every tweak rule's distribution, the counters and the solver, pushed through render -> text -> judge."""
    rng, ws = random.Random(5), _worlds(fam, 150, seed=9)
    for name, dist_of in (("guess", lambda w: W.tweak_rules(w)["guess"]), ("tweak", lambda w: W.tweak_rules(w)["slot_count"]),
                          ("counter", lambda w: list(W.count_rules(w).values())[0]), ("solver", W.solver)):
        exact = sum(W.pass_rate(w, dist_of(w)) for w in ws) / len(ws)
        got = sum(W.judge(w, "Answer: " + W.show(w, W.draw(dist_of(w), rng)))["worked"] for w in ws) / len(ws)
        assert abs(got - exact) < 4 * (0.25 / len(ws)) ** 0.5, (name, got, exact)
    # ordering of the lines: the solver is at least as good as any other rule, and well above a guess
    g = sum(W.pass_rate(w, W.tweak_rules(w)["guess"]) for w in ws) / len(ws)
    s = sum(W.pass_rate(w, W.solver(w)) for w in ws) / len(ws)
    assert s > g + 0.4
    for w in ws[:40]:                                  # every action the solver proposes is allowed by the largest number of fitting rules
        post = {a: sum(a in W.TABLE[(fam, m)] for m in W.MECHS[fam] if all((t in W.TABLE[(fam, m)]) == o for t, o in zip(W.trials_of(w), w["outs"])))
                for a in W.split(w)[0]}
        assert set(W.solver(w)) == {a for a in post if post[a] == max(post.values())}


@pytest.mark.parametrize("fam", FAMS)
def test_twins_differ_only_in_outcomes(fam):
    rng = random.Random(11)
    words = "|".join(sorted({re.escape(x) for f in W.SKIN.values() for x in f[1:3]}, key=len, reverse=True))
    for T in W.LEVELS[fam]:
        a, b = W.make_pair(fam, T, rng)
        assert a["names"] == b["names"] and a["trials"] == b["trials"] and W.working(a) != W.working(b)
        assert re.sub(words, "_", W.render(a)) == re.sub(words, "_", W.render(b))
        assert all((tuple(t) in W.working(w)) == o for w in (a, b) for t, o in zip(w["trials"], w["outs"]))


@pytest.mark.parametrize("fam", FAMS)
def test_prompt_can_be_read_back(fam):
    """An independent reading of the prompt text recovers the names, the trials and the outcomes."""
    for w in _worlds(fam, 5):
        q = W.render(w)
        good = W.SKIN[fam][1]
        rows = re.findall(r"^\d+\. (.+) -> (.+)$", q, flags=re.M)
        assert len(rows) == len(w["trials"])
        for (txt, out), t, o in zip(rows, w["trials"], w["outs"]):
            a, why = W.parse(w, txt)
            assert why == "ok" and list(a) == (t if fam in W.ORDER_FAMS else sorted(t)) and (out == good) == o
        assert all(n in q for n in w["names"]) and "rule is known" not in q and "rule is known" in W.render(w, stated=True)


def test_evidence_key_ignores_names_and_sees_evidence():
    rng = random.Random(2)
    for fam in ("trio", "relay"):
        a, b = W.make_pair(fam, W.LEVELS[fam][1], rng)
        n = len(a["names"])
        perm = list(range(n))
        rng.shuffle(perm)
        order = fam in W.ORDER_FAMS
        ren = dict(a, trials=[[perm[e] for e in t] if order else sorted(perm[e] for e in t) for t in a["trials"]])
        assert W.evidence_key(ren) == W.evidence_key(a) and W.evidence_sig(ren) == W.evidence_sig(a)
        if a["outs"] != b["outs"]:
            assert W.evidence_key(a) != W.evidence_key(b)


def test_held_out_families_are_not_near_copies_of_trained_ones():
    assert W.overlap("tonic", "trio")["a_inside_b"] and W.overlap("relay", "kiln")["a_inside_b"]   # the audit sees the known nestings
    for a, b in zip(TRAINED, HELD):
        o = W.overlap(a, b)
        assert not o["a_inside_b"] and not o["b_inside_a"] and o["max_jaccard"] < 0.5


def test_halved_world_withholds_every_second_trial():
    w = _worlds("trio", 1)[0]
    h = W.halved(w)
    assert h["trials"] == w["trials"][::2] and len(W.split(h)[0]) == len(W.split(w)[0]) + len(w["trials"]) - len(h["trials"])
    assert W.working(h) == W.working(w)
