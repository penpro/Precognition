"""The form controls (precog/lm/inspire_form.py; PLAN.md 21c "Form controls", fork 19 option f). CPU only, quick form runs
only: no form line is ever scored at full size here."""
import argparse
import hashlib
import json
import random
import shutil
import statistics

import pytest

from precog import config
from precog.lm import inspire as I
from precog.lm import inspire_form as F


@pytest.fixture
def fast(monkeypatch):
    """F._fast() for one test: monkeypatch restores what it replaces."""
    for name in ("make_set", "WorldSet", "_say"):
        monkeypatch.setattr(I, name, getattr(I, name))
    F._fast()


def _p(st, fit):
    return {"text": I.fmt(st), "st": st, "fit": fit, "round": 0}


def _rand_st(rng, n):
    return {i: rng.choice(I.BLIND_WEIGHTS) for i in rng.sample(range(len(I.TERMS)), n)}


def _ctx(n, seed, best_terms=None):
    """n contexts of six distinct parents as inspire._parents gives them: the best first, the other five in random order."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        sts = [_rand_st(rng, rng.randint(1, 4)) for _ in range(6)]
        if best_terms:
            sts[0] = _rand_st(rng, best_terms)
        fits = sorted((rng.random() for _ in range(6)), reverse=True)
        rows = [_p(st, f) for st, f in zip(sts, fits)]
        if len({r["text"] for r in rows}) < 6:
            continue
        rest = rows[1:]
        rng.shuffle(rest)
        out.append([rows[0]] + rest)
    return out


# ---------------------------------------------------------------- the loop and the stream are inspire's
@pytest.mark.parametrize("proposer", ["blind", "hill"])
def test_the_dice_operator_through_the_form_loop_writes_inspire_searchs_files_byte_for_byte(tmp_path, monkeypatch, proposer):
    monkeypatch.setattr(config, "DATA", tmp_path)
    ref = I.Cfg(proposer, seed=5, quick=True)
    I.search(ref)
    for name in ("make_set", "WorldSet", "_say"):
        monkeypatch.setattr(I, name, getattr(I, name))
    F._fast()                                           # the cached world sets the real runs use
    cfg = I.Cfg(proposer, seed=5, quick=True)
    cfg.dir = tmp_path / "loop" / ref.dir.name
    F.search(cfg, operator=F._dice_operator)
    assert F._same(cfg.dir, ref.dir)


@pytest.mark.parametrize("form, seed, budget, batch, child", [("shape", 0, 60, 20, None), ("mix", 3, 55, 20, None),
                                                              ("mix", 11, 60, 7, None), ("shape", 2, 60, 20, "copy_best")])
def test_the_form_path_of_the_loop_is_inspire_search_with_the_construction_as_its_operator(tmp_path, monkeypatch, fast, form,
                                                                                          seed, budget, batch, child):
    """Row for row and byte for byte once 'parents' is set aside; copy_best makes every later line a repeat, within a round
    too. The operator draws the construction's own choices from Random(f"{seed}-{rnd}-form"), as the rule says."""
    monkeypatch.setattr(config, "DATA", tmp_path)
    if child == "copy_best":
        monkeypatch.setitem(F.CHILD, form, lambda shown, rng, terms=4: dict(shown[0]["st"]))
    make = F.CHILD[form]
    fc = F.FormCfg(form, seed=seed, budget=budget, batch=batch, quick=True)
    F.search(fc)
    rnd = {"n": 0}

    def op(cfg, archive, rng, n):
        rnd["n"] += 1
        own = random.Random(f"{cfg.seed}-{rnd['n']}-form")
        return [make(shown, own, terms=cfg.terms) for shown, _ in F.stream(cfg, archive, rng, n)]

    monkeypatch.setattr(I, "_children_dice", op)
    ic = I.Cfg("blind", seed=seed, budget=budget, batch=batch, quick=True)
    I.search(ic)
    a = (fc.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines()
    b = (ic.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.dumps({k: v for k, v in json.loads(x).items() if k != "parents"}) for x in a] == b
    fa, fb = (json.loads((d / "final.json").read_text(encoding="utf-8")) for d in (fc.dir, ic.dir))
    fa.pop("levers"), fb.pop("levers")
    assert fa == fb
    if child == "copy_best":
        assert fa["repeats"] > 0.9


def test_the_stream_draws_the_parents_and_nudges_of_the_model_prompts_and_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    run = I.Cfg("blind", seed=2, quick=True)
    I.search(run)
    archive = F._archive_before(F._rows(run.dir), 99)
    q = I.Cfg("qwen", seed=2, wild=0.5, quick=True)         # half the prompts nudged, so the nudge draws are exercised
    nudged = 0
    for rnd in (1, 2, 3):
        a, b = random.Random(f"2-{rnd}"), random.Random(f"2-{rnd}")
        want = I._prompts_model(q, archive, a, 40)
        got = F.stream(q, archive, b, 40)
        assert [I.prompt([(r["fit"], r["text"]) for r in shown], q.terms, nudge) for shown, nudge in got] == want
        assert a.random() == b.random()                        # the same draws consumed, no more, no fewer
        nudged += sum(nudge is not None for _, nudge in got)
    assert 30 < nudged < 90


# ---------------------------------------------------------------- a form run
@pytest.mark.parametrize("form", F.FORMS)
def test_a_form_run_is_reproducible_resumes_to_the_same_files_and_refuses_other_form_code(tmp_path, monkeypatch, fast, form):
    monkeypatch.setattr(config, "DATA", tmp_path)
    cfg = F.FormCfg(form, seed=1, quick=True)
    F.search(cfg)
    again = F.FormCfg(form, seed=1, quick=True)
    again.dir = tmp_path / "again" / cfg.dir.name
    F.search(again)
    assert F._same(again.dir, cfg.dir)
    full = {f: (cfg.dir / f).read_bytes() for f in ("levers.json", "proposals.jsonl", "final.json")}
    lines = full["proposals.jsonl"].decode("utf-8").splitlines(keepends=True)
    cut = [i for i, x in enumerate(lines) if json.loads(x)["round"] == 2][5]
    (cfg.dir / "proposals.jsonl").write_text("".join(lines[:cut]) + lines[cut][:17], encoding="utf-8")   # killed mid-line
    (cfg.dir / "final.json").unlink()
    F.search(cfg)
    assert {f: (cfg.dir / f).read_bytes() for f in full} == full
    lev = json.loads(full["levers.json"])
    (cfg.dir / "levers.json").write_text(json.dumps(dict(lev, form_sha256="other")), encoding="utf-8")
    with pytest.raises(AssertionError, match="other levers or other code"):
        F.search(cfg)
    assert lev["form_sha256"] == F.FORM_SHA and lev["code_sha256"] == I.CODE_SHA and lev["proposer"] == form


def test_a_folder_refuses_another_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    cfg = F.FormCfg("shape", seed=1, quick=True)
    F.search(cfg)
    other = F.FormCfg("shape", seed=1, quick=True, archive=12)
    assert other.dir == cfg.dir
    with pytest.raises(AssertionError, match="other levers"):
        F.search(other)


@pytest.mark.parametrize("form", F.FORMS)
def test_every_form_line_is_in_the_language_and_records_the_parents_the_model_would_have_been_shown(tmp_path, monkeypatch, fast, form):
    monkeypatch.setattr(config, "DATA", tmp_path)
    cfg = F.FormCfg(form, seed=4, quick=True)
    fin = F.search(cfg)
    rows = F._rows(cfg.dir)
    assert fin["usable"] == fin["proposals"] == cfg.budget and fin["levers"]["form_sha256"] == F.FORM_SHA
    for rnd in sorted({r["round"] for r in rows if r["round"] > 0}):
        archive = F._archive_before(rows, rnd)
        mine = [r for r in rows if r["round"] == rnd]
        shown = F.stream(cfg, archive, random.Random(f"4-{rnd}"), len(mine))
        assert [r["parents"] for r in mine] == [[p["text"] for p in s] for s, _ in shown]
        for r in mine:
            st = {int(k): v for k, v in r["st"].items()}
            assert F.in_language(st) and r["text"] == I.fmt(st) and len(r["parents"]) == 6
            assert r["parents"][0] == I._top(archive, 1)[0]["text"]
    assert all("parents" not in r for r in rows if r["round"] == 0)


def test_the_two_constructions_draw_their_own_choices_from_their_own_stream(tmp_path, monkeypatch, fast):
    """Changing a form control's own choices must not change the parents it sees in round 1 (they are the model's)."""
    monkeypatch.setattr(config, "DATA", tmp_path)
    a, b = F.FormCfg("shape", seed=7, quick=True), F.FormCfg("mix", seed=7, quick=True)
    F.search(a)
    F.search(b)
    one = lambda c: [r["parents"] for r in F._rows(c.dir) if r["round"] == 1]
    assert one(a) == one(b)
    assert [r["text"] for r in F._rows(a.dir) if r["round"] == 1] != [r["text"] for r in F._rows(b.dir) if r["round"] == 1]


def test_search_refuses_a_line_outside_the_language(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setitem(F.CHILD, "shape", lambda shown, rng, terms=4: {0: 10})
    with pytest.raises(AssertionError, match="outside the language"):
        F.search(F.FormCfg("shape", seed=0, quick=True))


def test_in_language_refuses_what_the_language_refuses():
    for st in ({0: 10}, {i: 1 for i in range(5)}, {}, {0: -10}):
        assert not F.in_language(st)
    four = {0: 1, 1: 1, 2: 1, 3: 1}
    assert F.in_language(four) and not F.in_language(four, terms=3)


def test_own_contexts_give_the_archive_before_each_round(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    cfg = F.FormCfg("mix", seed=2, quick=True)
    F.search(cfg)
    rows = F._rows(cfg.dir)
    props = [r for r in rows if r["round"] > 0]
    ctx = F.own_contexts(cfg.dir)
    assert len(ctx) == len(props)
    for (st, shown, before), r in zip(ctx, props):
        assert I.fmt(st) == r["text"] and [x["text"] for x in shown] == r["parents"]
        assert before == {x["text"] for x in rows if x["round"] < r["round"]}


def test_same_compares_final_json_too(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        for f in ("levers.json", "proposals.jsonl", "final.json"):
            (d / f).write_text("x", encoding="utf-8")
    (b / "final.json").write_text("y", encoding="utf-8")
    assert not F._same(a, b)


# ---------------------------------------------------------------- the frozen constructions, draw for draw
def _construction_digest(form, n=300, seed=21, draws=4, rseed=12345):
    rng = random.Random(rseed)
    outs = [I.fmt(F.CHILD[form](shown, rng)) for shown in _ctx(n, seed) for _ in range(draws)]
    return hashlib.sha256("\n".join(outs).encode()).hexdigest()


def _run_digest(d):
    rows = F._rows(d)
    return hashlib.sha256("\n".join(r["text"] + "|" + "/".join(r.get("parents", [])) for r in rows).encode()).hexdigest()


# made on the constructions that passed G3 (gates_9f5d5b92.json); a refit is allowed only before the first form score
GOLDEN = {"shape": "dfcfeed5429a26443566227535279503a6e2c2541db7105e994ffdf235bb51c2",
          "mix": "e57d5f1e7cde233b47c6f8aa70d9fe053d1b34c2acec34090fdb28425a6d45c3"}
GOLDEN_RUN = {"shape": "70deebdb36841b8e3c0bb5801a3c13626e3b50627bd0b8b94f4a32f235383ba1",
              "mix": "0d6fea1e96a44a96e2e1594561656becc349a220546c238e3cebbaaf036c7730"}


@pytest.mark.parametrize("form", F.FORMS)
def test_golden_construction_draws(form):
    assert _construction_digest(form) == GOLDEN[form]


@pytest.mark.parametrize("form", F.FORMS)
def test_golden_quick_run(tmp_path, monkeypatch, form):
    monkeypatch.setattr(config, "DATA", tmp_path)
    cfg = F.FormCfg(form, seed=3, quick=True)
    F.search(cfg)
    assert _run_digest(cfg.dir) == GOLDEN_RUN[form]


def test_the_knobs_are_the_frozen_ones():
    assert F.SHAPE["copy"] == 0.15 and F.SHAPE["anchor"] == 0.7
    assert round(F.SHAPE["p_shown"], 2) == 0.65 and round(F.SHAPE["keep_w"], 2) == 0.41
    assert (F.MIX["p0"], F.MIX["c0"], F.MIX["beta0"], F.MIX["npar"], F.MIX["copy"], F.MIX["A"], F.MIX["beta"]) == \
        (0.12, 0.9, 1.3, 2, 0.3, 0.68, 1.0)


def test_the_rule_constants_are_plan_21cs():
    assert (F.M3, F.BAR_SCRATCH, F.TOL, F.DRIFT, F.G_MIN, F.SPLIT, F.SEEDS) == (0.8599, 0.8462, 0.04, 0.05, 0.012, 0.006, range(400))
    assert F.QWEN == ["qwen_s0_b1000_t0.7_w0.2_g", "qwen_s1_b1000_t0.7_w0.2_g", "qwen_s2_b1000_t0.7_w0.2_g"]
    assert F._rule() == {"M3": 0.8599, "BAR_SCRATCH": 0.8462, "TOL": 0.04, "DRIFT": 0.05, "G_MIN": 0.012, "SPLIT": 0.006,
                         "seeds": [0, 400]}


# ---------------------------------------------------------------- shape
@pytest.mark.parametrize("rank, which", [([1, 0, 0, 0, 0, 0], "best"), ([0, 0, 0, 0, 0, 1], "worst")])
def test_shape_copies_the_shown_strategy_of_the_drawn_fit_rank(rank, which):
    Kn = dict(F.SHAPE, copy=1.0, exact=1.0, rank=rank)
    rng = random.Random(5)
    for shown in _ctx(300, 1):
        want = shown[0] if which == "best" else min(shown, key=lambda r: (r["fit"], r["text"]))
        assert F.shape_child(shown, rng, Kn) == want["st"]


def test_shape_anchors_on_the_strategy_of_the_drawn_rank():
    Kn = dict(F.SHAPE, copy=0.0, p_shown=1.0, anchor=1.0, rank=[1, 0, 0, 0, 0, 0], nterm=[1, 0, 0, 0])
    rng = random.Random(6)
    for shown in _ctx(300, 2):
        assert set(F.shape_child(shown, rng, Kn)) <= set(shown[0]["st"])


def test_shape_reweights_k_terms_of_the_copy_and_never_to_the_same_weight():
    rng = random.Random(7)
    for k, changed in (({4: 1.0}, 4), ({1: 1.0, 2: 0.0, 3: 0.0, 4: 0.0}, 1)):
        Kn = dict(F.SHAPE, copy=1.0, exact=0.0, rank=[1, 0, 0, 0, 0, 0], k=k)
        for shown in _ctx(300, 3, best_terms=4):
            st, best = F.shape_child(shown, rng, Kn), shown[0]["st"]
            assert set(st) == set(best) and sum(st[i] != best[i] for i in best) == changed


def test_shape_weights_take_both_signs():
    rng = random.Random(8)
    ctx = _ctx(400, 4)
    fresh = [w for shown in ctx for w in F.shape_child(shown, rng, dict(F.SHAPE, copy=0.0, p_shown=0.0)).values()]
    assert 0.4 < sum(w < 0 for w in fresh) / len(fresh) < 0.6
    Kn = dict(F.SHAPE, copy=0.0, p_shown=1.0, anchor=1.0, rank=[1, 0, 0, 0, 0, 0], keep_w=0.0, nterm=[1, 0, 0, 0])
    flips = []
    for shown in ctx:
        (i, w), = F.shape_child(shown, rng, Kn).items()
        flips.append((w > 0) != (shown[0]["st"][i] > 0))
    assert 0.4 < sum(flips) / len(flips) < 0.66


def test_shape_writes_four_terms_when_the_shown_strategies_have_fewer_features():
    sts = [{0: 1}, {0: 2}, {1: 3}, {0: 4, 1: 5}, {1: -2}, {0: -3}]
    shown = [_p(st, 0.9 - 0.1 * j) for j, st in enumerate(sts)]
    rng = random.Random(9)
    for _ in range(200):
        st = F.shape_child(shown, rng, dict(F.SHAPE, copy=0.0, p_shown=1.0, nterm=[0, 0, 0, 1]))
        assert len(st) == 4 and F.in_language(st)


# ---------------------------------------------------------------- mix
def test_mix_draws_two_parents_the_best_weighted_and_keeps_their_order(monkeypatch):
    calls = []
    real = F._mix_base

    def spy(parents, rng, beta, beta0, M, terms):
        calls.append((parents, beta, beta0))
        return real(parents, rng, beta, beta0, M, terms)

    monkeypatch.setattr(F, "_mix_base", spy)
    shown = _ctx(1, 10)[0]
    best = dict(sorted(shown[0]["st"].items()))
    order = [dict(sorted(r["st"].items())) for r in sorted(shown[1:], key=lambda r: (r["fit"], r["text"]))]
    rng = random.Random(11)
    n = 20000
    for _ in range(n):
        F.mix_child(shown, rng)
    hit = 0
    for parents, beta, beta0 in calls:
        assert len(parents) == 2
        if parents[0] == best:
            hit += 1
            assert (beta, beta0) == (1.0, 1.3) and parents[1] in order
        else:
            assert best not in parents and (beta, beta0) == (1.0, 1.0)
            assert order.index(parents[0]) < order.index(parents[1])
    want = 1.3 / 6.3 + 5 / 6.3 * 1.3 / 5.3          # weighted sampling of 2 without replacement, weights 1.3, 1, 1, 1, 1, 1
    assert abs(hit / n - want) < 0.015


def test_mix_whole_parent_is_drawn_with_the_best_weighted_beta0():
    parents = [dict(sorted(r["st"].items())) for r in _ctx(1, 12)[0]]
    rng = random.Random(13)
    n = 8000
    hit = sum(F._mix_base(parents, rng, 1.0, 3.0, dict(F.MIX, p0=1.0, c0=1.0), 4) == parents[0] for _ in range(n))
    assert abs(hit / n - 3 / 8) < 0.025


@pytest.mark.parametrize("branch", ["whole", "copied"])
def test_mix_reweighting_keeps_or_flips_the_sign_by_re_sign_and_draws_re_abs(branch):
    par = [{0: 3, 1: -4}]
    rng = random.Random(14)
    for re_sign, sign in ((1.0, {0: 1, 1: -1}), (0.0, {0: -1, 1: 1})):
        if branch == "whole":
            M = dict(F.MIX, p0=1.0, c0=0.0, re_sign=re_sign, re_abs={7: 1.0})
        else:
            M = dict(F.MIX, p0=0.0, A=1.0, copy=0.0, re_sign=re_sign, re_abs={7: 1.0}, k={2: 1.0})
        for _ in range(200):
            assert F._mix_base(par, rng, 1.0, 1.0, M, 4) == {i: 7 * s for i, s in sign.items()}


def test_mix_new_features_take_new_abs_and_the_new_neg_sign():
    rng = random.Random(15)
    par = [{0: 3, 1: -4}]
    for new_neg, w in ((0.0, 2), (1.0, -2)):
        M = dict(F.MIX, p0=0.0, A=0.0, new_neg=new_neg, new_abs={2: 1.0}, k={3: 1.0})
        for _ in range(200):
            out = F._mix_base(par, rng, 1.0, 1.0, M, 4)
            assert len(out) == 3 and set(out.values()) == {w} and not set(out) & {0, 1}


# ---------------------------------------------------------------- the form measures and the knobs
def test_the_measures_count_what_they_say():
    best = _p({0: 2, 1: 3}, 0.9)
    others = [_p({2: 1}, 0.5), _p({3: -1, 4: 2}, 0.4), _p({5: 1}, 0.3), _p({6: 4}, 0.2), _p({7: 1, 8: 1}, 0.1)]
    shown = [best] + others
    items = [({0: 2, 1: 3}, shown, set()),                   # an exact copy of the best
             ({0: 5, 1: 3}, shown, {I.fmt({0: 5, 1: 3})}),  # the best re-weighted, already in the archive
             ({10: 1, 11: 1, 12: 1, 13: 1}, shown, set()),  # four features none of them has
             ({2: 1, 3: 7, 20: 2}, shown, set())]           # two shown features (one keeps its weight) and a new one
    m = F.measures(items)
    assert m == {"t1": 0, "t2": 0.5, "t3": 0.25, "t4": 0.25, "from_shown": 6 / 11, "same_feat": 0.5, "exact": 0.25,
                 "same_best": 0.5, "dist3": 0.25, "repeat": 0.25, "weight_kept": 4 / 6}


def test_measures_edges():
    best = _p({0: 2, 1: 3}, 0.9)
    shown = [best] + [_p({2: 1}, 0.5), _p({3: -1, 4: 2}, 0.4), _p({5: 1}, 0.3), _p({6: 4}, 0.2), _p({7: 1, 8: 1}, 0.1)]
    one = lambda st, before=frozenset(): F.measures([(st, shown, set(before))])
    assert one({3: -1})["same_feat"] == 0                          # a strict subset is not the same features
    assert one({2: 1, 30: 1, 31: 1, 32: 1})["dist3"] == 1          # exactly three features from {2}, more from the rest
    assert one({9: 1}, {I.fmt({10: 1})})["repeat"] == 0            # the archive holds other lines, not this one


def _contexts(n=300, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        shown = [_p(I.random_strategy(rng, 4), rng.random()) for _ in range(6)]
        shown = [max(shown, key=lambda r: r["fit"])] + [r for r in shown if r is not max(shown, key=lambda r: r["fit"])]
        out.append(shown)
    return out


@pytest.mark.parametrize("form", F.FORMS)
def test_the_frozen_constructions_always_write_a_line_the_grammar_accepts(form):
    rng = random.Random(1)
    for shown in _contexts(500):
        for _ in range(4):
            st = F.CHILD[form](shown, rng)
            assert 1 <= len(st) <= 4 and F.in_language(st)


def test_each_knob_moves_the_form_it_is_meant_to():
    ctx = _contexts(400, seed=3)

    def m(form, **knobs):
        base = F.SHAPE if form == "shape" else F.MIX
        rng = random.Random(9)
        items = []
        for shown in ctx:
            st = F.CHILD[form](shown, rng, dict(base, **knobs))
            items.append((st, shown, set()))
        return F.measures(items)

    assert m("shape", copy=1.0, exact=1.0)["exact"] == 1.0
    assert m("shape", copy=1.0, exact=0.0)["exact"] < 0.05 and m("shape", copy=1.0, exact=0.0)["same_feat"] == 1.0
    assert m("shape", copy=0.0, p_shown=0.0)["from_shown"] == 0.0
    assert m("shape", copy=0.0, nterm=[1, 0, 0, 0])["t1"] == 1.0
    assert m("shape", copy=0.0, p_shown=1.0, keep_w=1.0)["weight_kept"] == 1.0
    assert m("mix", p0=1.0, c0=1.0)["exact"] == 1.0
    assert m("mix", p0=0.0, A=0.0, npar=6)["from_shown"] == 0.0    # new features avoid the parents drawn (here all six)
    assert 0 < m("mix", p0=0.0, A=0.0)["from_shown"] < 0.15         # ... and only those: two drawn, four others shown
    assert m("mix", p0=0.0, k={4: 1.0}, A=0.0)["t4"] == 1.0
    assert m("mix", p0=0.0, A=1.0, copy=1.0, npar=6)["weight_kept"] == 1.0
    frozen = {f: m(f) for f in F.FORMS}
    assert all(0.6 < frozen[f]["t4"] and 0.5 < frozen[f]["from_shown"] < 0.9 for f in F.FORMS)


def test_compare_names_every_measure_beyond_the_tolerance():
    ref = dict.fromkeys(F.MEASURES, 0.5)
    m = dict(ref, t4=0.54, exact=0.4599, repeat=0.55)
    r = F.compare(ref, m, 0.0400001)
    assert r["off"] == ["exact", "repeat"] and not r["passed"] and r["largest"] == pytest.approx(0.05)
    assert F.compare(ref, dict(ref, t4=0.53), 0.04)["passed"]


def test_compare_tolerance_is_inclusive_and_largest_is_absolute():
    ref = dict.fromkeys(F.MEASURES, 0.5)
    r = F.compare(ref, dict(ref, t4=0.75), 0.25)                   # exactly the tolerance, exact in binary
    assert r["passed"] and r["off"] == []
    r = F.compare(ref, dict(ref, exact=0.25), 0.5)
    assert r["largest"] == 0.25 and r["gap"]["exact"] == -0.25


# ---------------------------------------------------------------- decide
def _check(seeds, blind, hill, shape, mix):
    """check[(kind, seed)]: each arm's mean plus a small spread that averages to zero over the seeds."""
    out = {}
    for k, mean in (("blind", blind), ("hill", hill), ("shape", shape), ("mix", mix)):
        for j, s in enumerate(seeds):
            out[k, s] = mean + (0.01 if j % 2 else -0.01)
    return out


def _flat(seeds, vals):
    return {(k, s): m + (a if j % 2 else -a) for k, (m, a) in vals.items() for j, s in enumerate(seeds)}


def test_decide_maps_each_outcome_by_the_rule():
    seeds = list(range(8))
    # better dice per seed: blind and hill alternate being ahead, so BAR_D is above both means
    chk = _check(seeds, 0.84, 0.84, 0.86, 0.80)
    for s in seeds:
        chk["hill", s] = 0.84 + (-0.01 if s % 2 else 0.01)
    bar_d = 0.85
    r = F.decide(chk, ["shape", "mix"], seeds)
    assert r["BAR_D"] == pytest.approx(bar_d) and r["E_F"] == pytest.approx(0.86) and r["outcome"] == "A"
    r = F.decide(chk, ["mix"], seeds)                          # shape failed its gates: E_F is mix's alone
    assert r["E_F"] == pytest.approx(0.80) and r["BAR"] == pytest.approx(bar_d)
    assert r["g"] == pytest.approx(F.M3 - bar_d) and r["outcome"] == "B"            # 0.0099 is below 0.012
    low = {k: v - 0.004 for k, v in chk.items() if k[0] in I.DICE} | {k: v for k, v in chk.items() if k[0] in F.FORMS}
    r = F.decide(low, ["mix"], seeds)
    assert r["g"] == pytest.approx(F.M3 - 0.846) and r["outcome"] == "C"             # 0.0139 is at least 0.012
    edge = _check(seeds, 0.80, 0.80, F.M3, 0.80)
    assert F.decide(edge, ["shape"], seeds)["outcome"] == "A"                         # E_F at M3 is A
    edge = _check(seeds, 0.80, 0.80, F.M3 - 1e-6, 0.80)
    assert F.decide(edge, ["shape"], seeds)["outcome"] == "B"
    for bar, want in ((F.M3 - F.G_MIN + 1e-6, "B"), (F.M3 - F.G_MIN - 1e-6, "C")):
        r = F.decide(_check(seeds, bar, bar - 0.05, 0.70, 0.70), ["shape", "mix"], seeds)
        assert r["outcome"] == want


def test_decide_g_exactly_G_MIN_is_C(monkeypatch):
    monkeypatch.setattr(F, "M3", 0.875)
    monkeypatch.setattr(F, "G_MIN", 0.125)
    seeds = list(range(8))
    r = F.decide(_flat(seeds, {"blind": (0.75, 0), "hill": (0.5, 0), "shape": (0.5, 0), "mix": (0.5, 0)}), ["shape", "mix"], seeds)
    assert r["g"] == 0.125 and r["outcome"] == "C"


def test_decide_says_who_joins_the_controls_when_the_constructions_split_and_how_much_the_form_explains():
    seeds = list(range(400))
    chk = {}
    for s in seeds:
        chk["blind", s], chk["hill", s] = 0.83 + (s % 5) * 0.001, 0.83 - (s % 5) * 0.001
        chk["shape", s], chk["mix", s] = 0.85 + (s % 3) * 0.001, 0.830 + (s % 3) * 0.001   # BAR_D 0.832
    r = F.decide(chk, ["shape", "mix"], seeds)
    assert r["joins"] == {"shape": True, "mix": False} and r["split"]
    single = max(r["E"]["blind"]["mean"], r["E"]["hill"]["mean"])
    assert r["share_explained"] == pytest.approx((r["E_F"] - single) / (F.M3 - single))
    assert r["SE_BAR"] == pytest.approx(statistics.stdev([max(chk["blind", s], chk["hill", s]) for s in seeds]) / 20)


def test_decide_share_explained_is_against_the_single_dice_not_the_bar():
    seeds = list(range(8))
    chk = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (0.845, 0), "mix": (0.80, 0)})
    r = F.decide(chk, ["shape", "mix"], seeds)
    assert r["BAR_D"] == pytest.approx(0.85)
    assert r["share_explained"] == pytest.approx((0.845 - 0.84) / (F.M3 - 0.84))


def test_decide_joins_uses_196_and_the_ses_in_quadrature():
    seeds = list(range(400))
    se = statistics.stdev([0.01 if j % 2 else -0.01 for j in range(400)]) / 20
    chk = _flat(seeds, {"blind": (0.80, 0.01), "hill": (0.70, 0.01), "shape": (0.80 + 2.5 * se, 0.01), "mix": (0.80 + 3.2 * se, 0.01)})
    r = F.decide(chk, ["shape", "mix"], seeds)
    assert r["joins"] == {"shape": False, "mix": True}


def test_decide_split_either_way_and_strictly_more_than_SPLIT(monkeypatch):
    seeds = list(range(8))
    chk = _flat(seeds, {"blind": (0.80, 0.01), "hill": (0.79, 0.01), "shape": (0.80, 0.01), "mix": (0.81, 0.01)})
    r = F.decide(chk, ["shape", "mix"], seeds)
    assert r["split"]
    assert r["E"]["shape"]["sd"] == pytest.approx(statistics.stdev([chk["shape", s] for s in seeds]))
    monkeypatch.setattr(F, "SPLIT", 0.125)
    r = F.decide(_flat(seeds, {"blind": (0.5, 0), "hill": (0.5, 0), "shape": (0.5, 0), "mix": (0.625, 0)}), ["shape", "mix"], seeds)
    assert not r["split"]


def test_a_construction_that_failed_its_gates_is_dropped_from_the_decision():
    seeds = list(range(8))
    chk = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (0.80, 0.01), "mix": (0.86, 0.01)})
    r = F.decide(chk, ["shape"], seeds)
    assert "mix" not in r["E"] and not r["split"] and r["E_F"] == pytest.approx(0.80) and r["passing"] == ["shape"]
    without = {k: v for k, v in chk.items() if k[0] != "mix"}         # its runs are not needed
    assert F.decide(without, ["shape"], seeds) == r


# ---------------------------------------------------------------- the printed reading
def _r(chk, passing, drift=()):
    seeds = sorted({s for _, s in chk})
    r = F.decide(chk, passing, seeds)
    lead = max(passing, key=lambda f: r["E"][f]["mean"])
    r.update(rule=F._rule(), G3_largest={f: 0.03 for f in F.FORMS}, qwen={"check": [0.85, 0.86, 0.87], "sd": 0.01, "repeats": 0.106},
             qwen_form=dict.fromkeys(F.MEASURES, 0.3),
             G4={f: {"off": list(drift) if f == lead else [], "gap": dict.fromkeys(F.MEASURES, 0.0), "largest": 0.0} for f in passing},
             described={k: {"repeats": 0.1, "held_out_top24": 0.3} for k in I.DICE + tuple(passing)})
    return r


def test_the_outcome_sentences_follow_g4_drift_of_the_construction_that_gives_E_F():
    seeds = list(range(8))
    a = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (F.M3 + 0.001, 0.01), "mix": (0.84, 0.01)})
    text = F.say_reading(_r(a, ["shape", "mix"]))
    assert "outcome A" in text and "matched to the form mask repair gave held Qwen's lines" in text
    text = F.say_reading(_r(a, ["shape", "mix"], drift=["repeat"]))
    assert "outcome A" in text and "matched to the form" not in text and "A recombiner without a model reaches" in text
    assert "drifted from held Qwen's form in its own runs on repeat" in text
    b = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (0.8485, 0.01), "mix": (0.84, 0.01)})
    text = F.say_reading(_r(b, ["shape", "mix"]))
    assert "outcome B" in text and "The form leaves" in text and "The form explains" in text
    text = F.say_reading(_r(b, ["shape", "mix"], drift=["same_best"]))
    assert "outcome B" in text and "The form leaves" not in text and "A recombiner without a model leaves" in text
    assert "It explains" in text
    m = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (0.84, 0.01), "mix": (F.M3 + 0.001, 0.01)})
    r = _r(m, ["shape", "mix"])                          # mix gives E_F: its drift decides, not the first construction's
    r["G4"]["shape"]["off"] = ["t4"]
    assert "matched to the form mask repair gave held Qwen's lines" in F.say_reading(r)
    r["G4"]["shape"]["off"], r["G4"]["mix"]["off"] = [], ["t4"]
    assert "matched to the form" not in F.say_reading(r)


def test_outcome_A_prints_M3_as_the_rule_reads_it():
    seeds = list(range(8))
    chk = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (F.M3, 0), "mix": (0.84, 0.01)})
    text = F.say_reading(_r(chk, ["shape", "mix"]))
    assert "outcome A" in text and "at or above held Qwen's 0.8599" in text


def test_B_says_when_the_form_lead_that_sets_BAR_is_not_shown():
    seeds = list(range(8))
    chk = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (0.8515, 0.05), "mix": (0.80, 0.01)})
    r = _r(chk, ["shape", "mix"])
    assert r["outcome"] == "B" and r["E_F"] > r["BAR_D"] and not r["joins"]["shape"]
    assert "E_F's lead over the dice bar is not shown at 95%" in F.say_reading(r)
    r["G4"]["shape"]["off"] = ["repeat"]                 # under drift the line keeps a neutral subject
    assert "E_F's lead over the dice bar is not shown at 95%" in F.say_reading(r) and "the form's" not in F.say_reading(r)
    chk = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (0.8485, 0.01), "mix": (0.80, 0.01)})
    assert "not shown at 95%" not in F.say_reading(_r(chk, ["shape", "mix"]))     # B on the dice bar alone
    chk = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (0.8515, 0.0001), "mix": (0.80, 0.01)})
    r = _r(chk, ["shape", "mix"])
    assert r["outcome"] == "B" and r["joins"]["shape"] and "not shown at 95%" not in F.say_reading(r)   # a lead it shows


def test_the_reading_prints_what_the_rule_describes():
    seeds = list(range(8))
    chk = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (0.80, 0.01), "mix": (0.81, 0.01)})
    text = F.say_reading(_r(chk, ["mix"]))
    assert "shape  failed its gates" in text and "G4 mix, own runs" in text and "held Qwen 0.106" in text
    assert "held-out top 24" in text and "power" in text and "larger of two means" not in text
    assert "larger of two means" in F.say_reading(_r(chk, ["shape", "mix"]))


def test_the_deciding_numbers_print_to_five_decimals_and_the_caveats_name_the_boundary_that_is_near():
    seeds = list(range(8))
    near_a = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (F.M3 - 0.00002, 0), "mix": (0.84, 0.01)})
    r = _r(near_a, ["shape", "mix"])
    text = F.say_reading(r)
    assert r["outcome"] == "B" and "E_F 0.85988" in text and "g +0.00002" in text and "E_F is within 0.002 of M3" in text
    near_bc = _flat(seeds, {"blind": (0.837, 0.01), "hill": (0.837, -0.01), "shape": (0.80, 0.01), "mix": (0.80, 0.01)})
    text = F.say_reading(_r(near_bc, ["shape", "mix"]))      # BAR is BAR_D 0.847: g 0.0129, near the line; forms do not move it
    assert "g is within 0.002 of the B/C line" in text and "E_F does not set BAR" in text and "E_F is within" not in text
    a = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (0.87, 0), "mix": (0.84, 0.01)})
    text = F.say_reading(_r(a, ["shape", "mix"]))
    assert "outcome A" in text and "Stage 2's power" not in text and "near a boundary" not in text


def test_the_power_line_uses_the_se_of_bar(monkeypatch):
    seeds = list(range(8))
    calls = []
    real = F._power
    monkeypatch.setattr(F, "_power", lambda d, sd, se: calls.append(se) or real(d, sd, se))
    form_bar = _flat(seeds, {"blind": (0.84, 0.01), "hill": (0.84, -0.01), "shape": (0.851, 0.03), "mix": (0.80, 0.01)})
    r = _r(form_bar, ["shape", "mix"])
    F.say_reading(r)
    assert set(calls) == {r["E"]["shape"]["se"]} and r["E"]["shape"]["se"] != r["SE_BAR"]
    calls.clear()
    dice_bar = _flat(seeds, {"blind": (0.84, 0.02), "hill": (0.84, -0.01), "shape": (0.80, 0.01), "mix": (0.80, 0.01)})
    r = _r(dice_bar, ["shape", "mix"])
    F.say_reading(r)
    assert set(calls) == {r["SE_BAR"]}


def test_power_is_the_normal_approximation_of_the_stage_2_interval():
    assert F._power(0.012, 0.026, 0.0011) == pytest.approx(0.69, abs=0.01)
    assert F._power(0.012, 0.021, 0.0011) == pytest.approx(0.855, abs=0.01)
    assert F._power(0.0, 0.02, 0.001) == pytest.approx(0.0207, abs=0.001)


# ---------------------------------------------------------------- read (planted runs)
QCHECK = [0.8499, 0.8599, 0.8699]          # held Qwen's planted check scores: their mean rounds to M3


def _fin(cfg, check):
    return {"levers": cfg.levers(), "code_sha256": I.CODE_SHA, "best": f"best of {cfg.dir.name}", "proposals": cfg.budget,
            "repeats": 0.1, "first_population_best": 0.5,
            "sets": {"check": {"worked": check}, "search": {"worked": 0.6}, "held_out": {"top24_worked": 0.3}}}


def _write_gates(tmp_path, passed, **over):
    g = dict({"form_sha256": F.FORM_SHA, "code_sha256": I.CODE_SHA, "TOL": F.TOL, "G1": True, "passed": passed,
              "G3": {"shape": {"largest": 0.03}, "mix": {"largest": 0.035}}, "qwen": dict.fromkeys(F.MEASURES, 0.3)}, **over)
    d = tmp_path / "lm_form" / "gates"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"gates_{F.FORM_SHA[:8]}.json").write_text(json.dumps(g), encoding="utf-8")


def _plant(tmp_path, monkeypatch, checks, passed=None):
    """Seeds 0-2 of everything Stage 1 reads, with check scores from `checks`: held Qwen's stored round 0 and final record,
    the stored pilot dice runs, the dice population (identical to them and to the planted scratch population), both form
    runs (round 0 and a round 1 that saw held Qwen's parents), and a gates record."""
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(F, "SEEDS", range(3))
    stored, scratch = tmp_path / "lm_inspire", tmp_path / "scratch"
    rows_scratch = []
    for s in range(3):
        first = F.first_population(F.FormCfg("shape", seed=s))
        rows0 = [{"round": 0, "text": I.fmt(st), "st": {str(k): v for k, v in st.items()}, "reason": "ok", "repeat": False,
                  "fit": 0.1 + 0.01 * i} for i, st in enumerate(first)]
        q = stored / F.QWEN[s]
        q.mkdir(parents=True)
        (q / "levers.json").write_text(json.dumps({"archive": 24, "wild": 0.2, "seed": s, "terms": 4}), encoding="utf-8")
        (q / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows0), encoding="utf-8")
        (q / "final.json").write_text(json.dumps({"sets": {"check": {"worked": QCHECK[s]}}, "repeats": 0.1}), encoding="utf-8")
        archive = F._archive_before(rows0, 1)
        shown = F.stream(argparse.Namespace(archive=24, wild=0.2), archive, random.Random(f"{s}-1"), 100)
        rows1 = [{"round": 1, "text": p[0]["text"], "st": {str(k): v for k, v in p[0]["st"].items()}, "reason": "ok",
                  "repeat": True, "fit": p[0]["fit"], "parents": [x["text"] for x in p]} for p, _ in shown]
        for kind in I.DICE + F.FORMS:
            cfg = F._cfg(kind, s)
            fin = _fin(cfg, checks[kind][s])
            if kind in I.DICE:
                dirs, rows = [cfg.dir, stored / cfg.dir.name], rows0
                rows_scratch.append({"seed": s, "proposer": kind, "check": checks[kind][s], "search": 0.6, "best": fin["best"],
                                     "first_best": 0.5, "repeats": 0.1, "held_top24": 0.3})
            else:
                dirs, rows = [cfg.dir], rows0 + rows1
            for d in dirs:
                d.mkdir(parents=True)
                (d / "final.json").write_text(json.dumps(fin), encoding="utf-8")
                (d / "levers.json").write_text(json.dumps(dict(cfg.levers(), code_sha256=I.CODE_SHA)), encoding="utf-8")
                (d / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    scratch.mkdir()
    for i, f in enumerate(F.SCRATCH_FILES):
        (scratch / f).write_text(json.dumps(rows_scratch if i == 0 else []), encoding="utf-8")
    _write_gates(tmp_path, passed or {"shape": True, "mix": True})
    bar = statistics.fmean(max(checks["blind"][s], checks["hill"][s]) for s in range(3))
    monkeypatch.setattr(F, "BAR_SCRATCH", round(bar, 4))
    return stored, scratch


CHECKS = {"blind": [0.84, 0.86, 0.83], "hill": [0.83, 0.80, 0.82], "shape": [0.83, 0.84, 0.82], "mix": [0.80, 0.82, 0.81]}


def test_read_reads_planted_runs_by_the_rule(tmp_path, monkeypatch):
    stored, scratch = _plant(tmp_path, monkeypatch, CHECKS)
    r = F.read(stored, scratch)
    assert r["BAR_D"] == pytest.approx(0.8433333) and r["E_F"] == pytest.approx(0.83) and r["outcome"] == "C"
    assert r["G4"]["shape"]["measures"]["exact"] == 1.0                # every planted round-1 line copies the best parent
    assert r["rule"] == dict(F._rule()) and r["qwen"]["check"] == QCHECK and r["reading_sha256"] == F._reading_sha()
    text = F.say_reading(r)
    assert "outcome C" in text and "Stage 2" in text and "drifted" in text
    saved = json.loads((tmp_path / "lm_form" / f"stage1_{F.FORM_SHA[:8]}.json").read_text(encoding="utf-8"))
    assert saved["outcome"] == "C" and saved["form_sha256"] == F.FORM_SHA and saved["rule"]["G_MIN"] == F.G_MIN


@pytest.mark.parametrize("fault, says", [
    ("g1", "G1 failed"), ("no_pass", "no construction passed"), ("gates_missing", "run `gates` first"),
    ("gates_code", "other code or at another tolerance"), ("gates_tol", "other code or at another tolerance"),
    ("form_code", "other code or other levers"), ("levers", "other code or other levers"),
    ("short", "not a full run"), ("short_form", "not a full run"), ("code_form", "other code or other levers"),
    ("missing", "is missing"), ("parents", "did not see held Qwen's parents"),
    ("dice_differ", "differs from the stored pilot run"), ("stored_final_differs", "differs from the stored pilot run"),
    ("scratch", "scratch dice population"), ("scratch_best", "scratch dice population"),
    ("scratch_missing", "scratch dice population"), ("final_levers", "other code or other levers"),
    ("m3", "not M3"), ("bar", "does not reproduce")])
def test_read_refuses_each_fault_by_its_own_check(tmp_path, monkeypatch, fault, says):
    stored, scratch = _plant(tmp_path, monkeypatch, CHECKS)
    gp = tmp_path / "lm_form" / "gates" / f"gates_{F.FORM_SHA[:8]}.json"

    def edit(path, **change):
        path.write_text(json.dumps(dict(json.loads(path.read_text(encoding="utf-8")), **change)), encoding="utf-8")

    if fault == "g1":
        edit(gp, G1=False)
    elif fault == "no_pass":
        edit(gp, passed={"shape": False, "mix": False})
    elif fault == "gates_missing":
        gp.unlink()
    elif fault == "gates_code":
        edit(gp, code_sha256="other")
    elif fault == "gates_tol":
        edit(gp, TOL=0.05)
    elif fault == "form_code":
        edit(F.FormCfg("mix", seed=2).dir / "levers.json", form_sha256="other")
    elif fault == "levers":
        edit(F.FormCfg("shape", seed=1).dir / "levers.json", archive=12)
    elif fault == "short":
        edit(F._dice_cfg("blind", 2).dir / "final.json", proposals=999)
    elif fault == "short_form":
        edit(F.FormCfg("mix", seed=1).dir / "final.json", proposals=999)
    elif fault == "code_form":
        edit(F.FormCfg("mix", seed=1).dir / "final.json", code_sha256="other")
    elif fault == "missing":
        (F.FormCfg("mix", seed=2).dir / "final.json").unlink()
    elif fault == "parents":
        p = F.FormCfg("shape", seed=0).dir / "proposals.jsonl"
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        last = [r for r in rows if r["round"] == 1][-1]
        last["parents"] = last["parents"][::-1]
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    elif fault == "dice_differ":
        p = stored / "hill_s1_b1000_w0.2" / "proposals.jsonl"
        p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif fault == "stored_final_differs":
        edit(stored / "blind_s0_b1000_w0.2" / "final.json", repeats=0.2)
    elif fault.startswith("scratch"):
        f = scratch / F.SCRATCH_FILES[0]
        rows = json.loads(f.read_text(encoding="utf-8"))
        if fault == "scratch":
            rows[3]["check"] += 1e-12
        elif fault == "scratch_best":
            rows[3]["best"] += " "
        else:
            del rows[3]
        f.write_text(json.dumps(rows), encoding="utf-8")
    elif fault == "final_levers":
        p = F.FormCfg("shape", seed=2).dir / "final.json"
        fin = json.loads(p.read_text(encoding="utf-8"))
        edit(p, levers=dict(fin["levers"], archive=12))
    elif fault == "m3":
        edit(stored / F.QWEN[1] / "final.json", sets={"check": {"worked": 0.87}})
    elif fault == "bar":
        monkeypatch.setattr(F, "BAR_SCRATCH", F.BAR_SCRATCH + 0.0001)
    with pytest.raises(SystemExit, match=says):
        F.read(stored, scratch)
    assert not (tmp_path / "lm_form" / f"stage1_{F.FORM_SHA[:8]}.json").exists()


@pytest.mark.parametrize("seed", [1, 2])
def test_read_checks_round1_parents_on_every_seed(tmp_path, monkeypatch, seed):
    stored, scratch = _plant(tmp_path, monkeypatch, CHECKS)
    p = F.FormCfg("mix", seed=seed).dir / "proposals.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    last = [r for r in rows if r["round"] == 1][-1]
    last["parents"] = last["parents"][::-1]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit, match=f"mix seed {seed}: round 1 did not see held Qwen's parents"):
        F.read(stored, scratch)


def test_the_parents_gate_refuses_a_run_without_a_round_1(tmp_path, monkeypatch):
    stored, scratch = _plant(tmp_path, monkeypatch, CHECKS)
    p = F.FormCfg("mix", seed=0).dir / "proposals.jsonl"
    p.write_text("".join(x + "\n" for x in p.read_text(encoding="utf-8").splitlines() if json.loads(x)["round"] == 0),
                 encoding="utf-8")
    with pytest.raises(SystemExit, match="mix seed 0: round 1 did not see held Qwen's parents"):
        F.parents_gate("mix", 0, stored)


def test_read_G4_drift_is_read_at_its_own_tolerance(tmp_path, monkeypatch):
    stored, scratch = _plant(tmp_path, monkeypatch, CHECKS)
    own = F.measures([x for s in range(3) for x in F.own_contexts(F.FormCfg("shape", seed=s).dir)])
    gf = tmp_path / "lm_form" / "gates" / f"gates_{F.FORM_SHA[:8]}.json"
    g = json.loads(gf.read_text(encoding="utf-8"))
    g["qwen"] = {k: v + 0.045 for k, v in own.items()}
    gf.write_text(json.dumps(g), encoding="utf-8")
    r = F.read(stored, scratch)
    assert r["G4"]["shape"]["off"] == [] and r["G4"]["mix"]["off"] == []


def test_read_decides_on_the_passing_constructions_only_and_needs_none_of_a_dropped_ones_runs(tmp_path, monkeypatch):
    stored, scratch = _plant(tmp_path, monkeypatch, CHECKS, passed={"shape": False, "mix": True})
    for s in range(3):
        shutil.rmtree(F.FormCfg("shape", seed=s).dir)
    r = F.read(stored, scratch)
    assert r["passing"] == ["mix"] and r["E_F"] == pytest.approx(statistics.fmean(CHECKS["mix"]))
    assert "shape" not in r["E"] and "shape" not in r["G4"] and "shape" not in r["described"] and not r["split"]
    assert "shape  failed its gates" in F.say_reading(r)


# ---------------------------------------------------------------- run: the dice first, checked, then the forms (quick)
@pytest.fixture
def ready(tmp_path, monkeypatch, fast):
    """Quick dice made by inspire.search elsewhere: kept as the stored pilot runs (seeds 0-2) and as the scratch
    population (seeds 0-3); held Qwen's round 0 on seeds 0-2 (blind's: the same first population and fits); a passing
    gates record."""
    monkeypatch.setattr(config, "DATA", tmp_path)
    stored, scratch, rows = tmp_path / "lm_inspire", tmp_path / "scratch", []
    for s in range(4):
        for kind in I.DICE:
            cfg = I.Cfg(kind, budget=1000, batch=100, wild=0.2, seed=s, quick=True)
            cfg.dir = tmp_path / "ref" / cfg.dir.name
            fin = I.search(cfg)
            rows.append({"seed": s, "proposer": kind, "check": fin["sets"]["check"]["worked"],
                         "search": fin["sets"]["search"]["worked"], "best": fin["best"], "first_best": fin["first_population_best"],
                         "repeats": fin["repeats"], "held_top24": fin["sets"]["held_out"]["top24_worked"]})
            if s < 3:
                shutil.copytree(cfg.dir, stored / cfg.dir.name)
        if s < 3:
            q = stored / F.QWEN[s]
            q.mkdir(parents=True)
            (q / "levers.json").write_text(json.dumps({"archive": 24, "wild": 0.2, "seed": s, "terms": 4}), encoding="utf-8")
            r0 = [x for x in (tmp_path / "ref" / f"blind_s{s}_b60_w0.2" / "proposals.jsonl").read_text(encoding="utf-8").splitlines()
                  if json.loads(x)["round"] == 0]
            (q / "proposals.jsonl").write_text("".join(x + "\n" for x in r0), encoding="utf-8")
    scratch.mkdir()
    for i, f in enumerate(F.SCRATCH_FILES):
        (scratch / f).write_text(json.dumps(rows if i == 0 else []), encoding="utf-8")
    _write_gates(tmp_path, {"shape": True, "mix": True})
    return stored, scratch


def _forms_made(tmp_path):
    return sorted(d.name for f in F.FORMS for d in (tmp_path / "lm_form_quick").glob(f"{f}_s*"))


def test_run_does_the_dice_first_checks_them_and_shows_no_form_score(ready, tmp_path, capsys):
    stored, scratch = ready
    F.run([0, 1, 2, 3], 1, stored, scratch, quick=True)
    out = capsys.readouterr().out
    assert "the dice equal the scratch population on seeds 0-3 (4 seeds) and the stored pilot runs on seeds 0-2" in out
    assert "round 1 of shape, mix on seeds 0-2 saw held Qwen's parents" in out
    dice = [x for x in out.splitlines() if " dice: " in x]
    form = [x for x in out.splitlines() if " form: " in x]
    assert dice and "check" in dice[-1] and len(form) == 2 and not any("check" in x for x in form)
    assert _forms_made(tmp_path) == sorted(f"{f}_s{s}_b60_w0.2" for f in F.FORMS for s in range(4))
    for f in F.FORMS:
        for s in range(3):
            F.parents_gate(f, s, stored, quick=True)
    F.run([0, 1, 2, 3], 1, stored, scratch, quick=True)                # resumes: nothing to do, the same checks pass


def test_run_stops_before_any_form_run_when_the_dice_differ_from_the_scratch_population(ready, tmp_path):
    stored, scratch = ready
    f = scratch / F.SCRATCH_FILES[0]
    rows = json.loads(f.read_text(encoding="utf-8"))
    rows[-1]["check"] += 1e-12
    f.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="hill seed 3 differs from the scratch dice population"):
        F.run([0, 1, 2, 3], 1, stored, scratch, quick=True)
    assert _forms_made(tmp_path) == []


def test_run_runs_only_the_constructions_that_passed(ready, tmp_path):
    stored, scratch = ready
    _write_gates(tmp_path, {"shape": True, "mix": False})
    F.run([3], 1, stored, scratch, quick=True)                   # seeds 0-2 come first whatever range is asked for
    assert _forms_made(tmp_path) == [f"shape_s{s}_b60_w0.2" for s in range(4)]
    assert not (tmp_path / "lm_form" / "dice").exists() and len(list((tmp_path / "lm_form_quick" / "dice").iterdir())) == 8


def test_run_with_one_process_prints_no_form_score_even_where_inspire_prints_its_runs(ready, tmp_path, monkeypatch, capsys):
    stored, scratch = ready
    monkeypatch.setattr(I, "_say", lambda msg: print(msg, flush=True))      # as in a process where _fast() never ran
    F.run([0, 1, 2, 3], 1, stored, scratch, quick=True)
    out = capsys.readouterr().out.splitlines()
    assert not [x for x in out if ("shape_s" in x or "mix_s" in x) and "check" in x]
    assert any("check" in x for x in out if "blind_s" in x or "hill_s" in x)        # inspire still prints the dice


def test_run_checks_folders_it_finds_finished(ready, tmp_path):
    stored, scratch = ready
    F.run([0, 1, 2, 3], 1, stored, scratch, quick=True)
    p = F.FormCfg("mix", seed=3, quick=True).dir / "levers.json"
    p.write_text(json.dumps(dict(json.loads(p.read_text(encoding="utf-8")), archive=12)), encoding="utf-8")
    with pytest.raises(SystemExit, match="other code or other levers"):
        F.run([0, 1, 2, 3], 1, stored, scratch, quick=True)


def test_a_worker_refuses_code_other_than_its_parents(monkeypatch):
    for name in ("make_set", "WorldSet", "_say"):
        monkeypatch.setattr(I, name, getattr(I, name))
    with pytest.raises(RuntimeError, match="other code"):
        F._init(("other", I.CODE_SHA, F._reading_sha()))
    F._init(F._shas())
    assert F._shas() == (F.FORM_SHA, I.CODE_SHA, F._reading_sha())


def test_run_stops_when_round_1_did_not_see_held_qwens_parents(ready, tmp_path):
    stored, scratch = ready
    lev = stored / F.QWEN[1] / "levers.json"
    lev.write_text(json.dumps({"archive": 24, "wild": 0.5, "seed": 1, "terms": 4}), encoding="utf-8")   # other nudge draws
    with pytest.raises(SystemExit, match="shape seed 1: round 1 did not see held Qwen's parents"):
        F.run([0, 1, 2, 3], 1, stored, scratch, quick=True)
    assert "shape_s3_b60_w0.2" not in _forms_made(tmp_path)


def test_run_refuses_without_a_passing_gates_record_of_this_form_code(ready, tmp_path):
    stored, scratch = ready
    gp = tmp_path / "lm_form" / "gates" / f"gates_{F.FORM_SHA[:8]}.json"
    gp.unlink()
    with pytest.raises(SystemExit, match="run `gates` first"):
        F.run([0], 1, stored, scratch, quick=True)
    _write_gates(tmp_path, {"shape": False, "mix": False})
    with pytest.raises(SystemExit, match="no construction passed"):
        F.run([0], 1, stored, scratch, quick=True)
    assert not (tmp_path / "lm_form_quick").exists()


# ---------------------------------------------------------------- gates (planted held Qwen folders, quick G1)
def _fit(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 2 ** 32


def _plant_qwen(stored, Cfg, later=5):
    for s in range(3):
        q = stored / F.QWEN[s]
        q.mkdir(parents=True)
        (q / "levers.json").write_text(json.dumps({"archive": 24, "wild": 0.2, "seed": s, "terms": 4}), encoding="utf-8")
        rng = random.Random(1000 + s)
        rows = [{"round": 0, "text": I.fmt(st), "st": {str(k): v for k, v in st.items()}, "reason": "ok", "repeat": False,
                 "fit": _fit(I.fmt(st))} for st in F.first_population(F.FormCfg("shape", seed=s))]
        for rnd in range(1, 11):
            archive = F._archive_before(rows, rnd)
            n = 100 if rnd == 1 else later
            prompts = I._prompts_model(Cfg("qwen", seed=s, wild=0.2), archive, random.Random(f"{s}-{rnd}"), n)
            (q / f"raw_r{rnd:03d}.json").write_text(json.dumps({"prompts": prompts, "outputs": [], "gen": {}}), encoding="utf-8")
            seen = set(archive)
            for _ in range(n):
                st = I.random_strategy(rng, 4)
                t = I.fmt(st)
                rows.append({"round": rnd, "text": t, "st": {str(k): v for k, v in st.items()}, "reason": "ok", "repeat": t in seen,
                             "fit": _fit(t)})
                seen.add(t)
        (q / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def planted(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    Cfg = I.Cfg
    monkeypatch.setattr(I, "Cfg", lambda *a, **k: Cfg(*a, **dict(k, quick=True)))   # G1 on a quick blind seed 0
    I.search(Cfg("blind", seed=0, quick=True))
    stored = tmp_path / "lm_inspire"
    _plant_qwen(stored, Cfg)
    return stored


def test_gates_on_planted_runs_every_gate_counts_and_the_record_is_written_once(planted, monkeypatch, tmp_path):
    monkeypatch.setattr(F, "TOL", 1.0)
    monkeypatch.setattr(F, "DRIFT", 0.0)
    g = F.gates(planted)
    assert g["G1"] is True and g["G2"] == {"same": 300, "of": 300, "passed": True}
    assert all(g["G3"][f]["passed"] for f in F.FORMS) and all(g["passed"].values())
    assert (g["TOL"], g["form_sha256"], g["code_sha256"], g["reading_sha256"]) == (1.0, F.FORM_SHA, I.CODE_SHA, F._reading_sha())
    path = tmp_path / "lm_form" / "gates" / f"gates_{F.FORM_SHA[:8]}.json"
    keep = path.read_bytes()
    assert F.gates(planted) == json.loads(keep) and path.read_bytes() == keep      # the same results: kept as written
    monkeypatch.setattr(F, "TOL", 0.0)
    monkeypatch.setattr(F, "DRIFT", 1.0)
    with pytest.raises(SystemExit, match="exists with other results"):
        F.gates(planted)
    assert path.read_bytes() == keep
    path.unlink()
    g = F.gates(planted)
    assert not any(g["G3"][f]["passed"] for f in F.FORMS) and not any(g["passed"].values())


def test_gates_refuse_while_form_runs_of_other_form_code_exist(planted, tmp_path):
    d = tmp_path / "lm_form" / "mix_s7_b1000_w0.2"
    d.mkdir(parents=True)
    (d / "levers.json").write_text(json.dumps({"form_sha256": "other"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="refit only until the first form score exists"):
        F.gates(planted)
    (d / "levers.json").write_text(json.dumps({"form_sha256": F.FORM_SHA}), encoding="utf-8")
    assert F.gates(planted)["form_sha256"] == F.FORM_SHA          # runs of this form code do not stop it


def test_gates_G1_fails_when_the_loop_differs(planted, monkeypatch):
    monkeypatch.setattr(F, "TOL", 1.0)
    f = I.Cfg("blind", seed=0).dir / "final.json"
    f.write_text(f.read_text(encoding="utf-8") + " ", encoding="utf-8")
    g = F.gates(planted)
    assert g["G1"] is False and not any(g["passed"].values())


def test_gates_G2_counts_each_prompt(planted, monkeypatch):
    monkeypatch.setattr(F, "TOL", 1.0)
    ctx = F.qwen_contexts(planted)
    monkeypatch.setattr(F, "qwen_contexts", lambda stored: ctx)
    p = planted / F.QWEN[1] / "raw_r001.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw["prompts"][7] += " "
    p.write_text(json.dumps(raw), encoding="utf-8")
    g = F.gates(planted)
    assert g["G2"] == {"same": 299, "of": 300, "passed": False} and not any(g["passed"].values())


def test_gates_G3_draws_three_lines_per_context_in_the_language(planted, monkeypatch):
    sizes = []
    real = F.measures
    monkeypatch.setattr(F, "measures", lambda items: sizes.append(len(items)) or real(items))
    F.gates(planted)
    n = 3 * (100 + 9 * 5)
    assert sizes == [n, 3 * n, 3 * n]
    monkeypatch.setitem(F.CHILD, "mix", lambda shown, rng, terms=4: {0: 10})
    with pytest.raises(AssertionError, match="outside the language"):
        F.gates(planted)


def test_qwen_contexts_rebuild_the_stored_prompts_and_refuse_a_changed_one(planted):
    ctx = F.qwen_contexts(planted)
    assert len(ctx) == 3 * (100 + 9 * 5)
    p = planted / F.QWEN[2] / "raw_r005.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw["prompts"][0] += " "
    p.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(AssertionError, match="does not give the stored prompts"):
        F.qwen_contexts(planted)
