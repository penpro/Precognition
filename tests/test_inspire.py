"""The inspiration lever (precog/lm/inspire.py) on CPU: the strategy language, its interpreter against slow reference
code and against worlds.py's own counting rules, the search with both proposers, and the sampling switch."""
import hashlib
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from precog import config
from precog.lm import inspire as I
from precog.lm import worker
from precog.lm import worlds as W

FAMS = list(W.MECHS)


def _worlds(fams, n=8, seed=3):
    rng = random.Random(seed)
    return [w for f in fams for T in W.LEVELS[f] for _ in range(n) for w in W.make_pair(f, T, rng)]


# ---------------------------------------------------------------- the language
def test_text_round_trip_and_canonical_form():
    rng = random.Random(0)
    for _ in range(2000):
        st = I.random_strategy(rng, 4)
        st = {i: w for i, w in st.items() if w}
        back, why = I.parse(I.fmt(st))
        assert why == "ok" and back == st
    assert I.fmt({}) == "0" and I.parse("0") == ({}, "ok") and I.parse("guess") == ({}, "ok")
    assert I.parse(" 2 * sum( pair , net ) - max(item,bad) .")[0] == {I.INDEX[("sum", "pair", "net")]: 2, I.INDEX[("max", "item", "bad")]: -1}
    assert I.parse("sum(item,s) + sum(item,s) - 2*sum(item,s)") == ({}, "ok")       # terms add up; zero drops out
    assert I.fmt(I.parse("-3*near_failure(pair) + 1*min(prec,rate)")[0]) == "1*min(prec,rate) - 3*near_failure(pair)"


@pytest.mark.parametrize("text,reason", [
    (None, "no_answer_line"), ("", "empty"), ("   ", "empty"), ("sum(item,s) sum(pair,s)", "syntax"), ("2**sum(item,s)", "syntax"),
    ("sum[item,s]", "syntax"), ("foo(item,s)", "unknown_function"), ("sum(names,s)", "unknown_kind"), ("sum(item)", "missing_stat"),
    ("near_success(item,s)", "extra_stat"), ("sum(item,wins)", "unknown_stat"), ("0*sum(item,s)", "weight_range"),
    ("10*sum(item,s)", "weight_range"), ("9*sum(item,s)+9*sum(item,s)", "weight_range"),
    ("sum(item,s)+sum(item,f)+sum(pair,s)+sum(pair,f)+sum(prec,s)", "too_many_terms"), ("import os", "syntax"),
    ("__import__('os').system('x')", "syntax")])
def test_bad_proposals_are_rejected_with_their_reason(text, reason):
    assert I.parse(text) == (None, reason)


def test_the_term_list_is_complete_and_has_no_duplicates():
    assert len(I.TERMS) == len(set(I.TERMS)) == 3 * 3 * 9 + 2 * 3
    assert all(I.TERMS[I.INDEX[t]] == t for t in I.TERMS)


# ---------------------------------------------------------------- the interpreter
def _slow(w, st):
    """Written again from the definitions in LANGUAGE, one action at a time, without the feature matrix."""
    order = w["family"] in W.ORDER_FAMS
    un, S, F = W.split(w)

    def parts(a, kind):
        if order:
            return {"item": [(e, i) for i, e in enumerate(a)], "pair": [(a[i], a[i + 1]) for i in range(3)],
                    "prec": [(a[i], a[j]) for i in range(4) for j in range(i + 1, 4)]}[kind]
        return [(e,) for e in a] if kind == "item" else [(x, y) for x in sorted(a) for y in sorted(a) if x < y]

    def value(a, i):
        g, kind, sname = I.TERMS[i]
        if g in I.NEARS:
            pool = S if g == "near_success" else F
            return max((len(set(parts(a, kind)) & set(parts(t, kind))) for t in pool), default=0)
        vals = []
        for p in parts(a, kind):
            s = sum(p in parts(t, kind) for t in S)
            f = sum(p in parts(t, kind) for t in F)
            vals.append({"s": s, "f": f, "net": s - f, "won": s > 0, "lost": f > 0, "safe": s > 0 and f == 0, "bad": f > 0 and s == 0,
                         "unseen": s + f == 0, "rate": (s + 1) / (s + f + 2)}[sname])
        return {"sum": sum, "min": min, "max": max}[g](float(v) for v in vals)
    score = [sum(wt * value(a, i) for i, wt in st.items()) for a in un]
    b = max(score)
    top = [a for a, x in zip(un, score) if x >= b - 1e-9]
    return {a: 1 / len(top) for a in top}


@pytest.mark.parametrize("fam", FAMS)
def test_interpreter_equals_slow_reference_code(fam):
    rng = random.Random(hash(fam) % 1000)
    for w in _worlds([fam], 4, seed=11):
        for _ in range(6):
            st = I.random_strategy(rng, 4)
            assert I.play(w, st) == pytest.approx(_slow(w, st))


def test_the_language_reproduces_worlds_counting_rules_exactly():
    same = {"success_count": "sum(item,s)", "member_pair_vote": "sum(pair,net)", "seen_in_a_success": "sum(item,won)",
            "pair_vote": "sum(pair,net)", "before_after_vote": "sum(prec,net)", "vote_3211": "3*sum(pair,s) - 2*sum(pair,f) + sum(prec,net)"}
    n = 0
    for w in _worlds(FAMS, 10, seed=5):
        rules = W.count_rules(w)
        for name, text in same.items():
            if name in rules:
                assert I.play(w, I.parse(text)[0]) == rules[name], (w["family"], name)
                n += 1
    assert n > 1000


def test_world_set_rates_equal_pass_rates_of_the_played_distribution():
    ws = I.WorldSet(_worlds(["trio", "relay", "alloy", "dance"], 5, seed=7))
    rng = random.Random(2)
    sts = [{}] + [I.random_strategy(rng, 4) for _ in range(25)]
    own, twin = ws.rates(sts)
    for k, w in enumerate(ws.worlds):
        tw = ws.worlds[k ^ 1]
        for j, st in enumerate(sts):
            assert own[k, j] == pytest.approx(W.pass_rate(w, I.play(w, st)))
            assert twin[k, j] == pytest.approx(W.pass_rate(w, I.play(tw, st)))       # its play in the twin, run here
    assert own[:, 0] == pytest.approx([W.pass_rate(w, W.tweak_rules(w)["guess"]) for w in ws.worlds])   # the empty strategy guesses


def test_a_strategy_blind_to_outcomes_has_no_evidence_difference():
    ws = I.WorldSet(_worlds(["trio", "relay", "alloy", "dance", "choir"], 6, seed=9))
    blind = [I.parse(t)[0] for t in ("sum(item,unseen)", "2*max(pair,unseen) - min(prec,unseen)", "0")]
    own, twin = ws.rates(blind)
    assert np.abs(own - twin).max() == 0.0                    # twins share names and trials: the same play, world by world
    seeing = I.parse("3*sum(pair,s) - 2*sum(pair,f) + sum(prec,net)")[0]
    own, twin = ws.rates([seeing])
    assert (own - twin).mean() > 0.1


def test_world_sets_are_disjoint_draws_and_the_held_out_sets_hold_no_trained_family():
    sets = {name: I.make_set(name, 5) for name in I.SETS}
    assert {w["family"] for w in sets["search"]} == {w["family"] for w in sets["check"]} == {"trio", "relay"}
    assert {w["family"] for w in sets["held_out"]} == {"alloy", "dance"} and {w["family"] for w in sets["choir"]} == {"choir"}
    key = lambda w: (tuple(w["names"]), tuple(map(tuple, w["trials"])))
    assert not {key(w) for w in sets["search"]} & {key(w) for w in sets["check"]}
    assert I.make_set("search", 5) == sets["search"]          # the same seed gives the same worlds


# ---------------------------------------------------------------- the search
def _cfg(tmp_path, monkeypatch, **kw):
    monkeypatch.setattr(config, "DATA", tmp_path)
    args = dict(budget=60, batch=20, pairs=4, first=8, seed=1)
    args.update(kw)
    return I.Cfg(**args)


def test_blind_search_is_deterministic_never_loses_its_best_and_reads_other_sets_only_at_the_end(tmp_path, monkeypatch):
    seen = []
    real = I.make_set
    monkeypatch.setattr(I, "make_set", lambda name, pairs: seen.append(name) or real(name, pairs))
    cfg = _cfg(tmp_path, monkeypatch)
    out = I.search(cfg)
    assert seen[0] == "search" and seen[1:] == ["search", "check", "held_out", "choir"]      # selection never builds another set
    rows = [json.loads(x) for x in (cfg.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(r["round"] == 0 for r in rows) == 8 and sum(r["round"] > 0 for r in rows) == 60 == out["proposals"]
    assert all(r["text"] is not None and r["reason"] == "ok" for r in rows) and out["valid"] == 1.0
    curve = [b for _, b in out["curve"]]
    assert curve == sorted(curve) and curve[-1] >= out["first_population_best"]
    best = max((r for r in rows if r["fit"] is not None), key=lambda r: r["fit"])
    assert out["sets"]["search"]["worked"] == pytest.approx(best["fit"])
    again = I.Cfg(budget=60, batch=20, pairs=4, first=8, seed=1)
    again.dir = tmp_path / "again"
    out2 = I.search(again)
    assert out2["best"] == out["best"] and out2["curve"] == out["curve"]
    assert (again.dir / "proposals.jsonl").read_bytes() == (cfg.dir / "proposals.jsonl").read_bytes()


def test_a_search_cut_short_resumes_to_the_same_result(tmp_path, monkeypatch):
    whole = I.search(_cfg(tmp_path / "a", monkeypatch))
    cfg = _cfg(tmp_path / "b", monkeypatch)
    real, calls = I._children_dice, []

    def stop_after_two(c, archive, rng, n=None):
        calls.append(1)
        if len(calls) > 2:
            raise KeyboardInterrupt
        return real(c, archive, rng, n)
    monkeypatch.setattr(I, "_children_dice", stop_after_two)
    with pytest.raises(KeyboardInterrupt):
        I.search(cfg)
    monkeypatch.setattr(I, "_children_dice", real)
    assert I.search(cfg)["curve"] == whole["curve"]
    with pytest.raises(AssertionError, match="other levers"):
        I.search(_relabel(cfg, wild=0.5))                         # a folder is never continued with other levers


def _relabel(cfg, **kw):
    other = I.Cfg(**dict(cfg.levers(), **kw))
    other.dir = cfg.dir                                           # the same folder, other levers
    return other


def test_model_proposer_counts_every_output_stores_it_first_and_passes_the_randomness_lever(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch, proposer="qwen", wild=0.5, temperature=1.3, top_p=0.9)
    calls = []
    outputs = ["I would reward pairs.\nAnswer: 2*sum(pair,net) - 1*max(item,bad)", "Answer: sum(names,s)", "no answer here",
               "Answer: 0", "Answer: 2*sum(pair,net)-max(item,bad)"]

    def fake_generate(tag, questions, adapter=None, damage=None, max_new_tokens=300, sample=None):
        calls.append((tag, len(questions), sample, max_new_tokens))
        for q in questions:
            assert "Stats S:" in q and "Strategies tried so far" in q and q.rstrip().endswith("'Answer: <strategy>'.")
        assert not list(cfg.dir.glob(f"raw_r{len(calls):03d}.json"))                 # nothing stored for this round yet
        return [outputs[i % len(outputs)] for i in range(len(questions))]
    monkeypatch.setattr(worker, "generate", fake_generate)
    out = I.search(cfg)
    assert [c[0] for c in calls] == ["qwen"] * 3 and all(c[1] == 20 and c[3] == 256 for c in calls)
    assert [c[2] for c in calls] == [{"temperature": 1.3, "top_p": 0.9, "top_k": 0, "seed": 100003 + r} for r in (1, 2, 3)]
    raws = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(cfg.dir.glob("raw_r*.json"))]
    assert len(raws) == 3 and all(len(r["outputs"]) == len(r["prompts"]) == 20 for r in raws)
    assert out["proposals"] == 60 and out["valid"] == pytest.approx(3 / 5)
    assert out["reasons"] == {"no_answer_line": 12, "ok": 36, "unknown_kind": 12}
    rows = [json.loads(x) for x in (cfg.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines() if '"raw"' in x]
    assert len(rows) == 60 and sum(r["repeat"] for r in rows) >= 33          # the same two strategies again and again
    nudged = sum(any(n.split("{")[0][:20] in q for n in I.NUDGES) for r in raws for q in r["prompts"])
    assert 10 < nudged < 50                                                     # about half the prompts carry a random nudge


def test_blind_and_model_runs_start_from_the_same_first_population(tmp_path, monkeypatch):
    a = _cfg(tmp_path, monkeypatch)
    I.search(a)
    b = _cfg(tmp_path, monkeypatch, proposer="smol")
    monkeypatch.setattr(worker, "generate", lambda tag, qs, **k: ["Answer: 0"] * len(qs))
    I.search(b)
    first = lambda c: [json.loads(x)["text"] for x in (c.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines()
                       if json.loads(x)["round"] == 0]
    assert first(a) == first(b) and len(first(a)) == 8


# ---------------------------------------------------------------- the randomness lever in the generation path
def test_sampling_reaches_the_model_only_when_asked(tmp_path, monkeypatch):
    jobs = []

    def fake_run(job):
        jobs.append(dict(job))
        Path(job["out"]).write_text(json.dumps(["x"] * len(job["questions"])), encoding="utf-8")
    monkeypatch.setattr(worker, "_run", fake_run)
    worker.generate("qwen", ["q"])
    worker.generate("qwen", ["q"], sample={"temperature": 0.9, "top_p": 1.0, "top_k": 0, "seed": 4})
    assert "sample" not in jobs[0] and jobs[1]["sample"] == {"temperature": 0.9, "top_p": 1.0, "top_k": 0, "seed": 4}
    got = []

    class FakeLM:
        def __init__(self, tag, adapter=None, damage=None):
            pass

        def generate(self, questions, max_new_tokens=300, **kw):
            got.append(kw)
            return ["a"] * len(questions)
    fake = types.ModuleType("precog.lm.model")
    fake.LM, fake.train_lora = FakeLM, None
    monkeypatch.setitem(sys.modules, "precog.lm.model", fake)
    for job in jobs:
        job["out"] = str(tmp_path / "o.json")
        (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
        worker._main(str(tmp_path / "job.json"))
    assert got == [{}, {"sample": {"temperature": 0.9, "top_p": 1.0, "top_k": 0, "seed": 4}}]     # greedy calls are unchanged


# ---------------------------------------------------------------- review 7 (correctness lens): tests that kill the surviving mutants
def test_a_near_tie_is_not_taken_for_a_tie():
    # here 1*sum(item,rate) - 1*max(pair,rate) puts (0,4,6) above (0,2,3) by 1/1260, and only (0,4,6) works
    w = {"family": "alloy", "T": 12, "names": ["Tekon", "Bines", "Vifan", "Konal", "Fovin", "Nopul", "Likan"], "mech": [0, 2, 1],
         "trials": [[0, 1, 3], [0, 3, 6], [0, 2, 4], [4, 5, 6], [1, 4, 6], [0, 1, 6], [0, 3, 4], [1, 2, 4], [2, 3, 6], [3, 4, 5],
                    [1, 3, 5], [1, 2, 3]],
         "outs": [False, True, False, False, False, False, True, False, True, False, False, False]}
    st = I.parse("sum(item,rate) - max(pair,rate)")[0]
    un, X = I.features(w)
    v = sorted(X @ np.array([st.get(i, 0) for i in range(len(I.TERMS))], float), reverse=True)
    assert 0 < v[0] - v[1] < 1e-3
    assert I.play(w, st) == {(0, 4, 6): 1.0}
    own, twin = I.WorldSet([w, w]).rates([st])
    assert own[0, 0] == twin[0, 0] == 1.0


def test_rates_do_not_depend_on_how_many_strategies_are_scored_together():
    ws = I.WorldSet(_worlds(["trio", "relay"], 2, seed=4))
    rng = random.Random(6)
    sts = [I.random_strategy(rng, 4) for _ in range(150)]          # more than one chunk of 64, as with the default --batch 100
    own, twin = ws.rates(sts)
    for j in (0, 63, 64, 100, 149):
        o, t = ws.rates([sts[j]])
        assert own[:, j] == pytest.approx(o[:, 0]) and twin[:, j] == pytest.approx(t[:, 0])
    assert ws.score(sts) == pytest.approx(own.mean(0))


def test_parse_accepts_four_terms_backticks_and_a_whole_copied_prompt_line():
    four = "sum(item,s) - 2*min(pair,f) + 3*max(prec,rate) - near_failure(item)"
    st, why = I.parse(four)
    assert why == "ok" and len(st) == 4 and I.parse(four, max_terms=3) == (None, "too_many_terms")
    assert I.parse(f"`{four}`") == (st, "ok")
    shown = I.prompt([(0.5, "2*sum(pair,net)"), (0.75, I.fmt(st))], 4, None)
    lines = [ln for ln in shown.splitlines() if ln.startswith("Answer: ") and "won" in ln]
    assert len(lines) == 2
    assert [I.parse(W.answer_line(ln)) for ln in lines] == [I.parse("2*sum(pair,net)"), (st, "ok")]   # the score label is dropped


@pytest.mark.parametrize("max_terms", [1, 2, 3, 4])
def test_blind_operators_keep_the_term_limit_and_always_make_a_valid_strategy(max_terms):
    rng = random.Random(max_terms)
    same = 0
    for _ in range(3000):
        st = {rng.randrange(len(I.TERMS)): rng.choice(I.BLIND_WEIGHTS) for _ in range(rng.randint(1, max_terms))}
        other = I.random_strategy(rng, max_terms)
        for out in (I.mutate(st, rng, max_terms), I.crossover(st, other, rng, max_terms)):
            assert 1 <= len(out) <= max_terms
            assert all(0 <= i < len(I.TERMS) and w in I.BLIND_WEIGHTS for i, w in out.items())
            assert I.parse(I.fmt(out), max_terms) == (out, "ok")
        same += I.mutate(st, rng, max_terms) == st
    assert same / 3000 < 0.02                                       # a mutation is almost never a no-op


def test_every_round_of_every_seed_draws_its_own_random_strategies(tmp_path, monkeypatch):
    rounds = {}
    for seed in (0, 1):
        cfg = _cfg(tmp_path, monkeypatch, wild=1.0, seed=seed)    # every child is a fresh random strategy
        I.search(cfg)
        for x in (cfg.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(x)
            rounds.setdefault((seed, r["round"]), []).append(r["text"])
    later = [tuple(v) for k, v in rounds.items() if k[1] > 0]
    assert len(later) == 6 and len(set(later)) == 6


def test_a_model_proposal_is_held_to_the_terms_lever(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch, proposer="qwen", terms=2, budget=20)
    two = ["Answer: sum(item,s) + sum(pair,s) + sum(prec,s)", "Answer: sum(item,s) - sum(pair,f)"]
    monkeypatch.setattr(worker, "generate", lambda tag, qs, **k: [two[i % 2] for i in range(len(qs))])
    out = I.search(cfg)
    assert out["reasons"] == {"ok": 10, "too_many_terms": 10}
    prompts = json.loads((cfg.dir / "raw_r001.json").read_text(encoding="utf-8"))["prompts"]
    assert all("at most 2 terms" in q for q in prompts)


def test_a_model_search_with_rejected_outputs_resumes_to_the_same_result(tmp_path, monkeypatch):
    outs = ["Answer: 2*sum(pair,net) - max(item,bad)", "no answer here", "Answer: sum(names,s)", "Answer: 3*max(prec,s)"]

    def fake(tag, qs, **k):
        return [outs[i % len(outs)] for i in range(len(qs))]
    monkeypatch.setattr(worker, "generate", fake)
    whole = I.search(_cfg(tmp_path / "a", monkeypatch, proposer="qwen"))
    cfg = _cfg(tmp_path / "b", monkeypatch, proposer="qwen")
    calls = []

    def stop_after_two(tag, qs, **k):
        calls.append(1)
        if len(calls) > 2:
            raise KeyboardInterrupt
        return fake(tag, qs, **k)
    monkeypatch.setattr(worker, "generate", stop_after_two)
    with pytest.raises(KeyboardInterrupt):
        I.search(cfg)
    monkeypatch.setattr(worker, "generate", fake)
    assert I.search(cfg) == whole


def test_the_final_summary_agrees_with_the_log_and_with_a_fresh_reading(tmp_path, monkeypatch):
    outs = ["Answer: 2*sum(pair,net) - max(item,bad)", "no answer here", "Answer: sum(names,s)", "Answer: 3*max(prec,s)",
            "Answer: max(pair,s)"]
    monkeypatch.setattr(worker, "generate", lambda tag, qs, **k: [outs[i % len(outs)] for i in range(len(qs))])
    cfg = _cfg(tmp_path, monkeypatch, proposer="qwen")
    out = I.search(cfg)
    rows = [json.loads(x) for x in (cfg.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines()]
    valid = [r for r in rows if r["round"] > 0 and r["text"] is not None]
    assert out["first_population_best"] == max(r["fit"] for r in rows if r["round"] == 0)
    assert out["repeats"] == pytest.approx(np.mean([r["repeat"] for r in valid]))
    assert out["curve_by_valid"] == [[n, max([out["first_population_best"]] + [r["fit"] for r in valid[:n]])] for n in range(25, len(valid) + 1, 25)]
    st = I.parse(out["best"])[0]
    diffs = []
    for name in I.SETS:
        ws = I.WorldSet(I.make_set(name, cfg.pairs))
        own, twin = ws.rates([st])
        got = out["sets"][name]
        assert got["worked"] == pytest.approx(own[:, 0].mean())
        assert got["evidence_difference"] == pytest.approx((own - twin)[:, 0].mean())
        assert got["by_family"] == pytest.approx({f: own[ws.family == f, 0].mean() for f in I.SETS[name]})
        diffs.append(got["evidence_difference"])
    assert any(abs(d) > 0.01 for d in diffs)                      # the sign check above is not vacuous


def test_world_sets_are_drawn_cell_by_cell_from_their_fixed_seeds():
    assert I.SEEDS == {"search": 9301, "check": 9351, "held_out": 9401, "choir": 9451, "calibrate": 9551}
    for name, fams in I.SETS.items():
        got = I.make_set(name, 3)
        cells = W.cells(fams)
        assert len(got) == 2 * 3 * len(cells)
        for k, (fam, T) in enumerate(cells):
            rng = random.Random(I.SEEDS[name] + k)
            assert got[6 * k:6 * k + 6] == [w for _ in range(3) for w in W.make_pair(fam, T, rng)]


# ---------------------------------------------------------------- review 7 (fairness lens): the usable-matched control
def _rows(cfg):
    return [json.loads(x) for x in (cfg.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines()]


def _dice_model(valid_share):
    """A planted 'model' with no ideas: blind's own mutation of a strategy it is shown, usable valid_share of the time."""
    def fake_generate(tag, questions, adapter=None, damage=None, max_new_tokens=300, sample=None):
        rng = random.Random(sample["seed"])
        out = []
        for q in questions:
            shown = [I.parse(line.split("Answer: ", 1)[1].split("    (won")[0])[0] for line in q.splitlines() if line.startswith("Answer: ")]
            st = I.mutate(rng.choice(shown), rng, 4)
            out.append(f"Answer: {I.fmt(st)}" if rng.random() < valid_share else "Answer: sum(item,sum(pair,s))")
        return out
    return fake_generate


def test_usable_matched_blind_copies_the_model_runs_usable_proposals_per_round(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(worker, "generate", _dice_model(0.2))
    model = I.Cfg("qwen", budget=200, batch=40, pairs=4, first=8, seed=3)
    out = I.search(model)
    assert 0.05 < out["valid"] < 0.4
    usable = [sum(r["round"] == k and r["text"] is not None for r in _rows(model)) for k in range(1, 6)]
    blind = I.Cfg("blind", budget=200, batch=40, pairs=4, first=8, seed=3, match=str(model.dir))
    got = I.search(blind)
    rows = _rows(blind)
    assert [sum(r["round"] == k for r in rows) for k in range(1, 6)] == usable          # same rounds, same usable count in each
    assert got["proposals"] == sum(usable) and got["valid"] == 1.0
    assert [r["text"] for r in rows if r["round"] == 0] == [r["text"] for r in _rows(model) if r["round"] == 0]
    assert json.loads((blind.dir / "levers.json").read_text(encoding="utf-8"))["match"] == str(model.dir)
    assert "match" not in json.loads((model.dir / "levers.json").read_text(encoding="utf-8"))   # unmatched runs keep their levers


def test_a_matched_control_refuses_a_run_from_other_worlds_or_another_start(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(worker, "generate", _dice_model(0.5))
    model = I.Cfg("qwen", budget=40, batch=20, pairs=4, first=8, seed=3)
    I.search(model)
    for kw in ({"seed": 4}, {"pairs": 5}):
        args = dict(budget=40, batch=20, pairs=4, first=8, seed=3, match=str(model.dir))
        args.update(kw)
        try:
            I.search(I.Cfg("blind", **args))
        except ValueError as e:
            assert "differs" in str(e)
        else:
            raise AssertionError(f"a control matched across {kw} was accepted")




# ---------------------------------------------------------------- review 7 (safety lens): decoration, long digits, other code
@pytest.mark.parametrize("raw", [
    "**Answer:** 2*sum(pair,net) - 1*max(item,bad)",
    "Answer: **2*sum(pair,net) - 1*max(item,bad)**",
    "Answer: `2*sum(pair,net) - 1*max(item,bad)`.",
    "Answer: <2*sum(pair,net) - 1*max(item,bad)>",
    "Answer: 2*sum(pair,net) - 1*max(item,bad) (won 87.5% of games).",
    "Answer: $2*sum(pair,net) - 1*max(item,bad)$"])
def test_a_well_formed_strategy_in_common_answer_decoration_is_read(raw):
    want = {I.INDEX[("sum", "pair", "net")]: 2, I.INDEX[("max", "item", "bad")]: -1}
    assert I.parse(W.answer_line(raw)) == (want, "ok")


def test_decoration_never_changes_a_weight_and_long_digit_strings_are_rejected_not_raised():
    assert I.parse(".5*sum(item,s)") == (None, "syntax")                 # a decimal weight is not read as 5
    assert I.parse("2*sum(item,max(pair,s))") == (None, "syntax")        # nesting is still refused
    assert I.parse("1" * 5000 + "*sum(item,s)") == (None, "weight_range")
    assert I.parse("0" * 5000 + "9*sum(item,s)") == ({I.INDEX[("sum", "item", "s")]: 9}, "ok")      # leading zeros are harmless


def test_a_folder_is_never_continued_with_other_code(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    real, calls = I._children_dice, []

    def stop_after_one(c, archive, rng, n=None):
        calls.append(1)
        if len(calls) > 1:
            raise KeyboardInterrupt
        return real(c, archive, rng, n)
    monkeypatch.setattr(I, "_children_dice", stop_after_one)
    with pytest.raises(KeyboardInterrupt):
        I.search(cfg)
    monkeypatch.setattr(I, "_children_dice", real)
    assert json.loads((cfg.dir / "levers.json").read_text(encoding="utf-8"))["code_sha256"] == I.CODE_SHA
    monkeypatch.setattr(I, "CODE_SHA", "0" * 64)                        # worlds.py, the language, prompt or proposers edited
    with pytest.raises(AssertionError, match="other code"):
        I.search(cfg)


# ---------------------------------------------------------------- after review 7: fair controls and the reading
def test_every_proposer_works_from_the_same_kind_of_parents(tmp_path, monkeypatch):
    """One draw of parents per new strategy, by the same function, for the dice and for a model."""
    calls = []
    real = I._parents
    monkeypatch.setattr(I, "_parents", lambda top, rng: calls.append(len(top)) or real(top, rng))
    for proposer in ("blind", "hill", "qwen"):
        calls.clear()
        if proposer == "qwen":
            monkeypatch.setattr(worker, "generate", lambda tag, qs, **k: ["Answer: 2*sum(pair,net)"] * len(qs))
        I.search(_cfg(tmp_path / proposer, monkeypatch, proposer=proposer))
        assert len(calls) == 60, proposer                                   # 3 rounds of 20, one draw each


def test_hill_always_starts_from_the_best_so_far(tmp_path, monkeypatch):
    seen = []
    real_m, real_c = I.mutate, I.crossover
    monkeypatch.setattr(I, "mutate", lambda st, rng, k: seen.append(("m", I.fmt(st))) or real_m(st, rng, k))
    monkeypatch.setattr(I, "crossover", lambda a, b, rng, k: seen.append(("c", I.fmt(a))) or real_c(a, b, rng, k))
    cfg = _cfg(tmp_path, monkeypatch, proposer="hill", wild=0.0)
    best_before = {}
    real_top = I._top

    def spy(archive, k):
        out = real_top(archive, k)
        best_before.setdefault(len(seen), out[0]["text"])
        return out
    monkeypatch.setattr(I, "_top", spy)
    I.search(cfg)
    assert seen and all(kind in "mc" for kind, _ in seen)
    starts = sorted(best_before)
    for i, (kind, text) in enumerate(seen):
        round_start = max(s for s in starts if s <= i)
        assert text == best_before[round_start]                             # every edit starts from that round's best


def test_the_budget_is_spent_exactly(tmp_path, monkeypatch):
    out = I.search(_cfg(tmp_path, monkeypatch, budget=50, batch=20))
    assert out["proposals"] == 50 and [n for n, _ in out["curve"]] == [20, 40, 50]


def test_curves_start_at_the_shared_first_population(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "generate", lambda tag, qs, **k: ["Answer: 1*sum(item,unseen)"] * len(qs))   # a poor idea, over and over
    out = I.search(_cfg(tmp_path, monkeypatch, proposer="smol"))
    assert all(b >= out["first_population_best"] for _, b in out["curve"] + out["curve_by_valid"])
    assert out["curve"][-1][1] == pytest.approx(out["first_population_best"])        # nothing better was found


def test_the_archive_top_is_read_on_every_set(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    out = I.search(cfg)
    rows = [json.loads(x) for x in (cfg.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines()]
    seen = {}
    for r in rows:
        if r["text"] is not None and r["text"] not in seen:
            seen[r["text"]] = (r["fit"], len(r["st"]), r["text"])
    want = [t for t in sorted(seen, key=lambda t: (-seen[t][0], seen[t][1], t))][:I.TOP]
    assert out["top24"] == want and out["best"] == want[0]
    for name in I.SETS:
        ws = I.WorldSet(I.make_set(name, cfg.pairs))
        own, twin = ws.rates([I.parse(t)[0] for t in want])
        assert out["sets"][name]["top24_worked"] == pytest.approx(own.mean())
        assert out["sets"][name]["top24_evidence_difference"] == pytest.approx((own - twin).mean())


@pytest.mark.parametrize("kw", [{"temperature": 0.0}, {"top_p": 0.0}, {"top_p": 1.5}, {"wild": 1.5}, {"budget": 0}, {"terms": 5},
                                {"proposer": "gpt"}, {"proposer": "qwen", "match": "somewhere"}])
def test_levers_out_of_range_are_refused_before_anything_runs(kw):
    with pytest.raises(ValueError):
        I.Cfg(**kw)


def test_a_round_cut_while_its_log_was_written_is_done_again(tmp_path, monkeypatch):
    whole = I.search(_cfg(tmp_path / "a", monkeypatch))
    cfg = _cfg(tmp_path / "b", monkeypatch)
    I.search(cfg)
    log = cfg.dir / "proposals.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
    log.write_text("".join(lines[:-7]) + lines[-7][:25], encoding="utf-8")      # the last round half written, its last line cut
    (cfg.dir / "final.json").unlink()
    assert I.search(cfg)["curve"] == whole["curve"]
    assert log.read_text(encoding="utf-8") == (tmp_path / "a" / "lm_inspire" / cfg.dir.name / "proposals.jsonl").read_text(encoding="utf-8")


def test_a_model_round_cut_after_its_outputs_were_stored_uses_them(tmp_path, monkeypatch):
    calls = []

    def gen(tag, qs, **k):
        calls.append(len(qs))
        return ["Answer: 2*sum(pair,net)"] * len(qs)
    monkeypatch.setattr(worker, "generate", gen)
    cfg = _cfg(tmp_path, monkeypatch, proposer="qwen")
    I.search(cfg)
    log = cfg.dir / "proposals.jsonl"
    rows = log.read_text(encoding="utf-8").splitlines(keepends=True)
    log.write_text("".join(r for r in rows if json.loads(r)["round"] < 3), encoding="utf-8")   # round 3 stored, never logged
    (cfg.dir / "final.json").unlink()
    I.search(cfg)
    assert calls == [20, 20, 20]                                            # no fresh draw for round 3


def test_a_matched_hill_control_and_the_report_pair_runs_by_seed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(worker, "generate", _dice_model(0.3))
    model = I.Cfg("qwen", budget=100, batch=25, pairs=4, first=8, seed=2)
    I.search(model)
    for dice in I.DICE:
        I.search(I.Cfg(dice, budget=100, batch=25, pairs=4, first=8, seed=2))
        I.search(I.Cfg(dice, budget=100, batch=25, pairs=4, first=8, seed=2, match=str(model.dir)))
    capsys.readouterr()
    out = I.report(pairs=4)
    text = capsys.readouterr().out
    assert len(out["runs"]) == 5 and "no control yet" not in text and "n/a" not in text.split("after N usable")[1].split("(each N cell")[0]
    assert f"{model.dir.name}" in text and " vs blind " in text and " vs hill " in text


def _plant(cfg, check, repeats=0.1, usable=None, held=None, gen=None):
    """A planted final.json holding only what report() reads; no search is run. gen: the generation record of a stored
    round (raw_r001.json holds only that)."""
    sets = {name: {"worked": check if name == "check" else 0.5, "top24_worked": 0.5, "evidence_difference": 0.0}
            for name in ("search", "check", "held_out", "choir")}
    out = {"levers": cfg.levers(), "code_sha256": I.CODE_SHA, "usable": cfg.budget if usable is None else usable,
           "proposals": cfg.budget, "repeats": repeats, "curve_by_valid": [], "curve_by_new": [], "sets": sets}
    if held is not None:
        out["held"] = held
    cfg.dir.mkdir(parents=True)
    (cfg.dir / "final.json").write_text(json.dumps(out), encoding="utf-8")
    if gen is not None:
        (cfg.dir / "raw_r001.json").write_text(json.dumps({"gen": gen}), encoding="utf-8")


def test_the_gate_line_is_the_mean_over_a_settings_seeds_against_the_better_plain_dice(tmp_path, monkeypatch, capsys):
    """PLAN.md 21c reads pilot 3 from the per-setting mean of the primary and from the pooled mask-decided share. Planted
    finals: hill is the better dice in seed 1 only; the free and held runs of one model are separate settings; dice matched
    to a free run (worse, and repeating more) must not be read, nor a matched hill where the plain one is missing; one
    setting misses a control, one has none at all, one mixes generation records; one model's repeats are None; the free
    model has a fourth seed, which the gate reads only when no seeds are given."""
    monkeypatch.setattr(config, "DATA", tmp_path)
    root = tmp_path / "lm_inspire"
    root.mkdir()
    (root / "lines_p4.json").write_text(json.dumps({s: {"x": 0.5} for s in ("search", "check", "held_out", "choir")}))
    kw = dict(budget=100, pairs=4)
    blind, hill = [0.80, 0.70, 0.75], [0.78, 0.74, 0.70]
    free, heldc, smol = [0.79, 0.71, 0.80], [0.83, 0.70, 0.78], [0.81, 0.75]
    answers, asked, mask = [400, 500, 600], [0.8, 0.6, 0.7], [0.5, 0.2, 0.3]
    gen_a, gen_b = {"sha256": "a" * 64, "torch": "t", "transformers": "x"}, {"sha256": "b" * 64, "torch": "t", "transformers": "x"}
    short = {k: hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()[:8] for k, g in (("a", gen_a), ("b", gen_b))}
    for s in range(3):
        _plant(I.Cfg("blind", seed=s, **kw), blind[s], repeats=0.2)
        _plant(I.Cfg("hill", seed=s, **kw), hill[s], repeats=0.3)
        _plant(I.Cfg("qwen", seed=s, **kw), free[s], repeats=0.05, usable=40)
        _plant(I.Cfg("qwen", seed=s, grammar=True, **kw), heldc[s], repeats=0.07, gen=gen_a,
               held={"answers": answers[s], "asked": asked[s], "asked_cut": 0.0, "own": {"nested": 1}, "kept": 0.4,
                     "mask_decided": mask[s], "squeezed": 0.0, "tokens": 50.0, "answer_tokens": 20.0})
    _plant(I.Cfg("blind", seed=3, **kw), 0.60)           # a fourth seed of both qwen settings, read only without --seeds
    _plant(I.Cfg("hill", seed=3, **kw), 0.65)
    _plant(I.Cfg("qwen", seed=3, **kw), 0.90, repeats=0.05, usable=40)
    _plant(I.Cfg("qwen", seed=3, grammar=True, **kw), 0.70, repeats=0.07, gen=gen_a,
           held={"answers": 300, "asked": 0.9, "asked_cut": 0.0, "own": {"nested": 1}, "kept": 0.4,
                 "mask_decided": 0.6, "squeezed": 0.0, "tokens": 50.0, "answer_tokens": 20.0})
    for s in range(2):
        _plant(I.Cfg("smol", seed=s, **kw), smol[s], repeats=None, usable=40)
    _plant(I.Cfg("smol", seed=0, grammar=True, **kw), 0.80, gen=gen_a,   # a held setting with seed 0 only
           held={"answers": 200, "asked": 0.5, "asked_cut": 0.0, "own": {"nested": 1}, "kept": 0.4,
                 "mask_decided": 0.1, "squeezed": 0.0, "tokens": 50.0, "answer_tokens": 20.0})
    for dice in I.DICE:                                  # matched to the free qwen seed 0: never the primary's control
        _plant(I.Cfg(dice, seed=0, match=str(I.Cfg("qwen", seed=0, **kw).dir), **kw), 0.60, repeats=0.9)
    b200 = dict(budget=200, pairs=4)                     # a setting whose seed 1 has no plain hill control, only a matched one
    for s in range(2):
        _plant(I.Cfg("qwen", seed=s, **b200), 0.90, usable=80)
        _plant(I.Cfg("blind", seed=s, **b200), 0.85)
    _plant(I.Cfg("hill", seed=0, **b200), 0.80)
    _plant(I.Cfg("hill", seed=1, match=str(I.Cfg("qwen", seed=1, **b200).dir), **b200), 0.95)
    _plant(I.Cfg("qwen", seed=0, budget=300, pairs=4), 0.90, usable=80)   # a setting with no control at all
    b400 = dict(budget=400, pairs=4)                     # a setting whose seed 0 has a round 1 of other generation code
    for s, g in ((0, gen_b), (1, gen_a)):
        _plant(I.Cfg("qwen", seed=s, **b400), 0.90, usable=80, gen=g)
        _plant(I.Cfg("blind", seed=s, **b400), 0.85)
        _plant(I.Cfg("hill", seed=s, **b400), 0.80)
    (I.Cfg("qwen", seed=0, **b400).dir / "raw_r002.json").write_text(json.dumps({"gen": gen_a}), encoding="utf-8")
    capsys.readouterr()
    I.report(pairs=4)
    text = capsys.readouterr().out
    prim = text.split("primary (fork 18)")[1].split("\nafter N usable")[0].splitlines()[1:]
    got = {x.split()[0]: x for x in prim if x.strip()}

    def run_line(cfg, own, s):
        ref = max(blind[s], hill[s])
        who = "blind" if blind[s] >= hill[s] else "hill"
        return f"  {cfg.dir.name:<44} better dice {who:<6}{ref:.4f}   model {own:.4f}   difference {own - ref:+.4f}"

    def mean_line(key, own, ref, seeds, note=""):
        o, r = float(np.mean(own)), float(np.mean(ref))
        return f"  {key:<44} mean over seeds {seeds}: model {o:.4f}   better dice {r:.4f}   difference {o - r:+.4f}{note}"

    better = [max(b, h) for b, h in zip(blind, hill)]
    for s in range(3):
        assert got[I.Cfg("qwen", seed=s, **kw).dir.name] == run_line(I.Cfg("qwen", seed=s, **kw), free[s], s)
        assert got[I.Cfg("qwen", seed=s, grammar=True, **kw).dir.name] == run_line(I.Cfg("qwen", seed=s, grammar=True, **kw), heldc[s], s)
    assert "better dice hill" in got[I.Cfg("qwen", seed=1, **kw).dir.name]
    assert got["qwen_s*_b100_t1_w0.2"] == mean_line("qwen_s*_b100_t1_w0.2", free + [0.90], better + [0.65], "0,1,2,3")
    assert got["qwen_s*_b100_t1_w0.2_g"] == mean_line("qwen_s*_b100_t1_w0.2_g", heldc + [0.70], better + [0.65], "0,1,2,3")
    assert got["smol_s*_b100_t1_w0.2"] == mean_line("smol_s*_b100_t1_w0.2", smol, better[:2], "0,1")
    assert float(np.mean(heldc)) - float(np.mean(better)) != heldc[0] - better[0]          # a first-seed-only mean would show
    left = I.Cfg("qwen", seed=1, **b200).dir.name
    assert got[left] == f"  {left:<44} no plain hill control: left out of the primary"   # the matched hill is not read
    assert f"  {left:<44} vs hill   no control yet" in text
    assert got["qwen_s*_b200_t1_w0.2"] == mean_line("qwen_s*_b200_t1_w0.2", [0.90], [0.85], "0", "   INCOMPLETE: seed 1 left out")
    assert got["qwen_s*_b300_t1_w0.2"] == f"  {'qwen_s*_b300_t1_w0.2':<44} no seed has both plain controls   INCOMPLETE: seed 0 left out"
    assert got["qwen_s*_b400_t1_w0.2"] == mean_line("qwen_s*_b400_t1_w0.2", [0.90, 0.90], [0.85, 0.85], "0,1",
                                                    f"   MIXED GENERATION CODE: {', '.join(sorted(short.values()))} (not read)")
    assert sum("mean over" in x for x in got.values()) == 6
    pooled = [x for x in text.split("the grammar lever (_g)")[1].splitlines() if "pooled over" in x]
    n4 = sum(answers) + 300
    a4 = (sum(round(x * y) for x, y in zip(asked, answers)) + 270) / n4
    m4 = (sum(round(x * y) for x, y in zip(mask, answers)) + 180) / n4
    smol_pooled = f"  {'smol_s*_b100_t1_w0.2_g':<44} pooled over seeds 0 (200 answers): asked 50.0%   mask decided 10.0%"
    assert pooled == [f"  {'qwen_s*_b100_t1_w0.2_g':<44} pooled over seeds 0,1,2,3 ({n4} answers): asked {a4:.1%}   mask decided {m4:.1%}",
                      smol_pooled]
    n = sum(answers)
    a = sum(round(x * y) for x, y in zip(asked, answers)) / n
    m = sum(round(x * y) for x, y in zip(mask, answers)) / n
    assert f"{m:.1%}" != f"{float(np.mean(mask)):.1%}" and f"{m:.1%}" != f"{m4:.1%}"     # pooled, not the mean of shares
    held_line = [x for x in text.split("the grammar lever (_g)")[1].splitlines() if x.startswith(f"  {I.Cfg('qwen', seed=0, grammar=True, **kw).dir.name} ")][0]
    assert held_line.endswith(f"gen {short['a']}")
    new = {x.split()[0]: x for x in text.split("after N new proposals")[1].splitlines() if "repeats " in x and x[0] != "("}
    assert new[I.Cfg("qwen", seed=0, **kw).dir.name].split("repeats ")[1] == "0.05 / 0.20 / 0.30"   # plain, not matched
    assert new[I.Cfg("smol", seed=0, **kw).dir.name].split("repeats ")[1] == "n/a / 0.20 / 0.30"
    I.report(pairs=4, seeds=[0, 1, 2])                    # the gate read on seeds 0-2, as pilot 3's job asks
    text = capsys.readouterr().out
    assert "; read on seeds 0,1,2" in text.split("primary (fork 18)")[1].splitlines()[0]
    prim = text.split("primary (fork 18)")[1].split("\nafter N usable")[0].splitlines()[1:]
    got = {x.split()[0]: x for x in prim if x.strip()}
    assert I.Cfg("qwen", seed=3, **kw).dir.name not in got
    assert got["qwen_s*_b100_t1_w0.2"] == mean_line("qwen_s*_b100_t1_w0.2", free, better, "0,1,2")
    assert got["qwen_s*_b100_t1_w0.2_g"] == mean_line("qwen_s*_b100_t1_w0.2_g", heldc, better, "0,1,2")
    assert got["smol_s*_b100_t1_w0.2"] == mean_line("smol_s*_b100_t1_w0.2", smol, better[:2], "0,1", "   INCOMPLETE: seed 2 has no run")
    assert got["qwen_s*_b200_t1_w0.2"] == mean_line("qwen_s*_b200_t1_w0.2", [0.90], [0.85], "0",
                                                    "   INCOMPLETE: seed 1 left out; seed 2 has no run")
    pooled = [x for x in text.split("the grammar lever (_g)")[1].splitlines() if "pooled over" in x]
    assert pooled == [f"  {'qwen_s*_b100_t1_w0.2_g':<44} pooled over seeds 0,1,2 ({n} answers): asked {a:.1%}   mask decided {m:.1%}",
                      smol_pooled + "   INCOMPLETE: seed 1,2 has no run"]
