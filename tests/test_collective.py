"""Collective evolution (precog/lm/collective.py, collective_read.py; PLAN.md Part V). Small hand-made cases for every rule, and
the whole pipeline with planted learners (collective_sim.Planted) whose answers are known, so that the reading must land on
values computed here without the module's own code. CPU only."""
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from precog.lm import collective as C
from precog.lm import collective_read as R
from precog.lm import collective_sim as S
from precog.lm import tasks

SMALL = dict(exam=4, test=4, pool=6, n_train=60, gens=4, epochs=1, calib=2)
B = lambda s: np.array([c == "1" for c in s], bool)
M = lambda i, base="qwen", born=0: {"id": i, "base": base, "born": born}


# ---------------------------------------------------------------- who lives, who breeds, who is remembered
def test_worth_is_what_the_group_would_lose():
    oks = [B("111100"), B("110000"), B("000010")]
    assert C.only_me(oks) == [2, 0, 1]
    for j in range(3):
        rest = [o for k, o in enumerate(oks) if k != j]
        assert C.only_me(oks)[j] == np.any(oks, axis=0).sum() - np.any(rest, axis=0).sum()


def test_the_two_survival_rules_part_on_a_weak_specialist():
    """The November case: the weakest member alone solves something, and two strong ones are near copies."""
    pop = [M("a"), M("b"), M("c", "smol")]
    oks = [B("1111110000"), B("1111100000"), B("1000000111")]
    assert C.choose("score", pop, oks)[0] == 2
    for arm in ("niche", "mute"):
        dies, p1, p2 = C.choose(arm, pop, oks)
        assert (dies, p1, p2) == (1, 2, 0)


def test_equal_worth_goes_by_accuracy_then_age():
    oks = [B("1110"), B("1100"), B("1110")]
    assert C.only_me(oks) == [0, 0, 0]
    assert C.choose("niche", [M("a", born=3), M("b", born=1), M("c", born=2)], oks) == (1, 0, 2)
    same = [B("1110")] * 3
    assert C.choose("niche", [M("a", born=3), M("b", born=1), M("c", born=2)], same)[0] == 1


def test_the_archive_recalls_the_dead_member_with_the_most_lost_skills():
    living = [B("110000"), B("011000")]
    dead = [B("111110"), B("000111"), B("000011")]
    assert C.recall([M("x"), M("y"), M("z")], dead, living) == (1, 3)
    # nothing is lost: still one voice (the budget is fixed), the more accurate, then the later
    assert C.recall([M("x"), M("y")], [B("110000"), B("011000")], living) == (1, 0)


# ---------------------------------------------------------------- how a child learns
def test_shows_work():
    assert C.shows_work("First add 3 and 4 to get 7.\nAnswer: 7")
    assert C.shows_work("91 + 44 = 135 is the sum here\n\nTherefore, the answer is 135.")
    for bare in ("135", "Answer: 135", "The reversed string is abc", "", "\nAnswer: 7\n"):
        assert not C.shows_work(bare), bare


def test_a_gap_is_taught_with_worked_solutions_where_there_are_any():
    failed = [{"q": f"q{i}"} for i in range(4)]
    row = lambda i, ok, out: {"q": f"q{i}", "ok": ok, "out": out}
    work = "one two three four five\nAnswer: 1"
    v0 = [row(0, True, "1"), row(1, True, work), row(2, False, work), row(3, True, "1")]
    v1 = [row(0, True, work), row(1, True, "1"), row(2, False, "1"), row(3, False, work)]
    got = C.gap_rows(failed, [v0, v1], random.Random(0))
    assert [(x["q"], x["voice"], x["out"]) for x in got] == [("q0", 1, work), ("q1", 0, work), ("q3", 0, "1")]


@pytest.fixture
def planted(tmp_path):
    p = S.Planted(world="t")
    with p.installed():
        yield p, C.Study(tmp_path / "s", 2, SMALL)


def test_a_lesson_holds_only_checked_solutions_the_parent_failed_or_its_own(planted):
    p, st = planted
    pop, _ = C.founders(st, 0)
    q, s = pop[0], pop[1]
    ex, info = C.lesson(st, 0, 1, s, [{"who": q}, {"who": pop[2]}])
    items = {it["q"]: it for it in st.pool(0, 1)}
    assert len(ex) == info["n"] <= SMALL["n_train"] and len({e[0] for e in ex}) == len(ex)
    gap = own = 0
    for question, out in ex:
        assert tasks.correct(items[question], out)
        if p.solves(s["id"], question):
            own += 1
        else:
            gap += 1
            assert p.solves(q["id"], question) or p.solves(pop[2]["id"], question)
    assert (gap, own) == (info["from_partner_gap"], info["from_own"]) and gap > 0
    # the other voices were asked only what the parent failed
    n_failed = sum(not p.solves(s["id"], x) for x in items)
    asked = [c for c in p.calls if c[0] == "gen" and c[1] in (q["id"], pop[2]["id"])][-2:]
    assert [c[2] for c in asked] == [n_failed, n_failed] == [info["failed"]] * 2


def test_a_solution_the_trainer_would_cut_is_left_out_and_is_no_gap(planted, monkeypatch):
    p, st = planted
    pop, _ = C.founders(st, 0)
    body = pop[0]
    long = {it["q"] for it in st.pool(0, 1) if it["family"] == "add" and p.solves(body["id"], it["q"])}
    assert long
    real = p.generate

    def gen(tag, questions, adapter=None, **kw):
        return [(" w" * 300 + "\n" + o) if q in long and adapter is None and tag == "qwen" else o
                for q, o in zip(questions, real(tag, questions, adapter, **kw))]
    from precog.lm import collective_worker
    monkeypatch.setattr(collective_worker, "generate", gen)
    ex, info = C.lesson(st, 0, 1, body, [{"who": pop[1]}, {"who": pop[3]}])
    assert info["own_too_long"] == len(long)
    assert not long & {e[0] for e in ex}
    # and the same for a teacher's solution: nothing of the long talker's reaches the other body
    ex, info = C.lesson(st, 0, 1, pop[1], [{"who": body}, {"who": body}])
    assert info["from_partner_gap"] > 0 and not any(len(out) > 300 for _, out in ex)
    assert any(q in long and not p.solves("smol-base", q) for q in long)


def test_stored_answers_are_never_used_for_other_questions(planted):
    _, st = planted
    items, m = st.splits(0)["exam"], M("qwen-base")
    st.answers(m, "x", items[:5])
    for other in (dict(items=items[1:6]), dict(items=items[:5], sample={"temperature": 1.0, "seed": 1})):
        with pytest.raises(SystemExit, match="other questions"):
            st.answers(m, "x", **other)


def test_the_single_mind_keeps_its_greedy_answer_and_retries_only_its_failures(tmp_path):
    p = S.Planted(world="t2", retry=0.0, heat=2.0)               # tries that are much worse than the greedy answer
    with p.installed():
        st = C.Study(tmp_path / "s", 1, SMALL)
        items, m = st.splits(0)["test"], M("qwen-base")
        n = len(p.calls)
        got = C.single_mind(st, 0, [m])
        greedy = _ok(p, m, items)
        tries = [c for c in p.calls[n:] if c[0] == "gen" and c[3]][-4:]
        assert [c[2] for c in tries] == [int((~greedy).sum())] * 4
        again = np.zeros(len(items), bool)
        for k in (1, 2, 3, 4):
            again |= np.array([p.solves("qwen-base", it["q"], {"temperature": got["temperature"], "seed": 8_000_000 + k}) for it in items])
        assert (got["ok"] == (greedy | again)).all() and (greedy & ~again).any()


# ---------------------------------------------------------------- the whole study
def _ok(p, m, items):
    return np.array([p.solves(m["id"], it["q"]) for it in items], bool)


def test_the_arms_share_founders_problems_and_budget_and_mute_hears_nobody(planted):
    p, st = planted
    x = C.one_run(st, 0)
    assert [m["base"] for m in x["founders"]] == ["qwen", "smol", "qwen", "smol", "qwen"]
    assert [m["base"] for m in C.founders(st, 1)[0]] == ["qwen", "smol", "qwen", "smol", "smol"]
    assert all(v.startswith("try") for i in x["founder_log"] for v in i["voices"])
    for arm in C.ARMS:
        log = x["arms"][arm]["log"]
        assert [i["pool"] for i in log] == [f"r0-g{g}" for g in range(1, 5)] and len(x["arms"][arm]["final"]) == 5
        pop, dead = [m["id"] for m in x["founders"]], []
        for i in log:
            assert i["members"] == pop and i["died"] in pop
            dead.append(i["died"])
            pop = [m for m in pop if m != i["died"]]
            assert i["body"] in pop
            if arm == "mute":
                assert i["voices"] == ["try1", "try2"]
            else:
                assert i["voices"][0] in pop and i["voices"][0] != i["body"] and i["voices"][1] in dead
            pop.append(i["child"])
        assert pop == [m["id"] for m in x["arms"][arm]["final"]]
    # both tries of the single mind were spent on what its greedy answer failed
    s = x["arms"]["niche"]["single"]
    best = next(m for m in x["arms"]["niche"]["final"] if m["id"] == s["member"])
    assert (s["ok"] >= _ok(p, best, st.splits(0)["test"])).all()


def test_five_clones_are_no_collective(planted):
    """The planted cheat for C: a 'group' that is one mind five times. Its gate number must not be above 0."""
    p, st = planted
    x = C.one_run(st, 0)
    m = x["arms"]["niche"]["final"][0]
    clones = [m] * 5
    x["arms"]["niche"].update(final=clones, test=[st.test(0, m)] * 5, single=C.single_mind(st, 0, clones))
    n = R.run_numbers(x)
    assert n["C"] <= 0 and n["arms"]["niche"]["diversity"] == 0


def test_no_problem_is_shared_between_exam_test_and_training(planted):
    _, st = planted
    old = {it["q"] for items in tasks.eval_sets().values() for it in items}
    for r in (0, 1):
        ex, te = ({it["q"] for it in st.splits(r)[k]} for k in ("exam", "test"))
        assert len(ex) == len(te) == SMALL["exam"] * 30 and not ex & te and not (ex | te) & old
        for g in (-2, -1, 0, 1, 2, 3, 4):
            assert not {it["q"] for it in st.pool(r, g)} & (ex | te | old)


def test_at_full_size_every_cell_has_its_problems():
    st = C.Study(Path("unused"), 6, C.FULL)
    for r in (0, 5):
        for items, n in ((st.splits(r)["exam"], 40), (st.splits(r)["test"], 80), (st.pool(r, 10), 45), (st.pool(r, -2), 45)):
            assert len(items) == n * 30


def test_prep_run_read_lands_on_the_planted_values(planted, capsys):
    p, st = planted
    with pytest.raises(SystemExit, match="prep first"):
        C.run(st)
    C.prep(st)
    pre = json.loads((st.root / "prereg.json").read_text(encoding="utf-8"))
    assert pre["rule"] == json.loads(json.dumps(R.RULE)) and not (st.root / "answers").exists()
    C.run(st)
    assert "0." not in "".join(x for x in capsys.readouterr().out.splitlines() if "score" in x)      # no score before the reading
    n = len(p.calls)
    C.run(C.Study(st.root, 2, SMALL))
    assert len(p.calls) == n                                    # finished work is never repeated
    shutil.rmtree(st.root / "adapters")                         # the reading needs answers only
    out = R.read(st.root)
    assert len(p.calls) == n and not out["missing"]
    X = {k: [] for k in "XEC"}
    for r in (0, 1):
        x, items = C.one_run(C.Study(st.root, 2, SMALL, readonly=True), r), st.splits(r)["test"]
        grp = lambda pop: np.mean([any(p.solves(m["id"], it["q"]) for m in pop) for it in items])
        best = max(x["arms"]["niche"]["final"], key=lambda m: (_ok(p, m, st.splits(r)["exam"]).mean(), m["id"]))
        t = x["arms"]["niche"]["single"]["temperature"]
        tries = [{"temperature": t, "seed": 8_000_000 + 1000 * r + k} for k in (1, 2, 3, 4)]
        solo = np.mean([p.solves(best["id"], it["q"]) or any(p.solves(best["id"], it["q"], s) for s in tries) for it in items])
        ni = grp(x["arms"]["niche"]["final"])
        for k, v in (("X", ni - grp(x["arms"]["mute"]["final"])), ("E", ni - grp(x["founders"])), ("C", ni - solo)):
            X[k].append(v)
    for k in "XEC":
        g = out["gates"][k]
        assert g["per_run"] == pytest.approx(X[k], abs=1e-12)
        half = 12.706 * abs(X[k][0] - X[k][1]) / 2               # two runs: t 12.706 x sd / sqrt 2 = t x |difference| / 2
        assert (g["low"], g["high"]) == pytest.approx((np.mean(X[k]) - half, np.mean(X[k]) + half), abs=1e-9)


def test_the_verdict_needs_exchange_evolution_and_the_group():
    out = lambda x, e, c, r="not shown": {"missing": {}, "gates": {k: {"status": v} for k, v in zip("XECR", (x, e, c, r))}}
    yes = "COLLECTIVE EVOLUTION SHOWN"
    assert R.verdict(out("shown", "shown", "shown")).startswith(yes)
    assert "beats the old one" in R.verdict(out("shown", "shown", "shown", "shown"))
    for bad in (("not shown", "shown", "shown"), ("shown", "reversed", "shown"), ("shown", "shown", "not shown")):
        assert yes not in R.verdict(out(*bad, "shown"))
    assert R.interval([.02, .03, .025])["status"] == "shown" and R.interval([-.02, -.03, -.025])["status"] == "reversed"
    assert R.interval([.02, -.01, .03])["status"] == "not shown" and R.interval([.5])["status"] == "not shown"


def test_an_unfinished_study_has_no_verdict(planted, capsys):
    _, st = planted
    C.prep(st)
    C.one_run(st, 0)
    out = R.read(st.root)
    assert list(out["missing"]) == ["1"] and out["verdict"].startswith("NOT COMPLETE") and "gates" not in capsys.readouterr().out
    assert (st.root / "collective_partial.json").exists() and not (st.root / "collective.json").exists()


def test_a_stopped_run_resumes_to_the_same_study(planted, tmp_path, monkeypatch):
    p, st = planted
    whole = json.dumps(C.one_run(st, 0), default=lambda a: a.tolist())
    again, n = C.Study(tmp_path / "again", 2, SMALL), [0]
    real = p.generate

    def dies(*a, **kw):
        n[0] += 1
        if n[0] == 17:
            raise RuntimeError("power cut")
        return real(*a, **kw)
    from precog.lm import collective_worker
    monkeypatch.setattr(collective_worker, "generate", dies)
    with pytest.raises(RuntimeError, match="power cut"):
        C.one_run(again, 0)
    assert json.dumps(C.one_run(C.Study(again.root, 2, SMALL), 0), default=lambda a: a.tolist()) == whole


def test_changed_answers_code_or_plan_are_refused(planted, monkeypatch):
    _, st = planted
    C.prep(st)
    with pytest.raises(SystemExit, match="another plan"):
        C.prep(C.Study(st.root, 3, SMALL))
    with pytest.raises(SystemExit, match="plan is 2 runs"):
        C.run(C.Study(st.root, 3, SMALL))
    C.run(st)
    f = sorted((st.root / "answers").glob("*r0-test.json"))[0]
    keep = f.read_bytes()
    f.write_bytes(keep.replace(b"none", b"nope", 1))
    with pytest.raises(SystemExit, match="hash ledger"):
        R.read(st.root)
    f.write_bytes(keep)
    real = C.code_hashes
    monkeypatch.setattr(C, "code_hashes", lambda names=C.FROZEN: dict(real(names), **({"tasks": "x"} if "tasks" in names else {})))
    for go in (lambda: C.run(st), lambda: R.read(st.root)):
        with pytest.raises(SystemExit, match="other code"):
            go()


def test_the_worker_passes_batch_size_and_sampling_to_the_model(monkeypatch, tmp_path):
    """The subprocess side with a stand-in for model.LM, and the parent side with that subprocess run in place."""
    import types
    from precog.lm import collective_worker as W
    seen = []

    class LM:
        def __init__(self, tag, adapter=None):
            seen.append((tag, adapter))

        def generate(self, questions, max_new_tokens=300, bs=32, sample=None):
            seen.append((len(questions), max_new_tokens, bs, sample))
            return [q.upper() for q in questions]
    monkeypatch.setitem(sys.modules, "precog.lm.model", types.SimpleNamespace(LM=LM))

    def here(cmd, **kw):
        assert cmd[1:5] == ["-W", "ignore", "-m", "precog.lm.collective_worker"]
        W._main(cmd[5])
        return types.SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(W.subprocess, "run", here)
    s = {"temperature": 0.8, "top_p": 1.0, "top_k": 0, "seed": 3}
    assert W.generate("qwen", ["a", "b"], tmp_path / "ad", sample=s, bs=96) == ["A", "B"]
    assert W.generate("smol", ["c"]) == ["C"]
    assert seen == [("qwen", str(tmp_path / "ad")), (2, 300, 96, s), ("smol", None), (1, 300, 32, None)]
    monkeypatch.setattr(W.subprocess, "run", lambda *a, **k: types.SimpleNamespace(returncode=-9, stderr="gone"))
    with pytest.raises(RuntimeError, match="exit code -9"):
        W.generate("smol", ["c"])


def test_bench_writes_only_its_own_file(planted):
    p, st = planted
    C.bench(st)
    assert [f.name for f in st.root.iterdir()] == ["bench.json"]
    d = json.loads((st.root / "bench.json").read_text(encoding="utf-8"))
    assert d["qwen verdicts that differ"] == 0 and d["hours per run at this speed"] > 0.5


def test_bench_stops_when_the_larger_batch_breaks_the_answers(planted, monkeypatch):
    from precog.lm import collective_worker
    p, st = planted
    monkeypatch.setattr(collective_worker, "generate", lambda tag, qs, *a, bs=32, **k: p.generate(tag, qs) if bs == 32 else ["?"] * len(qs))
    with pytest.raises(SystemExit, match="more than a tenth"):
        C.bench(st)


def test_the_orchestrator_never_imports_torch():
    code = "import sys, precog.lm.collective, precog.lm.collective_read; assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1]).returncode == 0
