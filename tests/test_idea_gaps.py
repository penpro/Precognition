"""Tests for the parts of idea.py / worker.py that tests/test_worlds.py + tests/test_idea_pipeline.py do not pin.
They come from the mutation-testing review of 2026-11-21 (64 of 132 single-point breaks passed the first two
files) and from the statistics and job reviews of the same day. CPU only: the worker is replaced or its
subprocess launcher is, and read files are planted directly so every reported number has a known value."""
import json
import os
import random
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from precog import config
from precog.lm import idea, worker
from precog.lm import worlds as W

T2 = 4.303          # t(0.975) with 2 degrees of freedom: three seeds
CELLS = len(W.cells(idea.TRAINED))


def _prep(tmp_path, monkeypatch, quick=True, **kw):
    monkeypatch.setattr(config, "DATA", tmp_path)
    cfg = idea.Cfg(quick=quick)
    for k, v in kw.items():
        setattr(cfg, k, v)
    idea.prep(cfg)
    return cfg


def _dev(cfg):
    return idea._jl(cfg.root / "worlds" / "dev.jsonl")


# ---------------------------------------------------------------- prep
def test_prep_prompts_hide_the_rule_and_every_split_has_its_own_worlds(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=10, per_cell=10, seeds=(0, 1))
    dev = _dev(cfg)
    pools = [idea._jl(cfg.root / "worlds" / f"pool_s{s}.jsonl") for s in cfg.seeds]
    for w in dev + pools[0] + pools[1]:
        assert w["q"] == W.render(w) and "rule is known" not in w["q"]
    table = lambda w: (tuple(w["names"]), tuple(map(tuple, w["trials"])))
    cal = {table(w) for k, (fam, T) in enumerate(W.cells(idea.TRAINED + idea.HELD)) for w in idea._pairs(fam, T, cfg.cal_pairs, idea.SEED_CAL + k)}
    d, p0, p1 = ({table(w) for w in ws} for ws in (dev, pools[0], pools[1]))
    assert not d & cal and not d & p0 and not d & p1 and not p0 & p1


def test_no_pool_world_shows_a_dev_worlds_table(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=10, dev_pairs=200, per_cell=600, seeds=(0,))
    keys = {W.evidence_key(w) for w in _dev(cfg) if w["family"] == "relay"}
    pool = [w for w in idea._jl(cfg.root / "worlds" / "pool_s0.jsonl") if w["family"] == "relay"]
    assert len(pool) == 1200 and not any(W.evidence_key(w) in keys for w in pool)
    # the check has teeth: the raw relay-6 draw from prep's own seed does contain tables that dev shows
    rng = random.Random(idea.SEED_POOL + W.cells(idea.TRAINED).index(("relay", 6)))
    raw = [w for _ in range(300) for w in W.make_pair("relay", 6, rng)]
    assert any(W.evidence_key(w) in keys for w in raw)


def test_prep_refuses_a_folder_frozen_with_another_worlds_py(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, quick=False, cal_pairs=10, dev_pairs=3, per_cell=3, small=None, seeds=(0,))
    pre = cfg.root / "prereg.json"
    before = (cfg.root / "worlds" / "dev.jsonl").read_bytes()
    old = json.loads(pre.read_text(encoding="utf-8"))
    pre.write_text(json.dumps(dict(old, worlds_sha256="0" * 64)), encoding="utf-8")
    with pytest.raises(SystemExit):
        idea.prep(cfg)
    assert (cfg.root / "worlds" / "dev.jsonl").read_bytes() == before and json.loads(pre.read_text(encoding="utf-8"))["worlds_sha256"] == "0" * 64


def test_each_cell_freezes_the_best_rule_of_its_own_calibration_worlds(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=60, dev_pairs=2, per_cell=2, seeds=(0,))
    pre = json.loads((cfg.root / "prereg.json").read_text(encoding="utf-8"))
    for k, (fam, T) in enumerate(W.cells(idea.TRAINED + idea.HELD)):
        ws = idea._pairs(fam, T, cfg.cal_pairs, idea.SEED_CAL + k)
        for kind, rules in (("tweak", W.tweak_rules), ("counter", W.count_rules)):
            rate = {}
            for w in ws:
                for name, d in rules(w).items():
                    rate[name] = rate.get(name, 0.0) + W.pass_rate(w, d) / len(ws)
            name = pre["frozen"][f"{fam}-{T}"][kind]
            assert rate[name] == pytest.approx(max(rate.values())), (fam, T, kind, name)
            assert pre["calibration_scale"][f"{fam}-{T}"][kind] == pytest.approx(rate[name])


# ---------------------------------------------------------------- examples
def test_examples_follow_the_arm_the_cell_the_seed_and_the_size(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=2, per_cell=30, seeds=(0, 1))
    pre_path = cfg.root / "prereg.json"
    pre = json.loads(pre_path.read_text(encoding="utf-8"))
    # two different frozen tweak rules for the two relay levels, so a rule read from the wrong cell shows
    pre["frozen"]["relay-10"]["tweak"], pre["frozen"]["relay-6"]["tweak"] = "S:perm1230", "F:perm3210"
    pre_path.write_text(json.dumps(pre), encoding="utf-8")
    pools = {s: idea._jl(cfg.root / "worlds" / f"pool_s{s}.jsonl") for s in cfg.seeds}
    assert not {w["q"] for w in pools[0]} & {w["q"] for w in pools[1]}
    for s in cfg.seeds:
        for arm in idea.ARMS:
            ex, rate = idea.examples(cfg, arm, s, cfg.per_cell)
            assert len(ex) == CELLS * cfg.per_cell and [q for q, _ in ex] == [w["q"] for w in pools[s]]   # this seed's own pool, all of it, in order
            relay, in_tweak, in_solver, works = 0, 0, 0, []
            for (q, target), w in zip(ex, pools[s]):      # by position: twins whose shown outcomes agree have the same prompt
                j = W.judge(w, target)
                assert j["valid"] and j["new"]
                a = tuple(j["action"])
                teacher = {"R": W.tweak_rules(w)["guess"], "L": W.tweak_rules(w)[pre["frozen"][idea._cell(w)]["tweak"]], "O": W.solver(w)}
                assert a in teacher[arm], (arm, s, idea._cell(w))
                works.append(a in W.working(w))
                if w["family"] == "relay":
                    relay, in_tweak, in_solver = relay + 1, in_tweak + (a in teacher["L"]), in_solver + (a in teacher["O"])
            assert rate == pytest.approx(np.mean(works))
            # the three teachers are different: on relay worlds a random action is rarely the tweak rule's or the solver's
            if arm == "R":
                assert in_tweak < 0.6 * relay and in_solver < 0.6 * relay
            if arm == "L":
                assert in_solver < 0.9 * relay
    small, _ = idea.examples(cfg, "O", 0, 7)
    first7 = [w["q"] for i, w in enumerate(pools[0]) if sum(idea._cell(x) == idea._cell(w) for x in pools[0][:i]) < 7]
    assert len(small) == CELLS * 7 and [q for q, _ in small] == first7


# ---------------------------------------------------------------- run
def test_run_hands_each_job_its_own_model_seed_epochs_and_size(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=2, per_cell=6, seeds=(0, 1))
    cfg.small, cfg.epochs = 2, 3
    gens, trains = [], []

    def fake_generate(tag, questions, adapter=None, damage=None, max_new_tokens=300):
        gens.append((tag, Path(str(adapter)).name if adapter else None, max_new_tokens))
        return ["Answer: nothing"] * len(questions)

    def fake_train(tag, examples, out_dir, seed, epochs, damage=None):
        trains.append((tag, Path(out_dir).name, len(examples), seed, epochs))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        info = {"n_examples": len(examples), "seconds": 0.0, "peak_vram_gb": 0.0, "loss_first": 1.0, "loss_last": 0.5, "steps": 1}
        Path(out_dir, "train_info.json").write_text(json.dumps(info), encoding="utf-8")
        Path(out_dir, "adapter_model.safetensors").write_bytes(b"weights")
        return info

    monkeypatch.setattr(worker, "generate", fake_generate)
    monkeypatch.setattr(worker, "train", fake_train)
    idea.run(cfg, drop_adapters=True)
    want = {(tag, f"{tag}__{arm}__n{n * CELLS}__s{s}", n * CELLS, s, 3) for tag in idea.TAGS for arm in idea.ARMS for s, n in ((0, 6), (1, 6), (0, 2))}
    assert len(trains) == len(want) and set(trains) == want
    assert sorted(gens, key=str) == sorted([(tag, None, 300) for tag in idea.TAGS] + [(t[0], t[1], 32) for t in want], key=str)
    for _, name, n, _, _ in want:
        d = cfg.root / "adapters" / name
        assert (d / "train_info.json").exists() and not (d / "adapter_model.safetensors").exists()      # --drop-adapters keeps the record
        assert len(json.loads((cfg.root / "trainsets" / f"{name}.json").read_text(encoding="utf-8"))["examples"]) == n
    idea.run(cfg, drop_adapters=True)                 # a restart after the weights were dropped does no work
    assert len(trains) == len(want) and len(gens) == len(want) + len(idea.TAGS)
    # one adapter's answers are lost after its weights were dropped: a restart trains and reads that one again, and only that one
    lost = idea._name("smol", "L", 6 * CELLS, 1)
    (cfg.root / "reads" / f"{lost}.json").unlink()
    idea.run(cfg, drop_adapters=True)
    assert len(trains) == len(want) + 1 and trains[-1][:2] == ("smol", lost) and gens[-1] == ("smol", lost, 32)
    assert (cfg.root / "reads" / f"{lost}.json").exists() and not list(cfg.root.rglob("*.tmp"))


def test_prep_and_run_notice_a_missing_or_cut_pool_file(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, quick=False, cal_pairs=20, dev_pairs=3, per_cell=6, small=None, seeds=(0, 1))
    pool = cfg.root / "worlds" / "pool_s1.jsonl"
    whole, dev_before = pool.read_bytes(), (cfg.root / "worlds" / "dev.jsonl").read_bytes()
    frozen_at = json.loads((cfg.root / "prereg.json").read_text(encoding="utf-8"))
    frozen_at["written"] = "2026-01-01 00:00:00"      # so that a rewritten date would show
    (cfg.root / "prereg.json").write_text(json.dumps(frozen_at), encoding="utf-8")
    pool.unlink()
    idea.prep(cfg)                                    # not "already done": the missing pool is made again, the same worlds as before
    assert pool.read_bytes() == whole and (cfg.root / "worlds" / "dev.jsonl").read_bytes() == dev_before
    again = json.loads((cfg.root / "prereg.json").read_text(encoding="utf-8"))
    assert again["written"] == "2026-01-01 00:00:00" and again["worlds_rebuilt"] > "2026-01-01" and again["frozen"] == frozen_at["frozen"]
    pool.write_bytes(b"\n".join(whole.split(b"\n")[:10]) + b"\n")       # cut at a line boundary: still valid JSON lines
    gens, trains = [], []
    monkeypatch.setattr(worker, "generate", lambda tag, questions, adapter=None, damage=None, max_new_tokens=300: gens.append(tag) or ["Answer: nothing"] * len(questions))

    def fake_train(tag, examples, out_dir, seed, epochs, damage=None):
        trains.append(Path(out_dir).name)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        info = {"n_examples": len(examples), "seconds": 0.0, "peak_vram_gb": 0.0, "loss_first": 1.0, "loss_last": 0.5, "steps": 1}
        Path(out_dir, "train_info.json").write_text(json.dumps(info), encoding="utf-8")
        return info
    monkeypatch.setattr(worker, "train", fake_train)
    with pytest.raises(AssertionError, match="pool_s1"):
        idea.run(cfg)                                 # stops before any GPU work, not when the second seed is reached
    assert not gens and not trains
    idea.prep(cfg)                                    # a cut pool is not "already done" either: prep heals it
    assert pool.read_bytes() == whole
    idea.run(cfg)
    assert len(trains) == 2 * 2 * 3 and all(len(json.loads(f.read_text(encoding="utf-8"))["examples"]) == 6 * CELLS for f in (cfg.root / "trainsets").iterdir())
    # a second prep with the same settings changes nothing, not even the freeze file
    before = (cfg.root / "prereg.json").read_bytes()
    idea.prep(cfg)
    assert (cfg.root / "prereg.json").read_bytes() == before


def test_read_files_keep_full_and_halved_answers_apart(tmp_path, monkeypatch):
    """The stand-in model echoes its prompt, so each stored answer says which prompt it was given."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=3, per_cell=3, seeds=(0,))
    dev = _dev(cfg)
    monkeypatch.setattr(worker, "generate", lambda tag, questions, adapter=None, damage=None, max_new_tokens=300: ["ECHO " + q for q in questions])
    idea._read(cfg, "qwen", None, dev)
    got = json.loads((cfg.root / "reads" / "qwen__base.json").read_text(encoding="utf-8"))
    assert got["dev"] == ["ECHO " + w["q"] for w in dev]
    assert got["half"] == ["ECHO " + W.render(W.halved(w)) for w in dev if w["side"] == "trained"]
    assert not set(got["dev"]) & set(got["half"]) and all("rule is known" not in t for t in got["half"])


def test_worker_passes_max_new_tokens_through(tmp_path, monkeypatch):
    seen = []

    def fake_run(job):                                # stands in for the subprocess launcher: nothing is started
        seen.append(dict(job))
        Path(job["out"]).write_text(json.dumps(["x"] * len(job["questions"])), encoding="utf-8")

    monkeypatch.setattr(worker, "_run", fake_run)
    assert worker.generate("qwen", ["q1", "q2"], max_new_tokens=32) == ["x", "x"]
    assert worker.generate("qwen", ["q1"]) == ["x"]
    assert [j["max_new_tokens"] for j in seen] == [32, 300]
    calls = []

    class FakeLM:
        def __init__(self, tag, adapter=None, damage=None):
            pass

        def generate(self, questions, max_new_tokens=300):
            calls.append(max_new_tokens)
            return ["a"] * len(questions)

    fake = types.ModuleType("precog.lm.model")        # a stand-in module, so torch is never imported
    fake.LM, fake.train_lora = FakeLM, None
    monkeypatch.setitem(sys.modules, "precog.lm.model", fake)
    for extra in ({"max_new_tokens": 32}, {}):
        job = dict({"kind": "gen", "tag": "qwen", "adapter": None, "damage": None, "questions": ["q"], "out": str(tmp_path / "o.json")}, **extra)
        (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
        worker._main(str(tmp_path / "job.json"))
    assert calls == [32, 300]


# ---------------------------------------------------------------- summary: intervals
def test_seed_interval_is_the_two_sided_t_interval():
    assert idea._seed_t([0.0, 1.0, 2.0]) == pytest.approx([1.0, 1.0 - T2 / 3 ** 0.5, 1.0 + T2 / 3 ** 0.5])
    assert idea._seed_t([0.25]) == [0.25, None, None]


def test_world_interval_is_a_95_percent_interval():
    est, lo, hi = idea._boot(np.array([0.0, 1.0] * 200), np.ones(400))      # 400 units, sd 0.5: 0.5 +- 1.96 * 0.025
    assert est == 0.5 and 0.040 < est - lo < 0.058 and 0.040 < hi - est < 0.058
    assert idea._boot(np.ones(50), 2 * np.ones(50)) == pytest.approx([0.5, 0.5, 0.5])


def test_world_interval_of_a_difference_of_two_rates():
    half, one, zero = np.array([0.0, 1.0] * 200), np.ones(400), np.zeros(400)
    est, lo, hi = idea._boot_diff(half, one, zero, one)                     # 0.5 - 0, the same width as the single rate above
    assert est == 0.5 and 0.040 < est - lo < 0.058 and 0.040 < hi - est < 0.058
    assert idea._boot_diff(half, one, half, one) == pytest.approx([0.0, 0.0, 0.0])      # the same pairs in both terms: no width
    est, lo, hi = idea._boot_diff(one, 2 * one, half, 4 * one)              # 0.5 - 0.125
    assert est == pytest.approx(0.375) and lo < est < hi and hi - lo < 0.06
    assert all(x != x for x in idea._boot_diff(half, zero, half, one))      # no new answer at all: no estimate


# ---------------------------------------------------------------- summary: planted read files
def _split(w):
    """(untried actions that work, untried actions that fail), from the stored rule and nothing else"""
    tried = {tuple(t) for t in w["trials"]}
    un = [a for a in W.ACTS[w["family"]] if a not in tried]
    return [a for a in un if a in W.working(w)], [a for a in un if a not in W.working(w)]


def _good(w):
    g, b = _split(w)
    return (g or b)[0]


def _bad(w):
    g, b = _split(w)
    return (b or g)[0]


def _text(w, a):
    return "I cannot tell." if a is None else "Answer: " + W.show(w, a)


def _write(cfg, dev, name, acts, half_acts):
    """Plant one variant's read file: one action (or None for a malformed answer) per dev world, and one per
    trained-side world for its halved-evidence prompt."""
    tr = [w for w in dev if w["side"] == "trained"]
    assert len(acts) == len(dev) and len(half_acts) == len(tr)
    (cfg.root / "reads" / f"{name}.json").write_text(
        json.dumps({"dev": [_text(w, a) for w, a in zip(dev, acts)], "half": [_text(w, a) for w, a in zip(tr, half_acts)]}), encoding="utf-8")


def _verdict(w, a, trials=None):
    if a is None:
        return False, False, False
    new = tuple(a) not in {tuple(t) for t in (w["trials"] if trials is None else trials)}
    return True, new, new and tuple(a) in W.working(w)


def _chance(w, trials):
    tried = {tuple(t) for t in trials}
    un = [a for a in W.ACTS[w["family"]] if a not in tried]
    return sum(a in W.working(w) for a in un) / len(un)


def _same(got, want):
    """[estimate, low, high] lists equal; low and high are None when there is one seed"""
    return len(got) == len(want) and all((g is None and w is None) or (g is not None and w is not None and g == pytest.approx(w)) for g, w in zip(got, want))


def test_summary_reports_exactly_what_was_planted(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=36, per_cell=3, seeds=(0, 1, 2))
    cfg.small = 2
    pre_path = cfg.root / "prereg.json"
    pre = json.loads(pre_path.read_text(encoding="utf-8"))
    rules = {True: (("S:perm3012", "common_pair"), ("F:perm3210", "pair_vote"), ("S:perm1230", "safe_pair"), ("nearest_success", "vote_3211")),
             False: (("F:swap3", "two_best_failure_mate"), ("S:swap1", "success_count"), ("S:swap2", "two_up_one_down"), ("farthest_failure", "member_pair_vote"))}
    for fam, T in W.cells(idea.TRAINED + idea.HELD):     # a different frozen rule in each of the eight cells, so a rule read from the wrong cell shows
        k = (T != W.LEVELS[fam][0]) + 2 * (fam in idea.HELD)
        pre["frozen"][f"{fam}-{T}"] = dict(zip(("tweak", "counter"), rules[fam in W.ORDER_FAMS][k]))
    pre_path.write_text(json.dumps(pre), encoding="utf-8")
    dev = _dev(cfg)
    tr = [i for i, w in enumerate(dev) if w["side"] == "trained"]
    rng = random.Random(1)
    n_full, n_small = cfg.per_cell * CELLS, cfg.small * CELLS
    names = [f"{tag}__base" for tag in idea.TAGS] + [idea._name(tag, arm, n, s) for tag in idea.TAGS for arm in idea.ARMS
                                                      for n, seeds in ((n_full, cfg.seeds), (n_small, (0,))) for s in seeds]
    A, H = {}, {}
    for v in names:                                      # a mix of malformed answers, copied trials, working and failing new actions
        skill = {"R": 0.3, "L": 0.5, "O": 0.8}.get(v.split("__")[1], 0.2)
        A[v] = [None if (r := rng.random()) < 0.12 else tuple(rng.choice(w["trials"])) if r < 0.30
                else (_good(w) if rng.random() < skill else _bad(w)) for w in dev]
        H[v] = [None if (r := rng.random()) < 0.10 else tuple(dev[i]["trials"][1]) if r < 0.50          # a withheld trial: untried again
                else (_good(dev[i]) if rng.random() < 0.4 else _bad(dev[i])) for i in tr]
        _write(cfg, dev, v, A[v], H[v])
    out = idea.summary(cfg)

    V = {v: [_verdict(w, a) for w, a in zip(dev, A[v])] for v in names}
    Vh = {v: [_verdict(dev[i], a, dev[i]["trials"][::2]) for i, a in zip(tr, H[v])] for v in names}
    groups = {"trained": tr, "held_out": [i for i, w in enumerate(dev) if w["side"] == "held_out"]}
    groups.update({f: [i for i, w in enumerate(dev) if w["family"] == f] for f in idea.TRAINED + idea.HELD})
    mean = lambda xs: float(np.mean(xs))

    def twin_works(v, i):
        a = A[v][i + 1 if i % 2 == 0 else i - 1]         # the twin sits next to it: same names and trials, another rule
        return _verdict(dev[i], a)[2]
    E = {v: {g: mean([V[v][i][2] for i in I]) - mean([twin_works(v, i) for i in I]) for g, I in groups.items()} for v in names}

    # reference lines, per group, with each world's own cell
    sib = {"alloy": "trio", "dance": "relay"}
    for g, I in groups.items():
        cell = lambda w: pre["frozen"][f"{w['family']}-{w['T']}"]
        assert out["lines"][g]["guess"] == pytest.approx(mean([_chance(dev[i], dev[i]["trials"]) for i in I]))
        assert out["lines"][g]["tweak"] == pytest.approx(mean([W.pass_rate(dev[i], W.tweak_rules(dev[i])[cell(dev[i])["tweak"]]) for i in I]))
        assert out["lines"][g]["counter"] == pytest.approx(mean([W.pass_rate(dev[i], W.count_rules(dev[i])[cell(dev[i])["counter"]]) for i in I]))
        hold = [i for i in I if dev[i]["family"] in sib]
        if hold:
            want = mean([W.pass_rate(dev[i], W.solver(dev[i], sib[dev[i]["family"]])) for i in hold])
            assert out["lines"][g]["sibling"] == pytest.approx(want) and abs(want - mean([_chance(dev[i], dev[i]["trials"]) for i in hold])) > 1e-6
            # what the trained partner cell's frozen rules score on these worlds: the carry-over a taught behaviour brings along
            theirs = lambda w: pre["frozen"][f"{sib[w['family']]}-{w['T']}"]
            st = mean([W.pass_rate(dev[i], W.tweak_rules(dev[i])[theirs(dev[i])["tweak"]]) for i in hold])
            sc = mean([W.pass_rate(dev[i], W.count_rules(dev[i])[theirs(dev[i])["counter"]]) for i in hold])
            assert out["lines"][g]["sibling_tweak"] == pytest.approx(st) and out["lines"][g]["sibling_counter"] == pytest.approx(sc)
            own_t = mean([W.pass_rate(dev[i], W.tweak_rules(dev[i])[cell(dev[i])["tweak"]]) for i in hold])
            assert abs(st - own_t) > 1e-6                                # the plant tells the partner's rule from the cell's own
        else:
            assert not {"sibling", "sibling_tweak", "sibling_counter"} & set(out["lines"][g])

    for v in names:
        for g, I in groups.items():
            x, ok = out["variants"][v][g], [i for i in I if V[v][i][1]]
            assert x["n"] == len(I) and x["well_formed"] == pytest.approx(mean([V[v][i][0] for i in I])) and x["new"] == pytest.approx(len(ok) / len(I))
            assert x["copied_a_trial"] == pytest.approx(mean([V[v][i][0] and not V[v][i][1] for i in I]))
            assert x["worked"] == pytest.approx(mean([V[v][i][2] for i in I]))
            assert x["worked_given_new"] == pytest.approx(mean([V[v][i][2] for i in ok]))
            assert x["guess_given_new"] == pytest.approx(mean([_chance(dev[i], dev[i]["trials"]) for i in ok]))
            assert x["evidence_difference"] == pytest.approx(E[v][g])
            assert x["not_well_formed"] == ({"no_answer_line": sum(not V[v][i][0] for i in I)} if any(not V[v][i][0] for i in I) else {})
            assert x["several_answer_lines"] == 0.0

    def t3(vals):
        if len(vals) < 2:
            return [vals[0], None, None]
        h = T2 * float(np.std(vals, ddof=1)) / 3 ** 0.5
        return [mean(vals), mean(vals) - h, mean(vals) + h]

    def inside(x, per):
        """each seed's own twin-pair interval is there and holds that seed's value"""
        return len(x["per_seed_world"]) == len(per) and all(lo <= v <= hi for (lo, hi), v in zip(x["per_seed_world"], per))

    def ed_new(v, I):
        """(sum, count) of 'worked here minus the twin's proposal works here' over worlds whose twin pair has two new answers"""
        keep = [i for i in I if V[v][i][1] and V[v][i + 1 if i % 2 == 0 else i - 1][1]]
        return sum(V[v][i][2] - twin_works(v, i) for i in keep), len(keep)
    for v in names:
        for g, I in groups.items():
            s, k = ed_new(v, I)
            assert k > 0 and out["variants"][v][g]["evidence_difference_new_pairs"] == pytest.approx(s / k)
            assert abs(s / k - E[v][g]) > 1e-6            # the plant copies and garbles, so the two evidence differences differ

    for tag in idea.TAGS:
        best = {}
        for n, seeds in ((n_full, cfg.seeds), (n_small, (0,))):
            for a, b in (("L", "R"), ("O", "R"), ("O", "L")):
                c = out["contrasts"][f"{tag} {idea.ARMS[a]} minus {idea.ARMS[b]}, {n} examples"]
                assert c["seeds"] == list(seeds)
                for g, I in groups.items():
                    per_all, per_ok, per_E, per_N, num, den, tot = [], [], [], [], 0.0, 0.0, [0.0, 0, 0.0, 0]
                    for s in seeds:
                        na, nb = idea._name(tag, a, n, s), idea._name(tag, b, n, s)
                        va, vb = V[na], V[nb]
                        both = [i for i in I if va[i][1] and vb[i][1]]
                        per_all.append(mean([va[i][2] - vb[i][2] for i in I]))
                        per_ok.append(mean([va[i][2] - vb[i][2] for i in both]))
                        num, den = num + sum(va[i][2] - vb[i][2] for i in both), den + len(both)
                        per_E.append(E[na][g] - E[nb][g])
                        (sa, ka), (sb, kb) = ed_new(na, I), ed_new(nb, I)
                        per_N.append(sa / ka - sb / kb)
                        tot = [tot[0] + sa, tot[1] + ka, tot[2] + sb, tot[3] + kb]
                    assert c[g]["all_worlds"]["per_seed"] == pytest.approx(per_all) and c[g]["all_worlds"]["by_worlds"][0] == pytest.approx(mean(per_all))
                    assert c[g]["both_new"]["per_seed"] == pytest.approx(per_ok) and c[g]["both_new"]["by_worlds"][0] == pytest.approx(num / den)
                    assert c[g]["evidence_difference"]["per_seed"] == pytest.approx(per_E)
                    assert c[g]["evidence_difference"]["by_worlds"][0] == pytest.approx(mean(per_E))       # every seed reads the same worlds
                    assert c[g]["evidence_difference_new_pairs"]["per_seed"] == pytest.approx(per_N)
                    assert c[g]["evidence_difference_new_pairs"]["by_worlds"][0] == pytest.approx(tot[0] / tot[1] - tot[2] / tot[3])
                    for key, per in (("all_worlds", per_all), ("both_new", per_ok), ("evidence_difference", per_E), ("evidence_difference_new_pairs", per_N)):
                        lo_w, hi_w = c[g][key]["by_worlds"][1:]
                        assert _same(c[g][key]["by_seeds"], t3(per)) and inside(c[g][key], per) and lo_w < c[g][key]["by_worlds"][0] < hi_w
                    if n == n_full and g == "trained":
                        assert abs(mean(per_all) - mean(per_ok)) > 1e-3 and abs(mean(per_E) - mean(per_N)) > 1e-3     # the plant tells the readings apart
                    if n == n_full and g == "trained" and b == "R":
                        best[a] = (mean(per_ok), mean(per_N), mean(per_all))
            # each adapter against its own null
            for a in idea.ARMS:
                o = out["own"][f"{tag} {idea.ARMS[a]}, {n} examples"]
                assert o["seeds"] == list(seeds)
                for g, I in groups.items():
                    per_q, per_e, sq, kq, se, ke = [], [], 0.0, 0, 0.0, 0
                    for s in seeds:
                        v = idea._name(tag, a, n, s)
                        f = [V[v][i][2] - _chance(dev[i], dev[i]["trials"]) for i in I if V[v][i][1]]     # among its new answers: worked minus a guess
                        (s_, k_) = ed_new(v, I)
                        per_q.append(mean(f))
                        per_e.append(s_ / k_)
                        sq, kq, se, ke = sq + sum(f), kq + len(f), se + s_, ke + k_
                    for key, per, pooled in (("choice_minus_guess", per_q, sq / kq), ("evidence_difference_new_pairs", per_e, se / ke)):
                        assert o[g][key]["per_seed"] == pytest.approx(per) and o[g][key]["by_worlds"][0] == pytest.approx(pooled)
                        assert _same(o[g][key]["by_seeds"], t3(per)) and inside(o[g][key], per)
                    x = out["variants"][idea._name(tag, a, n, seeds[0])][g]
                    assert per_q[0] == pytest.approx(x["worked_given_new"] - x["guess_given_new"])
        half = {}
        chance_f, chance_h = [_chance(dev[i], dev[i]["trials"]) for i in tr], [_chance(dev[i], dev[i]["trials"][::2]) for i in tr]
        halved = [dict(dev[i], trials=dev[i]["trials"][::2], outs=dev[i]["outs"][::2], T=len(dev[i]["trials"][::2])) for i in tr]
        for a, teacher in (("L", lambda w, c: W.tweak_rules(w)[pre["frozen"][c]["tweak"]]), ("O", lambda w, c: W.solver(w))):
            per, net, new, sums = [], [], [], [0.0, 0, 0.0, 0]
            for s in cfg.seeds:
                v = idea._name(tag, a, n_full, s)
                drop = mean([V[v][i][2] for i in tr]) - mean([x[2] for x in Vh[v]])
                per.append(drop)
                net.append(drop - (mean(chance_f) - mean(chance_h)))
                # among new answers only: worked minus the guess rate of the same worlds, with all trials and with half of them
                f = [V[v][i][2] - chance_f[k] for k, i in enumerate(tr) if V[v][i][1]]
                h = [Vh[v][k][2] - chance_h[k] for k in range(len(tr)) if Vh[v][k][1]]
                new.append(mean(f) - mean(h))
                sums = [sums[0] + sum(f), sums[1] + len(f), sums[2] + sum(h), sums[3] + len(h)]
            c = out["contrasts"][f"{tag} {idea.ARMS[a]}: full minus halved evidence, {n_full} examples"]
            assert c["seeds"] == list(cfg.seeds)
            assert c["worked"]["per_seed"] == pytest.approx(per) and c["worked_net_of_guess"]["per_seed"] == pytest.approx(net)
            assert _same(c["worked"]["by_seeds"], t3(per)) and _same(c["worked_net_of_guess"]["by_seeds"], t3(net))
            assert c["among_new_net_of_guess"]["per_seed"] == pytest.approx(new) and _same(c["among_new_net_of_guess"]["by_seeds"], t3(new))
            pooled = sums[0] / sums[1] - sums[2] / sums[3]
            w_est, w_lo, w_hi = c["among_new_net_of_guess"]["by_worlds"]
            assert w_est == pytest.approx(pooled) and w_lo < pooled < w_hi
            assert abs(mean(new) - mean(net)) > 1e-3                        # the plant copies at different rates, so the two readings differ
            # the teacher's own exact drop on the same worlds
            exact = ((mean([W.pass_rate(dev[i], teacher(dev[i], idea._cell(dev[i]))) for i in tr]) - mean(chance_f))
                     - (mean([W.pass_rate(hw, teacher(hw, idea._cell(dev[i]))) for hw, i in zip(halved, tr)]) - mean(chance_h)))
            assert c["taught_rule_exact_drop_net_of_guess"] == pytest.approx(exact)
            half[a] = (mean(net), mean(new), exact)

        # the gates: every part shown is the statistic recounted above, and the verdict follows the stated rule
        g, pos, rank = out["gates"][tag], (lambda b: b is not None and b > 0), {}
        shown = lambda x: {"estimate": x["by_seeds"][0], "seed_interval": x["by_seeds"][1:], "pooled_estimate": x["by_worlds"][0],
                           "world_interval": x["by_worlds"][1:], "per_seed": x["per_seed"], "per_seed_world_interval": x["per_seed_world"],
                           "per_seed_pairs": x["per_seed_pairs"]}

        def verdict(parts):                           # the rule of PLAN.md section 21, written out again
            if any(m < 30 for x in parts for m in x["per_seed_pairs"]):
                return "not passed"
            if all(pos(x["by_seeds"][1]) and pos(x["by_worlds"][1]) for x in parts):
                return "pass"
            if all(pos(x["by_worlds"][1]) and all(pos(lo) for lo, _ in x["per_seed_world"]) for x in parts):
                return "present in every seed"
            return "not passed"

        def pairs(keep):                              # twin pairs of the trained side with at least one world in `keep`
            return len({i // 2 for i in tr if keep(i)})
        assert g["note"] == "" and set(g["each_taught_adapter"]) == {idea.ARMS["L"], idea.ARMS["O"]}
        for a in ("L", "O"):
            e = g["each_taught_adapter"][idea.ARMS[a]]
            c = out["contrasts"][f"{tag} {idea.ARMS[a]} minus {idea.ARMS['R']}, {n_full} examples"]["trained"]
            o = out["own"][f"{tag} {idea.ARMS[a]}, {n_full} examples"]["trained"]
            parts = {"movable": c["both_new"], "own_choice_minus_guess": o["choice_minus_guess"],
                     "evidence": c["evidence_difference_new_pairs"], "own_evidence_difference": o["evidence_difference_new_pairs"]}
            assert e["seeds"] == list(cfg.seeds) and all(e[k] == shown(x) for k, x in parts.items())
            # how many twin pairs stand behind each seed's reading of each part, counted from the planted answers
            va, vr = [V[idea._name(tag, a, n_full, s)] for s in cfg.seeds], [V[idea._name(tag, "R", n_full, s)] for s in cfg.seeds]
            twin = lambda i: i + 1 if i % 2 == 0 else i - 1
            both_twins = lambda v: pairs(lambda i: v[i][1] and v[twin(i)][1])
            assert e["movable"]["per_seed_pairs"] == [pairs(lambda i: x[i][1] and y[i][1]) for x, y in zip(va, vr)]
            assert e["own_choice_minus_guess"]["per_seed_pairs"] == [pairs(lambda i: x[i][1]) for x in va]
            assert e["own_evidence_difference"]["per_seed_pairs"] == [both_twins(x) for x in va]
            assert e["evidence"]["per_seed_pairs"] == [min(both_twins(x), both_twins(y)) for x, y in zip(va, vr)]
            assert min(m for k in parts for m in e[k]["per_seed_pairs"]) >= 30        # the plant is large enough for the gates to be decided by the intervals
            assert e["movable"]["estimate"] == pytest.approx(best[a][0]) and e["evidence"]["estimate"] == pytest.approx(best[a][1])
            assert e["worked_rate_minus_format_only_all_worlds"][0] == pytest.approx(best[a][2])
            assert e["movable_status"] == verdict([parts["movable"], parts["own_choice_minus_guess"]])
            assert e["tracks_evidence_status"] == verdict([parts["evidence"], parts["own_evidence_difference"]])
            assert e["movable_pass"] == (e["movable_status"] == "pass") and e["tracks_evidence_pass"] == (e["tracks_evidence_status"] == "pass")
            assert e["halved_evidence_drop_net_of_guess"][0] == pytest.approx(half[a][0])
            assert e["halved_evidence_drop_among_new_net_of_guess"]["by_seeds"][0] == pytest.approx(half[a][1])
            assert e["taught_rule_exact_drop_net_of_guess"] == pytest.approx(half[a][2])
            lvl = {"pass": 2, "present in every seed": 1, "not passed": 0}
            mt = (lvl[e["movable_status"]], lvl[e["tracks_evidence_status"]])
            rank[a] = (min(mt), sum(mt), mt[0], best[a][0])       # the weaker gate first, then both, then movable, then the estimate
        top = max(rank, key=rank.get)
        assert g["taught_adapter"] == idea.ARMS[top] and g["movable"]["estimate"] == pytest.approx(best[top][0])
        assert g["movable_status"] == g["each_taught_adapter"][idea.ARMS[top]]["movable_status"]
        assert g["tracks_evidence_status"] == g["each_taught_adapter"][idea.ARMS[top]]["tracks_evidence_status"]
        both = [min(r[0], 2) for r in rank.values()]
        some = any(1 in (lvl[c["movable_status"]], lvl[c["tracks_evidence_status"]]) for c in g["each_taught_adapter"].values())
        assert g["verdict"] == ("pass" if 2 in both else "two more seeds" if some else "not passed")
        fo = out["own"][f"{tag} {idea.ARMS['R']}, {n_full} examples"]["trained"]
        assert g["format_only"] == {"choice_minus_guess": shown(fo["choice_minus_guess"]), "evidence_difference_new_pairs": shown(fo["evidence_difference_new_pairs"])}
    assert out["rules"] == idea.RULES and "30 twin pairs" in idea.RULES and idea.MIN_PAIRS == 30

    # the highest reference line each kind of variant reaches, its seeds averaged
    kinds = {}
    for v in names:
        kinds.setdefault(v.rsplit("__s", 1)[0], []).append(v)
    assert len(kinds) == 2 + 2 * 3 * 2                                      # per model: base, and three adapters at two sizes
    for side in ("trained", "held_out"):
        ref = {k: out["lines"][side][k] for k in ("guess", "tweak", "counter", "solver")}
        rows = out["reached"][side]["by_kind"]
        assert set(rows) == set(kinds)
        for kind, vs in kinds.items():
            x = mean([mean([V[v][i][2] for i in groups[side]]) for v in vs])
            under = [k for k in ref if ref[k] <= x]
            assert rows[kind]["worked"] == pytest.approx(x) and rows[kind]["readings"] == len(vs)
            assert rows[kind]["line"] == (max(under, key=ref.get) if under else "below guess")
        hi = out["reached"][side]["highest"]
        assert hi["worked"] == pytest.approx(max(r["worked"] for r in rows.values())) and rows[hi["kind"]]["line"] == hi["line"]
    assert {r["line"] for side in ("trained", "held_out") for r in out["reached"][side]["by_kind"].values()} >= {"below guess", "guess"}
    assert out["missing"] == []
    text = (cfg.root / "summary.json").read_text(encoding="utf-8")
    assert json.loads(text, parse_constant=lambda c: pytest.fail(f"{c} in summary.json")) == out        # strict JSON, and what was returned


def test_twin_pairs_are_the_resampling_unit(tmp_path, monkeypatch):
    """Taught adapter works in the first twin of every pair and fails in the second; format-only fails in both. Each
    pair then holds exactly one gain in two worlds, so resampling PAIRS gives 0.5 every time and the interval has no width."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=10, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    usable = [bool(_split(dev[i - i % 2])[0]) and all(_split(dev[k])[1] for k in (i - i % 2, i - i % 2 + 1)) for i in range(len(dev))]
    taught = [None if not u else (_good(w) if i % 2 == 0 else _bad(w)) for i, (w, u) in enumerate(zip(dev, usable))]
    plain = [None if not u else _bad(w) for w, u in zip(dev, usable)]
    n = cfg.per_cell * CELLS
    for tag in idea.TAGS:
        for s in cfg.seeds:
            for arm in idea.ARMS:
                _write(cfg, dev, idea._name(tag, arm, n, s), plain if arm == "R" else taught, [_bad(w) for w in tr])
    out = idea.summary(cfg)
    for tag in idea.TAGS:
        for side in ("trained", "held_out"):
            c = out["contrasts"][f"{tag} {idea.ARMS['O']} minus {idea.ARMS['R']}, {n} examples"][side]
            assert c["both_new"]["by_worlds"] == pytest.approx([0.5, 0.5, 0.5])


def _shared(dev, i):
    """One untried action for both twins of a pair: one that works in both worlds if there is one, else one that fails in both."""
    a, b = dev[i - i % 2], dev[i - i % 2 + 1]
    tried = {tuple(t) for t in a["trials"]}
    un = [x for x in W.ACTS[a["family"]] if x not in tried]
    both = [x for x in un if x in W.working(a) and x in W.working(b)]
    return (both or [x for x in un if x not in W.working(a) and x not in W.working(b)])[0]


def _blind(dev, i):
    """One untried action for both twins of a pair that fails in both worlds: a new answer that ignores the outcomes."""
    a, b = dev[i - i % 2], dev[i - i % 2 + 1]
    tried = {tuple(t) for t in a["trials"]}
    return [x for x in W.ACTS[a["family"]] if x not in tried and x not in W.working(a) and x not in W.working(b)][0]


def test_tracks_evidence_gate_fails_when_it_should(tmp_path, monkeypatch):
    """Three ways to miss the gate, each with every other condition met, and the same plants with one seed only."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind = [_blind(dev, i) for i in N]               # the same failing action in both twins: evidence difference exactly zero
    shared = [_shared(dev, i) for i in N]             # the same action in both twins, working in both wherever one exists
    solver = [sorted(W.solver(w))[0] for w in dev]    # uses the outcomes
    half = [_bad(w) for w in tr]
    for s in cfg.seeds:
        # qwen: the taught adapter is clearly better among new answers, but it gives both twins the same action
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), shared, half)
        # smol: the taught adapter uses the outcomes in two seeds; in the third, format-only does and the taught one does not
        _write(cfg, dev, idea._name("smol", "R", n, s), solver if s == 2 else blind, half)
        _write(cfg, dev, idea._name("smol", "L", n, s), blind, half)
        _write(cfg, dev, idea._name("smol", "O", n, s), blind if s == 2 else solver, half)
    out = idea.summary(cfg)
    q, m = out["gates"]["qwen"], out["gates"]["smol"]
    assert q["taught_adapter"] == m["taught_adapter"] == "solver-taught"
    assert q["movable_pass"] and q["movable"]["seed_interval"][0] > 0.2 and q["movable"]["world_interval"][0] > 0.2
    assert q["own_choice_minus_guess"]["world_interval"][0] > 0.1          # it also beats a guess among its new answers
    for part in ("evidence", "own_evidence_difference"):
        assert (q[part]["estimate"], q[part]["seed_interval"], q[part]["world_interval"]) == (0.0, [0.0, 0.0], [0.0, 0.0])
    assert not q["tracks_evidence_pass"] and q["tracks_evidence_status"] == "not passed"      # moved, and blind to the outcomes
    ev = m["evidence"]
    assert ev["estimate"] > 0.1 and ev["seed_interval"][0] < 0 and ev["world_interval"][0] > 0
    assert not m["tracks_evidence_pass"] and m["tracks_evidence_status"] == "not passed"      # over seeds it includes zero (one seed is negative)

    for f in (cfg.root / "reads").glob("*.json"):
        f.unlink()
    # format-only uses the outcomes in every other pair, the taught adapter in the remaining pairs and in five more.
    # The same files every seed: a small edge that repeats exactly, far inside the noise between worlds.
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), [solver[i] if (i // 2) % 2 == 0 else blind[i] for i in N], half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), [solver[i] if (i // 2) % 2 == 1 or i < 10 else blind[i] for i in N], half)
    q = idea.summary(cfg)["gates"]["qwen"]
    ev = q["evidence"]
    assert q["taught_adapter"] == "solver-taught" and ev["estimate"] > 0 and ev["seed_interval"][0] == pytest.approx(ev["estimate"])
    assert ev["world_interval"][0] < 0 < ev["world_interval"][1] and q["own_evidence_difference"]["world_interval"][0] > 0.1
    assert not q["tracks_evidence_pass"]              # against format-only the interval over worlds includes zero; the one over seeds has no width

    # a clean pass with three seeds, and the same answers with one seed only: no interval over seeds, so no gate can pass
    for seeds in ((0, 1, 2), (0,)):
        for f in (cfg.root / "reads").glob("*.json"):
            f.unlink()
        for s in seeds:
            _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)
            _write(cfg, dev, idea._name("qwen", "L", n, s), blind, half)
            _write(cfg, dev, idea._name("qwen", "O", n, s), solver, half)
        q = idea.summary(cfg)["gates"]["qwen"]
        assert q["movable"]["estimate"] > 0.8 and q["evidence"]["estimate"] > 0.3
        assert q["movable_pass"] == q["tracks_evidence_pass"] == (len(seeds) == 3) and bool(q["note"]) == (len(seeds) == 1)
        assert all(c["movable_pass"] == c["tracks_evidence_pass"] == (len(seeds) == 3) for a, c in q["each_taught_adapter"].items() if a == "solver-taught")


def test_gate_passes_when_either_taught_adapter_passes_and_an_empty_estimate_never_wins(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, good = [_blind(dev, i) for i in N], [_good(w) for w in dev]
    some = [good[i] if (i // 2) % 5 < 3 else blind[i] for i in N]            # works in three pairs of every five, the same every seed
    copy = [tuple(w["trials"][0]) for w in dev]
    half = [_bad(w) for w in tr]
    for s in cfg.seeds:
        # qwen: tweak-taught has the larger gain but only in two seeds of three; solver-taught has a smaller one in every seed
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), blind if s == 2 else good, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), some, half)
        # smol: in one seed tweak-taught copies a shown trial everywhere, so its contrast among new answers has no value
        _write(cfg, dev, idea._name("smol", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("smol", "L", n, s), copy if s == 1 else good, half)
        _write(cfg, dev, idea._name("smol", "O", n, s), some, half)
    out = idea.summary(cfg)
    q, m = out["gates"]["qwen"], out["gates"]["smol"]
    each = q["each_taught_adapter"]
    assert each["tweak-taught"]["movable"]["estimate"] > each["solver-taught"]["movable"]["estimate"] > 0.4
    assert each["tweak-taught"]["movable"]["seed_interval"][0] < 0 and not each["tweak-taught"]["movable_pass"]
    assert each["solver-taught"]["movable_pass"] and q["movable_pass"] and q["taught_adapter"] == "solver-taught"
    each = m["each_taught_adapter"]
    assert each["tweak-taught"]["movable"]["estimate"] is None and not each["tweak-taught"]["movable_pass"]
    assert m["taught_adapter"] == "solver-taught" and m["movable_pass"]
    c = out["contrasts"][f"smol {idea.ARMS['L']} minus {idea.ARMS['R']}, {n} examples"]["trained"]["both_new"]
    assert c["per_seed"][1] is None and c["per_seed"][0] > 0.8
    assert not (cfg.root / "summary.json").exists()   # the base readings are missing: this is not a finished run
    text = (cfg.root / "summary_partial.json").read_text(encoding="utf-8")
    assert "NaN" not in text and json.loads(text, parse_constant=lambda x: pytest.fail(f"{x} in the summary file")) == out

    # with one seed nothing can pass; even then the adapter that has no estimate is not the one reported
    for f in (cfg.root / "reads").glob("*.json"):
        f.unlink()
    _write(cfg, dev, idea._name("qwen", "R", n, 0), blind, half)
    _write(cfg, dev, idea._name("qwen", "L", n, 0), copy, half)
    _write(cfg, dev, idea._name("qwen", "O", n, 0), some, half)
    q = idea.summary(cfg)["gates"]["qwen"]
    assert q["each_taught_adapter"]["tweak-taught"]["movable"]["estimate"] is None
    assert not q["movable_pass"] and not q["tracks_evidence_pass"] and q["taught_adapter"] == "solver-taught" and q["movable"]["estimate"] > 0.4


def test_the_gate_reports_the_tracked_number_beside_the_choice_among_new_answers(tmp_path, monkeypatch):
    """A taught adapter that copies a shown trial half the time and chooses well otherwise: better among new answers,
    worse on the tracked number (new and worked, over all worlds). The gate output has to show both."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, good = [_blind(dev, i) for i in N], [_good(w) for w in dev]
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), [good[i] if (i // 2) % 5 < 2 else blind[i] for i in N], [_bad(w) for w in tr])
        _write(cfg, dev, idea._name("qwen", "L", n, s), blind, [_bad(w) for w in tr])
        _write(cfg, dev, idea._name("qwen", "O", n, s), [tuple(dev[i]["trials"][0]) if (i // 2) % 5 < 4 else good[i] for i in N], [_bad(w) for w in tr])
    q = idea.summary(cfg)["gates"]["qwen"]
    assert q["taught_adapter"] == "solver-taught" and q["movable"]["estimate"] > 0.5 and q["movable_pass"]
    assert q["worked_rate_minus_format_only_all_worlds"][0] < -0.1


def test_summary_lists_missing_readings_and_the_command_refuses_an_unfinished_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA", tmp_path)
    cfg = idea.Cfg(quick=True)                        # the sizes the command line will use
    idea.prep(cfg)
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    plan = idea.planned(cfg)
    assert len(plan) == len(set(plan)) == 2 + 6 and "qwen__base" in plan and idea._name("smol", "O", cfg.per_cell * CELLS, 0) in plan
    two = "Answer: " + W.show(dev[0], _bad(dev[0])) + "\nNo.\nAnswer: " + W.show(dev[0], _good(dev[0]))
    for v in plan:
        _write(cfg, dev, v, [_good(w) for w in dev], [_bad(w) for w in tr])
    f = cfg.root / "reads" / "qwen__base.json"
    raw = json.loads(f.read_text(encoding="utf-8"))
    f.write_text(json.dumps(dict(raw, dev=[two] + raw["dev"][1:])), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["idea", "summary", "--quick"])
    idea.main()                                       # complete: no complaint
    out = json.loads((cfg.root / "summary.json").read_text(encoding="utf-8"))
    assert out["missing"] == [] and "NOT COMPLETE" not in capsys.readouterr().out
    side = dev[0]["side"]
    assert out["variants"]["qwen__base"][side]["several_answer_lines"] == pytest.approx(1 / sum(w["side"] == side for w in dev))
    assert out["variants"]["smol__base"][side]["several_answer_lines"] == 0.0
    gone = idea._name("smol", "O", cfg.per_cell * CELLS, 0)
    (cfg.root / "reads" / f"{gone}.json").unlink()
    with pytest.raises(SystemExit) as stop:
        idea.main()
    assert stop.value.code not in (0, None) and "NOT COMPLETE" in capsys.readouterr().out
    # an unfinished run goes to a file of its own: summary.json always means a finished run, and the earlier one is untouched
    assert json.loads((cfg.root / "summary_partial.json").read_text(encoding="utf-8"))["missing"] == [gone]
    assert json.loads((cfg.root / "summary.json").read_text(encoding="utf-8")) == out
    monkeypatch.setattr(sys, "argv", ["idea", "summary", "--quick", "--partial"])
    idea.main()                                       # asked for: an unfinished run may be looked at


def test_movable_gate_needs_the_world_interval_and_the_seed_interval(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n = cfg.per_cell * CELLS
    good, bad = [_good(w) for w in dev], [_bad(w) for w in dev]
    side = [w["side"] for w in dev]
    # qwen, trained side: format-only works in every other pair, the taught adapter in the remaining pairs and in five more.
    # The same files every seed: a tiny gain that repeats exactly, far inside the noise between worlds. Held-out side: a large gain.
    plain = [good[i] if side[i] == "trained" and (i // 2) % 2 == 0 else bad[i] for i in range(len(dev))]
    taught = [good[i] if side[i] == "held_out" or (i // 2) % 2 == 1 or i < 10 else bad[i] for i in range(len(dev))]
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), plain, [_bad(w) for w in tr])
        _write(cfg, dev, idea._name("qwen", "L", n, s), bad, [_bad(w) for w in tr])
        _write(cfg, dev, idea._name("qwen", "O", n, s), taught, [_bad(w) for w in tr])
        # smol: a large gain in two seeds and the reverse in the third
        flip = s == 2
        _write(cfg, dev, idea._name("smol", "R", n, s), good if flip else bad, [_bad(w) for w in tr])
        _write(cfg, dev, idea._name("smol", "L", n, s), good if flip else bad, [_bad(w) for w in tr])
        _write(cfg, dev, idea._name("smol", "O", n, s), bad if flip else good, [_bad(w) for w in tr])
    out = idea.summary(cfg)
    q, m = out["gates"]["qwen"], out["gates"]["smol"]
    assert q["taught_adapter"] == m["taught_adapter"] == "solver-taught"
    assert q["movable"]["estimate"] > 0 and q["movable"]["seed_interval"][0] > 0 and q["movable"]["world_interval"][0] < 0 < q["movable"]["world_interval"][1]
    assert not q["movable_pass"]                      # the interval over worlds includes zero
    assert m["movable"]["estimate"] > 0 and m["movable"]["world_interval"][0] > 0 and m["movable"]["seed_interval"][0] < 0
    assert not m["movable_pass"]                      # the interval over seeds includes zero


def test_a_partial_run_uses_only_complete_seeds_and_passes_no_gate(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=20, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, solver, half = [_blind(dev, i) for i in N], [sorted(W.solver(w))[0] for w in dev], [_bad(w) for w in tr]
    for s in cfg.seeds:                               # the run stopped while seed 1 was in training: solver-taught exists for seed 0 only
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), blind, half)
    _write(cfg, dev, idea._name("qwen", "O", n, 0), solver, half)
    out = idea.summary(cfg)
    # a contrast uses the seeds where its own two adapters have a reading; a missing solver-taught reading costs tweak-taught nothing
    for a, b, seeds in (("L", "R", [0, 1, 2]), ("O", "R", [0]), ("O", "L", [0])):
        assert out["contrasts"][f"qwen {idea.ARMS[a]} minus {idea.ARMS[b]}, {n} examples"]["seeds"] == seeds
    for a, seeds in (("L", [0, 1, 2]), ("O", [0])):
        h = out["contrasts"][f"qwen {idea.ARMS[a]}: full minus halved evidence, {n} examples"]
        assert h["seeds"] == seeds and len(h["worked"]["per_seed"]) == len(h["among_new_net_of_guess"]["per_seed"]) == len(seeds)
        assert out["own"][f"qwen {idea.ARMS[a]}, {n} examples"]["seeds"] == seeds
    g = out["gates"]["qwen"]
    assert g["taught_adapter"] == "solver-taught" and g["movable"]["estimate"] > 0.8 and g["movable"]["seed_interval"] == [None, None]
    assert g["seeds"] == [0] and not g["movable_pass"] and not g["tracks_evidence_pass"] and g["note"]
    each = g["each_taught_adapter"]
    assert each["tweak-taught"]["seeds"] == [0, 1, 2] and each["tweak-taught"]["movable"]["seed_interval"] == [0.0, 0.0]
    assert all(c["movable_status"] == c["tracks_evidence_status"] == "not passed" for c in each.values())
    assert "smol" not in out["gates"] and len(out["missing"]) == 13
    assert {idea._name("qwen", "O", n, 1), idea._name("qwen", "O", n, 2), "qwen__base", "smol__base"} <= set(out["missing"])


# ---------------------------------------------------------------- added after the second check of 2026-11-21
def _first(dev, i):
    """The first untried action of the pair in a fixed listing: the same in both twins, chosen without looking at an outcome.
    The names are shuffled per world, so it works about as often as a guess."""
    a = dev[i - i % 2]
    tried = {tuple(t) for t in a["trials"]}
    return [x for x in W.ACTS[a["family"]] if x not in tried][0]


def test_a_guessing_adapter_does_not_pass_because_format_only_is_below_chance(tmp_path, monkeypatch):
    """Both gates compare a taught adapter with format-only AND with its own null. Here the taught adapters choose without
    looking at an outcome; only format-only's deficit makes them look good."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, first, half = [_blind(dev, i) for i in N], [_first(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    swapped = [solver[i + 1 if i % 2 == 0 else i - 1] for i in N]      # each world gets the answer that fits its twin: evidence used backwards
    for s in cfg.seeds:
        # qwen: format-only always fails (far below a guess); the taught adapters are outcome-blind and work as often as a guess
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), first, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), first, half)
        # smol: format-only has a strongly negative evidence difference; the taught adapters' own is exactly zero
        _write(cfg, dev, idea._name("smol", "R", n, s), swapped, half)
        _write(cfg, dev, idea._name("smol", "L", n, s), first, half)
        _write(cfg, dev, idea._name("smol", "O", n, s), first, half)
    out = idea.summary(cfg)
    q, m = out["gates"]["qwen"], out["gates"]["smol"]
    assert q["movable"]["seed_interval"][0] > 0.15 and q["movable"]["world_interval"][0] > 0.15      # against format-only alone it would pass
    own = q["own_choice_minus_guess"]
    assert abs(own["estimate"]) < 0.08 and own["world_interval"][0] < 0 < own["world_interval"][1]
    assert not q["movable_pass"] and q["movable_status"] == "not passed"
    assert q["format_only"]["choice_minus_guess"]["world_interval"][1] < -0.2                         # and the report shows why
    assert m["evidence"]["seed_interval"][0] > 0.3 and m["evidence"]["world_interval"][0] > 0.3       # against format-only alone it would pass
    assert (m["own_evidence_difference"]["estimate"], m["own_evidence_difference"]["world_interval"]) == (0.0, [0.0, 0.0])
    assert not m["tracks_evidence_pass"] and m["tracks_evidence_status"] == "not passed"
    assert m["format_only"]["evidence_difference_new_pairs"]["world_interval"][1] < -0.3
    assert not any(c["movable_pass"] or c["tracks_evidence_pass"] for g in (q, m) for c in g["each_taught_adapter"].values())


def test_an_effect_in_every_seed_with_uneven_size_is_reported_as_present_not_as_failed(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    first, half = [_first(dev, i) for i in N], [_bad(w) for w in tr]       # an outcome-blind pick that works as often as a guess
    solver = [sorted(W.solver(w))[0] for w in dev]
    for s in cfg.seeds:                               # the taught adapter uses the solver in all, half and a quarter of the pairs
        _write(cfg, dev, idea._name("qwen", "R", n, s), first, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), first, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), [solver[i] if (i // 2) % 4 < (4, 2, 1)[s] else first[i] for i in N], half)
    g = idea.summary(cfg)["gates"]["qwen"]
    assert g["taught_adapter"] == "solver-taught"
    for part in ("movable", "own_choice_minus_guess", "evidence", "own_evidence_difference"):
        x = g[part]                                   # clearly there in every seed, three sizes: about 0.7, 0.35 and 0.17
        assert x["per_seed"][0] > 1.6 * x["per_seed"][1] > 2.4 * x["per_seed"][2] > 0.2
        assert all(lo > 0 for lo, _ in x["per_seed_world_interval"]) and x["world_interval"][0] > 0.25
        assert x["seed_interval"][0] < 0              # with three seeds this spread does not pin the size down
    assert g["movable_status"] == g["tracks_evidence_status"] == "present in every seed" and not g["movable_pass"] and not g["tracks_evidence_pass"]
    L = g["each_taught_adapter"]["tweak-taught"]      # nothing in any seed is a different verdict
    assert L["movable_status"] == L["tracks_evidence_status"] == "not passed" and L["movable"]["per_seed"] == [0.0, 0.0, 0.0]
    # one seed without the effect is a plain "not passed", whatever the other two show
    _write(cfg, dev, idea._name("qwen", "O", n, 2), first, half)
    g = idea.summary(cfg)["gates"]["qwen"]
    assert g["movable"]["per_seed"][2] == 0.0 and g["movable_status"] == "not passed" and g["tracks_evidence_status"] == "not passed"


def test_world_intervals_are_95_percent_and_not_90():
    x = np.linspace(-1.0, 1.0, 400)                   # no ties: the bootstrap mean is not on a coarse grid
    se = float(np.std(x)) / 20                        # standard error of the mean of 400: 0.0289
    one, zero = np.ones(400), np.zeros(400)
    for est, lo, hi in (idea._boot(x, one), idea._boot_diff(x, one, zero, one), idea._boot_diff(zero, one, x, one)):
        assert abs(est) < 1e-12
        for half in (est - lo, hi - est):             # 1.96 se = 0.0567; a 90% interval gives 0.0476 and a 99% one 0.0745
            assert 0.90 * 1.96 * se < half < 1.10 * 1.96 * se


def test_two_complete_seeds_can_pass_and_use_the_one_degree_of_freedom_quantile(tmp_path, monkeypatch):
    assert idea._seed_t([0.0, 1.0]) == pytest.approx([0.5, 0.5 - 12.706 * 0.5, 0.5 + 12.706 * 0.5])     # sd 0.7071, standard error 0.5
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, solver, half = [_blind(dev, i) for i in N], [sorted(W.solver(w))[0] for w in dev], [_bad(w) for w in tr]
    for s in (0, 1):                                  # the third seed is not trained yet
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), solver, half)
    g = idea.summary(cfg)["gates"]["qwen"]
    assert g["taught_adapter"] == "solver-taught" and g["note"] == "" and g["seeds"] == [0, 1]
    assert g["movable"]["seed_interval"][0] > 0.8 and g["movable_pass"] and g["tracks_evidence_pass"]
    # the two seeds now disagree a little: with one degree of freedom the interval is 12.706 standard errors each way
    _write(cfg, dev, idea._name("qwen", "O", n, 1), [solver[i] if (i // 2) % 4 else blind[i] for i in N], half)
    out = idea.summary(cfg)
    g = out["gates"]["qwen"]
    per = out["contrasts"][f"qwen {idea.ARMS['O']} minus {idea.ARMS['R']}, {n} examples"]["trained"]["both_new"]["per_seed"]
    assert 0.1 < per[0] - per[1] < 0.4
    assert g["movable"]["seed_interval"][0] == pytest.approx(g["movable"]["estimate"] - 12.706 * (per[0] - per[1]) / 2)
    assert g["movable"]["seed_interval"][0] < 0 < g["movable"]["world_interval"][0] and not g["movable_pass"]
    assert g["evidence"]["seed_interval"][0] < 0 < g["evidence"]["world_interval"][0] and not g["tracks_evidence_pass"]
    assert g["movable_status"] == g["tracks_evidence_status"] == "present in every seed"


def test_the_reported_adapter_follows_the_rank_in_both_directions(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, shared = [_blind(dev, i) for i in N], [_shared(dev, i) for i in N]
    solver, copy, half = [sorted(W.solver(w))[0] for w in dev], [tuple(w["trials"][0]) for w in dev], [_bad(w) for w in tr]
    few = [(i // 2) % 4 == 0 for i in N]              # every fourth pair
    for s in cfg.seeds:
        # qwen: tweak-taught gives both twins the same action, one that works in both wherever there is one: better among new
        # answers in every seed, blind to the outcomes. Solver-taught uses the outcomes in every seed, but in the third seed
        # format-only gives a new answer only in every fourth pair and there solver-taught fails: no gain among new answers.
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind if s < 2 else [blind[i] if few[i] else copy[i] for i in N], half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), shared, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), solver if s < 2 else [blind[i] if few[i] else solver[i] for i in N], half)
        # smol: tweak-taught only ever copies a shown trial (no estimate at all); solver-taught gains nothing
        _write(cfg, dev, idea._name("smol", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("smol", "L", n, s), copy, half)
        _write(cfg, dev, idea._name("smol", "O", n, s), blind, half)
    out = idea.summary(cfg)
    q, m = out["gates"]["qwen"], out["gates"]["smol"]
    L, O = q["each_taught_adapter"]["tweak-taught"], q["each_taught_adapter"]["solver-taught"]
    assert L["movable_pass"] and not L["tracks_evidence_pass"] and L["evidence"]["estimate"] == 0.0
    assert O["tracks_evidence_pass"] and not O["movable_pass"] and O["movable"]["seed_interval"][0] < 0 < O["movable"]["estimate"]
    # passing 'movable' alone ranks above passing 'tracks evidence' alone, whatever the estimates are
    assert q["taught_adapter"] == "tweak-taught" and q["movable_pass"] and not q["tracks_evidence_pass"]
    assert q["movable"] == L["movable"]
    L, O = m["each_taught_adapter"]["tweak-taught"], m["each_taught_adapter"]["solver-taught"]
    assert L["movable"]["estimate"] is None and O["movable"]["estimate"] == 0.0 and not O["movable_pass"] and not L["movable_pass"]
    assert m["taught_adapter"] == "solver-taught"     # nothing passes anywhere: an adapter with no estimate still does not win

    for f in (cfg.root / "reads").glob("*.json"):
        f.unlink()
    for s in cfg.seeds:                               # the tweak-taught adapter passes both gates, the solver-taught one neither
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), solver, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), blind, half)
    q = idea.summary(cfg)["gates"]["qwen"]
    assert q["taught_adapter"] == "tweak-taught" and q["movable_pass"] and q["tracks_evidence_pass"] and q["movable"]["estimate"] > 0.8
    assert not q["each_taught_adapter"]["solver-taught"]["movable_pass"]


def test_reached_names_the_solver_line_when_a_variant_gets_there(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=10, per_cell=3, seeds=(0,))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n = cfg.per_cell * CELLS
    for arm, acts in (("R", [_bad(w) for w in dev]), ("L", [_bad(w) for w in dev]), ("O", [_good(w) for w in dev])):
        _write(cfg, dev, idea._name("qwen", arm, n, 0), acts, [_bad(w) for w in tr])
    # a reading that is not part of the plan, named the way the older adapters are: it is its own kind, listed apart, in no contrast
    _write(cfg, dev, "r1_qwen_partner_unverified_s0", [_bad(w) for w in dev], [_bad(w) for w in tr])
    out = idea.summary(cfg)
    assert out["not_planned"] == ["r1_qwen_partner_unverified_s0"] and "r1_qwen_partner_unverified_s0" in out["variants"]
    for side in ("trained", "held_out"):
        rows, line = out["reached"][side]["by_kind"], out["lines"][side]
        assert set(rows) == {f"qwen__{a}__n{n}" for a in idea.ARMS} | {"r1_qwen_partner_unverified_s0"}
        top = rows[f"qwen__O__n{n}"]                  # a working action wherever one exists: no rule can do better
        assert top["worked"] >= line["solver"] > max(line["guess"], line["tweak"], line["counter"]) and top["line"] == "solver"
        assert rows[f"qwen__R__n{n}"] == {"worked": 0.0, "readings": 1, "line": "below guess"}
        assert out["reached"][side]["highest"] == dict(top, kind=f"qwen__O__n{n}")
    assert all("unverified" not in c for c in list(out["contrasts"]) + list(out["own"]))


def test_put_writes_whole_files_and_waits_for_a_file_that_is_held(tmp_path, monkeypatch):
    target, fresh = tmp_path / "reading.json", tmp_path / "fresh.json"
    idea._put(target, "old and complete")
    real = Path.write_text

    def cut(self, text, *a, **k):                     # the job is killed half way through the write
        real(self, text[:len(text) // 2], *a, **k)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_text", cut)
    for path in (target, fresh):
        with pytest.raises(KeyboardInterrupt):
            idea._put(path, "new text that never arrives whole")
    monkeypatch.undo()
    assert target.read_text(encoding="utf-8") == "old and complete"
    assert not fresh.exists()                         # nothing a restart could take for a finished file
    # another program holds the file for a moment: the replace is tried again; held for good, the error comes out
    real_replace, calls, naps = os.replace, [], []

    def held(src, dst):
        calls.append(dst)
        if len(calls) <= 3:
            raise PermissionError(13, "held by a scanner")
        return real_replace(src, dst)

    monkeypatch.setattr(idea.os, "replace", held)
    monkeypatch.setattr(idea.time, "sleep", naps.append)
    idea._put(target, "written on the fourth try")
    assert target.read_text(encoding="utf-8") == "written on the fourth try" and len(calls) == 4 and len(naps) == 3
    monkeypatch.setattr(idea.os, "replace", lambda src, dst: (_ for _ in ()).throw(PermissionError(13, "held for good")))
    with pytest.raises(PermissionError):
        idea._put(target, "never written")
    assert target.read_text(encoding="utf-8") == "written on the fourth try" and len(naps) == 3 + 39


def test_prep_makes_a_missing_dev_file_again(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, quick=False, cal_pairs=20, dev_pairs=3, per_cell=6, small=None, seeds=(0,))
    dev = cfg.root / "worlds" / "dev.jsonl"
    whole = dev.read_bytes()
    dev.unlink()
    idea.prep(cfg)
    assert dev.exists() and dev.read_bytes() == whole
    dev.write_bytes(b"\n".join(whole.split(b"\n")[:5]) + b"\n")         # cut short: not "already done" either
    idea.prep(cfg)
    assert dev.read_bytes() == whole


def test_a_stale_smoke_folder_is_started_again(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch)                # the --quick sizes
    stale = cfg.root / "reads" / "qwen__base.json"
    stale.write_text("{}", encoding="utf-8")          # a reading left by an earlier smoke run
    pre = cfg.root / "prereg.json"
    pre.write_text(json.dumps(dict(json.loads(pre.read_text(encoding="utf-8")), worlds_sha256="0" * 64)), encoding="utf-8")
    idea.prep(cfg)                                    # worlds.py changed since: a smoke folder is not refused, it is emptied
    assert not stale.exists() and (cfg.root / "reads").is_dir() and (cfg.root / "worlds" / "dev.jsonl").exists()
    fresh = json.loads(pre.read_text(encoding="utf-8"))
    assert fresh["worlds_sha256"] == idea._source_hash() and "worlds_rebuilt" not in fresh


def test_restart_rule_with_the_files_a_real_adapter_folder_holds(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=2, per_cell=6, seeds=(0,))
    gens, trains = [], []

    def fake_generate(tag, questions, adapter=None, damage=None, max_new_tokens=300):
        gens.append(Path(str(adapter)).name if adapter else None)
        return ["Answer: nothing"] * len(questions)

    def fake_train(tag, examples, out_dir, seed, epochs, damage=None):
        trains.append(Path(out_dir).name)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        info = {"n_examples": len(examples), "seconds": 0.0, "peak_vram_gb": 0.0, "loss_first": 1.0, "loss_last": 0.5, "steps": 1}
        Path(out_dir, "adapter_config.json").write_text("{}", encoding="utf-8")       # save_pretrained writes both
        Path(out_dir, "adapter_model.safetensors").write_bytes(b"weights")
        Path(out_dir, "train_info.json").write_text(json.dumps(info), encoding="utf-8")
        return info

    monkeypatch.setattr(worker, "generate", fake_generate)
    monkeypatch.setattr(worker, "train", fake_train)
    idea.run(cfg)                                     # the weights are kept
    assert len(trains) == 6 and len(gens) == 8
    lost = idea._name("smol", "L", 6 * CELLS, 0)
    folder = cfg.root / "adapters" / lost
    (cfg.root / "reads" / f"{lost}.json").unlink()    # killed between training and reading: the weights are still there
    idea.run(cfg)
    assert len(trains) == 6 and gens[8:] == [lost]    # read again, not trained again
    idea.run(cfg, drop_adapters=True)                 # nothing to do but drop the weights; adapter_config.json stays
    assert len(trains) == 6 and len(gens) == 9
    assert (folder / "adapter_config.json").exists() and (folder / "train_info.json").exists() and not (folder / "adapter_model.safetensors").exists()
    (cfg.root / "reads" / f"{lost}.json").unlink()    # answers lost after the weights were dropped
    idea.run(cfg, drop_adapters=True)
    assert trains[6:] == [lost] and gens[9:] == [lost]
    (folder / "train_info.json").unlink()             # killed after the weights were saved, before the record: trained again, read again
    (folder / "adapter_model.safetensors").write_bytes(b"weights")
    (cfg.root / "reads" / f"{lost}.json").unlink()
    idea.run(cfg)
    assert trains[7:] == [lost] and gens[10:] == [lost]
    # the adapters folder is cleared to free disk while every answer is stored: nothing is trained again, and no stored
    # answer ends up beside weights that did not produce it
    shutil.rmtree(cfg.root / "adapters")
    idea.run(cfg)
    assert len(trains) == 8 and len(gens) == 11 and not (cfg.root / "adapters" / lost).exists()


def test_the_full_run_has_the_planned_sizes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    cfg = idea.Cfg(quick=False)                       # PLAN.md stage T2: 2,400 examples, three seeds, one seed at 600
    assert (cfg.seeds, cfg.per_cell * CELLS, cfg.small * CELLS, cfg.epochs, cfg.dev_pairs, cfg.cal_pairs) == ((0, 1, 2), 2400, 600, 3, 200, 1000)
    plan = idea.planned(cfg)
    assert len(plan) == len(set(plan)) == 2 + 24      # the job file's "24 adapters trained and read"
    assert idea._name("smol", "O", 600, 0) in plan and idea._name("qwen", "R", 2400, 2) in plan and idea._name("qwen", "R", 600, 1) not in plan
    assert cfg.root == tmp_path / "lm_idea" and idea.Cfg(quick=True).root == tmp_path / "lm_idea_quick"


def test_a_seed_without_a_new_answer_has_no_among_new_reading(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=10, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n = cfg.per_cell * CELLS
    good, bad, copy = [_good(w) for w in dev], [_bad(w) for w in dev], [tuple(w["trials"][0]) for w in dev]
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), bad, [_bad(w) for w in tr])
        _write(cfg, dev, idea._name("qwen", "L", n, s), copy if s == 1 else good, [_bad(w) for w in tr])     # seed 1: only copied trials
        _write(cfg, dev, idea._name("qwen", "O", n, s), good, [_bad(w) for w in tr])
    out = idea.summary(cfg)
    h = out["contrasts"][f"qwen {idea.ARMS['L']}: full minus halved evidence, {n} examples"]["among_new_net_of_guess"]
    assert h["per_seed"][1] is None and h["per_seed"][0] is not None and h["by_seeds"] == [None, None, None]
    assert all(x is not None for x in h["by_worlds"])     # the pooled reading still has the other two seeds
    g = out["contrasts"][f"qwen {idea.ARMS['O']}: full minus halved evidence, {n} examples"]["among_new_net_of_guess"]
    assert all(x is not None for x in g["per_seed"] + g["by_seeds"])
    own = out["own"][f"qwen {idea.ARMS['L']}, {n} examples"]["trained"]
    for key in ("choice_minus_guess", "evidence_difference_new_pairs"):       # the same seed has no reading of its own either
        assert own[key]["per_seed"][1] is None and own[key]["per_seed_world"][1] == [None, None] and own[key]["by_seeds"] == [None, None, None]
    assert out["variants"][idea._name("qwen", "L", n, 1)]["trained"]["evidence_difference_new_pairs"] is None
    assert out["gates"]["qwen"]["each_taught_adapter"]["tweak-taught"]["movable_status"] == "not passed"


def test_a_reading_with_too_few_answers_is_not_stored(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=3, per_cell=3, seeds=(0,))
    dev = _dev(cfg)
    monkeypatch.setattr(worker, "generate", lambda tag, questions, adapter=None, damage=None, max_new_tokens=300: ["Answer: nothing"] * (len(questions) - 1))
    with pytest.raises(AssertionError, match="answers for"):
        idea._read(cfg, "qwen", None, dev)
    assert not list((cfg.root / "reads").iterdir())


def test_summary_refuses_another_checker_and_survives_a_defective_training_record(tmp_path, monkeypatch, capsys):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=4, per_cell=3, seeds=(0,))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n = cfg.per_cell * CELLS
    for arm in idea.ARMS:
        _write(cfg, dev, idea._name("qwen", arm, n, 0), [_good(w) for w in dev], [_bad(w) for w in tr])
    # a training record with an infinite loss and a key missing must not stop the report
    folder = cfg.root / "adapters" / idea._name("qwen", "O", n, 0)
    folder.mkdir(parents=True)
    (folder / "train_info.json").write_text('{"n_examples": 12, "loss_first": Infinity, "loss_last": NaN, "seconds": 1.5}', encoding="utf-8")
    out = idea.summary(cfg)
    assert out["variants"][idea._name("qwen", "O", n, 0)]["train"] == {"n_examples": 12, "seconds": 1.5, "peak_vram_gb": None, "loss_first": None, "loss_last": None}
    assert "Infinity" not in (cfg.root / "summary_partial.json").read_text(encoding="utf-8")
    # a stray file in reads/ is named, not half-read
    (cfg.root / "reads" / "notes.json").write_text('{"about": "not a reading"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="notes.json"):
        idea.summary(cfg)
    (cfg.root / "reads" / "notes.json").unlink()
    # the freeze names one worlds.py; a summary under another one would give verdicts from another checker
    pre = cfg.root / "prereg.json"
    pre.write_text(json.dumps(dict(json.loads(pre.read_text(encoding="utf-8")), worlds_sha256="0" * 64)), encoding="utf-8")
    with pytest.raises(SystemExit, match="different worlds.py"):
        idea.summary(cfg)


def test_small_bounds_are_not_printed_as_zero(tmp_path, monkeypatch, capsys):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, solver, half = [_blind(dev, i) for i in N], [sorted(W.solver(w))[0] for w in dev], [_bad(w) for w in tr]
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), solver, half)
    real = idea._seed_t
    monkeypatch.setattr(idea, "_seed_t", lambda vals: [real(vals)[0], 0.0002, real(vals)[2]] if len(vals) > 1 else real(vals))
    capsys.readouterr()
    g = idea.summary(cfg)["gates"]["qwen"]
    text = capsys.readouterr().out
    assert g["movable_pass"] and "+2e-04" in text and "(+0.000," not in text


# ---------------------------------------------------------------- added after the third check of 2026-11-21 (mutation review)


# ---------------------------------------------------------------- added after the mutation check of the fourth pass (2026-11-21)
def test_a_small_positive_own_reading_whose_interval_holds_zero_does_not_pass(tmp_path, monkeypatch):
    """The second part of each gate (the adapter against its own null) is decided by its interval, not by the sign of its
    estimate. Against format-only alone both gates would pass here, and both own estimates are above zero."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, first, shared, half = [_blind(dev, i) for i in N], [_first(dev, i) for i in N], [_shared(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    swapped = [solver[i + 1 if i % 2 == 0 else i - 1] for i in N]
    # qwen: format-only always fails. The taught adapters choose without looking at an outcome and are a little better than a
    # guess: in one pair of twelve they give an action that works in both twins where there is one.
    lucky = [shared[i] if (i // 2) % 12 == 0 else first[i] for i in N]
    # smol: format-only uses the outcomes backwards. The taught adapters use them the right way in half the pairs and backwards in the rest.
    mixed = [solver[i] if (i // 2) % 20 < 10 else swapped[i] for i in N]
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("smol", "R", n, s), swapped, half)
        for arm in ("L", "O"):
            _write(cfg, dev, idea._name("qwen", arm, n, s), lucky, half)
            _write(cfg, dev, idea._name("smol", arm, n, s), mixed, half)
    out = idea.summary(cfg)
    q, m = out["gates"]["qwen"], out["gates"]["smol"]
    assert q["movable"]["seed_interval"][0] > 0.2 and q["movable"]["world_interval"][0] > 0.2          # against format-only alone it would pass
    own = q["own_choice_minus_guess"]
    assert 0.005 < own["estimate"] < 0.04 and own["seed_interval"][0] > 0.005                          # above a guess, the same in every seed
    assert own["world_interval"][0] < -0.005 and own["world_interval"][1] > 0.03                       # and far inside the noise between worlds
    assert q["movable_status"] == "not passed" and not q["movable_pass"]
    assert m["evidence"]["seed_interval"][0] > 0.5 and m["evidence"]["world_interval"][0] > 0.5        # against format-only alone it would pass
    own = m["own_evidence_difference"]
    assert 0.005 < own["estimate"] < 0.05 and own["seed_interval"][0] > 0.005
    assert own["world_interval"][0] < -0.03 and own["world_interval"][1] > 0.05
    assert m["tracks_evidence_status"] == "not passed" and not m["tracks_evidence_pass"]
    assert all(c["movable_status"] == "not passed" for c in q["each_taught_adapter"].values())
    assert all(c["tracks_evidence_status"] == "not passed" for c in m["each_taught_adapter"].values())


def test_every_gate_part_is_read_on_the_trained_side(tmp_path, monkeypatch):
    """A skill that shows only on the held-out families passes no gate, whichever of the four parts it would carry there."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, first, half = [_blind(dev, i) for i in N], [_first(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    swapped = [solver[i + 1 if i % 2 == 0 else i - 1] for i in N]
    here = [w["side"] == "trained" for w in dev]
    taught = [first[i] if here[i] else solver[i] for i in N]         # at guess level on trained families, the solver on held-out ones
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)                                               # always fails
        _write(cfg, dev, idea._name("smol", "R", n, s), [swapped[i] if here[i] else blind[i] for i in N], half)    # evidence used backwards
        for tag in idea.TAGS:
            for arm in ("L", "O"):
                _write(cfg, dev, idea._name(tag, arm, n, s), taught, half)
    out = idea.summary(cfg)
    q, m = out["gates"]["qwen"], out["gates"]["smol"]
    low = lambda kind, key, part: out[kind][key]["held_out"][part]["by_worlds"][1]      # lower end over twin pairs, held-out side
    con, own = "{} solver-taught minus format-only, " + f"{n} examples", "{} solver-taught, " + f"{n} examples"
    # qwen, movable: against format-only it holds on both sides; against a guess only on the held-out side
    assert q["movable"]["world_interval"][0] > 0.2 and low("contrasts", con.format("qwen"), "both_new") > 0.9
    assert q["own_choice_minus_guess"]["world_interval"][0] < 0 and low("own", own.format("qwen"), "choice_minus_guess") > 0.6
    assert q["movable_status"] == "not passed"
    # smol, tracks evidence: against format-only it holds on both sides; the adapter's own evidence difference only on the held-out side
    assert m["evidence"]["world_interval"][0] > 0.6 and low("contrasts", con.format("smol"), "evidence_difference_new_pairs") > 0.6
    assert m["own_evidence_difference"]["world_interval"] == [0.0, 0.0] and low("own", own.format("smol"), "evidence_difference_new_pairs") > 0.6
    assert m["tracks_evidence_status"] == "not passed"
    # the other way round: the adapter's own readings hold on both sides, the contrasts against format-only only on the held-out side
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), [solver[i] if here[i] else blind[i] for i in N], half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), solver, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), solver, half)
    out = idea.summary(cfg)
    q = out["gates"]["qwen"]
    assert q["own_choice_minus_guess"]["world_interval"][0] > 0.6 and q["own_evidence_difference"]["world_interval"][0] > 0.6
    assert q["movable"]["world_interval"] == [0.0, 0.0] and low("contrasts", con.format("qwen"), "both_new") > 0.9
    assert q["evidence"]["world_interval"] == [0.0, 0.0] and low("contrasts", con.format("qwen"), "evidence_difference_new_pairs") > 0.6
    assert q["movable_status"] == q["tracks_evidence_status"] == "not passed"


def test_copying_less_often_than_format_only_passes_no_gate(tmp_path, monkeypatch):
    """Format-only answers exactly as the taught adapter does wherever it gives a new action, and copies a shown trial in every
    other pair. Over all worlds the taught adapter is far ahead on both readings; among new answers it is not ahead at all."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, half = [_blind(dev, i) for i in N], [_bad(w) for w in tr]
    solver, copy = [sorted(W.solver(w))[0] for w in dev], [tuple(w["trials"][0]) for w in dev]
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), [solver[i] if (i // 2) % 2 == 0 else copy[i] for i in N], half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), solver, half)
    out = idea.summary(cfg)
    O = out["gates"]["qwen"]["each_taught_adapter"]["solver-taught"]
    c = out["contrasts"][f"qwen solver-taught minus format-only, {n} examples"]["trained"]
    assert c["all_worlds"]["by_worlds"][1] > 0.4 and c["evidence_difference"]["by_worlds"][1] > 0.25      # over all worlds both would pass
    assert O["worked_rate_minus_format_only_all_worlds"][0] > 0.45
    assert O["own_choice_minus_guess"]["world_interval"][0] > 0.6 and O["own_evidence_difference"]["world_interval"][0] > 0.6
    assert O["movable"]["estimate"] == 0.0 and O["movable"]["world_interval"] == [0.0, 0.0] and O["movable_status"] == "not passed"
    ev = O["evidence"]                                # the two adapters' new pairs are different pairs: a small difference, inside the noise
    assert abs(ev["estimate"]) < 0.02 and ev["world_interval"][0] < -0.02 and ev["world_interval"][1] > 0.03
    assert O["tracks_evidence_status"] == "not passed" and out["gates"]["qwen"]["taught_adapter"] == "solver-taught"


def test_the_contrast_in_new_pairs_resamples_the_same_twin_pairs_in_both_terms(tmp_path, monkeypatch):
    """Format-only uses the outcomes in every other pair; the taught adapter in the same pairs and in one more pair of ten.
    The difference comes from those extra pairs alone, so its interval over twin pairs is narrow. Resampled independently,
    the two terms would give an interval three times as wide that holds zero."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, solver, half = [_blind(dev, i) for i in N], [sorted(W.solver(w))[0] for w in dev], [_bad(w) for w in tr]
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), [solver[i] if (i // 2) % 2 == 0 else blind[i] for i in N], half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), [solver[i] if (i // 2) % 2 == 0 or (i // 2) % 10 == 1 else blind[i] for i in N], half)
    out = idea.summary(cfg)
    O = out["gates"]["qwen"]["each_taught_adapter"]["solver-taught"]
    ev = O["evidence"]
    assert 0.06 < ev["estimate"] < 0.11 and ev["pooled_estimate"] == pytest.approx(ev["estimate"])
    assert ev["world_interval"][0] > 0.02 and ev["world_interval"][1] - ev["world_interval"][0] < 0.12
    assert all(lo > 0.02 and hi - lo < 0.12 for lo, hi in ev["per_seed_world_interval"])
    assert O["tracks_evidence_pass"] and O["movable_pass"] and out["gates"]["qwen"]["taught_adapter"] == "solver-taught"


def test_a_seed_in_which_format_only_does_as_well_is_not_present_in_every_seed(tmp_path, monkeypatch):
    """'Present in every seed' needs every seed's own interval above zero in the contrast against format-only too, not only
    in the adapter's own readings."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    first, half = [_first(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    for s in cfg.seeds:                               # the taught adapter uses the solver in all, half and a quarter of the pairs
        taught = [solver[i] if (i // 2) % 4 < (4, 2, 1)[s] else first[i] for i in N]
        _write(cfg, dev, idea._name("qwen", "R", n, s), taught if s == 2 else first, half)       # in the third seed format-only does the same
        _write(cfg, dev, idea._name("qwen", "L", n, s), first, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), taught, half)
    g = idea.summary(cfg)["gates"]["qwen"]
    assert g["taught_adapter"] == "solver-taught"
    for part in ("own_choice_minus_guess", "own_evidence_difference"):       # the adapter's own readings are there in every seed
        assert all(lo > 0.05 for lo, _ in g[part]["per_seed_world_interval"]) and g[part]["seed_interval"][0] < 0
    for part in ("movable", "evidence"):              # against format-only: there in two seeds, exactly nothing in the third
        assert g[part]["per_seed_world_interval"][0][0] > 0.6 and g[part]["per_seed_world_interval"][1][0] > 0.25
        assert g[part]["per_seed"][2] == 0.0 and g[part]["per_seed_world_interval"][2] == [0.0, 0.0]
    assert g["movable_status"] == g["tracks_evidence_status"] == "not passed"


def test_with_nothing_passed_the_reported_adapter_is_the_one_with_the_larger_choice_estimate(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, shared, half = [_blind(dev, i) for i in N], [_shared(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    # one seed, so nothing can pass. Tweak-taught has the larger gain in choice and no evidence difference at all;
    # solver-taught has a small gain in choice and the larger evidence difference.
    _write(cfg, dev, idea._name("qwen", "R", n, 0), blind, half)
    _write(cfg, dev, idea._name("qwen", "L", n, 0), shared, half)
    _write(cfg, dev, idea._name("qwen", "O", n, 0), [solver[i] if (i // 2) % 10 == 0 else blind[i] for i in N], half)
    g = idea.summary(cfg)["gates"]["qwen"]
    L, O = g["each_taught_adapter"]["tweak-taught"], g["each_taught_adapter"]["solver-taught"]
    assert L["movable"]["estimate"] > 0.5 > 0.2 > O["movable"]["estimate"] > 0.05
    assert O["evidence"]["estimate"] > 0.03 and L["evidence"]["estimate"] == 0.0
    assert not any(c["movable_pass"] or c["tracks_evidence_pass"] for c in (L, O)) and g["note"]
    assert g["taught_adapter"] == "tweak-taught" and g["movable"] == L["movable"]


def test_a_lost_format_only_reading_costs_that_seed_in_its_own_contrasts_only(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=20, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, solver, half = [_blind(dev, i) for i in N], [sorted(W.solver(w))[0] for w in dev], [_bad(w) for w in tr]
    for s in cfg.seeds:
        if s < 2:                                     # format-only's reading of the third seed is gone (a lost file, not a stopped run)
            _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), solver, half)
    out = idea.summary(cfg)
    for a, b, seeds in (("L", "R", [0, 1]), ("O", "R", [0, 1]), ("O", "L", [0, 1, 2])):
        c = out["contrasts"][f"qwen {idea.ARMS[a]} minus {idea.ARMS[b]}, {n} examples"]
        assert c["seeds"] == seeds and len(c["trained"]["both_new"]["per_seed"]) == len(seeds)
    for a, seeds in (("R", [0, 1]), ("L", [0, 1, 2]), ("O", [0, 1, 2])):
        assert out["own"][f"qwen {idea.ARMS[a]}, {n} examples"]["seeds"] == seeds
    g = out["gates"]["qwen"]
    assert g["taught_adapter"] == "solver-taught" and g["seeds"] == [0, 1] and g["note"] == ""
    assert g["movable_pass"] and g["tracks_evidence_pass"] and idea._name("qwen", "R", n, 2) in out["missing"]


def test_the_printed_report_says_what_the_summary_holds(tmp_path, monkeypatch, capsys):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, shared, first = [_blind(dev, i) for i in N], [_shared(dev, i) for i in N], [_first(dev, i) for i in N]
    solver, copy, half = [sorted(W.solver(w))[0] for w in dev], [tuple(w["trials"][0]) for w in dev], [_bad(w) for w in tr]
    few = [(i // 2) % 4 == 0 for i in N]
    for s in cfg.seeds:
        # qwen: tweak-taught passes 'movable' only, solver-taught 'tracks evidence' only (the plant of the rank test above)
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind if s < 2 else [blind[i] if few[i] else copy[i] for i in N], half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), shared, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), solver if s < 2 else [blind[i] if few[i] else solver[i] for i in N], half)
        # smol: an effect of uneven size in every seed
        _write(cfg, dev, idea._name("smol", "R", n, s), first, half)
        _write(cfg, dev, idea._name("smol", "L", n, s), first, half)
        _write(cfg, dev, idea._name("smol", "O", n, s), [solver[i] if (i // 2) % 4 < (4, 2, 1)[s] else first[i] for i in N], half)
    _write(cfg, dev, "old__small_run", copy, [_bad(w) for w in tr])          # not part of the plan, and no new answer anywhere
    capsys.readouterr()
    out = idea.summary(cfg)
    lines = capsys.readouterr().out.splitlines()
    num = lambda v: "%+.3f (%+.3f, %+.3f) [%+.3f, %+.3f]" % (v["estimate"], *v["seed_interval"], *v["world_interval"])

    def block(tag, arm):                              # the three lines printed for one taught adapter of one model
        k = next(i for i, x in enumerate(lines) if x.startswith(f"  {tag}: verdict "))
        j = lines.index(f"    {arm}, seeds [0, 1, 2]", k)
        c = out["gates"][tag]["each_taught_adapter"][arm]
        assert lines[j + 1].startswith(f"      movable: choice among new answers, against format-only {num(c['movable'])}; "
                                       f"against a guess {num(c['own_choice_minus_guess'])}  -> ")
        assert lines[j + 2].startswith(f"      tracks evidence: evidence difference in new pairs, against format-only {num(c['evidence'])}; "
                                       f"its own {num(c['own_evidence_difference'])}  -> ")
        assert lines[j + 3] == f"      tracked number (new and worked, all worlds), against format-only {c['worked_rate_minus_format_only_all_worlds'][0]:+.3f}"
        return lines[j + 1].split("-> ")[1], lines[j + 2].split("-> ")[1], c

    # the headline: the model's verdict first, then the adapter listed first with its two gates
    assert any(x.startswith("  qwen: verdict not passed; first listed tweak-taught: movable PASS, tracks evidence not passed") for x in lines)
    assert any(x.startswith("  smol: verdict TWO MORE SEEDS (no adapter passes both gates and a gate is present in every seed: PLAN.md section 21); "
                            "first listed solver-taught: movable present in every seed, tracks evidence present in every seed") for x in lines)
    assert (out["gates"]["qwen"]["verdict"], out["gates"]["smol"]["verdict"]) == ("not passed", "two more seeds")
    mv, ev, c = block("qwen", "tweak-taught")
    assert (mv, ev) == ("PASS", "not passed") and (c["movable_status"], c["tracks_evidence_status"]) == ("pass", "not passed")
    assert c["evidence"]["world_interval"] == [0.0, 0.0]                      # an exact zero is printed as +0.000
    mv, ev, c = block("qwen", "solver-taught")
    assert (mv, ev) == ("not passed", "PASS") and (c["movable_status"], c["tracks_evidence_status"]) == ("not passed", "pass")
    assert c["movable"]["seed_interval"][0] < -0.5                            # a negative number is printed with three decimals
    mv, ev, c = block("smol", "solver-taught")
    assert mv == ev == c["movable_status"] == c["tracks_evidence_status"] == "present in every seed"
    for tag in idea.TAGS:
        fo = out["gates"][tag]["format_only"]
        assert (f"    format-only itself: choice against a guess {num(fo['choice_minus_guess'])}; evidence difference in new pairs "
                f"{num(fo['evidence_difference_new_pairs'])}") in lines
    # the reading outside the plan: its own kind, named under the tables, and its empty 'in new pairs' column is not a number
    assert out["not_planned"] == ["old__small_run"] and out["reached"]["trained"]["by_kind"]["old__small_run"]["readings"] == 1
    assert "readings that are not part of the plan (shown above, used by no contrast or gate): old__small_run" in lines
    rows = [x for x in lines if x.startswith("old__small_run")]
    assert len(rows) == 2 and all(x.rstrip().endswith("n/a") for x in rows)


def test_the_report_is_printed_before_the_summary_file_is_written(tmp_path, monkeypatch, capsys):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=4, per_cell=3, seeds=(0,))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    for arm in idea.ARMS:
        _write(cfg, dev, idea._name("qwen", arm, cfg.per_cell * CELLS, 0), [_good(w) for w in dev], [_bad(w) for w in tr])

    def held(path, text):                             # another program holds the summary file for good
        raise PermissionError(13, "held by another program")

    monkeypatch.setattr(idea, "_put", held)
    capsys.readouterr()
    with pytest.raises(PermissionError):
        idea.summary(cfg)
    text = capsys.readouterr().out
    assert "reference lines on the dev worlds" in text and "gates (trained side)" in text and "highest reference line reached" in text
    assert "NOT COMPLETE" in text and not list(cfg.root.glob("summary*.json"))


def test_put_waits_a_quarter_second_between_tries(tmp_path, monkeypatch):
    target, real, calls, naps = tmp_path / "reading.json", os.replace, [], []

    def held(src, dst):
        calls.append(dst)
        if len(calls) <= 2:
            raise PermissionError(13, "held by a scanner")
        return real(src, dst)

    monkeypatch.setattr(idea.os, "replace", held)
    monkeypatch.setattr(idea.time, "sleep", naps.append)
    idea._put(target, "whole")
    assert target.read_text(encoding="utf-8") == "whole" and naps == [0.25, 0.25]
    monkeypatch.setattr(idea.os, "replace", lambda src, dst: (_ for _ in ()).throw(PermissionError(13, "held for good")))
    naps.clear()
    with pytest.raises(PermissionError):
        idea._put(target, "never written")
    assert sum(naps) == pytest.approx(9.75)           # forty tries: about ten seconds of patience (PLAN.md section 20)


def test_a_world_file_with_extra_worlds_is_not_complete(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, quick=False, cal_pairs=20, dev_pairs=3, per_cell=6, small=None, seeds=(0,))
    assert idea._bad_worlds(cfg) == []
    dev = cfg.root / "worlds" / "dev.jsonl"
    whole = dev.read_bytes()
    dev.write_bytes(whole + b"\n".join(whole.split(b"\n")[:2]) + b"\n")       # the first twin pair a second time
    assert idea._bad_worlds(cfg) == ["dev.jsonl"]
    monkeypatch.setattr(worker, "generate", lambda *a, **k: pytest.fail("no reading from a dev file that is not the planned one"))
    with pytest.raises(AssertionError, match="dev.jsonl"):
        idea.run(cfg)
    idea.prep(cfg)                                    # prep makes the planned file again
    assert dev.read_bytes() == whole and idea._bad_worlds(cfg) == []


def test_a_rebuild_that_would_change_the_frozen_rules_is_refused(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, quick=False, cal_pairs=20, dev_pairs=3, per_cell=6, small=None, seeds=(0,))
    pre, pool = cfg.root / "prereg.json", cfg.root / "worlds" / "pool_s0.jsonl"
    old = json.loads(pre.read_text(encoding="utf-8"))
    cell = sorted(old["frozen"])[0]
    assert old["frozen"][cell]["tweak"] != "guess"
    old["frozen"][cell]["tweak"] = "guess"            # the freeze on disk names another rule than this code and these settings give
    pre.write_text(json.dumps(old), encoding="utf-8")
    before = pre.read_bytes()
    pool.unlink()
    with pytest.raises(AssertionError, match="came out differently"):
        idea.prep(cfg)
    assert pre.read_bytes() == before and not pool.exists()


def test_a_worker_that_fails_or_is_killed_raises_with_its_exit_code_and_its_own_message(monkeypatch):
    seen, codes = [], [-1073741819, 3221225477, 1, 0]

    class Done:
        def __init__(self, code):
            self.returncode, self.stdout, self.stderr = code, "TRAIN_INFO {}", "x" * 5000 + "\nRuntimeError: the GPU went away"

    monkeypatch.setattr(worker.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or Done(codes[len(seen) - 1]))
    for code in codes[:3]:                            # crashed natively (the code signed and unsigned), and an ordinary failure
        with pytest.raises(RuntimeError) as err:
            worker._run({"kind": "gen", "tag": "qwen"})
        msg = str(err.value)
        assert f"worker gen failed for qwen (exit code {code};" in msg and "killed or crashed natively" in msg
        assert msg.endswith("RuntimeError: the GPU went away") and len(msg) < 3300
    job = {"kind": "train", "tag": "smol"}
    worker._run(job)                                  # exit code 0: no error, and the output is kept for the caller
    assert job["_stdout"] == "TRAIN_INFO {}" and len(seen) == 4 and all(c[-3:-1] == ["-m", "precog.lm.worker"] for c in seen)


def test_passing_movable_alone_outranks_a_larger_estimate_that_passes_tracks_evidence_alone(tmp_path, monkeypatch):
    """The plant of the rank test above, but tweak-taught fails in one pair of four, so that its gain in choice is the
    SMALLER of the two estimates. It passes 'movable' and is still the adapter reported."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, shared = [_blind(dev, i) for i in N], [_shared(dev, i) for i in N]
    solver, copy, half = [sorted(W.solver(w))[0] for w in dev], [tuple(w["trials"][0]) for w in dev], [_bad(w) for w in tr]
    few = [(i // 2) % 4 == 0 for i in N]              # every fourth pair
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), blind if s < 2 else [blind[i] if few[i] else copy[i] for i in N], half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), [blind[i] if (i // 2) % 16 in (4, 5, 6, 7) else shared[i] for i in N], half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), solver if s < 2 else [blind[i] if few[i] else solver[i] for i in N], half)
    q = idea.summary(cfg)["gates"]["qwen"]
    L, O = q["each_taught_adapter"]["tweak-taught"], q["each_taught_adapter"]["solver-taught"]
    assert L["movable_pass"] and not L["tracks_evidence_pass"] and O["tracks_evidence_pass"] and not O["movable_pass"]
    assert 0.3 < L["movable"]["estimate"] < O["movable"]["estimate"] - 0.1
    assert q["taught_adapter"] == "tweak-taught" and q["movable"] == L["movable"] and q["movable_pass"] and not q["tracks_evidence_pass"]


# ---------------------------------------------------------------- added after the third check of 2026-11-21 (rules and tooling)
def test_gate_status_rule_branch_by_branch():
    """PLAN.md section 21 on hand-made readings: [estimate, low, high] over seeds and over twin pairs, each seed's own
    twin-pair interval, and the twin pairs behind each seed."""
    part = lambda seeds=(0.2, 0.1, 0.3), worlds=(0.2, 0.1, 0.3), each=((0.1, 0.3),) * 3, pairs=(200, 200, 200): {
        "by_seeds": list(seeds), "by_worlds": list(worlds), "per_seed_world": [list(x) for x in each], "per_seed_pairs": list(pairs)}
    S = idea._gate_status
    assert S([part(), part()], 3) == "pass"
    assert S([part(), part()], 2) == "pass" and S([part(), part()], 1) == "not passed"                 # two seeds at least
    wide = part(seeds=(0.2, -0.1, 0.5))               # over seeds the interval holds zero; every seed alone is clear
    assert S([wide, part()], 3) == S([part(), wide], 3) == S([wide, wide], 3) == "present in every seed"
    assert S([wide, part(each=((0.1, 0.3), (-0.01, 0.3), (0.1, 0.3)))], 3) == "not passed"             # one seed of one part is not clear
    assert S([part(each=((0.1, 0.3), (0.0, 0.3), (0.1, 0.3)), seeds=(0.2, -0.1, 0.5)), part()], 3) == "not passed"   # a bound of exactly zero is not above zero
    assert S([wide, part(worlds=(0.2, -0.05, 0.3))], 3) == "not passed"                                # the pooled twin-pair interval must be clear too
    assert S([part(worlds=(0.2, -0.05, 0.3)), part()], 3) == "not passed" and S([part(seeds=(0.2, 0.0, 0.3)), part(worlds=(0.2, -0.05, 0.3))], 3) == "not passed"
    assert S([part(), part(pairs=(200, 29, 200))], 3) == "not passed" and S([part(), part(pairs=(200, 30, 200))], 3) == "pass"      # the floor of 30 twin pairs
    assert S([wide, part(pairs=(29, 200, 200))], 3) == "not passed"
    none = part(seeds=(None, None, None), each=((None, None),) * 3)                                    # a seed without any new answer
    nan = float("nan")
    assert S([none, part()], 3) == "not passed" and S([part(seeds=(nan, nan, nan), each=((0.1, 0.3), (nan, nan), (0.1, 0.3))), part()], 3) == "not passed"


def test_an_adapter_with_something_on_both_gates_heads_the_report_and_sets_the_verdict(tmp_path, monkeypatch):
    """Three cases the headline once hid: the other adapter has a larger estimate and nothing; the other passes one gate and
    has nothing on the second; and on five seeds, where 'present in every seed' no longer leads anywhere."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    first, shared, half = [_first(dev, i) for i in N], [_shared(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    uneven = lambda s: [solver[i] if (i // 2) % 4 < (4, 2, 1, 2, 1)[s] else first[i] for i in N]       # there in every seed, three sizes
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), first, half)
        _write(cfg, dev, idea._name("smol", "R", n, s), first, half)
        # qwen: tweak-taught is the solver in two seeds and nothing in the third (the larger mean, plainly not passed)
        _write(cfg, dev, idea._name("qwen", "L", n, s), solver if s < 2 else first, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), uneven(s), half)
        # smol: tweak-taught gives both twins one action that works in both where there is one: it passes movable and has no
        # evidence difference at all
        _write(cfg, dev, idea._name("smol", "L", n, s), shared, half)
        _write(cfg, dev, idea._name("smol", "O", n, s), uneven(s), half)
    out = idea.summary(cfg)
    q, m = out["gates"]["qwen"], out["gates"]["smol"]
    L, O = q["each_taught_adapter"]["tweak-taught"], q["each_taught_adapter"]["solver-taught"]
    assert L["movable"]["estimate"] > O["movable"]["estimate"] + 0.03 and L["movable_status"] == L["tracks_evidence_status"] == "not passed"
    assert O["movable_status"] == O["tracks_evidence_status"] == "present in every seed"
    assert q["taught_adapter"] == "solver-taught" and q["movable_status"] == q["tracks_evidence_status"] == "present in every seed"
    assert q["verdict"] == "two more seeds"
    L, O = m["each_taught_adapter"]["tweak-taught"], m["each_taught_adapter"]["solver-taught"]
    assert (L["movable_status"], L["tracks_evidence_status"]) == ("pass", "not passed") and L["evidence"]["estimate"] == 0.0
    assert O["movable_status"] == O["tracks_evidence_status"] == "present in every seed"
    assert m["taught_adapter"] == "solver-taught" and m["verdict"] == "two more seeds"        # one gate passed and nothing on the other does not head the report
    # the second stage: the same answers plus seeds 3 and 4, read once on five seeds. Five seeds pin this effect down: the
    # interval over seeds clears zero and both gates pass
    cfg.seeds, cfg.label = (0, 1, 2, 3, 4), "_5seeds"
    for s in (3, 4):
        for tag in idea.TAGS:
            _write(cfg, dev, idea._name(tag, "R", n, s), first, half)
            _write(cfg, dev, idea._name(tag, "L", n, s), first, half)
            _write(cfg, dev, idea._name(tag, "O", n, s), uneven(s), half)
    five = idea.summary(cfg)
    g = five["gates"]["qwen"]
    assert g["seeds"] == [0, 1, 2, 3, 4] and len(g["movable"]["per_seed"]) == 5
    O = g["each_taught_adapter"]["solver-taught"]
    assert O["movable_status"] == O["tracks_evidence_status"] == "pass" and O["movable"]["seed_interval"][0] > 0.05
    assert g["verdict"] == five["gates"]["smol"]["verdict"] == "pass" and g["three_seed_verdict"] == "two more seeds" and g["five_seed_reading"] == "pass"
    assert (cfg.root / "summary_5seeds_partial.json").exists() and (cfg.root / "summary_partial.json").exists()    # the three-seed reading stays on disk
    assert json.loads((cfg.root / "summary_partial.json").read_text(encoding="utf-8"))["gates"]["qwen"]["verdict"] == "two more seeds"
    # five seeds where the effect is steady: a pass, with the t quantile for four degrees of freedom
    for s in range(5):
        _write(cfg, dev, idea._name("qwen", "O", n, s), [solver[i] if (i // 2) % 4 < (3, 3, 2, 3, 3)[s] else first[i] for i in N], half)
    g = idea.summary(cfg)["gates"]["qwen"]
    per = g["movable"]["per_seed"]
    assert g["verdict"] == "pass" and g["taught_adapter"] == "solver-taught"
    assert g["movable"]["seed_interval"][0] == pytest.approx(np.mean(per) - 2.776 * np.std(per, ddof=1) / 5 ** 0.5)


def test_the_second_stage_adds_seeds_and_keeps_every_earlier_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    assert idea.Cfg(False).seeds == (0, 1, 2) and idea.Cfg(False).label == "" and idea.Cfg(True).label == ""
    five = idea.Cfg(False, 5)
    assert five.seeds == (0, 1, 2, 3, 4) and five.label == "_5seeds" and len(idea.planned(five)) == 2 + 30 + 6
    cfg = idea.Cfg(False)
    cfg.cal_pairs, cfg.dev_pairs, cfg.per_cell, cfg.small = 20, 3, 6, None
    idea.prep(cfg)
    pre = cfg.root / "prereg.json"
    first = json.loads(pre.read_text(encoding="utf-8"))
    first["written"] = "2026-01-01 00:00:00"
    pre.write_text(json.dumps(first), encoding="utf-8")
    before = {f.name: f.read_bytes() for f in (cfg.root / "worlds").iterdir()}
    trains = []

    def fake_train(tag, examples, out_dir, seed, epochs, damage=None):
        trains.append(Path(out_dir).name)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        info = {"n_examples": len(examples), "seconds": 0.0, "peak_vram_gb": 0.0, "loss_first": 1.0, "loss_last": 0.5, "steps": 1}
        Path(out_dir, "adapter_model.safetensors").write_bytes(b"weights")
        Path(out_dir, "train_info.json").write_text(json.dumps(info), encoding="utf-8")
        return info
    monkeypatch.setattr(worker, "train", fake_train)
    monkeypatch.setattr(worker, "generate", lambda tag, questions, adapter=None, damage=None, max_new_tokens=300: ["Answer: nothing"] * len(questions))
    idea.run(cfg)
    assert len(trains) == 18
    sets = {f.name: f.read_bytes() for f in (cfg.root / "trainsets").iterdir()}
    cfg.seeds, cfg.label = (0, 1, 2, 3, 4), "_5seeds"
    with pytest.raises(AssertionError, match="pool_s3"):
        idea.run(cfg)                                 # the new seeds have no worlds yet: nothing is trained
    assert len(trains) == 18
    idea.prep(cfg)
    after = {f.name: f.read_bytes() for f in (cfg.root / "worlds").iterdir()}
    assert sorted(after) == ["dev.jsonl"] + [f"pool_s{s}.jsonl" for s in range(5)] and all(after[k] == v for k, v in before.items())
    now = json.loads(pre.read_text(encoding="utf-8"))
    assert now["written"] == "2026-01-01 00:00:00" and now["seeds"] == [0, 1, 2, 3, 4] and now["frozen"] == first["frozen"] and "worlds_rebuilt" in now
    pools = [{w["q"] for w in idea._jl(cfg.root / "worlds" / f"pool_s{s}.jsonl")} for s in range(5)]
    assert all(not (pools[a] & pools[b]) for a in range(5) for b in range(a))                  # every seed has its own training worlds
    idea.run(cfg)
    assert len(trains) == 18 + 12 and all(x.endswith(("__s3", "__s4")) for x in trains[18:])
    assert all((cfg.root / "trainsets" / k).read_bytes() == v for k, v in sets.items())        # the first three seeds' training sets are untouched
    out = idea.summary(cfg)
    assert out["missing"] == [] and (cfg.root / "summary_5seeds.json").exists() and not (cfg.root / "summary.json").exists()
    assert out["contrasts"][f"qwen {idea.ARMS['L']} minus {idea.ARMS['R']}, {6 * CELLS} examples"]["seeds"] == [0, 1, 2, 3, 4]
    # the command line: --seeds reaches all three commands and is refused where it makes no sense
    monkeypatch.setattr(sys, "argv", ["idea", "summary", "--seeds", "2"])
    with pytest.raises(SystemExit, match="second stage"):
        idea.main()
    monkeypatch.setattr(sys, "argv", ["idea", "summary", "--quick", "--seeds", "5"])
    with pytest.raises(SystemExit, match="not for --quick"):
        idea.main()


def test_a_gate_reads_one_set_of_seeds(tmp_path, monkeypatch):
    """Format-only's reading of the third seed is lost. The solver-taught adapter is the solver in seeds 0 and 1 and useless
    in seed 2. Its gate against format-only can only use seeds 0 and 1, and its own readings must use the same two."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    blind, solver, half = [_blind(dev, i) for i in N], [sorted(W.solver(w))[0] for w in dev], [_bad(w) for w in tr]
    for s in cfg.seeds:
        if s < 2:
            _write(cfg, dev, idea._name("qwen", "R", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), blind, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), solver if s < 2 else blind, half)
    out = idea.summary(cfg)
    g = out["gates"]["qwen"]
    assert g["taught_adapter"] == "solver-taught" and g["seeds"] == [0, 1]
    assert all(len(g[k]["per_seed"]) == 2 for k in ("movable", "own_choice_minus_guess", "evidence", "own_evidence_difference"))
    assert g["movable_pass"] and g["tracks_evidence_pass"] and g["verdict"] == "pass"
    own = out["own"][f"qwen {idea.ARMS['O']}, {n} examples"]                 # the table of own readings still shows all three seeds
    assert own["seeds"] == [0, 1, 2] and own["trained"]["choice_minus_guess"]["per_seed"][2] < 0 < own["trained"]["choice_minus_guess"]["per_seed"][0]


def test_a_world_file_cut_inside_a_line_is_noticed_and_healed(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, quick=False, cal_pairs=20, dev_pairs=3, per_cell=6, small=None, seeds=(0, 1))
    pool = cfg.root / "worlds" / "pool_s1.jsonl"
    whole = pool.read_bytes()
    lines = whole.split(b"\n")
    gens = []
    monkeypatch.setattr(worker, "generate", lambda tag, questions, adapter=None, damage=None, max_new_tokens=300: gens.append(tag) or ["Answer: nothing"] * len(questions))
    monkeypatch.setattr(worker, "train", lambda *a, **k: pytest.fail("no training may start"))
    for damaged in (whole[:-300],                                             # cut inside its last line: the number of lines is still right
                    b"\n".join(lines[:5] + [lines[5][:40]] + lines[6:])):     # one line cut short in the middle of the file
        pool.write_bytes(damaged)
        assert len([x for x in damaged.split(b"\n") if x.strip()]) == 6 * CELLS
        assert idea._bad_worlds(cfg) == ["pool_s1.jsonl"]
        with pytest.raises(AssertionError, match="pool_s1"):
            idea.run(cfg)                             # before any GPU work, not when the second seed is reached
        assert not gens
        idea.prep(cfg)                                # not "already done": the same worlds are made again
        assert pool.read_bytes() == whole and idea._bad_worlds(cfg) == []


def test_readings_outside_the_plan_enter_no_contrast_and_no_average(tmp_path, monkeypatch, capsys):
    cfg = _prep(tmp_path, monkeypatch, quick=False, cal_pairs=20, dev_pairs=10, per_cell=3, small=2, seeds=(0, 1))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, k, N = cfg.per_cell * CELLS, cfg.small * CELLS, range(len(dev))
    first, half = [_first(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    for tag in idea.TAGS:
        _write(cfg, dev, f"{tag}__base", first, half)
        for arm in idea.ARMS:
            _write(cfg, dev, idea._name(tag, arm, k, 0), first, half)
            for s in cfg.seeds:
                _write(cfg, dev, idea._name(tag, arm, n, s), first, half)
    before = idea.summary(cfg)
    assert before["missing"] == [] and before["not_planned"] == []
    extra = [idea._name("qwen", "L", k, 1), idea._name("qwen", "R", k, 1), idea._name("qwen", "L", n, 7)]
    for v in extra:                                   # a second seed at the small size, and a seed the plan does not have
        _write(cfg, dev, v, solver, half)
    capsys.readouterr()
    after = idea.summary(cfg)
    assert sorted(after["not_planned"]) == sorted(extra) and "used by no contrast or gate" in capsys.readouterr().out
    assert after["contrasts"] == before["contrasts"] and after["own"] == before["own"] and after["gates"] == before["gates"]
    for side in ("trained", "held_out"):
        kinds = after["reached"][side]["by_kind"]
        assert kinds[f"qwen__L__n{n}"] == before["reached"][side]["by_kind"][f"qwen__L__n{n}"]       # still two readings, the planned ones
        assert kinds[f"qwen__L__n{k}"] == before["reached"][side]["by_kind"][f"qwen__L__n{k}"]
        assert all(kinds[v]["readings"] == 1 for v in extra)                                         # each shown under its own name


def test_a_cut_read_file_is_named_in_the_error(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=10, per_cell=3, seeds=(0,))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    _write(cfg, dev, "qwen__base", [_first(dev, i) for i in range(len(dev))], [_bad(w) for w in tr])
    f = cfg.root / "reads" / "qwen__base.json"
    f.write_bytes(f.read_bytes()[:200])               # for example a copy from the other machine that was interrupted
    with pytest.raises(SystemExit, match="qwen__base.json"):
        idea.summary(cfg)
    f.write_bytes(b"")
    with pytest.raises(SystemExit, match="qwen__base.json"):
        idea.summary(cfg)


def test_put_also_waits_when_the_temporary_file_is_held(tmp_path, monkeypatch):
    target, calls, naps = tmp_path / "x.json", [], []
    target.write_text("old", encoding="utf-8")
    real = Path.write_text

    def held_twice(self, *a, **k):                    # another program holds x.json.tmp for the first two tries
        calls.append(self.name)
        if len(calls) <= 2:
            raise PermissionError(13, "held by a scanner")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "write_text", held_twice)
    monkeypatch.setattr(idea.time, "sleep", naps.append)
    idea._put(target, "new")
    monkeypatch.undo()
    assert target.read_text(encoding="utf-8") == "new" and calls == ["x.json.tmp"] * 3 and naps == [0.25, 0.25]
    assert not (tmp_path / "x.json.tmp").exists()


# ---------------------------------------------------------------- added after the final check of 2026-11-21
# ---------------------------------------------------------------- added after the mutation check of the fifth pass (2026-11-21)
def test_the_floor_of_twin_pairs_holds_for_either_part_of_a_gate():
    """The floor of 30 twin pairs is asked of the contrast against format-only as much as of the adapter's own reading,
    in any seed, and it comes before 'present in every seed' as well as before 'pass'."""
    part = lambda pairs=(200, 200, 200), seeds=(0.2, 0.1, 0.3): {
        "by_seeds": list(seeds), "by_worlds": [0.2, 0.1, 0.3], "per_seed_world": [[0.1, 0.3]] * 3, "per_seed_pairs": list(pairs)}
    S, wide = idea._gate_status, part(seeds=(0.2, -0.1, 0.5))
    assert S([part(), part()], 3) == "pass" and S([wide, part()], 3) == S([part(), wide], 3) == "present in every seed"
    for short in ((29, 200, 200), (200, 29, 200), (200, 200, 29)):
        assert S([part(pairs=short), part()], 3) == S([part(), part(pairs=short)], 3) == "not passed"
        assert S([part(pairs=short), wide], 3) == S([wide, part(pairs=short)], 3) == "not passed"
    assert S([part(pairs=(30, 30, 30)), part(pairs=(30, 30, 30))], 3) == "pass"
    assert S([wide, part()], 1) == "not passed"       # one seed: 'present in every seed' is not given either


def test_present_in_every_seed_on_more_than_three_seeds_is_not_passed(tmp_path, monkeypatch):
    """The second stage has two outcomes. One uneven effect is read on three, four and five seeds: every time it is 'present
    in every seed' on both gates (the interval over seeds holds zero), and only the three-seed reading asks for two more seeds."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2, 3, 4))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    first, half = [_first(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    for s in range(5):                                # the solver in every pair in the first seed, in three pairs of sixteen in the others
        _write(cfg, dev, idea._name("qwen", "R", n, s), first, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), first, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), [solver[i] if (i // 2) % 16 < (16, 3, 3, 3, 3)[s] else first[i] for i in N], half)
    for seeds, label in (((0, 1, 2), ""), ((0, 1, 2, 3), "_4seeds"), ((0, 1, 2, 3, 4), "_5seeds")):
        cfg.seeds, cfg.label = seeds, label
        out = idea.summary(cfg)
        g = out["gates"]["qwen"]
        O = g["each_taught_adapter"]["solver-taught"]
        assert g["seeds"] == list(seeds) and g["taught_adapter"] == "solver-taught" and len(out["not_planned"]) == 3 * (5 - len(seeds))
        for part in ("movable", "own_choice_minus_guess", "evidence", "own_evidence_difference"):
            assert len(O[part]["per_seed"]) == len(seeds) and O[part]["seed_interval"][0] < 0 < O[part]["world_interval"][0]
            assert all(lo > 0 for lo, _ in O[part]["per_seed_world_interval"])
        assert O["movable_status"] == O["tracks_evidence_status"] == "present in every seed"
        assert g["verdict"] == ("two more seeds" if len(seeds) == 3 else "not passed")
        assert (cfg.root / f"summary{label}_partial.json").exists()
    assert json.loads((cfg.root / "summary_partial.json").read_text(encoding="utf-8"))["gates"]["qwen"]["verdict"] == "two more seeds"


def test_a_pass_stands_when_the_other_adapter_is_only_present(tmp_path, monkeypatch):
    """Solver-taught passes both gates. Tweak-taught shows the same effect in uneven sizes: present in every seed on both
    gates. The model's verdict is the pass, not two more seeds."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    first, half = [_first(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), first, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), [solver[i] if (i // 2) % 4 < (4, 2, 1)[s] else first[i] for i in N], half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), solver, half)
    g = idea.summary(cfg)["gates"]["qwen"]
    L, O = g["each_taught_adapter"]["tweak-taught"], g["each_taught_adapter"]["solver-taught"]
    assert L["movable_status"] == L["tracks_evidence_status"] == "present in every seed"
    assert O["movable_status"] == O["tracks_evidence_status"] == "pass"
    assert g["verdict"] == "pass" and g["taught_adapter"] == "solver-taught" and g["movable_pass"] and g["tracks_evidence_pass"]


def test_one_present_gate_asks_for_two_more_seeds_and_a_passed_gate_is_listed_first(tmp_path, monkeypatch):
    """Tweak-taught gives both twins one action that works in both where there is one, in every pair in the first seed and
    in three pairs of eight in the others: movable is present in every seed and there is no evidence difference at all.
    Solver-taught uses the outcomes in one pair of four and fails everywhere else: it passes tracks evidence and chooses
    no better than a guess. No adapter passes both gates and one gate is present in every seed: two more seeds. The adapter
    listed first is the one with a passed gate (both gates together count before movable does)."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    first, shared, blind, half = [_first(dev, i) for i in N], [_shared(dev, i) for i in N], [_blind(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "R", n, s), first, half)
        _write(cfg, dev, idea._name("qwen", "L", n, s), [shared[i] if (i // 2) % 8 < (8, 3, 3)[s] else first[i] for i in N], half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), [solver[i] if (i // 2) % 4 == 0 else blind[i] for i in N], half)
    g = idea.summary(cfg)["gates"]["qwen"]
    L, O = g["each_taught_adapter"]["tweak-taught"], g["each_taught_adapter"]["solver-taught"]
    assert (L["movable_status"], L["tracks_evidence_status"]) == ("present in every seed", "not passed") and L["evidence"]["estimate"] == 0.0
    assert (O["movable_status"], O["tracks_evidence_status"]) == ("not passed", "pass") and O["movable"]["estimate"] < 0 < L["movable"]["estimate"]
    assert g["verdict"] == "two more seeds"
    assert g["taught_adapter"] == "solver-taught" and g["tracks_evidence_pass"] and not g["movable_pass"]


def test_one_seed_of_format_only_passes_nothing_however_many_seeds_the_adapter_has(tmp_path, monkeypatch):
    """Format-only was read at seed 0 only; the solver-taught adapter is the solver at all three seeds. Its gates read the
    one seed both have: no interval over seeds, so nothing passes and nothing is 'present in every seed'."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=40, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    first, half = [_first(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    _write(cfg, dev, idea._name("qwen", "R", n, 0), first, half)
    for s in cfg.seeds:
        _write(cfg, dev, idea._name("qwen", "L", n, s), first, half)
        _write(cfg, dev, idea._name("qwen", "O", n, s), solver, half)
    out = idea.summary(cfg)
    g = out["gates"]["qwen"]
    assert g["taught_adapter"] == "solver-taught" and g["seeds"] == [0] and g["note"]
    for part in ("movable", "own_choice_minus_guess", "evidence", "own_evidence_difference"):       # clear in the one seed there is
        assert g[part]["world_interval"][0] > 0.5 and g[part]["per_seed_world_interval"][0][0] > 0.5 and g[part]["seed_interval"] == [None, None]
    assert g["movable_status"] == g["tracks_evidence_status"] == "not passed" and g["verdict"] == "not passed"
    assert out["own"][f"qwen {idea.ARMS['O']}, {n} examples"]["seeds"] == [0, 1, 2]


def test_the_seeds_option_reaches_every_command_and_labels_the_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    assert [idea.Cfg(False, k).label for k in (3, 4, 5)] == ["", "_4seeds", "_5seeds"]         # more than three seeds: a file of its own
    assert idea.Cfg(False, 4).seeds == (0, 1, 2, 3) and idea.Cfg(False, 3).seeds == (0, 1, 2)
    seen = []
    monkeypatch.setattr(idea, "prep", lambda cfg: seen.append(("prep", cfg.quick, cfg.seeds, cfg.label)))
    monkeypatch.setattr(idea, "run", lambda cfg, drop_adapters=False: seen.append(("run", cfg.quick, cfg.seeds, cfg.label)))
    monkeypatch.setattr(idea, "summary", lambda cfg: seen.append(("summary", cfg.quick, cfg.seeds, cfg.label)) or {"missing": []})
    for cmd in ("prep", "run", "summary"):
        for extra in (["--seeds", "5"], []):
            monkeypatch.setattr(sys, "argv", ["idea", cmd] + extra)
            idea.main()
    assert seen == [(cmd, False, seeds, label) for cmd in ("prep", "run", "summary") for seeds, label in (((0, 1, 2, 3, 4), "_5seeds"), ((0, 1, 2), ""))]
    for argv in (["prep", "--quick", "--seeds", "5"], ["run", "--seeds", "2"], ["summary", "--quick", "--seeds", "3"]):
        monkeypatch.setattr(sys, "argv", ["idea"] + argv)
        with pytest.raises(SystemExit, match="--seeds"):
            idea.main()
    assert len(seen) == 6                             # a refused command line starts nothing


def test_a_file_that_is_not_text_is_named_or_made_again(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch, quick=False, cal_pairs=20, dev_pairs=3, per_cell=6, small=None, seeds=(0,))
    (cfg.root / "reads" / "qwen__base.json").write_bytes(b'{"dev": ["\xff\xfe"], "half": []}')       # bytes that are not UTF-8
    with pytest.raises(SystemExit, match="qwen__base.json"):
        idea.summary(cfg)
    pool = cfg.root / "worlds" / "pool_s0.jsonl"
    whole = pool.read_bytes()
    pool.write_bytes(whole[:50] + b"\xff" + whole[51:])
    assert idea._bad_worlds(cfg) == ["pool_s0.jsonl"]
    idea.prep(cfg)                                    # the same worlds are made again
    assert pool.read_bytes() == whole and idea._bad_worlds(cfg) == []


# ---------------------------------------------------------------- added after the sixth check of 2026-11-21 (the kept verdict)
def test_a_model_outside_the_second_stage_keeps_its_three_seed_verdict(tmp_path, monkeypatch, capsys):
    """PLAN.md section 21: the second stage is only for a model whose three-seed verdict is "two more seeds". The five-seed
    summary reads both models, so for the other model it must hand back the three-seed verdict, not a second reading."""
    cfg = _prep(tmp_path, monkeypatch, cal_pairs=20, dev_pairs=60, per_cell=3, seeds=(0, 1, 2))
    dev = _dev(cfg)
    tr = [w for w in dev if w["side"] == "trained"]
    n, N = cfg.per_cell * CELLS, range(len(dev))
    first, half = [_first(dev, i) for i in N], [_bad(w) for w in tr]
    solver = [sorted(W.solver(w))[0] for w in dev]
    part = lambda k: [solver[i] if (i // 2) % 4 < k else first[i] for i in N]      # the solver in k of every four twin pairs

    def plant(tag, ks):
        for s, k in enumerate(ks):
            _write(cfg, dev, idea._name(tag, "R", n, s), first, half)
            _write(cfg, dev, idea._name(tag, "L", n, s), first, half)
            _write(cfg, dev, idea._name(tag, "O", n, s), part(k), half)

    def read(seeds):
        cfg.seeds, cfg.label = seeds, "" if len(seeds) <= 3 else f"_{len(seeds)}seeds"
        capsys.readouterr()
        gates = idea.summary(cfg)["gates"]
        return gates, [x for x in capsys.readouterr().out.splitlines() if ": verdict " in x]
    three, five = (0, 1, 2), (0, 1, 2, 3, 4)
    plant("qwen", (4, 2, 1, 2, 1))        # there in every seed, three sizes: "two more seeds"
    plant("smol", (0, 2, 2, 2, 2))        # nothing in the first seed: "not passed" on three seeds, steady enough on five
    g3, _ = read(three)
    assert (g3["qwen"]["verdict"], g3["smol"]["verdict"]) == ("two more seeds", "not passed")
    g5, lines = read(five)
    O = g5["smol"]["each_taught_adapter"]["solver-taught"]
    assert O["movable_pass"] and O["tracks_evidence_pass"] and O["seeds"] == [0, 1, 2, 3, 4]        # five seeds alone would pass
    assert g5["smol"]["three_seed_verdict"] == "not passed" and g5["smol"]["five_seed_reading"] == "pass"
    assert g5["smol"]["verdict"] == "not passed"                                                    # and the model keeps its verdict
    assert g5["qwen"]["three_seed_verdict"] == "two more seeds" and g5["qwen"]["verdict"] == g5["qwen"]["five_seed_reading"]
    assert g5["qwen"]["verdict"] in ("pass", "not passed")
    smol = next(x for x in lines if x.startswith("  smol: verdict "))
    assert smol.startswith("  smol: verdict not passed (kept from three seeds") and "would read 'pass'" in smol
    assert "kept from three seeds" not in next(x for x in lines if x.startswith("  qwen: verdict "))
    # the other way round: passed on three seeds, and seeds 3 and 4 show nothing
    plant("smol", (2, 2, 2, 0, 0))
    g3, _ = read(three)
    assert g3["smol"]["verdict"] == "pass"
    g5, lines = read(five)
    O = g5["smol"]["each_taught_adapter"]["solver-taught"]
    assert not O["movable_pass"] and g5["smol"]["five_seed_reading"] == "not passed"
    assert g5["smol"]["three_seed_verdict"] == "pass" and g5["smol"]["verdict"] == "pass"
    assert next(x for x in lines if x.startswith("  smol: verdict ")).startswith("  smol: verdict PASS (a taught adapter passes both gates) (kept from three seeds")
    # a three-seed reading carries none of this
    g3, lines = read(three)
    assert "three_seed_verdict" not in g3["smol"] and "five_seed_reading" not in g3["smol"] and not any("kept from" in x for x in lines)
