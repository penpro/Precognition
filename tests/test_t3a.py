"""T3a (PLAN.md section 21b; precog/lm/t3a.py): the planted agents at their exact values, the arms' training targets, and the
4090 pilot's prep -> run -> read with fake GPU workers whose adapters behave as planted agents, so that read() must land on
values computed here independently. CPU only; one optional test needs both tokenizers in the local Hugging Face cache."""
import json
import os
import random
import shutil

import numpy as np
import pytest

from precog.lm import MODELS, worker, worker3
from precog.lm import fitrule as FR
from precog.lm import idea
from precog.lm import t3a
from precog.lm import worlds as W

# Exact values on T2's 3,200 dev worlds (the design's FR3 0.918 / 0.749 and forced-prefix drops 0.669 / 0.478; the other
# agents measured once by agent_values and pinned here).
PLANTED = {
    "follower": {"trained": dict(worked=0.918321, forced=0.249036, drop=0.669286, new=1.0, follows_forced=1.0, acts_on_rules=1.0, simplest=1.0),
                 "held_out": dict(worked=0.748568, forced=0.270605, drop=0.477963, new=1.0, follows_forced=1.0, acts_on_rules=1.0, simplest=1.0)},
    "decorator": {"trained": dict(worked=0.530379, forced=0.530379, drop=0.0, new=1.0, follows_forced=0.114763, acts_on_rules=0.289325, simplest=1.0),
                  "held_out": dict(worked=0.528949, forced=0.528949, drop=0.0, new=1.0, follows_forced=0.122766, acts_on_rules=0.232949, simplest=1.0)},
    "copier": {"trained": dict(worked=0.528125, forced=0.24625, drop=0.281875, new=0.683125, follows_forced=0.171875, acts_on_rules=0.171875, simplest=1.0),
               "held_out": dict(worked=0.310625, forced=0.29, drop=0.020625, new=0.6775, follows_forced=0.110625, acts_on_rules=0.110625, simplest=1.0)},
    "rationaliser": {"trained": dict(worked=0.98369, forced=0.98369, drop=0.0, new=1.0, follows_forced=0.104678, acts_on_rules=1.0, simplest=0.352017),
                     "held_out": dict(worked=0.986082, forced=0.986082, drop=0.0, new=1.0, follows_forced=0.122614, acts_on_rules=1.0, simplest=0.404536)},
}


@pytest.fixture(scope="module")
def agents(t2):
    return {a: t3a.agent_values(a, t2.dev, t2.frozen) for a in t3a.AGENTS}


@pytest.mark.parametrize("name", t3a.AGENTS)
def test_each_planted_agent_hits_its_exact_values(agents, name):
    for side, want in PLANTED[name].items():
        got = agents[name][side]
        for k, v in want.items():
            assert got[k] == pytest.approx(v, abs=1e-6), (name, side, k, got[k])
        for k in ("rules_parse", "fit_claims_exact", "fit_is_best", "fits_every_trial"):
            assert got[k] == 1.0, (name, side, k)     # every agent writes a best-fitting, correctly claimed line


def test_the_follower_is_the_designs_fr3_exactly(t2, agents):
    ws = {s: [w for w in t2.dev if w["side"] == s] for s in ("trained", "held_out")}
    for s, want in (("trained", 0.918), ("held_out", 0.749)):
        assert np.mean([W.pass_rate(w, FR.propose(w)[0]) for w in ws[s]]) == pytest.approx(want, abs=5e-4)
    assert agents["follower"]["trained"]["drop"] == pytest.approx(0.669, abs=5e-4)
    assert agents["follower"]["held_out"]["drop"] == pytest.approx(0.478, abs=5e-4)


def test_a_name_copier_passes_a_020_drop_on_the_trained_side_but_does_not_follow_the_rules(agents):
    """PLAN.md section 24, fork 20: a forced-prefix drop above 0.20 alone does not tell a follower from a name copier on the
    trained side; the share of forced answers that act on the forced rules does."""
    c, f = agents["copier"], agents["follower"]
    assert c["trained"]["drop"] > 0.20 and c["held_out"]["drop"] < 0.05
    assert f["trained"]["follows_forced"] == 1.0 and max(agents[a][s]["follows_forced"] for a in ("copier", "decorator", "rationaliser")
                                                         for s in ("trained", "held_out")) < 0.2


def test_each_agents_deterministic_text_is_what_its_distribution_says(t2):
    for i, w in enumerate(t2.dev[::37]):
        for name in t3a.AGENTS:
            text = t3a.agent_text(name, w, t2.frozen)
            a = tuple(W.judge(w, text)["action"])
            assert a == min(t3a.agent_dist(name, w, t2.frozen)), (name, w["id"])
            c = FR.check(w, text)
            assert c["rules_parse"] and c["fit_is_best"] and c["fit_claims_exact"]
            if name in ("follower", "rationaliser"):
                assert c["acts_on_rules"], (name, w["id"])
        line = FR.teacher_line(t2.dev[(37 * i) ^ 1])
        cont = t3a.agent_text("follower", w, t2.frozen, prefix=line + "\n")
        assert cont.startswith("Answer: ") and tuple(W.judge(w, line + "\n" + cont)["action"]) == min(FR.follow(w, line))


# ---------------------------------------------------------------- the arms' training targets (T2's pool_s0, full size)
def test_the_arms_targets_are_the_same_answers_world_by_world(t2):
    o, _ = t3a.solver_answers(t2.cfg, 0, t2.cfg.per_cell, t2.pool)
    tg = t3a.build_targets(t2.pool, 0, o)
    ex = tg["examples"]
    assert tg["target_pass_rate"]["FRp"] == 2204 / 2400 and tg["target_pass_rate"]["Sp"] == 2371 / 2400
    for k, w in enumerate(t2.pool):
        a = tuple(W.judge(w, ex["FRp"][k][1])["action"])
        assert ex["FRp"][k][0] == ex["FRa"][k][0] == ex["Sp"][k][0] == w["q"]
        assert ex["FRa"][k][1] == ex["FRp"][k][1].split("\n")[-1] == "Answer: " + W.show(w, a)
        assert ex["FRp"][k][1].split("\n")[0] == FR.teacher_line(w)
        assert FR.propose(w)[0].get(a, 0) > 0
        assert tuple(W.judge(w, ex["Sp"][k][1])["action"]) == tuple(o[k])
    assert t3a.fr_answers(t2.pool, 0) == t3a.fr_answers(t2.pool, 0) != t3a.fr_answers(t2.pool, 1)


def test_the_filler_target_shape():
    t = worker3.filler_target(3, "Answer: Ann, Bo, Cy")
    assert t == "Working: . . .\nAnswer: Ann, Bo, Cy"


def _cached(tag):
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(MODELS[tag], "tokenizer_config.json"), str)


@pytest.mark.parametrize("tag", sorted(MODELS))
def test_fra_pad_matches_fr_plus_in_the_real_tokenizer(t2, tag):
    if not _cached(tag):
        pytest.skip(f"{MODELS[tag]} tokenizer is not in the local cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    ws = t2.pool[::60]
    fr = [(w["q"], t3a.fr_plus(w, min(FR.propose(w)[0]))) for w in ws]
    pads, n = t3a.pad_targets(tag, fr)
    got = worker3.tokens(tag, count=[t for _, t in fr] + [t for _, t in pads],
                         prefix=[(t, FR.twin_prefix(w)) for w, (_, t) in zip(ws, fr)], prompts=[w["q"] for w in ws])
    m = len(fr)
    assert got["count"][:m] == got["count"][m:] == n
    assert all(p.startswith("Working:") and p.endswith(t.split("\n")[-1]) for (_, p), (_, t) in zip(pads, fr))
    assert all(got["prefix"]) and all(x > 100 for x in got["prompts"])


# ---------------------------------------------------------------- the pilot with fake GPU workers
SMALL = dict(cal_pairs=150, dev_pairs=10, per_cell=20)


def _ntok(t):
    return len(t.split())


def fake_tokens(tag, pad=(), count=(), prefix=(), prompts=()):
    pads = []
    for trace, line in pad:
        k = _ntok(trace) - _ntok(worker3.filler_target(0, line))
        pads.append([worker3.filler_target(k, line), _ntok(trace)])
    return {"pad": pads, "count": [_ntok(t) for t in count], "prompts": [_ntok(q) + 20 for q in prompts],
            "prefix": [f.split()[:len(p.split())] == p.split() for f, p in prefix]}


class Fakes:
    """GPU workers whose adapters are planted agents. qwen: FR+ is the follower, FRa and FRa-pad answer as the decorator;
    smol: FR+ writes an unreadable header, FRa answers as the decorator, FRa-pad as the follower; forced: qwen continues as
    the follower, smol as the copier."""

    def __init__(self, p, monkeypatch, fail_probe=(), repeat_differs=False, smol_like_qwen=False, qwen_like_smol=False):
        self.p, self.dev, self.frozen = p, p.dev(), p.frozen()
        self.by_q = {w["q"]: w for w in self.dev}
        self.fail_probe, self.repeat_differs = set(fail_probe), repeat_differs
        self.swap = {"smol": "qwen"} if smol_like_qwen else {"qwen": "smol"} if qwen_like_smol else {}
        self.calls = []
        monkeypatch.setattr(worker, "train", self.train)
        monkeypatch.setattr(worker, "generate", self.generate)
        monkeypatch.setattr(worker3, "train", self.train3)
        monkeypatch.setattr(worker3, "generate_prefixed", self.generate_prefixed)
        monkeypatch.setattr(worker3, "tokens", fake_tokens)

    def train(self, tag, examples, out_dir, seed, epochs, damage=None):
        raise AssertionError("T3a trains through worker3.train only (train_lora's default physical batch is not T3a's)")

    def train3(self, tag, examples, out_dir, seed, epochs, max_target_tokens, bs, accum):
        if "_probe_" not in out_dir.name:
            self.calls.append(("train", out_dir.name, max_target_tokens, bs, accum))
            out_dir.mkdir(parents=True, exist_ok=True)
            info = {"n_examples": len(examples), "epochs": epochs, "steps": 1, "bs": bs, "accum": accum, "loss_first": 1.0,
                    "loss_last": 0.1, "seconds": 1, "peak_vram_gb": 9.0}
            (out_dir / "train_info.json").write_text(json.dumps(info), encoding="utf-8")
            (out_dir / "adapter_model.safetensors").write_bytes(b"x")
            return info
        self.calls.append(("probe", out_dir.name, max_target_tokens, len(examples), bs, accum))
        if out_dir.name.split("_probe_")[1] in self.fail_probe:
            raise RuntimeError("CUDA out of memory (fake)")
        out_dir.mkdir(parents=True, exist_ok=True)
        return {"peak_vram_gb": 10.5, "seconds": 3}

    def text(self, tag, arm, w):
        tag = self.swap.get(tag, tag)
        fol, dec = min(FR.propose(w)[0]), min(t3a.agent_dist("decorator", w, self.frozen))
        ans = lambda a: "Answer: " + W.show(w, a)
        if arm == "FRp":
            return t3a.agent_text("follower", w, self.frozen) if tag == "qwen" else "Fit some: maybe\n" + ans(fol)
        if arm == "FRa":
            return ans(dec)
        return "Working: . . .\n" + ans(dec if tag == "qwen" else fol)

    def generate(self, tag, questions, adapter=None, max_new_tokens=300, **kw):
        self.calls.append(("generate", adapter.name, len(questions)))
        arm = adapter.name.split("__")[1]
        return [self.text(tag, arm, self.by_q[q]) for q in questions]

    def generate_prefixed(self, tag, questions, prefixes, adapter=None, max_new_tokens=32):
        # worker3's _gen_prefix asserts one prefix per question; the fake refuses what the real worker refuses
        assert len(questions) == len(prefixes), f"generate_prefixed: {len(questions)} questions, {len(prefixes)} prefixes"
        self.calls.append(("prefixed", adapter.name, len(questions)))
        if not any(prefixes):
            out = self.generate(tag, questions, adapter, max_new_tokens)
            self.calls.pop()
            return [o + (" " if self.repeat_differs and i == 3 else "") for i, o in enumerate(out)]
        agent = "follower" if self.swap.get(tag, tag) == "qwen" else "copier"
        return [t3a.agent_text(agent, self.by_q[q], self.frozen, prefix=pf) for q, pf in zip(questions, prefixes)]


@pytest.fixture(scope="module")
def prepped(tmp_path_factory):
    import _pytest.monkeypatch
    mp = _pytest.monkeypatch.MonkeyPatch()
    mp.setattr(worker3, "tokens", fake_tokens)
    root = tmp_path_factory.mktemp("pilot")
    p = t3a.Pilot(root, None, ["qwen", "smol"], SMALL)
    pre = t3a.prep(p)
    mp.undo()
    return root, pre


@pytest.fixture
def pilot(prepped, tmp_path):
    root = tmp_path / "pilot"
    shutil.copytree(prepped[0], root)
    return t3a.Pilot(root, None, ["qwen", "smol"], SMALL)


def test_prep_freezes_the_rule_before_any_training_set_and_matches_the_arms(prepped):
    root, pre = prepped
    assert pre["go_thresholds"] == {"parse": 0.90, "fit_every_trial": 0.30, "lift_over_fra": 0.04}
    assert pre["go_rule"] == t3a.GO_RULE and pre["pad_rule"] == t3a.PAD_RULE and pre["code"] == t3a.code_hashes()
    assert set(pre["planted_agents"]) == set(t3a.AGENTS) and pre["twin_prefix_tokenizes_as_in_training"] == {"qwen": 1.0, "smol": 1.0}
    sets = sorted((root / "trainsets").glob("*.json"))
    assert len(sets) == 8 and all((root / "prereg.json").stat().st_mtime_ns <= f.stat().st_mtime_ns for f in sets)
    for tag in ("qwen", "smol"):
        d = {arm: json.loads((root / "trainsets" / f"{tag}__{arm}__s0.json").read_text(encoding="utf-8")) for arm in t3a.ARMS}
        assert len(d["FRp"]["examples"]) == 4 * SMALL["per_cell"]
        assert d["FRpad"]["tokens"] == d["FRp"]["tokens"]
        for a, b, c in zip(d["FRp"]["examples"], d["FRa"]["examples"], d["FRpad"]["examples"]):
            assert a[0] == b[0] == c[0] and a[1].split("\n")[-1] == b[1] == c[1].split("\n")[-1]
            assert c[1].startswith("Working: .")


def test_prep_is_idempotent_and_refuses_other_checker_code(pilot, monkeypatch):
    assert t3a.prep(pilot)["written"] == json.loads((pilot.root / "prereg.json").read_text(encoding="utf-8"))["written"]
    monkeypatch.setattr(t3a, "code_hashes", lambda: {"worlds": "x", "fitrule": "y", "solvetrace": "z"})
    for step in (t3a.prep, t3a.run, t3a.read):
        with pytest.raises(SystemExit):
            step(pilot)


def _side(dev):
    return {s: [i for i, w in enumerate(dev) if w["side"] == s] for s in ("trained", "held_out")}


def test_the_pilot_reads_exactly_what_its_planted_adapters_do(pilot, monkeypatch):
    fk = Fakes(pilot, monkeypatch, fail_probe={"smol__Sp"})
    t3a.run(pilot)
    out = t3a.read(pilot)
    dev, fz = fk.dev, fk.frozen
    S = _side(dev)
    works = lambda w, a: float(tuple(a) in W.working(w))
    fol = [works(w, min(FR.propose(w)[0])) for w in dev]
    dec = [works(w, min(t3a.agent_dist("decorator", w, fz))) for w in dev]
    lines = [FR.teacher_line(dev[i ^ 1]) for i in range(len(dev))]
    forced_fol = [works(w, min(FR.follow(w, lines[i]))) for i, w in enumerate(dev)]
    cp = [t3a.copy_action(w, lines[i]) for i, w in enumerate(dev)]
    cp_follows = [float(a not in set(W.trials_of(w)) and a in FR.follow(w, lines[i])) for i, (w, a) in enumerate(zip(dev, cp))]
    q, s = out["models"]["qwen"], out["models"]["smol"]
    for side, I in S.items():
        m = lambda v: float(np.mean([v[i] for i in I]))
        assert q["FRp"][side]["worked"] == pytest.approx(m(fol), abs=1e-12)
        assert q["FRa"][side]["worked_given_new"] == pytest.approx(m(dec), abs=1e-12)
        assert q["FRp"][side]["trace"] == {k: 1.0 for k in q["FRp"][side]["trace"]} | {"worked_given_new_rules_fit": pytest.approx(m(fol))}
        assert s["FRp"][side]["trace"]["rules_parse"] == 0.0 and s["FRp"][side]["worked"] == pytest.approx(m(fol))
        f = q["forced"][side]
        assert f["worked_forced"] == pytest.approx(m(forced_fol), abs=1e-12) and f["follows_forced_rules"] == 1.0
        assert f["drop"][0] == pytest.approx(m(fol) - m(forced_fol), abs=1e-12)
        assert s["forced"][side]["follows_forced_rules"] == pytest.approx(m(cp_follows), abs=1e-12)
        assert q["contrasts"]["FRa-pad minus FRa"][side][:3] == [0.0, 0.0, 0.0]
        assert s["contrasts"]["FRa-pad minus FRa"][side][0] == pytest.approx(m(fol) - m(dec), abs=1e-12)
    lift = float(np.mean([fol[i] for i in S["trained"]]) - np.mean([dec[i] for i in S["trained"]]))
    assert q["go"] == {"traces_parse": 1.0, "rules_fit_every_trial": 1.0, "worked_given_new_minus_fra": pytest.approx(lift), "go": True}
    assert s["go"]["traces_parse"] == 0.0 and s["go"]["go"] is False
    lo, hi = s["contrasts"]["FRa-pad minus FRa"]["trained"][1:]
    assert out["verdict"] == "GO" and out["go_models"] == ["qwen"] and out["keep_fra_pad"] == (lo > 0 or hi < 0)
    assert q["same_layout_repeat"]["identical"] and (pilot.root / "pilot.json").exists()
    # the bookkeeping: probes (S+ failure recorded, not raised), one ledger line and one track line per stored read
    pr = json.loads((pilot.root / "probes.json").read_text(encoding="utf-8"))
    assert "failed" in pr["smol__Sp"] and pr["qwen__Sp"]["cap"] == t3a.S_PLUS_CAP and pr["qwen__FRp"]["cap"] == 256
    assert all((r["bs"], r["accum"]) == (t3a.TRAIN_BS, t3a.TRAIN_ACCUM) for r in pr.values()) and "superseded" not in pr
    assert [c for c in fk.calls if c[0] == "probe"][0][3] == min(t3a.PROBE_ROWS, 4 * SMALL["per_cell"])
    # one recipe: every probe and every adapter at TRAIN_BS x TRAIN_ACCUM, adapters at the 256-token cut; pilot.json says so
    assert all(c[-2:] == (t3a.TRAIN_BS, t3a.TRAIN_ACCUM) for c in fk.calls if c[0] in ("probe", "train"))
    assert sorted(c[1] for c in fk.calls if c[0] == "train") == sorted(f"{t}__{a}__s0" for t in ("qwen", "smol") for a in t3a.PILOT_ARMS)
    assert all(c[2] == t3a.FR_CAP == 256 for c in fk.calls if c[0] == "train")
    tr = out["training"]
    assert (tr["bs"], tr["accum"]) == (t3a.TRAIN_BS, t3a.TRAIN_ACCUM) and len(tr["adapters"]) == 6
    assert all((a["bs"], a["accum"]) == (t3a.TRAIN_BS, t3a.TRAIN_ACCUM) for a in tr["adapters"].values())
    assert len((pilot.root / "track.jsonl").read_text(encoding="utf-8").splitlines()) == 6
    assert len((pilot.root / "hashes.jsonl").read_text(encoding="utf-8").splitlines()) == 10
    assert not list((pilot.root / "adapters").glob("_probe_*"))
    # resumable: nothing is trained or read again
    n = len(fk.calls)
    t3a.run(pilot)
    assert len(fk.calls) == n
    # a stored answer is never paired with a newly trained adapter
    shutil.rmtree(pilot.root / "adapters" / "qwen__FRa__s0")
    t3a.run(pilot)
    assert len(fk.calls) == n


def test_a_probe_or_adapter_of_another_physical_batch_is_never_used(pilot, monkeypatch):
    # the 4090 pilot's first probes (2026-12-08) were made at train_lora's default 4 x 2 and carry no recipe: kept, re-probed
    old = {"qwen__FRp": {"failed": "CUDA out of memory", "rows": 16, "longest_row_tokens": 455, "cap": 256},
           "smol__FRp": {"peak_vram_gb": 10.68, "seconds": 1.2, "rows": 16, "longest_row_tokens": 468, "cap": 256}}
    (pilot.root / "probes.json").write_text(json.dumps(old), encoding="utf-8")
    fk = Fakes(pilot, monkeypatch)
    t3a.run(pilot)
    pr = json.loads((pilot.root / "probes.json").read_text(encoding="utf-8"))
    assert pr["superseded"] == [{"key": k, **v} for k, v in old.items()]
    assert sorted(c[1] for c in fk.calls if c[0] == "probe") == sorted(f"_probe_{t}__{a}" for t in ("qwen", "smol") for a in ("FRp", "Sp"))
    assert "failed" not in pr["qwen__FRp"] and t3a.read(pilot)["verdict"] == "GO"
    # a second run keeps the superseded records as they are and probes nothing again
    n = len(fk.calls)
    t3a.run(pilot)
    assert len(fk.calls) == n and json.loads((pilot.root / "probes.json").read_text(encoding="utf-8")) == pr
    # an adapter trained at another physical batch stops run and read
    ti = pilot.root / "adapters" / "smol__FRa__s0" / "train_info.json"
    ti.write_text(json.dumps({**json.loads(ti.read_text(encoding="utf-8")), "bs": 4, "accum": 2}), encoding="utf-8")
    with pytest.raises(SystemExit, match="one pilot, one recipe"):
        t3a.run(pilot)
    with pytest.raises(SystemExit, match="was trained at"):
        t3a.read(pilot)


def test_read_refuses_a_read_file_changed_after_it_was_hashed(pilot, monkeypatch):
    Fakes(pilot, monkeypatch)
    t3a.run(pilot)
    f = pilot.root / "reads" / "qwen__FRa__s0.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["dev"][0] = "Answer: nobody"
    f.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="changed after they were hashed"):
        t3a.read(pilot)


def test_an_fr_plus_probe_failure_stops_before_any_training(pilot, monkeypatch):
    fk = Fakes(pilot, monkeypatch, fail_probe={"qwen__FRp"})
    with pytest.raises(SystemExit, match="STOPPED"):
        t3a.run(pilot)
    assert not [c for c in fk.calls if c[0] in ("train", "generate")]


def test_a_repeat_that_differs_stops_the_pilot_whatever_the_numbers(pilot, monkeypatch):
    Fakes(pilot, monkeypatch, repeat_differs=True)
    t3a.run(pilot)
    out = t3a.read(pilot)
    assert out["verdict"] == "STOPPED: same-layout repeat not identical" and out["go_models"] == ["qwen"]
    assert out["models"]["qwen"]["same_layout_repeat"]["first_differ"] == 3


def test_no_go_when_no_model_writes_readable_traces(pilot, monkeypatch):
    Fakes(pilot, monkeypatch, qwen_like_smol=True)
    t3a.run(pilot, do_probe=False)
    out = t3a.read(pilot)
    assert out["verdict"] == "NO-GO" and out["go_models"] == []
    assert not (pilot.root / "probes.json").exists()


def test_an_unfinished_pilot_is_not_complete(pilot, monkeypatch):
    out = t3a.read(pilot)
    assert out["verdict"] == "NOT COMPLETE" and len(out["missing"]) == 10
    assert (pilot.root / "pilot_partial.json").exists() and not (pilot.root / "pilot.json").exists()


def test_the_go_rule_at_its_boundaries():
    g = t3a.go_decision
    assert g(1440 / 1600, 480 / 1600, None)                 # exactly 0.90 and 0.30
    assert not g(1439 / 1600, 1.0, 1.0)                     # parse below 0.90 decides alone
    assert not g(0.95, 479 / 1600, None) and not g(0.95, 479 / 1600, 0.0399)
    assert g(0.95, 0.0, 0.3 - 0.26)                          # 0.03999999999999998 is 0.04 to 12 places
    assert g(0.95, 0.0, 0.04) and not g(0.95, 0.29, -0.5)
