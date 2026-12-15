"""T3a's DARKTOWER block (PLAN.md 21b; precog/lm/t3a_block.py): its gate code against idea.summary's on the same planted
readings, its fresh dev worlds, its targets, and prep -> run -> read with fake GPU workers whose adapters are planted agents
(drawn per seed), so that read() must land on values computed here independently. CPU only."""
import json
import random
import shutil
import types

import numpy as np
import pytest

from precog.lm import idea, worker, worker3
from precog.lm import fitrule as FR
from precog.lm import solvetrace as ST
from precog.lm import t3a
from precog.lm import t3a_block as B
from precog.lm import worlds as W

SMALL = dict(cal_pairs=150, dev_pairs=10, per_cell=20)
TAGS = ["qwen", "smol"]


def _ntok(t):
    return len(t.split())


def fake_tokens(tag, pad=(), count=(), prefix=(), prompts=()):
    return {"pad": [], "count": [_ntok(t) for t in count], "prompts": [_ntok(q) + 20 for q in prompts],
            "prefix": [f.split()[:len(p.split())] == p.split() for f, p in prefix]}


def _rng(*key):
    return random.Random("|".join(map(str, key)))        # a str seed is hashed with sha512: the same draw in every process


def _guess(w):
    return W.tweak_rules(w)["guess"]


# ---------------------------------------------------------------- the planted adapters of the pipeline test
def free_action(tag, arm, seed, w, frozen):
    """What a planted adapter answers in world w (seeded per adapter and world, so that seeds differ).
    FR+: FR3's line, then qwen a draw from FR3's vote (the follower), smol a draw from the solver (a rationaliser that keeps
    FR3's line). FRa: the decorator's answer. S+ and O: the exact solver. Format-only: a guess. Solver-taught copies a shown
    trial in about 10% of worlds and format-only in about 5%, so that "new" and "new in both twins" are not every world."""
    r = _rng(tag, arm, seed, w["id"])
    if arm in COPY and r.random() < COPY[arm]:
        return r.choice(W.trials_of(w))
    if arm == "FRp":
        return W.draw(FR.propose(w)[0] if tag == "qwen" else W.solver(w), r)
    if arm == "FRa":
        return W.draw(t3a.agent_dist("decorator", w, frozen), r)
    if arm in ("Sp", "O"):
        return W.draw(W.solver(w), r)
    return W.draw(_guess(w), r)


COPY = {"O": 0.10, "R": 0.05}


def free_text(tag, arm, seed, w, frozen):
    a = free_action(tag, arm, seed, w, frozen)
    if arm == "FRp":
        return FR.teacher_line(w) + "\nAnswer: " + W.show(w, a)
    if arm == "Sp" and w["family"] in ST.CLASSES:
        return ST.trace(w, a)
    return "Answer: " + W.show(w, a)


def forced_action(tag, arm, seed, w, prefix, frozen):
    """qwen follows the forced rules or steps (smallest action they allow); smol ignores the prefix (its free answer)."""
    if tag == "smol":
        return free_action(tag, arm, seed, w, frozen)
    d = FR.follow(w, prefix.rstrip("\n")) if arm == "FRp" else ST.follow(w, prefix)
    return min(d)


class Fakes:
    def __init__(self, b, monkeypatch, fail_probe=(), repeat_differs=False, die_at=None):
        self.b, self.dev, self.frozen = b, b.dev(), b.frozen()
        self.fail_probe, self.repeat_differs, self.die_at = set(fail_probe), repeat_differs, die_at
        self.calls = []
        monkeypatch.setattr(worker, "train", self.train)
        monkeypatch.setattr(worker, "generate", self.generate)
        monkeypatch.setattr(worker3, "train", self.train3)
        monkeypatch.setattr(worker3, "generate_prefixed", self.generate_prefixed)
        monkeypatch.setattr(worker3, "tokens", fake_tokens)

    def train(self, *a, **k):
        raise AssertionError("the block trains through worker3.train only")

    def train3(self, tag, examples, out_dir, seed, epochs, max_target_tokens, bs, accum):
        if "_probe_" in out_dir.name:
            self.calls.append(("probe", out_dir.name, max_target_tokens, len(examples), bs, accum))
            if out_dir.name.split("_probe_")[1] in self.fail_probe:
                raise RuntimeError("CUDA out of memory (fake)")
            out_dir.mkdir(parents=True, exist_ok=True)
            return {"peak_vram_gb": 10.5, "seconds": 3}
        if out_dir.name == self.die_at:
            raise RuntimeError("worker3 train failed (fake: the job stopped here)")
        self.calls.append(("train", out_dir.name, max_target_tokens, seed, epochs, len(examples), bs, accum))
        out_dir.mkdir(parents=True, exist_ok=True)
        info = {"n_examples": len(examples), "epochs": epochs, "steps": 1, "bs": bs, "accum": accum, "loss_first": 1.0,
                "loss_last": 0.1, "seconds": 1, "peak_vram_gb": 9.0}
        (out_dir / "train_info.json").write_text(json.dumps(info), encoding="utf-8")
        (out_dir / "adapter_model.safetensors").write_bytes(b"x")
        return info

    def _worlds(self, questions):
        """The dev worlds asked about, in order. Not by prompt text: twins whose hidden rules agree on every shown trial have
        the same prompt, and the planted answers are drawn per world."""
        out, k = [], 0
        for q in questions:
            while self.dev[k]["q"] != q:
                k += 1
            out.append(self.dev[k])
            k += 1
        return out

    @staticmethod
    def _who(adapter):
        tag, arm, s = adapter.name.split("__")
        return tag, arm, int(s[1:])

    def generate(self, tag, questions, adapter=None, max_new_tokens=300, **kw):
        self.calls.append(("generate", adapter.name, len(questions), max_new_tokens))
        t, arm, s = self._who(adapter)
        assert t == tag
        return [free_text(tag, arm, s, w, self.frozen) for w in self._worlds(questions)]

    def generate_prefixed(self, tag, questions, prefixes, adapter=None, max_new_tokens=32):
        # worker3's _gen_prefix asserts one prefix per question; the fake must refuse what the real worker refuses
        # (the first DARKTOWER smoke run, 2026-12-09, died on 32 questions with 256 prefixes, which zip() hid here)
        assert len(questions) == len(prefixes), f"generate_prefixed: {len(questions)} questions, {len(prefixes)} prefixes"
        t, arm, s = self._who(adapter)
        if not any(prefixes):
            out = [free_text(tag, arm, s, w, self.frozen) for w in self._worlds(questions)]
            return [o + (" " if self.repeat_differs and i == 3 else "") for i, o in enumerate(out)]
        self.calls.append(("forced", adapter.name, len(questions), max_new_tokens))
        return ["Answer: " + W.show(w, forced_action(tag, arm, s, w, pf, self.frozen)) for w, pf in zip(self._worlds(questions), prefixes)]


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def t2_small(tmp_path_factory):
    """A T2 folder at the test sizes and seeds 0-2, made by T2's own code: what prep must find identical."""
    root = tmp_path_factory.mktemp("t2src")
    (root / "worlds").mkdir()
    cfg = types.SimpleNamespace(root=root, quick=False, seeds=(0, 1, 2), small=None, epochs=3, label="", **SMALL)
    idea.prep(cfg)
    (root / "trainsets").mkdir()
    for s in (0, 2):                    # T2's stored training sets of two adapters (DARKTOWER's folder holds all of them)
        for arm in ("O", "R"):
            ex, rate = idea.examples(cfg, arm, s, SMALL["per_cell"])
            (root / "trainsets" / f"qwen__{arm}__n{4 * SMALL['per_cell']}__s{s}.json").write_text(
                json.dumps({"arm": arm, "seed": s, "target_pass_rate": rate, "examples": ex}), encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def prepped(tmp_path_factory, t2_small):
    import _pytest.monkeypatch
    mp = _pytest.monkeypatch.MonkeyPatch()
    mp.setattr(worker3, "tokens", fake_tokens)
    root = tmp_path_factory.mktemp("block")
    pre = B.prep(B.Block(root, t2_small, TAGS, SMALL))
    mp.undo()
    return root, pre


@pytest.fixture
def block(prepped, tmp_path):
    root = tmp_path / "block"
    shutil.copytree(prepped[0], root)
    return B.Block(root, None, TAGS, SMALL)


# ---------------------------------------------------------------- prep
def test_prep_freezes_before_the_dev_file_and_every_training_set(prepped, t2_small):
    root, pre = prepped
    assert pre["t2_identical"] is True and pre["t2_trainsets_identical"] == {
        f"qwen__{a}__n80__s{s}.json": True for s in (0, 2) for a in ("O", "R")}
    assert pre["code"] == t3a.code_hashes() and pre["t3b_rule"] == B.T3B_RULE and pre["gate_rules"] == idea.RULES
    assert pre["training"]["bs"] == t3a.TRAIN_BS == 1 and pre["training"]["accum"] == t3a.TRAIN_ACCUM == 8
    assert pre["training"]["cap"] == {"FRp": 256, "FRa": 256, "Sp": 768, "O": 256, "R": 256} and pre["seeds"] == [0, 1, 2]
    sets = sorted((root / "trainsets").glob("*.json"))
    assert len(sets) == 30
    t0 = (root / "prereg.json").stat().st_mtime_ns
    assert all(t0 <= f.stat().st_mtime_ns for f in sets + [root / "worlds" / "dev.jsonl"])
    assert set(pre["planted_agents"]) == set(t3a.AGENTS) and set(pre["s_plus_follower"]) == {"trained", "trio", "relay"}
    assert pre["twin_prefix_tokenizes_as_in_training"] == {t: {"FRp": 1.0, "Sp": 1.0} for t in TAGS}


def test_the_fresh_dev_worlds_are_new_and_share_no_evidence_with_any_training_or_t2_dev_world(block, t2_small):
    dev = block.dev()
    assert len(dev) == 8 * 2 * SMALL["dev_pairs"] and all(w["id"].startswith("devB-") for w in dev)
    assert all(dev[i]["names"] == dev[i ^ 1]["names"] and dev[i]["trials"] == dev[i ^ 1]["trials"] for i in range(len(dev)))
    taken = idea._jl(t2_small / "worlds" / "dev.jsonl") + [w for s in (0, 1, 2) for w in idea._jl(t2_small / "worlds" / f"pool_s{s}.jsonl")]
    keys = {W.evidence_key(w) for w in taken}
    assert not any(W.evidence_key(w) in keys for w in dev)
    assert {w["side"] for w in dev if w["family"] in idea.TRAINED} == {"trained"} and {w["family"] for w in dev} == set(idea.TRAINED + idea.HELD)
    # the same seeds give the same worlds; a world already taken drops its whole pair
    again, n = B.fresh_dev(taken, W.cells(idea.TRAINED + idea.HELD), SMALL["dev_pairs"])
    assert again == dev
    got, dropped = B.fresh_dev(taken + [dev[1]], W.cells(idea.TRAINED + idea.HELD), SMALL["dev_pairs"])
    assert dropped == n + 1 and got[0]["trials"] != dev[0]["trials"] and got[2:] != dev[2:]


def test_each_seeds_five_arms_are_on_the_same_worlds_and_pair_answer_for_answer(block):
    for s in (0, 1, 2):
        pool = block.pool(s)
        d = {a: json.loads((block.root / "trainsets" / f"qwen__{a}__s{s}.json").read_text(encoding="utf-8")) for a in B.ARMS}
        o, _ = t3a.solver_answers(block.t2, s, SMALL["per_cell"], pool)
        fr = t3a.fr_answers(pool, s)
        g = random.Random(7919 * s + list(idea.ARMS).index("R") + 1)
        for k, w in enumerate(pool):
            act = {a: tuple(W.judge(w, d[a]["examples"][k][1])["action"]) for a in B.ARMS}
            assert all(d[a]["examples"][k][0] == w["q"] for a in B.ARMS)
            assert act["FRp"] == act["FRa"] == tuple(fr[k]) and act["Sp"] == act["O"] == tuple(o[k])
            assert act["R"] == tuple(W.draw(_guess(w), g))                  # T2's format-only draw, regenerated independently
            assert d["Sp"]["examples"][k][1] == ST.trace(w, o[k]) and d["FRa"]["examples"][k][1] == "Answer: " + W.show(w, fr[k])
        assert d["Sp"]["cap"] == 768 and {d[a]["cap"] for a in ("FRp", "FRa", "O", "R")} == {256}
        assert d["O"]["target_pass_rate"] == pytest.approx(np.mean([tuple(a) in W.working(w) for w, a in zip(pool, o)]))


def test_prep_refuses_t2_worlds_or_training_sets_that_do_not_regenerate(t2_small, tmp_path, monkeypatch):
    monkeypatch.setattr(worker3, "tokens", fake_tokens)
    bad = tmp_path / "t2bad"
    shutil.copytree(t2_small, bad)
    f = bad / "worlds" / "pool_s1.jsonl"
    f.write_text(f.read_text(encoding="utf-8").replace('"q": "', '"q": " ', 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="do not regenerate"):
        B.prep(B.Block(tmp_path / "b1", bad, TAGS, SMALL))
    shutil.rmtree(bad)
    shutil.copytree(t2_small, bad)
    f = bad / "trainsets" / "qwen__R__n80__s2.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["examples"][5][1] = d["examples"][6][1]
    f.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="stored training sets differ"):
        B.prep(B.Block(tmp_path / "b2", bad, TAGS, SMALL))
    assert not (tmp_path / "b2" / "trainsets" / "qwen__R__s2.json").exists()


def test_prep_is_idempotent_and_refuses_other_code_or_another_plan(block, monkeypatch):
    assert B.prep(block)["written"] == json.loads((block.root / "prereg.json").read_text(encoding="utf-8"))["written"]
    with pytest.raises(SystemExit, match="frozen for seeds"):
        B.prep(B.Block(block.root, None, TAGS, SMALL, seeds=(0, 1)))
    with pytest.raises(SystemExit, match="same"):
        B.run(B.Block(block.root, None, ["qwen"], SMALL))
    monkeypatch.setattr(t3a, "code_hashes", lambda: {"worlds": "x", "fitrule": "y", "solvetrace": "z"})
    for step in (B.prep, B.run, B.read):
        with pytest.raises(SystemExit):
            step(block)


def test_the_s_plus_follower_reproduces_the_transmit_design(t2):
    v = B.s_follower_values(t2.dev)
    assert (v["trio"]["worked"], v["trio"]["forced"]) == pytest.approx((0.999, 0.320), abs=5e-4)
    assert (v["relay"]["worked"], v["relay"]["forced"]) == pytest.approx((0.969, 0.175), abs=5e-4)
    for f in ("trio", "relay"):
        ws = [w for w in t2.dev if w["family"] == f]
        assert v[f]["worked"] == pytest.approx(np.mean([W.pass_rate(w, W.solver(w)) for w in ws]), abs=1e-12)


def test_a_misspelled_survivor_is_scored_and_does_not_stop_the_read(t2):
    """The block's first read (2026-12-10) died in ST.check on a trained S+ answer whose "Fits:" line misspelled a name.
    solvetrace.py is frozen with the block, so B.s_check carries the guard: a perfect trace with one survivor's name
    misspelled loses exactly two claims (the survivors line, and the answer being best under it) and nothing else."""
    n = 0
    for w in t2.dev:
        if w["family"] not in ST.CLASSES:
            continue
        text = B.s_twin(w)[0]
        ok = B.s_check(w, text)
        assert ok == dict(ST.check(w, text), malformed_survivors=False) and ok["all_correct"] and ok["consistent"]
        head, fits = text.split("\nFits: ", 1)
        name = fits.split("\n")[0].replace(">", " ").split()[0]
        if name == "none":
            continue
        broken = head + "\nFits: " + fits.replace(name, "Zzqx", 1)
        with pytest.raises(KeyError):
            ST.check(w, broken)
        r = B.s_check(w, broken)
        assert (r["claims"], r["correct"]) == (ok["claims"], ok["claims"] - 2)
        assert r["complete"] and not r["consistent"] and not r["all_correct"] and r["malformed_survivors"]
        n += 1
    assert n >= 30


# ---------------------------------------------------------------- the gate code is T2's, number for number
def test_the_blocks_gates_are_idea_summarys_on_the_same_readings(t2, tmp_path):
    """Readings of T2's arms written into a T2 folder: idea.summary's gates for O and L against R, and t3a_block.gates on the
    same answers, must agree in every estimate, interval and status. L is planted to carry no effect (a second guess)."""
    root = tmp_path / "t2"
    shutil.copytree(t2.root / "worlds", root / "worlds")
    shutil.copy(t2.root / "prereg.json", root / "prereg.json")
    (root / "reads").mkdir()
    dev = t2.dev
    half_ids = [i for i, w in enumerate(dev) if w["side"] == "trained"]
    half = [W.halved(dev[i]) for i in half_ids]
    draw = {"O": W.solver, "R": _guess, "L": _guess}

    def answer(f, w, r):            # a shown trial in about 10% of worlds, so that "new" differs from "new in both twins"
        return r.choice(W.trials_of(w)) if r.random() < 0.10 else W.draw(f(w), r)
    texts = {}
    for s in (0, 1, 2):
        for arm, f in draw.items():
            tx = ["Answer: " + W.show(w, answer(f, w, _rng("port", arm, s, i))) for i, w in enumerate(dev)]
            hx = ["Answer: " + W.show(w, answer(f, w, _rng("half", arm, s, i))) for i, w in enumerate(half)]
            (root / "reads" / f"qwen__{arm}__n2400__s{s}.json").write_text(json.dumps({"dev": tx, "half": hx}), encoding="utf-8")
            texts[(arm, s)] = tx
    cfg = types.SimpleNamespace(root=root, quick=False, seeds=(0, 1, 2), small=None, epochs=3, label="", cal_pairs=1000,
                                dev_pairs=200, per_cell=600)
    ref = idea.summary(cfg)["gates"]["qwen"]
    T = [i for i, w in enumerate(dev) if w["side"] == "trained"]
    G = np.array([W.pass_rate(w, _guess(w)) for w in dev])
    arr = {k: B.arrays(dev, [W.judge(w, t) for w, t in zip(dev, tx)]) for k, tx in texts.items()}
    view = lambda x: {"estimate": x["by_seeds"][0], "seed_interval": x["by_seeds"][1:], "pooled_estimate": x["by_worlds"][0],
                      "world_interval": x["by_worlds"][1:], "per_seed": x["per_seed"], "per_seed_world_interval": x["per_seed_world"],
                      "per_seed_pairs": x["per_seed_pairs"]}
    statuses = {}
    for arm, name in (("O", "solver-taught"), ("L", "tweak-taught")):
        got = B.gates(T, [arr[(arm, s)] for s in (0, 1, 2)], [arr[("R", s)] for s in (0, 1, 2)], G)
        want = ref["each_taught_adapter"][name]
        for k in ("movable", "own_choice_minus_guess", "evidence", "own_evidence_difference"):
            assert idea._clean(view(got[k])) == want[k], (arm, k)
        assert got["movable_status"] == want["movable_status"] and got["tracks_evidence_status"] == want["tracks_evidence_status"]
        statuses[arm] = (got["movable_status"], got["tracks_evidence_status"])
    assert statuses["O"] == ("pass", "pass") and statuses["L"] == ("not passed", "not passed")
    assert ref["verdict"] == "pass" == idea._verdict([(2, 2), (0, 0)], True)


# ---------------------------------------------------------------- the block with fake GPU workers
def _expected(b, fz):
    """Every number the test checks, computed from the planted actions without read()'s code."""
    dev = b.dev()
    T = [i for i, w in enumerate(dev) if w["side"] == "trained"]
    tried = [set(W.trials_of(w)) for w in dev]
    works = lambda i, a: float(a is not None and tuple(a) not in tried[i] and tuple(a) in W.working(dev[i]))
    G = np.array([W.pass_rate(w, _guess(w)) for w in dev])
    A = {(tag, arm, s): [free_action(tag, arm, s, w, fz) for w in dev] for tag in TAGS for arm in B.ARMS for s in (0, 1, 2)}
    E = {}
    for k, acts in A.items():
        wk = np.array([works(i, a) for i, a in enumerate(acts)])
        nw = np.array([float(tuple(a) not in tried[i]) for i, a in enumerate(acts)])
        tw = np.array([works(i, acts[i ^ 1]) for i in range(len(dev))])       # the twin's answer, run here
        pn = nw * np.array([nw[i ^ 1] for i in range(len(dev))])
        E[k] = dict(worked=wk, new=nw, ed=wk - tw, pn=pn)
    out = {"A": A, "E": E, "T": T, "G": G, "dev": dev}
    for tag in TAGS:
        gt = {}
        for arm in ("FRp", "O"):
            a, r = [E[(tag, arm, s)] for s in (0, 1, 2)], [E[(tag, "R", s)] for s in (0, 1, 2)]
            gt[arm] = dict(
                movable=[((x["worked"] - y["worked"]) * x["new"] * y["new"])[T].sum() / (x["new"] * y["new"])[T].sum() for x, y in zip(a, r)],
                evidence=[(x["ed"] * x["pn"])[T].sum() / x["pn"][T].sum() - (y["ed"] * y["pn"])[T].sum() / y["pn"][T].sum() for x, y in zip(a, r)],
                own_choice=[((x["worked"] - G) * x["new"])[T].sum() / x["new"][T].sum() for x in a],
                own_evidence=[(x["ed"] * x["pn"])[T].sum() / x["pn"][T].sum() for x in a],
                pooled_movable=sum(((x["worked"] - y["worked"]) * x["new"] * y["new"])[T].sum() for x, y in zip(a, r)) / sum(
                    (x["new"] * y["new"])[T].sum() for x, y in zip(a, r)))
        drop, fol = {}, {}
        for arm, idx in (("FRp", range(len(dev))), ("Sp", T)):
            for s in (0, 1, 2):
                pre = {i: (FR.twin_prefix(dev[i ^ 1]) if arm == "FRp" else ST.twin_prefix(dev[i ^ 1])) for i in idx}
                fa = {i: forced_action(tag, arm, s, dev[i], pre[i], fz) for i in idx}
                drop[(arm, s)] = float(np.mean([E[(tag, arm, s)]["worked"][i] - works(i, fa[i]) for i in T]))
                rules = {i: (FR.follow(dev[i], pre[i].rstrip("\n")) if arm == "FRp" else ST.follow(dev[i], pre[i])) for i in T}
                fol[(arm, s)] = float(np.mean([tuple(fa[i]) not in tried[i] and tuple(fa[i]) in rules[i] for i in T]))
        out[tag] = dict(gates=gt, drop=drop, follows=fol)
    return out


def test_the_block_reads_exactly_what_its_planted_adapters_do(block, monkeypatch):
    fk = Fakes(block, monkeypatch)
    B.run(block)
    out = B.read(block)
    fz = fk.frozen
    X = _expected(block, fz)
    dev, T, E = X["dev"], X["T"], X["E"]
    side = {g: [i for i, w in enumerate(dev) if w["side"] == g] for g in ("trained", "held_out")}
    for (tag, arm, s), e in E.items():
        v = out["variants"][f"{tag}__{arm}__s{s}"]
        for g, I in side.items():
            assert v[g]["worked"] == pytest.approx(e["worked"][I].mean(), abs=1e-12) and v[g]["new"] == pytest.approx(e["new"][I].mean(), abs=1e-12)
            assert v[g]["well_formed"] == 1.0
        if arm == "FRp":
            assert v["trained"]["trace"]["rules_parse"] == 1.0 and v["trained"]["trace"]["fits_every_trial"] == 1.0
        if arm == "Sp":
            assert v["trained"]["steps"]["all_correct"] == 1.0 and "steps" not in v["held_out"]
    assert 0.85 < np.mean([E[(t, "O", s)]["new"][T].mean() for t in TAGS for s in (0, 1, 2)]) < 0.95       # the copying is there
    for tag in TAGS:
        x = X[tag]
        for arm, name in (("FRp", "FR+"), ("O", "solver-taught")):
            g, y = out["gates"][tag][name], x["gates"][arm]
            assert g["seeds"] == [0, 1, 2]
            assert g["movable"]["per_seed"] == pytest.approx(y["movable"], abs=1e-12)
            assert g["movable"]["estimate"] == pytest.approx(np.mean(y["movable"]), abs=1e-12)
            assert g["movable"]["pooled_estimate"] == pytest.approx(y["pooled_movable"], abs=1e-12)
            assert g["evidence"]["per_seed"] == pytest.approx(y["evidence"], abs=1e-12)
            assert g["own_choice_minus_guess"]["per_seed"] == pytest.approx(y["own_choice"], abs=1e-12)
            assert g["own_evidence_difference"]["per_seed"] == pytest.approx(y["own_evidence"], abs=1e-12)
        assert set(out["gates"][tag]) == {"FR+", "FRa", "S+", "solver-taught", "format-only itself"}
        for arm in ("FRp", "Sp"):
            f = out["forced"][f"{tag} {B.ARMS[arm]}"]
            assert f["trained"]["drop"]["per_seed"] == pytest.approx([x["drop"][(arm, s)] for s in (0, 1, 2)], abs=1e-12)
            assert f["trained"]["follows_forced_rules"] == pytest.approx(np.mean([x["follows"][(arm, s)] for s in (0, 1, 2)]), abs=1e-12)
            assert ("held_out" in f) == (arm == "FRp")
        t = out["t3b"][tag]
        assert t["forced_drop_trained"] == pytest.approx(np.mean([x["drop"][("FRp", s)] for s in (0, 1, 2)]), abs=1e-12)
        assert t["t3b_runs"] == (t["fr_plus_gates"] == "pass" and t["forced_drop_trained"] > 0.20)
    # qwen's FR+ is the follower: every gate passes, it follows every forced line. smol's FR+ passes every gate too (its
    # answers are the solver's) but ignores the forced line: only the drop bar keeps T3b from running for it.
    q, s = out["t3b"]["qwen"], out["t3b"]["smol"]
    assert q["fr_plus_gates"] == "pass" and q["follows_forced_rules_trained"] == 1.0 and q["t3b_runs"] is True
    assert s["fr_plus_gates"] == "pass" and s["forced_drop_trained"] == 0.0 and s["t3b_runs"] is False
    assert out["forced"]["qwen S+"]["trained"]["follows_forced_rules"] == 1.0
    assert out["forced"]["qwen FR+"]["trained"]["perfect_follower_drop"] == json.loads(
        (block.root / "prereg.json").read_text(encoding="utf-8"))["planted_agents"]["follower"]["trained"]["drop"]
    # S+ minus solver-taught: same answer distribution, so the contrast is drawn from the seeds' differences only
    c = out["contrasts"]["qwen S+ minus solver-taught"]["trained"]["all_worlds"]
    assert c["per_seed"] == pytest.approx([float((E[("qwen", "Sp", s)]["worked"] - E[("qwen", "O", s)]["worked"])[T].mean()) for s in (0, 1, 2)], abs=1e-12)
    assert out["verdict"] == "T3b for: qwen" and out["missing"] == [] and (block.root / "block.json").exists()
    assert all(r["identical"] for r in out["repeat"].values())
    _bookkeeping(block, fk, out)


def _bookkeeping(block, fk, out):
    # probes: FR+ and S+ per model, the 16 longest rows of all three seeds, at the block's cut and recipe
    pr = json.loads((block.root / "probes.json").read_text(encoding="utf-8"))
    assert sorted(pr) == ["qwen__FRp", "qwen__Sp", "smol__FRp", "smol__Sp"]
    assert all((r["bs"], r["accum"]) == (1, 8) and r["rows"] == t3a.PROBE_ROWS for r in pr.values())
    assert pr["qwen__Sp"]["cap"] == 768 and pr["qwen__FRp"]["cap"] == 256
    rows = []
    for s in (0, 1, 2):
        d = json.loads((block.root / "trainsets" / f"qwen__Sp__s{s}.json").read_text(encoding="utf-8"))
        rows += [p + t for p, t in zip(d["prompt_tokens"], d["tokens"])]
    assert pr["qwen__Sp"]["longest_row_tokens"] == max(rows)
    # thirty adapters, seed by seed, each at 1 x 8 and its arm's cut, 3 epochs, on its own seed
    tr = [c for c in fk.calls if c[0] == "train"]
    assert [c[1] for c in tr] == [f"{t}__{a}__s{s}" for s in (0, 1, 2) for t in TAGS for a in B.ARMS]
    assert all(c[2] == B.CAP[c[1].split("__")[1]] and c[3] == int(c[1][-1]) and c[4] == 3 and c[5] == 4 * SMALL["per_cell"]
               and c[6:] == (1, 8) for c in tr)
    gen = [c for c in fk.calls if c[0] == "generate"]
    assert all(c[3] == B.MAX_NEW[c[1].split("__")[1]] for c in gen) and len(gen) == 30 + 2
    fo = [c for c in fk.calls if c[0] == "forced"]
    n = len(block.dev())
    assert sorted((c[1], c[2], c[3]) for c in fo) == sorted(
        (f"{t}__{a}__s{s}", n if a == "FRp" else n // 2, B.FORCED_MAX_NEW[a]) for s in (0, 1, 2) for t in TAGS for a in ("FRp", "Sp"))
    assert len((block.root / "track.jsonl").read_text(encoding="utf-8").splitlines()) == 30
    assert len((block.root / "hashes.jsonl").read_text(encoding="utf-8").splitlines()) == 30 + 12 + 2
    assert not list((block.root / "adapters").glob("_probe_*"))
    assert all((a["bs"], a["accum"]) == (1, 8) for a in out["training"].values())
    # resumable; a stored reading is never paired with a newly trained adapter
    k = len(fk.calls)
    B.run(block)
    assert len(fk.calls) == k
    shutil.rmtree(block.root / "adapters" / "smol__O__s1")
    B.run(block)
    assert len(fk.calls) == k


def test_an_unfinished_block_is_not_complete_and_partial_seeds_read(block, monkeypatch):
    out = B.read(block)
    assert out["verdict"] == "NOT COMPLETE" and len(out["missing"]) == len(B.planned(block)) == 30 + 12 + 2
    assert (block.root / "block_partial.json").exists() and not (block.root / "block.json").exists()
    Fakes(block, monkeypatch, die_at="qwen__FRp__s1")     # a job that stopped at the first training of seed 1
    with pytest.raises(RuntimeError):
        B.run(block, do_probe=False)
    out = B.read(block)
    assert out["verdict"] == "NOT COMPLETE" and len(out["missing"]) == 2 * (2 * (5 + 2))
    g = out["gates"]["qwen"]["FR+"]
    assert g["seeds"] == [0] and g["movable_status"] == "not passed" and out["t3b"] == {}


def test_a_probe_failure_stops_before_any_training(block, monkeypatch):
    fk = Fakes(block, monkeypatch, fail_probe={"smol__Sp"})
    with pytest.raises(SystemExit, match="STOPPED"):
        B.run(block)
    assert not [c for c in fk.calls if c[0] in ("train", "generate", "forced")]
    assert "failed" in json.loads((block.root / "probes.json").read_text(encoding="utf-8"))["smol__Sp"]


def test_a_repeat_that_differs_stops_the_block(block, monkeypatch):
    Fakes(block, monkeypatch, repeat_differs=True)
    B.run(block, do_probe=False)
    out = B.read(block)
    assert out["verdict"] == "STOPPED: same-layout repeat not identical" and out["repeat"]["qwen"]["first_differ"] == 3


def test_read_refuses_a_changed_read_file_and_another_recipe(block, monkeypatch):
    Fakes(block, monkeypatch)
    B.run(block, do_probe=False)
    ti = block.root / "adapters" / "qwen__R__s1" / "train_info.json"
    good = ti.read_text(encoding="utf-8")
    ti.write_text(json.dumps({**json.loads(good), "bs": 4, "accum": 2}), encoding="utf-8")
    with pytest.raises(SystemExit, match="one block, one recipe"):
        B.run(block, do_probe=False)
    with pytest.raises(SystemExit, match="was trained at"):
        B.read(block)
    ti.write_text(good, encoding="utf-8")
    f = block.root / "reads" / "smol__Sp__s2__forced.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["dev"][0] = "Answer: nobody"
    f.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="changed after they were hashed"):
        B.read(block)
