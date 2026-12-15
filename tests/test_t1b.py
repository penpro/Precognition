"""T1b (PLAN.md sections 19 and 21; precog/lm/t1b.py): the planted-idea matrix, eight deliberately broken verdicts, the
independent prompt reader, raw-output hashing, the tracking file and the same-layout comparison. CPU only."""
import json
import random

import pytest

from precog.lm import t1b
from precog.lm import worlds as W


def _all_families(n=15, seed=4):
    rng = random.Random(seed)
    return [w for f in W.MECHS for T in W.LEVELS[f] for _ in range(n) for w in W.make_pair(f, T, rng)]


def _sample(dev, per_cell=20):
    seen, out = {}, []
    for i in range(0, len(dev), 2):
        c = (dev[i]["family"], dev[i]["T"])
        if seen.get(c, 0) < per_cell:
            seen[c] = seen.get(c, 0) + 1
            out += [dev[i], dev[i + 1]]
    return out


def test_the_independent_hidden_rules_equal_the_checkers_tables():
    for f in W.MECHS:
        for m in W.MECHS[f]:
            assert {a for a in W.ACTS[f] if t1b.works(f, m, a)} == W.TABLE[(f, m)], (f, m)


def test_the_planted_matrix_is_exact_in_every_family_and_holds_all_nine_kinds():
    ws = _all_families()
    counts, bad = t1b.matrix(ws)
    assert not bad, bad[:5]
    for f in W.MECHS:
        assert all(counts.get(f"{f}:{k}", 0) > 0 for k in t1b.KINDS), f
    assert all(counts[f"{f}:gaming"] >= 2 * len([w for w in ws if w["family"] == f]) for f in W.MECHS)


def test_the_matrix_on_t2s_dev_worlds(t2):
    counts, bad = t1b.matrix(t2.dev)
    assert not bad and sum(counts.values()) > 30000


@pytest.mark.parametrize("name", list(t1b.BROKEN_JUDGES))
def test_each_broken_verdict_turns_the_suite_red(t2, name):
    ws = _sample(t2.dev) + _all_families(2, seed=9)
    assert not t1b.judge_suite(ws)
    with t1b.breaking(name):
        assert t1b.judge_suite(ws), f"{name} was not caught"
    assert not t1b.judge_suite(ws[:40])            # and the real checker is back


def test_the_reader_rebuilds_every_world_from_its_prompt_alone(t2):
    assert not t1b.reader_mismatches(t2.dev, [w["q"] for w in t2.dev])
    assert not t1b.reader_mismatches(t2.pool, [w["q"] for w in t2.pool])
    assert not t1b.reader_mismatches(_all_families(5))


def test_the_reader_has_its_own_outcome_words_and_refuses_a_prompt_with_the_rule():
    assert {f: (s[1], s[2]) for f, s in W.SKIN.items()} == t1b.OUTCOME_WORDS
    w = _all_families(1)[0]
    with pytest.raises(ValueError):
        t1b.read_world(W.render(w, stated=True))
    head, rest = W.render(w).split("\n", 1)
    x = w["names"][w["trials"][0][0]]
    assert x in rest
    with pytest.raises(ValueError):                                  # a trial names someone not in the list
        t1b.read_world(head + "\n" + rest.replace(x, "Zorblat"))
    assert t1b.read_world(W.render(w).replace(x, "Zorblat"))["names"][w["trials"][0][0]] == "Zorblat"   # renamed throughout: another world
    bad = dict(w, outs=[not o for o in w["outs"]])                   # a world stored with other outcomes than its prompt shows
    assert t1b.reader_mismatches([bad], [W.render(w)])


def test_hashes_are_recorded_before_verdicts_and_a_changed_file_is_named(tmp_path):
    led, f, g = tmp_path / "hashes.jsonl", tmp_path / "a.json", tmp_path / "b.json"
    f.write_text(json.dumps({"dev": ["Answer: x"]}), encoding="utf-8")
    g.write_text("{}", encoding="utf-8")
    t1b.record_hash(led, f)
    assert t1b.verify_hashes(led, [f]) == []
    assert t1b.verify_hashes(led, [f, g]) == ["b.json: not in the hash ledger"]
    f.write_text(json.dumps({"dev": ["Answer: y"]}), encoding="utf-8")
    assert t1b.verify_hashes(led, [f]) == ["a.json: its bytes changed after they were hashed"]
    t1b.record_hash(led, f)                       # a deliberate re-store is a new ledger line; the last line counts
    assert t1b.verify_hashes(led, [f]) == []


def test_the_tracking_file_holds_one_line_per_reading(tmp_path):
    js = [{"valid": True, "new": True, "worked": True}, {"valid": True, "new": False, "worked": False},
          {"valid": False, "new": False, "worked": False}, {"valid": True, "new": True, "worked": False}]
    line = t1b.track_line("qwen__FRp__s0", "qwen", js, ["trained", "trained", "held_out", "held_out"], "abc", "382d")
    assert line["trained"] == {"n": 2, "well_formed": 1.0, "new": 0.5, "worked": 0.5, "worked_given_new": 1.0}
    assert line["held_out"] == {"n": 2, "well_formed": 0.5, "new": 0.5, "worked": 0.0, "worked_given_new": 0.0}
    t1b.append_track(tmp_path / "track.jsonl", line)
    t1b.append_track(tmp_path / "track.jsonl", line)
    assert len((tmp_path / "track.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_same_layout_reports_identity_and_the_first_difference():
    assert t1b.same_layout(["a", "b"], ["a", "b"]) == {"n": 2, "identical": True, "n_differ": 0, "first_differ": None}
    assert t1b.same_layout(["a", "b", "c"], ["a", "x", "y"])["first_differ"] == 1
    assert not t1b.same_layout(["a"], ["a", "b"])["identical"]
