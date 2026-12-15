"""The whole first-reading pipeline on CPU, with planted agents standing in for the models.

The worker is replaced by agents whose behaviour is known exactly (a copier as the base model; a guesser, the
frozen tweak rule and the exact solver as the three adapters). prep -> run -> summary must then report what
enumeration says: the right worked rates, the right differences, zero evidence difference for the guesser."""
import json
import random
from pathlib import Path

from precog import config
from precog.lm import idea, worker
from precog.lm import worlds as W


def test_planted_agents_through_prep_run_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    cfg = idea.Cfg(quick=True)
    cfg.cal_pairs, cfg.dev_pairs, cfg.per_cell, cfg.seeds = 150, 100, 20, (0, 1, 2)
    idea.prep(cfg)
    pre = json.loads((cfg.root / "prereg.json").read_text(encoding="utf-8"))
    dev = idea._jl(cfg.root / "worlds" / "dev.jsonl")
    assert len(dev) == 2 * cfg.dev_pairs * 8 and {w["side"] for w in dev} == {"trained", "held_out"}
    assert {w["family"] for s in cfg.seeds for w in idea._jl(cfg.root / "worlds" / f"pool_s{s}.jsonl")} == set(idea.TRAINED)

    by_q = {w["q"]: (w, idea._cell(w)) for w in dev}
    by_q.update({W.render(W.halved(w)): (W.halved(w), idea._cell(w)) for w in dev if w["side"] == "trained"})
    rng, calls = random.Random(0), {"gen": 0, "train": 0}

    def fake_generate(tag, questions, adapter=None, damage=None, max_new_tokens=300):
        calls["gen"] += 1
        arm = Path(str(adapter)).name.split("__")[1] if adapter else "base"
        assert max_new_tokens == (32 if adapter else 300)
        out = []
        for q in questions:
            w, cell = by_q[q]
            if arm == "base":      # a copier: always repeats the first shown trial
                out.append("Let me think.\nAnswer: " + W.show(w, w["trials"][0]))
                continue
            dist = {"R": lambda: W.tweak_rules(w)["guess"], "L": lambda: W.tweak_rules(w)[pre["frozen"][cell]["tweak"]], "O": lambda: W.solver(w)}[arm]()
            out.append("Answer: " + W.show(w, W.draw(dist, rng)))
        return out

    def fake_train(tag, examples, out_dir, seed, epochs, damage=None):
        calls["train"] += 1
        assert len(examples) == cfg.per_cell * 4 and all(t.startswith("Answer: ") for _, t in examples)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        info = {"n_examples": len(examples), "seconds": 0.0, "peak_vram_gb": 0.0, "loss_first": 1.0, "loss_last": 0.5, "steps": 1}
        Path(out_dir, "train_info.json").write_text(json.dumps(info), encoding="utf-8")
        return info

    monkeypatch.setattr(worker, "generate", fake_generate)
    monkeypatch.setattr(worker, "train", fake_train)
    idea.run(cfg)
    assert calls == {"gen": 2 + 18, "train": 18}
    idea.run(cfg)                                   # resumable: a second call does no work
    assert calls == {"gen": 20, "train": 18}

    # training answers: every one is a new action in its own world, and the three arms differ as they should
    rate = {}
    for arm in idea.ARMS:
        ts = json.loads((cfg.root / "trainsets" / f"qwen__{arm}__n{cfg.per_cell * 4}__s0.json").read_text(encoding="utf-8"))
        rate[arm] = ts["target_pass_rate"]
        pool = {w["q"]: w for w in idea._jl(cfg.root / "worlds" / "pool_s0.jsonl")}
        for q, target in ts["examples"]:
            j = W.judge(pool[q], target)
            assert j["valid"] and j["new"]
    assert rate["R"] < rate["L"] < rate["O"] and rate["O"] > 0.9

    out = idea.summary(cfg)
    line = out["lines"]["trained"]
    assert line["guess"] < line["tweak"] < line["counter"] <= line["solver"] + 1e-9
    assert "sibling" in out["lines"]["held_out"] and abs(out["lines"]["held_out"]["sibling"] - out["lines"]["held_out"]["guess"]) < 0.1
    base = out["variants"]["qwen__base"]["trained"]
    assert base["well_formed"] == 1.0 and base["new"] == 0.0 and base["worked"] == 0.0 and base["copied_a_trial"] == 1.0
    n = cfg.per_cell * 4
    for tag in idea.TAGS:
        for side in ("trained", "held_out"):
            want = out["lines"][side]
            got = {a: sum(out["variants"][f"{tag}__{a}__n{n}__s{s}"][side]["worked"] for s in cfg.seeds) / 3 for a in idea.ARMS}
            assert abs(got["R"] - want["guess"]) < 0.05 and abs(got["L"] - want["tweak"]) < 0.05 and abs(got["O"] - want["solver"]) < 0.05, (tag, side, got, want)
            for a, b, exp in (("L", "R", want["tweak"] - want["guess"]), ("O", "R", want["solver"] - want["guess"]), ("O", "L", want["solver"] - want["tweak"])):
                c = out["contrasts"][f"{tag} {idea.ARMS[a]} minus {idea.ARMS[b]}, {n} examples"][side]
                est, lo, hi = c["all_worlds"]["by_worlds"]
                assert lo <= est <= hi and abs(est - exp) < 0.06 and len(c["all_worlds"]["per_seed"]) == 3
            assert abs(sum(out["variants"][f"{tag}__R__n{n}__s{s}"][side]["evidence_difference"] for s in cfg.seeds) / 3) < 0.06   # a guesser ignores evidence
            assert out["variants"][f"{tag}__O__n{n}__s0"][side]["evidence_difference"] > 0.3
        g = out["gates"][tag]
        assert g["taught_adapter"] == "solver-taught" and g["movable_pass"] and g["tracks_evidence_pass"]
        assert g["halved_evidence_drop_net_of_guess"][0] > 0
