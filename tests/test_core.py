"""CPU-only tests: the whole loop on the mock adapter, plus capture invariants on a toy attention module."""
import json

import numpy as np
import pytest

from precog import config, tasks
from precog.adapters import get_adapter
from precog.evaluate import MockEvaluator
from precog.lint import lint_prompt
from precog.schemas import CaptureSpec, GenRequest
from precog.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def test_task_set_is_fixed_and_balanced():
    a, b = tasks.build(), tasks.build()
    assert [t.model_dump() for t in a] == [t.model_dump() for t in b]
    assert len(a) == 120
    assert sum(t.split == "dev" for t in a) == 60
    assert len({t.id for t in a}) == 120
    for t in a:
        assert t.requirements and len({r.id for r in t.requirements}) == len(t.requirements)
        for r in t.requirements:
            if r.kind == "vqa":
                assert r.question
            if r.kind == "spatial":
                assert r.obj and r.obj2 and r.rel
            if r.kind == "count":
                assert r.n


def test_request_key_stable_and_sensitive():
    r = GenRequest(model="mock", prompt="a dog", seed=1)
    assert r.key() == GenRequest(model="mock", prompt="a dog", seed=1).key()
    assert r.key() != GenRequest(model="mock", prompt="a dog", seed=2).key()
    assert r.key() != GenRequest(model="mock", prompt="a dog", seed=1, guidance=6.0).key()


def test_mock_loop_deterministic_and_recorded(store):
    ad = get_adapter("mock")
    req = GenRequest(model="mock", prompt="a red bicycle", seed=7)
    r1 = ad.generate(req, store)
    r2 = ad.generate(req, store)
    r3 = ad.generate(req, store, CaptureSpec())
    assert r1.image_sha == r2.image_sha == r3.image_sha
    assert ad.generate(GenRequest(model="mock", prompt="a red bicycle", seed=8), store).image_sha != r1.image_sha
    assert store.image_path(r1.image_sha).exists()
    store.add_generation(r1, task_id="single-00", arm="A")
    assert store.has_generation(req.key(), "single-00", "A")
    assert not store.has_generation(req.key(), "single-00", "B")
    arr = np.load(store.arrays_path(r3.capture_sha))
    assert arr["attn"].shape[0] == 3 and arr["attn"].shape[-1] == 16


def test_arrays_are_content_addressed(store):
    a = store.put_arrays({"x": np.arange(6).reshape(2, 3)})
    assert a == store.put_arrays({"x": np.arange(6).reshape(2, 3)})
    assert a != store.put_arrays({"x": np.arange(6).reshape(3, 2)})


def test_lint_flags_truncation():
    ad = get_adapter("mock")
    assert not lint_prompt(ad, "a dog")["truncated"]
    long = lint_prompt(ad, " ".join(f"w{i}" for i in range(100)))
    assert long["truncated"] and long["tokens"] == 100 and long["limit"] == 75
    assert long["dropped_tokens"][0] == "w75"


def test_eval_report_labels_agreement(store, tmp_path, monkeypatch):
    from precog import report
    monkeypatch.setattr(config, "TASKS", tmp_path / "tasks.jsonl")
    tasks.write(config.TASKS)
    ad, ev = get_adapter("mock"), MockEvaluator()
    ts = tasks.load(config.TASKS)[:12]
    for t in ts:
        for s in (0, 1):
            r = ad.generate(GenRequest(model="mock", prompt=t.prompt, seed=s), store)
            store.add_generation(r, task_id=t.id, arm="A")
            from PIL import Image
            store.add_verdicts(r.image_sha, t.id, ev.name, ev.evaluate(Image.open(store.image_path(r.image_sha)), r.image_sha, t))
    out = tmp_path / "report.html"
    assert report.gallery(store, out, evaluator="mock") == 24
    assert "mean fraction" in out.read_text(encoding="utf-8")
    sheet = tmp_path / "label.html"
    assert report.label_sheet(store, sheet, n=10) == 10
    assert "✓" not in sheet.read_text(encoding="utf-8")  # the sheet must not leak evaluator verdicts
    # label everything exactly as the evaluator did -> agreement must be 1.0
    labels = {f'{e["image_sha"]}|{e["task_id"]}|{e["req_id"]}': str(e["passed"]) for e in store.q("SELECT * FROM evaluations")}
    lf = tmp_path / "labels.json"
    lf.write_text(json.dumps({"sheet": "t", "labels": labels}))
    assert report.import_labels(store, lf) == len(labels)
    ag = report.agreement(store, evaluator="mock")
    assert ag["by_kind"] and all(s["agreement"] == 1.0 for s in ag["by_kind"].values())


def test_capture_is_read_only_on_toy_attention():
    torch = pytest.importorskip("torch")
    from precog.capture import AttnCapture

    class Attn(torch.nn.Module):
        heads = 2

        def __init__(self):
            super().__init__()
            self.to_q, self.to_k, self.to_v = (torch.nn.Linear(8, 8), torch.nn.Linear(6, 8), torch.nn.Linear(6, 8))

        def forward(self, hidden_states, encoder_hidden_states=None):
            q, k, v = self.to_q(hidden_states), self.to_k(encoder_hidden_states), self.to_v(encoder_hidden_states)
            return torch.softmax(q @ k.transpose(-1, -2), -1) @ v

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blk = torch.nn.ModuleDict({"attn2": Attn()})

        def forward(self, x, c):
            return self.blk["attn2"](x, encoder_hidden_states=c)

    torch.manual_seed(0)
    net, x, c = Net(), torch.randn(2, 16, 8), torch.randn(2, 5, 6)
    base = net(x, c)
    cap = AttnCapture(net, CaptureSpec(steps=[0], layer_regex="attn2$", res=2))
    assert torch.equal(net(x, c), base)
    res = cap.result()
    assert res["attn"].shape == (1, 5, 2, 2)
    # attention over tokens sums to 1 at every pooled location
    assert np.allclose(res["attn"].astype(np.float32).sum(1), 1.0, atol=1e-2)
    cap.detach()
    assert torch.equal(net(x, c), base)


def test_vlm_input_is_never_upscaled_past_cap():
    """Regression: a tall crop used to be resized to 768 wide, e.g. 200x1000 -> 768x3840."""
    from PIL import Image
    from precog.evaluate import _fit
    for size in [(200, 1000), (1000, 200), (1024, 1024), (40, 30), (500, 400), (3, 900)]:
        out = _fit(Image.new("RGB", size))
        assert max(out.size) <= 768 and min(out.size) >= 3
        if max(size) >= 224:
            assert max(out.size) <= max(size)
    assert _fit(Image.new("RGB", (200, 1000))).size == (154, 768)
    assert _fit(Image.new("RGB", (500, 400))).size == (500, 400)


def test_token_span_and_attention_features():
    pytest.importorskip("transformers")
    from precog import analysis
    from precog.schemas import Requirement
    try:
        span = analysis.token_span("a photo of two trucks", "truck")
    except Exception:
        pytest.skip("CLIP tokenizer not cached")
    assert span == [5]
    assert analysis.token_span("a cat", "dog") is None
    attn = np.zeros((3, 77, 16, 16), np.float32)
    attn[:, 5, 8, 2] = 1.0   # truck token attends to the left
    attn[:, 2, 8, 13] = 1.0  # "photo" token attends to the right
    r = Requirement(id="r0", kind="spatial", obj="truck", obj2="photo", rel="left of", text="x")
    f = analysis.attention_features(attn, "a photo of two trucks", r)
    assert f.shape == (56,) and f[-2:].tolist() == [0.0, 0.0]
    cos, dx, dy, agree = f[14:18]
    assert cos == 0 and dx < 0 and abs(dy) < 1e-9 and agree > 0  # truck is left of photo: 'left of' agrees


def test_bootstrap_auc_separates_signal_from_noise():
    pytest.importorskip("sklearn")
    from precog import analysis
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    groups = np.repeat(np.arange(60), 10)
    res = analysis.boot(y, {"noise": rng.random(600), "signal": y + rng.normal(0, 0.5, 600)}, groups, n=200)
    assert 0.4 < res["noise"]["auc"] < 0.6 and res["signal"]["auc"] > 0.85
    assert res["signal"]["delta_vs_noise"][1] > 0  # CI lower bound above zero


def test_request_key_unchanged_by_optional_intervention_field():
    r = GenRequest(model="mock", prompt="a dog", seed=1)
    assert "intervention" not in r.model_dump(exclude_none=True)
    assert r.key() != GenRequest(model="mock", prompt="a dog", seed=1, intervention={"type": "mean_ablate", "encoder": 0, "layer": 1, "comp": "attn"}).key()


def test_artifact_writes_are_atomic(store, monkeypatch):
    """Regression (2026-11-11 crash): a write interrupted mid-way must not leave a file at the final path."""
    import os
    from PIL import Image

    def boom(src, dst):
        raise OSError("simulated crash before rename")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        store.put_image(Image.new("RGB", (8, 8), "red"))
    monkeypatch.undo()
    sha = store.put_image(Image.new("RGB", (8, 8), "red"))
    assert Image.open(store.image_path(sha)).size == (8, 8)
    assert not [p for p in store.art.rglob("*") if p.suffix == ".png" and p.stem != sha]


def test_seed_selection_cannot_beat_random_without_seed_information():
    """Review 2026-11-12: a predictor identical across seeds of a prompt showed a spurious -0.07 'gain'."""
    from precog import analysis
    rng = np.random.default_rng(0)
    rows, allp = [], {"const": {}, "oracle": {}}
    gid = 0
    for task in range(30):
        base = 0.3 + 1e-12 * rng.random()  # float noise must not break ties
        for seed in range(8):
            y = int(rng.random() < 0.5)
            rows.append({"gen_id": gid, "task": f"t{task}", "arm": "A", "req": "r0", "y": y})
            allp["const"][(gid, "r0")] = base + 1e-13 * rng.random()
            allp["oracle"][(gid, "r0")] = float(y)
            gid += 1
    out = analysis.seed_selection(rows, allp)
    assert out["const"]["all"]["chosen"] == out["const"]["all"]["random"]
    assert out["oracle"]["all"]["chosen"] == out["oracle"]["all"]["oracle"]
    assert out["const"]["all"]["cells"] == 30 and out["const"]["varying"]["cells"] <= 30


def test_attention_features_respect_decision_time():
    from precog import analysis
    block = 2 * analysis.N_MAP + 4
    Xa = np.arange(2 * (3 * block + 2), dtype=float).reshape(2, -1)
    upto3 = analysis._attn_upto(Xa, [0, 3, 6], 3)
    assert upto3.shape[1] == 2 * block + 2
    assert not np.isin(Xa[:, 2 * block:3 * block], upto3[:, :-2]).any()  # nothing from step 6 leaks in
