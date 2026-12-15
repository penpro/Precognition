import json
import types

import pytest

from precog.lm import idea


@pytest.fixture(scope="session")
def t2(tmp_path_factory):
    """T2's 3,200 dev worlds, pool_s0 and frozen reference rules, made by T2's own code (idea.prep at T2's sizes, seed 0;
    about 16 s once per session). The T3a numbers the design measured are exact on these worlds."""
    root = tmp_path_factory.mktemp("t2")
    (root / "worlds").mkdir()
    cfg = types.SimpleNamespace(root=root, quick=False, cal_pairs=1000, dev_pairs=200, per_cell=600, seeds=(0,), small=None, epochs=3)
    idea.prep(cfg)
    return types.SimpleNamespace(cfg=cfg, root=root, dev=idea._jl(root / "worlds" / "dev.jsonl"),
                                 pool=idea._jl(root / "worlds" / "pool_s0.jsonl"),
                                 frozen=json.loads((root / "prereg.json").read_text(encoding="utf-8"))["frozen"])
