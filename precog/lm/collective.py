"""Collective evolution: is a group of separate models, evolved as a group, more than its best member? (PLAN.md Part V)

Five members. A member is a base model ("body") plus usually one adapter. No weights ever pass between members; a child is
trained from its body's BASE weights on solutions whose answers code has checked. Every generation one member dies and one
child is born. Three arms, same founders, same problems, same training budget, same number of attempts:

  niche   a member's worth is the number of exam problems that only it solves (what the group would lose without it).
          The least worthy dies; the two most worthy are the child's body parent and teacher.
  score   the rule of 13 November (population.py): worth is accuracy on the problems that some other member solved.
          Everything else is as in niche, so niche minus score is the survival rule alone.
  mute    niche's survival rule, but nobody teaches anybody: a child learns from its body parent alone. Niche minus mute is
          the exchange alone. (The first design had five lineages without selection here. Planted learners that learn nothing
          showed that it credits the exchange with what selection does: PLAN.md Part V, "Simulation".)

How a child learns (the same in every arm). Its body parent attempts a fresh pool. Two more voices attempt only what it
failed, and their checked solutions teach the gap; its own checked solutions fill the rest of the set.
  niche, score   the voices are the other parent, and one member of the archive: the dead member that solves the most exam
                 problems no living member solves any more. The archive is how a lost skill can come back.
  mute           the voices are two more tries of the body parent itself (sampled). Same number of attempts, no second mind.

The founders are the two base models and three self-taught children (mute's way of learning), so no exchange has happened
before generation 1 in any arm.

After the last generation the founders and each arm's final five answer a test that no decision ever used, and the best
member of each of these groups (by exam) gets four more tries at what it failed there: the single mind with the group's
number of attempts.

Everything is stored raw and hashed before it is scored, and every decision is a pure function of stored answers. So `run`
resumes, and collective_read.py replays each decision from the answers alone. A trained member's name is the hash of its
training set, so a replay that chose anything differently would look for a member that does not exist.

This file is frozen by the prereg (with tasks.py, loop.py, population.py and the generation code); collective_read.py is not.
The orchestrator never imports torch.

  python -m precog.lm.collective bench|prep|run [--root R] [--runs N] [--quick]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np

from .. import config
from . import MODELS, collective_worker, loop, population, t1b, tasks, worker, worker3

TAGS = list(MODELS)
ARMS = ("niche", "score", "mute")
SLOTS = 5
TRIES = 5                     # attempts per problem on both sides of the deciding test: five members, or one member five times
TEMPS = (0.6, 1.0)            # the single mind's extra tries use whichever does better on part of the exam
VOICE_T = 0.8                 # temperature of the body parent's two extra voices (mute, founders)
MAX_TARGET = 256              # train_lora's target cut; longer solutions are left out, never cut (PLAN.md fork 11)
MAX_NEW = 300
BATCH = 96                    # prompts generated at a time; `bench` times it against LM.generate's 32
SEED0 = 500_000               # problem seeds of this study; 10_000+ are Part III's pools, 101/202/303 its splits
FULL = dict(exam=40, test=80, pool=45, n_train=600, gens=10, epochs=3, calib=10)
QUICK = dict(exam=3, test=3, pool=6, n_train=40, gens=2, epochs=1, calib=1)
FROZEN = ("collective", "collective_worker", "tasks", "loop", "population", "model", "worker", "worker3")


class Missing(Exception):
    """A read-only replay needs an answer that has not been produced yet."""


def _say(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _put(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    tmp.replace(path)


def sha(obj, n: int = 10) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()[:n]


def code_hashes(names=FROZEN) -> dict:
    here = Path(__file__).resolve().parent
    return {n: hashlib.sha256((here / f"{n}.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest() for n in names}


class Study:
    def __init__(self, root=None, runs: int = 6, sizes: dict | None = None, readonly: bool = False):
        self.root = Path(root) if root else config.DATA / "lm_collective"
        self.runs, self.z, self.readonly = int(runs), dict(sizes or FULL), readonly
        self.ledger = self.root / "hashes.jsonl"
        self._known = {json.loads(x)["file"] for x in self.ledger.read_text(encoding="utf-8").splitlines() if x.strip()} \
            if self.ledger.exists() else set()
        self._splits: dict[int, dict] = {}
        self._pools: dict[tuple, list] = {}
        self._ok: dict[tuple, np.ndarray] = {}

    # ---- problems
    def splits(self, r: int) -> dict:
        """Run r's own exam and test. They share no question with each other, with this run's training pools, or with the
        dev, test and final splits of Part III."""
        if r not in self._splits:
            seen = {it["q"] for items in tasks.eval_sets().values() for it in items}
            s = {w: tasks._make(SEED0 + 1000 * r + k, self.z[w], seen, f"r{r}{w}") for k, w in ((1, "exam"), (2, "test"))}
            self._splits[r] = dict(s, seen=seen)
        return self._splits[r]

    def pool(self, r: int, g: int) -> list[dict]:
        """Training problems of generation g (founders: g = 0, -1, -2). The same for every arm of the run."""
        if (r, g) not in self._pools:
            self._pools[(r, g)] = tasks._make(SEED0 + 1000 * r + 100 + g, self.z["pool"], set(self.splits(r)["seen"]), f"r{r}g{g}")
        return self._pools[(r, g)]

    # ---- answers
    def answers(self, m: dict, what: str, items: list[dict], sample: dict | None = None) -> list[str]:
        """Member m's answers to these items: from the store, or produced, stored and hashed."""
        if not items:
            return []
        name = f"{m['id']}__{what}.json"
        f, qids = self.root / "answers" / name, sha([it["q"] for it in items])
        if name in self._known and f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            if d["qids"] != qids or d["sample"] != sample:
                raise SystemExit(f"{name} holds answers to other questions or under other sampling")
            return d["out"]
        if self.readonly:
            raise Missing(name)
        out = collective_worker.generate(m["base"], [it["q"] for it in items], self.adapter(m), max_new_tokens=MAX_NEW, sample=sample, bs=BATCH)
        if len(out) != len(items):
            raise RuntimeError(f"{name}: {len(out)} answers to {len(items)} questions")
        _put(f, json.dumps({"member": m["id"], "what": what, "qids": qids, "sample": sample, "out": out}))
        t1b.record_hash(self.ledger, f)
        self._known.add(name)
        return out

    def adapter(self, m: dict):
        return None if m["id"].endswith("-base") else self.root / "adapters" / m["id"]

    def solved(self, m: dict, what: str, items: list[dict], sample: dict | None = None) -> np.ndarray:
        key = (m["id"], what, len(items))
        if key not in self._ok:
            self._ok[key] = np.array([tasks.correct(it, o) for it, o in zip(items, self.answers(m, what, items, sample))], bool)
            self._ok[key].setflags(write=False)
        return self._ok[key]

    def exam(self, r: int, m: dict) -> np.ndarray:
        return self.solved(m, f"r{r}-exam", self.splits(r)["exam"])

    def test(self, r: int, m: dict) -> np.ndarray:
        return self.solved(m, f"r{r}-test", self.splits(r)["test"])


# ---------------------------------------------------------------- who lives, who breeds, who is remembered
def only_me(oks: list[np.ndarray]) -> list[int]:
    """Problems that member j solves and no other member does: exactly what the group loses without j."""
    n = np.sum(oks, axis=0)
    return [int((ok & (n == 1)).sum()) for ok in oks]


def worth(arm: str, oks: list[np.ndarray]) -> list[float]:
    return population.peer_scores(oks) if arm == "score" else [float(x) for x in only_me(oks)]


def choose(arm: str, pop: list[dict], oks: list[np.ndarray]) -> tuple[int, int, int]:
    """(who dies, first parent, second parent). Equal worth is settled by exam accuracy, then the older member goes first."""
    w = worth(arm, oks)
    order = sorted(range(len(pop)), key=lambda j: (w[j], float(oks[j].mean()), pop[j]["born"], pop[j]["id"]))
    return order[0], order[-1], order[-2]


def recall(dead: list[dict], dead_oks: list[np.ndarray], living_oks: list[np.ndarray]) -> tuple[int, int]:
    """(index, count): the dead member that solves the most exam problems no living member solves. Ties: the more accurate,
    then the more recently dead."""
    lost = ~np.any(living_oks, axis=0)
    n = [int((ok & lost).sum()) for ok in dead_oks]
    k = max(range(len(dead)), key=lambda j: (n[j], float(dead_oks[j].mean()), j))
    return k, n[k]


# ---------------------------------------------------------------- how a child learns
_MARK = re.compile(r"answer\s*[:=]", re.IGNORECASE)


def shows_work(out: str) -> bool:
    """More than a bare answer: at least four words or numbers before the final answer (its marker, or else the last line)."""
    hits = list(_MARK.finditer(out))
    body = out[:hits[-1].start()] if hits else "\n".join([x for x in out.splitlines() if x.strip()][:-1])
    return len(re.findall(r"\w+", body)) >= 4


def _rows(items: list[dict], outs: list[str]) -> list[dict]:
    return [dict(it, out=o, ok=bool(tasks.correct(it, o))) for it, o in zip(items, outs)]


def gap_rows(failed: list[dict], heard: list[list[dict]], rng: random.Random) -> list[dict]:
    """One checked solution per failed problem that some voice solved: one that shows its work if there is one."""
    out = []
    for k in range(len(failed)):
        c = [dict(v[k], voice=j) for j, v in enumerate(heard) if v[k]["ok"]]
        c = [x for x in c if shows_work(x["out"])] or c
        if c:
            out.append(rng.choice(c))
    return out


def lesson(st: Study, r: int, g: int, body: dict, voices: list[dict]) -> tuple[list, dict]:
    """The child's training set. voices: {"who": member} or {"try": k} (the body parent again, sampled)."""
    items = st.pool(r, g)
    own = _rows(items, st.answers(body, f"r{r}-g{g}", items))
    failed = [it for it, x in zip(items, own) if not x["ok"]]
    heard = []
    for v in voices:
        if "who" in v:
            heard.append(_rows(failed, st.answers(v["who"], f"r{r}-g{g}-gap-{sha([it['q'] for it in failed])}", failed)))
        else:
            s = {"temperature": VOICE_T, "top_p": 1.0, "top_k": 0, "seed": 10_000 * (r + 1) + 100 * (g + 10) + v["try"]}
            heard.append(_rows(failed, st.answers(body, f"r{r}-g{g}-try{v['try']}", failed, sample=s)))
    # leave out what the trainer would cut: a cut target loses its answer line
    texts = sorted({x["out"] for rows in [own, *heard] for x in rows if x["ok"]})
    n_tok = token_counts(st, body["base"], texts)
    for rows in [own, *heard]:
        for x in rows:
            x["too_long"] = x["ok"] and n_tok[x["out"]] > MAX_TARGET
            if x["too_long"]:
                x["ok"] = False
    cut = sum(x["too_long"] for x in own)
    rng = random.Random(f"lesson {r} {g}")
    gap = gap_rows(failed, heard, rng)
    chosen, comp = loop.build_set("mutual", own, gap, st.z["n_train"], rng)       # gap holds only what the parent really failed
    by_voice = [sum(1 for x in chosen if x.get("voice") == j) for j in range(len(voices))]
    return [[x["q"], x["out"]] for x in chosen], {
        "pool": f"r{r}-g{g}", "own_solved": len(items) - len(failed), "failed": len(failed), "gap_solved": len(gap), "own_too_long": cut,
        "n": len(chosen), **comp, "from_voice": by_voice, "worked": sum(shows_work(x["out"]) for x in chosen)}


def token_counts(st: Study, tag: str, texts: list[str]) -> dict:
    """Length of each text in this body's tokens, stored because a replay must not need the tokenizer."""
    f = st.root / "tokens" / f"{tag}__{sha(texts)}.json"
    if f.exists():
        return dict(zip(texts, json.loads(f.read_text(encoding="utf-8"))))
    if st.readonly:
        raise Missing(f.name)
    n = worker3.tokens(tag, count=texts)["count"] if texts else []
    _put(f, json.dumps(n))
    return dict(zip(texts, n))


def birth(st: Study, r: int, g: int, body: dict, voices: list[dict]) -> tuple[dict, dict]:
    ex, info = lesson(st, r, g, body, voices)
    seed = 1000 * r + 100 + g
    child = {"id": f"{body['base']}-{sha([ex, seed, st.z['epochs']])}", "base": body["base"], "born": g}
    info = dict(info, child=child["id"], body=body["id"], voices=[v["who"]["id"] if "who" in v else f"try{v['try']}" for v in voices])
    out = st.root / "adapters" / child["id"]
    if not st.readonly and not (out / "train_info.json").exists():
        _put(st.root / "trainsets" / f"{child['id']}.json", json.dumps({"info": info, "seed": seed, "examples": ex}))
        t = worker.train(body["base"], [tuple(e) for e in ex], out, seed=seed, epochs=st.z["epochs"])
        _say(f"born {child['id']} n={info['n']} gap={info['from_partner_gap']} {t['seconds']}s peak {t.get('peak_vram_gb')} GB")
    return child, info


# ---------------------------------------------------------------- the arms
def founders(st: Study, r: int) -> tuple[list[dict], list[dict]]:
    """Two base models and three self-taught children: one of each body, and a third whose body alternates over the runs."""
    pop = [{"id": f"{t}-base", "base": t, "born": -9} for t in TAGS]
    log = []
    for k, t in enumerate((TAGS[0], TAGS[1], TAGS[r % 2])):
        child, info = birth(st, r, -k, pop[TAGS.index(t)], [{"try": 1}, {"try": 2}])
        pop.append(child)
        log.append(info)
    return pop, log


def step(st: Study, r: int, g: int, arm: str, pop: list[dict], dead: list[dict]) -> tuple[list[dict], list[dict], dict]:
    oks = [st.exam(r, m) for m in pop]
    d, a, b = choose(arm, pop, oks)
    left = [j for j in range(len(pop)) if j != d]
    dead = dead + [pop[d]]
    k, n = recall(dead, [st.exam(r, m) for m in dead], [oks[j] for j in left])
    body, other = (pop[a], pop[b]) if random.Random(f"body {r} {g}").random() < 0.5 else (pop[b], pop[a])
    voices = [{"try": 1}, {"try": 2}] if arm == "mute" else [{"who": other}, {"who": dead[k]}]
    child, info = birth(st, r, g, body, voices)
    return [pop[j] for j in left] + [child], dead, dict(info, g=g, died=pop[d]["id"], worth=worth(arm, oks), members=[m["id"] for m in pop],
                                                      lost_problems_a_dead_member_solves=n)


def evolve(st: Study, r: int, arm: str, start: list[dict]) -> dict:
    pop, dead, log = list(start), [], []
    for g in range(1, st.z["gens"] + 1):
        pop, dead, info = step(st, r, g, arm, pop, dead)
        log.append(info)
        if not st.readonly:
            st.exam(r, pop[-1])
            _say(f"run {r} {arm} generation {g}: {info['died']} -> {info['child']}  bodies {[sum(m['base'] == t for m in pop) for t in TAGS]}")
    return {"final": pop, "log": log}


def single_mind(st: Study, r: int, pop: list[dict]) -> dict:
    """The best member by exam accuracy, with TRIES attempts per problem: its greedy answer, then sampled tries at what that
    failed. The temperature is the better of TEMPS on the first `calib` exam problems of each cell (ties: the lower)."""
    best = max(pop, key=lambda m: (float(st.exam(r, m).mean()), m["id"]))
    seen: dict = {}
    part = []
    for j, it in enumerate(st.splits(r)["exam"]):
        c = (it["family"], it["level"])
        seen[c] = seen.get(c, 0) + 1
        if seen[c] <= st.z["calib"]:
            part.append(j)
    miss = [st.splits(r)["exam"][j] for j in part if not st.exam(r, best)[j]]
    got = {t: int(any_try(st, best, f"r{r}-calib-t{t}", miss, t, 7_000_000 + 1000 * r).sum()) for t in TEMPS}
    t = max(TEMPS, key=lambda x: (got[x], -x))
    items, ok = st.splits(r)["test"], st.test(r, best).copy()
    left = [j for j in range(len(items)) if not ok[j]]
    ok[left] = any_try(st, best, f"r{r}-test-t{t}", [items[j] for j in left], t, 8_000_000 + 1000 * r)
    return {"member": best["id"], "temperature": t, "calibration": {str(k): v for k, v in got.items()}, "ok": ok}


def any_try(st: Study, m: dict, what: str, items: list[dict], t: float, seed: int) -> np.ndarray:
    ok = np.zeros(len(items), bool)
    for k in range(1, TRIES):
        ok |= st.solved(m, f"{what}-try{k}", items, {"temperature": t, "top_p": 1.0, "top_k": 0, "seed": seed + k})
    return ok


def one_run(st: Study, r: int) -> dict:
    """Everything of run r: produced if missing, or (readonly) replayed from the stored answers."""
    start, flog = founders(st, r)
    for m in start:
        st.exam(r, m)
    arms = {arm: evolve(st, r, arm, start) for arm in ARMS}
    out = {"founders": start, "founder_log": flog, "arms": arms, "founders_test": [st.test(r, m) for m in start],
           "founders_single": single_mind(st, r, start)}
    for arm in ARMS:
        arms[arm]["test"] = [st.test(r, m) for m in arms[arm]["final"]]
        arms[arm]["exam"] = [st.exam(r, m) for m in arms[arm]["final"]]
        arms[arm]["single"] = single_mind(st, r, arms[arm]["final"])
    return out


# ---------------------------------------------------------------- commands
def prep(st: Study) -> None:
    from . import collective_read
    f = st.root / "prereg.json"
    plan = {"runs": st.runs, "sizes": st.z, "arms": ARMS, "tries": TRIES, "temps": TEMPS, "voice_temperature": VOICE_T, "batch": BATCH}
    if f.exists():
        check(st, json.loads(f.read_text(encoding="utf-8")), plan)
        _say("prep: already frozen, same code and plan")
        return
    _put(f, json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": plan, "code": code_hashes(),
                        "read_code": code_hashes(("collective_read",)), "models": dict(MODELS), "rule": collective_read.RULE}, indent=1))
    _say(f"prep: frozen in {f}")


def check(st: Study, pre: dict, plan: dict | None = None) -> None:
    now = code_hashes()
    if pre["code"] != now:
        raise SystemExit(f"{st.root} was frozen with other code: {[k for k in now if pre['code'].get(k) != now[k]]}")
    if plan is not None and json.loads(json.dumps(plan)) != pre["plan"]:
        raise SystemExit(f"{st.root} was frozen with another plan: {pre['plan']} (asked for {plan})")


def load(root=None, quick: bool = False, runs: int | None = None, readonly: bool = False) -> Study:
    root = Path(root) if root else config.DATA / ("lm_collective_quick" if quick else "lm_collective")
    return Study(root, runs if runs is not None else (1 if quick else 6), QUICK if quick else FULL, readonly)


def bench(st: Study) -> None:
    """Seconds per prompt for both base models at batch 32 and at BATCH, on training problems of a run that is never used.
    Writes nothing but bench.json, and no answer of it enters the study. Stops if BATCH changes more than a tenth of the verdicts:
    batching moves a few answers by rounding, but more than that means the larger batch is broken."""
    items, out, broken = tasks._make(SEED0 - 1, 10, set(), "bench"), {}, []
    for t in TAGS:
        got = {}
        for bs in (32, BATCH):
            t0 = time.time()
            got[bs] = collective_worker.generate(t, [it["q"] for it in items], max_new_tokens=MAX_NEW, bs=bs)
            out[f"{t} batch {bs}"] = round((time.time() - t0) / len(items), 4)
        ok = {bs: [tasks.correct(it, o) for it, o in zip(items, v)] for bs, v in got.items()}
        out[f"{t} solved"] = {bs: sum(v) for bs, v in ok.items()}
        out[f"{t} verdicts that differ"] = d = sum(a != b for a, b in zip(*ok.values()))
        broken += [t] * (d > len(items) / 10)
    # work of one planted run at full size (collective_sim, 2026-12-11): prompts per body, trainings of about 75 s
    out["hours per run at this speed"] = round((136_000 * out[f"qwen batch {BATCH}"] + 41_000 * out[f"smol batch {BATCH}"] + 33 * 75) / 3600, 1)
    _put(st.root / "bench.json", json.dumps(out, indent=1))
    _say("bench (seconds per prompt, loading included): " + json.dumps(out))
    if broken:
        raise SystemExit(f"batch {BATCH} changes more than a tenth of the verdicts of {broken}")


def run(st: Study) -> None:
    f = st.root / "prereg.json"
    if not f.exists():
        raise SystemExit("run prep first: the rule is written down before any answer exists")
    pre = json.loads(f.read_text(encoding="utf-8"))
    check(st, pre)
    if pre["plan"]["sizes"] != st.z or pre["plan"]["runs"] != st.runs:
        raise SystemExit(f"this folder's plan is {pre['plan']['runs']} runs at {pre['plan']['sizes']}")
    for r in range(st.runs):
        one_run(st, r)
        _say(f"run {r}: done")                  # no score is printed before the reading


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="precog.lm.collective")
    ap.add_argument("cmd", choices=("bench", "prep", "run"))
    ap.add_argument("--root", default=None)
    ap.add_argument("--runs", type=int, default=None, help="independent runs; fixed by prep")
    ap.add_argument("--quick", action="store_true", help="smoke run with the real models: tiny sizes, one run; never a result")
    a = ap.parse_args(argv)
    st = load(a.root, a.quick, a.runs)
    {"bench": bench, "prep": prep, "run": run}[a.cmd](st)


if __name__ == "__main__":
    main()
