"""The inspiration lever: random variation of strategies, each kept or dropped by running it in hidden-rule worlds.

PLAN.md section 21b. A strategy is a short scoring rule in a tiny language that this module interprets: every
untried action gets a score, and the best-scoring actions are played (ties shared). Model text is never executed: a
model's proposal is parsed into this fixed structure or rejected with a reason.

Proposers, all with the same search around them (the same first population, archive and budget; every proposer
works from the same parents in each new strategy: the best so far and five others drawn from the top of the archive):
  blind          random edits and crossovers of those parents, plus fresh random strategies: the dice, the control
  hill           the same edits, always starting from the best so far: dice that climb, the second control
  qwen / smol    the model writes a new strategy after seeing those parents and their scores, sampled at a chosen
                 temperature, with a random nudge in some prompts: the "inspiration"
A model is credited with an idea only where it beats the better of the two dice. A dice control can be matched to a
finished model run (--match), so that it makes exactly as many usable proposals in each round as the model did: the
model's unusable outputs then cost it nothing but time, and "after N usable proposals" compares proposers.
Selection sees only the search worlds (trained families trio and relay). The check worlds (same families, other
draws) show how much of a score is luck of the draw. The held-out families (alloy, dance) and the sealed family choir
are read only at the end and never by selection, and are read on the archive's top 24 as well as the single best:
one strategy's held-out score is a noisy, search-dependent read (PLAN.md section 21c).

Levers: --budget (proposals), --batch (per round), --wild (dice: share of fresh random strategies; model: share of
nudged prompts), --temperature, --top-p, --tokens (longest proposal), --archive, --terms, --seed, --pairs, --match,
--grammar (models: an answer the parser cannot read is asked for again, held token by token to the language, so every
proposal is usable; grammar.py).

  python -m precog.lm.inspire search --proposer blind [--budget 2000] [--seed 0]        CPU
  python -m precog.lm.inspire search --proposer qwen [--temperature 0.7] [--seed 0]     GPU, through worker.py
  python -m precog.lm.inspire search --proposer blind --seed 0 --match <model run folder>    CPU: the matched control
  python -m precog.lm.inspire report                                                    CPU: every run side by side
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np

from .. import config
from . import worker
from . import worlds as W

# ---------------------------------------------------------------- the language
KINDS = ("item", "pair", "prec")
STATS = ("s", "f", "net", "won", "lost", "safe", "bad", "unseen", "rate")
AGGS = ("sum", "min", "max")
NEARS = ("near_success", "near_failure")
TERMS = [(g, k, s) for g in AGGS for k in KINDS for s in STATS] + [(n, k, None) for n in NEARS for k in KINDS]
INDEX = {t: i for i, t in enumerate(TERMS)}
MAX_WEIGHT = 9                      # what a proposal may write
BLIND_WEIGHTS = tuple(w for w in range(-MAX_WEIGHT, MAX_WEIGHT + 1) if w)   # the dice may write every weight a model may
DICE = ("blind", "hill")
TOP = 24                            # the archive's top, read on every world set at the end
C = 35                              # most untried actions any world has (groups: 35 minus the trials)

LANGUAGE = (
    "A strategy gives every untried combination a score; the highest score is played.\n"
    "A strategy is a sum of at most {terms} terms. Each term is a whole number from 1 to 9 times a feature, joined by + or -, "
    "written like the strategies listed below.\n"
    "Features:\n"
    "  sum(K,S), min(K,S), max(K,S): the total, smallest or largest of S over the parts of kind K in the combination\n"
    "  near_success(K), near_failure(K): the most parts of kind K it shares with one tried combination that worked, or that failed\n"
    "Kinds K: item = one member (with its place, when order matters); pair = two members together (when order matters: the "
    "first directly before the second); prec = two members with the first anywhere before the second (the same as pair when "
    "order does not matter)\n"
    "Stats S: s = how many tried combinations that worked contain the part; f = how many that failed contain it; net = s - f; "
    "won = 1 if s > 0; lost = 1 if f > 0; safe = 1 if s > 0 and f = 0; bad = 1 if f > 0 and s = 0; unseen = 1 if no tried "
    "combination contains it; rate = (s + 1) / (s + f + 2)\n")

NUDGES = ("Try a kind of part that none of them uses.", "Try punishing parts that were in failures.",
          "Try rewarding closeness to a combination that worked.", "Try something that none of the strategies above does.",
          "Try a strategy with a single term.", "Try combining the two best strategies.", "Try using the stat {stat}.",
          "Try including the feature {term}.")


def term_text(i: int) -> str:
    g, k, s = TERMS[i]
    return f"{g}({k},{s})" if s else f"{g}({k})"


ANSWER_TOKENS = 96       # a held answer line's own budget: pilot 2's usable answer lines took at most 72 tokens (p99 48-54)


def grammar_spec(terms: int) -> dict:
    """The language as the grammar lever holds an asked answer line to it (grammar.py): 1 to `terms` terms 'w*feature'
    joined by + or -, every weight 1 to MAX_WEIGHT, every feature at most once, in at most ANSWER_TOKENS tokens."""
    return {"trigger": "Answer:", "features": [term_text(i) for i in range(len(TERMS))], "max_weight": MAX_WEIGHT,
            "max_terms": terms, "answer_tokens": ANSWER_TOKENS}


def fmt(st: dict) -> str:
    """Canonical text of a strategy {term index: weight}; '0' is the empty strategy (a guess)."""
    if not st:
        return "0"
    out = ""
    for i in sorted(st):
        w = st[i]
        out += ("-" if w < 0 else "+") + f" {abs(w)}*{term_text(i)} "
    out = out.strip()
    return out[2:] if out.startswith("+ ") else "-" + out[2:]


_ONE = r"(?:(\d+)\*)?([a-z_]+)\(([a-z]+)(?:,([a-z]+))?\)"
_ALL = re.compile(rf"[+-]?{_ONE}(?:[+-]{_ONE})*")
_EACH = re.compile(rf"([+-]?){_ONE}")
# decoration around a whole answer (markdown bold or code, the prompt's <...>, maths dollars, quotes, a full stop): no strategy
# starts or ends with one of these, so removing them never changes what a strategy says. A leading '.' is kept: '.5*' is a decimal.
_LEAD, _TRAIL = "`*<$\"' \t\r\n", "`*>$\"'. \t\r\n"


def _unwrap(t: str) -> str:
    return t.strip().lstrip(_LEAD).rstrip(_TRAIL)


def parse(text: str | None, max_terms: int = 4):
    """(strategy, 'ok') or (None, reason). Duplicate terms are added together; zero weights drop out."""
    if text is None:
        return None, "no_answer_line"
    text = re.sub(r"\(\s*won\s+[\d.]+\s*%\s+of\s+games\s*\)\s*$", "", _unwrap(text))    # the score label the prompt shows, copied
    s = re.sub(r"\s+", "", _unwrap(text))
    if s in ("0", "guess"):
        return {}, "ok"
    if not s:
        return None, "empty"
    if not _ALL.fullmatch(s):
        return None, "syntax"
    st = {}
    for sign, num, fn, kind, stat in _EACH.findall(s):
        if fn not in AGGS + NEARS:
            return None, "unknown_function"
        if kind not in KINDS:
            return None, "unknown_kind"
        if fn in AGGS and not stat:
            return None, "missing_stat"
        if fn in NEARS and stat:
            return None, "extra_stat"
        if fn in AGGS and stat not in STATS:
            return None, "unknown_stat"
        num = (num.lstrip("0") or "0") if num else ""
        if len(num) > 2:
            return None, "weight_range"           # never int() a long digit string: Python refuses past 4300 digits
        w = int(num) if num else 1
        if not 1 <= w <= MAX_WEIGHT:
            return None, "weight_range"
        i = INDEX[(fn, kind, stat if fn in AGGS else None)]
        st[i] = st.get(i, 0) + (-w if sign == "-" else w)
    st = {i: w for i, w in st.items() if w}
    if any(abs(w) > MAX_WEIGHT for w in st.values()):
        return None, "weight_range"
    if len(st) > max_terms:
        return None, "too_many_terms"
    return st, "ok"


# ---------------------------------------------------------------- features of every untried action in a world
def atoms(a, order: bool, kind: str) -> list:
    if order:
        if kind == "item":
            return [(e, i) for i, e in enumerate(a)]
        if kind == "pair":
            return list(zip(a, a[1:]))
        return [(a[i], a[j]) for i in range(len(a)) for j in range(i + 1, len(a))]
    if kind == "item":
        return [(e,) for e in a]
    return list(itertools.combinations(sorted(a), 2))


def stat(name: str, s: int, f: int) -> float:
    return {"s": s, "f": f, "net": s - f, "won": float(s > 0), "lost": float(f > 0), "safe": float(s > 0 and f == 0),
            "bad": float(f > 0 and s == 0), "unseen": float(s + f == 0), "rate": (s + 1) / (s + f + 2)}[name]


def features(w: dict):
    """(untried actions in W.split order, matrix of every term's value for each of them)."""
    order = w["family"] in W.ORDER_FAMS
    un, S, F = W.split(w)
    X = np.zeros((len(un), len(TERMS)))
    for kind in KINDS:
        cs, cf = {}, {}
        for t in S:
            for x in atoms(t, order, kind):
                cs[x] = cs.get(x, 0) + 1
        for t in F:
            for x in atoms(t, order, kind):
                cf[x] = cf.get(x, 0) + 1
        sS, sF = [set(atoms(t, order, kind)) for t in S], [set(atoms(t, order, kind)) for t in F]
        for r, a in enumerate(un):
            at = atoms(a, order, kind)
            for st_name in STATS:
                v = [stat(st_name, cs.get(x, 0), cf.get(x, 0)) for x in at]
                X[r, INDEX[("sum", kind, st_name)]] = sum(v)
                X[r, INDEX[("min", kind, st_name)]] = min(v)
                X[r, INDEX[("max", kind, st_name)]] = max(v)
            sa = set(at)
            X[r, INDEX[("near_success", kind, None)]] = max((len(sa & t) for t in sS), default=0)
            X[r, INDEX[("near_failure", kind, None)]] = max((len(sa & t) for t in sF), default=0)
    return un, X


class WorldSet:
    """Worlds made in twin pairs (positions 2k, 2k+1), with every term's value for every untried action."""

    def __init__(self, worlds: list[dict]):
        self.worlds = worlds
        n = len(worlds)
        self.X = np.zeros((n, C, len(TERMS)))
        self.mask = np.zeros((n, C), bool)
        self.work = np.zeros((n, C), bool)
        self.untried = []
        for i, w in enumerate(worlds):
            un, X = features(w)
            ok = W.working(w)
            self.X[i, :len(un)], self.mask[i, :len(un)] = X, True
            self.work[i, :len(un)] = [a in ok for a in un]
            self.untried.append(un)
        for i in range(0, n, 2):
            assert self.untried[i] == self.untried[i + 1], "twins must have the same untried actions in the same order"
        self.family = np.array([w["family"] for w in worlds])

    def rates(self, strategies: list[dict], chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """For each strategy and world: (worked rate of the played actions, the same for the actions it plays in the
        twin world, run in this world). Shapes (worlds, strategies)."""
        n = len(self.worlds)
        own, twin = np.zeros((n, len(strategies))), np.zeros((n, len(strategies)))
        sw = np.arange(n) ^ 1
        for c0 in range(0, len(strategies), chunk):
            part = strategies[c0:c0 + chunk]
            Wm = np.zeros((len(TERMS), len(part)))
            for j, st in enumerate(part):
                for i, w in st.items():
                    Wm[i, j] = w
            sc = np.einsum("nct,ts->ncs", self.X, Wm)
            sc[~self.mask] = -np.inf
            ties = (sc >= sc.max(1, keepdims=True) - 1e-9) & self.mask[:, :, None]
            k = ties.sum(1)
            own[:, c0:c0 + len(part)] = (ties & self.work[:, :, None]).sum(1) / k
            twin[:, c0:c0 + len(part)] = (ties[sw] & self.work[:, :, None]).sum(1) / k[sw]
        return own, twin

    def score(self, strategies: list[dict]) -> np.ndarray:
        return self.rates(strategies)[0].mean(0)


def play(w: dict, st: dict) -> dict:
    """The strategy's distribution over untried actions in one world (for checks against worlds.py)."""
    un, X = features(w)
    v = X @ np.array([st.get(i, 0) for i in range(len(TERMS))], float) if st else np.zeros(len(un))
    b = v.max()
    top = [a for a, x in zip(un, v) if x >= b - 1e-9]
    return {a: 1 / len(top) for a in top}


# ---------------------------------------------------------------- the worlds
SEEDS = {"search": 9301, "check": 9351, "held_out": 9401, "choir": 9451, "calibrate": 9551}
SETS = {"search": ("trio", "relay"), "check": ("trio", "relay"), "held_out": ("alloy", "dance"), "choir": ("choir",)}
PARTNER = {"alloy": "trio", "dance": "relay"}
# frozen reference rules per cell, as in T2's preregistration (data/lm_idea/prereg.json, 2026-11-21)
FROZEN = {"trio-12": ("F:swap3", "two_best_failure_mate"), "trio-8": ("F:swap3", "two_best_failure_mate"),
          "relay-10": ("S:perm3012", "safe_pair"), "relay-6": ("S:perm3012", "safe_pair"),
          "alloy-12": ("nearest_success", "seen_in_a_success"), "alloy-8": ("farthest_failure", "seen_in_a_success"),
          "dance-10": ("S:perm1023", "place_in_successes"), "dance-6": ("S:perm0321", "place_in_successes")}


def make_set(name: str, pairs: int) -> list[dict]:
    out = []
    for k, (fam, T) in enumerate(W.cells(SETS[name])):
        rng = random.Random(SEEDS[name] + k)
        out += [w for _ in range(pairs) for w in W.make_pair(fam, T, rng)]
    return out


def freeze_choir(pairs: int = 200) -> dict:
    """Choir has no frozen rules from T2: choose its tweak and counter rule on calibration worlds, never on the reading."""
    out = {}
    for k, (fam, T) in enumerate(W.cells(("choir",))):
        rng = random.Random(SEEDS["calibrate"] + k)
        ws = [w for _ in range(pairs) for w in W.make_pair(fam, T, rng)]
        tw = max(W.tweak_rules(ws[0]), key=lambda r: np.mean([W.pass_rate(w, W.tweak_rules(w)[r]) for w in ws]))
        ct = max(W.count_rules(ws[0]), key=lambda r: np.mean([W.pass_rate(w, W.count_rules(w)[r]) for w in ws]))
        out[f"{fam}-{T}"] = (tw, ct)
    return out


def lines(ws: list[dict], frozen: dict) -> dict:
    """Reference lines on these worlds: guess, the cell's frozen tweak and counter rules, the exact solver; on held-out
    worlds also what the trained partner's frozen rules and solver score here (carry-over)."""
    acc = {}
    for w in ws:
        cell = f"{w['family']}-{w['T']}"
        tw, ct = W.tweak_rules(w), W.count_rules(w)
        row = {"guess": W.pass_rate(w, tw["guess"]), "tweak": W.pass_rate(w, tw[frozen[cell][0]]),
               "counter": W.pass_rate(w, ct[frozen[cell][1]]), "solver": W.pass_rate(w, W.solver(w))}
        if w["family"] in PARTNER:
            p = frozen[f"{PARTNER[w['family']]}-{w['T']}"]
            row.update(sibling_tweak=W.pass_rate(w, tw[p[0]]), sibling_counter=W.pass_rate(w, ct[p[1]]),
                       sibling_solver=W.pass_rate(w, W.solver(w, PARTNER[w["family"]])))
        for k, v in row.items():
            acc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


# ---------------------------------------------------------------- proposers
def random_strategy(rng: random.Random, max_terms: int) -> dict:
    return {rng.randrange(len(TERMS)): rng.choice(BLIND_WEIGHTS) for _ in range(rng.randint(1, min(3, max_terms)))}


def mutate(st: dict, rng: random.Random, max_terms: int) -> dict:
    st = dict(st)
    ops = ["weight", "field", "swap"] if st else []
    ops += ["add"] if len(st) < max_terms else []
    ops += ["drop"] if len(st) > 1 else []
    op = rng.choice(ops)
    if op == "add":
        st[rng.randrange(len(TERMS))] = rng.choice(BLIND_WEIGHTS)
    elif op == "drop":
        del st[rng.choice(sorted(st))]
    else:
        i = rng.choice(sorted(st))
        w = st.pop(i)
        if op == "weight":
            st[i] = rng.choice([x for x in BLIND_WEIGHTS if x != w])
        elif op == "swap":
            st[rng.randrange(len(TERMS))] = w
        else:                                   # change one field of the term: function, kind or stat
            g, k, s = TERMS[i]
            field = rng.choice(["g", "k", "s"] if s else ["g", "k"])
            if field == "g":
                g2 = rng.choice([x for x in AGGS + NEARS if x != g])
                s = (s or rng.choice(STATS)) if g2 in AGGS else None
                g = g2
            elif field == "k":
                k = rng.choice([x for x in KINDS if x != k])
            else:
                s = rng.choice([x for x in STATS if x != s])
            st[INDEX[(g, k, s)]] = w
    st = {i: w for i, w in st.items() if w}
    return st or random_strategy(rng, max_terms)


def crossover(a: dict, b: dict, rng: random.Random, max_terms: int) -> dict:
    pool = list(a.items()) + list(b.items())
    rng.shuffle(pool)
    out = {}
    for i, w in pool:
        if len(out) < max_terms and i not in out and rng.random() < 0.6:
            out[i] = w
    return out or dict(pool[:1])


def prompt(parents: list[tuple[float, str]], max_terms: int, nudge: str | None) -> str:
    # each strategy is shown in the exact answer format, its score after it as a percentage, so that a score is not read as a weight
    shown = "\n".join(f"Answer: {text}    (won {100 * fit:.1f}% of games)" for fit, text in sorted(parents))
    return (LANGUAGE.format(terms=max_terms) + "Strategies tried so far, from worst to best:\n" + shown
            + "\n\nWrite one new strategy that may win more often than all of these. You may change, combine or replace them."
            + (f" {nudge}" if nudge else "")
            + "\nRules: every weight is a whole number from 1 to 9; use only the features, kinds and stats named above; never put "
              "one feature inside another; no decimals, no brackets other than the feature's own, no formulas in other notation."
              "\nKeep any working to one or two sentences, then end with the line 'Answer: <strategy>'.")


# ---------------------------------------------------------------- the search
class Cfg:
    def __init__(self, proposer: str = "blind", budget: int = 2000, batch: int = 100, wild: float = 0.2, temperature: float = 1.0,
                 top_p: float = 1.0, archive: int = 24, terms: int = 4, seed: int = 0, pairs: int = 125, first: int = 20,
                 tokens: int = 256, quick: bool = False, match: str = "", grammar: bool = False):
        if proposer not in DICE + ("qwen", "smol"):
            raise ValueError(f"unknown proposer {proposer}")
        if not (temperature > 0 and 0 < top_p <= 1 and 0 <= wild <= 1 and budget > 0 and batch > 0 and 1 <= terms <= 4):
            raise ValueError("levers out of range: temperature > 0, 0 < top_p <= 1, 0 <= wild <= 1, budget and batch > 0, 1 <= terms <= 4")
        if match and proposer not in DICE:
            raise ValueError("--match is for a dice control (blind or hill): it copies a model run's usable proposals per round")
        if grammar and proposer in DICE:
            raise ValueError("--grammar holds a model's answers to the language; the dice write nothing else")
        self.proposer, self.budget, self.batch, self.wild = proposer, budget, batch, wild
        self.temperature, self.top_p, self.archive, self.terms, self.seed = temperature, top_p, archive, terms, seed
        self.pairs, self.first, self.tokens, self.quick, self.match = pairs, first, tokens, quick, str(match or "")
        self.grammar = bool(grammar)
        if quick:
            self.budget, self.batch, self.pairs, self.first = min(budget, 60), min(batch, 20), min(pairs, 6), min(first, 8)
        name = (f"{proposer}_s{seed}_b{self.budget}" + (f"_t{temperature:g}" if proposer not in DICE else "") + f"_w{wild:g}"
                + ("_g" if self.grammar else "") + (f"_match-{Path(self.match).name}" if self.match else ""))
        self.root = config.DATA / ("lm_inspire_quick" if quick else "lm_inspire")
        self.dir = self.root / name

    def levers(self) -> dict:
        out = {k: getattr(self, k) for k in ("proposer", "budget", "batch", "wild", "temperature", "top_p", "archive", "terms",
                                             "seed", "pairs", "first", "tokens")}
        if self.grammar:                       # recorded only when on, so that a folder made without it keeps its levers
            out["grammar"] = True
        return dict(out, match=self.match) if self.match else out


def _say(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def _put(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _top(archive: dict, k: int) -> list[dict]:
    return sorted(archive.values(), key=lambda r: (-r["fit"], len(r["st"]), r["text"]))[:k]


def _parents(top: list[dict], rng: random.Random) -> list[dict]:
    """The parents of one new strategy, the same for every proposer: the best so far and five others from the archive's top."""
    return [top[0]] + rng.sample(top[1:], min(5, len(top) - 1))


def _children_dice(cfg: Cfg, archive: dict, rng: random.Random, n: int | None = None) -> list[dict]:
    """blind: a tournament of two among the parents, then an edit or a crossover. hill: always from the best so far.
    Both write a fresh random strategy at the wild rate. n: how many (default: the batch)."""
    top = _top(archive, cfg.archive)
    kids = []
    for _ in range(cfg.batch if n is None else n):
        shown = _parents(top, rng)
        pick = lambda: max(rng.sample(shown, min(2, len(shown))), key=lambda r: r["fit"])["st"]
        r = rng.random()
        if r < cfg.wild:
            kids.append(random_strategy(rng, cfg.terms))
        elif cfg.proposer == "hill":
            if r < cfg.wild + 0.3 * (1 - cfg.wild):
                kids.append(crossover(shown[0]["st"], rng.choice(shown[1:] or shown)["st"], rng, cfg.terms))
            else:
                kids.append(mutate(shown[0]["st"], rng, cfg.terms))
        elif r < cfg.wild + 0.3 * (1 - cfg.wild):
            kids.append(crossover(pick(), pick(), rng, cfg.terms))
        else:
            kids.append(mutate(pick(), rng, cfg.terms))
    return kids


def _matched_sizes(cfg: Cfg) -> list[int]:
    """The usable proposals in each round of the finished model run this dice control is matched to, so that the two
    runs have the same selection rounds and the same usable proposals in each."""
    other = json.loads((Path(cfg.match) / "levers.json").read_text(encoding="utf-8"))
    if not all(other[k] == getattr(cfg, k) for k in ("seed", "pairs", "first", "terms", "archive")):
        raise ValueError(f"{cfg.match} differs in its worlds or its start (seed, pairs, first, terms, archive)")
    if other.get("code_sha256") != CODE_SHA:
        raise ValueError(f"{cfg.match} was run with other search code; a matched control needs the same code")
    rows = [json.loads(x) for x in (Path(cfg.match) / "proposals.jsonl").read_text(encoding="utf-8").splitlines()]
    if not (Path(cfg.match) / "final.json").exists():
        raise ValueError(f"{cfg.match} is not finished")
    rounds = max(r["round"] for r in rows)
    return [sum(r["round"] == k and r["text"] is not None for r in rows) for k in range(1, rounds + 1)]


def _prompts_model(cfg: Cfg, archive: dict, rng: random.Random, n: int) -> list[str]:
    top = _top(archive, cfg.archive)
    out = []
    for _ in range(n):
        shown = _parents(top, rng)
        nudge = None
        if rng.random() < cfg.wild:
            nudge = rng.choice(NUDGES).format(stat=rng.choice(STATS), term=term_text(rng.randrange(len(TERMS))))
        out.append(prompt([(r["fit"], r["text"]) for r in shown], cfg.terms, nudge))
    return out


def _gen_record() -> dict:
    """What draws a model's outputs, stored with every round of them: the generation code (grammar.py, model.py, worker.py)
    and the torch and transformers versions (read from the installed packages: this process never imports torch)."""
    from importlib import metadata
    here = Path(__file__).parent
    code = b"\0".join((here / f).read_bytes().replace(b"\r\n", b"\n") for f in ("grammar.py", "model.py", "worker.py"))
    return {"sha256": hashlib.sha256(code).hexdigest(), "torch": metadata.version("torch"),
            "transformers": metadata.version("transformers")}


def search(cfg: Cfg) -> dict:
    """Run (or resume) one search. Every proposal is logged with its verdict; raw model outputs are stored before parsing."""
    cfg.dir.mkdir(parents=True, exist_ok=True)
    conf = cfg.dir / "levers.json"
    want = dict(cfg.levers(), code_sha256=CODE_SHA)
    if conf.exists():
        got = json.loads(conf.read_text(encoding="utf-8"))
        if got != want:                          # an explicit raise: `assert` is stripped under python -O
            what = "other code" if {k: v for k, v in got.items() if k != "code_sha256"} == cfg.levers() else "other levers"
            raise AssertionError(f"{cfg.dir} was started with {what}; a changed lever or changed search code starts a new folder")
    else:
        _put(conf, json.dumps(want, indent=1))
    # proposals per round: the batch, the last round cut to the budget; a matched dice control copies the model run's
    # usable proposals per round instead
    if cfg.match:
        sizes = _matched_sizes(cfg)
    else:
        rounds = math.ceil(cfg.budget / cfg.batch)
        sizes = [cfg.batch] * (rounds - 1) + [cfg.budget - cfg.batch * (rounds - 1)]
    rounds = len(sizes)
    ws = WorldSet(make_set("search", cfg.pairs))
    log = cfg.dir / "proposals.jsonl"
    rows = []
    if log.exists():
        for x in log.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(x))
            except ValueError:                   # a line cut by a kill: its round is not complete
                break
        want_rows = lambda k: cfg.first if k == 0 else sizes[k - 1]
        while rows and sum(r["round"] == rows[-1]["round"] for r in rows) != want_rows(rows[-1]["round"]):
            last = rows[-1]["round"]             # an unfinished last round is done again from its start
            rows = [r for r in rows if r["round"] != last]
        _put(log, "".join(json.dumps(r) + "\n" for r in rows))
    archive = {}
    for r in rows:
        if r["text"] is not None and r["text"] not in archive:
            archive[r["text"]] = {"text": r["text"], "st": {int(k): v for k, v in r["st"].items()}, "fit": r["fit"], "round": r["round"]}
    done = max([r["round"] for r in rows], default=-1)

    def add(rnd: int, items: list[tuple[dict | None, str, str | None]]) -> list[dict]:
        """items: (strategy or None, reason, raw text or None). Evaluates the new ones and appends every one to the log."""
        fresh = [st for st, why, _ in items if st is not None and fmt(st) not in archive]
        fits = dict(zip([fmt(st) for st in fresh], ws.score(fresh))) if fresh else {}
        out = []
        for st, why, raw in items:
            text = fmt(st) if st is not None else None
            seen = text in archive
            fit = archive[text]["fit"] if seen else fits.get(text)
            row = {"round": rnd, "text": text, "st": {str(k): v for k, v in (st or {}).items()}, "reason": why, "repeat": seen,
                   "fit": None if fit is None else float(fit)}
            if raw is not None:
                row["raw"] = raw
            if text is not None and not seen:
                archive[text] = {"text": text, "st": st, "fit": float(fit), "round": rnd}
            out.append(row)
        with log.open("a", encoding="utf-8") as fh:
            for row in out:
                fh.write(json.dumps(row) + "\n")
        return out

    if done < 0:            # round 0: the same first population for every proposer, chosen by the seed alone
        rng = random.Random(cfg.seed)
        add(0, [(random_strategy(rng, cfg.terms), "ok", None) for _ in range(cfg.first)])
        done = 0
    for rnd in range(done + 1, rounds + 1):
        rng = random.Random(f"{cfg.seed}-{rnd}")
        if cfg.proposer in DICE:
            items = [(st, "ok", None) for st in _children_dice(cfg, archive, rng, sizes[rnd - 1])]
        else:
            qs = _prompts_model(cfg, archive, rng, sizes[rnd - 1])
            stored = cfg.dir / f"raw_r{rnd:03d}.json"
            old = json.loads(stored.read_text(encoding="utf-8")) if stored.exists() else None
            if old and old["prompts"] == qs:     # a round cut off after its outputs were stored: they are used, not drawn again
                raw = old["outputs"]
            else:
                draw = {"temperature": cfg.temperature, "top_p": cfg.top_p, "top_k": 0, "seed": cfg.seed * 100003 + rnd}
                gen = _gen_record()
                if any(json.loads(f.read_text(encoding="utf-8")).get("gen") != gen for f in cfg.dir.glob("raw_r*.json")):
                    raise AssertionError(f"{cfg.dir} holds outputs drawn by other generation code or library versions; "
                                         "a new round would mix the two")
                if cfg.grammar:                  # unreadable answers asked again, held to the language; one record per answer
                    info = []
                    raw = worker.generate(cfg.proposer, qs, max_new_tokens=cfg.tokens, sample=draw, grammar=grammar_spec(cfg.terms),
                                          info=info)
                    _put(stored, json.dumps({"prompts": qs, "outputs": raw, "info": info, "gen": gen}))
                else:
                    raw = worker.generate(cfg.proposer, qs, max_new_tokens=cfg.tokens, sample=draw)
                    _put(stored, json.dumps({"prompts": qs, "outputs": raw, "gen": gen}))   # stored before any verdict
            items = [(*parse(W.answer_line(t), cfg.terms), t) for t in raw]
        add(rnd, items)
        best = _top(archive, 1)[0]
        _say(f"{cfg.dir.name} round {rnd}/{rounds}: best {best['fit']:.4f}  {best['text']}")
    return finish(cfg, archive)


def _code_sha() -> str:
    """worlds.py and everything in this file above finish(): the language, interpreter, world sets, proposers, prompt and
    search. Editing finish() or report() keeps a folder resumable; editing anything a stored proposal depended on does not.
    The code that draws model outputs is recorded with each round of them instead (_gen_record), so that a change there
    leaves the dice folders alone."""
    me = Path(__file__).read_bytes().replace(b"\r\n", b"\n").split(b"\ndef _code_sha(")[0]
    return hashlib.sha256(Path(W.__file__).read_bytes().replace(b"\r\n", b"\n") + b"\0" + me).hexdigest()


CODE_SHA = _code_sha()


def held_summary(rec: list[dict]) -> dict:
    """What the grammar lever did, from its per-answer records (model.LM._ask): the share of answers asked again (the model's
    own answer unreadable), why, and how many of those were cut by the token budget; how much of the model's own probability
    the mask kept on the asked lines (kept: the mean; mask_decided: the share of all answers where it kept less than half,
    so the mask more than the model chose the line); squeezed: the share where the answer budget removed at least half of
    what the grammar allowed at some step; mean tokens of the model's own output and of the asked lines."""
    asked = [x for x in rec if x["asked"]]
    kept = [math.exp(x["kept_logp"]) for x in asked]
    n = max(1, len(rec))
    return {"answers": len(rec), "asked": len(asked) / n, "asked_cut": sum(x["cut"] for x in asked) / n,
            "own": {k: sum(x["own"] == k for x in asked) for k in sorted({x["own"] for x in asked})},
            "kept": float(np.mean(kept)) if kept else None, "mask_decided": sum(k < 0.5 for k in kept) / n,
            "squeezed": sum(x["squeezed"] for x in asked) / n,
            "tokens": float(np.mean([x["tokens"] for x in rec])) if rec else None,
            "answer_tokens": float(np.mean([x["answer_tokens"] for x in asked])) if asked else None}


def finish(cfg: Cfg, archive: dict) -> dict:
    """Read the best strategy and the archive's top 24, both chosen on the search worlds only, everywhere else."""
    best, top24 = _top(archive, 1)[0], _top(archive, TOP)
    rows = [json.loads(x) for x in (cfg.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines()]
    props = [r for r in rows if r["round"] > 0]
    first_best = max(r["fit"] for r in rows if r["round"] == 0)
    curve, by_valid, by_new, top, nv, nn = [], [], [], first_best, 0, 0   # the best so far starts at the first population's
    for i, r in enumerate(props):
        if r["fit"] is not None:
            top = max(top, r["fit"])
        if r["text"] is not None:
            nv += 1
            if nv % 25 == 0:
                by_valid.append([nv, top])          # the best so far after every 25 usable proposals
            if not r["repeat"]:
                nn += 1
                if nn % 25 == 0:
                    by_new.append([nn, top])        # ... and after every 25 new ones (not already in the archive)
        if (i + 1) % cfg.batch == 0 or i + 1 == len(props):
            curve.append([i + 1, top])
    out = {"levers": cfg.levers(), "code_sha256": CODE_SHA, "best": best["text"], "top24": [r["text"] for r in top24],
           "proposals": len(props), "usable": nv,
           "valid": float(np.mean([r["text"] is not None for r in props])) if props else None,
           "repeats": float(np.mean([r["repeat"] for r in props if r["text"] is not None])) if nv else None,
           "reasons": {k: sum(r["reason"] == k for r in props) for k in sorted({r["reason"] for r in props})},
           "first_population_best": first_best, "curve": curve, "curve_by_valid": by_valid, "curve_by_new": by_new,
           "sets": {}}
    if cfg.grammar:
        out["held"] = held_summary([x for f in sorted(cfg.dir.glob("raw_r*.json"))
                                    for x in json.loads(f.read_text(encoding="utf-8"))["info"]])
    for name in ("search", "check", "held_out", "choir"):
        ws = WorldSet(make_set(name, cfg.pairs))
        own, twin = ws.rates([best["st"]] + [r["st"] for r in top24])
        fams = {f: float(own[ws.family == f, 0].mean()) for f in SETS[name]}
        out["sets"][name] = {"worked": float(own[:, 0].mean()), "evidence_difference": float((own - twin)[:, 0].mean()), "by_family": fams,
                             "top24_worked": float(own[:, 1:].mean()), "top24_evidence_difference": float((own - twin)[:, 1:].mean())}
    _put(cfg.dir / "final.json", json.dumps(out, indent=1))
    _say(f"{cfg.dir.name}: best {best['text']}  search {out['sets']['search']['worked']:.3f}  check {out['sets']['check']['worked']:.3f}  "
         f"held-out {out['sets']['held_out']['worked']:.3f}  choir {out['sets']['choir']['worked']:.3f}")
    return out


def report(quick: bool = False, pairs: int = 125, seeds: list[int] | None = None) -> dict:
    """Every finished run beside the reference lines of the same world sets. `seeds`: the seeds each model setting's gate
    mean and pooled mask-decided share are read on (a seed with no run is then marked); None reads every seed found."""
    root = config.DATA / ("lm_inspire_quick" if quick else "lm_inspire")
    runs = sorted(root.glob("*/final.json"))
    cache = root / f"lines_p{pairs}.json"
    if cache.exists():
        ref = json.loads(cache.read_text(encoding="utf-8"))
    else:
        frozen = dict(FROZEN, **freeze_choir())
        ref = {name: lines(make_set(name, pairs), frozen) for name in ("search", "check", "held_out", "choir")}
        root.mkdir(parents=True, exist_ok=True)
        _put(cache, json.dumps(ref, indent=1))
    print("reference lines (worked rate of the played actions):")
    for name, r in ref.items():
        print(f"  {name:<9}" + "  ".join(f"{k} {v:.3f}" for k, v in r.items()))
    finals = {f.parent.name: json.loads(f.read_text(encoding="utf-8")) for f in runs}
    old = sorted(k for k, r in finals.items() if r.get("code_sha256") != CODE_SHA)
    finals = {k: r for k, r in finals.items() if r.get("code_sha256") == CODE_SHA and r["levers"]["pairs"] == pairs}
    if old:
        print(f"\n{len(old)} runs made with other search code are not compared: {', '.join(old)}")
    print(f"\n{'run':<44}{'usable':>12}{'search':>8}{'check':>7}{'held-out':>16}{'choir':>16}{'ev.diff':>8}")
    print(f"{'':<44}{'':>12}{'best':>8}{'best':>7}{'top 24 / best':>16}{'top 24 / best':>16}{'check':>8}")
    for name, r in sorted(finals.items()):
        s = r["sets"]
        print(f"{name:<44}{r['usable']:>6}/{r['proposals']:<5}{s['search']['worked']:>8.3f}{s['check']['worked']:>7.3f}"
              f"{s['held_out']['top24_worked']:>9.3f}/{s['held_out']['worked']:.3f}{s['choir']['top24_worked']:>9.3f}/{s['choir']['worked']:.3f}"
              f"{s['check']['evidence_difference']:>+8.3f}")
    def setting(name: str, r: dict) -> str:
        """A run's folder name with its seed left out: the runs that differ only in seed."""
        return name.replace(f"_s{r['levers']['seed']}_", "_s*_")

    def gens(name: str) -> set:
        """Short hashes of the generation records (code and library versions) of a run's stored rounds; 'none' for a round
        stored without one (made before records were kept)."""
        out = set()
        for f in sorted((root / name).glob("raw_r*.json")):
            g = json.loads(f.read_text(encoding="utf-8")).get("gen")
            out.add(hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()[:8] if g else "none")
        return out

    models = {k: r for k, r in finals.items() if r["levers"]["proposer"] not in DICE}
    read_on = sorted(set(seeds)) if seeds is not None else None
    gate_runs = {k: r for k, r in models.items() if read_on is None or r["levers"]["seed"] in read_on}
    members = {}                                       # model setting -> its runs on the seeds read
    for name, r in sorted(gate_runs.items()):
        members.setdefault(setting(name, r), []).append(name)
    gen_of = {name: gens(name) for name in gate_runs}

    def marks(key: str, left: list, have: list) -> str:
        """What a setting's gate or pooled line must say about itself: seeds left out or missing, mixed generation code."""
        parts = [f"seed {','.join(map(str, sorted(left)))} left out"] if left else []
        if read_on is not None:
            none = [s for s in read_on if s not in have and s not in left]
            if none:
                parts.append(f"seed {','.join(map(str, none))} has no run")
        mix = set().union(*(gen_of[n] for n in members.get(key, [])))
        out = "   INCOMPLETE: " + "; ".join(parts) if parts else ""
        return out + (f"   MIXED GENERATION CODE: {', '.join(sorted(mix))} (not read)" if len(mix) > 1 else "")

    held = {k: r["held"] for k, r in finals.items() if r.get("held")}
    if held:
        print("\nthe grammar lever (_g): answers asked again (own answer unreadable; cut: by the token budget), kept (mean "
              "probability the model gave to what the mask allowed on an asked line), mask decided (kept < 0.5, share of all "
              "answers), squeezed (the answer budget narrowed it), mean tokens of own output / asked line")
        for name, h in sorted(held.items()):
            kept = f"{h['kept']:.2f}" if h["kept"] is not None else " n/a"
            line = f"{h['answer_tokens']:.0f}" if h["answer_tokens"] is not None else "n/a"
            print(f"  {name:<44} asked {h['asked']:>6.1%} (cut {h['asked_cut']:.1%})   kept {kept}   mask decided "
                  f"{h['mask_decided']:>5.1%}   squeezed {h['squeezed']:.1%}   tokens {h['tokens']:.0f} / {line}   "
                  f"gen {', '.join(sorted(gens(name)))}")
            print(f"  {'':<44} why asked: " + ", ".join(f"{k} {v}" for k, v in h["own"].items()))
        pooled = {}                            # the share the rule reads (PLAN.md 21c): one per model setting, over its seeds
        for name, h in sorted(held.items()):
            if name not in gate_runs:
                continue
            p = pooled.setdefault(setting(name, finals[name]), {"seeds": [], "n": 0, "asked": 0, "mask": 0})
            p["seeds"].append(finals[name]["levers"]["seed"])
            p["n"] += h["answers"]
            p["asked"] += round(h["asked"] * h["answers"])
            p["mask"] += round(h["mask_decided"] * h["answers"])
        for key, p in sorted(pooled.items()):
            n = max(1, p["n"])
            print(f"  {key:<44} pooled over seeds {','.join(map(str, sorted(p['seeds'])))} ({p['n']} answers): asked "
                  f"{p['asked'] / n:.1%}   mask decided {p['mask'] / n:.1%}{marks(key, [], p['seeds'])}")
    # each model run against the dice controls of the same seed and levers: a model is credited only where it beats both
    same = ("seed", "budget", "batch", "wild", "archive", "terms", "pairs", "first")

    def plain(r: dict, dice: str):
        """The dice control of the same seed and levers, made without --match."""
        c = [c for c in finals.values() if c["levers"]["proposer"] == dice and not c["levers"].get("match")
             and all(c["levers"][k] == r["levers"][k] for k in same)]
        return c[0] if c else None

    print("\nmodel run minus each dice control of the same seed, at equal proposals (check score of the best strategy; "
          "held-out and choir on the archive's top 24):")
    for name, r in sorted(models.items()):
        for dice in DICE:
            ctl = plain(r, dice)
            if ctl is None:
                print(f"  {name:<44} vs {dice:<6} no control yet: search --proposer {dice} --seed {r['levers']['seed']} "
                      f"--budget {r['levers']['budget']} --wild {r['levers']['wild']}")
                continue
            c = ctl["sets"]
            print(f"  {name:<44} vs {dice:<6} check {r['sets']['check']['worked'] - c['check']['worked']:>+7.3f}   "
                  f"held-out {r['sets']['held_out']['top24_worked'] - c['held_out']['top24_worked']:>+7.3f}   "
                  f"choir {r['sets']['choir']['top24_worked'] - c['choir']['top24_worked']:>+7.3f}")

    def matched(name: str, r: dict, dice: str):
        """The dice control matched to this model run. A run whose every proposal is usable (the grammar lever) has the same
        rounds and usable proposals per round as the plain control, so the plain control is its matched control."""
        m = [c for c in finals.values() if c["levers"]["proposer"] == dice and Path(c["levers"].get("match", "")).name == name]
        if m:
            return m[0]
        return plain(r, dice) if r["usable"] == r["proposals"] else None

    def at_n(run: dict | None, key: str, n: int):
        return dict(map(tuple, run.get(key, []))).get(n) if run else None

    print("\nprimary (fork 18): check score of the best strategy, model run minus the better of the two plain dice runs of the "
          "same seed; then, for each model setting, the mean over its seeds (the gate: that mean difference above zero)"
          + (f"; read on seeds {','.join(map(str, read_on))}" if read_on is not None else ""))
    by_setting = {}
    for name, r in sorted(gate_runs.items()):
        row = by_setting.setdefault(setting(name, r), {"seeds": [], "own": [], "dice": [], "left": []})
        ctl = [plain(r, dice) for dice in DICE]
        if None in ctl:
            missing = " and ".join(dice for dice, c in zip(DICE, ctl) if c is None)
            print(f"  {name:<44} no plain {missing} control: left out of the primary")
            row["left"].append(r["levers"]["seed"])
            continue
        best = max(ctl, key=lambda c: c["sets"]["check"]["worked"])
        own, ref = r["sets"]["check"]["worked"], best["sets"]["check"]["worked"]
        print(f"  {name:<44} better dice {best['levers']['proposer']:<6}{ref:.4f}   model {own:.4f}   difference {own - ref:+.4f}")
        row["seeds"].append(r["levers"]["seed"])
        row["own"].append(own)
        row["dice"].append(ref)
    for key, row in sorted(by_setting.items()):
        note = marks(key, row["left"], row["seeds"])
        if not row["own"]:
            print(f"  {key:<44} no seed has both plain controls{note}")
            continue
        own, ref = float(np.mean(row["own"])), float(np.mean(row["dice"]))
        print(f"  {key:<44} mean over seeds {','.join(map(str, sorted(row['seeds'])))}: model {own:.4f}   better dice "
              f"{ref:.4f}   difference {own - ref:+.4f}{note}")

    at = (25, 50, 100, 250)
    print("\nafter N usable proposals: the model's best search score, and the model minus each usable-matched dice control "
          "(same rounds, same usable proposals per round):")
    print(f"{'run':<44}" + "".join(f"{f'N={n}':>25}" for n in at))
    for name, r in sorted(models.items()):
        cells = []
        for n in at:
            own = at_n(r, "curve_by_valid", n)
            if own is None:
                cells.append(f"{'':>25}")
                continue
            ref_n = [at_n(matched(name, r, dice), "curve_by_valid", n) for dice in DICE]
            diffs = [f"{own - x:+.3f}" if x is not None else "  n/a " for x in ref_n]
            cells.append(f"{own:>9.3f} {diffs[0]:>7} {diffs[1]:>7}")
        print(f"{name:<44}" + "".join(cells))
    print("(each N cell: the model's best, minus blind matched, minus hill matched; n/a = no matched control yet: "
          "search --proposer blind|hill --seed S --match <model run folder>)")

    at_new = (25, 50, 100, 250, 500)
    print("\nafter N new proposals (usable and not already in the archive): the model's best search score, minus each plain "
          "dice control after as many new proposals of its own:")
    print(f"{'run':<44}" + "".join(f"{f'N={n}':>25}" for n in at_new))
    for name, r in sorted(models.items()):
        cells = []
        for n in at_new:
            own = at_n(r, "curve_by_new", n)
            if own is None:
                cells.append(f"{'':>25}")
                continue
            ref_n = [at_n(plain(r, dice), "curve_by_new", n) for dice in DICE]
            diffs = [f"{own - x:+.3f}" if x is not None else "  n/a " for x in ref_n]
            cells.append(f"{own:>9.3f} {diffs[0]:>7} {diffs[1]:>7}")
        reps = [r.get("repeats")] + [(plain(r, dice) or {}).get("repeats") for dice in DICE]
        print(f"{name:<44}" + "".join(cells) + "   repeats " + " / ".join(f"{x:.2f}" if x is not None else "n/a" for x in reps))
    print("(each N cell: the model's best, minus blind, minus hill; n/a = that run made fewer new proposals, or was made "
          "before curve_by_new was recorded; repeats: share of usable proposals already in the archive, model / blind / hill. "
          "Described only: an arm that repeats more reaches N new proposals after more selection rounds. In a simulation "
          "(review 2026-12-05) that was worth about +0.005 to +0.011 at N = 100-250 against a proposer repeating at model-like "
          "rates, and up to +0.024 at N = 100 against one that never repeats, so this table does not re-attribute the primary)")

    pairs_hf = [(name, r, finals.get(name[:-2])) for name, r in sorted(models.items()) if r["levers"].get("grammar")]
    if pairs_hf:
        print("\nheld against free, each against its own dice control (described, not compared): after N usable proposals, "
              "(held minus plain dice) minus (free minus the dice matched to the free run)")
        print(f"{'held run':<44}" + "".join(f"{f'N={n}':>17}" for n in at))
        for name, r, free in pairs_hf:
            cells = []
            for n in at:
                got = []
                for dice in DICE:
                    xs = (at_n(r, "curve_by_valid", n), at_n(matched(name, r, dice), "curve_by_valid", n),
                          at_n(free, "curve_by_valid", n), at_n(matched(name[:-2], free, dice) if free else None, "curve_by_valid", n))
                    got.append(f"{(xs[0] - xs[1]) - (xs[2] - xs[3]):+.3f}" if None not in xs else "  n/a ")
                cells.append(f"{got[0]:>8} {got[1]:>8}")
            print(f"{name:<44}" + "".join(cells))
        print("(each N cell: against blind, against hill; n/a = a run or control missing)")
    return {"lines": ref, "runs": finals}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["search", "report"])
    ap.add_argument("--proposer", default="blind", choices=["blind", "hill", "qwen", "smol"])
    ap.add_argument("--match", default="", help="dice only: a finished model run folder whose usable proposals per round this run copies")
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--wild", type=float, default=0.2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--archive", type=int, default=24)
    ap.add_argument("--terms", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=125)
    ap.add_argument("--tokens", type=int, default=256, help="most new tokens a model may write per proposal")
    ap.add_argument("--grammar", action="store_true", help="models only: hold every answer to the language (grammar.py)")
    ap.add_argument("--quick", action="store_true", help="tiny sizes in a separate folder: a smoke test, not a result")
    ap.add_argument("--seeds", default="", help="report only: the seeds each model setting's gate mean and pooled share are "
                                                "read on, e.g. 0-2 or 0,1,2 (a seed with no run is then marked)")
    a = ap.parse_args()
    if a.cmd == "report":
        seeds = None
        if a.seeds:
            seeds = [s for part in a.seeds.split(",") for s in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1)
                                                               if "-" in part else [int(part)])]
        return report(a.quick, min(a.pairs, 6) if a.quick else a.pairs, seeds)
    search(Cfg(a.proposer, a.budget, a.batch, a.wild, a.temperature, a.top_p, a.archive, a.terms, a.seed, a.pairs, tokens=a.tokens,
               quick=a.quick, match=a.match, grammar=a.grammar))


if __name__ == "__main__":
    main()
