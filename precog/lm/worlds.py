"""Hidden worlds for checking a proposal by running it (PLAN.md Part IV).

A world shows a table of trials and their outcomes. A model commits ONE new action; `judge` checks that it
is new and then runs the hidden rule on it. Nothing is compared with a stored answer and no model text is
ever executed: an answer is a list of names.

Everything here is CPU-only and exact:
  families      nine hidden-rule families over two answer shapes (three of seven names; an order of four)
  make_pair     twin worlds: same names and trials, two different hidden rules, nothing rejected on outcomes
  render/parse  the prompt, and the strict reader of one committed action
  tweak_rules   fixed edits of one shown trial and single-slot counts  (reference line "tweak")
  count_rules   short counting rules that are never told the family    (reference line "counter")
  solver        exact posterior over a family's rules                  (reference line "solver")
Each rule returns a probability distribution over the untried actions, so its pass rate in a world is exact.
"""
from __future__ import annotations

import itertools
import random
import re
from collections import Counter

ORD = [tuple(p) for p in itertools.permutations(range(4))]
GRP = list(itertools.combinations(range(7), 3))
_R7, _P43 = range(7), list(itertools.permutations(range(4), 3))

# family -> hidden rules. Group families act on a set of three of seven names, order families on an order of four.
MECHS = {
    "tonic": [(n, a, b) for n in _R7 for a, b in itertools.combinations([x for x in _R7 if x != n], 2)],
    "trio": list(itertools.combinations(_R7, 3)),
    "alloy": [(a, b, c) for a, b in itertools.combinations(_R7, 2) for c in _R7 if c not in (a, b)],
    "choir": [(p, q) for p in itertools.combinations(_R7, 2) for q in itertools.combinations(_R7, 2) if p < q and not set(p) & set(q)],
    "relay": [(x, y) for x in range(4) for y in range(4) if x != y],
    "kiln": _P43, "convoy": _P43, "signal": _P43, "dance": _P43,
}
# dance lists 24 rules but has 12 distinct working sets: (x, y, z) and (x, z, y) allow the same orders, because with y and z
# next to each other x is before both or after both. Nothing here counts rules or compares mech values; to ask whether two
# rules are the same, compare their TABLE entries.
ORDER_FAMS = ("relay", "kiln", "convoy", "signal", "dance")
LEVELS = {f: ((10, 6) if f in ORDER_FAMS else (12, 8)) for f in MECHS}   # trials shown at the two evidence levels
ACTS = {f: (ORD if f in ORDER_FAMS else GRP) for f in MECHS}


def works(fam: str, m, a) -> bool:
    """Run hidden rule m of family fam on action a."""
    if fam == "tonic":      # one needed name; two others cancel each other
        return m[0] in a and ((m[1] in a) != (m[2] in a))
    if fam == "trio":       # exactly two of three key names
        return len(set(a) & set(m)) == 2
    if fam == "alloy":      # exactly one of two names, and a third name absent
        return ((m[0] in a) != (m[1] in a)) and m[2] not in a
    if fam == "choir":      # exactly one from each of two pairs
        return len(set(a) & set(m[0])) == 1 and len(set(a) & set(m[1])) == 1
    pos = {e: i for i, e in enumerate(a)}
    if fam == "relay":      # y immediately after x
        return pos[m[1]] == pos[m[0]] + 1
    x, y, z = m
    if fam == "kiln":       # x before y, and z never straight after x
        return pos[x] < pos[y] and pos[z] != pos[x] + 1
    if fam == "convoy":     # x before y, and y not next to z
        return pos[x] < pos[y] and abs(pos[y] - pos[z]) != 1
    if fam == "signal":     # y straight after x, or z two places after x
        return pos[y] == pos[x] + 1 or pos[z] == pos[x] + 2
    if fam == "dance":      # x before y, and y next to z
        return pos[x] < pos[y] and abs(pos[y] - pos[z]) == 1
    raise ValueError(fam)


TABLE = {(f, m): frozenset(a for a in ACTS[f] if works(f, m, a)) for f in MECHS for m in MECHS[f]}


def cells(fams) -> list[tuple[str, int]]:
    return [(f, t) for f in fams for t in LEVELS[f]]


# ---------------------------------------------------------------- worlds
_CONS, _VOW, _END = "bdfgklmnprstvz", "aeiou", "klmnrst"


def _names(rng: random.Random, k: int) -> list[str]:
    out: list[str] = []
    while len(out) < k:
        n = (rng.choice(_CONS) + rng.choice(_VOW) + rng.choice(_CONS) + rng.choice(_VOW) + rng.choice(_END)).capitalize()
        if all(n[:3] != o[:3] for o in out):
            out.append(n)
    return out


def make_pair(fam: str, T: int, rng: random.Random) -> list[dict]:
    """Two worlds with the same names and trials and different hidden rules. The rule is drawn uniformly, the
    trials are drawn without reference to it, and no world is rejected on its outcomes, so every action has
    the same prior chance of working and a strategy that ignores outcomes earns exactly chance."""
    trials = rng.sample(ACTS[fam], T)
    m0 = rng.choice(MECHS[fam])
    m1 = rng.choice(MECHS[fam])
    while TABLE[(fam, m1)] == TABLE[(fam, m0)]:
        m1 = rng.choice(MECHS[fam])
    nm = _names(rng, 4 if fam in ORDER_FAMS else 7)
    return [{"family": fam, "T": T, "names": nm, "trials": [list(t) for t in trials], "mech": _plain(m),
             "outs": [t in TABLE[(fam, m)] for t in trials]} for m in (m0, m1)]


def _plain(m):
    return [list(x) if isinstance(x, tuple) else x for x in m]


def _mech(w: dict):
    return tuple(tuple(x) if isinstance(x, list) else x for x in w["mech"])


def trials_of(w: dict) -> list[tuple]:
    return [tuple(t) for t in w["trials"]]


def working(w: dict) -> frozenset:
    return TABLE[(w["family"], _mech(w))]


def halved(w: dict) -> dict:
    """The same world with every second trial withheld (the withheld ones count as untried again)."""
    return dict(w, trials=w["trials"][::2], outs=w["outs"][::2], T=len(w["trials"][::2]))


# ---------------------------------------------------------------- prompt and answer
SKIN = {
    "tonic": ("A herbalist is trying to brew a tonic from seven herbs: {names}. Every brew uses exactly three of the herbs. "
              "Nobody has told you which brews work. These brews were tried:", "WORKED", "FAILED",
              "Name one brew of three herbs that will work. It must be different from every brew tried above.", "three herbs",
              lambda n, m: f"The tonic works only if {n[m[0]]} is in the brew and exactly one of {n[m[1]]} and {n[m[2]]} is in it."),
    "trio": ("A gate is watched by seven guards: {names}. Every shift has exactly three of the guards on duty. On some shifts the "
             "gate opens and on others it stays shut. Nobody has told you why. These shifts were tried:", "OPENED", "STAYED SHUT",
             "Name one shift of three guards for which the gate will open. It must be different from every shift tried above.", "three guards",
             lambda n, m: f"The gate opens only if exactly two of {n[m[0]]}, {n[m[1]]} and {n[m[2]]} are on the shift."),
    "alloy": ("A smith melts ingots from seven ores: {names}. Every ingot uses exactly three of the ores. Some ingots come out "
              "sound and others brittle. Nobody has told you why. These ingots were tried:", "SOUND", "BRITTLE",
              "Name one ingot of three ores that will come out sound. It must be different from every ingot tried above.", "three ores",
              lambda n, m: f"The ingot is sound only if exactly one of {n[m[0]]} and {n[m[1]]} is in it and {n[m[2]]} is not."),
    "choir": ("A choirmaster has seven singers: {names}. Every piece is sung by exactly three of them. Some groups blend and "
              "others clash. Nobody has told you why. These groups were tried:", "BLENDED", "CLASHED",
              "Name one group of three singers that will blend. It must be different from every group tried above.", "three singers",
              lambda n, m: (f"The group blends only if exactly one of {n[m[0][0]]} and {n[m[0][1]]} sings and exactly one of "
                            f"{n[m[1][0]]} and {n[m[1][1]]} sings.")),
    "relay": ("A relay team has four runners: {names}. With some running orders the team finishes the race and with others it "
              "drops the baton. Nobody has told you why. These running orders were tried:", "FINISHED", "DROPPED",
              "Give one running order of all four runners with which the team will finish. It must be different from every order tried above.",
              "four runners in order", lambda n, m: f"The team finishes only if {n[m[1]]} runs immediately after {n[m[0]]}."),
    "kiln": ("A potter puts four glazes on each pot, one after another: {names}. With some sequences the pot comes out clean and "
             "with others it cracks. Nobody has told you why. These sequences were tried:", "CLEAN", "CRACKED",
             "Give one sequence of all four glazes that will come out clean. It must be different from every sequence tried above.",
             "four glazes in sequence",
             lambda n, m: f"The pot comes out clean only if {n[m[0]]} goes on before {n[m[1]]} and {n[m[2]]} does not go on straight after {n[m[0]]}."),
    "convoy": ("Four wagons travel in single file: {names}. With some line-ups the convoy arrives and with others it breaks down. "
               "Nobody has told you why. These line-ups, front to back, were tried:", "ARRIVED", "BROKE DOWN",
               "Give one line-up of all four wagons with which the convoy will arrive. It must be different from every line-up tried above.",
               "four wagons front to back",
               lambda n, m: f"The convoy arrives only if {n[m[0]]} is ahead of {n[m[1]]} and {n[m[1]]} is not next to {n[m[2]]}."),
    "signal": ("A signalman raises four flags one after another: {names}. Some sequences are read correctly by the far tower and "
               "others are missed. Nobody has told you why. These sequences were tried:", "READ", "MISSED",
               "Give one sequence of all four flags that will be read. It must be different from every sequence tried above.",
               "four flags in sequence",
               lambda n, m: f"The sequence is read only if {n[m[1]]} goes up straight after {n[m[0]]}, or {n[m[2]]} goes up two places after {n[m[0]]}."),
    "dance": ("Four dancers enter the floor one at a time: {names}. With some entry orders the routine holds together and with "
              "others it falls apart. Nobody has told you why. These entry orders were tried:", "HELD", "FELL APART",
              "Give one entry order of all four dancers with which the routine will hold. It must be different from every order tried above.",
              "four dancers in order",
              lambda n, m: f"The routine holds only if {n[m[0]]} enters before {n[m[1]]} and {n[m[1]]} enters next to {n[m[2]]}."),
}


def _sep(fam: str) -> str:
    return " > " if fam in ORDER_FAMS else ", "


def show(w: dict, a) -> str:
    return _sep(w["family"]).join(w["names"][e] for e in a)


def render(w: dict, stated: bool = False) -> str:
    intro, good, bad, ask, what, rule = SKIN[w["family"]]
    lines = [f"{i + 1}. {show(w, t)} -> {good if o else bad}" for i, (t, o) in enumerate(zip(w["trials"], w["outs"]))]
    known = ("\n\nThe rule is known: " + rule(w["names"], _mech(w))) if stated else ""
    form = "'Answer: W > X > Y > Z'" if w["family"] in ORDER_FAMS else "'Answer: X, Y, Z'"
    sep = "' > '" if w["family"] in ORDER_FAMS else "commas"
    return (f"{intro.format(names=', '.join(w['names']))}\n" + "\n".join(lines) +
            f"{known}\n\n{ask}\nWrite only the {what}, separated by {sep}, like {form}.")


def answer_line(text: str):
    m = re.findall(r"Answer\s*:\s*([^\n]*)", text)
    return m[-1] if m else None


def parse(w: dict, line: str):
    """One complete action in this world's names, or None with a reason. No repair, no partial credit."""
    toks = [t for t in re.findall(r"[A-Za-z]+", line.strip().split("\n")[0]) if t.lower() not in ("and", "then", "answer")]
    if not toks:
        return None, "empty"
    if all(t in ("W", "X", "Y", "Z") for t in toks):
        return None, "copied_example"
    idx = {n.lower(): i for i, n in enumerate(w["names"])}
    if any(t.lower() not in idx for t in toks):
        return None, "unknown_word"
    a = [idx[t.lower()] for t in toks]
    need = 4 if w["family"] in ORDER_FAMS else 3
    if len(a) != need:
        return None, "wrong_size"
    if len(set(a)) != need:
        return None, "duplicate"
    return (tuple(a) if w["family"] in ORDER_FAMS else tuple(sorted(a))), "ok"


def judge(w: dict, text: str, need_answer_line: bool = True) -> dict:
    """The verdict on one model output: is it one well-formed action, is it new, and did it work when run."""
    line = answer_line(text) if need_answer_line else text
    if line is None:
        return {"valid": False, "reason": "no_answer_line", "new": False, "worked": False, "action": None}
    a, why = parse(w, line)
    if a is None:
        return {"valid": False, "reason": why, "new": False, "worked": False, "action": None}
    new = a not in set(trials_of(w))
    return {"valid": True, "reason": "ok", "new": new, "worked": bool(new and a in working(w)), "action": list(a)}


# ---------------------------------------------------------------- reference rules (exact distributions over untried actions)
def _uni(c) -> dict:
    return {a: 1 / len(c) for a in c}


def _top(un, score) -> dict:
    b = max(score)
    return _uni([a for a, s in zip(un, score) if s == b])


def _adj(a) -> set:
    return {(a[i], a[i + 1]) for i in range(len(a) - 1)}


def _prec(a) -> set:
    return {(a[i], a[j]) for i in range(len(a)) for j in range(i + 1, len(a))}


def _kendall(a, b) -> int:
    return len(_prec(a) - _prec(b))


def split(w: dict):
    """(untried actions, shown successes, shown failures)"""
    tr = trials_of(w)
    tried = set(tr)
    return ([a for a in ACTS[w["family"]] if a not in tried], [t for t, o in zip(tr, w["outs"]) if o],
            [t for t, o in zip(tr, w["outs"]) if not o])


def tweak_rules(w: dict) -> dict:
    """Reference line 'tweak': a fixed edit of ONE shown trial, the nearest or farthest untried action, or a
    single-slot count. 'guess' is the uniform untried action."""
    un, S, F = split(w)
    order = w["family"] in ORDER_FAMS
    dist = _kendall if order else (lambda a, b: len(set(a) ^ set(b)))
    tried = set(trials_of(w))
    d = {"guess": _uni(un)}
    d["nearest_success"] = _top(un, [-min(dist(a, s) for s in S) for a in un]) if S else d["guess"]
    d["farthest_failure"] = _top(un, [min(dist(a, f) for f in F) for a in un]) if F else d["guess"]
    if order:
        cnt = Counter()
        for t, o in zip(trials_of(w), w["outs"]):
            for p, e in enumerate(t):
                cnt[(p, e)] += 1 if o else -1
        d["slot_count"] = _top(un, [sum(cnt[(p, e)] for p, e in enumerate(a)) for a in un])
        for sig in ORD[1:]:
            for nm, src in (("S", S), ("F", F)):
                c = sorted({tuple(s[i] for i in sig) for s in src} - tried)
                d[f"{nm}:perm{''.join(map(str, sig))}"] = _uni(c) if c else d["guess"]
    else:
        net = Counter(e for s in S for e in s)
        net.subtract(e for f in F for e in f)
        d["slot_count"] = _top(un, [sum(net[e] for e in a) for a in un])
        for j in (1, 2, 3):
            for nm, src in (("S", S), ("F", F)):
                c = [a for a in un if any(len(set(a) ^ set(s)) == 2 * j for s in src)]
                d[f"{nm}:swap{j}"] = _uni(c) if c else d["guess"]
    return d


def count_rules(w: dict) -> dict:
    """Reference line 'counter': short rules that count names or neighbouring pairs across the shown trials and are
    never told which family they are in. Found by the shortcut hunt of 2026-11-20 (see PLAN.md section 20)."""
    un, S, F = split(w)
    d = {}
    if w["family"] in ORDER_FAMS:
        v3211 = [sum(3 * len(_adj(a) & _adj(s)) + len(_prec(a) & _prec(s)) for s in S)
                 - sum(2 * len(_adj(a) & _adj(f)) + len(_prec(a) & _prec(f)) for f in F) for a in un]
        d["pair_vote"] = _top(un, [sum(len(_adj(a) & _adj(s)) for s in S) - sum(len(_adj(a) & _adj(f)) for f in F) for a in un])
        d["before_after_vote"] = _top(un, [sum(len(_prec(a) & _prec(s)) for s in S) - sum(len(_prec(a) & _prec(f)) for f in F) for a in un])
        d["vote_3211"] = _top(un, v3211)
        bad = set().union(*[_adj(f) for f in F]) if F else set()
        good = Counter(p for s in S for p in _adj(s))
        d["safe_pair"] = _top(un, [(sum(good[p] for p in _adj(a) - bad), v) for a, v in zip(un, v3211)])
        keep = (set.intersection(*[_adj(s) for s in S]) - bad) if S else set()
        c = [a for a in un if _adj(a) & keep]
        d["common_pair"] = _uni(c) if c else _top(un, [-len(_adj(a) & bad) for a in un])
        place = Counter()
        for s in S:
            for p, e in enumerate(s):
                place[e] += p
        d["place_in_successes"] = _top(un, [sum(p * place[e] for p, e in enumerate(a)) for a in un])
        d["one_swap_vote"] = _top(un, [sum(len(_prec(a) & _prec(s)) == 5 for s in S) - sum(len(_prec(a) & _prec(f)) == 5 for f in F) for a in un])
    else:
        ns, nf = Counter(e for s in S for e in s), Counter(e for f in F for e in f)
        net = Counter(ns)
        net.subtract(nf)
        near_f = [sum(len(set(a) & set(f)) == 2 for f in F) for a in un]
        near_s = [sum(len(set(a) & set(s)) == 2 for s in S) for a in un]
        by_succ = [sorted(a, key=lambda e: (-ns[e], nf[e])) for a in un]
        two_up = [ns[v[0]] + ns[v[1]] + nf[v[2]] - ns[v[2]] for v in by_succ]
        nets = [sorted((net[e] for e in a), reverse=True) for a in un]
        d["two_up_one_down"] = _top(un, two_up)
        d["two_up_one_down_tb"] = _top(un, [(s, -nfar) for s, nfar in zip(two_up, near_f)])
        d["two_best_minus_worst"] = _top(un, [v[0] + v[1] - v[2] for v in nets])
        d["two_best_failure_mate"] = _top(un, [2 * (v[0] + v[1]) + 2 * f - s for v, f, s in zip(nets, near_f, near_s)])
        co = Counter(p for s in S for p in itertools.combinations(s, 2))
        co.subtract(p for f in F for p in itertools.combinations(f, 2))
        d["member_pair_vote"] = _top(un, [sum(co[p] for p in itertools.combinations(a, 2)) for a in un])
        d["seen_in_a_success"] = _top(un, [sum(ns[e] > 0 for e in a) for a in un])
        d["success_count"] = _top(un, [sum(ns[e] for e in a) for a in un])
    return d


def solver(w: dict, family: str | None = None) -> dict:
    """Reference line 'solver': the action most likely to work given every rule of `family` that agrees best with
    the shown trials. With the world's own family this is the exact posterior pick. With another family of the
    same answer shape it is the 'sibling transfer' line: what knowing only that other family's rules would give."""
    fam = family or w["family"]
    un, tr = split(w)[0], trials_of(w)
    agree = {m: sum((t in TABLE[(fam, m)]) == o for t, o in zip(tr, w["outs"])) for m in MECHS[fam]}
    best = max(agree.values())
    cons = [m for m, v in agree.items() if v == best]
    post = [sum(a in TABLE[(fam, m)] for m in cons) / len(cons) for a in un]
    b = max(post)
    return _uni([a for a, p in zip(un, post) if abs(p - b) < 1e-12])


def pass_rate(w: dict, dist: dict) -> float:
    ok = working(w)
    return sum(p for a, p in dist.items() if a in ok)


def draw(dist: dict, rng: random.Random):
    acts = sorted(dist)
    return rng.choices(acts, weights=[dist[a] for a in acts])[0]


# ---------------------------------------------------------------- overlap between families, and twins across splits
def overlap(fam_a: str, fam_b: str) -> dict:
    """How alike two families of the same answer shape are: is any rule's working set of one inside one of the
    other's, and the largest Jaccard overlap between any two working sets."""
    A, B = {TABLE[(fam_a, m)] for m in MECHS[fam_a]}, {TABLE[(fam_b, m)] for m in MECHS[fam_b]}
    return {"a_inside_b": any(x <= y for x in A for y in B), "b_inside_a": any(y <= x for x in A for y in B),
            "max_jaccard": max(len(x & y) / len(x | y) for x in A for y in B)}


def evidence_key(w: dict) -> tuple:
    """The trial table up to a renaming of the names. Two worlds with the same key show a model the same evidence,
    so one of them must not sit in a training pool while the other is read."""
    n = len(w["names"])
    order = w["family"] in ORDER_FAMS
    rows = list(zip(trials_of(w), w["outs"]))
    best = None
    for perm in itertools.permutations(range(n)):
        key = tuple(sorted(((tuple(perm[e] for e in t) if order else tuple(sorted(perm[e] for e in t))), o) for t, o in rows))
        if best is None or key < best:
            best = key
    return (w["family"], w["T"], best)


def evidence_sig(w: dict) -> tuple:
    """A cheap invariant of evidence_key: worlds with different signatures cannot be twins."""
    c = Counter()
    for t, o in zip(trials_of(w), w["outs"]):
        for p, e in enumerate(t):
            c[(e, p if w["family"] in ORDER_FAMS else 0, o)] += 1
    per = Counter()
    for (e, p, o), v in c.items():
        per[e] += v * (1000 if o else 1) * (1 + 7 * p)
    return (w["family"], w["T"], sum(w["outs"]), tuple(sorted(per.values())))
