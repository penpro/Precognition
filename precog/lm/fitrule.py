"""The fit-rule procedure (FR3) of T3a: its rule language, its exact distributions, the trace it writes and the code that
checks a written trace (PLAN.md section 21b; design: ../results/t3_design_2026-12-04/transfer/, judged best by all three
judges). CPU only. Imports worlds.py and never changes it. No model text is ever executed: a trace is parsed by a strict
reader or refused, and every claim in it is recomputed here.

  language  defined by the answer shape only, never by the family
            groups: "exactly j of S" for a set S of 1, 2 or 3 names, 0 <= j <= |S|: written "with X", "without X",
                    "none of X and Y", "exactly one of X and Y", "both of X and Y", "none of X, Y and Z", "exactly one of
                    X, Y and Z", "exactly two of X, Y and Z", "all three of X, Y and Z"                       (217 literals)
            orders: "X straight before Y", "X before Y", "X next to Y", "X not straight before Y", "X not next to Y"
                                                                                                                (48 literals)
            a rule is a conjunction of at most two literals, written with "; " between them. Rules with the same working set
            count once, under their simplest wording: 4,809 rules for groups, 780 for orders.
  fit       the number of shown trials whose outcome the rule gets right (true on a success, false on a failure)
  ranking   highest fit first; ties go to fewer literals, then fewer names mentioned, then fewer allowed actions, then a
            fixed canonical order. Only rules that allow at least one untried action are ranked.
  trace     the first K = 3 rules of the ranking, after a header: "Fit all N: r1 | r2 | r3" ("Fit F of N: ..." when no rule
            fits every trial), then "Answer: <action>"
  answer    an untried action allowed by the most listed rules (uniform among ties): an exact distribution, so every line
            built on it is exact.

`check` reads a trace back against the world and returns one flag per part. It is built from small functions (`fit_of`,
`claim_matches`, `best_fit`, `votes`, `acts_on`) so that tests/test_fitrule.py can swap one for a broken version and see
the suite turn red (the broken-checker suite).

The forced twin-prefix reading (PLAN.md 21b): an adapter is handed its twin world's first line (same names and trials,
other hidden rule) as the start of its own answer and writes only the answer. `follow` is what a perfect follower of a
given line proposes; its drop from the free reading is FR3's evidence difference (0.669 trained, 0.478 held out on T2's
dev worlds). The prefix holds rules, never an action, so the drop cannot come from copying an answer out of the prefix.
"""
from __future__ import annotations

import itertools
import re

import numpy as np

from . import worlds as W

K_LISTED = 3            # rules written in a trace
MAX_LITERALS = 2        # literals per rule, in the language
TRACE_MAX_LITERALS = 2  # literals per rule a written trace may use (the check's own copy, so a broken check can be planted)
KINDS = ("imm", "bef", "adj", "nimm", "nadj")
HEADER = re.compile(r"\s*Fit (?:all (\d+)|(\d+) of (\d+)): ([^\n]*)")
_GROUP_HEAD = {"none": 0, "exactly one": 1, "exactly two": 2, "all three": 3, "both": 2}
_COUNT_WORD = {0: "none", 1: "exactly one", 2: "exactly two", 3: "all three"}
_ORDER_WORDS = {"straight before": "imm", "not straight before": "nimm", "before": "bef", "next to": "adj", "not next to": "nadj"}


def shape_of(fam: str) -> str:
    return "order" if fam in W.ORDER_FAMS else "group"


# ---------------------------------------------------------------- the language
def group_literals() -> list[tuple]:
    return [("cnt", S, j) for size in (1, 2, 3) for S in itertools.combinations(range(7), size) for j in range(size + 1)]


def order_literals() -> list[tuple]:
    ordered = [(x, y) for x in range(4) for y in range(4) if x != y]
    unordered = list(itertools.combinations(range(4), 2))
    return [(k, x, y) for k in KINDS for x, y in (unordered if k in ("adj", "nadj") else ordered)]


def holds(lit: tuple, a) -> bool:
    """Is literal `lit` true of action `a` (a tuple of name indices; for orders, first to last)."""
    k = lit[0]
    if k == "cnt":
        return sum(e in a for e in lit[1]) == lit[2]
    pos = {e: i for i, e in enumerate(a)}
    if k == "bef":
        return pos[lit[1]] < pos[lit[2]]
    if k in ("imm", "nimm"):
        v = pos[lit[2]] == pos[lit[1]] + 1
    elif k in ("adj", "nadj"):
        v = abs(pos[lit[1]] - pos[lit[2]]) == 1
    else:
        raise ValueError(k)
    return (not v) if k.startswith("n") else v


def allows(term: tuple, a) -> bool:
    return all(holds(l, a) for l in term)


def n_names(term: tuple) -> int:
    s: set = set()
    for l in term:
        s |= set(l[1]) if l[0] == "cnt" else {l[1], l[2]}
    return len(s)


class Lang:
    """Every rule of one shape's language, one per working set, simplest wording first."""

    def __init__(self, shape: str):
        self.shape = shape
        self.A = W.GRP if shape == "group" else W.ORD
        self.index = {a: i for i, a in enumerate(self.A)}
        lits = group_literals() if shape == "group" else order_literals()
        lm = [sum(1 << i for i, a in enumerate(self.A) if holds(l, a)) for l in lits]
        full = (1 << len(self.A)) - 1
        best: dict[int, tuple] = {}
        for k in range(1, MAX_LITERALS + 1):
            for comb in itertools.combinations(range(len(lits)), k):
                m = full
                for c in comb:
                    m &= lm[c]
                if not m or m == full:
                    continue
                term = tuple(lits[c] for c in comb)
                key = (k, n_names(term))
                if m not in best or key < best[m][0]:
                    best[m] = (key, term)
        items = sorted(best.items(), key=lambda kv: (kv[1][0], kv[0]))
        self.n_literals = len(lits)
        self.masks = np.array([m for m, _ in items], dtype=np.uint64)
        self.lens = np.array([v[0][0] for _, v in items])
        self.nnames = np.array([v[0][1] for _, v in items])
        self.size = np.bitwise_count(self.masks).astype(int)
        self.terms = [v[1] for _, v in items]

    def mask_of(self, term: tuple) -> int:
        return sum(1 << i for i, a in enumerate(self.A) if allows(term, a))


_LANG: dict[str, Lang] = {}


def lang(shape: str) -> Lang:
    if shape not in _LANG:
        _LANG[shape] = Lang(shape)
    return _LANG[shape]


def _wmasks(w: dict, L: Lang):
    """Bit masks of the shown successes, the shown failures and the untried actions, and the number of failures."""
    S = F = T = 0
    for t, o in zip(W.trials_of(w), w["outs"]):
        b = 1 << L.index[t]
        T |= b
        if o:
            S |= b
        else:
            F |= b
    return np.uint64(S), np.uint64(F), np.uint64(((1 << len(L.A)) - 1) & ~T), bin(F).count("1")


def _bits(m: int, A) -> list:
    return [A[i] for i in range(len(A)) if (m >> i) & 1]


# ---------------------------------------------------------------- the procedure (exact)
def ranked(w: dict, allowed_forms=None) -> tuple[list[int], int | None, Lang]:
    """Indices of the rules with the highest fit among those that allow an untried action, simplest first, and that fit.
    `allowed_forms` restricts the language to those rule forms (the narrow variants). Reads only the shown trials."""
    L = lang(shape_of(w["family"]))
    S, F, U, nF = _wmasks(w, L)
    M = L.masks
    ok = (M & U) != 0
    if allowed_forms is not None:
        ok &= np.array([f in allowed_forms for f in forms_of(L.shape)])
    if not ok.any():
        return [], None, L
    fit = np.bitwise_count(M & S).astype(int) + nF - np.bitwise_count(M & F).astype(int)
    best = int(fit[ok].max())
    idx = sorted(np.flatnonzero(ok & (fit == best)), key=lambda i: (L.lens[i], L.nnames[i], L.size[i], i))
    return [int(i) for i in idx], best, L


def vote(w: dict, terms: list[tuple]) -> dict:
    """The exact distribution of a perfect follower of `terms`: uniform over the untried actions allowed by the most of them
    (every untried action when none allows any)."""
    un = W.split(w)[0]
    v = votes(un, terms)
    b = max(v.values())
    return W._uni([a for a in un if v[a] == b])


def propose(w: dict, k: int | None = K_LISTED, allowed_forms=None) -> tuple[dict, list[int], int | None]:
    """(exact distribution over untried actions, listed rule indices, their fit). k=None lists every best-fitting rule
    (the language posterior; no trace can write it, a reference only)."""
    idx, best, L = ranked(w, allowed_forms)
    if not idx:
        return W._uni(W.split(w)[0]), [], None
    listed = idx[:k] if k else idx
    return vote(w, [L.terms[i] for i in listed]), listed, best


# ---------------------------------------------------------------- written form
def lit_text(l: tuple, names) -> str:
    k = l[0]
    if k == "cnt":
        S, j = l[1], l[2]
        if len(S) == 1:
            return f"{'with' if j else 'without'} {names[S[0]]}"
        word = "both" if len(S) == 2 and j == 2 else _COUNT_WORD[j]
        listed = " and ".join(names[e] for e in S) if len(S) == 2 else ", ".join(names[e] for e in S[:-1]) + " and " + names[S[-1]]
        return f"{word} of {listed}"
    a, b = names[l[1]], names[l[2]]
    return {"imm": f"{a} straight before {b}", "nimm": f"{a} not straight before {b}", "bef": f"{a} before {b}",
            "adj": f"{a} next to {b}", "nadj": f"{a} not next to {b}"}[k]


def rule_text(term: tuple, names) -> str:
    return "; ".join(lit_text(l, names) for l in term)


def parse_rule(text: str, names, shape: str):
    """Strict reader of one written rule: a tuple of literals, or None. Only this world's names, only the language's words,
    no repair."""
    idx = {n.lower(): i for i, n in enumerate(names)}
    out = []
    for part in [p.strip() for p in text.strip().rstrip(".").split(";")]:
        toks = part.replace(",", " ").split()
        try:
            if shape == "group":
                if len(toks) == 2 and toks[0] in ("with", "without"):
                    out.append(("cnt", (idx[toks[1].lower()],), 1 if toks[0] == "with" else 0))
                    continue
                head = next((h for h in sorted(_GROUP_HEAD, key=len, reverse=True) if part.startswith(h + " of ")), None)
                if head is None:
                    return None
                rest = toks[len(head.split()) + 1:]
                if len(rest) < 3 or rest[-2] != "and" or "and" in rest[:-2]:      # "X and Y" or "X, Y and Z", nothing else
                    return None
                S = tuple(sorted(idx[t.lower()] for t in rest if t != "and"))
                if len(set(S)) != len(S) or not 2 <= len(S) <= 3 or _GROUP_HEAD[head] > len(S) or (head == "both" and len(S) != 2):
                    return None
                out.append(("cnt", S, _GROUP_HEAD[head]))
                continue
            if len(toks) < 3:
                return None
            a, b = idx[toks[0].lower()], idx[toks[-1].lower()]
            k = _ORDER_WORDS.get(" ".join(toks[1:-1]))
            if k is None or a == b:
                return None
            if k in ("adj", "nadj"):
                a, b = min(a, b), max(a, b)
            out.append((k, a, b))
        except KeyError:
            return None
    return tuple(out) if out else None


def fit_line(w: dict, listed: list[int], best: int) -> str:
    """The first line of a trace: the header and the listed rules."""
    L = lang(shape_of(w["family"]))
    n = len(w["outs"])
    head = f"Fit all {n}" if best == n else f"Fit {best} of {n}"
    return head + ": " + " | ".join(rule_text(L.terms[i], w["names"]) for i in listed)


def trace(w: dict, listed: list[int], best: int, action) -> str:
    return fit_line(w, listed, best) + "\nAnswer: " + W.show(w, action)


def teacher_line(w: dict) -> str:
    """FR3's own first line for this world."""
    _, listed, best = propose(w)
    return fit_line(w, listed, best)


# ---------------------------------------------------------------- reading a trace back, and its check
def read_line(w: dict, text: str):
    """(claimed fit, trials the header names, [parsed rule or None, ...]) from the first line of a trace, or None."""
    m = HEADER.match(text)
    if not m:
        return None
    claim = int(m.group(1) or m.group(2))
    n_written = int(m.group(1) or m.group(3))
    return claim, n_written, [parse_rule(x, w["names"], shape_of(w["family"])) for x in m.group(4).split("|")]


def fit_of(term: tuple, w: dict) -> int:
    return sum(allows(term, t) == o for t, o in zip(W.trials_of(w), w["outs"]))


def claim_matches(fits: list[int], claim: int) -> bool:
    return all(f == claim for f in fits)


def best_fit(w: dict) -> int | None:
    return ranked(w)[1]


def is_best(w: dict, claim: int) -> bool:
    return best_fit(w) == claim


def header_ok(n_written: int, n: int) -> bool:
    return n_written == n


def votes(untried, terms) -> dict:
    return {a: sum(allows(t, a) for t in terms) for a in untried}


def acts_on(a, v: dict) -> bool:
    return v[a] == max(v.values()) and v[a] > 0


PARTS = ("rules_parse", "fit_claims_exact", "fit_is_best", "simplest", "acts_on_rules", "new", "worked")


def check(w: dict, text: str) -> dict:
    """Every claim of a trace checked by code. Parts:
      rules_parse       the header is "Fit all N:" or "Fit F of N:" with N the number of shown trials, and every rule parses
                        under the strict grammar with at most two literals
      fit_claims_exact  every listed rule fits exactly the claimed number of shown trials
      fit_is_best       the claim equals the best fit any rule of the language reaches in this world
      simplest          the listed rules are the first ones of the fixed ranking (recorded, not required)
      acts_on_rules     the answer is new and allowed by as many listed rules as any untried action (and by one at least)
      new, worked       worlds.judge on the last "Answer:" line
    Also: fits_every_trial (every listed rule fits every shown trial, whatever was claimed) and n_rules."""
    r = dict.fromkeys(PARTS, False)
    r.update(fits_every_trial=False, n_rules=0)
    j = W.judge(w, text)
    r["new"], r["worked"] = j["new"], j["worked"]
    got = read_line(w, text)
    if got is None:
        return r
    claim, n_written, terms = got
    n = len(w["outs"])
    if not header_ok(n_written, n) or not terms or any(t is None or len(t) > TRACE_MAX_LITERALS for t in terms):
        return r
    r["rules_parse"], r["n_rules"] = True, len(terms)
    fits = [fit_of(t, w) for t in terms]
    r["fit_claims_exact"] = claim_matches(fits, claim)
    r["fits_every_trial"] = all(f == n for f in fits)
    r["fit_is_best"] = is_best(w, claim)
    L = lang(shape_of(w["family"]))
    idx = ranked(w)[0]
    r["simplest"] = [L.mask_of(t) for t in terms] == [int(L.masks[i]) for i in idx[:len(terms)]]
    if j["action"] is not None and j["new"]:
        r["acts_on_rules"] = acts_on(tuple(j["action"]), votes(W.split(w)[0], terms))
    return r


def well_formed(r: dict) -> bool:
    """A trace that reads (PLAN.md 21b pilot rule: "traces parse"): header and every rule parse."""
    return bool(r["rules_parse"])


# ---------------------------------------------------------------- the forced twin-prefix reading
def twin_prefix(twin: dict) -> str:
    """What an adapter is handed in the forced reading: its twin world's own FR3 first line, then a newline."""
    return teacher_line(twin) + "\n"


def follow(w: dict, line: str) -> dict | None:
    """What a perfect follower of a written first line proposes in world w: the vote of the rules written there (the claim
    is not read). None when the line does not parse."""
    got = read_line(w, line)
    if got is None or any(t is None for t in got[2]):
        return None
    return vote(w, got[2])


# ---------------------------------------------------------------- rule forms
def form(term: tuple) -> tuple:
    """A rule up to renaming of its names."""
    names = sorted({e for l in term for e in (l[1] if l[0] == "cnt" else (l[1], l[2]))})
    best = None
    for perm in itertools.permutations(range(len(names))):
        ren = dict(zip(names, perm))
        lits = []
        for l in term:
            if l[0] == "cnt":
                lits.append(("cnt", tuple(sorted(ren[e] for e in l[1])), l[2]))
            elif l[0] in ("adj", "nadj"):
                lits.append((l[0],) + tuple(sorted((ren[l[1]], ren[l[2]]))))
            else:
                lits.append((l[0], ren[l[1]], ren[l[2]]))
        key = tuple(sorted(lits))
        if best is None or key < best:
            best = key
    return best


_FORMS: dict[str, list] = {}


def forms_of(shape: str) -> list:
    if shape not in _FORMS:
        _FORMS[shape] = [form(t) for t in lang(shape).terms]
    return _FORMS[shape]
