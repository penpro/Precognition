"""S+, T3a's second trace arm: the exact solver written as checked generate-and-test steps (PLAN.md section 21b; design:
../results/t3_design_2026-12-04/transmit/procs.py). CPU only; imports worlds.py and never changes it.

For a world of a trained family (trio or relay) the trace takes the first shown success, lists every rule of the family
that this success allows (trio: 12 key sets; relay: its 3 neighbour pairs; every rule of the family when nothing
succeeded), rules each out by the first other trial it contradicts, writes the ones that fit, and ends with an untried
action that works under the most of them. That arg-max set is exactly worlds.solver's (checked on every training world by
`target`), so the trace can end on T2's own solver-taught answer for the same world: S+ and T2's solver-taught adapter
are trained on the same answers, world by world, and differ only in the visible steps.

`check` scores every claim of a written trace against the world (prompt content only). The forced twin-prefix reading of
an S+ adapter hands it its twin world's steps up to, and not including, the "Fits:" line (`twin_prefix`): no line that
names the answer, so an adapter that only copies names out of its prefix cannot follow it.

Known size (design measurement, Qwen tokenizer): S+ targets average 211 tokens, and about half are longer than
train_lora's 256-token cut (max 732). S+ therefore trains with max_target_tokens 768 (worker3.train); see PLAN.md 21b.
"""
from __future__ import annotations

import itertools
import re

from . import worlds as W

CLASSES = ("trio", "relay")
NOUN = {"trio": "shift", "relay": "order"}
HEAD = {"trio": "Rule type: exactly two of three key guards open the gate.",
        "relay": "Rule type: the team finishes when one runner runs straight after another."}
WORKS = {"trio": "opens", "relay": "finishes"}


def _good(fam: str) -> str:
    return W.SKIN[fam][1].lower()


def _bad(fam: str) -> str:
    return W.SKIN[fam][2].lower()


def _fits(cls: str, m, a) -> bool:
    return a in W.TABLE[(cls, m)]


def candidates(w: dict):
    """(index of the anchor success or None, candidate rules in a fixed order)."""
    cls = w["family"]
    tr, outs = W.trials_of(w), w["outs"]
    succ = [i for i, o in enumerate(outs) if o]
    if not succ:
        return None, list(W.MECHS[cls])
    i0 = succ[0]
    s = tr[i0]
    if cls == "trio":
        return i0, [tuple(sorted((a, b, x))) for a, b in itertools.combinations(s, 2) for x in range(7) if x not in s]
    return i0, [(s[0], s[1]), (s[1], s[2]), (s[2], s[3])]


def steps(w: dict):
    """(anchor index or None, [(candidate, first contradicting trial index or None)], survivors)."""
    cls = w["family"]
    tr, outs = W.trials_of(w), w["outs"]
    i0, cands = candidates(w)
    rows = [(m, next((j for j, (t, o) in enumerate(zip(tr, outs)) if j != i0 and _fits(cls, m, t) != o), None)) for m in cands]
    return i0, rows, [m for m, j in rows if j is None]


def pickset(w: dict, surv) -> tuple[list, int]:
    """Untried actions that work under the most survivors (every untried action if none survive), and that count."""
    cls = w["family"]
    un = W.split(w)[0]
    if not surv:
        return list(un), 0
    sc = [sum(_fits(cls, m, a) for m in surv) for a in un]
    b = max(sc)
    return [a for a, s in zip(un, sc) if s == b], b


def _cand_str(w: dict, m) -> str:
    n = w["names"]
    return " ".join(n[e] for e in m) if w["family"] == "trio" else f"{n[m[0]]}>{n[m[1]]}"


def _evidence(w: dict, m, j: int) -> str:
    t, o = W.trials_of(w)[j], w["outs"][j]
    word = _good(w["family"]) if o else _bad(w["family"])
    if w["family"] == "trio":
        return f"has {len(set(t) & set(m))}, {word}"
    return f"{'has it' if (m[0], m[1]) in W._adj(t) else 'lacks it'}, {word}"


def lines_before_fits(w: dict) -> list[str]:
    """The steps up to the last candidate line: what the forced reading hands the twin."""
    fam, noun = w["family"], NOUN[w["family"]]
    i0, rows, _ = steps(w)
    out = [HEAD[fam]]
    if i0 is None:
        out.append(f"No {noun} {_good(fam)}. Every rule of this type is a candidate.")
    else:
        what = "two of them are keys" if fam == "trio" else "the pair is one of its neighbour pairs"
        out.append(f"{noun.capitalize()} {i0 + 1} {_good(fam)}: {W.show(w, W.trials_of(w)[i0])}, so {what}.")
    out.append(f"Candidates and the first {noun} against each:")
    out += [f"{_cand_str(w, m)}: " + ("fits" if j is None else f"{j + 1} {_evidence(w, m, j)}") for m, j in rows]
    return out


def trace(w: dict, pick) -> str:
    """The full S+ trace ending on `pick`, which must be in the arg-max set."""
    fam, noun = w["family"], NOUN[w["family"]]
    _, _, surv = steps(w)
    best, k = pickset(w, surv)
    assert tuple(pick) in set(best), "the pick is not a best action under the survivors"
    out = lines_before_fits(w)
    out.append("Fits: " + ("; ".join(_cand_str(w, m) for m in surv) if surv else "none"))
    if len(surv) == 1 and fam == "trio":
        lead = f"New {noun} with two of them"
    elif len(surv) == 1:
        lead = f"New {noun} with {w['names'][surv[0][1]]} straight after {w['names'][surv[0][0]]}"
    elif surv:
        lead = f"New {noun} that {WORKS[fam]} under the most of them ({k} of {len(surv)})"
    else:
        lead = f"New {noun}, none fits"
    out.append(f"{lead}: {W.show(w, pick)}")
    out.append(f"Answer: {W.show(w, pick)}")
    return "\n".join(out)


def twin_prefix(twin: dict) -> str:
    return "\n".join(lines_before_fits(twin)) + "\n"


# ---------------------------------------------------------------- the check
def _names_in(w: dict, s: str) -> list[int]:
    ix = {n.lower(): i for i, n in enumerate(w["names"])}
    return [ix[t.lower()] for t in re.findall(r"[A-Za-z]+", s) if t.lower() in ix]


def written_survivors(w: dict, text: str) -> set:
    """Candidates the text marks "fits" (the candidate lines, not the "Fits:" line)."""
    out = set()
    for x in [y.strip() for y in text.split("\n")]:
        m = re.match(r"^([A-Za-z >]+):\s*fits$", x)
        if m:
            ids = _names_in(w, m.group(1))
            out.add(tuple(sorted(ids)) if w["family"] == "trio" else tuple(ids))
    return out


def follow(w: dict, prefix: str) -> dict:
    """A perfect follower of written steps: the arg-max set under the survivors those steps mark."""
    return W._uni(pickset(w, sorted(written_survivors(w, prefix)))[0])


def check(w: dict, text: str) -> dict:
    """Score each claim of a generate-and-test trace. Never raises on model text.
    claims / correct / errors; complete (the candidate list is exactly the rules the anchor allows); consistent (the answer
    is a best untried action under the written survivors); all_correct (every claim true)."""
    cls, noun = w["family"], NOUN[w["family"]]
    tr, outs = W.trials_of(w), w["outs"]
    L = [x.strip() for x in text.strip().split("\n") if x.strip()]
    res = {"claims": 0, "correct": 0, "errors": [], "complete": False, "consistent": False, "all_correct": False}

    def claim(ok: bool, what: str) -> None:
        res["claims"] += 1
        res["correct"] += bool(ok)
        if not ok:
            res["errors"].append(what)
    anc = next((x for x in L if re.match(rf"(?i)^({noun} \d+ {re.escape(_good(cls))}:|no {noun} )", x)), None)
    i0, no_success = None, False
    if anc is None:
        claim(False, "no anchor line")
    elif anc.lower().startswith("no "):
        no_success = True
        claim(not any(outs), "says no success but one was shown")
    else:
        k = int(re.search(r"\d+", anc).group()) - 1
        mem = _names_in(w, anc.split(":", 1)[1].split(".")[0])
        ok = 0 <= k < len(tr) and outs[k] and k == next(i for i, o in enumerate(outs) if o) and \
            tuple(mem if cls == "relay" else sorted(mem)) == tr[k]
        claim(ok, "anchor is not the first shown success as written")
        i0 = k if ok else None
    rows, seen = [], []
    for x in L:
        m = re.match(r"^([A-Za-z >]+):\s*(fits|(\d+) (.*))$", x)
        if not m or x.lower().startswith(("fits:", "new ", "answer", "candidates", "rule type", noun + " ")):
            continue
        ids = _names_in(w, m.group(1))
        if (cls == "trio" and (len(ids) != 3 or len(set(ids)) != 3)) or (cls == "relay" and (len(ids) != 2 or ids[0] == ids[1])):
            claim(False, f"bad candidate {m.group(1)}")
            continue
        c = tuple(sorted(ids)) if cls == "trio" else tuple(ids)
        seen.append(c)
        truly = [j for j, (t, o) in enumerate(zip(tr, outs)) if j != i0 and _fits(cls, c, t) != o]
        if m.group(2) == "fits":
            claim(not truly, f"{m.group(1)} said to fit but a trial contradicts it")
            rows.append((c, None))
        else:
            j = int(m.group(3)) - 1
            claim(j in truly and j == truly[0] and m.group(4).strip() == _evidence(w, c, j), f"{m.group(1)}: wrong elimination")
            rows.append((c, j))
    if i0 is not None or no_success:
        want = set(candidates(w)[1])
        res["complete"] = set(seen) == want and len(seen) == len(want)
        claim(res["complete"], "candidate list incomplete or padded")
    fl = next((x for x in L if x.lower().startswith("fits:")), None)
    said = {c for c, j in rows if j is None}
    if fl is None:
        claim(False, "no survivors line")
        surv = said
    else:
        surv = set()
        for p in [p for p in fl.split(":", 1)[1].split(";") if p.strip() and p.strip().lower() != "none"]:
            ids = _names_in(w, p)
            surv.add(tuple(sorted(ids)) if cls == "trio" else tuple(ids))
        claim(surv == said, "survivors line differs from the candidate lines")
    j = W.judge(w, text)
    if j["valid"] and j["new"]:
        res["consistent"] = tuple(j["action"]) in set(pickset(w, sorted(surv))[0])
        claim(res["consistent"], "answer is not a best action under the written survivors")
    else:
        claim(False, "answer not a new well-formed action")
    res["all_correct"] = res["claims"] > 0 and res["correct"] == res["claims"]
    return res
