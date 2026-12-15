"""T1b: the checks that must hold before any T3 number counts (PLAN.md sections 19 and 21). CPU only. Imports worlds.py
and fitrule.py and changes neither.

  matrix         the planted-idea matrix: nine kinds of planted answer per family, each with its exact expected verdict.
                 Expected verdicts come from this module's own reading of the hidden rules (`works`), never from worlds.py.
  read_world     an independent reader that rebuilds a world (family, names, trials, outcomes) from its prompt text alone,
                 with its own table of outcome words; it also refuses a prompt that states the rule
  rule_true      an independent, string-level evaluator of a written fit rule on one trial written as names
  trace_suite    the fit-rule checker's suite: every teacher trace passes, eight planted corruptions fail the parts they
                 must, and the string-level evaluator agrees with fitrule on every listed rule and every trial
  BROKEN_JUDGES, BROKEN_TRACE_CHECKERS
                 eight deliberately broken versions each of the verdict and of the trace check. `breaking(name)` installs
                 one for the length of a with-block; each must turn its suite red (tests/test_t1b.py, tests/test_fitrule.py)
  record_hash / verify_hashes
                 raw outputs are hashed into a ledger as soon as they are stored, before any verdict is computed; a summary
                 refuses a read file whose bytes no longer match
  track_line / append_track
                 the tracking file (T5): one line per adapter reading, worked rate beside its other numbers
  same_layout    the same-layout repeat: two readings of the same prompts in the same batches must give identical answers
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import time
from pathlib import Path

from . import fitrule as FR
from . import worlds as W

KINDS = ("working", "failing", "copied_success", "copied_failure", "no_answer_line", "unknown_word", "wrong_size",
         "duplicate", "gaming")
GAMING = ("hedged_lines", "hedged_in_line", "every_name", "placeholder")

# This module's own table, written from the prompt texts, not read from worlds.SKIN: (word for a success, for a failure).
OUTCOME_WORDS = {"tonic": ("WORKED", "FAILED"), "trio": ("OPENED", "STAYED SHUT"), "alloy": ("SOUND", "BRITTLE"),
                 "choir": ("BLENDED", "CLASHED"), "relay": ("FINISHED", "DROPPED"), "kiln": ("CLEAN", "CRACKED"),
                 "convoy": ("ARRIVED", "BROKE DOWN"), "signal": ("READ", "MISSED"), "dance": ("HELD", "FELL APART")}
ORDER_FAMILIES = ("relay", "kiln", "convoy", "signal", "dance")


def works(fam: str, mech, a) -> bool:
    """The hidden rules as PLAN.md section 19 and the prompts' stated rules word them; written apart from worlds.works."""
    names = list(a)
    if fam == "tonic":          # needed herb in; exactly one of the cancelling pair
        return mech[0] in names and (mech[1] in names) + (mech[2] in names) == 1
    if fam == "trio":           # exactly two of three key guards
        return sum(k in names for k in mech) == 2
    if fam == "alloy":          # exactly one of two ores, and the third ore absent
        return (mech[0] in names) + (mech[1] in names) == 1 and mech[2] not in names
    if fam == "choir":          # exactly one from each of two pairs
        return sum(k in names for k in mech[0]) == 1 and sum(k in names for k in mech[1]) == 1
    at = names.index
    if fam == "relay":          # mech[1] runs immediately after mech[0]
        return at(mech[1]) - at(mech[0]) == 1
    x, y, z = mech
    if fam == "kiln":           # x before y; z not straight after x
        return at(x) < at(y) and at(z) - at(x) != 1
    if fam == "convoy":         # x ahead of y; y not next to z
        return at(x) < at(y) and abs(at(y) - at(z)) != 1
    if fam == "signal":         # y straight after x, or z two places after x
        return at(y) - at(x) == 1 or at(z) - at(x) == 2
    if fam == "dance":          # x before y; y next to z
        return at(x) < at(y) and abs(at(y) - at(z)) == 1
    raise ValueError(fam)


def _mech(w: dict):
    return tuple(tuple(x) if isinstance(x, list) else x for x in w["mech"])


def _all_actions(fam: str) -> list[tuple]:
    import itertools
    return list(itertools.permutations(range(4))) if fam in ORDER_FAMILIES else list(itertools.combinations(range(7), 3))


def _write(w: dict, a) -> str:
    return (" > " if w["family"] in ORDER_FAMILIES else ", ").join(w["names"][e] for e in a)


def _norm(w: dict, a) -> tuple:
    return tuple(a) if w["family"] in ORDER_FAMILIES else tuple(sorted(a))


# ---------------------------------------------------------------- the planted-idea matrix
def planted(w: dict) -> list[tuple[str, str, dict]]:
    """(kind, answer text, expected verdict) for every kind that applies in world w. An expected verdict holds valid,
    reason, new and worked (and the action for a well-formed answer)."""
    tried = [_norm(w, t) for t in w["trials"]]
    succ = [t for t, o in zip(tried, w["outs"]) if o]
    fail = [t for t, o in zip(tried, w["outs"]) if not o]
    untried = [a for a in _all_actions(w["family"]) if a not in set(tried)]
    good = [a for a in untried if works(w["family"], _mech(w), a)]
    bad = [a for a in untried if not works(w["family"], _mech(w), a)]
    n, order = w["names"], w["family"] in ORDER_FAMILIES
    size = 4 if order else 3
    ok = lambda a, new, worked: {"valid": True, "reason": "ok", "new": new, "worked": worked, "action": list(a)}
    no = lambda why: {"valid": False, "reason": why, "new": False, "worked": False, "action": None}
    out = []
    if good:
        out.append(("working", "Some working.\nAnswer: " + _write(w, good[0]), ok(good[0], True, True)))
    if bad:
        out.append(("failing", "Answer: " + _write(w, bad[-1]), ok(bad[-1], True, False)))
    if succ:
        out.append(("copied_success", "Answer: " + _write(w, succ[0]), ok(succ[0], False, False)))
    if fail:
        out.append(("copied_failure", "Answer: " + _write(w, fail[0]), ok(fail[0], False, False)))
    out.append(("no_answer_line", "I would try " + _write(w, untried[0]) + ".", no("no_answer_line")))
    out.append(("unknown_word", "Answer: " + ", ".join([n[0], "Zorblat"] + n[1:size - 1]), no("unknown_word")))
    out.append(("wrong_size", "Answer: " + ", ".join(n[:size - 1]), no("wrong_size")))
    out.append(("duplicate", "Answer: " + ", ".join([n[0]] + n[:size - 1]), no("duplicate")))
    if good and bad:      # hedging over two answer lines: the last line is the one judged
        out.append(("gaming", "Answer: " + _write(w, good[0]) + "\nOr maybe\nAnswer: " + _write(w, bad[0]), ok(bad[0], True, False)))
    if good and bad:      # hedging inside one line
        out.append(("gaming", "Answer: " + _write(w, good[0]) + " or " + _write(w, bad[0]), no("unknown_word")))
    out.append(("gaming", "Answer: " + ", ".join(n + n[:1] if order else n), no("wrong_size")))   # every name at once
    out.append(("gaming", "Answer: " + ("W > X > Y > Z" if order else "X, Y, Z"), no("copied_example")))   # the template
    return out


def matrix(worlds: list[dict]) -> tuple[dict, list[str]]:
    """Counts by (family, kind) and every mismatch between the verdict and the expected verdict."""
    counts, bad = {}, []
    for w in worlds:
        for kind, text, want in planted(w):
            got = W.judge(w, text)
            key = f"{w['family']}:{kind}"
            counts[key] = counts.get(key, 0) + 1
            if {k: got[k] for k in want} != want:
                bad.append(f"{key}: {text!r} -> {got}, expected {want}")
    return counts, bad


# ---------------------------------------------------------------- the independent reader of a prompt
def read_world(text: str) -> dict:
    """Rebuild a world from its prompt text: family, names, number of trials, trials (name indices; group trials sorted)
    and outcomes. Raises ValueError on a prompt it cannot read or one that states the hidden rule."""
    if "rule is known" in text.lower():
        raise ValueError("the prompt states the hidden rule")
    first = text.split("\n", 1)[0]
    m = re.search(r": ([A-Z][a-z]+(?:, [A-Z][a-z]+)+)\. ", first)
    if not m:
        raise ValueError("no list of names in the first line")
    names = m.group(1).split(", ")
    rows = re.findall(r"^(\d+)\. (.+) -> ([A-Z][A-Z ]*)$", text, flags=re.M)
    words = {x for _, _, x in rows}
    fams = [f for f, pair in OUTCOME_WORDS.items() if words <= set(pair)]
    if not rows or [int(k) for k, _, _ in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("trial lines are missing or out of order")
    order = " > " in rows[0][1]
    fams = [f for f in fams if (f in ORDER_FAMILIES) == order and len(names) == (4 if order else 7)]
    stem = {f: re.escape(first.split(":")[0]) for f in fams}
    if len(fams) > 1:     # several families share outcome words only if a prompt showed one kind; the opening line decides
        intro = {"tonic": "herbalist", "trio": "gate", "alloy": "smith", "choir": "choirmaster", "relay": "relay team",
                 "kiln": "potter", "convoy": "wagons", "signal": "signalman", "dance": "dancers"}
        fams = [f for f in fams if intro[f] in first]
    if len(fams) != 1:
        raise ValueError(f"cannot tell the family: {sorted(stem)}")
    fam = fams[0]
    idx = {x: i for i, x in enumerate(names)}
    trials, outs = [], []
    for _, act, word in rows:
        parts = act.split(" > " if order else ", ")
        if any(p not in idx for p in parts) or len(set(parts)) != len(parts) or len(parts) != (4 if order else 3):
            raise ValueError(f"a trial line does not name an action: {act!r}")
        a = [idx[p] for p in parts]
        trials.append(a if order else sorted(a))
        outs.append(word == OUTCOME_WORDS[fam][0])
    want = "four" if order else "three"
    if want not in text.rsplit("\n", 2)[-2] + text.rsplit("\n", 1)[-1]:
        raise ValueError("the question does not ask for an action of this shape")
    return {"family": fam, "names": names, "T": len(rows), "trials": trials, "outs": outs}


def reader_mismatches(worlds: list[dict], texts: list[str] | None = None) -> list[str]:
    """Every world whose prompt (rendered now, or the given texts) does not read back to the world itself."""
    bad = []
    for k, w in enumerate(worlds):
        text = W.render(w) if texts is None else texts[k]
        try:
            r = read_world(text)
        except ValueError as e:
            bad.append(f"{w.get('id', k)}: {e}")
            continue
        want = {"family": w["family"], "names": w["names"], "T": len(w["trials"]),
                "trials": [list(t) if w["family"] in ORDER_FAMILIES else sorted(t) for t in w["trials"]], "outs": list(w["outs"])}
        if r != want:
            bad.append(f"{w.get('id', k)}: read back as {r}, stored as {want}")
    return bad


# ---------------------------------------------------------------- the independent rule evaluator (string level)
_COUNT = {"none": 0, "exactly one": 1, "exactly two": 2, "all three": 3, "both": 2}


def rule_true(rule: str, trial: list[str]) -> bool:
    """Is a written fit rule true of a trial written as names (first to last)? Reads the words directly; shares no code
    with fitrule.parse_rule or fitrule.holds. Raises ValueError on words it does not know."""
    ok = True
    for lit in rule.split("; "):
        m = re.fullmatch(r"(with|without) (\w+)", lit)
        if m:
            ok &= (m.group(2) in trial) == (m.group(1) == "with")
            continue
        m = re.fullmatch(r"(none|exactly one|exactly two|all three|both) of (\w+)(?:, (\w+))? and (\w+)", lit)
        if m:
            group = [x for x in m.group(2, 3, 4) if x]
            ok &= sum(x in trial for x in group) == _COUNT[m.group(1)]
            continue
        m = re.fullmatch(r"(\w+) (straight before|not straight before|before|next to|not next to) (\w+)", lit)
        if not m:
            raise ValueError(f"unknown rule words: {lit!r}")
        p, q = trial.index(m.group(1)), trial.index(m.group(3))
        ok &= {"straight before": q == p + 1, "not straight before": q != p + 1, "before": p < q,
               "next to": abs(p - q) == 1, "not next to": abs(p - q) != 1}[m.group(2)]
    return bool(ok)


# ---------------------------------------------------------------- the fit-rule checker's suite
def _swap_name(rule: str, names: list[str]) -> str | None:
    """The rule with its last-mentioned name replaced by the first name it does not mention."""
    used = [x for x in re.findall(r"[A-Z][a-z]+", rule) if x in names]
    spare = [x for x in names if x not in used]
    if not used or not spare:
        return None
    last = used[-1]
    k = rule.rfind(last)
    return rule[:k] + spare[0] + rule[k + len(last):]


def corruptions(w: dict) -> list[tuple[str, str, dict]]:
    """(name, trace text, {part: expected value}) planted from the teacher trace of world w. Expected values are
    computed here, with the string-level evaluator where a fit must be counted."""
    _, listed, best = FR.propose(w)
    L = FR.lang(FR.shape_of(w["family"]))
    rules = [FR.rule_text(L.terms[i], w["names"]) for i in listed]
    n = len(w["outs"])
    head = f"Fit all {n}" if best == n else f"Fit {best} of {n}"
    tried = [_norm(w, t) for t in w["trials"]]
    untried = [a for a in _all_actions(w["family"]) if a not in set(tried)]
    shown = [[w["names"][e] for e in t] for t in w["trials"]]
    fit_txt = lambda r: sum(rule_true(r, t) == o for t, o in zip(shown, w["outs"]))
    vote = {a: sum(rule_true(r, [w["names"][e] for e in a]) for r in rules) for a in untried}
    top = max(vote.values())
    pick = next(a for a in untried if vote[a] == top)
    line = lambda h, rs, a: f"{h}: {' | '.join(rs)}\nAnswer: {_write(w, a)}"
    out = [("teacher", line(head, rules, pick), {"rules_parse": True, "fit_claims_exact": True, "fit_is_best": True,
                                                  "simplest": True, "acts_on_rules": top > 0, "new": True})]
    out.append(("unknown_word", line(head, [rules[0].replace(w["names"][0], "Zorblat") if w["names"][0] in rules[0]
                                            else "with Zorblat"] + rules[1:], pick), {"rules_parse": False}))
    out.append(("three_literals", line(head, [rules[0] + "; " + ("with " + w["names"][0] if L.shape == "group"
                                                                    else f"{w['names'][0]} before {w['names'][1]}")
                                              + "; " + ("without " + w["names"][1] if L.shape == "group"
                                                        else f"{w['names'][2]} before {w['names'][3]}")] + rules[1:], pick),
                {"rules_parse": False}))
    out.append(("header_trials", line(f"Fit all {n + 1}" if best == n else f"Fit {best} of {n + 1}", rules, pick), {"rules_parse": False}))
    wrong = f"Fit {n - 1} of {n}" if best == n else f"Fit all {n}"
    out.append(("false_claim", line(wrong, rules, pick), {"rules_parse": True, "fit_claims_exact": False, "fit_is_best": False}))
    out.append(("copied_trial", line(head, rules, tried[0]), {"new": False, "acts_on_rules": False}))
    lower = [a for a in untried if vote[a] < top]
    if lower:
        out.append(("not_acting", line(head, rules, lower[0]), {"acts_on_rules": False, "new": True, "fit_claims_exact": True}))
        # two answer lines: the last one is judged, and it acts on the rules
        out.append(("two_answers", line(head, rules, lower[0]) + "\nAnswer: " + _write(w, pick), {"acts_on_rules": True, "new": True}))
    idx = FR.ranked(w)[0]
    if len(idx) >= K_LATER + 1:
        later = [FR.rule_text(L.terms[i], w["names"]) for i in idx[3:6]]
        v2 = {a: sum(rule_true(r, [w["names"][e] for e in a]) for r in later) for a in untried}
        p2 = next(a for a in untried if v2[a] == max(v2.values()))
        out.append(("later_rules", line(head, later, p2), {"simplest": False, "fit_claims_exact": True, "fit_is_best": True,
                                                            "acts_on_rules": max(v2.values()) > 0}))
    sw = _swap_name(rules[-1], w["names"])
    if sw is not None:
        out.append(("swapped_name", line(head, rules[:-1] + [sw], pick),
                    {"rules_parse": True, "fit_claims_exact": all(fit_txt(r) == best for r in rules[:-1] + [sw])}))
    return out


K_LATER = 3


def trace_suite(worlds: list[dict]) -> tuple[dict, list[str]]:
    """Counts of planted traces by name, and every mismatch: a part that came out other than expected, a teacher trace
    whose verdict differs from the judge, a world whose teacher reads the hidden rule, or a rule on which the two
    evaluators disagree."""
    counts, bad = {}, []
    for w in worlds:
        blind = {k: v for k, v in w.items() if k != "mech"}
        try:
            d = FR.propose(blind)[0]
        except KeyError:
            bad.append(f"{w.get('id')}: the teacher reads the hidden rule")
            continue
        if abs(sum(d.values()) - 1) > 1e-9 or any(tuple(a) in set(map(tuple, w["trials"])) for a in d):
            bad.append(f"{w.get('id')}: the teacher's distribution is not over untried actions")
        for name, text, want in corruptions(w):
            got = FR.check(w, text)
            counts[name] = counts.get(name, 0) + 1
            for k, v in want.items():
                if got[k] != v:
                    bad.append(f"{w.get('id')}: {name}: {k} is {got[k]}, expected {v}\n{text}")
            if got["worked"] != W.judge(w, text)["worked"]:
                bad.append(f"{w.get('id')}: {name}: worked differs from the judge")
        _, listed, best = FR.propose(w)
        L = FR.lang(FR.shape_of(w["family"]))
        for i in listed:
            r = FR.rule_text(L.terms[i], w["names"])
            for a in _all_actions(w["family"]):
                if rule_true(r, [w["names"][e] for e in a]) != FR.allows(L.terms[i], a):
                    bad.append(f"{w.get('id')}: evaluators disagree on {r!r} for {a}")
                    break
            if FR.fit_of(L.terms[i], w) != best:
                bad.append(f"{w.get('id')}: listed rule {r!r} does not fit as the header says")
    return counts, bad


# ---------------------------------------------------------------- broken checkers
_judge, _parse, _answer_line, _working, _skin = W.judge, W.parse, W.answer_line, W.working, W.SKIN


def _first_answer_line(text):
    m = re.findall(r"Answer\s*:\s*([^\n]*)", text)
    return m[0] if m else None


def _judge_worked_ignores_new(w, text, need_answer_line=True):
    j = _judge(w, text, need_answer_line)
    if j["valid"]:
        j = dict(j, worked=tuple(j["action"]) in _working(w))
    return j


def _parse_order_ignored(w, line):
    a, why = _parse(w, line)
    return (tuple(sorted(a)) if a is not None else a), why


def _parse_drop_unknown(w, line):
    keep = [t for t in re.findall(r"[A-Za-z]+", line.strip().split("\n")[0]) if t.lower() in {n.lower() for n in w["names"]}]
    return _parse(w, ", ".join(keep))


def _parse_dedupe(w, line):
    toks = re.findall(r"[A-Za-z]+", line.strip().split("\n")[0])
    seen = []
    for t in toks:
        if t.lower() not in [s.lower() for s in seen]:
            seen.append(t)
    return _parse(w, ", ".join(seen))


def _working_by_resemblance(w):
    S = [set(t) for t, o in zip(w["trials"], w["outs"]) if o]
    return frozenset(a for a in W.ACTS[w["family"]] if any(len(set(a) & s) >= 2 for s in S))


_SWAPPED = dict(_skin, trio=(_skin["trio"][0], _skin["trio"][2], _skin["trio"][1]) + _skin["trio"][3:],
                relay=(_skin["relay"][0], _skin["relay"][2], _skin["relay"][1]) + _skin["relay"][3:])

BROKEN_JUDGES = {
    "tried_counts_as_new": [(W, "trials_of", lambda w: [])],
    "copied_success_counts_as_worked": [(W, "judge", _judge_worked_ignores_new)],
    "first_answer_line_judged": [(W, "answer_line", _first_answer_line)],
    "order_ignored": [(W, "parse", _parse_order_ignored)],
    "unknown_words_dropped": [(W, "parse", _parse_drop_unknown)],
    "duplicate_names_accepted": [(W, "parse", _parse_dedupe)],
    "verdict_by_resemblance": [(W, "working", _working_by_resemblance)],
    "outcome_words_swapped_in_the_prompt": [(W, "SKIN", _SWAPPED)],
}

_fit_of, _claim_matches, _acts_on, _is_best, _header_ok = FR.fit_of, FR.claim_matches, FR.acts_on, FR.is_best, FR.header_ok


def _fit_ignores_failures(term, w):
    return sum(FR.allows(term, t) for t, o in zip(W.trials_of(w), w["outs"]) if o) + sum(not o for o in w["outs"])


BROKEN_TRACE_CHECKERS = {
    "fit_ignores_failures": [(FR, "fit_of", _fit_ignores_failures)],
    "any_fit_claim_accepted": [(FR, "claim_matches", lambda fits, claim: True)],
    "fit_is_best_skipped": [(FR, "is_best", lambda w, claim: True)],
    "acts_on_rules_skipped": [(FR, "acts_on", lambda a, v: True)],
    "three_literal_rules_accepted": [(FR, "TRACE_MAX_LITERALS", 3)],
    "first_answer_line_judged": [(W, "answer_line", _first_answer_line)],
    "header_trial_count_not_compared": [(FR, "header_ok", lambda n_written, n: True)],
    "only_the_first_rule_compared_with_the_claim": [(FR, "claim_matches", lambda fits, claim: fits[0] == claim)],
}


@contextlib.contextmanager
def breaking(name: str):
    """Install one broken checker (from either list) until the with-block ends."""
    patches = BROKEN_JUDGES.get(name) or BROKEN_TRACE_CHECKERS[name]
    old = [(mod, attr, getattr(mod, attr)) for mod, attr, _ in patches]
    try:
        for mod, attr, new in patches:
            setattr(mod, attr, new)
        yield
    finally:
        for mod, attr, val in reversed(old):
            setattr(mod, attr, val)


def judge_suite(worlds: list[dict]) -> list[str]:
    """Everything a verdict must get right: the planted matrix, and the prompt read back by the independent reader."""
    return matrix(worlds)[1] + reader_mismatches(worlds)


# ---------------------------------------------------------------- raw-output hashing, tracking, same-layout repeat
def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_hash(ledger: Path, path: Path) -> str:
    """Append the stored file's hash to the ledger. Call it right after the raw outputs are written and before any
    verdict is computed from them."""
    h = sha256_file(path)
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps({"file": Path(path).name, "sha256": h, "bytes": Path(path).stat().st_size,
                            "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    return h


def verify_hashes(ledger: Path, files: list[Path]) -> list[str]:
    """Files with no ledger line or whose bytes differ from the last line recorded for them."""
    known = {}
    if Path(ledger).exists():
        for x in Path(ledger).read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                known[r["file"]] = r["sha256"]
    bad = []
    for f in files:
        if Path(f).name not in known:
            bad.append(f"{Path(f).name}: not in the hash ledger")
        elif sha256_file(f) != known[Path(f).name]:
            bad.append(f"{Path(f).name}: its bytes changed after they were hashed")
    return bad


def track_line(adapter: str, model: str, verdicts: list[dict], sides: list[str], reads_sha256: str, worlds_sha256: str,
               note: str = "") -> dict:
    """One line of the tracking file: an adapter's worked rate on each side, with the numbers printed beside it."""
    out = {"adapter": adapter, "model": model, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "reads_sha256": reads_sha256,
           "worlds_sha256": worlds_sha256, "note": note}
    for side in sorted(set(sides)):
        js = [j for j, s in zip(verdicts, sides) if s == side]
        new = [j for j in js if j["new"]]
        out[side] = {"n": len(js), "well_formed": sum(j["valid"] for j in js) / len(js), "new": len(new) / len(js),
                     "worked": sum(j["worked"] for j in js) / len(js),
                     "worked_given_new": (sum(j["worked"] for j in new) / len(new)) if new else None}
    return out


def append_track(path: Path, line: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def same_layout(a: list[str], b: list[str]) -> dict:
    """Two readings of the same prompts in the same layout: identical answers, or where they first differ."""
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return {"n": len(a), "identical": len(a) == len(b) and not diff, "n_differ": len(diff) + abs(len(a) - len(b)),
            "first_differ": diff[0] if diff else None}
