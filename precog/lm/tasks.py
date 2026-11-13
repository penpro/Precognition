"""Verifiable task families for the two-model improvement loop.

Every problem has a ground-truth answer computed by code, so (a) evaluation needs no judge model and
(b) a teacher's worked solution can be verified before a student is trained on it. No generated code
is ever executed. 10 families x 3 difficulty levels = 30 cells.
"""
from __future__ import annotations

import random
import re
import string

LEVELS = (1, 2, 3)


def _digits(rng, d):
    return rng.randint(10 ** (d - 1), 10 ** d - 1)


def _add(rng, lv):
    d = {1: 2, 2: 4, 3: 6}[lv]
    a, b = _digits(rng, d), _digits(rng, d)
    return f"What is {a} + {b}?", str(a + b), "int"


def _sub(rng, lv):
    d = {1: 2, 2: 4, 3: 6}[lv]
    a, b = sorted((_digits(rng, d), _digits(rng, d)), reverse=True)
    return f"What is {a} - {b}?", str(a - b), "int"


def _mul(rng, lv):
    da, db = {1: (1, 2), 2: (2, 2), 3: (2, 3)}[lv]
    a, b = _digits(rng, da), _digits(rng, db)
    return f"What is {a} * {b}?", str(a * b), "int"


def _mod(rng, lv):
    a = _digits(rng, {1: 2, 2: 3, 3: 4}[lv])
    m = rng.randint(*{1: (3, 9), 2: (11, 19), 3: (21, 97)}[lv])
    return f"What is the remainder when {a} is divided by {m}?", str(a % m), "int"


def _sort(rng, lv):
    n = {1: 4, 2: 6, 3: 9}[lv]
    xs = [rng.randint(-99 if lv == 3 else 0, 99 if lv < 3 else 999) for _ in range(n)]
    return (f"Sort these numbers from smallest to largest: {', '.join(map(str, xs))}. "
            "Give the sorted list separated by commas."), ", ".join(map(str, sorted(xs))), "list"


def _count(rng, lv):
    n = {1: 6, 2: 10, 3: 15}[lv]
    alpha = "abcde" if lv < 3 else "abcdefg"
    s = "".join(rng.choice(alpha) for _ in range(n))
    ch = rng.choice(alpha)
    return f"How many times does the letter '{ch}' appear in the string '{s}'?", str(s.count(ch)), "int"


def _reverse(rng, lv):
    n = {1: 4, 2: 7, 3: 10}[lv]
    s = "".join(rng.choice(string.ascii_lowercase) for _ in range(n))
    return f"Write the string '{s}' backwards.", s[::-1], "str"


def _linear(rng, lv):
    x = rng.randint(-9, 9) if lv == 1 else rng.randint(-30, 30) if lv == 2 else rng.randint(-99, 99)
    a = rng.randint(2, 9) if lv < 3 else rng.randint(11, 29)
    b = rng.randint(-20, 20) if lv < 3 else rng.randint(-200, 200)
    return f"Solve for x: {a}x {'+' if b >= 0 else '-'} {abs(b)} = {a * x + b}. Give x as an integer.", str(x), "int"


def _binary(rng, lv):
    n = rng.randint(*{1: (16, 255), 2: (256, 4095), 3: (4096, 65535)}[lv])
    return f"Write the decimal number {n} in binary.", bin(n)[2:], "bin"


def _word(rng, lv):
    a, b, c = rng.randint(5, 40), rng.randint(2, 9), rng.randint(2, 12)
    if lv == 1:
        return f"A shelf holds {a} books. {b} boxes with {c} books each are added. How many books are there now?", str(a + b * c), "int"
    d = rng.randint(1, min(a, 20))
    if lv == 2:
        return (f"A shop has {a} pens. It receives {b} packs of {c} pens and then sells {d} pens. "
                "How many pens does it have now?"), str(a + b * c - d), "int"
    e = rng.randint(2, 5)
    total = (a + b * c - d) * e
    return (f"A farm has {a} hens. It buys {b} crates of {c} hens and sells {d} hens. Each remaining hen lays {e} eggs. "
            "How many eggs are laid in total?"), str(total), "int"


FAMILIES = {"add": _add, "sub": _sub, "mul": _mul, "mod": _mod, "sort": _sort, "count": _count,
            "reverse": _reverse, "linear": _linear, "binary": _binary, "word": _word}
SPLIT_SEEDS = {"dev": 101, "test": 202, "final": 303}  # "final" is never touched until the end of the study


def _make(seed: int, n_per_cell: int, exclude: set[str], prefix: str) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for fam, fn in FAMILIES.items():
        for lv in LEVELS:
            k, tries = 0, 0
            while k < n_per_cell and tries < n_per_cell * 50:
                tries += 1
                q, a, t = fn(rng, lv)
                if q in exclude:
                    continue
                exclude.add(q)
                out.append({"id": f"{prefix}-{fam}-{lv}-{k:04d}", "family": fam, "level": lv, "q": q, "a": a, "atype": t})
                k += 1
    return out


def eval_sets(n_per_cell: int = 20) -> dict[str, list[dict]]:
    seen: set[str] = set()
    return {s: _make(seed, n_per_cell, seen, s) for s, seed in SPLIT_SEEDS.items()}


def pool(pool_seed: int, n_per_cell: int) -> list[dict]:
    """Training-problem pool. Never shares a question with any evaluation split or another pool."""
    seen = {it["q"] for items in eval_sets().values() for it in items}
    for s in range(1, pool_seed):
        seen |= {it["q"] for it in _make(10_000 + s, n_per_cell, set(seen), f"pool{s}")}
    return _make(10_000 + pool_seed, n_per_cell, seen, f"pool{pool_seed}")


# ---------------------------------------------------------------- answer checking
_ANS = re.compile(r"answer\s*[:=]\s*(.+)", re.IGNORECASE)


def extract(text: str) -> str | None:
    """The stated answer: the text after the last 'Answer:', else the last non-empty line. The fallback
    keeps the score about capability, not about remembering to write the marker (seen in smoke test:
    a bare '73' for 55 + 18 was being marked wrong)."""
    m = _ANS.findall(text or "")
    if m:
        return m[-1].strip().strip("*`'\" .")
    lines = [l for l in (text or "").splitlines() if l.strip()]
    return lines[-1].strip().strip("*`'\" .") if lines else None


def correct(item: dict, text: str) -> bool:
    got = extract(text)
    if got is None:
        return False
    t, want = item["atype"], item["a"]
    try:
        if t == "int":
            nums = re.findall(r"-?\d+", got.replace(",", "").replace(" ", ""))
            return bool(nums) and int(nums[-1]) == int(want)
        if t == "list":
            return [int(x) for x in re.findall(r"-?\d+", got)] == [int(x) for x in want.split(",")]
        if t == "bin":
            b = re.findall(r"[01]+", got.replace("0b", "").replace(" ", ""))
            return bool(b) and b[-1].lstrip("0") == want.lstrip("0")
        return re.sub(r"[^a-z]", "", got.lower()) == want
    except ValueError:
        return False


def canonical(item: dict, text: str):
    """The model's answer in a normal form, for comparing two models' answers item by item
    (the behavioural fingerprint). None if no answer of the right type can be read."""
    got = extract(text)
    if got is None:
        return None
    t = item["atype"]
    if t == "int":
        nums = re.findall(r"-?\d+", got.replace(",", "").replace(" ", ""))
        return int(nums[-1]) if nums else None
    if t == "list":
        return tuple(int(x) for x in re.findall(r"-?\d+", got)) or None
    if t == "bin":
        b = re.findall(r"[01]+", got.replace("0b", "").replace(" ", ""))
        return b[-1].lstrip("0") if b else None
    return re.sub(r"[^a-z]", "", got.lower()) or None
