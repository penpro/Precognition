"""Builds the fixed 120-task set: 100 templated (GenEval / T2I-CompBench style categories)
plus 20 hand-written complex scenes. Deterministic: same seed, same file."""
from __future__ import annotations

import json
import random

from . import config
from .schemas import Requirement, Task

OBJECTS = ["dog", "cat", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "bird",
           "car", "bus", "bicycle", "motorcycle", "boat", "airplane", "train", "truck",
           "chair", "couch", "bed", "bench", "clock", "vase", "umbrella", "backpack", "suitcase",
           "apple", "banana", "orange", "pizza", "cake", "cup", "bottle", "book", "laptop",
           "teddy bear", "kite", "skateboard", "fire hydrant"]
PLURAL = {"sheep": "sheep", "bus": "buses", "bench": "benches", "couch": "couches"}
COLORS = ["red", "blue", "green", "yellow", "orange", "purple", "pink", "black", "white", "brown"]
RELS = ["left of", "right of", "above", "below"]
NUM = {2: "two", 3: "three", 4: "four"}


def _pl(o: str) -> str:
    return PLURAL.get(o, o + "s")


def _an(w: str) -> str:
    return ("an " if w[0] in "aeiou" else "a ") + w


def _presence(i, o):
    return Requirement(id=f"r{i}", kind="presence", obj=o, text=f"There is {_an(o)}.")


def _color(i, o, c):
    return Requirement(id=f"r{i}", kind="color", obj=o, color=c, text=f"The {o} is {c}.")


def _templated(rng: random.Random) -> list[tuple[str, str, list[Requirement]]]:
    out = []
    for o in rng.sample(OBJECTS, 10):
        out.append(("single", f"a photo of {_an(o)}", [_presence(0, o)]))
    for _ in range(20):
        a, b = rng.sample(OBJECTS, 2)
        out.append(("two_objects", f"a photo of {_an(a)} and {_an(b)}", [_presence(0, a), _presence(1, b)]))
    for _ in range(20):
        o, n = rng.choice(OBJECTS), rng.choice([2, 3, 4])
        out.append(("counting", f"a photo of {NUM[n]} {_pl(o)}", [Requirement(
            id="r0", kind="count", obj=o, n=n, text=f"There are exactly {n} {_pl(o)}.")]))
    for _ in range(10):
        o, c = rng.choice(OBJECTS), rng.choice(COLORS)
        out.append(("color", f"a photo of {_an(c)} {o}", [_presence(0, o), _color(1, o, c)]))
    for _ in range(20):
        a, b = rng.sample(OBJECTS, 2)
        c1, c2 = rng.sample(COLORS, 2)
        out.append(("binding", f"a photo of {_an(c1)} {a} and {_an(c2)} {b}",
                    [_presence(0, a), _presence(1, b), _color(2, a, c1), _color(3, b, c2)]))
    for _ in range(20):
        a, b = rng.sample(OBJECTS, 2)
        rel = rng.choice(RELS)
        out.append(("spatial", f"a photo of {_an(a)} {rel} {_an(b)}", [
            _presence(0, a), _presence(1, b),
            Requirement(id="r2", kind="spatial", obj=a, rel=rel, obj2=b, text=f"The {a} is {rel} the {b}.")]))
    return out


def _p(o):
    return ("presence", o)


def _q(text, question):
    return ("vqa", text, question)


# (prompt, [requirements]) — hand-written scenes mixing presence, colour, count and yes/no checks.
COMPLEX = [
    ("a realistic futuristic city with rooftop vegetation and visible solar panels",
     [_p("solar panel"), _p("building"),
      _q("Plants or trees grow on building rooftops.", "Are there plants or trees growing on building rooftops?"),
      _q("The image looks like a photograph.", "Does this image look like a real photograph rather than an illustration or painting?")]),
    ("a watercolor painting of a red bicycle leaning against a stone wall",
     [_p("bicycle"), ("color", "bicycle", "red"),
      _q("The image is a watercolor painting.", "Is this image a watercolor painting?"),
      _q("There is a stone wall.", "Is there a stone wall in the image?")]),
    ("a black cat sitting on a white couch next to a green plant",
     [_p("cat"), _p("couch"), _p("potted plant"), ("color", "cat", "black"), ("color", "couch", "white")]),
    ("an empty street at night in the rain, with no people",
     [_q("It is night.", "Is it night time in this image?"),
      _q("The street is wet or it is raining.", "Is the street wet or is it raining?"),
      _q("There are no people.", "Is the image free of any people?")]),
    ("a wooden table with three apples and one banana",
     [("count", "apple", 3), ("count", "banana", 1), _p("table")]),
    ("a blue car parked in front of a yellow house",
     [_p("car"), _p("house"), ("color", "car", "blue"), ("color", "house", "yellow")]),
    ("a pencil sketch of an elephant standing in a river",
     [_p("elephant"), _q("The image is a pencil sketch.", "Is this image a pencil sketch or pencil drawing?"),
      _q("The elephant stands in water.", "Is the elephant standing in water?")]),
    ("a dog wearing a red hat riding a skateboard",
     [_p("dog"), _p("skateboard"), _p("hat"), ("color", "hat", "red"),
      _q("The dog is on the skateboard.", "Is the dog on top of the skateboard?")]),
    ("two horses in a snowy field at sunset",
     [("count", "horse", 2), _q("The ground is covered in snow.", "Is the ground covered in snow?"),
      _q("It is sunset.", "Does the lighting look like sunset or sunrise?")]),
    ("a kitchen counter with a white cup, a green bottle and an orange",
     [_p("cup"), _p("bottle"), _p("orange"), ("color", "cup", "white"), ("color", "bottle", "green")]),
    ("an aerial photo of a modern city block with green roofs and no cars",
     [_p("building"), _q("The view is from above.", "Is this image taken from an aerial or top-down viewpoint?"),
      _q("Roofs are covered with vegetation.", "Are there roofs covered with plants or grass?"),
      _q("There are no cars.", "Is the image free of any cars?")]),
    ("a pink umbrella on a sandy beach with a boat in the background",
     [_p("umbrella"), _p("boat"), ("color", "umbrella", "pink"),
      _q("The scene is a sandy beach.", "Is this a sandy beach?")]),
    ("a brown teddy bear sitting on a blue chair in a child's bedroom",
     [_p("teddy bear"), _p("chair"), ("color", "teddy bear", "brown"), ("color", "chair", "blue")]),
    ("a train crossing a stone bridge over a river in autumn",
     [_p("train"), _p("bridge"), _q("There is a river.", "Is there a river in the image?"),
      _q("Foliage shows autumn colours.", "Do the trees show autumn colours such as orange, red or yellow?")]),
    ("an oil painting of four birds on a wire",
     [("count", "bird", 4), _q("The image is an oil painting.", "Does this image look like an oil painting?")]),
    ("a laptop, a book and a cup on a desk by a window",
     [_p("laptop"), _p("book"), _p("cup"), _q("There is a window.", "Is there a window in the image?")]),
    ("a purple bus and a yellow truck on a highway",
     [_p("bus"), _p("truck"), ("color", "bus", "purple"), ("color", "truck", "yellow")]),
    ("a close-up photo of a clock on a brick wall showing no numbers",
     [_p("clock"), _q("The wall is brick.", "Is the wall made of brick?"),
      _q("The clock face has no numerals.", "Is the clock face free of any numbers or numerals?")]),
    ("a giraffe and a zebra drinking at a waterhole, black and white photograph",
     [_p("giraffe"), _p("zebra"),
      _q("The image is black and white.", "Is this image black and white (monochrome)?")]),
    ("a cozy cabin interior with a fireplace, a couch and a sleeping dog, no television",
     [_p("couch"), _p("dog"), _q("There is a lit fireplace.", "Is there a fireplace with a fire?"),
      _q("There is no television.", "Is the image free of any television or screen?")]),
]


def _complex() -> list[tuple[str, str, list[Requirement]]]:
    out = []
    for prompt, specs in COMPLEX:
        reqs = []
        for i, s in enumerate(specs):
            if s[0] == "presence":
                reqs.append(_presence(i, s[1]))
            elif s[0] == "color":
                reqs.append(_color(i, s[1], s[2]))
            elif s[0] == "count":
                reqs.append(Requirement(id=f"r{i}", kind="count", obj=s[1], n=s[2],
                                        text=f"There {'is' if s[2] == 1 else 'are'} exactly {s[2]} {s[1] if s[2] == 1 else _pl(s[1])}."))
            else:
                reqs.append(Requirement(id=f"r{i}", kind="vqa", text=s[1], question=s[2]))
        out.append(("complex", prompt, reqs))
    return out


def build(seed: int = 20261110) -> list[Task]:
    rng = random.Random(seed)
    items = _templated(rng) + _complex()
    tasks, per_cat = [], {}
    for cat, prompt, reqs in items:
        k = per_cat.get(cat, 0)
        per_cat[cat] = k + 1
        tasks.append(Task(id=f"{cat}-{k:02d}", category=cat, split="dev" if k % 2 == 0 else "test",
                          prompt=prompt, requirements=reqs))
    return tasks


def write(path=None) -> int:
    path = path or config.TASKS
    path.parent.mkdir(parents=True, exist_ok=True)
    tasks = build()
    path.write_text("\n".join(t.model_dump_json(exclude_none=True) for t in tasks) + "\n", encoding="utf-8")
    return len(tasks)


def load(path=None) -> list[Task]:
    path = path or config.TASKS
    return [Task(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_all() -> list[Task]:
    """Every task file in tasks/ (the frozen base set plus extension sets). For lookups by id only;
    `run` always names one file, so extension sets never leak into the base experiment."""
    out = []
    for p in sorted(config.TASKS.parent.glob("*.jsonl")):
        out += load(p)
    return out


SPATIAL_EXT = config.TASKS.parent / "spatial_ext.jsonl"


def build_spatial_ext(n: int = 60, seed: int = 20261112) -> list[Task]:
    """Extension set for the spatial lead (early findings, 2026-11-12): n new object pairs,
    15 per relation, none repeating an (a, rel, b) triple from the base set."""
    rng = random.Random(seed)
    taken = {(r.obj, r.rel, r.obj2) for t in build() for r in t.requirements if r.kind == "spatial"}
    out = []
    for k in range(n):
        rel = RELS[k % len(RELS)]
        while True:
            a, b = rng.sample(OBJECTS, 2)
            if (a, rel, b) not in taken:
                taken.add((a, rel, b))
                break
        out.append(Task(id=f"spatial_ext-{k:02d}", category="spatial", split="dev" if (k // 4) % 2 == 0 else "test",  # blocks of four keep every relation in both splits
                        prompt=f"a photo of {_an(a)} {rel} {_an(b)}",
                        requirements=[_presence(0, a), _presence(1, b),
                                      Requirement(id="r2", kind="spatial", obj=a, rel=rel, obj2=b,
                                                  text=f"The {a} is {rel} the {b}.")]))
    return out


SET2 = config.TASKS.parent / "set2.jsonl"


def build_set2(seed: int = 20261113) -> list[Task]:
    """Fresh prompts for the prospective test of selectors frozen on the base set. Same templates and
    category mix as the base set's templated part, a different random draw, and no prompt in common."""
    seen = {t.prompt for t in build()} | {t.prompt for t in build_spatial_ext()}
    rng = random.Random(seed)
    out, per_cat = [], {}
    for cat, prompt, reqs in _templated(rng) + _templated(rng):
        k = per_cat.get(cat, 0)
        quota = {"single": 10, "two_objects": 20, "counting": 20, "color": 10, "binding": 20, "spatial": 20}[cat]
        if prompt in seen or k >= quota:
            continue
        seen.add(prompt)
        per_cat[cat] = k + 1
        out.append(Task(id=f"s2-{cat}-{k:02d}", category=cat, split="test", prompt=prompt, requirements=reqs))
    return out


def write_set2() -> int:
    ts = build_set2()
    SET2.write_text("\n".join(t.model_dump_json(exclude_none=True) for t in ts) + "\n", encoding="utf-8")
    return len(ts)


def write_spatial_ext() -> int:
    ts = build_spatial_ext()
    SPATIAL_EXT.write_text("\n".join(t.model_dump_json(exclude_none=True) for t in ts) + "\n", encoding="utf-8")
    return len(ts)
