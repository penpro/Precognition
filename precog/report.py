"""Static HTML outputs: a results gallery, and a labelling sheet for the Gate 0 human check."""
from __future__ import annotations

import html
import json
import os
import random
from pathlib import Path

from .store import Store
from .tasks import load

CSS = """
body{font:14px/1.4 system-ui,sans-serif;margin:16px;background:#14161a;color:#e6e6e6}
h1{font-size:18px} .task{border-top:1px solid #333;padding:12px 0}
.prompt{font-weight:600} .row{display:flex;flex-wrap:wrap;gap:10px;margin-top:8px}
.card{width:260px;background:#1d2026;border-radius:6px;padding:6px}
.card img{width:100%;border-radius:4px;display:block}
.ok{color:#6fcf7f}.bad{color:#ff7b72}.meta{color:#999;font-size:12px}
ul{margin:4px 0;padding-left:16px} table{border-collapse:collapse} td,th{padding:3px 10px;text-align:left}
button{font:inherit;padding:6px 14px;margin:8px 8px 8px 0}
label{margin-right:10px;cursor:pointer}
"""


def _rel(p: Path, out: Path) -> str:
    return os.path.relpath(p, out.parent).replace("\\", "/")


def gallery(store: Store, out: Path, arm: str | None = None, evaluator: str | None = None) -> int:
    tasks = {t.id: t for t in load()}
    gens = store.q("SELECT * FROM generations WHERE task_id IS NOT NULL AND (? IS NULL OR arm=?) ORDER BY task_id, id",
                   (arm, arm))
    if evaluator is None:
        row = store.q("SELECT evaluator FROM evaluations WHERE evaluator != 'mock' ORDER BY id DESC LIMIT 1")
        evaluator = row[0]["evaluator"] if row else None
    verdicts = {}
    for e in store.q("SELECT * FROM evaluations WHERE evaluator IS ?", (evaluator,)):
        verdicts[(e["image_sha"], e["task_id"], e["req_id"])] = e
    by_cat: dict[str, list[float]] = {}
    parts, cur = [], None
    for g in gens:
        t = tasks.get(g["task_id"])
        if t is None:
            continue
        if cur != t.id:
            if cur is not None:
                parts.append("</div></div>")
            cur = t.id
            parts.append(f'<div class="task"><div class="prompt">{html.escape(t.id)} — {html.escape(t.prompt)}</div><div class="row">')
        req = json.loads(g["request"])
        items, npass, n = [], 0, 0
        for r in t.requirements:
            e = verdicts.get((g["image_sha"], t.id, r.id))
            if e is None:
                items.append(f'<li class="meta">? {html.escape(r.text)}</li>')
                continue
            n += 1
            npass += e["passed"]
            cls = "ok" if e["passed"] else "bad"
            sc = "" if e["score"] is None else f' <span class="meta">({e["score"]:.2f})</span>'
            items.append(f'<li class="{cls}">{"✓" if e["passed"] else "✗"} {html.escape(r.text)}{sc}</li>')
        if n:
            by_cat.setdefault(t.category, []).append(npass / n)
        parts.append(f'<div class="card"><img loading="lazy" src="{_rel(store.image_path(g["image_sha"]), out)}">'
                     f'<div class="meta">seed {req["seed"]} · {g["arm"]} · {g["seconds"]:.1f}s</div><ul>{"".join(items)}</ul></div>')
    if cur is not None:
        parts.append("</div></div>")
    rows = "".join(f"<tr><td>{c}</td><td>{len(v)}</td><td>{sum(v) / len(v):.3f}</td></tr>" for c, v in sorted(by_cat.items()))
    allv = [x for v in by_cat.values() for x in v]
    summary = (f"<table><tr><th>category</th><th>images</th><th>mean fraction of requirements met</th></tr>{rows}"
               f"<tr><th>all</th><th>{len(allv)}</th><th>{sum(allv) / len(allv):.3f}</th></tr></table>") if allv else ""
    out.write_text(f"<!doctype html><meta charset=utf-8><title>precog report</title><style>{CSS}</style>"
                   f"<h1>precog report — arm {arm or 'all'} — evaluator {html.escape(str(evaluator))}</h1>{summary}{''.join(parts)}",
                   encoding="utf-8")
    return len(gens)


LABEL_JS = """
const KEY='precog-labels-'+SHEET;
let L=JSON.parse(localStorage.getItem(KEY)||'{}');
function upd(){localStorage.setItem(KEY,JSON.stringify(L));
 document.getElementById('prog').textContent=Object.keys(L).length+' / '+TOTAL+' requirements labelled';}
document.querySelectorAll('input[type=radio]').forEach(el=>{
 if(L[el.name]===el.value)el.checked=true;
 el.addEventListener('change',()=>{L[el.name]=el.value;upd();});});
function dl(){const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify({sheet:SHEET,labels:L},null,1)],{type:'application/json'}));
 a.download='labels-'+SHEET+'.json';a.click();}
upd();
"""


def label_sheet(store: Store, out: Path, n: int = 200, seed: int = 0, arm: str | None = None) -> int:
    """Samples n generated images, stratified by category, with NO evaluator output shown."""
    tasks = {t.id: t for t in load()}
    gens = store.q("SELECT DISTINCT image_sha, task_id FROM generations WHERE task_id IS NOT NULL AND (? IS NULL OR arm=?)",
                   (arm, arm))
    rng = random.Random(seed)
    by_cat: dict[str, list] = {}
    for g in gens:
        if g["task_id"] in tasks:
            by_cat.setdefault(tasks[g["task_id"]].category, []).append(g)
    picked = []
    cats = sorted(by_cat)
    for c in cats:
        rng.shuffle(by_cat[c])
    while len(picked) < n and any(by_cat[c] for c in cats):
        for c in cats:
            if by_cat[c] and len(picked) < n:
                picked.append(by_cat[c].pop())
    rng.shuffle(picked)
    parts, total = [], 0
    for g in picked:
        t = tasks[g["task_id"]]
        rows = []
        for r in t.requirements:
            name = f'{g["image_sha"]}|{t.id}|{r.id}'
            total += 1
            rows.append(f'<li>{html.escape(r.text)}<br><label><input type=radio name="{name}" value="1"> true</label>'
                        f'<label><input type=radio name="{name}" value="0"> false</label></li>')
        parts.append(f'<div class="task"><div class="row"><div class="card" style="width:420px">'
                     f'<img loading="lazy" src="{_rel(store.image_path(g["image_sha"]), out)}"></div>'
                     f'<div><div class="meta">prompt: {html.escape(t.prompt)}</div><ul>{"".join(rows)}</ul></div></div></div>')
    sheet = f"s{seed}n{len(picked)}"
    out.write_text(f"<!doctype html><meta charset=utf-8><title>precog labelling</title><style>{CSS}</style>"
                   f"<h1>Label each statement against the image. Judge the image, not the prompt.</h1>"
                   f'<div style="position:sticky;top:0;background:#14161a;padding:4px 0"><button onclick="dl()">Download labels JSON</button>'
                   f'<span id="prog"></span></div>{"".join(parts)}'
                   f"<script>const SHEET={json.dumps(sheet)},TOTAL={total};{LABEL_JS}</script>", encoding="utf-8")
    return len(picked)


def import_labels(store: Store, path: Path, labeler: str = "wes") -> int:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for k, v in data["labels"].items():
        sha, task_id, req_id = k.split("|")
        rows.append((sha, task_id, req_id, int(v), labeler))
    store.db.executemany("INSERT OR REPLACE INTO labels(image_sha,task_id,req_id,passed,labeler,created)"
                         " VALUES(?,?,?,?,?,strftime('%s','now'))", rows)
    store.db.commit()
    return len(rows)


def agreement(store: Store, evaluator: str | None = None) -> dict:
    """Evaluator vs human, per requirement kind. This is the Gate 0 number."""
    tasks = {t.id: t for t in load()}
    if evaluator is None:
        row = store.q("SELECT evaluator FROM evaluations WHERE evaluator != 'mock' ORDER BY id DESC LIMIT 1")
        evaluator = row[0]["evaluator"] if row else None
    ev = {(e["image_sha"], e["task_id"], e["req_id"]): e["passed"]
          for e in store.q("SELECT * FROM evaluations WHERE evaluator IS ?", (evaluator,))}
    stats: dict[str, dict] = {}
    for l in store.q("SELECT * FROM labels"):
        k = (l["image_sha"], l["task_id"], l["req_id"])
        if k not in ev or l["task_id"] not in tasks:
            continue
        kind = next(r.kind for r in tasks[l["task_id"]].requirements if r.id == l["req_id"])
        s = stats.setdefault(kind, {"n": 0, "agree": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0})
        h, m = l["passed"], ev[k]
        s["n"] += 1
        s["agree"] += h == m
        s["tp" if h and m else "fp" if m else "fn" if h else "tn"] += 1
    for s in stats.values():
        s["agreement"] = round(s["agree"] / s["n"], 3)
    return {"evaluator": evaluator, "by_kind": stats}
