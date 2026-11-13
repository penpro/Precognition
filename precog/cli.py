"""python -m precog <command>. Generation and evaluation are separate commands on purpose:
the generator and the judge models are never in VRAM at the same time."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import config
from .schemas import CaptureSpec, GenRequest
from .store import Store


def _seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def cmd_lint(a):
    from .adapters import get_adapter
    from .lint import lint_prompt
    print(json.dumps(lint_prompt(get_adapter(a.model), a.prompt), indent=1))


def cmd_gen(a):
    from .adapters import get_adapter
    store, ad = Store(config.DATA), get_adapter(a.model)
    ad.load()
    req = GenRequest(model=ad.name, prompt=a.prompt, seed=a.seed, steps=a.steps, guidance=a.guidance)
    r = ad.generate(req, store, CaptureSpec() if a.capture else None)
    store.add_generation(r, arm="adhoc")
    print(json.dumps({"image": str(store.image_path(r.image_sha)), "seconds": round(r.seconds, 2),
                      "peak_vram_mb": r.peak_vram_mb, "capture": r.capture_sha, "warnings": r.warnings}, indent=1))


def cmd_selfcheck(a):
    """Gate 0 reproducibility: same request twice, and capture on vs off, must be pixel-identical."""
    from .adapters import get_adapter
    store, ad = Store(config.DATA), get_adapter(a.model)
    ad.load()
    req = GenRequest(model=ad.name, prompt="a photo of a red bicycle and a blue car", seed=1234, steps=a.steps)
    r1 = ad.generate(req, store)
    r2 = ad.generate(req, store)
    r3 = ad.generate(req, store, CaptureSpec())
    r4 = ad.generate(GenRequest(**{**req.model_dump(), "seed": 1235}), store)
    checks = {
        "repeat_identical": r1.image_sha == r2.image_sha,
        "capture_does_not_change_image": r1.image_sha == r3.image_sha,
        "different_seed_differs": r1.image_sha != r4.image_sha,
    }
    print(json.dumps({"checks": checks, "plain_s": round(r2.seconds, 2), "capture_s": round(r3.seconds, 2),
                      "peak_vram_mb": r2.peak_vram_mb, "image": str(store.image_path(r1.image_sha)),
                      "capture": str(store.arrays_path(r3.capture_sha)) if r3.capture_sha else None}, indent=1))
    sys.exit(0 if all(checks.values()) else 1)


def cmd_tasks(a):
    from . import tasks
    if a.set2:
        print(f"wrote {tasks.write_set2()} tasks to {tasks.SET2}")
    elif a.spatial_ext:
        print(f"wrote {tasks.write_spatial_ext()} tasks to {tasks.SPATIAL_EXT}")
    else:
        print(f"wrote {tasks.write()} tasks to {config.TASKS}")


def cmd_run(a):
    from . import tasks
    from .adapters import get_adapter
    store, ad = Store(config.DATA), get_adapter(a.model)
    todo = [t for t in tasks.load(Path(a.tasks) if a.tasks else None) if a.split in ("all", t.split)]
    if a.category:
        todo = [t for t in todo if t.category == a.category]
    if a.limit:
        todo = todo[:a.limit]
    seeds = _seeds(a.seeds)
    override = {}
    if a.prompts:
        override = {json.loads(l)["task_id"]: json.loads(l)["prompt"]
                    for l in Path(a.prompts).read_text(encoding="utf-8").splitlines() if l.strip()}
        todo = [t for t in todo if t.id in override]
    ad.load()
    cap = (CaptureSpec(steps=_seeds(a.capture_steps)) if a.capture_steps else CaptureSpec()) if a.capture else None
    done = skipped = 0
    t0 = time.time()
    for t in todo:
        for s in seeds:
            req = GenRequest(model=ad.name, prompt=override.get(t.id, t.prompt), seed=s, steps=a.steps, guidance=a.guidance)
            if store.has_generation(req.key(), t.id, a.arm):
                skipped += 1
                continue
            store.add_generation(ad.generate(req, store, cap), task_id=t.id, arm=a.arm)
            done += 1
            if done % 10 == 0:
                print(f"{done} generated, {skipped} skipped, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {done} generated, {skipped} already present, {time.time() - t0:.0f}s")


REWRITE_INSTRUCTION = (
    "You improve prompts for the Stable Diffusion XL image generator. Rewrite the prompt below so the "
    "generated image is as likely as possible to show exactly what it asks for: every object, the right "
    "number of each, the right colour on the right object, and the stated positions. Keep it under 60 words. "
    "Do not add new objects. Reply with the rewritten prompt only.\n\nPrompt: {prompt}")


def cmd_rewrite(a):
    """Arm B: one-shot LLM rewrite with no feedback and no access to the checklist."""
    from . import tasks
    from .evaluate import VLM
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    llm = VLM()
    lines = []
    for t in tasks.load():
        p = llm.chat(REWRITE_INSTRUCTION.format(prompt=t.prompt)).strip().strip('"')
        p = " ".join(p.split())
        lines.append(json.dumps({"task_id": t.id, "prompt": p, "source": t.prompt, "llm": llm.id}, ensure_ascii=False))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} rewrites to {out}")


X1_QUOTA = {"binding": 6, "spatial": 5, "counting": 4, "color": 3, "two_objects": 2}


def cmd_x1(a):
    """Combined test X1: mean-ablate each text-encoder component, generate, store under arm X1:<component>."""
    from . import ablate, tasks
    from .adapters import get_adapter
    store, ad = Store(config.DATA), get_adapter("sdxl")
    ad.load()
    all_tasks = tasks.load()
    chosen, used = [], {}
    for t in all_tasks:
        if t.split == "dev" and used.get(t.category, 0) < X1_QUOTA.get(t.category, 0):
            chosen.append(t)
            used[t.category] = used.get(t.category, 0) + 1
    ad.ablation_means = ablate.compute_means(ad.pipe, [t.prompt for t in all_tasks])
    specs = [None] + ablate.components(ad.pipe)
    if a.limit:
        specs = specs[:a.limit]
    seeds, cap, done, t0 = _seeds(a.seeds), CaptureSpec(), 0, time.time()
    for spec in specs:
        arm = ablate.arm_name(spec)
        for t in chosen:
            for s in seeds:
                req = GenRequest(model=ad.name, prompt=t.prompt, seed=s, intervention=spec)
                if store.has_generation(req.key(), t.id, arm):
                    continue
                store.add_generation(ad.generate(req, store, cap), task_id=t.id, arm=arm)
                done += 1
        print(f"{arm}: {done} generated so far, {time.time() - t0:.0f}s", flush=True)
    print(f"x1 done: {done} generated over {len(specs)} conditions x {len(chosen)} tasks x {len(seeds)} seeds")


def cmd_previews(a):
    """Decode the predicted clean latents captured at early steps into preview images (tier-4 baseline:
    'just look at the early preview'). Loads only the VAE."""
    import numpy as np
    import torch
    from diffusers import AutoencoderKL
    from PIL import Image
    store = Store(config.DATA)
    store.db.execute("CREATE TABLE IF NOT EXISTS previews(gen_id INTEGER, step INTEGER, image_sha TEXT, PRIMARY KEY(gen_id, step))")
    arms = a.arms.split(",")
    have = {(r["gen_id"], r["step"]) for r in store.q("SELECT gen_id, step FROM previews")}
    gens = store.q("SELECT id, capture_sha FROM generations WHERE capture_sha IS NOT NULL AND arm IN (%s)" % ",".join("?" * len(arms)), tuple(arms))
    want = [int(s) for s in a.steps.split(",")]
    vae = AutoencoderKL.from_single_file(str(config.SDXL_CKPT), torch_dtype=torch.float32).to("cuda").eval()
    n = 0
    for g in gens:
        todo = [s for s in want if (g["id"], s) not in have]
        if not todo:
            continue
        with np.load(store.arrays_path(g["capture_sha"])) as z:
            if "x0" not in z.files:
                continue
            steps, x0 = z["steps"].tolist(), z["x0"]
        for s in todo:
            if s not in steps:
                continue
            lat = torch.from_numpy(x0[steps.index(s)].astype(np.float32))[None].to("cuda") / vae.config.scaling_factor
            with torch.no_grad():
                img = vae.decode(lat).sample[0]
            arr = ((img.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            store.db.execute("INSERT OR REPLACE INTO previews VALUES(?,?,?)", (g["id"], s, store.put_image(Image.fromarray(arr))))
            n += 1
        if n and n % 200 < len(todo):
            store.db.commit()
            print(f"{n} previews generated", flush=True)
    store.db.commit()
    print(f"done: {n} previews generated")


def cmd_timing(a):
    """Measured phase costs on this machine (review 2026-11-12: the report's costs were estimates).
    Times a full generation, a generation stopped after step index k (with and without attention
    capture), and one preview decode. Medians over --reps runs after a warm-up."""
    import statistics
    import torch
    from .adapters import get_adapter
    from .capture import AttnCapture
    ad = get_adapter("sdxl")
    ad.load()
    pipe = ad.pipe
    prompt = "a photo of a red bicycle and a blue car"

    def run(stop_at=None, capture=False, seed=0):
        pe, npe, ppe, nppe = pipe.encode_prompt(prompt=prompt, device="cuda", do_classifier_free_guidance=True)
        g = torch.Generator("cpu").manual_seed(seed)
        lat = torch.randn((1, 4, 128, 128), generator=g, dtype=torch.float32).to("cuda", dtype=pipe.unet.dtype)
        cap = AttnCapture(pipe.unet, CaptureSpec(steps=list(range(0, (stop_at or 0) + 1)) if stop_at is not None else [0, 3, 6])) if capture else None
        if cap:
            cap.wrap_scheduler(pipe.scheduler)

        def cb(p, i, t, kw):
            if cap:
                cap.on_step_end(p, i, t, kw)
            if stop_at is not None and i >= stop_at:
                p._interrupt = True
            return kw

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            out = pipe(prompt_embeds=pe, negative_prompt_embeds=npe, pooled_prompt_embeds=ppe,
                       negative_pooled_prompt_embeds=nppe, latents=lat, num_inference_steps=30, guidance_scale=5.0,
                       callback_on_step_end=cb, output_type="latent" if stop_at is not None else "pil")
        finally:
            if cap:
                cap.detach()
        torch.cuda.synchronize()
        return time.perf_counter() - t0, out

    def decode(lat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        vae = pipe.vae
        vae.to(torch.float32)
        with torch.no_grad():
            img = vae.decode(lat.float() / vae.config.scaling_factor).sample
        _ = img.clamp(-1, 1).cpu()
        vae.to(torch.float16)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    med = lambda f: round(statistics.median(f() for _ in range(a.reps)), 3)
    run()
    res = {"gpu": torch.cuda.get_device_name(0), "reps": a.reps, "full_s": med(lambda: run()[0]),
           "full_capture_s": med(lambda: run(capture=True)[0]), "partial_s": {}, "partial_capture_s": {}}
    lat = None
    for k in _seeds(a.steps):
        res["partial_s"][str(k)] = med(lambda: run(stop_at=k)[0])
        res["partial_capture_s"][str(k)] = med(lambda: run(stop_at=k, capture=True)[0])
        lat = run(stop_at=k)[1].images
    res["decode_s"] = med(lambda: decode(lat))
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


def cmd_freeze(a):
    from . import prospective
    print(json.dumps(prospective.freeze(Store(config.DATA), Path(a.out)), indent=1))


def cmd_prospective(a):
    from . import prospective
    costs = json.loads(Path(a.costs).read_text(encoding="utf-8")) if a.costs else None
    if costs and a.judge_s:
        costs["judge_s"] = a.judge_s
    res = prospective.evaluate(Store(config.DATA), Path(a.frozen), a.prefix, a.arm, _seeds(a.seeds), costs)
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


def cmd_analyze(a):
    from . import analysis
    store = Store(config.DATA)
    if a.what == "x1":
        res = analysis.x1(store)
    elif a.what == "spatial":
        res = analysis.spatial_by_step(store, tuple(a.arms.split(",")), _seeds(a.seeds))
    else:
        res = analysis.stage2(store, tuple(a.arms.split(",")))
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(text if len(text) < 20000 else text[:20000] + "\n... (truncated; full output in --out file)")


def cmd_eval(a):
    from PIL import Image
    from . import tasks
    from .evaluate import MockEvaluator, RealEvaluator
    store = Store(config.DATA)
    if a.evaluator == "mock" and store.q("SELECT 1 FROM generations WHERE model_hash != 'mock-0' LIMIT 1"):
        sys.exit("refusing to write mock verdicts into a database that holds real generations (set PRECOG_DATA to a scratch folder)")
    ev = MockEvaluator() if a.evaluator == "mock" else RealEvaluator(use_vlm=not a.no_vlm)
    tmap = {t.id: t for t in tasks.load_all()}
    rows = store.q("SELECT DISTINCT image_sha, task_id FROM generations WHERE task_id IS NOT NULL")
    try:  # early-preview images are scored against the same checklist as their final image
        rows += store.q("SELECT DISTINCT p.image_sha, g.task_id FROM previews p JOIN generations g ON g.id=p.gen_id"
                        " WHERE g.task_id IS NOT NULL")
    except Exception:
        pass
    have = {(r["image_sha"], r["task_id"]) for r in
            store.q("SELECT DISTINCT image_sha, task_id FROM evaluations WHERE evaluator=?", (ev.name,))}
    n, t_eval = 0, time.time()
    for r in rows:
        if (r["image_sha"], r["task_id"]) in have or r["task_id"] not in tmap:
            continue
        img = Image.open(store.image_path(r["image_sha"])).convert("RGB")
        store.add_verdicts(r["image_sha"], r["task_id"], ev.name, ev.evaluate(img, r["image_sha"], tmap[r["task_id"]]))
        n += 1
        if n % 25 == 0:
            print(f"{n} images evaluated", flush=True)
    print(f"evaluated {n} images with {ev.name} in {time.time() - t_eval:.0f}s")


def cmd_report(a):
    from .report import gallery
    out = Path(a.out).resolve()
    print(f"{gallery(Store(config.DATA), out, a.arm)} generations -> {out}")


def cmd_label_sheet(a):
    from .report import label_sheet
    out = Path(a.out).resolve()
    print(f"{label_sheet(Store(config.DATA), out, a.n, a.seed, a.arm)} images -> {out}")


def cmd_import_labels(a):
    from .report import import_labels
    print(f"imported {import_labels(Store(config.DATA), Path(a.file))} labels")


def cmd_agreement(a):
    from .report import agreement
    print(json.dumps(agreement(Store(config.DATA)), indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(prog="precog")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, **kw):
        sp = sub.add_parser(name, **kw)
        sp.set_defaults(fn=fn)
        return sp

    s = add("lint", cmd_lint); s.add_argument("prompt"); s.add_argument("--model", default="sdxl")
    s = add("gen", cmd_gen); s.add_argument("--model", default="sdxl"); s.add_argument("--prompt", required=True)
    s.add_argument("--seed", type=int, default=0); s.add_argument("--steps", type=int, default=30)
    s.add_argument("--guidance", type=float, default=5.0); s.add_argument("--capture", action="store_true")
    s = add("selfcheck", cmd_selfcheck); s.add_argument("--model", default="sdxl"); s.add_argument("--steps", type=int, default=30)
    s = add("tasks", cmd_tasks); s.add_argument("--spatial-ext", action="store_true"); s.add_argument("--set2", action="store_true")
    s = add("timing", cmd_timing); s.add_argument("--steps", default="3,6"); s.add_argument("--reps", type=int, default=5); s.add_argument("--out")
    s = add("freeze", cmd_freeze); s.add_argument("--out", required=True)
    s = add("prospective", cmd_prospective); s.add_argument("--frozen", required=True); s.add_argument("--prefix", required=True)
    s.add_argument("--arm", default="A"); s.add_argument("--seeds", default="0-7"); s.add_argument("--costs"); s.add_argument("--judge-s", type=float)
    s.add_argument("--out")
    s = add("run", cmd_run); s.add_argument("--model", default="sdxl"); s.add_argument("--arm", default="A")
    s.add_argument("--split", default="all", choices=["dev", "test", "all"]); s.add_argument("--seeds", default="0-3")
    s.add_argument("--category"); s.add_argument("--limit", type=int); s.add_argument("--steps", type=int, default=30)
    s.add_argument("--guidance", type=float, default=5.0); s.add_argument("--capture", action="store_true")
    s.add_argument("--prompts", help="jsonl of {task_id, prompt} overriding the task prompt")
    s.add_argument("--tasks", help="task file to run (default: the frozen base set)")
    s.add_argument("--capture-steps", help="e.g. 0-3,6 (default 0,3,6)")
    s = add("rewrite", cmd_rewrite); s.add_argument("--out", required=True)
    s = add("x1", cmd_x1); s.add_argument("--seeds", default="0-1"); s.add_argument("--limit", type=int)
    s = add("previews", cmd_previews); s.add_argument("--arms", default="A,B"); s.add_argument("--steps", default="3,6")
    s = add("analyze", cmd_analyze); s.add_argument("what", choices=["stage2", "x1", "spatial"]); s.add_argument("--arms", default="A,B")
    s.add_argument("--seeds", default="0-7")
    s.add_argument("--out")
    s = add("eval", cmd_eval); s.add_argument("--evaluator", default="real", choices=["real", "mock"])
    s.add_argument("--no-vlm", action="store_true")
    s = add("report", cmd_report); s.add_argument("--out", default="report.html"); s.add_argument("--arm")
    s = add("label-sheet", cmd_label_sheet); s.add_argument("--out", default="label.html")
    s.add_argument("--n", type=int, default=200); s.add_argument("--seed", type=int, default=0); s.add_argument("--arm")
    s = add("import-labels", cmd_import_labels); s.add_argument("file")
    add("agreement", cmd_agreement)
    a = p.parse_args(argv)
    a.fn(a)
