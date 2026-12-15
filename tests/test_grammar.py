"""The grammar lever (precog/lm/grammar.py, model.LM._ask) on CPU: the held answer line's automaton against inspire.parse, its
distances, the token Table and Mask with both real tokenizers, the whole two-pass generate() with a tiny random model leaned
toward each case, and the lever's wiring in the search. The tokenizer tests need the two tokenizers in the local Hugging Face
cache and are skipped without them."""
import hashlib
import json
import math
import os
import random
import sys
import types
from collections import deque
from pathlib import Path

import pytest

from precog import config
from precog.lm import grammar as G
from precog.lm import inspire as I
from precog.lm import worker
from precog.lm import worlds as W

SPEC = I.grammar_spec(4)
GR = G.Grammar(SPEC)
FEATS = SPEC["features"]
DRAW = {"temperature": 0.7, "top_p": 1.0, "top_k": 0, "seed": 5}


def _accepts(g, text):
    """Is `text` (what follows 'Answer:') one whole held answer line?"""
    s = g.run(g.start, text)
    return s is not None and g.accepting(s)


def _read(output):
    return I.parse(W.answer_line(output))


def _write(terms, rng, plain=False):
    """[(feature index, weight)] -> one line the grammar should accept; unless plain, with its optional parts drawn at random:
    leading whitespace or a newline, decoration, weight 1 left out, spaces around signs and '*' and inside features, and a
    tail of spaces, decoration, a full stop, a copied score label and a newline."""
    pick = (lambda *xs: xs[0]) if plain else (lambda *xs: rng.choice(xs))

    def feature(f):
        out = ""
        for k, ch in enumerate(f):
            if not plain and ch in ",)" and rng.random() < 0.2:
                out += " "
            out += ch
            if not plain and ch in "(," and rng.random() < 0.2:
                out += " "
        return out
    out = pick("", " ", "\n", " \n ") + pick("", "**", "`", "$")
    for j, (i, w) in enumerate(terms):
        sign = "-" if w < 0 else ("+" if j else "")
        out += (pick("", " ") + sign + pick("", " ")) if (sign or j) else ""
        weight = "" if abs(w) == 1 and pick(False, True) else str(abs(w))
        if weight:
            out += weight + pick("", " ") + "*" + pick("", " ")
        out += feature(FEATS[i])
    return out + pick("", " ", "**", "`.", ". (won 51.2% of games)", " (won 8% of games)**", "\n", "\n\n", " \n\n\n")


# ---------------------------------------------------------------- the automaton against the parser
def test_the_spec_is_the_language_of_the_parser():
    assert FEATS == [I.term_text(i) for i in range(len(I.TERMS))] and SPEC["max_weight"] == I.MAX_WEIGHT == 9
    assert SPEC["trigger"] == "Answer:" and SPEC["answer_tokens"] == I.ANSWER_TOKENS == 96 and SPEC["max_terms"] == 4
    assert W.answer_line("x Answer: 1*sum(item,s)") == "1*sum(item,s)"


def test_every_one_term_answer_is_accepted_and_read_as_written():
    for i in range(len(FEATS)):
        for w in [x for x in range(-9, 10) if x]:
            for text in (("-" if w < 0 else "") + f"{abs(w)}*{FEATS[i]}", " " + ("-" if w < 0 else "") + f"{abs(w)} * {FEATS[i]}"):
                assert _accepts(GR, text), text
                assert _read("working.\nAnswer:" + text) == ({i: w}, "ok"), text
        assert _accepts(GR, FEATS[i]) and _read("Answer: " + FEATS[i]) == ({i: 1}, "ok")       # weight 1 left out


def test_random_answers_in_every_optional_form_are_accepted_and_read_exactly_as_written():
    rng = random.Random(0)
    for _ in range(20000):
        terms = [(i, rng.choice([x for x in range(-9, 10) if x])) for i in rng.sample(range(len(FEATS)), rng.randint(1, 4))]
        text = _write(terms, rng)
        assert _accepts(GR, text), repr(text)
        assert _read("Some working.\nAnswer:" + text) == (dict(terms), "ok"), repr(text)


@pytest.mark.parametrize("text", [
    "2*sum(item,s) + 3*sum(item,s)",                          # a feature twice: the parser would merge them, maybe past 9
    "sum(item,s) - sum(item,s)",
    "1*sum(item,s)+1*sum(item,f)+1*sum(pair,s)+1*sum(pair,f)+1*sum(prec,s)",   # five terms
    "0*sum(item,s)", "10*sum(item,s)", "2*sum(item,sum(pair,s))", "2.5*sum(item,s)", "2*SUM(item,s)", "2  *sum(item,s)",
    "2*  sum(item,s)", "2*sum(item,  s)", "2*sum( item,s)x", "2*su m(item,s)", "- -2*sum(item,s)",
    "2*sum(item,s) -- 1*min(pair,f)", "2*near_success(item,s)", "2*sum(item)", "2*sum(items,s)", "2*sum(item,s)\nmore",
    "2*sum(item,s)\n\nmore", "2*sum(item,s)\n \n", "2*sum(item,s) + ", "2*sum(item,s) +", "2*foo(item,s)", "", " ", "\n", "-", "2", "2*", "**",
    "2*sum(item,s)*3", "2*sum(item,s) 1*min(pair,f)", "0", "guess", "2*sum(item,s) because it rewards", "2*sum(item,s);",
    "2*sum(item,s) (won 5% of games) (won 5% of games)", "2*sum(item,s) (won % of games)x", "2*sum(item,s) (lost 5% of games)",
    "2*sum(item,s). + 1*min(pair,f)", "Answer: 2*sum(item,s)", "2*sum(item,s) Answer:"])
def test_what_is_not_one_answer_line_is_refused(text):
    assert not _accepts(GR, text)


def test_a_finished_line_may_end_on_more_newlines_which_the_parser_never_reads():
    """Qwen ends its answer lines with ')\\n\\n' as one token; refusing it pushed the model toward a further term (review
    2026-12-05). answer_line stops at the first newline, so what follows changes nothing."""
    for text in ("2*sum(item,s)\n\n", "2*sum(item,s)\n\n\n\n", " 2*sum(item,s) (won 5% of games)\n\n", "2*sum(item,s).\n\n"):
        assert _accepts(GR, text), repr(text)
        assert _read("Working.\nAnswer:" + text + "This strategy rewards sums.") == ({I.INDEX[("sum", "item", "s")]: 2}, "ok")
    nl = GR.run(GR.start, "2*sum(item,s)\n")
    assert GR.step(nl, "\n") == nl and GR.chars(nl) == {"\n"} and GR.dist(nl) == 1 and not GR.deciding(nl)


def test_the_terms_lever_caps_the_answer():
    rng = random.Random(1)
    for k in (1, 2, 3, 4):
        g = G.Grammar(I.grammar_spec(k))
        for n in (1, 2, 3, 4, 5):
            text = _write([(i, 3) for i in rng.sample(range(len(FEATS)), n)], rng)
            assert _accepts(g, text) == (n <= k)


def _walk(g, rng, stop=0.3):
    """A random walk over the automaton's own allowed characters; returns the text and every state it passed."""
    s, text, seen = g.start, "", [g.start]
    while True:
        if g.accepting(s) and (rng.random() < stop or not g.chars(s)):
            return text, seen
        ch = rng.choice(sorted(g.chars(s)))
        s = g.step(s, ch)
        text += ch
        seen.append(s)


PROBE = set("abcdefghijklmnopqrstuvwxyzABZ_0123456789*+-(),.%$`: \n\t")


def test_allowed_characters_and_steps_agree_and_every_walk_is_read_as_the_features_it_wrote():
    rng = random.Random(2)
    for _ in range(3000):
        text, seen = _walk(GR, rng)
        st, why = _read("Answer:" + text)
        used = [s[2] for s in seen if len(s) == 3 and s[0] not in ("tail", "tail2", "nl")][-1]
        assert why == "ok" and set(st) == set(used) and all(1 <= abs(w) <= 9 for w in st.values()), repr(text)
        for s in seen[:: max(1, len(seen) // 5)]:
            ok = {c for c in PROBE if GR.step(s, c) is not None}
            assert ok == set(GR.chars(s)) & PROBE and set(GR.chars(s)) <= PROBE


def _bfs(g, s):
    """The fewest characters from s to a finished line, by search over the automaton itself."""
    seen, q = {s}, deque([(s, 0)])
    while q:
        x, d = q.popleft()
        if g.accepting(x):
            return d
        for c in g.chars(x):
            y = g.step(x, c)
            if y not in seen:
                seen.add(y)
                q.append((y, d + 1))
    return None


KINDS = {"lead", "lead2", "sign", "sign_sp", "w", "w_sp", "star", "star_sp", "f:", "f:~", "end", "end_sp", "tail", "tail2", "nl",
         "label", "label_d", "label_b"}


@pytest.mark.parametrize("terms", [1, 2, 4])
def test_the_distance_is_exact_on_every_kind_of_state(terms):
    g = G.Grammar(I.grammar_spec(terms))
    rng = random.Random(3)
    by = {}
    for _ in range(1500):
        for s in _walk(g, rng, stop=0.15)[1]:
            kind = ("f:~" if s[0].endswith("~") else "f:") if s[0].startswith("f:") else s[0]
            by.setdefault(kind, set()).add(s)
    assert set(by) == KINDS | ({"op", "op_sp"} if terms > 1 else set())
    for kind, states in by.items():
        for s in sorted(states, key=repr)[:150]:
            assert g.dist(s) == _bfs(g, s) + 1, s                       # + 1: the end token
    assert g.dist(G.DONE) == 0 and g.dist(g.start) == min(map(len, FEATS)) + 1 == 12


def test_a_bad_spec_is_refused():
    for bad in (dict(SPEC, max_terms=0), dict(SPEC, max_weight=0), dict(SPEC, trigger="Answer"), dict(SPEC, trigger="Final:"),
                dict(SPEC, features=FEATS + FEATS[:1]), dict(SPEC, features=["sum(item,s"] + FEATS[1:]),
                dict(SPEC, features=["sum(it)em)"] + FEATS[1:]), dict(SPEC, features=["sum(item, s)"] + FEATS[1:])):
        with pytest.raises(ValueError):
            G.Grammar(bad)


# ---------------------------------------------------------------- asking: what is appended, and what the parser then reads
ENDINGS = ["", "Some working", "Answer", "Final answer", "Answer:", "Answer :", "Answer: ", "Answer:\n", "Answer : \n\n", "Answer\n:",
           "Answer: ", "Final Answer:", "**Answer:**", "Answer:**", "ANSWER:", "answer:", "Answer: 2*sum(", "Answer: 2*foo(item,s)",
           "Answer: 3*sum(item,s)", "Answer: 3*sum(item,s)\n", "Answer:\nAnswer:", "Answer:\nAnswer:\nAnswer:", "Answer:\n\nAnswer :",
           "x\nAnswer :\t", "Answer: (won 5% of games)", "Answer: Answer:", "AnswerAnswer:", "Answer:Answer"]


@pytest.mark.parametrize("own", ENDINGS)
def test_after_any_own_ending_the_parser_reads_exactly_the_held_line(own):
    rng = random.Random(len(own))
    for _ in range(200):
        terms = [(i, rng.choice([x for x in range(-9, 10) if x])) for i in rng.sample(range(len(FEATS)), rng.randint(1, 4))]
        line = _write(terms, rng)
        out = (own + G.ask_text(SPEC, own) + line).strip()
        assert _read(out) == (dict(terms), "ok") and G.verdict(out, SPEC) == "ok", repr(out)


def test_a_trigger_already_at_the_end_is_continued_not_repeated():
    for own in ("Answer:", "So. Answer :", "Answer:\n", "Answer\n:  ", "Answer: ", "Answer:\nAnswer:\nAnswer:"):
        assert G.ask_text(SPEC, own) == "", own
    for own in ("", "Answer", "Answer: x", "Answer:**", "answer:", "Answer: 2*sum(item,s)",
                "Answer:\nAnswer:"):                # its last trigger is already the first one's answer: not a trigger
        assert G.ask_text(SPEC, own) == "\nAnswer:", own


# ---------------------------------------------------------------- the token Table and Mask, with the real tokenizers
IDS = {"qwen": ("Qwen/Qwen2.5-1.5B-Instruct", 151936), "smol": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 49152)}


@pytest.fixture(scope="module", params=sorted(IDS))
def tok_table(request):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tr = pytest.importorskip("transformers")
    mid, width = IDS[request.param]
    try:
        tok = tr.AutoTokenizer.from_pretrained(mid)
        eos = tr.GenerationConfig.from_pretrained(mid).eos_token_id
    except OSError:
        pytest.skip(f"{mid} is not in the local cache")
    import torch
    eos = eos if isinstance(eos, list) else [eos]
    table = G.Table(G.Grammar(SPEC), tok, eos)
    table.width, table.device = width, torch.device("cpu")              # the model's width; a Mask would set it on its first call
    return request.param, tok, table, width, eos


def test_token_texts_join_to_the_decoded_answer(tok_table):
    _, tok, table, _, _ = tok_table
    rng = random.Random(4)
    for _ in range(300):
        terms = [(i, rng.choice([x for x in range(-9, 10) if x])) for i in rng.sample(range(len(FEATS)), rng.randint(1, 4))]
        text = "Some working first.\nAnswer:" + _write(terms, rng)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        assert "".join(table.texts[i] for i in ids) == tok.decode(ids) == text
    pool = [i for i, t in enumerate(table.texts) if t and set(t) <= set("abcdefghijklmnopqrstuvwxyz_0123456789*+-(), .%`$\n")]
    for _ in range(300):
        ids = rng.sample(pool, 6)
        assert "".join(table.texts[i] for i in ids) == tok.decode(ids)


STATES = [GR.start, GR.run(GR.start, "\n"), GR.run(GR.start, "**"), GR.run(GR.start, "-"), GR.run(GR.start, "- "),
          GR.run(GR.start, "2"), GR.run(GR.start, "2 "), GR.run(GR.start, "2*"), GR.run(GR.start, "2* "), GR.run(GR.start, "2*near_s"),
          GR.run(GR.start, "sum( "), GR.run(GR.start, "2*sum(item,s)"), GR.run(GR.start, "2*sum(item,s) "),
          GR.run(GR.start, "2*sum(item,s) +"), GR.run(GR.start, "2*sum(item,s) + "), GR.run(GR.start, "2*sum(item,s)+3*sum(item,"),
          GR.run(GR.start, "2*sum(item,s)."), GR.run(GR.start, "2*sum(item,s) (wo"), GR.run(GR.start, "2*sum(item,s) (won 5"),
          GR.run(GR.start, "2*sum(item,s) (won 5% of"), GR.run(GR.start, "2*sum(item,s) (won 5% of games)"),
          GR.run(GR.start, "2*sum(item,s)\n"), GR.run(GR.start, "1*sum(item,s)+2*sum(pair,s)+3*sum(prec,s)+4*min(item,s)"),
          GR.run(GR.start, "2*sum(item,s"), GR.run(GR.start, "2*sum(item,s)\n\n")]


def test_the_table_allows_exactly_the_tokens_the_automaton_allows_with_their_distances(tok_table):
    name, tok, table, width, eos = tok_table
    assert table.eos == sorted(set(eos)) and None not in STATES
    special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
    for s in STATES:
        first = GR.chars(s)
        want = {}
        for i, t in enumerate(table.texts):
            if t and t[0] in first and i not in special and i < width:
                ns = GR.run(s, t)
                if ns is not None and GR.dist(ns) < G.FAR:
                    want[i] = GR.dist(ns)
        if GR.accepting(s):
            want.update({e: 0 for e in eos})
        ids, ds, top = table.options(s)
        got = dict(zip(ids.tolist(), ds.tolist()))
        assert got == want, s
        assert top == max(want.values()) and not (set(got) - set(eos)) & special and max(got) < width


def test_the_tokens_that_end_a_line_with_a_blank_line_are_allowed(tok_table):
    """')\\n\\n' after a feature's last character and '\\n\\n' after a finished strategy: how both models end answer lines."""
    name, tok, table, width, eos = tok_table
    ids_of = lambda text: [i for i, t in enumerate(table.texts) if t == text]
    before, after = GR.run(GR.start, "2*sum(item,s"), GR.run(GR.start, "2*sum(item,s)")
    want = {"qwen": [(before, ")\n\n"), (before, ")\n\n\n"), (after, "\n\n"), (after, " \n\n"), (after, ".\n\n")],
            "smol": [(after, "\n\n"), (after, " \n\n"), (after, "\n\n\n")]}[name]
    for s, text in want:
        got = ids_of(text)
        assert got, (name, text)                                        # the tokenizer has it as one token
        allowed = dict(zip(*(x.tolist() for x in table.options(s)[:2])))
        assert all(i in allowed and allowed[i] == 1 for i in got), (name, text)   # then only the end token is left


def _drive(table, tok, width, rows, budget, seed, bias=(), temperature=1.0):
    """transformers' sampling loop, by hand: random logits through the mask, a draw, finished rows padded. Returns the
    decoded lines, the mask and the token rows."""
    import torch
    g = torch.Generator().manual_seed(seed)
    ids = torch.full((rows, 3), 7, dtype=torch.long)
    mask = G.Mask(table, rows, budget, temperature=temperature)
    done = [False] * rows
    for _ in range(budget):
        sc = torch.randn((rows, width), generator=g) * 2
        if bias:
            sc[:, list(bias)] += 6
        sc = mask(ids, sc)
        nxt = torch.multinomial(torch.softmax(sc / temperature, -1), 1, generator=g).squeeze(1)
        for r in range(rows):
            if done[r]:
                nxt[r] = tok.pad_token_id
            elif int(nxt[r]) in table.eos:
                done[r] = True
        ids = torch.cat([ids, nxt[:, None]], 1)
        if all(done):
            break
    mask.close(ids)
    return [tok.decode(row[3:], skip_special_tokens=True) for row in ids], mask, ids


@pytest.mark.parametrize("budget,eager", [(12, False), (13, True), (20, False), (40, True), (96, False), (96, True)])
def test_random_logits_through_the_mask_always_give_a_line_the_parser_reads_within_the_budget(tok_table, budget, eager):
    name, tok, table, width, _ = tok_table
    bias = tok(" 2*sum(pair,net) - 3*min(item,bad) + 1*near_success(prec) - 4*max(item,unseen)",
               add_special_tokens=False)["input_ids"] if eager else ()
    texts, mask, ids = _drive(table, tok, width, 12, budget, seed=budget, bias=bias)
    assert mask.state == [G.DONE] * 12
    for r, (t, rec) in enumerate(zip(texts, mask.info)):
        assert _read("Working.\nAnswer:" + t)[1] == "ok" and G.verdict("Answer:" + t, SPEC) == "ok", repr(t)
        new = ids[r, 3:].tolist()
        assert rec["tokens"] == next(k for k, x in enumerate(new) if x in table.eos) < budget       # exact, the end token excluded


@pytest.mark.parametrize("budget", [12, 13, 20, 33, 64, 96])
def test_the_most_stubborn_writer_still_ends_exactly_on_the_last_token(tok_table, budget):
    """A writer that never ends while it may, and always takes the token that leaves the most to write, runs into the budget
    edge at every step; the mask must still bring it to the end token on exactly the last step."""
    import torch
    name, tok, table, width, _ = tok_table
    rows, rng = 3, random.Random(budget)
    mask = G.Mask(table, rows, budget)
    ids = torch.full((rows, 2), 7, dtype=torch.long)
    for _ in range(budget):
        sc = mask(ids, torch.zeros((rows, width)))
        nxt = []
        for r in range(rows):
            if mask.state[r] == G.DONE:
                nxt.append(tok.pad_token_id)
                continue
            opt, ds, _ = table.options(mask.state[r])
            kept = [(d, i) for i, d in zip(opt.tolist(), ds.tolist()) if torch.isfinite(sc[r, i])]
            go = [(d, i) for d, i in kept if i not in table.eos and GR.run(mask.state[r], table.texts[i])[0] != "nl"] or kept
            top = max(d for d, _ in go)
            nxt.append(rng.choice([i for d, i in go if d == top]))
        ids = torch.cat([ids, torch.tensor(nxt)[:, None]], 1)
    mask.close(ids)
    for r in range(rows):
        assert mask.info[r]["tokens"] == budget - 1 and int(ids[r, -1]) in table.eos, (budget, mask.info[r])
        assert G.verdict("Answer:" + tok.decode(ids[r, 2:], skip_special_tokens=True), SPEC) == "ok"


def test_kept_and_squeezed_are_exactly_what_the_model_lost_to_the_mask_and_to_the_budget(tok_table):
    """Recomputed outside the Mask on random logits: kept_logp sums, over the steps where the strategy could still change,
    the log of the probability (at the draw's temperature) of the tokens allowed; squeezed means the budget rule removed at
    least half of what the grammar allowed at one such step."""
    import torch
    name, tok, table, width, _ = tok_table
    deciding = {"lead", "lead2", "sign", "sign_sp", "op", "op_sp", "w", "w_sp", "star", "star_sp", "end", "end_sp"}
    for budget, temp, seed in ((14, 0.7, 1), (30, 1.0, 2), (96, 0.7, 3), (96, 1.3, 4)):
        rows = 10
        g = torch.Generator().manual_seed(seed)
        mask = G.Mask(table, rows, budget, temperature=temp)
        ids = torch.full((rows, 2), 7, dtype=torch.long)
        kept, squeezed = [0.0] * rows, [False] * rows
        for step in range(budget):
            sc = torch.randn((rows, width), generator=g) * 3
            out = mask(ids, sc.clone())
            states = list(mask.state)                                    # each row's state once the mask has read its last token
            nxt = []
            for r, s in enumerate(states):
                if s == G.DONE:
                    nxt.append(tok.pad_token_id)
                    continue
                opt, ds, _ = table.options(s)
                x = sc[r].double() / temp
                if s[0] in deciding or s[0].startswith("f:"):
                    allow = opt[ds <= budget - step - 1]
                    lse = torch.logsumexp(x, 0)
                    kept[r] += float(torch.logsumexp(x[allow], 0) - lse)
                    squeezed[r] |= float(torch.logsumexp(x[allow], 0) - torch.logsumexp(x[opt], 0)) < -math.log(2)
                nxt.append(int(torch.multinomial(torch.softmax(out[r] / temp, -1), 1, generator=g)))
            ids = torch.cat([ids, torch.tensor(nxt)[:, None]], 1)
            if all(s == G.DONE for s in mask.state) and step:
                break
        mask.close(ids)
        for r in range(rows):
            assert mask.info[r]["kept_logp"] == pytest.approx(kept[r], abs=1e-3) and mask.info[r]["squeezed"] == squeezed[r]
    # a line the logits spell outright keeps everything; a budget too short for the feature the model wants squeezes it
    for text, budget, keep, squeeze in ((" 2*sum(pair,net) - 3*min(item,bad)", 96, True, False), (" 2*near_success(item)", 12, False, True)):
        script = tok(text, add_special_tokens=False)["input_ids"] + [table.eos[0]]
        mask = G.Mask(table, 1, budget)
        ids = torch.full((1, 2), 7, dtype=torch.long)
        for k in range(budget):                                          # the script, then whatever the mask leaves first
            sc = torch.zeros((1, width))
            if k < len(script):
                sc[0, script[k]] = 50.0
            nxt = mask(ids, sc).argmax(-1)
            ids = torch.cat([ids, nxt[:, None]], 1)
            if int(nxt) in table.eos:
                break
        mask.close(ids)
        assert (mask.info[0]["kept_logp"] > -1e-6) == keep and mask.info[0]["squeezed"] == squeeze, (text, mask.info[0])


def test_the_mask_refuses_budgets_it_cannot_hold(tok_table):
    name, tok, table, width, _ = tok_table
    for bad in (GR.dist(GR.start) - 1, G.FAR, G.FAR + 5000):
        with pytest.raises(ValueError):
            G.Mask(table, 1, bad)


# ---------------------------------------------------------------- the whole lever through transformers' generate()
@pytest.fixture(scope="module")
def tiny_lm():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tr = pytest.importorskip("transformers")
    import torch
    from precog.lm import model as M
    mid, width = IDS["qwen"]
    try:
        tok = tr.AutoTokenizer.from_pretrained(mid)
        gen = tr.GenerationConfig.from_pretrained(mid)                  # shipped settings, Qwen's repetition penalty 1.1 included
    except OSError:
        pytest.skip(f"{mid} is not in the local cache")
    tok.padding_side = "left"
    torch.manual_seed(0)
    cfg = tr.Qwen2Config(vocab_size=width, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=True)
    lm = M.LM.__new__(M.LM)
    lm.tag, lm.tok, lm.model = "qwen", tok, tr.Qwen2ForCausalLM(cfg).eval()
    lm.model.generation_config = gen
    return lm, M


QS = ["Short question?", "A somewhat longer question that pads the others on the left " * 3, "Mid-length question here.",
      "x", "Another one, of another length entirely, to make a fifth row.", "Last.", "A seventh, about special tokens?",
      "Eighth: the other end."]
WORK = 40
# what the leaned model writes on its own (None: the random model, which never ends and never writes an answer line) ...
FIRST = {0: "Working. Answer: 2*sum(pair,net) - 3*min(item,bad)",       # usable: kept exactly as written
         1: "Answer: 2*sum(pair,net) + 5*foo(item)",                     # unreadable, then ends: asked
         2: "Final Answer :",                                            # ends on a bare trigger: continued, not repeated
         4: "Answer: 2*sum(pair,",                                        # cut by the budget mid-answer: asked
         5: "Answer: 4*near_success(item)\n",                            # usable, then rambles until cut: kept
         6: "Final Answer :",                                            # a bare trigger, then a special token: the
         7: "Answer: 2*foo(item)"}                                       # trigger is read in the text the parser sees
SPECIAL = {6: ["<|im_start|>"]}                                          # tokens written after the script's text
END = {0, 1, 2, 6, 7}                                                    # scripts that end with an end token:
END_WITH = {7: "<|endoftext|>"}                                          # Qwen's second one (its pad too), else <|im_end|>
# ... and what it leans toward when asked
ASKED = {1: " 2*sum(pair,net) - 3*min(item,bad) + 1*near_success(prec)",      # allowed: the mask changes nothing
         2: " 2*sum(pair,net) + 2*sum(pair,net)",                             # a feature twice: the mask decides
         4: "\n**3*max(prec,unseen)**. (won 51.2% of games)\n",               # every optional part at once
         6: " 1*min(item,bad)", 7: " 2*sum(pair,net)"}


def _lean(lm, monkeypatch):
    """Make the tiny model write what the cases need: lm.model.generate leans each row, found by its question, toward its
    script (+100 on one token per step; scripts in END also end), FIRST in the first pass and ASKED in the asked pass. The
    lean runs ahead of the grammar's mask, as the model's own preference would, so the mask still has the last word.
    Returns the encoder and a record of the latest call of each pass: {question: (input ids under the attention mask, new ids)}."""
    from transformers import LogitsProcessorList
    real = lm.model.generate
    tid = lm.tok.convert_tokens_to_ids
    end = tid("<|im_end|>")
    enc = lambda t: lm.tok(t, add_special_tokens=False)["input_ids"]
    seen = {"first": {}, "asked": {}}

    def gen(**kw):
        ids, att = kw["input_ids"], kw["attention_mask"]
        asked = "logits_processor" in kw
        scripts, qs = [], []
        for r in range(ids.shape[0]):
            a = att[r].tolist()
            k = a.index(1)
            assert a == [0] * k + [1] * (len(a) - k), "every row is left-padded"
            assert ids[r][:k].tolist() == [lm.tok.pad_token_id] * k
            text = lm.tok.decode(ids[r][att[r].bool()])
            q = [i for i, x in enumerate(QS) if f"user\n{x}<|im_end|>" in text]
            assert len(q) == 1
            qs.append(q[0])
            s = (ASKED if asked else FIRST).get(q[0])
            if s is not None and asked:
                s = enc(s) + [end]
            elif s is not None:
                s = enc(s) + [tid(x) for x in SPECIAL.get(q[0], [])] + (
                    [tid(END_WITH.get(q[0], "<|im_end|>"))] if q[0] in END else [])
            scripts.append(s)
        start = ids.shape[1]

        def lean(input_ids, scores):
            k = input_ids.shape[1] - start
            scores = scores.clone()
            for r, s in enumerate(scripts):
                if s is not None and k < len(s):
                    scores[r, s[k]] += 100.0
            return scores
        out = real(**dict(kw, logits_processor=LogitsProcessorList([lean] + list(kw.get("logits_processor", [])))))
        for r, q in enumerate(qs):
            seen["asked" if asked else "first"][q] = (ids[r][att[r].bool()].tolist(), out[r, start:].tolist())
        return out
    monkeypatch.setattr(lm.model, "generate", gen)
    return enc, seen


@pytest.mark.parametrize("draw", [DRAW, {"temperature": 0.7, "top_p": 0.9, "top_k": 0, "seed": 6},
                                  {"temperature": 1.0, "top_p": 1.0, "top_k": 1, "seed": 7}, None])
def test_generate_keeps_usable_answers_as_drawn_and_asks_again_for_every_other_one(tiny_lm, monkeypatch, draw):
    """top_k 1 would leave no allowed token if transformers ran top-k before the mask. bs 3: two sub-batches in each pass."""
    lm, M = tiny_lm
    monkeypatch.setattr(M, "release", lambda *a, **k: None)
    enc, seen = _lean(lm, monkeypatch)
    temps, real_init = [], G.Mask.__init__
    monkeypatch.setattr(G.Mask, "__init__", lambda self, *a, **k: temps.append(k.get("temperature")) or real_init(self, *a, **k))
    free = lm.generate(QS, max_new_tokens=WORK, bs=3, sample=draw)
    info = []
    held = lm.generate(QS, max_new_tokens=WORK, bs=3, sample=draw, grammar=SPEC, info=info)
    assert len(held) == len(info) == len(QS)
    assert temps == [draw["temperature"] if draw else 1.0] * 2                  # kept is read at the draw's own temperature
    eos = set(lm.model.generation_config.eos_token_id)
    for q, (inp, new) in seen["asked"].items():                                 # each asked row: its own prompt, its own
        p_ids = lm.tok(M._chat(lm.tok, QS[q]))["input_ids"]                     # tokens up to its end token, then the trigger
        own = seen["first"][q][1]
        mine = own[:next((k for k, t in enumerate(own) if t in eos), len(own))]
        tail = G.ask_text(SPEC, lm.tok.decode(mine, skip_special_tokens=True))
        assert inp == p_ids + mine + (enc(tail) if tail else []), q
    assert sorted(seen["asked"]) == [i for i, r in enumerate(info) if r["asked"]]
    assert lm.generate(QS, max_new_tokens=WORK, bs=3, sample=draw, grammar=SPEC) == held      # the same seed, the same answers
    for i, (f, h, rec) in enumerate(zip(free, held, info)):
        assert G.verdict(h, SPEC) == "ok", (i, h)
        assert rec["asked"] == (G.verdict(f, SPEC) != "ok") == (i not in (0, 5)) and rec["own"] == G.verdict(f, SPEC)
        assert h == f if not rec["asked"] else h.startswith(f)                # the first pass is the free draw, untouched
        assert rec["cut"] == (i not in END) and rec["tokens"] == (
            len(enc(FIRST[i])) + len(SPECIAL.get(i, [])) if i in END else WORK), (i, rec)
        if not rec["asked"]:
            assert rec["answer_tokens"] == 0 and rec["kept_logp"] == 0.0 and rec["squeezed"] is False
        else:
            assert 0 < rec["answer_tokens"] < SPEC["answer_tokens"]
    assert not info[1]["squeezed"] and not info[4]["squeezed"]                  # lines that end long before the answer budget
    assert held[0] == FIRST[0] and info[0]["own"] == "ok" and _read(held[5]) == ({I.INDEX[("near_success", "item", None)]: 4}, "ok")
    assert info[1]["own"] == "unknown_function" and held[1].startswith(FIRST[1] + "\nAnswer: 2*sum")
    assert _read(held[1])[0] == _read("Answer:" + ASKED[1])[0] and info[1]["answer_tokens"] == len(enc(ASKED[1]))
    assert math.exp(info[1]["kept_logp"]) > 0.99                                # what it wanted was allowed
    assert info[2]["own"] == "empty" and held[2].startswith("Final Answer : 2*sum(pair,net) + 2*") and held[2].count("Answer") == 1
    assert math.exp(info[2]["kept_logp"]) < 0.01                                # its second sum(pair,net) was refused
    assert info[3]["own"] == "no_answer_line" and held[4].startswith(FIRST[4])
    assert _read(held[4]) == ({I.INDEX[("max", "prec", "unseen")]: 3}, "ok") and held[4].endswith("(won 51.2% of games)")
    assert info[6]["own"] == "empty" and held[6] == "Final Answer : 1*min(item,bad)"      # the special token is not text
    assert seen["first"][6][1][len(enc(FIRST[6]))] == lm.tok.convert_tokens_to_ids("<|im_start|>")
    assert info[7]["own"] == "unknown_function" and held[7] == FIRST[7] + "\nAnswer: 2*sum(pair,net)"   # ended, not cut


def test_an_asked_answer_the_parser_would_not_read_stops_the_job_instead_of_being_returned(tiny_lm, monkeypatch):
    """The last line of defence: with ask_text broken (always a fresh trigger), the bare-trigger case loses its held line to
    the model's own trigger, and generate must refuse rather than hand back an unusable proposal."""
    lm, M = tiny_lm
    monkeypatch.setattr(M, "release", lambda *a, **k: None)
    _lean(lm, monkeypatch)
    monkeypatch.setattr(G, "ask_text", lambda spec, own: "\n" + spec["trigger"])
    with pytest.raises(RuntimeError, match="not read by the parser"):
        lm.generate(QS, max_new_tokens=WORK, bs=3, sample=DRAW, grammar=SPEC)


def test_without_a_grammar_generate_passes_nothing_new(tiny_lm, monkeypatch):
    lm, M = tiny_lm
    monkeypatch.setattr(M, "release", lambda *a, **k: None)
    seen = []
    real = lm.model.generate
    monkeypatch.setattr(lm.model, "generate", lambda **kw: seen.append(sorted(kw)) or real(**kw))
    info = []
    lm.generate(QS[:2], max_new_tokens=8, sample=DRAW, info=info)
    assert info == [] and seen == [["attention_mask", "do_sample", "input_ids", "max_new_tokens", "pad_token_id", "temperature",
                                    "top_k", "top_p"]]


# ---------------------------------------------------------------- the lever in the search
def _cfg(tmp_path, monkeypatch, **kw):
    monkeypatch.setattr(config, "DATA", tmp_path)
    args = dict(budget=60, batch=20, pairs=4, first=8, seed=1)
    args.update(kw)
    return I.Cfg(**args)


def test_the_grammar_lever_is_named_recorded_only_when_on_and_refused_where_it_means_nothing(tmp_path, monkeypatch):
    on, off = _cfg(tmp_path, monkeypatch, proposer="qwen", grammar=True), _cfg(tmp_path, monkeypatch, proposer="qwen")
    assert on.dir.name == "qwen_s1_b60_t1_w0.2_g" and off.dir.name == "qwen_s1_b60_t1_w0.2"
    assert on.levers()["grammar"] is True and "grammar" not in off.levers()
    assert I.Cfg("smol", grammar=True, tokens=40).grammar                        # the working budget is the model's own
    for kw in ({"proposer": "blind", "grammar": True}, {"proposer": "hill", "grammar": True}):
        with pytest.raises(ValueError):
            I.Cfg(**kw)


def _record(i, asked):
    return {"own": "syntax" if asked else "ok", "cut": asked and i % 3 == 0, "tokens": 100 + i % 7, "asked": asked,
            "answer_tokens": 20 if asked else 0, "kept_logp": math.log(0.3 if i % 4 == 0 else 0.9) if asked else 0.0,
            "squeezed": asked and i % 5 == 0}


def _held_model(calls):
    """A planted model under the lever: every answer usable, a record per answer as LM._ask writes it."""
    def fake(tag, qs, max_new_tokens=300, sample=None, grammar=None, info=None, **k):
        calls.append({"grammar": grammar, "n": len(qs), "max_new_tokens": max_new_tokens, "sample": sample})
        rng = random.Random(sample["seed"])
        info.extend(_record(i, i % 2 == 0) for i in range(len(qs)))
        g = G.Grammar(grammar)
        out = []
        for _ in qs:
            line = " + ".join(f"{rng.randint(1, 9)}*{f}" for f in rng.sample(FEATS, grammar["max_terms"]))
            assert _accepts(g, " " + line)
            out.append("Working.\nAnswer: " + line)
        return out
    return fake


def test_a_held_search_sends_its_own_terms_lever_stores_records_and_provenance_and_summarises_them(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(worker, "generate", _held_model(calls))
    cfg = _cfg(tmp_path, monkeypatch, proposer="smol", grammar=True, tokens=96, terms=2)
    out = I.search(cfg)
    assert [c["n"] for c in calls] == [20, 20, 20] and all(c["grammar"] == I.grammar_spec(2) and c["max_new_tokens"] == 96
                                                         and c["sample"]["temperature"] == 1.0 for c in calls)
    raw = json.loads((cfg.dir / "raw_r002.json").read_text(encoding="utf-8"))
    assert len(raw["info"]) == len(raw["outputs"]) == 20 and raw["gen"] == I._gen_record()
    assert out["valid"] == 1.0 and out["reasons"] == {"ok": 60}
    rec = [_record(i, i % 2 == 0) for _ in range(3) for i in range(20)]
    assert out["held"] == I.held_summary(rec)
    h = out["held"]
    assert h["answers"] == 60 and h["asked"] == 0.5 and h["asked_cut"] == pytest.approx(12 / 60) and h["own"] == {"syntax": 30}
    assert h["kept"] == pytest.approx((15 * 0.3 + 15 * 0.9) / 30) and h["mask_decided"] == 0.25 and h["squeezed"] == pytest.approx(6 / 60)
    assert h["tokens"] == pytest.approx(sum(r["tokens"] for r in rec) / 60) and h["answer_tokens"] == 20
    (cfg.dir / "final.json").unlink()
    rows = (cfg.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (cfg.dir / "proposals.jsonl").write_text("".join(r for r in rows if json.loads(r)["round"] < 3), encoding="utf-8")
    assert I.search(cfg) == out and len(calls) == 3                     # round 3 came back from its stored outputs


def test_a_folder_never_draws_a_round_with_other_generation_code_but_still_reuses_what_it_stored(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(worker, "generate", lambda tag, qs, **k: calls.append(len(qs)) or ["Answer: 2*sum(pair,net)"] * len(qs))
    cfg = _cfg(tmp_path, monkeypatch, proposer="qwen")
    out = I.search(cfg)
    assert json.loads((cfg.dir / "raw_r001.json").read_text(encoding="utf-8"))["gen"] == I._gen_record()
    (cfg.dir / "final.json").unlink()
    monkeypatch.setattr(I, "_gen_record", lambda: {"sha256": "0" * 64, "torch": "x", "transformers": "y"})
    assert I.search(cfg) == out and calls == [20, 20, 20]               # every round stored: nothing new is drawn
    log = cfg.dir / "proposals.jsonl"
    log.write_text("".join(r for r in log.read_text(encoding="utf-8").splitlines(keepends=True) if json.loads(r)["round"] < 3),
                   encoding="utf-8")
    (cfg.dir / "raw_r003.json").unlink()
    with pytest.raises(AssertionError, match="other generation code"):
        I.search(cfg)
    assert calls == [20, 20, 20]


def test_an_unheld_model_search_sends_no_grammar(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(worker, "generate", lambda tag, qs, **k: seen.append(sorted(k)) or ["Answer: 2*sum(pair,net)"] * len(qs))
    out = I.search(_cfg(tmp_path, monkeypatch, proposer="qwen"))
    assert seen and all(k == ["max_new_tokens", "sample"] for k in seen) and "held" not in out


def test_the_worker_keeps_the_draw_and_passes_the_grammar_and_the_records(tmp_path, monkeypatch):
    got = []

    class FakeLM:
        def __init__(self, tag, adapter=None, damage=None):
            pass

        def generate(self, questions, max_new_tokens=300, **kw):
            got.append(dict(kw, max_new_tokens=max_new_tokens))
            if kw.get("info") is not None:
                kw["info"].extend(_record(i, True) for i in range(len(questions)))
            return ["Answer: 1*sum(item,s)"] * len(questions)
    fake = types.ModuleType("precog.lm.model")
    fake.LM, fake.train_lora = FakeLM, None
    monkeypatch.setitem(sys.modules, "precog.lm.model", fake)

    def run_here(job):
        jp = tmp_path / "job.json"
        jp.write_text(json.dumps(job), encoding="utf-8")
        worker._main(str(jp))
    monkeypatch.setattr(worker, "_run", run_here)
    info = []
    outs = worker.generate("qwen", ["q1", "q2"], max_new_tokens=96, sample=DRAW, grammar=SPEC, info=info)
    assert outs == ["Answer: 1*sum(item,s)"] * 2 and info == [_record(0, True), _record(1, True)]
    assert len(got) == 1 and sorted(got[0]) == ["grammar", "info", "max_new_tokens", "sample"]
    assert got[0]["sample"] == DRAW and got[0]["grammar"] == SPEC and got[0]["max_new_tokens"] == 96
    assert worker.generate("qwen", ["q"], sample=DRAW) == ["Answer: 1*sum(item,s)"] and got[1] == {"sample": DRAW, "max_new_tokens": 300}


def test_the_search_fingerprint_leaves_out_the_generation_code_which_each_round_records_instead():
    root = Path(I.__file__).parent
    me = Path(I.__file__).read_bytes().replace(b"\r\n", b"\n").split(b"\ndef _code_sha(")[0]
    assert I.CODE_SHA == hashlib.sha256((root / "worlds.py").read_bytes().replace(b"\r\n", b"\n") + b"\0" + me).hexdigest()
    code = b"\0".join((root / f).read_bytes().replace(b"\r\n", b"\n") for f in ("grammar.py", "model.py", "worker.py"))
    from importlib import metadata
    assert I._gen_record() == {"sha256": hashlib.sha256(code).hexdigest(), "torch": metadata.version("torch"),
                               "transformers": metadata.version("transformers")}


def _free_model(valid_share):
    """A planted unheld model: blind's own mutation of a strategy it is shown, usable valid_share of the time."""
    def fake(tag, questions, max_new_tokens=300, sample=None, grammar=None, info=None, **k):
        rng = random.Random(sample["seed"])
        out = []
        for q in questions:
            shown = [I.parse(line.split("Answer: ", 1)[1].split("    (won")[0])[0] for line in q.splitlines() if line.startswith("Answer: ")]
            st = I.mutate(rng.choice(shown), rng, 4)
            ok = grammar is not None or rng.random() < valid_share
            out.append(f"Answer: {I.fmt(st)}" if ok else "Answer: sum(item,sum(pair,s))")
        if info is not None:
            info.extend(_record(i, False) for i in range(len(questions)))
        return out
    return fake


def test_the_report_reads_a_held_run_against_plain_dice_and_against_its_free_self(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(worker, "generate", _free_model(0.3))
    kw = dict(budget=100, batch=25, pairs=4, first=8, seed=2)
    free, held = I.Cfg("qwen", **kw), I.Cfg("qwen", grammar=True, **kw)
    I.search(free)
    I.search(held)
    for dice in I.DICE:
        I.search(I.Cfg(dice, **kw))
        I.search(I.Cfg(dice, match=str(free.dir), **kw))
    capsys.readouterr()
    out = I.report(pairs=4)
    text = capsys.readouterr().out
    assert len(out["runs"]) == 6 and out["runs"][held.dir.name]["usable"] == 100
    for run in (free, held, I.Cfg("hill", **kw)):                       # the best after every 25 new proposals, from the log
        rows = [json.loads(x) for x in (run.dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines()]
        top, n, want = max(r["fit"] for r in rows if r["round"] == 0), 0, []
        for r in rows[8:]:
            top = max(top, r["fit"]) if r["fit"] is not None else top
            if r["text"] is not None and not r["repeat"]:
                n += 1
                if n % 25 == 0:
                    want.append([n, top])
        got = out["runs"][run.dir.name]
        assert got["curve_by_new"] == want and want != got["curve_by_valid"], run.dir.name   # every run repeats: not all new
    after_n = text.split("after N usable")[1].split("(each N cell")[0]
    held_line = [x for x in after_n.splitlines() if x.startswith(held.dir.name)][0]
    assert "n/a" not in held_line and held_line.count("+") + held_line.count("-") == 6      # N 25, 50, 100: plain dice as matched
    assert "after N new proposals" in text and "held against free" in text and "the grammar lever (_g)" in text
    dd = [x for x in text.split("held against free")[1].splitlines() if x.startswith(held.dir.name)][0]
    assert len(dd.split()) >= 3 and "n/a" not in dd.split()[1:3]               # N 25: the free run has about 30 usable
    runs = out["runs"]
    cv = lambda run, n: dict(map(tuple, run["curve_by_valid"])).get(n)
    plain_dice = {d: runs[I.Cfg(d, **kw).dir.name] for d in I.DICE}
    free_dice = {d: runs[I.Cfg(d, match=str(free.dir), **kw).dir.name] for d in I.DICE}
    assert all(free_dice[d] is not plain_dice[d] for d in I.DICE)
    want = []                     # (held - plain dice) - (free - the dice matched to the free run), from the stored curves
    for n in (25, 50, 100, 250):
        for d in I.DICE:
            xs = (cv(runs[held.dir.name], n), cv(plain_dice[d], n), cv(runs[free.dir.name], n), cv(free_dice[d], n))
            want.append(f"{(xs[0] - xs[1]) - (xs[2] - xs[3]):+.3f}" if None not in xs else "n/a")
    assert dd.split()[1:] == want
    best = max(plain_dice.values(), key=lambda c: c["sets"]["check"]["worked"])   # the primary: minus the better dice
    for run in (held, free):        # the free run too: its matched dice differ from the plain ones, and only plain is read
        prim = [x for x in text.split("primary (fork 18)")[1].splitlines() if x.strip().startswith(run.dir.name + " ")][0]
        assert prim.split()[-1] == f"{runs[run.dir.name]['sets']['check']['worked'] - best['sets']['check']['worked']:+.4f}"
        assert f"better dice {best['levers']['proposer']}" in prim
        new_row = [x for x in text.split("after N new proposals")[1].splitlines() if x.startswith(run.dir.name + " ")][0]
        assert new_row.split("repeats ")[1].split(" / ") == [f"{x:.2f}" for x in (runs[run.dir.name]["repeats"],
                                                                                    plain_dice["blind"]["repeats"], plain_dice["hill"]["repeats"])]
