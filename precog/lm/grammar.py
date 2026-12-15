"""Grammar-constrained answers for the inspiration lever (inspire.py), so that every model proposal is a strategy and only
the ideas are compared (PLAN.md fork 18, option a).

How a model is held (LM.generate with grammar=spec):
1. It writes freely, exactly as without the lever: the same call, the same tokens, the same random draws.
2. If the answer line it wrote is read by inspire.parse, that is its answer and nothing else happens.
3. Otherwise (no answer line, an unreadable one, or working cut by the token budget) it is asked: a newline and the
   trigger ('Answer:') are appended to everything it wrote (nothing, if it already ends in a trigger: see ask_text), and one
   answer line is drawn with every token held to the language, in spec['answer_tokens'] more tokens at most. Every asked
   answer is checked with the parser afterwards. This module holds that line: optional whitespace or a newline, optional decoration (** ` $), then one
   strategy of 1 to max_terms distinct features, each 'w*feature' or 'feature' (weight 1), weights 1 to max_weight, joined
   by + or -, single spaces allowed around signs and '*' and inside a feature after '(' or ',' and before ',' or ')';
   then optional spaces, decoration, a full stop and one copied score label '(won N% of games)'; then the end token, or
   newlines and the end token. Every line it accepts is read by inspire.parse as exactly the strategy written.
   A token is allowed only if the line can still be finished in the tokens left (answer_tokens), counting one token per
   character: every character of the language is a single token in a byte-level vocabulary.

What the mask did to each asked answer is recorded (Mask.info): kept_logp, the log of the probability the model's own
distribution gave to the tokens the mask allowed, summed over the line's tokens until the strategy is complete (0: the mask
changed nothing). The steps right after a last allowed term count too: a sign refused there cuts the model's idea short.
squeezed: whether the budget rule ever removed at least half of what the grammar allowed.

Grammar is pure Python; Table and Mask import torch only when used, in a worker process.
"""
from __future__ import annotations

FAR = 30000                           # stored distance meaning "this token is not allowed here"
DONE = ("done",)                        # the line is finished: its end token was drawn
DECO = "*`$"                            # decoration inspire.parse strips around a whole answer
TAIL = "*`$."
LABEL_A, LABEL_B = "(won ", "% of games)"
LABEL_DIGITS = "0123456789."
_TERM = ("lead", "lead2", "sign", "sign_sp", "op", "op_sp")       # a term may start here, with or without its weight
_STAR = ("star", "star_sp")                                         # a feature must start here
_ACCEPT = ("end", "end_sp", "tail", "tail2", "nl")                  # the end token is allowed here
_AFTER = ("tail", "tail2", "nl", "label", "label_d", "label_b")     # after the strategy: nothing about it is decided any more
_PROBE = set(" \n+-*`$.(%:,)_" + LABEL_DIGITS + "abcdefghijklmnopqrstuvwxyz")


def ask_text(spec: dict, own: str) -> str:
    """What is appended to a model's own output (its text `own`) before its held answer line, chosen by the lever's own
    reader: a newline and the trigger, unless worlds.answer_line would then not read the line after it. That happens when
    the output ends in a trigger of its own with only whitespace after it ('... Answer :'): answer_line reads
    'Answer\\s*:\\s*' and then the rest of the line, so that trigger would take the appended one as its answer. Nothing is
    appended then, and the held line answers the model's own trigger. One of the two always works: if the appended trigger
    is swallowed, the match that swallows it ends in whitespace after its colon, and with nothing appended that same match
    reads the line."""
    from . import worlds
    probe = "1*" + spec["features"][0]
    for tail in ("\n" + spec["trigger"], ""):
        if worlds.answer_line(own + tail + probe) == probe:
            return tail
    raise RuntimeError(f"no way to ask after {own[-200:]!r}")


def verdict(text: str, spec: dict) -> str:
    """The lever's own reading of an output: the parser's reason for its answer line ('ok': a usable proposal)."""
    from . import inspire, worlds
    return inspire.parse(worlds.answer_line(text), int(spec["max_terms"]))[1]


class Grammar:
    """Character automaton for one held answer line (what follows the trigger). States are hashable tuples:
        (node, n, used)   n terms complete, used the frozenset of feature indices written; feature nodes are
                          'f:<prefix without spaces>', with '~' appended right after a space
        ("label", i), ("label_d",), ("label_b", j)   inside a copied score label
        DONE
    """

    def __init__(self, spec: dict):
        self.features = list(spec["features"])
        self.max_terms = int(spec["max_terms"])
        self.digits = "".join(str(d) for d in range(1, int(spec["max_weight"]) + 1))
        if not (spec["trigger"] == "Answer:" and 1 <= self.max_terms < len(self.features) and 1 <= len(self.digits) <= 9):
            raise ValueError(f"bad grammar spec {spec} (the trigger is the one worlds.answer_line reads: 'Answer:')")
        if len(set(self.features)) != len(self.features) or any(
                not f.endswith(")") or ")" in f[:-1] or not f[0].isalpha() or not set(f) <= _PROBE - {" ", "\n"}
                for f in self.features):
            raise ValueError("every feature text must be distinct, start with a letter, use only a-z _ ( , ) and end with its "
                             "only ')'")
        self.prefix = {}                                     # every proper prefix of a feature -> the features that start with it
        for i, f in enumerate(self.features):
            for j in range(len(f)):
                self.prefix.setdefault(f[:j], []).append(i)
        self.full = {f: i for i, f in enumerate(self.features)}
        self.start = ("lead", 0, frozenset())
        self._dist, self._chars = {}, {}

    # ------------------------------------------------------------ one character
    def _next(self, p: str, used) -> set:
        return {self.features[i][len(p)] for i in self.prefix.get(p, ()) if i not in used}

    def _feature(self, p: str, sp: bool, n: int, used, ch: str):
        if ch == " ":
            if sp:
                return None
            nxt = self._next(p, used)
            return (f"f:{p}~", n, used) if nxt and (p.endswith(("(", ",")) or "," in nxt or ")" in nxt) else None
        q = p + ch
        i = self.full.get(q)
        if i is not None:
            return ("end", n + 1, used | {i}) if i not in used else None
        return (f"f:{q}", n, used) if any(j not in used for j in self.prefix.get(q, ())) else None

    def step(self, s: tuple, ch: str):
        """The state after one more character, or None if the character is not allowed."""
        kind = s[0]
        if s == DONE:
            return None
        if kind == "nl":                     # more newlines: answer_line stops at the first, and Qwen writes ')\n\n' as one token
            return s if ch == "\n" else None
        if kind == "label":
            i = s[1]
            if i < len(LABEL_A):
                return ("label", i + 1) if ch == LABEL_A[i] else None
            return ("label_d",) if ch in LABEL_DIGITS else None
        if kind == "label_d":
            if ch in LABEL_DIGITS:
                return ("label_d",)
            return ("label_b", 1) if ch == LABEL_B[0] else None
        if kind == "label_b":
            j = s[1]
            if ch != LABEL_B[j]:
                return None
            return ("tail2", 0, frozenset()) if j + 1 == len(LABEL_B) else ("label_b", j + 1)
        node, n, used = s
        if node.startswith("f:"):
            p = node[2:]
            return self._feature(p.rstrip("~"), p.endswith("~"), n, used, ch)
        if node == "lead" and ch in " \n":
            return ("lead", n, used)
        if node in ("lead", "lead2"):
            if ch in DECO or ch == " ":
                return ("lead2", n, used)
            if ch in "+-":
                return ("sign", n, used)
        if node in ("sign", "op") and ch == " ":
            return (node + "_sp", n, used)
        if node in _TERM:
            if ch in self.digits:
                return ("w", n, used)
            return self._feature("", False, n, used, ch) if ch.isalpha() else None
        if node == "w" and ch == " ":
            return ("w_sp", n, used)
        if node in ("w", "w_sp"):
            return ("star", n, used) if ch == "*" else None
        if node == "star" and ch == " ":
            return ("star_sp", n, used)
        if node in _STAR:
            return self._feature("", False, n, used, ch) if ch.isalpha() else None
        if node in ("end", "end_sp"):
            if ch == " ":
                return ("end_sp", n, used)
            if ch in "+-":
                return ("op", n, used) if n < self.max_terms else None
            if ch == "(":
                return ("label", 1)
        if node in ("end", "end_sp", "tail", "tail2"):
            if ch == "\n":
                return ("nl", 0, frozenset())
            if ch in TAIL or ch == " ":
                return ("tail2" if node == "tail2" else "tail", 0, frozenset())
            if ch == "(" and node == "tail":
                return ("label", 1)
        return None

    def chars(self, s: tuple) -> set:
        """The characters allowed next."""
        c = self._chars.get(s)
        if c is None:
            c = {ch for ch in _PROBE | set(self.digits) if self.step(s, ch) is not None}
            self._chars[s] = c
        return c

    def run(self, s: tuple, text: str):
        for ch in text:
            s = self.step(s, ch)
            if s is None:
                return None
        return s

    @staticmethod
    def accepting(s: tuple) -> bool:
        return s[0] in _ACCEPT

    @staticmethod
    def deciding(s: tuple) -> bool:
        """Before the strategy is complete (after a last allowed term too: a refused sign there is a cut idea): the tokens
        whose kept probability is recorded."""
        return s[0] not in _AFTER and s != DONE

    # ------------------------------------------------------------ how far from a finished line
    def dist(self, s: tuple) -> int:
        """The fewest tokens that finish the line from here, its end token included, writing one character per token;
        FAR if it cannot be finished."""
        d = self._dist.get(s)
        if d is not None:
            return d
        kind = s[0]
        if s == DONE:
            d = 0
        elif kind == "label":
            d = len(LABEL_A) - s[1] + 1 + len(LABEL_B) + 1
        elif kind == "label_d":
            d = len(LABEL_B) + 1
        elif kind == "label_b":
            d = len(LABEL_B) - s[1] + 1
        else:
            node, n, used = s
            m = min(len(f) for i, f in enumerate(self.features) if i not in used)
            if node in _ACCEPT:
                d = 1
            elif node.startswith("f:"):
                p = node[2:].rstrip("~")
                rest = [len(self.features[i]) - len(p) for i in self.prefix.get(p, ()) if i not in used]
                d = min(rest) + 1 if rest else FAR
            elif node in _TERM or node in _STAR:
                d = m + 1
            elif node in ("w", "w_sp"):
                d = 1 + m + 1
            else:
                raise ValueError(s)
        self._dist[s] = d
        return d


class _Node:
    __slots__ = ("ids", "kids")

    def __init__(self):
        self.ids, self.kids = [], {}


class Table:
    """The tokenizer's side: each token's text, a trie over the texts, and for each automaton state the allowed tokens with
    the distance left after each (computed on first use, then kept). One per worker process and grammar."""

    def __init__(self, grammar: Grammar, tok, eos_ids):
        self.g = grammar
        self.eos = sorted({int(e) for e in eos_ids})
        special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
        self.texts = [tok.decode([i], clean_up_tokenization_spaces=False) for i in range(len(tok))]
        self.root = _Node()
        for i, t in enumerate(self.texts):
            if t and i not in special and set(t) <= _PROBE | set(grammar.digits):   # only tokens the language can use
                node = self.root
                for ch in t:
                    node = node.kids.setdefault(ch, _Node())
                node.ids.append(i)
        self.width, self.device = None, None
        self._opts = {}

    def _walk(self, node: _Node, s: tuple, out: dict) -> None:
        for ch in self.g.chars(s):
            kid = node.kids.get(ch)
            if kid is None:
                continue
            ns = self.g.step(s, ch)
            if kid.ids:
                d = self.g.dist(ns)
                for i in kid.ids:
                    out[i] = d
            self._walk(kid, ns, out)

    def options(self, s: tuple):
        """(token ids, distance after each, largest distance) of the tokens allowed from s; the end token has distance 0
        where the line may end."""
        o = self._opts.get(s)
        if o is not None:
            return o
        import torch
        out = {}
        self._walk(self.root, s, out)
        if self.g.accepting(s):
            for e in self.eos:
                out[e] = 0
        out = {i: d for i, d in out.items() if d < FAR and i < self.width}
        ids = sorted(out)
        o = (torch.tensor(ids, dtype=torch.long, device=self.device),
             torch.tensor([out[i] for i in ids], dtype=torch.int16, device=self.device), max(out.values()) if out else -1)
        self._opts[s] = o
        return o


class Mask:
    """A logits processor for one generate() call that draws held answer lines (the trigger is already in the prompt). It
    follows each row's state from the tokens drawn so far and sets every token that would break the grammar or the budget
    to -inf. transformers runs processors passed by the caller ahead of its sampling warpers (temperature, top-k, top-p),
    so the draw is renormalised over the allowed tokens.
    temperature: the sampling temperature, for the kept probability (1 for greedy).
    info[row]: tokens (written, the end token excluded), kept_logp, squeezed (see the module docstring).
    transformers does not call a processor after the last draw: close(sequences) reads what was drawn after the last call."""

    def __init__(self, table: Table, rows: int, max_new_tokens: int, temperature: float = 1.0):
        if not table.g.dist(table.g.start) <= max_new_tokens < FAR:      # distances are stored as int16, FAR meaning "never"
            raise ValueError(f"{max_new_tokens} tokens: an answer line needs {table.g.dist(table.g.start)} to {FAR - 1}")
        self.t, self.max_new, self.temp = table, max_new_tokens, float(temperature)
        self.state = [table.g.start] * rows
        self.info = [{"tokens": 0, "kept_logp": 0.0, "squeezed": False} for _ in range(rows)]
        self.prompt_len, self.seen = None, 0

    def _observe(self, input_ids) -> None:
        t, g = self.t, self.t.g
        upto = input_ids.shape[1] - self.prompt_len
        if upto <= self.seen:
            return
        cols = input_ids[:, self.prompt_len + self.seen:self.prompt_len + upto].tolist()
        for r, toks in enumerate(cols):
            for tok in toks:
                s = self.state[r]
                if s == DONE:
                    break
                if tok in t.eos and g.accepting(s):
                    self.state[r] = DONE
                    continue
                ns = g.run(s, t.texts[tok]) if tok < len(t.texts) and tok not in t.eos else None
                if ns is None:
                    raise RuntimeError(f"row {r} drew token {tok} {t.texts[tok] if tok < len(t.texts) else ''!r}, which the mask "
                                       f"did not allow from {s}")
                self.info[r]["tokens"] += 1
                self.state[r] = ns
        self.seen = upto

    def __call__(self, input_ids, scores):
        import torch
        t, g = self.t, self.t.g
        if self.prompt_len is None:
            self.prompt_len = input_ids.shape[1]
            if t.width is None:
                t.width, t.device = scores.shape[-1], scores.device
            if scores.shape[-1] != t.width:
                raise ValueError("one Table serves one model width")
        self._observe(input_ids)
        left = self.max_new - (input_ids.shape[1] - self.prompt_len)     # tokens still to be drawn, this one included
        keep = torch.zeros(scores.shape, dtype=torch.bool, device=scores.device)
        gram = torch.zeros(scores.shape, dtype=torch.bool, device=scores.device)
        deciding = []
        for r, s in enumerate(self.state):
            if s == DONE:
                keep[r] = gram[r] = True                                 # a finished row: transformers pads it anyway
                continue
            ids, ds, top = t.options(s)
            gram[r, ids] = True
            keep[r, ids] = ds <= left - 1                                # no boolean indexing: it would wait for the GPU
            if g.deciding(s):
                deciding.append(r)
        if not bool(keep.any(dim=1).all()):
            raise RuntimeError("a row has no allowed token: the budget rule failed")
        if deciding:
            x = scores[deciding].float() / self.temp
            ninf = torch.tensor(float("-inf"), device=x.device)
            lse_all = torch.logsumexp(x, -1)
            lse_gram = torch.logsumexp(torch.where(gram[deciding], x, ninf), -1)
            lse_keep = torch.logsumexp(torch.where(keep[deciding], x, ninf), -1)
            kept, lost = (lse_keep - lse_all).tolist(), (lse_keep - lse_gram).tolist()
            for j, r in enumerate(deciding):
                self.info[r]["kept_logp"] += kept[j]
                if lost[j] < -0.6931471805599453:                       # the budget rule removed at least half of it
                    self.info[r]["squeezed"] = True
        return scores.masked_fill(~keep, float("-inf"))

    def close(self, sequences) -> None:
        """Read what was drawn after the last call; every row must then be finished."""
        if self.prompt_len is None:
            raise RuntimeError("the mask was never called")
        self._observe(sequences)
        if any(s != DONE for s in self.state):
            raise RuntimeError(f"rows left unfinished: {[s for s in self.state if s != DONE]}")
