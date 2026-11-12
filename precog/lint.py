"""Free, deterministic prompt checks that need no generation."""
from __future__ import annotations


def lint_prompt(adapter, prompt: str) -> dict:
    toks = adapter.tokenize(prompt)
    usable = adapter.token_limit - 2  # BOS + EOS
    dropped = toks[usable:]
    return {
        "tokens": len(toks),
        "limit": usable,
        "truncated": len(toks) > usable,
        "dropped_tokens": dropped,
        "dropped_text": "".join(t.replace("</w>", " ") for t in dropped).strip(),
    }
