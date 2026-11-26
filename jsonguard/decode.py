"""Constrained decoding: at each step only tokens that keep the schema automaton alive may be chosen.

The vocabulary is stored as a character trie. To find the allowed tokens for an automaton state we walk
the trie and the automaton together, pruning a branch as soon as the automaton rejects a character.
Results are memoised per state, and most states recur (every free-string position looks the same), so
after warm-up a step costs one dictionary lookup plus a masked argmax.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache

from .schema import Automaton


class VocabTrie:
    def __init__(self, tokenizer):
        self.root: dict = {}
        self.n = 0
        self.strings: dict[int, str] = {}
        special = set(tokenizer.all_special_ids)
        for tid in range(len(tokenizer)):
            if tid in special:
                continue
            s = tokenizer.decode([tid])
            if not s or "�" in s:  # partial UTF-8 byte tokens can't be checked character-wise
                continue
            node = self.root
            for ch in s:
                node = node.setdefault(ch, {})
            node.setdefault(None, []).append(tid)
            self.strings[tid] = s
            self.n += 1

    def copyable(self, source: str) -> set[int]:
        """Tokens whose text (up to a closing quote) occurs verbatim in the source: candidates for copying."""
        out = set()
        for tid, s in self.strings.items():
            core = s.split('"', 1)[0]
            if len(core.strip()) >= 1 and core in source:
                out.add(tid)
        return out


@dataclass
class Guide:
    automaton: Automaton
    trie: VocabTrie
    memo: dict = field(default_factory=dict)
    misses: int = 0

    def allowed(self, state) -> dict[int, tuple]:
        """token id -> automaton state after that token."""
        if state in self.memo:
            return self.memo[state]
        self.misses += 1
        out: dict[int, tuple] = {}
        stack = [(self.trie.root, state)]
        while stack:
            node, st = stack.pop()
            for ch, child in node.items():
                if ch is None:
                    continue
                st2 = self.automaton.step(st, ch)
                if st2 is None:
                    continue
                for tid in child.get(None, ()):
                    out[tid] = st2
                stack.append((child, st2))
        self.memo[state] = out
        return out


@dataclass
class GenResult:
    text: str
    tokens: int
    seconds: float
    mask_ms: float = 0.0


VALUE_STATES = ("str", "int", "num")


@torch.inference_mode()
def generate(model, tok, prompt_ids: list[int], max_new: int = 100, guide: Guide | None = None,
             copy_from: str | None = None, copy_bonus: float = 3.0) -> GenResult:
    """Greedy decoding, optionally masked by `guide`. With copy_from, tokens found verbatim in that text get a
    logit bonus while the model is writing a string/number value: extraction should copy, not invent."""
    copy_ids = torch.tensor(sorted(guide.trie.copyable(copy_from))) if (guide and copy_from) else None
    cache, ids = DynamicCache(), list(prompt_ids)
    state = guide.automaton.start() if guide else None
    out_ids: list[int] = []
    t0 = time.perf_counter()
    mask_s = 0.0
    feed = ids
    for _ in range(max_new):
        logits = model(input_ids=torch.tensor([feed]), past_key_values=cache, use_cache=True).logits[0, -1].float()
        if guide:
            tm = time.perf_counter()
            if Automaton.is_done(state):
                break
            allow = guide.allowed(state)
            if not allow:
                break  # dead end: cannot happen for this automaton, but never loop forever
            idx = torch.tensor(list(allow.keys()))
            if copy_ids is not None and state[0] in VALUE_STATES:
                logits = logits.clone()
                logits[copy_ids] += copy_bonus
            t = int(idx[logits[idx].argmax()])
            state = allow[t]
            mask_s += time.perf_counter() - tm
        else:
            t = int(logits.argmax())
            if t == tok.eos_token_id:
                break
        out_ids.append(t)
        feed = [t]
        if guide and Automaton.is_done(state):
            break
    return GenResult(tok.decode(out_ids), len(out_ids), time.perf_counter() - t0, 1000 * mask_s)
