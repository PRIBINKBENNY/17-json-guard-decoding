"""Constrained decoding on a tiny random model: whatever the model wants, the output must parse and validate."""
import json

import torch

from jsonguard.decode import Guide, VocabTrie, generate
from jsonguard.schema import SCHEMAS, Automaton, validate


class CharTok:
    """A toy tokenizer: single characters plus a few multi-character tokens."""

    def __init__(self):
        chars = list(' {}":,.-_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ')
        self.vocab = chars + ['": ', ', "', '"}', 'true', 'false', 'full-time', 'USD']
        self.eos_token_id = len(self.vocab)
        self.all_special_ids = [self.eos_token_id]

    def __len__(self):
        return len(self.vocab) + 1

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids if i < len(self.vocab))


class RandomLM(torch.nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab

    def forward(self, input_ids, past_key_values=None, use_cache=True):
        g = torch.Generator().manual_seed(int(input_ids.sum()) % 10_000)
        return type("O", (), {"logits": torch.randn(1, input_ids.shape[1], self.vocab, generator=g)})()


def _run(name, max_new=400, **kw):
    tok = CharTok()
    g = Guide(Automaton.for_schema(SCHEMAS[name], **kw), VocabTrie(tok))
    return generate(RandomLM(len(tok)), tok, [1, 2, 3], max_new=max_new, guide=g)


def test_random_model_still_produces_valid_json():
    tok = CharTok()
    lm = RandomLM(len(tok))
    trie = VocabTrie(tok)
    for name in ("job", "product"):
        g = Guide(Automaton.for_schema(SCHEMAS[name]), trie)
        out = generate(lm, tok, [1, 2, 3], max_new=400, guide=g)
        obj = json.loads(out.text)
        assert validate(obj, SCHEMAS[name]) == [], out.text


import pytest  # noqa: E402


@pytest.mark.xfail(reason="the naive grammar only checks the date's shape, not that it's a real calendar date", strict=True)
def test_naive_dates_can_be_fake():
    out = _run("event")
    assert validate(json.loads(out.text), SCHEMAS["event"]) == []


def test_bounded_grammar_gives_real_dates_and_finite_numbers():
    for seed_prompt in range(5):
        tok = CharTok()
        for name in ("event", "job", "product"):
            g = Guide(Automaton.for_schema(SCHEMAS[name], bounded=True), VocabTrie(tok))
            out = generate(RandomLM(len(tok)), tok, [seed_prompt, 2, 3], max_new=400, guide=g)
            obj = json.loads(out.text)
            assert validate(obj, SCHEMAS[name]) == [], out.text
            for v in obj.values():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    assert abs(v) < 10 ** 7
