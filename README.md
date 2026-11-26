# 17 · json-guard-decoding

**Make a small LLM return JSON that is guaranteed to parse and match your schema, by never letting it pick a token that would
break the grammar. Built from scratch, measured on real extraction tasks, including the failure modes nobody mentions.**

**Status: v0.2, a grammar that can't run away.**

## How it works

* [`schema.py`](jsonguard/schema.py): a JSON-schema subset (string, integer, number, boolean, enum, date) compiled into a
  **character-level automaton** that accepts exactly the documents matching the schema.
* [`decode.py`](jsonguard/decode.py): the tokenizer's ~49k tokens go into a **character trie**. At each step the trie and the
  automaton are walked together to find every token that keeps the document valid; everything else is masked to −∞. Allowed sets are
  memoised per automaton state, and most states recur (every position inside a free string looks the same), so after warm-up a step
  costs a dictionary lookup plus a masked argmax.

## The benchmark

[`data/tasks.jsonl`](data/tasks.jsonl): **40 hand-written texts** (job ads, product listings, email signatures, event announcements),
each with a gold JSON answer for one of 4 schemas. The model gets the same instruction either way; we compare free generation
(stripped of code fences and parsed, as apps usually do) against constrained decoding.

## v0.1 results: SmolLM2-135M-Instruct

| decoding | parses | matches schema | field accuracy |
|---|---|---|---|
| prompt-only | 70% | **8%** | 33.5% |
| constrained (naive) | 90% | **82%** | **56.0%** |

Prompt-only output almost never matches the schema: the model invents extra keys (`"price_per_unit"`), writes `"price": "£249"`
as a string, says `"rating": "3.8 stars out of five"`. Constraints fix the shape **and** raise field accuracy from 34% to 56%, because
the model can no longer wander off.

### But "guaranteed valid" wasn't guaranteed

The 18% that still fail are instructive:

* **Runaway numbers (4 of 40).** After `"min_years": 5` the model wanted to write `, "years": 5`, but that key isn't allowed. The
  grammar's only other options were more digits or `}`, and the model preferred digits: `500000000000…` until the token budget ran
  out and the JSON was cut off. Masking can't make a model *stop*; the grammar has to.
* **Nonsense dates (3 of 40).** The grammar only checked the *shape* `YYYY-MM-DD`, so the model produced `1234-56-78` and
  `9500-00-00`. The tests reproduce this with a random model.

```bash
pip install torch transformers pytest
python -m jsonguard.evaluate free,constrained
pytest -q
```

## v0.2: fix the grammar, not the model

* **Bounded numbers:** at most 7 integer digits and 2 decimals. Once the cap is reached the only legal continuation is to close the
  value, so the model *has* to stop.
* **Real dates:** year 1xxx/2xxx, month 01–12, day 01–31, enforced digit by digit.
* **ASCII digits only.** The first run of v0.2 crashed on `²`: Python's `str.isdigit()` is true for superscripts and other scripts'
  digits, which are not valid JSON. The naive grammar had the same hole; the automaton now uses an explicit `0-9` set.

| SmolLM2-135M | parses | matches schema | field accuracy | avg tokens |
|---|---|---|---|---|
| prompt-only | 70% | 8% | 33.5% | 73 |
| constrained (naive) | 90% | 82% | 56.0% | 55 |
| **constrained (bounded)** | **100%** | **100%** | **61.5%** | 50 |

Now the guarantee actually holds: 40/40 outputs parse and validate. The remaining errors are *content*, such as a hallucinated
email address or the title including the city, which v0.3 goes after.
