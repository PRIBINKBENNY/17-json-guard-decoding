# 17 · json-guard-decoding

**Make a small LLM return JSON that is guaranteed to parse and match your schema, by never letting it pick a token that would
break the grammar. Built from scratch, measured on real extraction tasks, including the failure modes nobody mentions.**

![Results](docs/results.png)

## Iterations

| version | what changed | headline result (SmolLM2-135M) |
|---|---|---|
| [v0.1](../../tree/v0.1) | schema automaton + vocabulary-trie masking, 40-task extraction benchmark | schema-valid **8% → 82%**, field accuracy 34% → 56%; found runaway numbers + fake dates |
| [v0.2](../../tree/v0.2) | bounded numbers, real calendar dates, ASCII-only digits | **100% valid**, field accuracy 62% |
| [v0.3](../../tree/v0.3) | copy-from-source bias (a failed idea, reported), 360M model, figures | 360M: **100% valid, 77% accurate** vs 55% / 70% prompt-only |

**Status: v0.3.**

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

## v0.3: copying, scale, and what's left

**Copy bias (didn't work).** Extraction should copy from the text, not invent. So while the model writes a string or number,
tokens that appear verbatim in the source get a fixed +3 logit bonus (chosen in advance, not tuned on the test set).

| SmolLM2-135M, bounded grammar | field accuracy | valid |
|---|---|---|
| without copy bias | **61.5%** | 100% |
| with copy bias | 53.5% | 98% |

It fixed what it was meant to (correct emails 2 → 5 of 10, phones 5 → 6) but dragged trailing punctuation into values
(`"city": "Bengaluru."`) and once kept copying until the token budget ran out. A blunt bonus helps exact-copy fields and hurts
everything else; a real version would bias only the *start* of a copy span, or work per field.

**Scale.** The same 40 tasks with SmolLM2-360M-Instruct:

| SmolLM2-360M | parses | matches schema | field accuracy | all fields right |
|---|---|---|---|---|
| prompt-only | 100% | 55% | 70.5% | 28% |
| **bounded grammar** | 100% | **100%** | **77.0%** | 28% |

The bigger model follows instructions much better on its own (55% valid vs 8%), but constraints still add 45 points of validity
and 6.5 points of accuracy, at no speed cost (9.2 vs 9.5 tok/s).

![Example](docs/example.png)

**What constraints can't do.** The example above is the honest picture: the bounded grammar stops the runaway, but the model still
pushes digits up to the cap, giving `"min_years": 5000000`. Valid JSON, wrong value. Masking guarantees *shape*; *content* still comes
from the model. The fix is schema-level ranges per field (`min_years ≤ 2 digits`), which this automaton design makes easy.

## Reproduce

```bash
python -m jsonguard.evaluate free,constrained results_v01.json HuggingFaceTB/SmolLM2-135M-Instruct
python -m jsonguard.evaluate bounded results_v02.json HuggingFaceTB/SmolLM2-135M-Instruct
python -m jsonguard.evaluate free,bounded results_v03_360m.json HuggingFaceTB/SmolLM2-360M-Instruct
python -m jsonguard.viz
pytest -q
```
