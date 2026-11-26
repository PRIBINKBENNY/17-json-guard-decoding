"""Extraction benchmark:  python -m jsonguard.evaluate [model ...]  ->  docs/results.json

For every text the model must return the schema's fields as JSON. We compare:
  prompt-only    free generation, then what apps usually do (strip fences, json.loads, validate)
  constrained    same prompt, decoding masked by the schema automaton
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch

from .decode import Guide, VocabTrie, generate
from .schema import SCHEMAS, Automaton, parse_loose, validate

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"]


def load_tasks():
    return [json.loads(l) for l in (ROOT / "data" / "tasks.jsonl").read_text().splitlines() if l.strip()]


def describe(schema: dict) -> str:
    parts = []
    for k, t in schema.items():
        parts.append(f'"{k}": ' + (" | ".join(json.dumps(o) for o in t) if isinstance(t, list) else
                                    {"date": "string (YYYY-MM-DD)"}.get(t, t)))
    return "{" + ", ".join(parts) + "}"


def prompt_for(tok, task) -> list[int]:
    schema = SCHEMAS[task["schema"]]
    msg = (f"Extract the information from the text as JSON with exactly these keys and types:\n{describe(schema)}\n"
           f"Reply with the JSON object only.\n\nText: {task['text']}")
    return tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, tokenize=True,
                                   return_dict=False)


def _norm(v):
    if isinstance(v, str):
        return re.sub(r"[^a-z0-9@.+]", "", v.lower())
    if isinstance(v, float):
        return round(v, 2)
    return v


def field_scores(pred, gold) -> dict[str, bool]:
    return {k: isinstance(pred, dict) and k in pred and _norm(pred[k]) == _norm(g) and
            type(pred[k]) is not bool or (isinstance(pred, dict) and pred.get(k) is g)
            for k, g in gold.items()}


def score(pred_text: str, schema: dict, gold: dict) -> dict:
    try:
        obj = parse_loose(pred_text)
        parsed = True
    except Exception:
        obj, parsed = None, False
    errs = validate(obj, schema) if parsed else ["unparseable"]
    fs = field_scores(obj, gold) if parsed else {k: False for k in gold}
    return {"parsed": parsed, "schema_valid": not errs, "errors": errs, "fields": fs,
            "field_acc": sum(fs.values()) / len(fs), "exact": all(fs.values())}


MODES = ["free", "constrained"]


def run(models=None, modes=None, out_name="results.json") -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    tasks = load_tasks()
    results = {}
    for name in models or MODELS:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
        trie = VocabTrie(tok)
        guides = {k: Guide(Automaton.for_schema(s), trie) for k, s in SCHEMAS.items()}
        guides.update({k + ":bounded": Guide(Automaton.for_schema(s, bounded=True), trie) for k, s in SCHEMAS.items()})
        rows = []
        for i, t in enumerate(tasks):
            ids = prompt_for(tok, t)
            schema = SCHEMAS[t["schema"]]
            row = {"i": i, "schema": t["schema"]}
            for mode in modes or MODES:
                g = make_generation(mode, model, tok, ids, t, guides)
                row[mode] = {**score(g.text, schema, t["gold"]), "text": g.text, "tokens": g.tokens,
                             "tok_s": g.tokens / g.seconds, "mask_ms_per_tok": g.mask_ms / max(1, g.tokens)}
            rows.append(row)
            print(f"{name.split('/')[-1]:22s} #{i:2d} {t['schema']:8s} " + " | ".join(
                f"{m}: valid={row[m]['schema_valid']!s:5} acc={row[m]['field_acc']:.2f}" for m in modes or MODES), flush=True)
        results[name] = {"rows": rows, "trie_tokens": trie.n}
    (ROOT / "docs" / out_name).write_text(json.dumps(results, indent=1, ensure_ascii=False))
    return results


def make_generation(mode, model, tok, ids, task, guides):
    if mode == "free":
        return generate(model, tok, ids)
    if mode == "constrained":
        return generate(model, tok, ids, guide=guides[task["schema"]])
    if mode == "bounded":
        return generate(model, tok, ids, guide=guides[task["schema"] + ":bounded"])
    if mode == "bounded+copy":
        return generate(model, tok, ids, guide=guides[task["schema"] + ":bounded"], copy_from=task["text"])
    raise ValueError(mode)


def summary(results: dict) -> str:
    lines = ["| model | decoding | parses | schema-valid | field accuracy | all fields right | tokens | tok/s |",
             "|---|---|---|---|---|---|---|---|"]
    for name, d in results.items():
        rows = d["rows"]
        n = len(rows)
        for mode in [k for k in rows[0] if k not in ("i", "schema")]:
            lines.append(f"| {name.split('/')[-1]} | {mode} | "
                         f"{sum(r[mode]['parsed'] for r in rows) / n:.0%} | {sum(r[mode]['schema_valid'] for r in rows) / n:.0%} | "
                         f"{sum(r[mode]['field_acc'] for r in rows) / n:.1%} | {sum(r[mode]['exact'] for r in rows) / n:.0%} | "
                         f"{sum(r[mode]['tokens'] for r in rows) / n:.0f} | {sum(r[mode]['tok_s'] for r in rows) / n:.1f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    modes = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else "results.json"
    models = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    print(summary(run(models, modes, out)))
