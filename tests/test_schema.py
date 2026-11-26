import json
from pathlib import Path

from jsonguard.schema import SCHEMAS, Automaton, parse_loose, validate

ROOT = Path(__file__).resolve().parents[1]
TASKS = [json.loads(l) for l in (ROOT / "data" / "tasks.jsonl").read_text().splitlines() if l.strip()]


def test_gold_answers_are_valid_and_accepted_by_the_automaton():
    for t in TASKS:
        schema = SCHEMAS[t["schema"]]
        assert validate(t["gold"], schema) == []
        a = Automaton.for_schema(schema)
        assert Automaton.is_done(a.feed(a.start(), json.dumps(t["gold"], ensure_ascii=False)))


def test_automaton_rejects_bad_documents():
    a = Automaton.for_schema(SCHEMAS["job"])
    for bad in ('{"city"', '{"title": 5', '{"title": "x", "city": "y", "employment": "remote"',
                '{"title": "x", "city": "y", "employment": "contract", "remote": maybe'):
        assert a.feed(a.start(), bad) is None, bad


def test_validator_and_loose_parser():
    assert parse_loose('```json\n{"a": 1}\n```') == {"a": 1}
    errs = validate({"name": "x", "price": "$5", "currency": "USD", "in_stock": True}, SCHEMAS["product"])
    assert "missing rating" in errs and any(e.startswith("bad price") for e in errs)
