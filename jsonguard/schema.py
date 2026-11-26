"""A JSON-schema subset, a strict validator, and a character-level automaton that accepts exactly the
JSON documents matching a schema (in canonical layout: `{"a": 1, "b": "x"}`).

Supported field types: string, integer, number, boolean, enum (of strings), date (YYYY-MM-DD string).
The automaton is what makes constrained decoding possible: at every step we only let the model pick
tokens whose characters keep the automaton alive.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

SCHEMAS: dict[str, dict] = {
    "job": {"title": "string", "city": "string",
            "employment": ["full-time", "part-time", "contract", "internship"], "remote": "boolean",
            "min_years": "integer"},
    "product": {"name": "string", "price": "number", "currency": ["USD", "EUR", "GBP", "INR"], "in_stock": "boolean",
                "rating": "number"},
    "contact": {"name": "string", "company": "string", "email": "string", "phone": "string", "role": "string"},
    "event": {"name": "string", "date": "date", "city": "string", "free": "boolean", "capacity": "integer"},
}

DIGITS = frozenset("0123456789")  # str.isdigit() also accepts "²", "٣" ... which JSON does not
_DATE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")


def validate(obj, schema: dict) -> list[str]:
    """Problems with `obj` against `schema` (empty list = valid)."""
    if not isinstance(obj, dict):
        return ["not an object"]
    errs = [f"missing {k}" for k in schema if k not in obj] + [f"extra {k}" for k in obj if k not in schema]
    for k, t in schema.items():
        if k not in obj:
            continue
        v = obj[k]
        ok = {
            "string": isinstance(v, str),
            "integer": isinstance(v, int) and not isinstance(v, bool),
            "number": isinstance(v, (int, float)) and not isinstance(v, bool),
            "boolean": isinstance(v, bool),
            "date": isinstance(v, str) and bool(_DATE.match(v)),
        }.get(t) if isinstance(t, str) else (v in t)
        if not ok:
            errs.append(f"bad {k}: {v!r}")
    return errs


def parse_loose(text: str):
    """What a typical app does with free-form model output: strip code fences, take the first {...} block."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        raise ValueError("no JSON object found")
    return json.loads(m.group(0))


# ---- automaton -----------------------------------------------------------------
# A state is a small immutable tuple, so allowed-token sets can be memoised per state.
#   ("lit", i, pos)            inside the fixed text before field i's value (or the closing "}" when i == n)
#   ("str", i)                 inside a free string value of field i
#   ("esc", i)                 just after a backslash inside a string
#   ("int", i, phase)          integer: phase 0 start, 1 after '-', 2 digits (non-zero lead), 3 single 0
#   ("num", i, phase)          number: as int plus 4 after '.', 5 fraction digits
#   ("enum", i, prefix)        inside an enum value, prefix of characters typed so far (incl. opening quote)
#   ("bool", i, prefix)        typing true/false
#   ("date", i, pos)           typing "YYYY-MM-DD" (pos counts characters incl. quotes)
#   ("done",)                  the closing brace has been emitted


def _date_digit_ok(pos: int, prev: str, ch: str) -> bool:
    """pos indexes '"YYYY-MM-DD"'; prev holds the digits typed so far (year+month+day)."""
    d = int(ch)
    if pos == 1:
        return ch in "12"  # years 1000-2999
    if pos in (2, 3, 4):
        return True
    if pos == 6:
        return ch in "01"
    if pos == 7:
        return (prev[-1] == "0" and d >= 1) or (prev[-1] == "1" and d <= 2)
    if pos == 9:
        return ch in "0123"
    if pos == 10:
        return (prev[-1] == "0" and d >= 1) or prev[-1] in "12" or (prev[-1] == "3" and d <= 1)
    return True


@dataclass(frozen=True)
class Automaton:
    fields: tuple  # ((name, type), ...)
    bounded: bool = False  # v0.3: cap digit counts and only allow real calendar dates
    max_int_digits: int = 7
    max_frac_digits: int = 2

    @classmethod
    def for_schema(cls, schema: dict, bounded: bool = False) -> "Automaton":
        return cls(tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in schema.items()), bounded)

    def lit(self, i: int) -> str:
        """Fixed text that precedes field i's value; for i == n it's the closing brace."""
        if i == len(self.fields):
            return "}"
        name = self.fields[i][0]
        return ("{" if i == 0 else ", ") + json.dumps(name) + ": "

    def start(self):
        return ("lit", 0, 0)

    def _value_start(self, i: int):
        t = self.fields[i][1]
        if isinstance(t, tuple):
            return ("enum", i, "")
        return {"string": ("strq", i), "integer": ("int", i, 0), "number": ("num", i, 0),
                "boolean": ("bool", i, ""), "date": ("date", i, 0)}[t]

    def _after_value(self, i: int, ch: str):
        """The value of field i is complete; feed ch as the first char of what follows."""
        return self.step(("lit", i + 1, 0), ch)

    def step(self, s, ch: str):
        """Next state after reading ch, or None if ch is not allowed here."""
        kind = s[0]
        if kind == "lit":
            _, i, pos = s
            text = self.lit(i)
            if ch != text[pos]:
                return None
            pos += 1
            if pos < len(text):
                return ("lit", i, pos)
            return ("done",) if i == len(self.fields) else self._value_start(i)
        if kind == "strq":
            return ("str", s[1]) if ch == '"' else None
        if kind == "str":
            if ch == '"':
                return ("strend", s[1])
            if ch == "\\":
                return ("esc", s[1])
            return None if ord(ch) < 0x20 or ch == "\n" else ("str", s[1])
        if kind == "strend":
            return self._after_value(s[1], ch)
        if kind == "esc":
            return ("str", s[1]) if ch in '"\\/bfnrt' else None
        if kind in ("int", "num") and self.bounded:
            return self._step_bounded_number(s, ch)
        if kind in ("int", "num"):
            _, i, ph = s
            if ph == 0:
                return (kind, i, 1) if ch == "-" else (kind, i, 3) if ch == "0" else (kind, i, 2) if (ch in DIGITS) else None
            if ph == 1:
                return (kind, i, 3) if ch == "0" else (kind, i, 2) if (ch in DIGITS) else None
            if ph in (2, 3):
                if ph == 2 and (ch in DIGITS):
                    return (kind, i, 2)
                if kind == "num" and ch == ".":
                    return (kind, i, 4)
                return self._after_value(i, ch)
            if ph == 4:
                return (kind, i, 5) if (ch in DIGITS) else None
            if ph == 5:
                return (kind, i, 5) if (ch in DIGITS) else self._after_value(i, ch)
        if kind == "enum":
            _, i, pre = s
            opts = [json.dumps(o) for o in self.fields[i][1]]
            if pre in opts:  # finished one option
                return self._after_value(i, ch)
            nxt = pre + ch
            return ("enum", i, nxt) if any(o.startswith(nxt) for o in opts) else None
        if kind == "bool":
            _, i, pre = s
            if pre in ("true", "false"):
                return self._after_value(i, ch)
            nxt = pre + ch
            return ("bool", i, nxt) if "true".startswith(nxt) or "false".startswith(nxt) else None
        if kind == "date":
            _, i, pos = s[:3]
            if pos == 12:
                return self._after_value(i, ch)
            pattern = '"DDDD-DD-DD"'
            want = pattern[pos]
            ok = (ch in DIGITS) if want == "D" else ch == want
            if ok and self.bounded and want == "D":
                prev = s[3] if len(s) > 3 else ""
                ok = _date_digit_ok(pos, prev, ch)
            if not ok:
                return None
            if self.bounded:
                prev = (s[3] if len(s) > 3 else "") + ch
                return ("date", i, pos + 1, prev)
            return ("date", i, pos + 1)
        if kind == "done":
            return None
        raise ValueError(s)

    def _step_bounded_number(self, s, ch):
        """Like the plain number grammar, but with at most max_int_digits integer and max_frac_digits fraction digits."""
        kind, i, ph = s[0], s[1], s[2]
        n = s[3] if len(s) > 3 else 0
        if ph == 0:
            if ch == "-":
                return (kind, i, 1, 0)
            if ch == "0":
                return (kind, i, 3, 1)
            return (kind, i, 2, 1) if (ch in DIGITS) else None
        if ph == 1:
            return (kind, i, 3, 1) if ch == "0" else (kind, i, 2, 1) if (ch in DIGITS) else None
        if ph in (2, 3):
            if ph == 2 and (ch in DIGITS):
                return (kind, i, 2, n + 1) if n < self.max_int_digits else None
            if kind == "num" and ch == ".":
                return (kind, i, 4, 0)
            return self._after_value(i, ch)
        if ph == 4:
            return (kind, i, 5, 1) if (ch in DIGITS) else None
        if ph == 5:
            if (ch in DIGITS):
                return (kind, i, 5, n + 1) if n < self.max_frac_digits else None
            return self._after_value(i, ch)
        return None

    def feed(self, s, text: str):
        for ch in text:
            s = self.step(s, ch)
            if s is None:
                return None
        return s

    @staticmethod
    def is_done(s) -> bool:
        return s is not None and s[0] == "done"
