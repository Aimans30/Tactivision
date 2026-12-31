"""Check that the numbers in an answer appear in the data the tools returned.

This catches invented or self-calculated figures. It cannot tell whether a real number is
attached to the right player or measure, and it does not check numbers written as words.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

# A number not glued to a preceding letter, so "T20" and "IT20" are names, not figures.
_NUMBER = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(\s*(?:%|percent))?")
_CATEGORIES = re.compile(r"\b(?:4|6|50|100)s\b")
_LIST_MARKER = re.compile(r"(?m)^\s*(?:\d{1,2}[.)]|#+)\s+")


def numbers_in(value: Any) -> Iterable[float]:
    """Every figure in a tool result. Identifier fields are not figures."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        yield abs(float(value))
    elif isinstance(value, dict):
        for key, item in value.items():
            if not str(key).endswith("_id"):
                yield from numbers_in(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from numbers_in(item)
    else:
        for match in _NUMBER.finditer(str(value)):
            yield float(match.group(1).replace(",", ""))


def unsupported(answer: str, data: Any, question: str = "") -> list[str]:
    """Figures in ``answer`` that are not in ``data`` or ``question``, allowing for rounding."""
    known = list(numbers_in(data)) + list(numbers_in(question))
    text = _LIST_MARKER.sub("", _CATEGORIES.sub("", answer))
    missing = []
    for match in _NUMBER.finditer(text):
        literal = match.group(1).replace(",", "")
        number = float(literal)
        decimals = len(literal.partition(".")[2])
        tolerance = 0.5 * 10**-decimals + 1e-9
        # "5.7%" may be a probability of 0.057 in the data.
        scales = (1, 100) if match.group(2) else (1,)
        if not any(abs(value * s - number) <= tolerance for value in known for s in scales):
            missing.append(match.group(1))
    return list(dict.fromkeys(missing))
