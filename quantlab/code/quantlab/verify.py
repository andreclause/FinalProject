"""
verify.py — check an explanation against the analysis it describes.

The explanation (from a template or a language model) is just text. Before anyone
sees it, three checks run:

  1. every number in the text must be one the analysis contains, written in one of
     the ways fmt.py allows;
  2. no forbidden language ("proves", "guarantee", "you should buy"...);
  3. every warning in the analysis must appear in the text, word for word.

This is a guard against a model inventing or misquoting a figure. It does NOT prove
the explanation is wise or complete; it proves the numbers came from the analysis.
"""

import re

from . import fmt

NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?[%x]?")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# Names that contain digits but are not numbers: SEC form names.
NAMES = re.compile(r"\b(10-K|10-Q|8-K)(/A)?\b")

FORBIDDEN = [
    r"\bproves?\b", r"\bproven\b", r"\bguarantee[sd]?\b", r"\bcertain(ly)? (to|will)\b",
    r"\byou should (buy|sell|invest|hold)\b", r"\bI recommend\b", r"\bwe recommend\b",
    r"\bwill (outperform|beat the market|make money)\b",
    r"\brisk[- ]free (profit|money|gains?)\b",
    r"\bno bias\b", r"\bbias[- ]free\b",
]


def _leaves(node, strings, numbers):
    """Collect every string and number inside a nested dict/list."""
    if isinstance(node, dict):
        for item in node.values():
            _leaves(item, strings, numbers)
    elif isinstance(node, list):
        for item in node:
            _leaves(item, strings, numbers)
    elif isinstance(node, bool) or node is None:
        return
    elif isinstance(node, (int, float)):
        numbers.append(float(node))
    elif isinstance(node, str):
        strings.append(node)


def allowed_numbers(analysis: dict):
    """(set of allowed number strings, set of strings found in the analysis)."""
    strings, numbers = [], []
    _leaves(analysis, strings, numbers)
    allowed = set()
    for number in numbers:
        allowed |= fmt.renderings(number)
    for text in strings:
        for token in NUMBER.findall(DATE.sub(" ", text)):
            allowed.add(token)
    return allowed, strings


def verify_numbers(text: str, analysis: dict) -> dict:
    """Check every number and date in `text`. Returns {"checked", "matched",
    "unmatched": [...], "ok"}."""
    allowed, strings = allowed_numbers(analysis)
    known_dates = {d for s in strings for d in DATE.findall(s)}
    unmatched = [d for d in DATE.findall(text) if d not in known_dates]
    tokens = NUMBER.findall(NAMES.sub(" ", DATE.sub(" ", text)))
    for token in tokens:
        if token.rstrip(".,") not in allowed and token not in allowed:
            unmatched.append(token)
    checked = len(tokens) + len(DATE.findall(text))
    return {"checked": checked, "matched": checked - len(unmatched),
            "unmatched": unmatched, "ok": not unmatched}


def check_language(text: str) -> list:
    """Forbidden phrases found in `text` (an empty list is good)."""
    return [m.group(0) for pattern in FORBIDDEN
            for m in re.finditer(pattern, text, flags=re.IGNORECASE)]


def missing_warnings(text: str, analysis: dict) -> list:
    """Warning messages from the analysis that do not appear in `text`."""
    return [w["message"] for w in analysis["warnings"] if w["message"] not in text]


def verify_narrative(text: str, analysis: dict) -> dict:
    """All three checks at once. `ok` is True only if every one passes."""
    numbers = verify_numbers(text, analysis)
    language = check_language(text)
    missing = missing_warnings(text, analysis)
    return {"ok": numbers["ok"] and not language and not missing,
            "numbers": numbers, "forbidden": language, "missing_warnings": missing}
