"""Table-driven Russian fragment splitter for a streaming model reply.

A dot after a listed abbreviation is not a boundary. "10.30" has no space after its dot, so a
time never splits. The first fragment is released early, at a clause or at the token ceiling,
to keep the time to first audio low.
"""

from __future__ import annotations

import re

from core.guardrail.engine import protected_spans

_ABBREVIATIONS = frozenset(
    {"ул", "д", "кв", "руб", "тел", "г", "см", "стр", "им", "пр", "пер", "наб", "корп", "оф",
     "мин", "сек", "ч", "т", "е", "п", "др", "тыс", "млн", "коп", "обл", "р"}
)  # fmt: skip
_BOUNDARY = re.compile(r"[.!?…]+[\"»)]*\s")
_CLAUSE = re.compile(r"[,;:—]\s")
_ADDRESS_TAIL = re.compile(r"\s*(?:д\.|дом\b|кв\.|корп|стр\.)", re.IGNORECASE)
_TOKEN = re.compile(r"\S+\s+")
_LOOKAHEAD = 12
_SEAM_TOKENS = 3  # Words past the ceiling to read before cutting: a claim may span the cut.
_MIN_CLAUSE_TOKENS = 3
FIRST_FRAGMENT_TOKENS = 10


def _span_across(text: str, cut: int) -> int | None:
    """End of a protected phrase the cut would split in two, or None if the cut is clean."""
    ends = [end for start, end in protected_spans(text) if start < cut < end]
    return max(ends) if ends else None


def _ends_with_abbreviation(text: str) -> bool:
    match = re.search(r"([а-яёА-ЯЁ]+)\.$", text)
    return match is not None and match.group(1).lower() in _ABBREVIATIONS


class FragmentSplitter:
    """Feed model chunks, get complete fragments. `flush` releases the remainder."""

    def __init__(self) -> None:
        self._buffer = ""
        self._released_any = False

    def feed(self, chunk: str) -> list[str]:
        self._buffer += chunk
        fragments: list[str] = []
        while (cut := self._next_cut()) is not None:
            fragments.append(self._take(cut))
        return fragments

    def flush(self) -> list[str]:
        rest = self._buffer.strip()
        self._buffer = ""
        self._released_any = self._released_any or bool(rest)
        return [rest] if rest else []

    def _take(self, cut: int) -> str:
        fragment, self._buffer = self._buffer[:cut].strip(), self._buffer[cut:].lstrip()
        self._released_any = True
        return fragment

    def _next_cut(self) -> int | None:
        for match in _BOUNDARY.finditer(self._buffer):
            end = match.end()
            if not _ends_with_abbreviation(self._buffer[: end].rstrip()):
                return end
        if self._released_any:
            return None
        return self._first_fragment_cut()

    def _first_fragment_cut(self) -> int | None:
        for match in _CLAUSE.finditer(self._buffer):
            head = self._buffer[: match.end()]
            tail = self._buffer[match.end() :]
            if len(tail) < _LOOKAHEAD:
                return None
            if (
                len(head.split()) >= _MIN_CLAUSE_TOKENS
                and not _ADDRESS_TAIL.match(tail)
                and _span_across(self._buffer, match.end()) is None
            ):
                return match.end()
        tokens = list(_TOKEN.finditer(self._buffer))
        if len(tokens) < FIRST_FRAGMENT_TOKENS + _SEAM_TOKENS:
            return None
        index = FIRST_FRAGMENT_TOKENS - 1
        while True:
            # A number must stay with its unit, or "3 | 500 рублей" reaches the check in halves.
            while index + 1 < len(tokens) and tokens[index].group(0).strip().isdigit():
                index += 1
            cut = tokens[index].end()
            span_end = _span_across(self._buffer, cut)
            if span_end is None:
                return cut
            index = next((i for i, t in enumerate(tokens) if t.end() >= span_end), -1)
            if index < 0:
                return None  # The phrase has not arrived in full: wait for more tokens.
