"""JSON logging restricted to an allowlist of event names and identifier formats (SR-1).

A record emits a static event name and known fields whose values match a strict format.
Exceptions are reduced to their type, because messages can quote call content. Lowercase
words in an event or error code cannot be told apart from a name by format alone, so those
two values must come from constants in the code, never from call data.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from uuid import UUID

_EVENT = re.compile(r"^[a-z0-9_.]{1,100}$")
_CODE = re.compile(r"^[a-z0-9_.]{1,200}$")
# Separators can split a phone number, so digits are counted across the whole value.
_MAX_DIGITS = 4
_UUID_FIELDS = ("call_id", "tenant_id")
_NUMERIC_FIELDS = ("job_id", "duration_ms", "attempt", "count")
# Below the shortest national phone number, so a phone passed as a number is dropped.
_NUMERIC_LIMIT = 1_000_000_000


def _few_digits(value: str) -> bool:
    return sum(character.isdigit() for character in value) <= _MAX_DIGITS


def is_error_code(value: str) -> bool:
    return _CODE.fullmatch(value) is not None and _few_digits(value)


def _is_event(value: str) -> bool:
    return _EVENT.fullmatch(value) is not None and _few_digits(value)


def _uuid_or_none(value: object) -> str | None:
    try:
        return str(UUID(str(value)))
    except ValueError:
        return None


def _number_or_none(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return value if abs(value) < _NUMERIC_LIMIT else None


class SafeJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = record.msg if isinstance(record.msg, str) else ""
        entry: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": message if _is_event(message) else "invalid_event",
        }
        fields = record.__dict__
        cleaned: dict[str, object | None] = {}
        cleaned.update({f: _uuid_or_none(fields[f]) for f in _UUID_FIELDS if f in fields})
        cleaned.update({f: _number_or_none(fields[f]) for f in _NUMERIC_FIELDS if f in fields})
        code = fields.get("error_code")
        if isinstance(code, str) and is_error_code(code):
            cleaned["error_code"] = code
        entry.update({key: value for key, value in cleaned.items() if value is not None})
        if record.exc_info and record.exc_info[0] is not None:
            entry["exception_type"] = record.exc_info[0].__name__
        return json.dumps(entry, ensure_ascii=False)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(SafeJsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
