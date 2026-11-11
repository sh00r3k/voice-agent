"""Speech rules of a service call: no offers, and recognising a request to stop calling."""

from __future__ import annotations

import re
from collections.abc import Callable

# Matches a whole sentence's intent, so one hit removes that sentence only.
_OFFER = re.compile(
    r"акци[яиюей]|скидк|спецпредложен|специальное предложение|распродаж|бонус|промокод"
    r"|предлагаем|хотите (?:также |ещё |еще )?(?:попробовать|приобрести|купить|заказать)"
    r"|рекоменду(?:ем|ю) (?:вам )?(?:также|ещё|еще|попробовать)|выгодн",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[^.!?…]+[.!?…]*\s*")
_OPT_OUT = re.compile(
    r"(?:больше |хватит |прекратите |перестаньте )?не звони(?:те|ть)\b"
    r"|(?:хватит|прекратите|перестаньте) (?:мне |нам )?звонить"
    r"|(?:удалите|уберите) (?:мой |наш )?номер"
    r"|(?:удалите|уберите) (?:меня|нас)\b"
    r"|не (?:нужно|надо) (?:мне |нам )?больше (?:мне |нам )?звонить"
    r"|не (?:нужно|надо) (?:мне|нам) звонить"
    r"|не беспокойте\b"
    r"|не хочу,? чтобы (?:вы |мне |нам )*звонили"
    r"|отпишите",
    re.IGNORECASE,
)


def strip_offers(draft: str) -> str:
    """Drop every sentence that offers a service or promotion."""
    return "".join(m.group() for m in _SENTENCE.finditer(draft) if not _OFFER.search(m.group()))


def service_call_guard(inner: Callable[[str], str]) -> Callable[[str], str]:
    """Wrap the pipeline guardrail for service calls: offers go before any other check."""

    def guard(fragment: str) -> str:
        cleaned = strip_offers(fragment)
        return inner(cleaned) if cleaned.strip() else ""

    return guard


def is_opt_out(utterance: str) -> bool:
    return _OPT_OUT.search(utterance) is not None
