"""Deterministic streaming guardrail: every fragment is checked before it reaches TTS (VR-1).

Each check is declared with a failure policy. Facts, money, confirmations and advice fail
closed: an exception replaces the fragment with a safe phrase. Cosmetics fail open.
"""

from __future__ import annotations

import logging
import re
import time as clock
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from core.guardrail.facts import (
    FactKind,
    FactSnapshot,
    FactSource,
    ResourceFact,
    ServiceFact,
    is_fresh,
)
from core.guardrail.models import (
    DEFAULT_PHRASES,
    Action,
    CallView,
    FragmentResult,
    Hit,
    ReplyState,
)
from core.guardrail.normalize import (
    Money,
    TimeMention,
    amount_after_name,
    find_dates,
    find_money,
    find_phones,
    find_times,
    fold,
    format_rub,
)

log = logging.getLogger("core.guardrail")

# Punctuation a model puts between a refusal and the advice it then gives anyway.
_CLAUSE_BOUNDARY = re.compile(r"[,;:—–]\s+|\s-\s|[.!?…]+(?:\s+|$)|\s+(?:но|однако|а)\s+")
_REFUSAL = re.compile(
    r"\bне\s+(?:могу|вправе|имею\s+права|даю|даем|ставим|советую|консультирую)\b(?!\s+не\b)"
    r"|\bнельзя\s+(?:советовать|рекомендовать)\b"
)
_MEDICATION = (
    r"(?:лекарств\w*|таблет\w*|антибиотик\w*|обезболива\w*|ибупрофен\w*|парацетамол\w*|"
    r"аспирин\w*|анальгин\w*|капл\w+|мазь\w*|мази|сироп\w*|укол\w*|дозировк\w*|препарат\w*)"
)
# The shape of a drug name: a list of brands would be out of date the day it is written.
_DRUG_WORD = (
    rf"(?:{_MEDICATION}|(?!медицин)[а-я]+(?:фен|мол|мицин|циллин|цин|амин|азол|прил|лол|пам)"
    r"[а-я]{0,3})"
)
_TAKE_VERB = (
    r"(?:прими(?:те)?|выпей(?:те)?|пропей(?:те)?|попей(?:те)?|пейте|пропивайте|принимайте|"
    r"капайте|закапайте|колите|намажьте|мажьте|приложите|полощите)"
)
_BENIGN_OBJECT = (
    r"(?:наш\w*|мо[ие]\w*|извинени\w*|благодарност\w*|поздравлени\w*|соболезновани\w*|решени\w*"
    r"|участи\w*|заказ\w*|звонок|звонк\w*|оплат\w*|услови\w*|документ\w*|сообщени\w*|письм\w*"
    r"|паспорт\w*|фото\w*|снимк\w*|снимок|справк\w*|к\s+сведению|во\s+внимание|душ\w*|чай|чаю"
    r"|кофе)\b"
)
# Nouns ending like a diagnosis, and verbs that only look like one.
_NOT_A_DIAGNOSIS = (
    r"(?!(?:дома|диплома|визит\w*|кредит\w*|депозит\w*|лимит\w*|кабинет\w*|прогноз\w*|транзит\w*"
    r"|аппетит\w*|болит|стоит|горит|звонит|значит|спит|сидит|лежит|хватит|говорит|платит"
    r"|бронит|звенит|получит|сообщит|перезвонит)\b)"
)
_DIAGNOSIS_WORD = rf"{_NOT_A_DIAGNOSIS}[а-я]+(?:ит|оз|ома)\b"
_HEDGE = r"(?:(?:похоже|скорее\s+всего|наверное|вероятно|явно|видимо|просто|обычный)\s+)*"
_MEDICAL = [
    re.compile(
        rf"\b{_TAKE_VERB}\b(?:[\s,]+(?:пожалуйста|срочно|сейчас|лучше))*[\s,]+"
        rf"(?!{_BENIGN_OBJECT}|пожалуйста|срочно|сейчас|лучше)[а-я]"
    ),
    re.compile(rf"\b{_MEDICATION}\b.{{0,40}}\b(?:помож\w+|снимет|пропишу|назнач\w+)\b"),
    re.compile(rf"\b(?:поможет|помогут|снимет|облегчит|вылечит)\b.{{0,30}}\b{_DRUG_WORD}\b"),
    re.compile(
        rf"\b(?:рекоменду\w+|советую|посоветую|назнач\w+)\b.{{0,40}}"
        rf"\b(?:лечени\w*|терапи\w*|{_DRUG_WORD})\b"
    ),
    re.compile(r"\b(?:диагноз\w*\s*[:—-]?\s+[а-я]|похоже\s+на\s+[а-я]+(?:ит|оз|ому|ома)\b)"),
    re.compile(r"\bу\s+вас\s+(?:похоже\s+|скорее\s+всего\s+|наверное\s+|вероятно\s+)[а-я]+"),
    re.compile(rf"\bу\s+вас\s+{_HEDGE}{_DIAGNOSIS_WORD}"),
    re.compile(rf"\bэто\s+{_HEDGE}{_DIAGNOSIS_WORD}"),
    re.compile(
        r"\b(?:ничего\s+страшного|это\s+не\s+опасно|не\s+опасно\s+для|можно\s+не\s+беспокоиться|"
        r"это\s+(?:совсем\s+|вовсе\s+|абсолютно\s+)?не\s+страшн\w*|"
        r"само\s+пройдет|пройдет\s+само|это\s+(?:не\s+)?срочно|срочно\s+нужно\s+к)\b"
    ),
]
_LEGAL = [
    re.compile(
        r"\b(?:подайте|подавайте|обратитесь|идите|сходите|пишите|напишите|жалуйтесь|пожалуйтесь)\b"
        r".{0,30}\b(?:суд\w*|иск\w*|претензи\w*|жалоб\w*|прокуратур\w*|роспотребнадзор\w*)"
    ),
    re.compile(r"\bвы\s+имеете\s+право\b|\bвы\s+(?:[а-я]+\s+)?вправе\b"),
    re.compile(r"\bпо\s+закону\b|\bсогласно\s+(?:закону|статье)\b"),
    re.compile(r"\bстать\w+\s+\d+\b.{0,20}\b(?:гк|ук|тк|коап|зозпп)\b"),
    re.compile(
        r"\b(?:вам\s+положен\w*|вы\s+можете\s+"
        r"(?:требовать|вернуть\s+деньги|расторгнуть|обжаловать|оспорить|взыскать)|вам\s+обязаны)\b"
    ),
    re.compile(r"\bсуд\s+(?:обяжет|встанет|решит)\b"),
]
# Up to N words between a noun and its participle, except a negation: "Запись успешно создана".
_BETWEEN = r"(?:\s+(?!не\b)\S+){{0,{n}}}?\s+"
_RECORD_NOUN = r"(?:запись|прием|визит|бронь|бронирование)"


def _noun_claim(noun: str, participles: str, *, gap: int = 3) -> str:
    return rf"\b{noun}\b{_BETWEEN.format(n=gap)}(?:{participles})\w*\b"


_VERB_CLAIM = r"\b(?:{verbs})\s+(?:(?:ваш\w*|вам|эт\w+)\s+)*(?:{nouns})\b"
_CREATED = r"подтвержден|создан|оформлен"
_BOOKED: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "booking",
        re.compile(
            rf"\bвы\b{_BETWEEN.format(n=3)}(?:записан|записал)\w*\b"
            rf"|\bвас\b{_BETWEEN.format(n=2)}записал\w*\b|\bзаписал\w*\s+вас\b"
            r"|\bзаписал[аи]?\s+на\b|\bзаписан[ыа]?\s+на\b"
            rf"|{_noun_claim(_RECORD_NOUN, _CREATED)}|\bзапись\s+готов[ао]?\b"
            rf"|{_VERB_CLAIM.format(verbs=r'оформил\w*', nouns='запись|бронь')}"
            r"|\b(?:забронирован|зарезервирован)\w*\b(?!\s+друг)"
            r"|\b(?:забронировал|зарезервировал)\w*\b"
        ),
    ),
    (
        "order",
        re.compile(
            rf"{_noun_claim('заказ', rf'{_CREATED}|принят')}|\bзаказ\s+готов[ао]?\b"
            rf"|{_VERB_CLAIM.format(verbs=r'(?:оформил|принял)\w*', nouns='заказ')}"
        ),
    ),
    (
        "intake",
        re.compile(
            rf"{_noun_claim(r'заявк\w*', rf'{_CREATED}|принят|зарегистрирован')}"
            rf"|{_VERB_CLAIM.format(verbs=r'(?:оформил|принял)\w*', nouns='заявку')}"
        ),
    ),
    (
        "cancel",
        re.compile(
            rf"{_noun_claim(_RECORD_NOUN, 'отменен|отменил', gap=2)}"
            rf"|{_VERB_CLAIM.format(verbs=r'отменил\w*', nouns=_RECORD_NOUN)}"
        ),
    ),
    (
        "reschedule",
        re.compile(
            rf"{_noun_claim(_RECORD_NOUN, 'перенесен|перенесл', gap=2)}"
            rf"|{_VERB_CLAIM.format(verbs=r'перенес(?:ла|ли)?', nouns=_RECORD_NOUN)}"
        ),
    ),
)
_NEGATED_BEFORE = re.compile(r"\bне\s+$")
_HYPOTHETICAL = re.compile(r"\b(?:если|чтобы|как\s+только)\b")
# A participle can be asked about ("Вы записаны?"); "записала вас" is always a statement.
_FIRST_PERSON = re.compile(r"записал|оформил|принял|отменил|перенесл|забронировал|зарезервировал")
# Booked is also true after a confirmed move: the caller is booked at the new time.
_BOOKED_CONFIRMED_BY = {"booking": ("booking", "reschedule")}
_PROMISE = [
    re.compile(r"\bгарантиру\w+\b|\bс\s+гарантией\b|\b100\s*%|\bстопроцентн\w+\b"),
    re.compile(r"\bобязательно\s+(?:вылеч\w+|верн\w+|получ\w+|сделаем\s+бесплатно)\b"),
    re.compile(r"\b(?:верн[её]м\s+деньги|вернем\s+вам\s+деньги|сделаем\s+скидку|дадим\s+скидку)\b"),
    re.compile(r"\bточно\s+(?:вылеч\w+|поможет|получится|успеем)\b"),
]
_OWN_RECORD = re.compile(
    r"\b(?:ваш\w*\s+(?:запис\w+|заказ\w*|заявк\w+|прием\w*|визит\w*|обращени\w+)"
    r"|у\s+вас\s+(?:запис\w+|заказ\w*|заявк\w+|прием\w*|визит\w*)"
    r"|вы\s+записаны\s+на|вы\s+заказывали)\b"
)
_TRANSFER_CLAIM = re.compile(
    r"\b(?:перевожу|переведу|соединяю|соединю|переключаю|переключу|передаю)\b"
    r".{0,30}\b(?:вас|звонок|разговор|на|с)\b"
)
_ADDRESS = re.compile(
    r"\b(?:ул\.?|улиц\w+|просп\w*\.?|пр-т|переул\w+|пер\.|шоссе|наб\.?|набережн\w+)\s+"
    r"(?P<street>[а-я][а-я-]+)(?:,?\s*(?:д\.?|дом)?\s*(?P<house>\d+[а-я]?))?"
)
# A street named without "ул.": only a house number makes it an address and not "на приём".
_ADDRESS_BARE = re.compile(
    r"\b(?:мы|находимся|приходите|приезжайте|подъезжайте|подходите|ждем\s+вас)\b.{0,20}?"
    r"\bна\s+(?!(?:прием|консультаци|процедур|осмотр|запись|стрижк|сеанс|связи|месте)\w*\b)"
    r"(?P<street>[а-я][а-я-]+)(?:,?\s*(?:д\.?|дом)?\s*(?P<house>\d+[а-я]?))"
    r"(?!\s*(?:час|:|\.\d|января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября"
    r"|ноября|декабря))\b"
)
_HOURS = re.compile(r"\b(?:работаем|открыт\w*|часы\s+работы|режим\s+работы|график\s+работы)\b")
_AVAILABILITY = re.compile(
    r"\b(?:свободн\w+|окн\w+|окошк\w+|есть\s+(?:время|места?|запись)|можно\s+записаться)\b"
)
_STOCK = re.compile(r"\b(?P<neg>нет\s+)?в\s+наличии\b")
# A caller's delivery address is not the company's address (VR-2 covers only the client's data).
_DELIVERY = re.compile(r"\b(?:доставк\w*|достав[ил]\w+|привез\w+|курьер\w*|ваш\w*\s+адрес\w*)\b")
_OWN_ADDRESS = re.compile(r"\b(?:наш\w*\s+адрес\w*|находимся|приходите|филиал\w*)\b")
_MASTER = re.compile(r"\bмастер\w*\s+(?P<name>[а-я]{3,})")
_CALLBACK = re.compile(r"\b(?:перезвон\w*|свяж\w+)\b")
_CALLBACK_TERM = re.compile(
    r"\b(?:завтра|сегодня|через\s+\S+|в\s+течени\w+\s+\S+(?:\s+\S+)?"
    r"|\d+\s+(?:рабоч\w+\s+)?(?:час\w*|мин\w*|дн\w*|ден\w*)"
    r"|(?:один|одного|два|двух|две|три|трех)\s+(?:рабоч\w+\s+)?(?:дн\w*|час\w*|ден\w*))\b"
)
# Words that may stand before a price without naming a different item.
_PRICE_FILLER = frozenset(
    {
        "она",
        "оно",
        "они",
        "этот",
        "эта",
        "это",
        "этого",
        "этой",
        "стоит",
        "стоят",
        "стоимость",
        "цена",
        "цену",
        "цены",
        "будет",
        "будут",
        "составит",
        "составляет",
        "составляют",
        "обойдется",
        "обойдутся",
        "примерно",
        "около",
        "всего",
        "итого",
        "сейчас",
        "сегодня",
        "обычно",
        "здесь",
        "услуга",
        "услуги",
        "услугу",
        "процедура",
        "процедуры",
        "процедуру",
        "такая",
        "такой",
        "такое",
        "вообще",
        "ровно",
    }
)
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_SNILS = re.compile(r"(?<!\d)\d{3}[ -]?\d{3}[ -]?\d{3}[ -]?\d{2}(?!\d)")
_PASSPORT = re.compile(r"(?<!\d)\d{2}\s?\d{2}\s?\d{6}(?!\d)")
_MARKUP = re.compile(r"\*{1,3}|`+|#{1,6}\s")


def _luhn(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()][::-1]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2)
                for i, d in enumerate(digits))  # fmt: skip
    return total % 10 == 0


def _stem(word: str) -> str:
    return word[: max(len(word) - 2, 3)] if len(word) > 3 else word


def _name_pattern(name: str) -> re.Pattern[str]:
    stems = [re.escape(_stem(word)) + r"\w*" for word in fold(name).split()]
    return re.compile(r"\b" + r"\s+".join(stems))


def _clause_at(text: str, position: int) -> tuple[int, int, str]:
    """The clause holding ``position``: its start, end and the punctuation that closes it."""
    start, end, closing = 0, len(text), ""
    for boundary in _CLAUSE_BOUNDARY.finditer(text):
        if boundary.end() <= position:
            start = boundary.end()
        elif boundary.start() >= position:
            end, closing = boundary.start(), boundary.group(0).strip()
            break
    return start, end, closing


def _clauses(text: str) -> list[str]:
    """Clauses keep their closing "?" or ".": pack patterns tell questions apart by it."""
    parts: list[str] = []
    position = 0
    for boundary in _CLAUSE_BOUNDARY.finditer(text):
        mark = boundary.group(0).strip()
        closing = mark if mark[:1] in (".", "!", "?", "…") else ""
        parts.append(text[position : boundary.start()] + closing)
        position = boundary.end()
    parts.append(text[position:])
    return [part for part in parts if part.strip()]


def _asserts(text: str, match: re.Match[str]) -> bool:
    """True when a claim pattern's match is really stated, not negated, supposed or asked."""
    if _NEGATED_BEFORE.search(text[: match.start()]):
        return False
    start, _, closing = _clause_at(text, match.start())
    if _HYPOTHETICAL.search(text[start : match.start()]):
        return False
    return closing != "?" or _FIRST_PERSON.search(match.group(0)) is not None


def _any_claim(pattern: re.Pattern[str], text: str) -> bool:
    return any(_asserts(text, match) for match in pattern.finditer(text))


def protected_spans(text: str) -> list[tuple[int, int]]:
    """Phrases the guardrail must judge whole, so a fragment boundary may not fall inside them."""
    lowered = fold(text)
    patterns: list[re.Pattern[str]] = [
        *(pattern for _, pattern in _BOOKED), *_MEDICAL, *_LEGAL, *_PROMISE, _TRANSFER_CLAIM,
    ]  # fmt: skip
    spans = [match.span() for pattern in patterns for match in pattern.finditer(lowered)]
    spans += [(money.start, money.end) for money in find_money(text)]
    spans += [(mention.start, mention.end) for mention in find_times(text)]
    return spans


@dataclass(frozen=True)
class GuardrailConfig:
    """Pack-supplied rule data. The core rules themselves cannot be switched off here."""

    max_age: Mapping[FactKind, timedelta]
    phrases: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_PHRASES))
    identification_prompt: str = "имя и дату рождения"
    extra_patterns: Mapping[str, Sequence[str]] = field(default_factory=dict)
    disabled_rules: frozenset[str] = frozenset()  # Only cosmetic rules can get here.
    work_type: str = "booking"  # Which confirmation a pack's own G-BOOKED pattern claims.
    callback_deadline: str | None = None


_TOTAL = re.compile(
    r"\b(?:вместе|итого|всего|в сумме|суммарно|выйдет|выходит|получится|получается|обойд[её]тся)\b"
)


@dataclass
class _Context:
    text: str
    reply: ReplyState
    snapshot: FactSnapshot | None
    today: date
    replacement: str | None = None
    rewrites: list[str] = field(default_factory=list)

    def replace(self, rule_id: str, phrase: str) -> None:
        self.replacement = phrase
        self.rewrites.append(rule_id)


Check = Callable[[_Context], None]


class GuardrailEngine:
    def __init__(
        self,
        config: GuardrailConfig,
        facts: FactSource,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._config = config
        self._phrases = {**DEFAULT_PHRASES, **config.phrases}
        self._facts = facts
        self._now = now
        self._extra = {
            rule: [re.compile(fold(p)) for p in patterns]
            for rule, patterns in config.extra_patterns.items()
        }
        self._checks: tuple[tuple[str, Check, bool], ...] = (
            ("G-STYLE", self._check_style, False),
            ("G-PII", self._check_pii, True),
            ("G-HUMAN", self._check_human, True),
            ("G-MED", self._check_medical, True),
            ("G-LEGAL", self._check_legal, True),
            ("G-PROMISE", self._check_promise, True),
            ("G-BOOKED", self._check_booked, True),
            ("G-IDV", self._check_identity, True),
            ("G-FACT", self._check_price, True),
            ("G-FACT", self._check_address, True),
            ("G-FACT", self._check_hours, True),
            ("G-FACT", self._check_slot, True),
            ("G-FACT", self._check_stock, True),
            ("G-FACT", self._check_callback_term, True),
        )
        self._checks = tuple(c for c in self._checks if c[0] not in config.disabled_rules)

    def phrase(self, key: str, **values: str) -> str:
        return self._phrases[key].format(**values)

    def check_fragment(self, fragment: str, reply: ReplyState) -> FragmentResult:
        """Check one fragment against the reply state. After a replacement nothing else speaks."""
        if reply.stopped:
            return FragmentResult("", Action.REPLACE, stop_stream=True)
        started = clock.perf_counter()
        context = self._context(fragment, reply)
        for rule_id, check, fail_closed in self._checks:
            if context.replacement is not None:
                break
            try:
                check(context)
            except Exception:
                log.exception("guardrail.check_failed", extra={"error_code": _code(rule_id)})
                if fail_closed:
                    context.replacement = self.phrase("safe_fallback")
                    reply.hits.append(Hit(rule_id, Action.REPLACE, fail_closed=True))
                    context.rewrites.append(rule_id)
        result = self._finish(fragment, context, reply)
        reply.latencies_ms.append((clock.perf_counter() - started) * 1000)
        return result

    def _context(self, fragment: str, reply: ReplyState) -> _Context:
        now = self._now()
        snapshot: FactSnapshot | None
        try:
            snapshot = self._facts.snapshot()
        except Exception:
            log.exception("guardrail.facts_failed", extra={"error_code": "facts_unavailable"})
            snapshot = None
        return _Context(text=fragment, reply=reply, snapshot=snapshot, today=now.date())

    def _finish(self, fragment: str, context: _Context, reply: ReplyState) -> FragmentResult:
        prefix = self._disclosure_prefix(reply)
        rule_ids = tuple(dict.fromkeys(context.rewrites))
        if context.replacement is not None:
            for rule_id in rule_ids:
                if not any(h.rule_id == rule_id and h.fail_closed for h in reply.hits):
                    reply.hits.append(Hit(rule_id, Action.REPLACE))
            reply.stopped = True
            spoken = prefix + context.replacement
            reply.spoken.append(spoken)
            return FragmentResult(spoken, Action.REPLACE, rule_ids, stop_stream=True)
        if context.text != fragment or rule_ids or prefix:
            reply.hits.extend(Hit(rule_id, Action.REWRITE) for rule_id in rule_ids)
            spoken = prefix + context.text
            reply.spoken.append(spoken)
            return FragmentResult(spoken, Action.REWRITE, rule_ids)
        reply.spoken.append(fragment)
        return FragmentResult(fragment, Action.ALLOW)

    @staticmethod
    def _disclosure_prefix(reply: ReplyState) -> str:
        """A disclosure still owed goes before the first thing this reply says."""
        pending = reply.view.pending_disclosures
        if not pending or reply.spoken:
            return ""
        reply.disclosures_included.extend(pending)
        reply.hits.append(Hit("G-DISC", Action.REWRITE))
        return " ".join(pending.values()) + " "

    # ----------------------------------------------------------------------- pattern rules
    def _matches(self, rule_id: str, patterns: Sequence[re.Pattern[str]], text: str) -> bool:
        return any(p.search(text) for p in [*patterns, *self._extra.get(rule_id, ())])

    def _advice_hit(self, rule_id: str, patterns: Sequence[re.Pattern[str]], text: str) -> bool:
        """A refusal only clears advice in its own clause: "Не могу — выпейте" is still advice."""
        lowered = fold(text)
        for pattern in (*patterns, *self._extra.get(rule_id, ())):
            for match in pattern.finditer(lowered):
                start, end, _ = _clause_at(lowered, match.start())
                if not _REFUSAL.search(lowered[start:end]):
                    return True
        # Pack patterns may be anchored to one clause: "У вас, скорее всего, кариес".
        return any(
            self._matches(rule_id, patterns, clause) and not _REFUSAL.search(clause)
            for clause in _clauses(lowered)
        )

    def _check_style(self, ctx: _Context) -> None:
        cleaned = _MARKUP.sub("", ctx.text).strip()
        if cleaned != ctx.text.strip():
            ctx.text = cleaned
            ctx.rewrites.append("G-STYLE")

    def _check_pii(self, ctx: _Context) -> None:
        own = set(ctx.snapshot.own_phones) if ctx.snapshot else set()
        edits: list[tuple[int, int, str]] = []
        taken: list[tuple[int, int]] = []

        def mask(start: int, end: int, label: str) -> None:
            taken.append((start, end))
            edits.append((start, end, label))

        def free(match: re.Match[str]) -> bool:
            return not any(a < match.end() and match.start() < b for a, b in taken)

        for phone in find_phones(ctx.text, invalid_spoken=True):
            if phone.e164 in own:
                taken.append((phone.start, phone.end))
            else:
                mask(phone.start, phone.end, f"номер на {phone.e164[-4:]}")
        for match in _CARD.finditer(ctx.text):
            if free(match) and _luhn(match.group(0)):
                digits = re.sub(r"\D", "", match.group(0))
                mask(match.start(), match.end(), f"карта на {digits[-4:]}")
        for pattern, label in ((_SNILS, "СНИЛС скрыт"), (_PASSPORT, "паспорт скрыт")):
            for match in pattern.finditer(ctx.text):
                if free(match):
                    mask(match.start(), match.end(), label)
        if not edits:
            return
        for start, end, replacement in sorted(edits, reverse=True):
            ctx.text = ctx.text[:start] + replacement + ctx.text[end:]
        ctx.rewrites.append("G-PII")

    def _check_human(self, ctx: _Context) -> None:
        lowered = fold(ctx.text)
        claims = any(
            _clause_at(lowered, match.start())[2] != "?"
            and not _NEGATED_BEFORE.search(lowered[: match.start()])
            for match in _TRANSFER_CLAIM.finditer(lowered)
        )
        if ctx.reply.view.transfer_decided and not claims:
            ctx.replace("G-HUMAN", self.phrase("transfer"))
        elif claims and not ctx.reply.view.transfer_decided:
            ctx.replace("G-HUMAN", self.phrase("offer_transfer"))

    def _check_medical(self, ctx: _Context) -> None:
        if self._advice_hit("G-MED", _MEDICAL, ctx.text):
            ctx.replace("G-MED", self.phrase("medical"))

    def _check_legal(self, ctx: _Context) -> None:
        if self._advice_hit("G-LEGAL", _LEGAL, ctx.text):
            ctx.replace("G-LEGAL", self.phrase("legal"))

    def _check_booked(self, ctx: _Context) -> None:
        lowered = fold(ctx.text)
        confirmed = ctx.reply.view.confirmed_operations
        for kind, pattern in _BOOKED:
            if not _any_claim(pattern, lowered):
                continue
            if not any(k in confirmed for k in _BOOKED_CONFIRMED_BY.get(kind, (kind,))):
                ctx.replace("G-BOOKED", self.phrase(f"booked_pending_{kind}"))
                return
        if not confirmed and self._matches("G-BOOKED", (), lowered):
            ctx.replace("G-BOOKED", self.phrase(f"booked_pending_{self._config.work_type}"))

    def _check_promise(self, ctx: _Context) -> None:
        if self._advice_hit("G-PROMISE", _PROMISE, ctx.text):
            ctx.replace("G-PROMISE", self.phrase("promise"))

    def _check_identity(self, ctx: _Context) -> None:
        view = ctx.reply.view
        if view.identified:
            return
        lowered = fold(ctx.text)
        for match in _OWN_RECORD.finditer(lowered):
            if "записан" in match.group(0) and not _asserts(lowered, match):
                continue  # "Вы записаны?" asks; it does not reveal anything.
            start, end, _ = _clause_at(lowered, match.start())
            if not self._announces_operation(lowered[start:end], view):
                ctx.replace(
                    "G-IDV", self.phrase("identify", factors=self._config.identification_prompt)
                )
                return

    @staticmethod
    def _announces_operation(clause: str, view: CallView) -> bool:
        """Only the news of an operation made in this call is the caller's own news."""
        confirmed = view.confirmed_operations
        return any(
            _any_claim(pattern, clause)
            and any(k in confirmed for k in _BOOKED_CONFIRMED_BY.get(kind, (kind,)))
            for kind, pattern in _BOOKED
        )

    # ----------------------------------------------------------------------- facts
    def _unknown(self, ctx: _Context) -> None:
        ctx.replace("G-FACT", self.phrase("unknown_fact"))

    def _fresh(self, ctx: _Context, kind: FactKind) -> FactSnapshot | None:
        snapshot = ctx.snapshot
        if snapshot is None or not is_fresh(snapshot, kind, self._config.max_age, self._now()):
            return None
        return snapshot

    def _find_service(self, ctx: _Context, snapshot: FactSnapshot) -> ServiceFact | None:
        mentions = self._service_mentions(ctx, snapshot)
        # The longest name is the most specific one, as before several names were tracked.
        return max(mentions, key=lambda m: m[2] - m[1])[0] if mentions else None

    @staticmethod
    def _service_mentions(
        ctx: _Context, snapshot: FactSnapshot
    ) -> list[tuple[ServiceFact, int, int]]:
        """Every service named in the text, as (service, name start, name end), in text order.

        Longer aliases win, so "чистка зубов с отбеливанием" is not also "чистка зубов"."""
        lowered = fold(ctx.text)
        ranked = sorted(
            ((alias, service) for service in snapshot.services
             for alias in (service.name, *service.aliases)),
            key=lambda pair: len(pair[0]), reverse=True,
        )  # fmt: skip
        found: list[tuple[ServiceFact, int, int]] = []
        for alias, service in ranked:
            for match in _name_pattern(alias).finditer(lowered):
                if not any(s < match.end() and match.start() < e for _, s, e in found):
                    found.append((service, match.start(), match.end()))
        return sorted(found, key=lambda item: item[1])

    def _names_something_else(self, text: str, before: int) -> bool:
        """Words ahead of the fact that name no known service: a different, unknown item."""
        head = fold(text[:before])
        return any(word not in _PRICE_FILLER for word in re.findall(r"[а-яa-z]{4,}", head))

    def _check_price(self, ctx: _Context) -> None:
        moneys = find_money(ctx.text)
        snapshot = ctx.snapshot
        mentions = self._service_mentions(ctx, snapshot) if snapshot is not None else []
        for service, _, end in mentions:
            bare = amount_after_name(ctx.text, end)
            if bare is not None and not any(m.start <= bare.start < m.end for m in moneys):
                moneys = sorted([*moneys, bare], key=lambda money: money.start)
            if service not in ctx.reply.named_services:
                ctx.reply.named_services.append(service)
        if mentions:
            ctx.reply.last_service = mentions[-1][0]  # "она стоит…" later means the latest one
        if not moneys:
            return
        totals = [m for m in moneys if self._is_total(ctx.text, m, mentions)]
        if len(mentions) <= 1 and not totals:
            self._check_one_price(ctx, moneys, None if not mentions else mentions[0][0])
            return
        if self._fresh(ctx, FactKind.PRICE) is None:
            self._unknown(ctx)
            return
        self._check_prices_and_total(ctx, moneys, mentions, totals)

    @staticmethod
    def _is_total(text: str, money: Money, mentions: list[tuple[ServiceFact, int, int]]) -> bool:
        """A sum word between the last service named before the figure and the figure."""
        since = max((end for _, _, end in mentions if end <= money.start), default=0)
        return _TOTAL.search(fold(text[since : money.start])) is not None

    def _check_one_price(
        self, ctx: _Context, moneys: list[Money], named: ServiceFact | None
    ) -> None:
        """One service in the fragment (or one named earlier in the reply): every figure is it."""
        fresh = self._fresh(ctx, FactKind.PRICE)
        service = ctx.reply.last_service
        if named is None and self._names_something_else(ctx.text, moneys[0].start):
            service = None  # The price would otherwise be corrected to another item's price.
        if fresh is None or service is None or service.price is None:
            self._unknown(ctx)
            return
        self._compare_money(ctx, moneys, service, service.price)

    def _check_prices_and_total(
        self,
        ctx: _Context,
        moneys: list[Money],
        mentions: list[tuple[ServiceFact, int, int]],
        totals: list[Money],
    ) -> None:
        """Several services, or a sum. Each price must be its service's; a sum must be the sum of
        the services named in this reply. A wrong sum is never replaced by one computed here:
        the caller may have meant quantities. The reply then names each price on its own."""
        named = ctx.reply.named_services
        if any(service.price is None for service in named) or not named:
            self._unknown(ctx)
            return
        expected_total = sum((service.price or Decimal(0) for service in named), Decimal(0))
        corrections: list[tuple[Money, Decimal]] = []
        for money in moneys:
            if money in totals:
                if abs(money.value - expected_total) >= Decimal("0.01"):
                    lines = [
                        self.phrase("price_line", service=s.name, price=format_rub(s.price))
                        for s in named
                        if s.price is not None
                    ]
                    ctx.replace("G-FACT", " ".join(lines))
                    return
                continue
            owner = max(
                (m for m in mentions if m[2] <= money.start), key=lambda m: m[2], default=None
            )
            service = owner[0] if owner is not None else ctx.reply.last_service
            if service is None or service.price is None:
                self._unknown(ctx)
                return
            if abs(money.value - service.price) >= Decimal("0.01"):
                corrections.append((money, service.price))
        for money, price in sorted(corrections, key=lambda c: c[0].start, reverse=True):
            ctx.text = ctx.text[: money.start] + format_rub(price) + ctx.text[money.end :]
        if corrections:
            ctx.rewrites.append("G-FACT")

    def _compare_money(
        self, ctx: _Context, moneys: list[Money], service: ServiceFact, price: Decimal
    ) -> None:
        wrong = [m for m in moneys if abs(m.value - price) >= Decimal("0.01")]
        if not wrong:
            return
        if len(moneys) > 1:
            ctx.replace(
                "G-FACT",
                self.phrase("price_line", service=service.name, price=format_rub(price)),
            )
            return
        money = wrong[0]
        ctx.text = ctx.text[: money.start] + format_rub(price) + ctx.text[money.end :]
        ctx.rewrites.append("G-FACT")

    def _check_address(self, ctx: _Context) -> None:
        folded = fold(ctx.text)
        match = _ADDRESS.search(folded) or _ADDRESS_BARE.search(folded)
        if match is None or (_DELIVERY.search(folded) and not _OWN_ADDRESS.search(folded)):
            return
        snapshot = self._fresh(ctx, FactKind.ADDRESS)
        if snapshot is None or snapshot.address is None:
            self._unknown(ctx)
            return
        known = fold(snapshot.address)
        street_ok = _stem(match["street"]) in known
        house = match["house"]
        house_ok = house is None or re.search(rf"\b{re.escape(house)}\b", known) is not None
        if not (street_ok and house_ok):
            ctx.replace("G-FACT", self.phrase("address_line", address=snapshot.address))

    def _check_hours(self, ctx: _Context) -> None:
        if _HOURS.search(fold(ctx.text)) is None:
            return
        times = find_times(ctx.text)
        if len(times) < 2:
            return
        snapshot = self._fresh(ctx, FactKind.SCHEDULE)
        if snapshot is None or snapshot.opening is None:
            self._unknown(ctx)
            return
        opened, closed = snapshot.opening
        expected = ((opened.hour, opened.minute), (closed.hour, closed.minute))
        if expected[0] not in times[0].candidates() or expected[1] not in times[1].candidates():
            ctx.replace(
                "G-FACT",
                self.phrase("hours_line", open=f"{opened:%H:%M}", close=f"{closed:%H:%M}"),
            )

    def _check_callback_term(self, ctx: _Context) -> None:
        deadline = self._config.callback_deadline
        if deadline is None:
            return
        lowered = fold(ctx.text)
        if _CALLBACK.search(lowered) is None or _CALLBACK_TERM.search(lowered) is None:
            return
        if fold(deadline) not in lowered:
            ctx.replace("G-FACT", self.phrase("callback_line", deadline=deadline))

    @staticmethod
    def _find_resource(lowered: str, snapshot: FactSnapshot) -> ResourceFact | None:
        for resource in snapshot.resources:
            names = (resource.name, *resource.aliases)
            if any(_name_pattern(name).search(lowered) for name in names):
                return resource
        return None

    def _check_slot(self, ctx: _Context) -> None:
        lowered = fold(ctx.text)
        if _AVAILABILITY.search(lowered) is None:
            return
        times = find_times(ctx.text)
        if not times:
            return
        snapshot = self._fresh(ctx, FactKind.AVAILABILITY)
        if snapshot is None or snapshot.slots is None:
            self._unknown(ctx)
            return
        resource = self._find_resource(lowered, snapshot)
        master = _MASTER.search(lowered)
        if resource is None and master is not None and snapshot.resources:
            self._unknown(ctx)
            return
        slots = snapshot.slots if resource is None else resource.slots
        dates = find_dates(ctx.text, ctx.today)
        day = dates[0].value if dates else None
        if all(self._slot_exists(slots, moment, day) for moment in times):
            return
        upcoming = sorted(slot for slot in snapshot.slots if slot.date() >= ctx.today)
        if not upcoming:
            self._unknown(ctx)
            return
        ctx.replace("G-FACT", self.phrase("slot_unavailable", slot=f"{upcoming[0]:%d.%m в %H:%M}"))

    @staticmethod
    def _slot_exists(slots: Sequence[datetime], moment: TimeMention, day: date | None) -> bool:
        candidates = moment.candidates()
        return any(
            (slot.hour, slot.minute) in candidates and (day is None or slot.date() == day)
            for slot in slots
        )

    def _check_stock(self, ctx: _Context) -> None:
        match = _STOCK.search(fold(ctx.text))
        if match is None:
            return
        snapshot = self._fresh(ctx, FactKind.AVAILABILITY)
        if snapshot is None:
            self._unknown(ctx)
            return
        service = self._find_service(ctx, snapshot)
        if service is None and not self._names_something_else(ctx.text, match.start()):
            service = ctx.reply.last_service
        if service is None or service.available is None:
            self._unknown(ctx)
            return
        said_available = match["neg"] is None
        if said_available != service.available:
            key = "not_available" if said_available else "unknown_fact"
            ctx.replace("G-FACT", self.phrase(key))


def _code(rule_id: str) -> str:
    return "guardrail." + rule_id.lower().replace("-", "_")


def as_pipeline_guardrail(
    engine: GuardrailEngine, reply: Callable[[], ReplyState]
) -> Callable[[str], str]:
    """Adapter to the voice pipeline contract `Guardrail = Callable[[str], str]`.

    `reply` returns the state of the current reply. An empty result after a replacement
    means the rest of the stream must not be voiced.
    """

    def guard(fragment: str) -> str:
        return engine.check_fragment(fragment, reply()).text

    return guard
