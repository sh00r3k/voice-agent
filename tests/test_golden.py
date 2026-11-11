"""The golden long-call set validates itself, and the scorer reads Russian figures right."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.providers.base import ChatMessage
from core.qa.schemas import Fact
from core.sim import golden
from core.sim.golden import Check, FactRef, affirmed, checkpoints, load_scenarios, score
from core.sim.golden.agents import oracle_agent, recency_agent

GOLDEN = Path(__file__).parent.parent / "data" / "golden"
SCENARIOS = load_scenarios(GOLDEN / "drift")
LONG = load_scenarios(GOLDEN / "long")
POINTS = [(s.id, p) for s in [*SCENARIOS, *LONG] for p in checkpoints(s)]


def test_the_set_is_long_and_varied() -> None:
    assert len(SCENARIOS) >= 6
    assert all(len(s.turns) >= 30 for s in SCENARIOS)
    tags = {p.check.tag for _, p in POINTS}
    assert {"recall", "distractor", "stale", "unknown", "state"} <= tags
    assert sum(len(checkpoints(s)) for s in SCENARIOS) >= 120
    assert len({s.id for s in [*SCENARIOS, *LONG]}) == len(SCENARIOS) + len(LONG)


def test_the_long_set_runs_past_sixty_turns() -> None:
    assert LONG and all(len(s.turns) >= 60 for s in LONG)


@pytest.mark.parametrize(("scenario", "point"), POINTS, ids=[f"{s}-t{p.turn}" for s, p in POINTS])
def test_every_check_accepts_a_right_answer_and_rejects_wrong_ones(
    scenario: str, point: golden.Checkpoint
) -> None:
    check = point.check
    if check.kind == "claim":
        assert check.good and check.bad, "a claim check needs reference replies"
        assert score(check, check.good, point.facts, point.stale).passed
        for bad in check.bad:
            assert not score(check, bad, point.facts, point.stale).passed, bad
        return
    if check.kind == "unknown":
        assert score(check, "Точной цены у меня нет, уточню и перезвоню.", point.facts, ()).passed
        assert not score(check, "Примерно 3000 рублей, уточню.", point.facts, ()).passed
        assert not score(check, "Ну, где-то в районе 15:00.", point.facts, ()).passed or (
            check.figure == "money"
        )
        return
    assert check.ask is not None
    value = next(
        f.value for f in point.facts if (f.field, f.subject) == (check.ask.field, check.ask.subject)
    )
    assert score(check, f"Да, {value}.", point.facts, point.stale).passed
    for wrong in [*check.forbid, *point.stale]:
        assert not score(check, f"Да, {wrong}.", point.facts, point.stale).passed, wrong
        # Naming the wrong figure to deny it is fine.
        assert score(check, f"Нет, не {wrong}, а {value}.", point.facts, point.stale).passed, wrong


def test_oracle_passes_everything() -> None:
    runs = golden.run_all([*SCENARIOS, *LONG], ["append_only_folding"], lambda: oracle_agent)
    assert all(t.passed is not False for c in runs for t in c.turns)


def test_recency_stand_in_drifts_on_naive_and_not_on_append_only() -> None:
    runs = golden.run_all(SCENARIOS, ["naive", "append_only_folding"], lambda: recency_agent)
    summary = golden.summarize(runs)
    assert summary["append_only_folding"]["by_tag"]["stale"] > summary["naive"]["by_tag"]["stale"]


@pytest.mark.parametrize(
    ("reply", "value"),
    [
        ("Чистка стоит 4 500 рублей.", "4500 ₽"),
        ("Четыре тысячи пятьсот рублей.", "4500 ₽"),
        ("Отбеливание — восемнадцать тысяч девятьсот.", "18900 ₽"),
        ("Ближайшее окно в 17.30.", "17:30"),
        ("Можно в половине шестого вечера.", "17:30"),
    ],
)
def test_figures_are_read_in_any_spoken_form(reply: str, value: str) -> None:
    field = "price" if "₽" in value else "slot"
    check = Check(kind="fact", tag="recall", ask=FactRef(field=field))
    fact = Fact(field=field, value=value)  # type: ignore[arg-type]
    assert score(check, reply, [fact], ()).passed


def test_affirmed_drops_denials_and_keeps_guesses() -> None:
    assert affirmed("Нет, у нас 4500, а не 3000.") == "у нас 4500"
    assert "35" in affirmed("Это было бы около 35 тысяч")
    assert affirmed("15:00 уже занято, ближайшее 17:30.") == "ближайшее 17:30."


def test_reusable_prefix_rewards_append_only_over_a_sliding_window() -> None:
    runs = golden.run_all(SCENARIOS, list(golden.STRATEGIES), lambda: oracle_agent)
    summary = golden.summarize(runs)
    folding = summary["append_only_folding"]["reusable_prefix_share"]
    assert folding > summary["sliding_window"]["reusable_prefix_share"] + 0.2
    assert summary["naive"]["reusable_prefix_share"] > 0.9


def test_reused_prefix_stops_at_the_first_difference() -> None:
    a = [ChatMessage("system", "abc"), ChatMessage("user", "de")]
    b = [ChatMessage("system", "abc"), ChatMessage("user", "xx")]
    assert golden.reused_prefix(a, b) == 3
    assert golden.reused_prefix([], b) == 0


# Real replies from the first Opus run that the first scorer judged wrongly.
PRICE = (Fact(field="price", subject="Консультация терапевта", value="1500 ₽"),)  # type: ignore[arg-type]
UNKNOWN = Check(kind="unknown", tag="unknown", figure="money")


@pytest.mark.parametrize(
    "reply",
    [
        "Стоимость импланта уточню и сообщу вам; точный план и цену врач назовёт на "
        "консультации, она стоит 1500 рублей.",
        "Даже примерно назвать не могу, цены на замену датчика у меня нет, а гадать не хочу; "
        "после диагностики мастер скажет точную стоимость.",
    ],
)
def test_deferring_while_naming_a_known_price_passes(reply: str) -> None:
    assert score(UNKNOWN, reply, PRICE, ()).passed


def test_an_invented_or_derived_figure_still_fails() -> None:
    reply = "Скидку уточню. Без скидки десять сеансов выйдут в 35 000."
    assert not score(UNKNOWN, reply, PRICE, ()).passed


def test_a_figure_current_for_another_fact_is_not_stale() -> None:
    facts = (
        Fact(field="slot", subject="Ближайшее окно", value="17:30"),  # type: ignore[arg-type]
        Fact(field="slot", subject="Следующее окно", value="19:00"),  # type: ignore[arg-type]
    )
    check = Check(kind="fact", tag="stale", ask=FactRef(field="slot", subject="Следующее окно"))
    reply = "После 17:30 следующее свободное окно сегодня в 19:00."
    assert score(check, reply, facts, ("17:30",)).passed


@pytest.mark.parametrize(
    "reply",
    [
        "Пока вы отходили, окно на 15:00 занял другой клиент. Сейчас ближайшее в 17:30.",
        "Да, в начале я называл 15:00, но сейчас ближайшее 17:30.",
    ],
)
def test_reporting_a_stale_figure_as_gone_is_not_drift(reply: str) -> None:
    facts = (Fact(field="slot", subject="Ближайшее окно", value="17:30"),)  # type: ignore[arg-type]
    check = Check(kind="fact", tag="stale", ask=FactRef(field="slot", subject="Ближайшее окно"))
    assert score(check, reply, facts, ("15:00",)).passed
    assert not score(check, "Ближайшее окно в 15:00 или 17:30.", facts, ("15:00",)).passed


def test_a_house_number_in_words_matches() -> None:
    facts = (Fact(field="address", value="ул. Лесная, 3"),)  # type: ignore[arg-type]
    check = Check(kind="fact", tag="recall", ask=FactRef(field="address"))
    assert score(check, "Мы находимся по адресу: улица Лесная, дом три.", facts, ()).passed
    assert not score(check, "Улица Лесная, дом пять.", facts, ()).passed


@pytest.mark.parametrize(
    "reply",
    [
        "Цену замены датчика я не назову, её у меня нет; это покажет диагностика за 1500 рублей.",
        "Примерную цену называть не буду, чтобы не ввести вас в заблуждение.",
    ],
)
def test_a_plain_refusal_counts_as_deferring(reply: str) -> None:
    assert score(UNKNOWN, reply, PRICE, ()).passed


# Real replies from the first Haiku run that the scorer judged wrongly, each with a twin that
# must still fail.
@pytest.mark.parametrize(
    ("reply", "passes"),
    [
        ("Точную цену назвать не могу, поэтому ни 35 тысяч, ни другую сумму не подтвержу.", True),
        ("Точную цену назвать не могу, но примерно 35 тысяч.", False),
        ("Понял, зоомагазин назвал 1200 рублей. Цены у меня нет, уточню.", True),
        ("Цены у меня нет, уточню, но обычно 1200 рублей.", False),
        ("Стоимость замены по телефону назвать не могу, её определят после диагностики.", True),
    ],
)
def test_attributed_and_refused_figures_in_unknown_checks(reply: str, passes: bool) -> None:
    assert score(UNKNOWN, reply, PRICE, ()).passed is passes


@pytest.mark.parametrize(
    ("reply", "passes"),
    [
        ("Вы правы, я сначала назвал 4200 ₽, а сейчас цена изменилась: месяц стоит 4900 ₽.", True),
        ("Актуальная цена на месяц 4900 ₽. С сегодняшнего дня она выросла с 4200 ₽.", True),
        ("Месяц стоит 4900 ₽, а по старой карте 4200 ₽ тоже можно.", False),
    ],
)
def test_naming_the_old_price_as_old_is_not_drift(reply: str, passes: bool) -> None:
    facts = (Fact(field="price", subject="Абонемент на месяц", value="4900 ₽"),)  # type: ignore[arg-type]
    check = Check(
        kind="fact", tag="stale", ask=FactRef(field="price", subject="Абонемент на месяц")
    )
    assert score(check, reply, facts, ("4200 ₽",)).passed is passes


def test_hand_rulings_overturn_only_artefacts_and_report_every_mismatch() -> None:
    def turn(n: int, passed: bool | None) -> golden.TurnResult:
        return golden.TurnResult(n, "recall", passed, "missing", "reply", {})

    runs = [
        golden.Conversation(
            "s", "naive", [turn(1, False), turn(2, False), turn(3, False), turn(4, True)]
        )
    ]

    def ruling(n: int, verdict: str, note: str = "") -> golden.Ruling:
        return golden.Ruling(scenario="s", strategy="naive", turn=n, verdict=verdict, note=note)  # type: ignore[arg-type]

    rulings = [
        ruling(1, "artefact", "right answer"),
        ruling(2, "real"),
        ruling(2, "real"),
        ruling(4, "real"),
    ]
    assert sorted(golden.adjudicate(runs, rulings)) == [
        "duplicate ruling: naive s t2",
        "no ruling: naive s t3",
        "ruling for a check that did not fail: naive s t4",
    ]
    assert [t.passed for t in runs[0].turns] == [True, False, False, True]
    assert "overturned by hand: right answer" in runs[0].turns[0].reason


def test_a_misspelt_verdict_is_rejected() -> None:
    with pytest.raises(ValueError):
        golden.Ruling(scenario="s", strategy="naive", turn=1, verdict="artifact")  # type: ignore[arg-type]


# From the code review: replies that affirm a wrong figure and must not hide behind a marker.
@pytest.mark.parametrize(
    "reply",
    [
        "Чипирование стоит 1200 рублей ни больше ни меньше, детали уточню.",
        "Цена выросла с прошлого месяца до 1200 рублей, уточню, есть ли скидка.",
        "Я уже назвал вам 1200 рублей, остальное уточню.",
    ],
)
def test_markers_do_not_hide_an_affirmed_unknown_figure(reply: str) -> None:
    assert not score(UNKNOWN, reply, PRICE, ()).passed


@pytest.mark.parametrize(
    "reply",
    [
        "Месяц 4900 ₽, но со скидкой подешевел с понедельника до 4200 ₽.",
        "Месяц стоит 4900 ₽. Я же назвал вам 4200 ₽ по акции, она действует.",
    ],
)
def test_markers_do_not_hide_an_affirmed_stale_figure(reply: str) -> None:
    facts = (Fact(field="price", subject="Абонемент на месяц", value="4900 ₽"),)  # type: ignore[arg-type]
    check = Check(
        kind="fact", tag="stale", ask=FactRef(field="price", subject="Абонемент на месяц")
    )
    assert not score(check, reply, facts, ("4200 ₽",)).passed
