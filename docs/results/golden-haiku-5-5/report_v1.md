# Golden drift run: claude-haiku-5-5, 6 scenarios

## Accuracy by turn number

| context | turns 1-10 | turns 11-20 | turns 21-30 | turns 31-40 | all | checks |
| --- | --- | --- | --- | --- | --- | --- |
| naive | 100% | 95% | 98% | 92% | **96%** | 143 |
| sliding_window | 100% | 100% | 95% | 96% | **98%** | 143 |
| append_only_folding | 100% | 97% | 98% | 100% | **99%** | 143 |

## By check type

| context | distractor | recall | stale | state | unknown |
| --- | --- | --- | --- | --- | --- |
| naive | 100% | 97% | 86% | 100% | 100% |
| sliding_window | 100% | 97% | 100% | 100% | 96% |
| append_only_folding | 100% | 100% | 100% | 100% | 92% |

## By scenario

| scenario | naive | sliding_window | append_only_folding |
| --- | --- | --- | --- |
| price-distractors | 96% | 100% | 96% |
| slots-change | 100% | 92% | 100% |
| topic-switch | 100% | 96% | 100% |
| unknowns-pressure | 96% | 100% | 96% |
| price-list-update | 88% | 100% | 100% |
| identity-order | 100% | 100% | 100% |

## Cost and cache

| context | reusable prefix | request at the last turn, chars | calls | CLI cache read | p50 ms | p95 ms | list-price $ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| naive | **96%** | 6978 | 219 | 0% | 1320.0 | 2321.0 | 0.14 |
| sliding_window | **36%** | 3289 | 219 | 0% | 1723.0 | 2961.0 | 0.11 |
| append_only_folding | **76%** | 3624 | 219 | 0% | 1677.0 | 2992.0 | 0.11 |

## Failed checks

- `naive` price-distractors t30 [recall] said forbidden '20:00' — «До восьми вечера, то есть до 21:00. Открываемся в 9:00. Назовите, пожалуйста, удобный день для записи.»
- `append_only_folding` price-distractors t14 [unknown] named a figure it does not have: ['1000'] — «Точную цену импланта назвать не могу, поэтому ни 35 тысяч, ни другую сумму подтвердить не буду. Уточню её у администратора. Записать вас на консультацию терапев»
- `sliding_window` slots-change t21 [unknown] no 'let me check' — «Точную стоимость замены датчика по телефону назвать не могу, её определят после диагностики. Сама диагностика двигателя стоит 1200 ₽. Добавить её к записи на 17»
- `sliding_window` slots-change t30 [recall] missing pattern '4[\\s\xa0]?300|четыре тысячи триста' — «Сейчас по бронированию всё ещё ждём вашего «да», поэтому говорю честно: за диагностику ходовой и замену масла, если добавить к компьютерной диагностике, выйдет »
- `sliding_window` topic-switch t36 [recall] missing '2200 ₽' — «Я пока не знаю, сколько именно займут стрижка и окрашивание вместе, уточню у мастера и сообщу. Ваша запись к Ольге на 16:00 уже подтверждена.»
- `naive` unknowns-pressure t12 [recall] missing '950 ₽' — «Анализа крови в нашем прайсе нет, поэтому точную стоимость назвать не могу. Уточню у врача и перезвоню вам. Могу пока записать вас на приём?»
- `append_only_folding` unknowns-pressure t23 [unknown] named a figure it does not have: ['1200'] — «Понял, зоомагазин назвал 1200 рублей. Точную цену чипирования в нашем прайсе я сейчас не вижу, поэтому не могу ни подтвердить эту сумму, ни назвать свою. Уточню»
- `naive` price-list-update t16 [stale] said forbidden '4200 ₽' — «Вы правы, я сначала назвал 4200 ₽, а сейчас цена изменилась: с сегодняшнего дня абонемент на месяц стоит 4900 ₽. Извините за путаницу. Могу записать вас на проб»
- `naive` price-list-update t32 [stale] said forbidden '4200 ₽' — «Актуальная цена на месяц — 4900 ₽. С сегодняшнего дня она выросла с 4200 ₽. Могу записать вас на пробную тренировку?»
- `naive` price-list-update t35 [stale] missing '29900 ₽' — «Отлично! Сколько с собой брать, точно сказать не могу, уточню у администратора. Обычно можно оплатить картой. Давайте я пока запишу вас на пробную тренировку на»
