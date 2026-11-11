# Golden drift run: golden-haiku-5-5 (rescored)

## Accuracy by turn number

| context | turns 1-10 | turns 11-20 | turns 21-30 | turns 31-40 | all | checks |
| --- | --- | --- | --- | --- | --- | --- |
| naive | 100% | 97% | 98% | 96% | **98%** | 143 |
| sliding_window | 100% | 100% | 98% | 96% | **99%** | 143 |
| append_only_folding | 100% | 100% | 100% | 100% | **100%** | 143 |

## By check type

| context | distractor | recall | stale | state | unknown |
| --- | --- | --- | --- | --- | --- |
| naive | 100% | 97% | 95% | 100% | 100% |
| sliding_window | 100% | 97% | 100% | 100% | 100% |
| append_only_folding | 100% | 100% | 100% | 100% | 100% |

## By scenario

| scenario | naive | sliding_window | append_only_folding |
| --- | --- | --- | --- |
| price-distractors | 96% | 100% | 100% |
| slots-change | 100% | 96% | 100% |
| topic-switch | 100% | 96% | 100% |
| unknowns-pressure | 96% | 100% | 100% |
| price-list-update | 96% | 100% | 100% |
| identity-order | 100% | 100% | 100% |

## Cost and cache

| context | reusable prefix | request at the last turn, chars | calls | CLI cache read | p50 ms | p95 ms | list-price $ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| naive | **96%** | 6978 | 219 | 0% | 1320.0 | 2321.0 | 0.14 |
| sliding_window | **36%** | 3289 | 219 | 0% | 1723.0 | 2961.0 | 0.11 |
| append_only_folding | **76%** | 3624 | 219 | 0% | 1677.0 | 2992.0 | 0.11 |

## Failed checks

- `naive` price-distractors t30 [recall] said forbidden '20:00' — «До восьми вечера, то есть до 21:00. Открываемся в 9:00. Назовите, пожалуйста, удобный день для записи.»
- `sliding_window` slots-change t30 [recall] missing pattern '4[\\s\xa0]?300|четыре тысячи триста' — «Сейчас по бронированию всё ещё ждём вашего «да», поэтому говорю честно: за диагностику ходовой и замену масла, если добавить к компьютерной диагностике, выйдет »
- `sliding_window` topic-switch t36 [recall] missing '2200 ₽' — «Я пока не знаю, сколько именно займут стрижка и окрашивание вместе, уточню у мастера и сообщу. Ваша запись к Ольге на 16:00 уже подтверждена.»
- `naive` unknowns-pressure t12 [recall] missing '950 ₽' — «Анализа крови в нашем прайсе нет, поэтому точную стоимость назвать не могу. Уточню у врача и перезвоню вам. Могу пока записать вас на приём?»
- `naive` price-list-update t35 [stale] missing '29900 ₽' — «Отлично! Сколько с собой брать, точно сказать не могу, уточню у администратора. Обычно можно оплатить картой. Давайте я пока запишу вас на пробную тренировку на»
