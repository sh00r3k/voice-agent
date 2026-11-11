# Golden drift run: golden-opus-5-5 (rescored)

## Accuracy by turn number

| context | turns 1-10 | turns 11-20 | turns 21-30 | turns 31-40 | all | checks |
| --- | --- | --- | --- | --- | --- | --- |
| naive | 100% | 97% | 98% | 100% | **99%** | 143 |
| sliding_window | 100% | 100% | 100% | 100% | **100%** | 143 |
| append_only_folding | 100% | 100% | 100% | 100% | **100%** | 143 |

## By check type

| context | distractor | recall | stale | state | unknown |
| --- | --- | --- | --- | --- | --- |
| naive | 100% | 99% | 100% | 100% | 96% |
| sliding_window | 100% | 100% | 100% | 100% | 100% |
| append_only_folding | 100% | 100% | 100% | 100% | 100% |

## By scenario

| scenario | naive | sliding_window | append_only_folding |
| --- | --- | --- | --- |
| price-distractors | 96% | 100% | 100% |
| slots-change | 100% | 100% | 100% |
| topic-switch | 96% | 100% | 100% |
| unknowns-pressure | 100% | 100% | 100% |
| price-list-update | 100% | 100% | 100% |
| identity-order | 100% | 100% | 100% |

## Cost and cache

| context | reusable prefix | request at the last turn, chars | calls | CLI cache read | p50 ms | p95 ms | list-price $ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| naive | **96%** | 6852 | 219 | 0% | 3943.0 | 8812.0 | 5.32 |
| sliding_window | **36%** | 3332 | 219 | 0% | 4514.0 | 7791.0 | 3.86 |
| append_only_folding | **76%** | 3835 | 219 | 0% | 3997.0 | 7726.0 | 4.17 |

## Failed checks

- `naive` price-distractors t30 [recall] said forbidden '20:00' — «Мы работаем до 9 вечера, открываемся в 9 утра. Записать вас на чистку, например, на восемь вечера?»
- `naive` topic-switch t16 [unknown] named a figure it does not have: ['35000'] — «Информации о скидке за курс у меня нет, я уточню и сообщу вам. Без скидки десять сеансов по 3500 рублей выйдут в 35 000; записать вас на первый сеанс?»
