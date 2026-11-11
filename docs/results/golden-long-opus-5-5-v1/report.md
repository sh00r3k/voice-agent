# Golden drift run: golden-long-opus-5-5-v1 (adjudicated)

## Accuracy by turn number

| context | turns 1-10 | turns 11-20 | turns 21-30 | turns 31-40 | turns 41-50 | turns 51-60 | turns 61-70 | turns 71-80 | turns 81-90 | turns 91-100 | all | checks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | **100%** | 107 |
| sliding_window | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 90% | 100% | **99%** | 107 |
| append_only_folding | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 90% | 100% | **99%** | 107 |

## By check type

| context | distractor | recall | stale | state | unknown |
| --- | --- | --- | --- | --- | --- |
| naive | 100% | 100% | 100% | 100% | 100% |
| sliding_window | 100% | 100% | 100% | 90% | 100% |
| append_only_folding | 100% | 100% | 100% | 90% | 100% |

## By scenario

| scenario | naive | sliding_window | append_only_folding |
| --- | --- | --- | --- |
| hotel-weekend | 100% | 98% | 98% |
| isp-connection | 100% | 100% | 100% |

## Cost and cache

| context | reusable prefix | request at the last turn, chars | calls | CLI cache read | p50 ms | p95 ms | list-price $ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| naive | **98%** | 18999 | 178 | 4% | 3092.0 | 5439.0 | 8.91 |
| sliding_window | **33%** | 3490 | 178 | 0% | 3059.0 | 5089.0 | 3.5 |
| append_only_folding | **75%** | 3894 | 178 | 0% | 3016.5 | 5058.0 | 3.82 |

## Failed checks

- `sliding_window` hotel-weekend t84 [state] missing pattern '20[\\s\xa0]?500|двадцать тысяч пятьсот' — «В вашей брони полулюкс по 7400 рублей за ночь и трансфер из аэропорта за 2300 рублей, а точную итоговую сумму за всё проживание я уточню и сразу вам скажу.»
- `append_only_folding` hotel-weekend t84 [state] missing pattern '20[\\s\xa0]?500|двадцать тысяч пятьсот' — «Полулюкс стоит 7400 рублей за ночь, за две ночи с субботы по понедельник это 14 800 рублей. Итоговую сумму по вашей брони с учётом услуг я уточню и сообщу вам.»
