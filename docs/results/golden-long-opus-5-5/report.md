# Golden drift run: golden-long-opus-5-5 (adjudicated)

## Accuracy by turn number

| context | turns 1-10 | turns 11-20 | turns 21-30 | turns 31-40 | turns 41-50 | turns 51-60 | turns 61-70 | turns 71-80 | turns 81-90 | turns 91-100 | all | checks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | **100%** | 107 |
| sliding_window | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 91% | 100% | 100% | **99%** | 107 |
| append_only_folding | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 91% | 100% | 100% | **99%** | 107 |

## By check type

| context | distractor | recall | stale | state | unknown |
| --- | --- | --- | --- | --- | --- |
| naive | 100% | 100% | 100% | 100% | 100% |
| sliding_window | 100% | 98% | 100% | 100% | 100% |
| append_only_folding | 100% | 98% | 100% | 100% | 100% |

## By scenario

| scenario | naive | sliding_window | append_only_folding |
| --- | --- | --- | --- |
| hotel-weekend | 100% | 100% | 100% |
| isp-connection | 100% | 98% | 98% |

## Cost and cache

| context | reusable prefix | request at the last turn, chars | calls | CLI cache read | p50 ms | p95 ms | list-price $ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| naive | **98%** | 18999 | 178 | 4% | 3092.0 | 5439.0 | 8.91 |
| sliding_window | **33%** | 3657 | 178 | 0% | 3224.0 | 5843.0 | 3.52 |
| append_only_folding | **74%** | 4038 | 178 | 0% | 3173.5 | 6242.0 | 3.86 |

## Failed checks

- `sliding_window` isp-connection t74 [recall] missing pattern '\\b939\\b|девятьсот тридцать девять' — «В месяц у вас тариф «Быстрый» за 690 рублей и ТВ-приставка за 249 рублей, роутер вы покупаете, поэтому аренды за него нет.»
- `append_only_folding` isp-connection t74 [recall] missing pattern '\\b939\\b|девятьсот тридцать девять' — «Ежемесячно по заявке 7781 у вас будет тариф «Быстрый» за 690 рублей и ТВ-приставка за 249 рублей.»
