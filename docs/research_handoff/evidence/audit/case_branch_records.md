# 逐案对照、token 与耗时索引

每格包含最终评分、总生成 tokens 和已记录的分支毫秒。Continue 与 Standard 的毫秒为 Anchor 事件时间之和，其他为分支记录的端到端时间。后者不包含共享前缀耗时。等预算 Abort 含沉没 Specialist tokens，其耗时只计实际重放和后续生成。

## HumanEval/148

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | pass | 455 / 17035.5 |
| continue | pass | 455 / 17213.8 |
| self_repair | pass | 458 / 6273.3 |
| internal_restart | fail | 557 / 10270.8 |
| F3 | pass | 643 / 13340.9 |
| matched_abort | pass | 572 / 6170.0 |
| expand | pass | 635 / 8784.9 |

## HumanEval/150

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | fail | 446 / 16592.8 |
| continue | fail | 446 / 16767.7 |
| self_repair | fail | 446 / 6909.3 |
| internal_restart | fail | 561 / 11377.9 |
| F3 | fail | 586 / 12382.5 |
| matched_abort | fail | 567 / 7263.8 |
| expand | fail | 715 / 13027.4 |

## HumanEval/156

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | pass | 598 / 22476.7 |
| continue | pass | 598 / 22510.7 |
| self_repair | pass | 611 / 12325.3 |
| internal_restart | fail | 447 / 6256.9 |
| F3 | pass | 555 / 10159.0 |
| matched_abort | pass | 692 / 11632.1 |
| expand | pass | 662 / 10833.7 |

## HumanEval/30

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | pass | 308 / 11529.6 |
| continue | pass | 308 / 11557.0 |
| self_repair | pass | 301 / 1246.2 |
| internal_restart | pass | 337 / 2796.3 |
| F3 | pass | 341 / 2369.6 |
| matched_abort | pass | 348 / 962.1 |
| expand | pass | 392 / 2738.1 |

## HumanEval/78

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | pass | 789 / 29108.0 |
| continue | pass | 789 / 29687.7 |
| self_repair | pass | 782 / 19117.0 |
| internal_restart | pass | 623 / 13062.7 |
| F3 | pass | 809 / 20022.0 |
| matched_abort | pass | 912 / 21283.3 |
| expand | pass | 705 / 13862.6 |

## HumanEval/79

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | pass | 318 / 11910.5 |
| continue | pass | 318 / 11963.8 |
| self_repair | pass | 276 / 590.9 |
| internal_restart | pass | 380 / 4543.3 |
| F3 | pass | 359 / 3890.4 |
| matched_abort | pass | 399 / 2075.0 |
| expand | pass | 449 / 4114.7 |

## LiveCodeBench/3760

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | False | 620 / 23177.7 |
| continue | False | 620 / 23006.0 |
| self_repair | False | 605 / 12712.5 |
| internal_restart | False | 674 / 15672.9 |
| F3 | False | 617 / 13240.6 |
| matched_abort | False | 653 / 11816.3 |
| expand | False | 716 / 14608.5 |

## LiveCodeBench/3763

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | False | 911 / 33987.6 |
| continue | False | 911 / 33524.2 |
| self_repair | False | 938 / 24226.2 |
| internal_restart | False | 1306 / 39017.4 |
| F3 | False | 823 / 20402.4 |
| matched_abort | False | 908 / 19955.8 |
| expand | False | 958 / 22443.4 |

## LiveCodeBench/3770

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | False | 901 / 33723.4 |
| continue | False | 901 / 33252.5 |
| self_repair | False | 8192 / 294850.6 |
| internal_restart | False | 1086 / 30041.5 |
| F3 | False | 781 / 18305.2 |
| matched_abort | False | 1020 / 23958.3 |
| expand | False | 1078 / 26665.4 |

## LiveCodeBench/3777

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | False | 641 / 24028.6 |
| continue | False | 641 / 23627.7 |
| self_repair | False | 630 / 13552.0 |
| internal_restart | False | 827 / 21533.2 |
| F3 | False | 736 / 17622.6 |
| matched_abort | False | 729 / 13949.5 |
| expand | False | 813 / 17611.1 |

## LiveCodeBench/3785

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | False | 1197 / 44534.3 |
| continue | False | 1197 / 44131.7 |
| self_repair | True | 1143 / 31390.4 |
| internal_restart | True | 1414 / 42525.5 |
| F3 | True | 885 / 22108.6 |
| matched_abort | False | 1269 / 32911.4 |
| expand | False | 1174 / 29947.8 |

## LiveCodeBench/abc388_c

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | False | 506 / 19316.2 |
| continue | False | 506 / 18482.3 |
| self_repair | False | 498 / 8830.3 |
| internal_restart | False | 1050 / 30097.3 |
| F3 | False | 587 / 12294.4 |
| matched_abort | False | 582 / 8867.1 |
| expand | False | 721 / 14500.6 |

## LiveCodeBench/arc191_c

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | False | 679 / 26219.6 |
| continue | False | 679 / 25584.7 |
| self_repair | False | 8192 / 297486.1 |
| internal_restart | False | 813 / 21707.9 |
| F3 | False | 834 / 21778.2 |
| matched_abort | False | 712 / 12655.2 |
| expand | False | 786 / 15701.1 |

## LiveCodeBench/arc195_a

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | False | 893 / 33481.4 |
| continue | False | 893 / 32870.3 |
| self_repair | False | 808 / 21039.6 |
| internal_restart | False | 1130 / 33351.2 |
| F3 | False | 812 / 20806.7 |
| matched_abort | False | 972 / 23630.9 |
| expand | False | 899 / 21536.5 |

## math500:test/algebra/305.json

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | 1.0 | 426 / 15529.2 |
| continue | 1.0 | 426 / 15565.4 |
| self_repair | 1.0 | 423 / 6429.3 |
| internal_restart | 1.0 | 821 / 21832.5 |
| F3 | 1.0 | 421 / 5921.1 |
| matched_abort | 1.0 | 498 / 6017.4 |
| expand | 1.0 | 530 / 7390.6 |

## math500:test/intermediate_algebra/1849.json

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | 0.0 | 1102 / 40365.0 |
| continue | 0.0 | 1102 / 40044.9 |
| self_repair | 0.0 | 1021 / 29092.7 |
| internal_restart | 0.0 | 1573 / 50162.5 |
| F3 | 0.0 | 1152 / 33310.9 |
| matched_abort | 0.0 | 1219 / 32734.0 |
| expand | 0.0 | 1240 / 34088.2 |

## math500:test/intermediate_algebra/2146.json

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | 1.0 | 1466 / 52889.9 |
| continue | 1.0 | 1466 / 53418.2 |
| self_repair | 0.0 | 1711 / 53932.9 |
| internal_restart | 1.0 | 1875 / 60448.7 |
| F3 | 1.0 | 1437 / 42913.5 |
| matched_abort | 1.0 | 1565 / 44317.1 |
| expand | 1.0 | 1549 / 43566.7 |

## math500:test/intermediate_algebra/582.json

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | 0.0 | 2321 / 84353.2 |
| continue | 0.0 | 2321 / 85427.6 |
| self_repair | 0.0 | 4096 / 143679.9 |
| internal_restart | 0.0 | 2184 / 72639.2 |
| F3 | 1.0 | 1891 / 60036.0 |
| matched_abort | 0.0 | 4096 / 137538.9 |
| expand | 0.0 | 1413 / 38270.5 |

## math500:test/intermediate_algebra/662.json

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | 0.0 | 4096 / 149561.0 |
| continue | 0.0 | 4096 / 149492.4 |
| self_repair | 0.0 | 3983 / 139922.5 |
| internal_restart | 0.0 | 4096 / 143680.0 |
| F3 | 0.0 | 4096 / 140341.1 |
| matched_abort | 0.0 | 4096 / 142655.6 |
| expand | 0.0 | 4096 / 139989.5 |

## math500:test/number_theory/1002.json

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | 1.0 | 947 / 34364.3 |
| continue | 1.0 | 947 / 34650.3 |
| self_repair | 1.0 | 1177 / 33086.1 |
| internal_restart | 1.0 | 1415 / 42388.2 |
| F3 | 1.0 | 1069 / 28610.9 |
| matched_abort | 1.0 | 1123 / 24435.3 |
| expand | 1.0 | 1417 / 36278.0 |

## math500:test/number_theory/1065.json

[完整输入、Work、Draft 及后续](../../CASE_STUDIES.md)

| 条件 | 判定 | tokens / ms |
|---|---|---:|
| standard | 1.0 | 1167 / 42497.2 |
| continue | 1.0 | 1167 / 42555.0 |
| self_repair | 1.0 | 1192 / 34693.6 |
| internal_restart | 1.0 | 1562 / 49441.4 |
| F3 | 1.0 | 1204 / 34865.7 |
| matched_abort | 1.0 | 1335 / 35361.4 |
| expand | 1.0 | 1325 / 35844.0 |
