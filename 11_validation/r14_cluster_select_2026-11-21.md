# r14 strong cluster: geometry selection (2026-11-21)

Rule fixed in planning file of 2026-11-21 before any geometry. VMR = 4x4 horizontal quadrat variance (ddof 1) / mean of obstacle-centre counts, median over seeds 5001-5030. No reach results used.

| layout | feasible (0.06/0.10/0.15) | VMR 0.06 | VMR 0.10 | VMR 0.15 | NN median 0.10 (m) | empty frac 0.10 | rule |
|---|---|---|---|---|---|---|---|
| uniform (reference) | 30/30/30 | 0.61 | 0.42 | 0.27 | 18.7 | 0.304 | ref |
| existing cluster m12 s20 (reference) | 30/30/30 | 3.33 | 2.45 | 1.22 | 18.0 | 0.348 | ref |
| m12 s20 | 30/30/30 | 3.45 | 2.29 | 1.52 | 18.0 | 0.353 | fail |
| m24 s20 | 30/30/30 | 6.64 | 4.65 | 3.06 | 17.6 | 0.404 | fail |
| m48 s20 | 30/30/30 | 11.36 | 8.71 | 5.13 | 17.2 | 0.457 | pass |
| m12 s14 | 30/30/30 | 4.42 | 3.30 | 2.47 | 17.4 | 0.399 | fail |
| m24 s14 | 30/30/30 | 8.56 | 6.72 | 4.75 | 17.0 | 0.463 | pass |
| m48 s14 | 30/1 (stop after 2)/30 | 14.62 | 10.59 | 7.83 | 16.9 | 0.519 | fail |
| m12 s10 | 30/30/30 | 5.74 | 4.39 | 3.34 | 17.0 | 0.461 | fail |
| m24 s10 | 30/30/12 (stop after 13) | 10.03 | 8.19 | 5.79 | 16.7 | 0.522 | fail |
| m48 s10 | 6 (stop after 7)/0 (stop after 1)/0 (stop after 1) | 17.33 | n/a | n/a | n/a | n/a | fail |

Selected: {'m': 48, 'sigma': 20.0}. Same selection with ddof 0: True ({'m': 48, 'sigma': 20.0}).
