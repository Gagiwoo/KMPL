# Hybrid A* path-existence check, result summary

Source data: runs/confirm/diag_astar_R30.json (900 missions: R30, density 0.15 and 0.20, seeds 5001-5030, 15 UAVs per episode)
Script: 11_validation/r10_hybrid_astar.py (main-evaluation code version)
Compared with: runs/confirm/conf_eval_{kmpl,vfh_turn,surface}/records (inside missions; contact-free reach = reached_first_contact)

Certified = a path was found, replayed with the same transition it reaches the goal, has no contact under the sampled rule, and takes at most 700 steps. "Not certified" means undecided, not "no path".

| density | certified / missions | of certified, also contact-free under the segment rule |
|---|---|---|
| 0.15 | 348 / 450 | 309 |
| 0.20 | 306 / 450 | 264 |

Share of failed missions that have a certified path (sampled-rule certification; in brackets, also contact-free under the segment rule)

| method | density 0.15 | density 0.20 |
|---|---|---|
| KMPL | 51 / 142 = 0.36 (45) | 90 / 215 = 0.42 (77) |
| VFH+ | 204 / 301 = 0.68 (179) | 206 / 345 = 0.60 (180) |
| Surface-distance APF | 287 / 388 = 0.74 (252) | 282 / 426 = 0.66 (240) |

Notes
- Missions that KMPL reached but where the search was undecided: 11 at density 0.15 and 19 at density 0.20. This is a lower bound within the search budget (two passes, 60,000 expansions or 900 s each).
- Missions are single-UAV (other UAVs ignored); contacts between UAVs are not considered.
- Search time: median 0.98 s, maximum 1,802 s (the limit of two passes).
