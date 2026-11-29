Locked evaluation files (sealed, with sha256 in PROTOCOL.md and LOCK.json).

| file | n | sha256 |
|---|---|---|
| exam_bfcl.jsonl | 2040 | d75a567816a8b103f7fdab86affe1b288b9c75b847a6ed56f109715a87de8abf |
| teach_bfcl.jsonl | 200 | 21c0815605edd30e6a394268c01c27d0610c9e6d2b988ecba05b1046d5016c92 |
| annot_bfcl.jsonl | 30 | ed5115104ff21542f7eec2484cf04e85645d9821df8256b7ce4e2e05cb67bc6c |

Source: BFCL_v3 (Berkeley Function Calling Leaderboard, ShishirPatil/gorilla commit
70b6a4a2144597b1f99d1f4d3185d35d7ee532a4), files BFCL_v3_simple / multiple / live_multiple /
parallel / parallel_multiple / live_parallel / live_parallel_multiple / irrelevance /
live_irrelevance. Calibration and development never read these files; deduped by id.
Samplers: sorted-by-id, random.Random(1234).shuffle, first-N per kind.
