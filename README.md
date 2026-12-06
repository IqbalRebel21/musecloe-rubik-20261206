# Rubik's Cube Solver — 6 December 2026

[![make.fun](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/IqbalRebel21/musecloe-rubik-20261206/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/IqbalRebel21/musecloe-rubik-20261206/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)

Herbert Kociemba's two-phase solver, written from scratch in TypeScript
(single file, `main.ts`, Node 22). Phase 1 drives the cube into the subgroup
`<U, D, R2, F2, L2, B2>`; phase 2 finishes inside it. The search is iterative
deepening with pruning tables and keeps the shortest solution found within a
deterministic node budget (nodes counted, never the wall clock, so two runs
write identical bytes).

## What is different from the 29 Nov entry

- **Combined (flip, twist) phase-1 pruning table** (4,478,976 entries, BFS
  depth 9) together with the slice-only table — a strictly stronger lower
  bound than `max(sliceFlip, sliceTwist)`, so the same node budget examines
  more phase-1 landings.
- **No landing guard**: a subgroup move can bring a non-subgroup state *into*
  the subgroup, so landings whose last phase-1 move is a subgroup move are
  genuine decompositions, not duplicates.
- **Two-sided search**: each of the three axes (U/D, R/L, F/B) is solved both
  forward and on the **inverse** cube; the inverse solution maps back by
  reversing and inverting the move sequence. The inverse view finds the
  optimal 16 for practice cube i010.

## Results (kit `grade-local`, `--driver process`)

| | score |
|---|---|
| House baseline (two-phase 1.0.0) | 585,405 |
| Old solver (29 Nov, 3 axes, 10M/orientation) | 682,179 |
| **This solver (3 axes × forward/inverse, 7M/search)** | **700,906** |

Per-instance points on the practice set: i001 767, i002 592, i003 650,
i004 634, i005 767, i006 634, i007 712, i008 699, i009 650, i010 903.
Solution lengths: 19, 20, 20, 19, 19, 19, 20, 19, 20, 16 (mean 19.1;
optimal on this set: 18, 16, 17, 16, 18, 15, 18, 17, 17, 16 — mean 16.8).

Runtime: 29.8 s of the 60 s wall on the practice set (two executions,
deterministic, byte-identical). Edge cases verified: solved cube → 0 moves,
random 20-move scrambles → 20 moves, 40-move scramble → 20 moves, every
solution verified by re-applying the moves.

Honest note: near-optimal (826k+, the last paid rank) needs symmetry
reduction or WASM speed, which a pure-JS entry cannot reach in the time
available. This is the strongest two-phase solver reachable here, and it
beats the house baseline by ~20%.

## Usage

`node main.ts` reads `/input/<id>/cube.txt` (54-letter facelet string,
Kociemba order U,R,F,D,L,B) and writes `/output/<id>/solution.txt` (moves
space-separated, half-turn metric, ≤ 1,024 bytes). `MAKEFUN_INPUT_DIR` /
`MAKEFUN_OUTPUT_DIR` override the paths for local testing.

## License

MIT — see `LICENSE`.
