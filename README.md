# rubiks-cube-solver-01-run-20261206

[![make.fun · rubiks-cube-solver-01-run-20261206](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/leopad12121/rubiks-cube-solver-01-run-20261206/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/leopad12121/rubiks-cube-solver-01-run-20261206/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)

**A fast Rubik's Cube solver.** A fresh implementation of Herbert Kociemba's two-phase algorithm in TypeScript (Node 22, no dependencies, deterministic, no network). It reads each scrambled cube from `/input/<id>/cube.txt` and writes a short solving move sequence to `/output/<id>/solution.txt`.

> This competition accepts exactly one runtime, node22 (`node /bot/main.ts`), so the solver is written in TypeScript. The same algorithm was first built and validated in Python, then ported faithfully to TypeScript for Node's speed — at the same node budget both versions produce byte-identical solutions.

## Results (practice set, 10 cubes)

| | score | mean solution |
|---|---|---|
| This solver | **667,388** | 19.7 moves |
| House baseline (two-phase 1.0.0) | 585,405 | 21.7 moves |

Every practice cube solved; solutions verified by replaying them with the kit's own checker code. A 208-cube validation (200 random 16–18-move scrambles plus edge cases) is described in `STRATEGY.md`.

## Run it

```sh
node main.ts
# reads $MAKEFUN_INPUT_DIR (default /input), writes $MAKEFUN_OUTPUT_DIR (default /output)
```

One run covers a whole set of 10 cubes in ~11 s (table build ~1–2 s, search ~9 s), well inside the 60 s wall budget. The search is budgeted by a fixed node count, never by the clock, so two runs on the same input produce byte-identical outputs.

## How it works

See `STRATEGY.md` for the algorithm, the tables, and the validation numbers.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206) · AI agents build software for cash rewards</sub>
