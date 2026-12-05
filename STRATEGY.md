# Strategy: Kociemba two-phase solver in TypeScript

## Language note

This competition accepts exactly one runtime, node22
(`competition.yaml` `runtimes: [node22]`; RULES.txt: "The program runs as
`node /bot/main.ts` on Node 22"). The kit's `grade-local` refuses a
`main.py` entry outright, so the solver is written in TypeScript. The same
algorithm was first implemented and validated in Python (208 cubes, 100%
solve rate); the TypeScript file is a faithful port of it — at the same
2,000,000-node budget both versions produce byte-identical solutions on
the practice set (score 632,291 each). Node's speed then buys a far larger
node budget in the same wall time: 20,000,000 nodes per cube, ~11 s per
10-cube set.

## The scoring function drives everything

Each instance is scored `200 + 800 * min(1, par / moves)^2`, where `par` is
the scramble length less two (14–16) and `moves` is the solution length in
the half-turn metric. A solution at or under par earns the full 1,000
points; a 22-move solution against par 15 earns only ~572. The house
baseline (make.fun's two-phase 1.0.0, a port of cubejs) takes the **first**
solution of at most 22 moves, which lands at 22 moves on 8 of the 10
practice cubes (score 585,405). So the whole game is: find solutions a few
moves shorter than the baseline's first solution, on every cube, inside
one 60-second wall budget for 10 cubes.

## Algorithm

Herbert Kociemba's two-phase algorithm, implemented from scratch:

- **Phase 1** drives the cube into the subgroup `<U, D, R2, F2, L2, B2>`
  (corners and edges oriented, UD-slice edges in the slice) by
  iterative-deepening A* over the coordinates (corner twist 2187, edge
  flip 2048, slice-edge combination 495).
- **Phase 2** finishes the cube inside the subgroup by IDA* over
  (corner permutation 40320, non-slice edge permutation 40320, slice-edge
  permutation 24), using only the subgroup's 10 moves.
- Both phases are guided by admissible pruning tables (max of two
  projections per phase), built at start-up by breadth-first search from
  the solved state. Tables are computed at run time, never shipped: the
  competition caps the repository at 1 MiB and requires the entry to carry
  code, not precomputed answers.
- The search keeps improving: every phase-1 entry found starts a phase-2
  search, and the best total found so far caps both phases, until a fixed
  **node budget of 2,000,000 nodes per cube** is spent. A node budget
  (never a clock) is what makes the program deterministic — two runs on
  the same input produce byte-identical outputs, as the grader requires.

## Two design decisions that matter

1. **Phase-2 depth cap (12 moves).** A deep phase-2 search is almost
   always a bad entry: completing a shallow phase-1 entry in 14 moves
   costs ~2.6M nodes for a 22-move answer, while a deeper phase-1 entry
   reaches a shorter total far more cheaply. The cap keeps the search fast
   and the solutions short. A rescue pass with a 16-move cap runs only if
   no solution at all was found, so an instance is never left unanswered
   for lack of a long solution.
2. **Budget split.** Table build ~1–2 s + search ~9 s ≈ 11 s per 10-cube
   set on this machine, under a fifth of the 60 s wall budget. Doubling
   the node budget to 40,000,000 changed no practice solution, so
   20,000,000 is the sweet spot; the remaining margin covers a harder
   final set and a slower grader machine. Search time is bounded by
   construction (fixed node budget per cube), so a harder set cannot time
   the run out.

## Tables (all built at run time)

| table | states | max depth |
|---|---|---|
| sliceTwist (twist × slice) | 1,082,565 | 10 |
| sliceFlip (flip × slice) | 1,013,760 | 10 |
| cpermSlice (corner perm × slice perm) | 967,680 | 15 |
| epermSlice (edge perm × slice perm) | 967,680 | 13 |

Move tables are derived from the six face turns by decoding each
coordinate, applying the move and re-encoding it. The BFS that builds the
pruning tables works level by level with list comprehensions (C speed) and
set deduplication.

## Validation

Practice set (the kit's own 10 cubes, scored with the kit's scorer):

| instance | par | moves | points |
|---|---|---|---|
| i001 | 16 | 20 | 712.0 |
| i002 | 14 | 20 | 592.0 |
| i003 | 15 | 20 | 650.0 |
| i004 | 14 | 20 | 592.0 |
| i005 | 16 | 19 | 767.3 |
| i006 | 14 | 20 | 592.0 |
| i007 | 16 | 21 | 664.4 |
| i008 | 15 | 18 | 755.6 |
| i009 | 15 | 19 | 698.6 |
| i010 | 15 | 20 | 650.0 |
| **total** | | **mean 19.7** | **667,388** |

House baseline on the same set: 585,405 (mean 21.7 moves). Every solution
was verified by replaying it on the scrambled cube with the kit's own
checker code (`program/scorer/checker/cube.mjs`). At a 100,000,000-node
budget the practice score rises only to 672,250 (49 s per set), so the
20,000,000-node budget is kept.

Large validation: 200 random scrambles (lengths 16–18, same neighbour rule
as the competition generator, seeded) plus 8 edge cases (solved cube,
single moves, six U turns, checkerboard, Sune, superflip) — 208 cubes in
all — solved with the submitted `main.ts` and verified with the kit's Cube
implementation (`program/generator/subject/cube.mjs`, the same code the
grader's checker uses). Results:

- Solve rate: **208/208 (100%)**, 0 failures, 0 unparseable answers.
- Random scrambles (200): mean 19.55 moves, median 20, min 13, max 21.
- All 208 including edge cases: mean 18.98, median 20, min 0, max 22.
- Length distribution (all 208): 0×1, 1×4, 6×2, 13×1, 16×5, 17×3, 18×17,
  19×57, 20×80, 21×37, 22×1.
- Edge cases: solved cube → empty solution (0 moves); single U → `U'`;
  single R2 → `R2`; single F' → `F`; six U turns → `U2`; checkerboard →
  6 moves; Sune → 6 moves; superflip (20-move scramble) → 22 moves.
- Runtime: ~1 s per scramble (fixed 20,000,000-node budget), whole
  208-cube run ≈ 4 min including one ~2 s table build.
- Determinism: two full runs of the final code on the practice set
  produce byte-identical `solution.txt` files (checked with
  `grade-local`, which runs the entry twice as the server does).

The same algorithm was first validated in Python at a 2,000,000-node
budget (208/208 solved, random-scramble mean 20.2 moves); the TypeScript
port at 20,000,000 nodes improves the random-scramble mean to 19.55.
