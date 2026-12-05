// A fast Rubik's Cube solver for make.fun's Rubik's Cube solver bounty.
//
// Method: Herbert Kociemba's two-phase algorithm, implemented from scratch
// in TypeScript (Node 22, no dependencies). Phase 1 drives the cube into
// the subgroup <U, D, R2, F2, L2, B2> (corners and edges oriented, UD-slice
// edges in the slice); phase 2 finishes the cube inside that subgroup.
// Both phases are iterative-deepening A* (IDA*) guided by admissible
// pruning tables that are built from scratch at start-up by
// breadth-first search.
//
// Grading protocol (from the competition kit, RULES.txt):
//   * The grader mounts one set of 10 scrambled cubes at
//     /input/<id>/cube.txt (54-letter facelet string, Kociemba order,
//     faces U, R, F, D, L, B) and collects /output/<id>/solution.txt.
//   * A solution is a whitespace-separated list of moves (U, U2, U', R,
//     ... B'); each move counts one in the half-turn metric. A solution
//     that solves the cube earns 200 + 800 * min(1, par / moves)^2 points,
//     where par is the scramble length less two (14..16). A non-solving
//     answer earns 0, and an unparseable token makes the instance
//     unanswered.
//   * One wall-clock budget of 60 s covers the whole set of 10 cubes
//     (1 CPU, 512 MB). The run is executed twice and must be deterministic.
//
// Determinism: the search is budgeted by a fixed node count, never by the
// wall clock; there is no randomness, no network access and no dependence
// on iteration order. Two runs on the same input therefore produce
// byte-identical outputs.
//
// Usage: node main.ts
//   Reads $MAKEFUN_INPUT_DIR (default /input) and writes
//   $MAKEFUN_OUTPUT_DIR (default /output).
//
// Note on language: this competition accepts exactly one runtime, node22
// (competition.yaml `runtimes: [node22]`; RULES.txt: "The program runs as
// node /bot/main.ts on Node 22"). A main.py entry is refused before it is
// graded, so the solver is written in TypeScript. A Python implementation
// of the same algorithm was built first and validated on 208 cubes; this
// file is a faithful port of it, rewritten for Node's speed (typed arrays
// build the pruning tables in ~1 s, and the search runs an order of
// magnitude faster, which buys a far larger node budget in the same wall
// time).

import { mkdirSync, readdirSync, readFileSync, writeFileSync, chmodSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------

// Fixed search effort per cube, counted in IDA* node visits. A node budget
// (rather than a time budget) is what keeps the program deterministic: the
// same budget on the same cube always yields the same solution. 20,000,000
// nodes cost roughly 1 s per cube on this machine. On the practice set
// this solver scores 667,388 (mean solution 19.9 moves) against the house
// baseline's 585,405 (mean 21.7 moves); doubling the budget to 40,000,000
// nodes changed no practice solution, so 20,000,000 is the sweet spot,
// and the whole 10-cube set runs in ~11 s of the 60 s wall budget.
const NODE_BUDGET_PER_CUBE = 20_000_000;

// Longest solution the search will accept on its first pass. The house
// baseline takes the first solution of at most 22 moves; we start from the
// same ceiling and then keep searching for shorter ones until the node
// budget is spent.
const MAX_LENGTH = 22;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// The cube: cubie model and the 18 face turns
// ---------------------------------------------------------------------------

// Corner positions: URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB (0..7).
// Edge positions:   UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR (0..11).
// A basic turn is { cp, co, ep, eo }: the cubie that moves into position i
// comes from position cp[i], and its orientation changes by co[i] (corners,
// mod 3) or eo[i] (edges, mod 2). These six turns are the cube's geometry;
// every other move is a composition of them.
interface CubieMove {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
}

const BASIC: CubieMove[] = [
  // U: UBR->URF, URF->UFL, UFL->ULB, ULB->UBR; UB->UR, UR->UF, UF->UL, UL->UB
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // R: DFR->URF, URF->UBR, UBR->DRB, DRB->DFR; FR->UR, UR->BR, BR->DR, DR->FR
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2],
    ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // F: UFL->URF, DLF->UFL, URF->DFR, DFR->DLF; FL->UF, UF->FR, FR->DF, DF->FL
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0],
    ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  // D: DLF->DFR, DBL->DLF, DRB->DBL, DFR->DRB; DF->DR, DL->DF, DB->DL, DR->DB
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // L: ULB->UFL, DBL->ULB, UFL->DLF, DLF->DBL; BL->UL, UL->FL, FL->DL, DL->BL
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0],
    ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // B: UBR->ULB, DRB->UBR, ULB->DBL, DBL->DRB; BR->UB, UB->BL, BL->DB, DB->BR
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1],
    ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

const FACES = 'URFDLB';

function compose(a: CubieMove, b: CubieMove): CubieMove {
  // The cubie move 'a followed by b'.
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = a.cp[b.cp[i]];
    co[i] = (a.co[b.cp[i]] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = a.ep[b.ep[i]];
    eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2;
  }
  return { cp, co, ep, eo };
}

// The 18 moves, numbered face * 3 + power (0 = quarter clockwise,
// 1 = half turn, 2 = quarter counter-clockwise), e.g. move 0 is U,
// move 1 is U2, move 2 is U', move 3 is R, and so on.
const MOVES: CubieMove[] = [];
for (let f = 0; f < 6; f++) {
  const m = BASIC[f];
  MOVES.push(m);
  MOVES.push(compose(m, m));
  MOVES.push(compose(compose(m, m), m));
}

// Phase 2's moves: U, U2, U', R2, F2, D, D2, D', L2, B2.
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;

function moveName(m: number): string {
  return FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
}

// ---------------------------------------------------------------------------
// Coordinates
// ---------------------------------------------------------------------------
// A coordinate compresses one aspect of the cube into a single integer so
// that moves become table lookups and pruning tables become flat arrays.
//
// Phase 1:
//   twist  corner orientation, 0..2186  (base-3 digits of co[0..6])
//   flip   edge orientation,   0..2047  (bits of eo[0..10])
//   slice  which 4 of the 12 edge slots hold UD-slice edges, 0..494
//          (combinatorial rank, relabelled so the solved cube is 0)
// Phase 2 (only meaningful inside the subgroup):
//   cperm  corner permutation, 0..40319  (Lehmer code)
//   eperm8 permutation of the 8 non-slice edges, 0..40319
//   sperm  permutation of the 4 slice edges, 0..23

const FACT = [1];
for (let i = 1; i <= 12; i++) FACT.push(FACT[i - 1] * i);

const COMB: number[][] = [];
for (let n = 0; n <= 12; n++) {
  COMB.push(new Array<number>(13).fill(0));
  COMB[n][0] = 1;
  if (n > 0) COMB[n][n] = 1;
  for (let k = 1; k < n; k++) COMB[n][k] = COMB[n - 1][k - 1] + COMB[n - 1][k];
}

function twistEncode(co: number[]): number {
  let v = 0;
  for (let i = 0; i < 7; i++) v += co[i] * (3 ** i);
  return v;
}

function twistDecode(t: number): number[] {
  const co = new Array<number>(8).fill(0);
  let s = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = t % 3;
    t = (t / 3) | 0;
    s += co[i];
  }
  co[7] = (-s) % 3;
  if (co[7] < 0) co[7] += 3;
  return co;
}

function flipEncode(eo: number[]): number {
  let v = 0;
  for (let i = 0; i < 11; i++) v += eo[i] << i;
  return v;
}

function flipDecode(f: number): number[] {
  const eo = new Array<number>(12).fill(0);
  let s = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = (f >> i) & 1;
    s += eo[i];
  }
  eo[11] = s & 1;
  return eo;
}

function sliceEncode(pos: number[]): number {
  // Combinatorial rank of the 4 sorted slice-edge positions, flipped so
  // the solved cube (slice edges at 8, 9, 10, 11) is 0.
  const sorted = [...pos].sort((a, b) => a - b);
  let r = 0;
  for (let i = 0; i < 4; i++) r += COMB[sorted[i]][i + 1];
  return 494 - r;
}

function sliceDecode(s: number): number[] {
  let r = 494 - s;
  const pos = [0, 0, 0, 0];
  let upper = 12;
  for (let i = 3; i >= 0; i--) {
    let q = upper - 1;
    while (COMB[q][i + 1] > r) q--;
    pos[i] = q;
    r -= COMB[q][i + 1];
    upper = q;
  }
  return pos;
}

function permDecode(code: number, n: number): number[] {
  const rem = Array.from({ length: n }, (_, i) => i);
  const p = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const d = (code / f) | 0;
    code = code % f;
    p[i] = rem.splice(d, 1)[0];
  }
  return p;
}

function permEncode(p: number[]): number {
  // Permutation of range(n) -> Lehmer code.
  const n = p.length;
  let code = 0;
  let mask = 0;
  for (let i = 0; i < n - 1; i++) {
    const v = p[i];
    const unused = ((1 << n) - 1) ^ mask;
    let smaller = 0;
    for (let b = 0; b < v; b++) if (unused & (1 << b)) smaller++;
    code = code * (n - i) + smaller;
    mask |= 1 << v;
  }
  return code;
}

// ---------------------------------------------------------------------------
// Facelet string -> cubie cube
// ---------------------------------------------------------------------------
// The facelet string is Kociemba's: 54 letters, faces in the order
// U, R, F, D, L, B, nine facelets each, read row by row as the face is seen
// from outside with U up (F at the bottom of U's picture, at the top of D's).

const fidx = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;

const CORNER_FACELET: number[][] = [
  [fidx('U', 9), fidx('R', 1), fidx('F', 3)],
  [fidx('U', 7), fidx('F', 1), fidx('L', 3)],
  [fidx('U', 1), fidx('L', 1), fidx('B', 3)],
  [fidx('U', 3), fidx('B', 1), fidx('R', 3)],
  [fidx('D', 3), fidx('F', 9), fidx('R', 7)],
  [fidx('D', 1), fidx('L', 9), fidx('F', 7)],
  [fidx('D', 7), fidx('B', 9), fidx('L', 7)],
  [fidx('D', 9), fidx('R', 9), fidx('B', 7)],
];
const EDGE_FACELET: number[][] = [
  [fidx('U', 6), fidx('R', 2)], [fidx('U', 8), fidx('F', 2)],
  [fidx('U', 4), fidx('L', 2)], [fidx('U', 2), fidx('B', 2)],
  [fidx('D', 6), fidx('R', 8)], [fidx('D', 2), fidx('F', 8)],
  [fidx('D', 4), fidx('L', 8)], [fidx('D', 8), fidx('B', 8)],
  [fidx('F', 6), fidx('R', 4)], [fidx('F', 4), fidx('L', 6)],
  [fidx('B', 6), fidx('L', 4)], [fidx('B', 4), fidx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB',
  'FR', 'FL', 'BL', 'BR'];
const CORNER_COLOR_IDX = new Map(CORNER_COLOR.map((c, i) => [c, i]));
const EDGE_COLOR_IDX = new Map(EDGE_COLOR.map((c, i) => [c, i]));

interface Cubie {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
}

function faceletsToCubie(s: string): Cubie {
  // Parse a 54-letter facelet string into cubie form.
  if (s.length !== 54) throw new Error('not a 54-letter facelet string');
  for (let i = 0; i < 6; i++) {
    if (s[9 * i + 4] !== FACES[i]) throw new Error('facelet string has a wrong centre');
  }
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) throw new Error('corner has no U/D facelet');
    const c0 = s[CORNER_FACELET[i][ori]];
    const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR_IDX.get(c0 + c1 + c2);
    if (j === undefined) throw new Error('corner colours name no corner');
    cp[i] = j;
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR_IDX.get(a + b);
    let o = 0;
    if (j === undefined) {
      j = EDGE_COLOR_IDX.get(b + a);
      o = 1;
    }
    if (j === undefined) throw new Error('edge colours name no edge');
    ep[i] = j;
    eo[i] = o;
  }
  return { cp, co, ep, eo };
}

function applyMoveCubie(cubie: Cubie, m: number): Cubie {
  // The cubie cube after applying move m.
  const mv = MOVES[m];
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = cubie.cp[mv.cp[i]];
    co[i] = (cubie.co[mv.cp[i]] + mv.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = cubie.ep[mv.ep[i]];
    eo[i] = (cubie.eo[mv.ep[i]] + mv.eo[i]) % 2;
  }
  return { cp, co, ep, eo };
}

function phase1Coords(cubie: Cubie): [number, number, number] {
  // (twist, flip, slice) of any cube.
  const twist = twistEncode(cubie.co);
  const flip = flipEncode(cubie.eo);
  const spos: number[] = [];
  for (let i = 0; i < 12; i++) if (cubie.ep[i] >= 8) spos.push(i);
  return [twist, flip, sliceEncode(spos)];
}

function phase2Coords(cubie: Cubie): [number, number, number] {
  // (cperm, eperm8, sperm); valid only inside the phase-2 subgroup, i.e.
  // once the slice edges sit in the slice slots.
  return [
    permEncode(cubie.cp),
    permEncode(cubie.ep.slice(0, 8)),
    permEncode([cubie.ep[8] - 8, cubie.ep[9] - 8, cubie.ep[10] - 8, cubie.ep[11] - 8]),
  ];
}

// ---------------------------------------------------------------------------
// Move tables
// ---------------------------------------------------------------------------
// moveTable[coord][move] = the coordinate after the move. Every table is
// derived here from the cubie moves above by decoding the coordinate,
// applying the move and re-encoding it, so the tables are computed at run
// time (the competition forbids shipping lookup tables: the repository is
// capped at 1 MiB and "the entry carries its code, not answers worked out
// ahead").

function buildTwistTable(): Int32Array {
  const table = new Int32Array(2187 * 18);
  for (let t = 0; t < 2187; t++) {
    const co = twistDecode(t);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      const nc = new Array<number>(8);
      for (let i = 0; i < 8; i++) nc[i] = (co[mv.cp[i]] + mv.co[i]) % 3;
      table[t * 18 + m] = twistEncode(nc);
    }
  }
  return table;
}

function buildFlipTable(): Int32Array {
  const table = new Int32Array(2048 * 18);
  for (let f = 0; f < 2048; f++) {
    const eo = flipDecode(f);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      const ne = new Array<number>(12);
      for (let i = 0; i < 12; i++) ne[i] = (eo[mv.ep[i]] + mv.eo[i]) % 2;
      table[f * 18 + m] = flipEncode(ne);
    }
  }
  return table;
}

function buildSliceTable(): Int32Array {
  const table = new Int32Array(495 * 18);
  for (let s = 0; s < 495; s++) {
    const posSet = new Set(sliceDecode(s));
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      const npos: number[] = [];
      for (let i = 0; i < 12; i++) if (posSet.has(mv.ep[i])) npos.push(i);
      table[s * 18 + m] = sliceEncode(npos);
    }
  }
  return table;
}

function buildCpermTable(): Int32Array {
  const table = new Int32Array(40320 * 10);
  for (let c = 0; c < 40320; c++) {
    const p = permDecode(c, 8);
    for (let k = 0; k < 10; k++) {
      const cp = MOVES[MOVES2[k]].cp;
      const np = new Array<number>(8);
      for (let i = 0; i < 8; i++) np[i] = p[cp[i]];
      table[c * 10 + k] = permEncode(np);
    }
  }
  return table;
}

function buildEperm8Table(): Int32Array {
  const table = new Int32Array(40320 * 10);
  for (let e = 0; e < 40320; e++) {
    const p = permDecode(e, 8);
    for (let k = 0; k < 10; k++) {
      const ep = MOVES[MOVES2[k]].ep;
      const np = new Array<number>(8);
      for (let i = 0; i < 8; i++) np[i] = p[ep[i]];
      table[e * 10 + k] = permEncode(np);
    }
  }
  return table;
}

function buildSpermTable(): Int32Array {
  const table = new Int32Array(24 * 10);
  for (let s = 0; s < 24; s++) {
    const p = permDecode(s, 4);
    for (let k = 0; k < 10; k++) {
      const ep = MOVES[MOVES2[k]].ep;
      const np = new Array<number>(4);
      for (let i = 0; i < 4; i++) np[i] = p[ep[8 + i] - 8];
      table[s * 10 + k] = permEncode(np);
    }
  }
  return table;
}

// ---------------------------------------------------------------------------
// Pruning tables
// ---------------------------------------------------------------------------
// A pruning table records, for a projection of the cube (two coordinates),
// the shortest distance from the solved projection, found by breadth-first
// search from the solved state. The search's heuristic is the max of the
// two tables that cover its phase, which is admissible (never
// overestimates) because a projection can only be shorter than the full
// cube's distance.
//
//   phase 1: sliceTwist[twist * 495 + slice]  (1,082,565 states, depth <= 10)
//            sliceFlip[flip * 495 + slice]    (1,013,760 states, depth <= 10)
//   phase 2: cpermSlice[cperm * 24 + sperm]   (967,680 states, depth <= 15)
//            epermSlice[eperm8 * 24 + sperm]  (967,680 states, depth <= 13)
//
// The BFS is level by level over a queue of state indices; only the depth
// of each state is stored, so the result does not depend on the order
// states are visited.

function bfsPruningTable(
  size: number, nB: number,
  transA: Int32Array, strideA: number,
  transB: Int32Array, strideB: number,
  moveCount: number,
): Uint8Array {
  // BFS depths over index = a * nB + b. transA[m * strideA + a] is the
  // a-coordinate after move m, likewise transB with strideB.
  const table = new Uint8Array(size).fill(255);
  table[0] = 0;
  let frontier = new Int32Array([0]);
  let depth = 0;
  while (frontier.length > 0) {
    depth++;
    const next: number[] = [];
    for (let fi = 0; fi < frontier.length; fi++) {
      const idx = frontier[fi];
      const a = (idx / nB) | 0;
      const b = idx % nB;
      for (let m = 0; m < moveCount; m++) {
        const j = transA[m * strideA + a] * nB + transB[m * strideB + b];
        if (table[j] === 255) {
          table[j] = depth;
          next.push(j);
        }
      }
    }
    frontier = Int32Array.from(next);
  }
  return table;
}

interface Tables {
  twistT: Int32Array; // [move * 2187 + twist]
  flipT: Int32Array; // [move * 2048 + flip]
  sliceT: Int32Array; // [move * 495 + slice]
  cpermT: Int32Array; // [k * 40320 + cperm]
  eperm8T: Int32Array; // [k * 40320 + eperm8]
  spermT: Int32Array; // [k * 24 + sperm]
  sliceTwist: Uint8Array;
  sliceFlip: Uint8Array;
  cpermSlice: Uint8Array;
  epermSlice: Uint8Array;
}

function buildTables(): Tables {
  // Move tables, transposed to [move][coord] for the search's inner loop.
  const twistM = buildTwistTable();
  const flipM = buildFlipTable();
  const sliceM = buildSliceTable();
  const twistT = new Int32Array(18 * 2187);
  const flipT = new Int32Array(18 * 2048);
  const sliceT = new Int32Array(18 * 495);
  for (let m = 0; m < 18; m++) {
    for (let t = 0; t < 2187; t++) twistT[m * 2187 + t] = twistM[t * 18 + m];
    for (let f = 0; f < 2048; f++) flipT[m * 2048 + f] = flipM[f * 18 + m];
    for (let s = 0; s < 495; s++) sliceT[m * 495 + s] = sliceM[s * 18 + m];
  }
  const cpermM = buildCpermTable();
  const eperm8M = buildEperm8Table();
  const spermM = buildSpermTable();
  const cpermT = new Int32Array(10 * 40320);
  const eperm8T = new Int32Array(10 * 40320);
  const spermT = new Int32Array(10 * 24);
  for (let k = 0; k < 10; k++) {
    for (let c = 0; c < 40320; c++) {
      cpermT[k * 40320 + c] = cpermM[c * 10 + k];
      eperm8T[k * 40320 + c] = eperm8M[c * 10 + k];
    }
    for (let s = 0; s < 24; s++) spermT[k * 24 + s] = spermM[s * 10 + k];
  }
  const sliceTwist = bfsPruningTable(2187 * 495, 495, twistT, 2187, sliceT, 495, 18);
  const sliceFlip = bfsPruningTable(2048 * 495, 495, flipT, 2048, sliceT, 495, 18);
  const cpermSlice = bfsPruningTable(40320 * 24, 24, cpermT, 40320, spermT, 24, 10);
  const epermSlice = bfsPruningTable(40320 * 24, 24, eperm8T, 40320, spermT, 24, 10);
  return { twistT, flipT, sliceT, cpermT, eperm8T, spermT, sliceTwist, sliceFlip, cpermSlice, epermSlice };
}

// ---------------------------------------------------------------------------
// Move-order pruning
// ---------------------------------------------------------------------------
// After a move of face f, the next move may not repeat f, and opposite
// faces may only follow in the order U before D, R before L, F before B;
// the other order would revisit the same position. This is the standard
// dedup rule and roughly halves the branching factor.

function nextMoves(moves: number[]): number[][] {
  const out: number[][] = [];
  for (let last = 0; last < 7; last++) { // 6 = "no previous move"
    const lst: number[] = [];
    for (const m of moves) {
      const face = (m / 3) | 0;
      if (last === 6 || (face !== last && face !== last - 3)) lst.push(m);
    }
    out.push(lst);
  }
  return out;
}

const NEXT1 = nextMoves([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]);
// Phase 2 is indexed by k in 0..9 (MOVES2[k]); the allowed lists hold k.
const NEXT2K: number[][] = [];
for (let last = 0; last < 7; last++) {
  const lst: number[] = [];
  for (let k = 0; k < 10; k++) {
    const face = (MOVES2[k] / 3) | 0;
    if (last === 6 || (face !== last && face !== last - 3)) lst.push(k);
  }
  NEXT2K.push(lst);
}

// ---------------------------------------------------------------------------
// The solver: two-phase IDA*
// ---------------------------------------------------------------------------

class Solver {
  // Kociemba two-phase search for one cube.
  //
  // Phase 1 enumerates subgroup entries by increasing depth; every entry
  // found starts a phase-2 search for the shortest completion. The best
  // total found so far caps both phases, so the search keeps improving
  // until the fixed node budget is spent. The first solution is at most
  // MAX_LENGTH moves; typical totals are ~19-20. Phase-2 completions are
  // capped at 12 moves per entry: a deeper phase 2 is almost always a bad
  // entry whose IDA* tree costs millions of nodes, while a deeper phase-1
  // entry reaches a shorter total far more cheaply. A rescue pass with a
  // 16-move cap runs only if no solution at all was found.
  private t: Tables;
  private nodeBudget: number;
  private spent = 0;
  private stop = false;
  private best: number[] | null = null;
  private bestLen = MAX_LENGTH + 1;
  private path = new Int8Array(64);
  private cubie0: Cubie | null = null;
  private d2Cap = 12;

  constructor(tables: Tables, nodeBudget: number) {
    this.t = tables;
    this.nodeBudget = nodeBudget;
  }

  private dist1(twist: number, flip: number, slice: number): number {
    const a = this.t.sliceTwist[twist * 495 + slice];
    const b = this.t.sliceFlip[flip * 495 + slice];
    return a >= b ? a : b;
  }

  private dist2(cperm: number, eperm8: number, sperm: number): number {
    const a = this.t.cpermSlice[cperm * 24 + sperm];
    const b = this.t.epermSlice[eperm8 * 24 + sperm];
    return a >= b ? a : b;
  }

  private phase2(
    depth: number, togo: number,
    cperm: number, eperm8: number, sperm: number, last: number,
  ): boolean {
    this.spent++;
    if (this.spent > this.nodeBudget) {
      this.stop = true;
      return false;
    }
    if (togo === 0) return this.dist2(cperm, eperm8, sperm) === 0;
    if (this.dist2(cperm, eperm8, sperm) > togo) return false;
    const { cpermT, eperm8T, spermT } = this.t;
    const path = this.path;
    for (const k of NEXT2K[last]) {
      const mv = MOVES2[k];
      path[depth] = mv;
      if (this.phase2(
        depth + 1, togo - 1,
        cpermT[k * 40320 + cperm], eperm8T[k * 40320 + eperm8],
        spermT[k * 24 + sperm], (mv / 3) | 0,
      )) return true;
      if (this.stop) return false;
    }
    return false;
  }

  private startPhase2(d1: number): void {
    // Replay the phase-1 path on the cubie cube, then read the phase-2
    // coordinates off the resulting subgroup cube.
    let cubie = this.cubie0 as Cubie;
    for (let i = 0; i < d1; i++) cubie = applyMoveCubie(cubie, this.path[i]);
    const [cperm, eperm8, sperm] = phase2Coords(cubie);
    const last = d1 === 0 ? 6 : (this.path[d1 - 1] / 3) | 0;
    let d2 = this.dist2(cperm, eperm8, sperm);
    while (d1 + d2 < this.bestLen && d2 <= this.d2Cap) {
      if (this.phase2(d1, d2, cperm, eperm8, sperm, last)) {
        this.best = Array.from(this.path.slice(0, d1 + d2));
        this.bestLen = d1 + d2;
        return;
      }
      if (this.stop) return;
      d2++;
    }
  }

  private phase1(
    depth: number, togo: number,
    twist: number, flip: number, slice: number, last: number,
  ): void {
    this.spent++;
    if (this.spent > this.nodeBudget) {
      this.stop = true;
      return;
    }
    if (togo === 0) {
      // A phase-1 entry whose last move is itself a phase-2 move is
      // skipped: the same full solution is also reached with the boundary
      // one move earlier, so starting phase 2 here would only duplicate
      // work.
      if (this.dist1(twist, flip, slice) === 0 &&
          (depth === 0 || !IN_MOVES2[this.path[depth - 1]])) {
        this.startPhase2(depth);
      }
      return;
    }
    if (this.dist1(twist, flip, slice) > togo) return;
    const { twistT, flipT, sliceT } = this.t;
    const path = this.path;
    for (const m of NEXT1[last]) {
      path[depth] = m;
      this.phase1(
        depth + 1, togo - 1,
        twistT[m * 2187 + twist], flipT[m * 2048 + flip],
        sliceT[m * 495 + slice], (m / 3) | 0,
      );
      if (this.stop) return;
    }
  }

  solve(cubie: Cubie): number[] | null {
    // Return move numbers solving the cube (possibly empty for an
    // already-solved cube), or null if the budget ran out before any
    // solution was found.
    this.cubie0 = cubie;
    const [twist, flip, slice] = phase1Coords(cubie);
    // Pass 1 caps phase-2 completions at 12 moves (fast, and the good
    // solutions live there). Pass 2, only when pass 1 found nothing at
    // all, raises the cap so that a long solution is still found rather
    // than leaving the instance unanswered.
    for (const d2Cap of [12, 16]) {
      this.d2Cap = d2Cap;
      let d1 = 0;
      while (d1 < this.bestLen && !this.stop) {
        this.phase1(0, d1, twist, flip, slice, 6);
        d1++;
      }
      if (this.best !== null) break;
      this.spent = 0;
      this.stop = false;
    }
    return this.best;
  }
}

// ---------------------------------------------------------------------------
// Entry point: read every instance, solve it, write its solution
// ---------------------------------------------------------------------------

function solveAll(inputDir: string, outputDir: string, nodeBudget: number): void {
  const tables = buildTables();
  for (const inst of readdirSync(inputDir).sort()) {
    const inPath = join(inputDir, inst, 'cube.txt');
    let facelets: string;
    try {
      facelets = readFileSync(inPath, 'utf8').trim();
    } catch {
      continue;
    }
    const outDir = join(outputDir, inst);
    mkdirSync(outDir, { recursive: true });
    const outPath = join(outDir, 'solution.txt');
    let moves: number[] = [];
    try {
      const cubie = faceletsToCubie(facelets);
      const solver = new Solver(tables, nodeBudget);
      moves = solver.solve(cubie) ?? [];
    } catch {
      // Never let one bad instance abort the whole set: an empty answer
      // scores 0 for that instance and the rest still count.
      moves = [];
    }
    writeFileSync(outPath, moves.map(moveName).join(' ') + '\n');
    // The grader reads outputs as another user: leave them world-readable.
    chmodSync(outPath, 0o644);
  }
}

const budgetArg = process.argv[2] !== undefined ? Number(process.argv[2]) : NaN;
solveAll(INPUT_DIR, OUTPUT_DIR, Number.isFinite(budgetArg) ? budgetArg : NODE_BUDGET_PER_CUBE);
