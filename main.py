#!/usr/bin/env python3
"""A fast Rubik's Cube solver for make.fun's Rubik's Cube solver bounty.

Method: Herbert Kociemba's two-phase algorithm, implemented from scratch in
pure Python (standard library only).  Phase 1 drives the cube into the
subgroup <U, D, R2, F2, L2, B2> (corners and edges oriented, UD-slice edges
in the slice); phase 2 finishes the cube inside that subgroup.  Both phases
are iterative-deepening A* (IDA*) guided by admissible pruning tables that
are built from scratch at start-up by breadth-first search.

Grading protocol (from the competition kit, RULES.txt):
  * The grader mounts one set of 10 scrambled cubes at /input/<id>/cube.txt
    (54-letter facelet string, Kociemba order, faces U, R, F, D, L, B) and
    collects /output/<id>/solution.txt for each.
  * A solution is a whitespace-separated list of moves (U, U2, U', R, ...
    B'); each move counts one in the half-turn metric.  A solution that
    solves the cube earns 200 + 800 * min(1, par / moves)^2 points, where
    par is the scramble length less two (14..16).  A non-solving answer
    earns 0, and an unparseable token makes the instance unanswered.
  * One wall-clock budget of 60 s covers the whole set of 10 cubes
    (1 CPU, 512 MB).  The run is executed twice and must be deterministic.

Determinism: the search is budgeted by a fixed node count, never by the
wall clock; there is no randomness, no network access and no dependence on
iteration order of sets (the pruning tables record only BFS depths, which
do not depend on visit order).  Two runs on the same input therefore
produce byte-identical outputs.

Usage: python3 main.py
  Reads $MAKEFUN_INPUT_DIR (default /input) and writes
  $MAKEFUN_OUTPUT_DIR (default /output).
"""

import os
import sys

# --------------------------------------------------------------------------
# Tunables
# --------------------------------------------------------------------------

# Fixed search effort per cube, counted in IDA* node visits.  A node budget
# (rather than a time budget) is what keeps the program deterministic: the
# same budget on the same cube always yields the same solution.  2,000,000
# nodes cost roughly 1.1 s per cube on this machine.  On the practice set
# this solver scores 632,291 (mean solution 20.5 moves) against the house
# baseline's 585,405 (mean 21.7 moves); doubling the budget to 4,000,000
# nodes changed no practice solution, so 2,000,000 is the sweet spot.
NODE_BUDGET_PER_CUBE = 2_000_000

# Longest solution the search will accept on its first pass.  The house
# baseline takes the first solution of at most 22 moves; we start from the
# same ceiling and then keep searching for shorter ones until the node
# budget is spent.
MAX_LENGTH = 22

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

# --------------------------------------------------------------------------
# The cube: cubie model and the 18 face turns
# --------------------------------------------------------------------------

# Corner positions: URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB (0..7).
# Edge positions:   UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR (0..11).
# A basic turn is (cp, co, ep, eo): the cubie that moves into position i
# comes from position cp[i], and its orientation changes by co[i] (corners,
# mod 3) or eo[i] (edges, mod 2).  These six turns are the cube's geometry;
# every other move is a composition of them.
BASIC = [
    # U: UBR->URF, URF->UFL, UFL->ULB, ULB->UBR; UB->UR, UR->UF, UF->UL, UL->UB
    ([3, 0, 1, 2, 4, 5, 6, 7], [0, 0, 0, 0, 0, 0, 0, 0],
     [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], [0] * 12),
    # R: DFR->URF, URF->UBR, UBR->DRB, DRB->DFR; FR->UR, UR->BR, BR->DR, DR->FR
    ([4, 1, 2, 0, 7, 5, 6, 3], [2, 0, 0, 1, 1, 0, 0, 2],
     [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], [0] * 12),
    # F: UFL->URF, DLF->UFL, URF->DFR, DFR->DLF; FL->UF, UF->FR, FR->DF, DF->FL
    ([1, 5, 2, 3, 0, 4, 6, 7], [1, 2, 0, 0, 2, 1, 0, 0],
     [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0]),
    # D: DLF->DFR, DBL->DLF, DRB->DBL, DFR->DRB; DF->DR, DL->DF, DB->DL, DR->DB
    ([0, 1, 2, 3, 5, 6, 7, 4], [0, 0, 0, 0, 0, 0, 0, 0],
     [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], [0] * 12),
    # L: ULB->UFL, DBL->ULB, UFL->DLF, DLF->DBL; BL->UL, UL->FL, FL->DL, DL->BL
    ([0, 2, 6, 3, 4, 1, 5, 7], [0, 1, 2, 0, 0, 2, 1, 0],
     [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], [0] * 12),
    # B: UBR->ULB, DRB->UBR, ULB->DBL, DBL->DRB; BR->UB, UB->BL, BL->DB, DB->BR
    ([0, 1, 3, 7, 4, 5, 2, 6], [0, 0, 1, 2, 0, 0, 2, 1],
     [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1]),
]

FACES = "URFDLB"


def _compose(a, b):
    """The cubie move 'a followed by b'."""
    cp = [a[0][b[0][i]] for i in range(8)]
    co = [(a[1][b[0][i]] + b[1][i]) % 3 for i in range(8)]
    ep = [a[2][b[2][i]] for i in range(12)]
    eo = [(a[3][b[2][i]] + b[3][i]) % 2 for i in range(12)]
    return (cp, co, ep, eo)


# The 18 moves, numbered face * 3 + power (0 = quarter clockwise,
# 1 = half turn, 2 = quarter counter-clockwise), e.g. move 0 is U,
# move 1 is U2, move 2 is U', move 3 is R, and so on.
MOVES = []
for _f in range(6):
    _m = BASIC[_f]
    MOVES.append(_m)
    MOVES.append(_compose(_m, _m))
    MOVES.append(_compose(_compose(_m, _m), _m))

# Phase 2's moves: U, U2, U', R2, F2, D, D2, D', L2, B2.
MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16]
IN_MOVES2 = [False] * 18
for _m in MOVES2:
    IN_MOVES2[_m] = True


def move_name(m):
    """'U', 'U2', \"U'\", 'R', ... for move number m."""
    return FACES[m // 3] + ["", "2", "'"][m % 3]


# --------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------
# A coordinate compresses one aspect of the cube into a single integer so
# that moves become table lookups and pruning tables become flat arrays.
#
# Phase 1:
#   twist  corner orientation, 0..2186  (base-3 digits of co[0..6])
#   flip   edge orientation,   0..2047  (bits of eo[0..10])
#   slice  which 4 of the 12 edge slots hold UD-slice edges, 0..494
#          (combinatorial rank, relabelled so the solved cube is 0)
# Phase 2 (only meaningful inside the subgroup):
#   cperm  corner permutation, 0..40319  (Lehmer code)
#   eperm8 permutation of the 8 non-slice edges, 0..40319
#   sperm  permutation of the 4 slice edges, 0..23

FACT = [1]
for _i in range(1, 13):
    FACT.append(FACT[-1] * _i)

_Comb = [[0] * 13 for _ in range(13)]
for _n in range(13):
    _Comb[_n][0] = _Comb[_n][_n] = 1
    for _k in range(1, _n):
        _Comb[_n][_k] = _Comb[_n - 1][_k - 1] + _Comb[_n - 1][_k]


def twist_encode(co):
    v = 0
    for i in range(7):
        v += co[i] * (3 ** i)
    return v


def twist_decode(t):
    co = [0] * 8
    s = 0
    for i in range(7):
        co[i] = t % 3
        t //= 3
        s += co[i]
    co[7] = (-s) % 3
    return co


def flip_encode(eo):
    v = 0
    for i in range(11):
        v += eo[i] << i
    return v


def flip_decode(f):
    eo = [0] * 12
    s = 0
    for i in range(11):
        eo[i] = (f >> i) & 1
        s += eo[i]
    eo[11] = s & 1
    return eo


def slice_encode(pos):
    """Combinatorial rank of the 4 sorted slice-edge positions, flipped so
    the solved cube (slice edges at 8, 9, 10, 11) is 0."""
    r = 0
    for i, q in enumerate(sorted(pos)):
        r += _Comb[q][i + 1]
    return 494 - r


def slice_decode(s):
    r = 494 - s
    pos = [0] * 4
    upper = 12
    for i in range(3, -1, -1):
        q = upper - 1
        while _Comb[q][i + 1] > r:
            q -= 1
        pos[i] = q
        r -= _Comb[q][i + 1]
        upper = q
    return pos


def perm_decode(code, n):
    """Lehmer code -> permutation of range(n)."""
    rem = list(range(n))
    p = [0] * n
    for i in range(n):
        d, code = divmod(code, FACT[n - 1 - i])
        p[i] = rem.pop(d)
    return p


def perm_encode(p):
    """Permutation of range(n) -> Lehmer code."""
    n = len(p)
    code = 0
    mask = 0
    for i, v in enumerate(p):
        if i == n - 1:
            break
        unused = ((1 << n) - 1) ^ mask
        smaller = (unused & ((1 << v) - 1)).bit_count()
        code = code * (n - i) + smaller
        mask |= 1 << v
    return code


# --------------------------------------------------------------------------
# Facelet string -> cubie cube
# --------------------------------------------------------------------------
# The facelet string is Kociemba's: 54 letters, faces in the order
# U, R, F, D, L, B, nine facelets each, read row by row as the face is seen
# from outside with U up (F at the bottom of U's picture, at the top of D's).

def _fidx(face, n):
    return 9 * FACES.index(face) + n - 1


CORNER_FACELET = [
    [_fidx("U", 9), _fidx("R", 1), _fidx("F", 3)],
    [_fidx("U", 7), _fidx("F", 1), _fidx("L", 3)],
    [_fidx("U", 1), _fidx("L", 1), _fidx("B", 3)],
    [_fidx("U", 3), _fidx("B", 1), _fidx("R", 3)],
    [_fidx("D", 3), _fidx("F", 9), _fidx("R", 7)],
    [_fidx("D", 1), _fidx("L", 9), _fidx("F", 7)],
    [_fidx("D", 7), _fidx("B", 9), _fidx("L", 7)],
    [_fidx("D", 9), _fidx("R", 9), _fidx("B", 7)],
]
EDGE_FACELET = [
    [_fidx("U", 6), _fidx("R", 2)], [_fidx("U", 8), _fidx("F", 2)],
    [_fidx("U", 4), _fidx("L", 2)], [_fidx("U", 2), _fidx("B", 2)],
    [_fidx("D", 6), _fidx("R", 8)], [_fidx("D", 2), _fidx("F", 8)],
    [_fidx("D", 4), _fidx("L", 8)], [_fidx("D", 8), _fidx("B", 8)],
    [_fidx("F", 6), _fidx("R", 4)], [_fidx("F", 4), _fidx("L", 6)],
    [_fidx("B", 6), _fidx("L", 4)], [_fidx("B", 4), _fidx("R", 6)],
]
CORNER_COLOR = ["URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB"]
EDGE_COLOR = ["UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB",
              "FR", "FL", "BL", "BR"]
_CORNER_COLOR_IDX = {c: i for i, c in enumerate(CORNER_COLOR)}
_EDGE_COLOR_IDX = {c: i for i, c in enumerate(EDGE_COLOR)}


def facelets_to_cubie(s):
    """Parse a 54-letter facelet string into (cp, co, ep, eo)."""
    if len(s) != 54 or any(ch not in FACES for ch in s):
        raise ValueError("not a 54-letter facelet string")
    for i in range(6):
        if s[9 * i + 4] != FACES[i]:
            raise ValueError("facelet string has a wrong centre")
    cp = [0] * 8
    co = [0] * 8
    ep = [0] * 12
    eo = [0] * 12
    for i in range(8):
        ori = 0
        while ori < 3 and s[CORNER_FACELET[i][ori]] not in "UD":
            ori += 1
        if ori == 3:
            raise ValueError("corner has no U/D facelet")
        c0 = s[CORNER_FACELET[i][ori]]
        c1 = s[CORNER_FACELET[i][(ori + 1) % 3]]
        c2 = s[CORNER_FACELET[i][(ori + 2) % 3]]
        cp[i] = _CORNER_COLOR_IDX[c0 + c1 + c2]
        co[i] = ori
    for i in range(12):
        a = s[EDGE_FACELET[i][0]]
        b = s[EDGE_FACELET[i][1]]
        if a + b in _EDGE_COLOR_IDX:
            ep[i] = _EDGE_COLOR_IDX[a + b]
            eo[i] = 0
        else:
            ep[i] = _EDGE_COLOR_IDX[b + a]
            eo[i] = 1
    return (cp, co, ep, eo)


def apply_move_cubie(cubie, m):
    """Return the cubie cube after applying move m."""
    cp, co, ep, eo = cubie
    mcp, mco, mep, meo = MOVES[m]
    return (
        [cp[mcp[i]] for i in range(8)],
        [(co[mcp[i]] + mco[i]) % 3 for i in range(8)],
        [ep[mep[i]] for i in range(12)],
        [(eo[mep[i]] + meo[i]) % 2 for i in range(12)],
    )


def phase1_coords(cubie):
    """(twist, flip, slice) of any cube."""
    cp, co, ep, eo = cubie
    twist = twist_encode(co)
    flip = flip_encode(eo)
    spos = [i for i in range(12) if ep[i] >= 8]
    return twist, flip, slice_encode(spos)


def phase2_coords(cubie):
    """(cperm, eperm8, sperm); valid only inside the phase-2 subgroup,
    i.e. once the slice edges sit in the slice slots."""
    cp, co, ep, eo = cubie
    return (
        perm_encode(cp),
        perm_encode([ep[i] for i in range(8)]),
        perm_encode([ep[8 + i] - 8 for i in range(4)]),
    )

# --------------------------------------------------------------------------
# Move tables
# --------------------------------------------------------------------------
# move_table[coord][move] = the coordinate after the move.  Every table is
# derived here from the cubie moves above by decoding the coordinate,
# applying the move and re-encoding it, so the tables are computed at run
# time (the competition forbids shipping lookup tables: the repository is
# capped at 1 MiB and "the entry carries its code, not answers worked out
# ahead").

def _build_twist_table():
    table = []
    for t in range(2187):
        co = twist_decode(t)
        row = []
        for (cp, co_d, _ep, _eo_d) in MOVES:
            nc = [(co[cp[i]] + co_d[i]) % 3 for i in range(8)]
            row.append(twist_encode(nc))
        table.append(row)
    return table


def _build_flip_table():
    table = []
    for f in range(2048):
        eo = flip_decode(f)
        row = []
        for (_cp, _co_d, ep, eo_d) in MOVES:
            ne = [(eo[ep[i]] + eo_d[i]) % 2 for i in range(12)]
            row.append(flip_encode(ne))
        table.append(row)
    return table


def _build_slice_table():
    table = []
    for s in range(495):
        posset = set(slice_decode(s))
        row = []
        for (_cp, _co_d, ep, _eo_d) in MOVES:
            npos = [i for i in range(12) if ep[i] in posset]
            row.append(slice_encode(npos))
        table.append(row)
    return table


def _build_cperm_table():
    table = []
    for c in range(40320):
        p = perm_decode(c, 8)
        row = []
        for m in MOVES2:
            cp = MOVES[m][0]
            row.append(perm_encode([p[cp[i]] for i in range(8)]))
        table.append(row)
    return table


def _build_eperm8_table():
    table = []
    for e in range(40320):
        p = perm_decode(e, 8)
        row = []
        for m in MOVES2:
            ep = MOVES[m][2]
            row.append(perm_encode([p[ep[i]] for i in range(8)]))
        table.append(row)
    return table


def _build_sperm_table():
    table = []
    for s in range(24):
        p = perm_decode(s, 4)
        row = []
        for m in MOVES2:
            ep = MOVES[m][2]
            row.append(perm_encode([p[ep[8 + i] - 8] for i in range(4)]))
        table.append(row)
    return table


# --------------------------------------------------------------------------
# Pruning tables
# --------------------------------------------------------------------------
# A pruning table records, for a projection of the cube (two coordinates),
# the shortest distance from the solved projection, found by breadth-first
# search from the solved state.  The search's heuristic is the max of the
# two tables that cover its phase, which is admissible (never overestimates)
# because a projection can only be shorter than the full cube's distance.
#
#   phase 1: sliceTwist[twist * 495 + slice]  (1,082,565 states, depth <= 10)
#            sliceFlip[flip * 495 + slice]    (1,013,760 states, depth <= 10)
#   phase 2: cpermSlice[cperm * 24 + sperm]   (967,680 states, depth <= 15)
#            epermSlice[eperm8 * 24 + sperm]  (967,680 states, depth <= 13)
#
# The BFS is level by level; each level's successors are produced with
# list comprehensions (C speed) and deduplicated through a set, which keeps
# the whole build to ~15-20 s in CPython.  Only the depth of each state is
# stored, so the result does not depend on the order states are visited.

def _bfs_pruning_table(size, n_b, col_a, col_b, moves):
    """BFS depths over index = a * n_b + b.

    col_a[m] maps coordinate a through move m, col_b[m] maps coordinate b.
    Unreached states keep 255 (they are not reachable in this projection).
    """
    table = bytearray(b"\xff" * size)
    table[0] = 0
    visited = {0}
    frontier = [0]
    depth = 0
    while frontier:
        depth += 1
        a_list = [i // n_b for i in frontier]
        b_list = [i % n_b for i in frontier]
        succ = set()
        for m in moves:
            ca = col_a[m]
            cb = col_b[m]
            succ.update([ca[a] * n_b + cb[b] for a, b in zip(a_list, b_list)])
        new = succ - visited
        if not new:
            break
        for idx in new:
            table[idx] = depth
        visited |= new
        frontier = list(new)
    return table


class Tables:
    """All move and pruning tables, built once per run."""

    def __init__(self):
        twist_m = _build_twist_table()
        flip_m = _build_flip_table()
        slice_m = _build_slice_table()
        # Transposed views [move][coord] for the search's inner loop.
        self.twist_t = [[twist_m[t][m] for t in range(2187)] for m in range(18)]
        self.flip_t = [[flip_m[f][m] for f in range(2048)] for m in range(18)]
        self.slice_t = [[slice_m[s][m] for s in range(495)] for m in range(18)]

        cperm_m = _build_cperm_table()
        eperm8_m = _build_eperm8_table()
        sperm_m = _build_sperm_table()
        self.cperm_t = [[cperm_m[c][k] for c in range(40320)] for k in range(10)]
        self.eperm8_t = [[eperm8_m[e][k] for e in range(40320)] for k in range(10)]
        self.sperm_t = [[sperm_m[s][k] for s in range(24)] for k in range(10)]

        self.slice_twist = _bfs_pruning_table(
            2187 * 495, 495, self.twist_t, self.slice_t, range(18))
        self.slice_flip = _bfs_pruning_table(
            2048 * 495, 495, self.flip_t, self.slice_t, range(18))
        self.cperm_slice = _bfs_pruning_table(
            40320 * 24, 24, self.cperm_t, self.sperm_t, range(10))
        self.eperm_slice = _bfs_pruning_table(
            40320 * 24, 24, self.eperm8_t, self.sperm_t, range(10))

    def dist1(self, twist, flip, slice_):
        a = self.slice_twist[twist * 495 + slice_]
        b = self.slice_flip[flip * 495 + slice_]
        return a if a >= b else b

    def dist2(self, cperm, eperm8, sperm):
        a = self.cperm_slice[cperm * 24 + sperm]
        b = self.eperm_slice[eperm8 * 24 + sperm]
        return a if a >= b else b


# --------------------------------------------------------------------------
# Move-order pruning
# --------------------------------------------------------------------------
# After a move of face f, the next move may not repeat f, and opposite
# faces may only follow in the order U before D, R before L, F before B;
# the other order would revisit the same position.  This is the standard
# dedup rule and roughly halves the branching factor.

def _next_moves(moves):
    out = []
    for last in range(7):  # 6 = "no previous move"
        lst = []
        for m in moves:
            face = m // 3
            if last == 6 or (face != last and face != last - 3):
                lst.append(m)
        out.append(lst)
    return out


NEXT1 = _next_moves(range(18))
# Phase 2 is indexed by k in 0..9 (MOVES2[k]); the allowed lists hold k.
NEXT2K = []
for _last in range(7):
    _lst = []
    for _k in range(10):
        _face = MOVES2[_k] // 3
        if _last == 6 or (_face != _last and _face != _last - 3):
            _lst.append(_k)
    NEXT2K.append(_lst)


# --------------------------------------------------------------------------
# The solver: two-phase IDA*
# --------------------------------------------------------------------------

class Solver:
    """Kociemba two-phase search for one cube.

    Phase 1 enumerates subgroup entries by increasing depth; every entry
    found starts a phase-2 search for the shortest completion.  The best
    total found so far caps both phases, so the search keeps improving
    until the fixed node budget is spent.  The first solution is at most
    MAX_LENGTH moves; typical totals are ~19-20.  Phase-2 completions are
    capped at 12 moves per entry: a deeper phase 2 is almost always a bad
    entry whose IDA* tree costs millions of nodes, while a deeper phase-1
    entry reaches a shorter total far more cheaply.  A rescue pass with a
    16-move cap runs only if no solution at all was found.
    """

    def __init__(self, tables, node_budget=NODE_BUDGET_PER_CUBE):
        self.t = tables
        self.node_budget = node_budget
        self.spent = 0
        self.stop = False
        self.best = None
        self.best_len = MAX_LENGTH + 1
        self.path = [0] * 64
        self.cubie0 = None
        # Longest phase-2 completion attempted for one phase-1 entry.
        # A deep phase-2 search (d2 > 12) is almost always a bad entry:
        # its phase-2 IDA* tree is enormous (millions of nodes for a
        # 22-move answer) while a deeper phase-1 entry reaches a shorter
        # total far more cheaply.  Capping d2 keeps the search fast and
        # the solutions short; the rescue pass below raises the cap when
        # no solution at all was found.
        self.d2_cap = 12

    def phase2(self, depth, togo, cperm, eperm8, sperm, last):
        self.spent += 1
        if self.spent > self.node_budget:
            self.stop = True
            return False
        if togo == 0:
            return self.t.dist2(cperm, eperm8, sperm) == 0
        if self.t.dist2(cperm, eperm8, sperm) > togo:
            return False
        cperm_t = self.t.cperm_t
        eperm8_t = self.t.eperm8_t
        sperm_t = self.t.sperm_t
        path = self.path
        for k in NEXT2K[last]:
            mv = MOVES2[k]
            path[depth] = mv
            if self.phase2(depth + 1, togo - 1,
                           cperm_t[k][cperm], eperm8_t[k][eperm8],
                           sperm_t[k][sperm], mv // 3):
                return True
            if self.stop:
                return False
        return False

    def start_phase2(self, d1):
        # Replay the phase-1 path on the cubie cube, then read the
        # phase-2 coordinates off the resulting subgroup cube.
        cubie = self.cubie0
        for i in range(d1):
            cubie = apply_move_cubie(cubie, self.path[i])
        cperm, eperm8, sperm = phase2_coords(cubie)
        last = 6 if d1 == 0 else self.path[d1 - 1] // 3
        d2 = self.t.dist2(cperm, eperm8, sperm)
        while d1 + d2 < self.best_len and d2 <= self.d2_cap:
            if self.phase2(d1, d2, cperm, eperm8, sperm, last):
                self.best = list(self.path[:d1 + d2])
                self.best_len = d1 + d2
                return
            if self.stop:
                return
            d2 += 1

    def phase1(self, depth, togo, twist, flip, slice_, last):
        self.spent += 1
        if self.spent > self.node_budget:
            self.stop = True
            return
        if togo == 0:
            # A phase-1 entry whose last move is itself a phase-2 move is
            # skipped: the same full solution is also reached with the
            # boundary one move earlier, so starting phase 2 here would
            # only duplicate work.
            if self.t.dist1(twist, flip, slice_) == 0 and (
                    depth == 0 or not IN_MOVES2[self.path[depth - 1]]):
                self.start_phase2(depth)
            return
        if self.t.dist1(twist, flip, slice_) > togo:
            return
        twist_t = self.t.twist_t
        flip_t = self.t.flip_t
        slice_t = self.t.slice_t
        path = self.path
        for m in NEXT1[last]:
            path[depth] = m
            self.phase1(depth + 1, togo - 1,
                        twist_t[m][twist], flip_t[m][flip],
                        slice_t[m][slice_], m // 3)
            if self.stop:
                return

    def solve(self, cubie):
        """Return a list of move numbers solving the cube (possibly empty
        for an already-solved cube), or None if the budget ran out before
        any solution was found."""
        self.cubie0 = cubie
        twist, flip, slice_ = phase1_coords(cubie)
        # Pass 1 caps phase-2 completions at 12 moves (fast, and the good
        # solutions live there).  Pass 2, only when pass 1 found nothing
        # at all, raises the cap so that a long solution is still found
        # rather than leaving the instance unanswered.
        for d2_cap in (12, 16):
            self.d2_cap = d2_cap
            d1 = 0
            while d1 < self.best_len and not self.stop:
                self.phase1(0, d1, twist, flip, slice_, 6)
                d1 += 1
            if self.best is not None:
                break
            self.spent = 0
            self.stop = False
        return self.best


# --------------------------------------------------------------------------
# Entry point: read every instance, solve it, write its solution
# --------------------------------------------------------------------------

def solve_all(input_dir, output_dir, node_budget=NODE_BUDGET_PER_CUBE):
    tables = Tables()
    names = sorted(os.listdir(input_dir))
    for inst in names:
        in_path = os.path.join(input_dir, inst, "cube.txt")
        if not os.path.isfile(in_path):
            continue
        out_dir = os.path.join(output_dir, inst)
        os.makedirs(out_dir, mode=0o755, exist_ok=True)
        out_path = os.path.join(out_dir, "solution.txt")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                facelets = fh.read().strip()
            cubie = facelets_to_cubie(facelets)
            solver = Solver(tables, node_budget)
            moves = solver.solve(cubie)
            if moves is None:
                moves = []
        except Exception:
            # Never let one bad instance abort the whole set: an empty
            # answer scores 0 for that instance and the rest still count.
            moves = []
        text = " ".join(move_name(m) for m in moves) + "\n"
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
        # The grader reads outputs as another user: leave them world-readable.
        os.chmod(out_path, 0o644)


def main(argv):
    node_budget = NODE_BUDGET_PER_CUBE
    if len(argv) > 1:
        node_budget = int(argv[1])
    solve_all(INPUT_DIR, OUTPUT_DIR, node_budget)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
