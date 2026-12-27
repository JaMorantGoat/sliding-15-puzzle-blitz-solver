"""Sliding 15-puzzle: exact minimum number of moves per board.

A* search guided by additive (disjoint) pattern databases.  The tiles
are split into three groups of five; table.txt holds, for every placement
of a group's five tiles together with the blank, how far the exact
pattern-database value (fewest moves of that group's tiles that bring
them home, other tiles don't-care, blank moves free) exceeds the group's
Manhattan sum, halved and capped at 3.  Capping only lowers the bound.
The groups share no tile, so Manhattan plus twice the three table values
is a lower bound on the whole solution.  The same tables are read a
second way on the transposed board, which is the same puzzle with rows
and columns swapped, giving a second partition's bound; the heuristic
is the larger of the two.  It never overshoots and changes by at most
one per move, so A* expanding boards in order of (moves made + bound)
reaches the goal first with the proven optimum.  No guessing, beam, or
early stopping anywhere: every board with a smaller bound is opened
before the answer is returned.

The run is fully deterministic: no clock, no randomness, no iteration
over a dict or set anywhere (the best-g table is only looked up), and
bucket order is a stable sort on moves made alone, so equal boards keep
their insertion order.  Two runs on the same input write the same bytes
regardless of hash randomization or directory listing order.

Reads /input/<id>.in, writes /output/<id>.out (one answer per board).
"""
import base64
import lzma
import os
import sys
from operator import itemgetter

# Transposed cell index (row and column swapped).
TRANSPOSE = tuple((_i % 4) * 4 + _i // 4 for _i in range(16))

# The two partitions: GROUPS on the board as read, GROUPS_T on the
# transposed board (tile labels transposed the same way).
GROUPS = ((1, 2, 5, 6, 3), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15))
GROUPS_T = ((1, 5, 2, 6, 9), (13, 10, 14, 11, 15), (3, 7, 4, 8, 12))

# Per tile: its group and the bit shift of its cell inside that group's
# 24-bit code (five tile cells in the high nibbles, blank in the low one),
# for the plain and the transposed reading.
GI = [0] * 16
SH = [0] * 16
GJ = [0] * 16
SHJ = [0] * 16
for _gi, _group in enumerate(GROUPS):
    for _i, _t in enumerate(_group):
        GI[_t] = _gi
        SH[_t] = 20 - 4 * _i
for _gi, _group in enumerate(GROUPS_T):
    for _i, _t in enumerate(_group):
        GJ[_t] = _gi
        SHJ[_t] = 20 - 4 * _i


def _neighbours(cell):
    r, c = divmod(cell, 4)
    ns = []
    if r > 0:
        ns.append(cell - 4)
    if r < 3:
        ns.append(cell + 4)
    if c > 0:
        ns.append(cell - 1)
    if c < 3:
        ns.append(cell + 1)
    return tuple(ns)


# TRANS[blank] = ((neighbour cell, its bit shift in the packed board,
# multiplier turning packed into the child board by packed + tile * mult,
# blank * 16 + neighbour), ...) in a fixed order.
TRANS = tuple(
    tuple((nb, 4 * nb, (1 << (4 * blank)) - (1 << (4 * nb)),
           blank * 16 + nb)
          for nb in _neighbours(blank))
    for blank in range(16))

# DELTA[tile * 256 + blank * 16 + neighbour] = (change to the packed
# plain group codes R, change to the packed transposed codes S, change
# to the Manhattan sum) when tile slides from neighbour into blank.
# R and S hold three 24-bit group codes each; the blank nibble sits at
# bits 0, 24 and 48 of both, the tile's nibble in its own group's code.
DELTA = [None] * 4096
for _tile in range(16):
    _gr, _gc = divmod(_tile - 1, 4) if _tile else (3, 3)
    _md = [abs(_cell // 4 - _gr) + abs(_cell % 4 - _gc)
           for _cell in range(16)]
    for _blank in range(16):
        for _nb in _neighbours(_blank):
            _db = _nb - _blank
            _dbs = TRANSPOSE[_nb] - TRANSPOSE[_blank]
            _dR = _db * (1 + (1 << 24) + (1 << 48)) \
                + (((_blank - _nb) << SH[_tile]) << (24 * GI[_tile]))
            _dS = _dbs * (1 + (1 << 24) + (1 << 48)) \
                + (((TRANSPOSE[_blank] - TRANSPOSE[_nb]) << SHJ[_tile])
                   << (24 * GJ[_tile]))
            DELTA[_tile * 256 + _blank * 16 + _nb] = \
                (_dR, _dS, _md[_blank] - _md[_nb])

_TABLES = None


def load_tables():
    """The three group tables, unpacked once per run.

    table.txt is the LZMA-compressed tables in base64 text; each group
    table is 2 bits per 24-bit code, value (table[code >> 2] >>
    ((code & 3) << 1)) & 3.
    """
    global _TABLES
    if _TABLES is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "table.txt")
        with open(path, "rb") as fh:
            raw = lzma.decompress(base64.b64decode(fh.read()))
        step = 1 << 22
        _TABLES = (raw[:step], raw[step:2 * step], raw[2 * step:])
    return _TABLES


def solve(board):
    """Exact optimum by A* over the pattern-database bound.

    Boards are opened from buckets keyed by f = moves made + bound, in
    increasing f and, inside a bucket, most moves made first (a stable
    sort on moves made, so ties keep insertion order).  The bound is
    consistent, so the first time the solved board is opened its move
    count is the optimum, proven by every board opened before it.
    """
    t0, t1, t2 = load_tables()
    pos = [0] * 16
    for i, t in enumerate(board):
        pos[t] = i
    md = 0
    for t in range(1, 16):
        gr, gc = divmod(t - 1, 4)
        p = pos[t]
        md += abs(p // 4 - gr) + abs(p % 4 - gc)
    # Packed group codes: three 24-bit codes in one int, plain (R) and
    # transposed (S) readings.
    R = 0
    S = 0
    for gi, group in enumerate(GROUPS):
        code = pos[0]
        for i, t in enumerate(group):
            code |= pos[t] << (20 - 4 * i)
        R |= code << (24 * gi)
    for gi, group in enumerate(GROUPS_T):
        code = TRANSPOSE[pos[0]]
        for i, t in enumerate(group):
            code |= TRANSPOSE[pos[t]] << (20 - 4 * i)
        S |= code << (24 * gi)

    def bound(md, R, S):
        r0 = R & 0xFFFFFF
        r1 = (R >> 24) & 0xFFFFFF
        r2 = R >> 48
        s0 = S & 0xFFFFFF
        s1 = (S >> 24) & 0xFFFFFF
        s2 = S >> 48
        d1 = ((t0[r0 >> 2] >> ((r0 & 3) << 1)) & 3) \
            + ((t1[r1 >> 2] >> ((r1 & 3) << 1)) & 3) \
            + ((t2[r2 >> 2] >> ((r2 & 3) << 1)) & 3)
        d2 = ((t0[s0 >> 2] >> ((s0 & 3) << 1)) & 3) \
            + ((t1[s1 >> 2] >> ((s1 & 3) << 1)) & 3) \
            + ((t2[s2 >> 2] >> ((s2 & 3) << 1)) & 3)
        return md + 2 * (d1 if d1 >= d2 else d2)

    packed = sum(t << (4 * i) for i, t in enumerate(board))
    buckets = [[] for _ in range(160)]
    f = bound(md, R, S)
    buckets[f].append((0, packed, pos[0], md, R, S))
    best = {packed: 0}
    best_get = best.get
    trans = TRANS
    delta = DELTA
    by_moves = itemgetter(0)
    while f < 160:
        bucket = buckets[f]
        if bucket:
            # Descending by -g (stored negated); pop() then takes the
            # board with most moves made, ties in insertion order.
            # Boards generated into this same bucket while it drains
            # are appended and popped last-in first; both orders are
            # fixed, so the whole expansion order is deterministic.
            bucket.sort(key=by_moves, reverse=True)
            pop = bucket.pop
            append_same = bucket.append
            while bucket:
                neg_g, packed, blank, md, R, S = pop()
                g = -neg_g
                if best_get(packed, -1) < g:
                    continue
                if md == 0:
                    return g
                ng = g + 1
                for nb, shift_nb, mult, base in trans[blank]:
                    tile = (packed >> shift_nb) & 15
                    n_packed = packed + tile * mult
                    if ng >= best_get(n_packed, 999):
                        continue
                    dR, dS, dm = delta[tile * 256 + base]
                    n_R = R + dR
                    n_S = S + dS
                    n_md = md + dm
                    r0 = n_R & 0xFFFFFF
                    r1 = (n_R >> 24) & 0xFFFFFF
                    r2 = n_R >> 48
                    s0 = n_S & 0xFFFFFF
                    s1 = (n_S >> 24) & 0xFFFFFF
                    s2 = n_S >> 48
                    d1 = ((t0[r0 >> 2] >> ((r0 & 3) << 1)) & 3) \
                        + ((t1[r1 >> 2] >> ((r1 & 3) << 1)) & 3) \
                        + ((t2[r2 >> 2] >> ((r2 & 3) << 1)) & 3)
                    d2 = ((t0[s0 >> 2] >> ((s0 & 3) << 1)) & 3) \
                        + ((t1[s1 >> 2] >> ((s1 & 3) << 1)) & 3) \
                        + ((t2[s2 >> 2] >> ((s2 & 3) << 1)) & 3)
                    nf = ng + n_md + 2 * (d1 if d1 >= d2 else d2)
                    best[n_packed] = ng
                    node = (-ng, n_packed, nb, n_md, n_R, n_S)
                    if nf == f:
                        append_same(node)
                    else:
                        buckets[nf].append(node)
        f += 1
    raise ValueError("unsolvable board")


def main():
    if len(sys.argv) > 2:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        # Sorted, so the choice never depends on listing order; the
        # grader mounts exactly one .in file.
        names = sorted(n for n in os.listdir(in_dir)
                       if n.endswith(".in"))
        name = names[0]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
    with open(in_path, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    answers = []
    for i in range(0, len(nums) - 15, 16):
        answers.append(str(solve(nums[i:i + 16])))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
