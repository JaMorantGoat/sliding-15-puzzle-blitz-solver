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

Reads /input/<id>.in, writes /output/<id>.out (one answer per board).
"""
import base64
import lzma
import os
import sys

# NEIGH[cell] = ((neighbour cell, its bit shift in the packed board), ...)
NEIGH = []
for _i in range(16):
    _r, _c = divmod(_i, 4)
    _ns = []
    if _r > 0:
        _ns.append((_i - 4, 4 * (_i - 4)))
    if _r < 3:
        _ns.append((_i + 4, 4 * (_i + 4)))
    if _c > 0:
        _ns.append((_i - 1, 4 * (_i - 1)))
    if _c < 3:
        _ns.append((_i + 1, 4 * (_i + 1)))
    NEIGH.append(tuple(_ns))
NEIGH = tuple(NEIGH)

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

# MD_DIFF[tile * 256 + from_cell * 16 + to_cell]: change in the tile's
# Manhattan distance when it slides from one cell to the other.
MD_DIFF = [0] * 4096
for _t in range(1, 16):
    _gr, _gc = divmod(_t - 1, 4)
    _md = [abs(_cell // 4 - _gr) + abs(_cell % 4 - _gc)
           for _cell in range(16)]
    for _a in range(16):
        for _b in range(16):
            MD_DIFF[_t * 256 + _a * 16 + _b] = _md[_a] - _md[_b]

_TABLE = None


def load_table():
    global _TABLE
    if _TABLE is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "table.txt")
        with open(path, "rb") as fh:
            _TABLE = lzma.decompress(base64.b85decode(fh.read()))
    return _TABLE


def solve(board):
    """Exact optimum by A* over the pattern-database bound.

    Boards are opened from buckets keyed by f = moves made + bound, in
    increasing f and, inside a bucket, most moves made first.  The bound
    is consistent, so the first time the solved board is opened its move
    count is the optimum, proven by every board opened before it.
    """
    table = load_table()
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
        d1 = ((table[r0 >> 2] >> ((r0 & 3) << 1)) & 3) \
            + ((table[(1 << 22) + (r1 >> 2)] >> ((r1 & 3) << 1)) & 3) \
            + ((table[(2 << 22) + (r2 >> 2)] >> ((r2 & 3) << 1)) & 3)
        d2 = ((table[s0 >> 2] >> ((s0 & 3) << 1)) & 3) \
            + ((table[(1 << 22) + (s1 >> 2)] >> ((s1 & 3) << 1)) & 3) \
            + ((table[(2 << 22) + (s2 >> 2)] >> ((s2 & 3) << 1)) & 3)
        return md + 2 * (d1 if d1 >= d2 else d2)

    packed = sum(t << (4 * i) for i, t in enumerate(board))
    buckets = [[] for _ in range(160)]
    f = bound(md, R, S)
    buckets[f].append((0, packed, pos[0], md, R, S))
    best = {packed: 0}
    neigh = NEIGH
    transpose = TRANSPOSE
    md_diff = MD_DIFF
    while f < 160:
        bucket = buckets[f]
        while bucket:
            bucket.sort(reverse=True)
            while bucket:
                neg_g, packed, blank, md, R, S = bucket.pop()
                g = -neg_g
                if best.get(packed, -1) < g:
                    continue
                if md == 0:
                    return g
                ng = g + 1
                t_blank = transpose[blank]
                r0 = R & 0xFFFFFF
                r1 = (R >> 24) & 0xFFFFFF
                r2 = R >> 48
                s0 = S & 0xFFFFFF
                s1 = (S >> 24) & 0xFFFFFF
                s2 = S >> 48
                for nb, shift_nb in neigh[blank]:
                    tile = (packed >> shift_nb) & 15
                    n_packed = packed ^ (tile << (4 * blank)) \
                        ^ (tile << shift_nb)
                    if ng >= best.get(n_packed, 999):
                        continue
                    n_md = md + md_diff[tile * 256 + blank * 16 + nb]
                    db = nb - blank
                    nr0 = r0 + db
                    nr1 = r1 + db
                    nr2 = r2 + db
                    adj = (blank - nb) << SH[tile]
                    gi = GI[tile]
                    if gi == 0:
                        nr0 += adj
                    elif gi == 1:
                        nr1 += adj
                    else:
                        nr2 += adj
                    t_nb = transpose[nb]
                    dbs = t_nb - t_blank
                    ns0 = s0 + dbs
                    ns1 = s1 + dbs
                    ns2 = s2 + dbs
                    adj_s = (t_blank - t_nb) << SHJ[tile]
                    gj = GJ[tile]
                    if gj == 0:
                        ns0 += adj_s
                    elif gj == 1:
                        ns1 += adj_s
                    else:
                        ns2 += adj_s
                    n_R = nr0 | (nr1 << 24) | (nr2 << 48)
                    n_S = ns0 | (ns1 << 24) | (ns2 << 48)
                    d1 = ((table[nr0 >> 2] >> ((nr0 & 3) << 1)) & 3) \
                        + ((table[(1 << 22) + (nr1 >> 2)]
                            >> ((nr1 & 3) << 1)) & 3) \
                        + ((table[(2 << 22) + (nr2 >> 2)]
                            >> ((nr2 & 3) << 1)) & 3)
                    d2 = ((table[ns0 >> 2] >> ((ns0 & 3) << 1)) & 3) \
                        + ((table[(1 << 22) + (ns1 >> 2)]
                            >> ((ns1 & 3) << 1)) & 3) \
                        + ((table[(2 << 22) + (ns2 >> 2)]
                            >> ((ns2 & 3) << 1)) & 3)
                    nf = ng + n_md + 2 * (d1 if d1 >= d2 else d2)
                    best[n_packed] = ng
                    buckets[nf].append((-ng, n_packed, nb, n_md, n_R, n_S))
            bucket = buckets[f]
        f += 1
    raise ValueError("unsolvable board")


def main():
    if len(sys.argv) > 2:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
        name = names[0]
        in_path = os.path.join("/input", name)
        out_path = os.path.join("/output", name[:-3] + ".out")
    with open(in_path, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    answers = []
    for i in range(0, len(nums) - 15, 16):
        answers.append(str(solve(nums[i:i + 16])))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
