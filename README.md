# Sliding 15-Puzzle Blitz Solver (Python 3.13)

[![make.fun · u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/JaMorantGoat/sliding-15-puzzle-blitz-solver/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/JaMorantGoat/sliding-15-puzzle-blitz-solver/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

Entry for the make.fun bounty **"Sliding 15-Puzzle Blitz: Fastest Solver"**
([u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)).

## What it does

The input file holds several 4x4 boards back to back (four lines each,
`0` is the blank). For each board, `main.py` writes the minimum number
of single-tile slides that solves it, one number per line, in order.
It reads `/input/<id>.in` and writes `/output/<id>.out`.

## How

A* search guided by additive (disjoint) pattern databases:

- The tiles are split into three groups of five:
  `{1,2,5,6,3}`, `{4,7,8,11,12}`, `{9,10,13,14,15}`.
- `table.txt` (base64 text, LZMA-compressed, 2 bits per entry) holds, for
  every placement of a group's five tiles together with the blank, how
  far the exact pattern-database value — the fewest moves of that group's
  tiles that bring them home, other tiles don't-care, blank moves free —
  exceeds the group's Manhattan sum, halved and capped at 3. Capping
  only lowers the bound.
- The groups share no tile, so Manhattan plus twice the three table
  values is a lower bound on the whole solution. The same tables are
  read a second way on the transposed board (rows and columns swapped,
  which is the same puzzle), giving a second partition's bound; the
  heuristic is the larger of the two.
- The bound never overshoots and changes by at most one per move, so A*
  opening boards in order of (moves made + bound), most moves made
  first inside each bound level, reaches the goal first with the proven
  optimum. There is no guessing, beam, or early stopping: every board
  with a smaller bound is opened before the answer is returned.

The tables were precomputed offline by 0-1 BFS in each group's abstract
space (5,765,760 states per group) and are unpacked once per run.

## Local check

On the public practice files (10–13 boards each, optima up to 60) every
answer matches the reference byte for byte; whole runs, Python start and
table unpacking included, took about 0.3–0.6 s per file on the build
machine, inside the 1.92 s cap. The run is deterministic: no clock, no
randomness, and no dict/set iteration order is ever used, so repeated
runs write identical bytes.
