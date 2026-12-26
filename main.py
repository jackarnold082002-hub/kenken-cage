"""KenKen / Calcudoku solver.

Contract: read /input/<id>.in (or MAKEFUN_INPUT_DIR, or stdin), write
/output/<id>.out (or stdout). Input: T, then per puzzle 'N K' and K cage
lines 'OP TARGET M r0 c0 ...'. Fill each row/column with 1..N satisfying
every cage; unique solution. Output: one line per puzzle, N*N digits in
row-major order. A file may hold several such batches back to back.

Method: backtracking choosing the unfilled cell with the fewest
candidates (row/column masks intersected with per-cell cage domains
derived from enumerated cage combinations), with partial-cage pruning
for '+', '*', '-', '/' cages.
"""

import os
import sys
from itertools import permutations, product

sys.setrecursionlimit(10000)


def cage_ok_values(op, target, vals):
    """Check a fully assigned cage."""
    if op == "=":
        return vals[0] == target
    if op == "+":
        return sum(vals) == target
    if op == "*":
        p = 1
        for v in vals:
            p *= v
        return p == target
    if op == "-":
        return abs(vals[0] - vals[1]) == target
    if op == "/":
        a, b = vals
        hi, lo = (a, b) if a >= b else (b, a)
        return lo != 0 and hi % lo == 0 and hi // lo == target
    return False


def cage_combos(op, target, cells, N):
    """All value tuples for a cage consistent within the cage itself
    (cells sharing a row or column must differ). Returns None when the
    enumeration would be too large (caller falls back to full domains).
    """
    m = len(cells)
    if op == "=":
        return [(target,)] if 1 <= target <= N else []
    # Same-row / same-column conflict pairs inside the cage.
    conflicts = []
    for i in range(m):
        for j in range(i + 1, m):
            if cells[i][0] == cells[j][0] or cells[i][1] == cells[j][1]:
                conflicts.append((i, j))
    combos = []
    # Estimate the search space; bail out if huge.
    if N ** m > 300000:
        return None
    for vals in product(range(1, N + 1), repeat=m):
        good = True
        for i, j in conflicts:
            if vals[i] == vals[j]:
                good = False
                break
        if good and cage_ok_values(op, target, list(vals)):
            combos.append(vals)
        if len(combos) > 20000:
            return None
    return combos


def solve_puzzle(N, cages):
    cells_of = [[-1] * N for _ in range(N)]
    cage_list = []
    for idx, (op, target, cells) in enumerate(cages):
        cage_list.append((op, target, cells))
        for (r, c) in cells:
            cells_of[r][c] = idx
    # Initial per-cell domains from cage combinations when available.
    full = (1 << (N + 1)) - 2  # bits 1..N
    domains = [[full] * N for _ in range(N)]
    cage_cells_idx = []
    for op, target, cells in cage_list:
        combos = cage_combos(op, target, cells, N)
        cage_cells_idx.append(combos)
        if combos is not None:
            for k, (r, c) in enumerate(cells):
                mask = 0
                for combo in combos:
                    mask |= 1 << combo[k]
                domains[r][c] &= mask
    grid = [[0] * N for _ in range(N)]
    row_mask = [0] * N
    col_mask = [0] * N

    def cage_partial_ok(ci):
        op, target, cells = cage_list[ci]
        vals = [grid[r][c] for (r, c) in cells]
        assigned = [v for v in vals if v]
        if op == "=":
            return not assigned or assigned[0] == target
        if op == "+":
            s = sum(assigned)
            rem = len(vals) - len(assigned)
            if s > target:
                return False
            if rem == 0:
                return s == target
            return s + rem * 1 <= target <= s + rem * N
        if op == "*":
            p = 1
            for v in assigned:
                p *= v
            if target % p != 0:
                return False
            rem = len(vals) - len(assigned)
            if rem == 0:
                return p == target
            return p <= target
        if op == "-":
            if len(assigned) == 2:
                return abs(assigned[0] - assigned[1]) == target
            if len(assigned) == 1:
                v = assigned[0]
                return v + target <= N or v - target >= 1
            return True
        if op == "/":
            if len(assigned) == 2:
                return cage_ok_values(op, target, assigned)
            if len(assigned) == 1:
                v = assigned[0]
                return v * target <= N or (v % target == 0)
            return True
        return True

    def dfs(filled):
        if filled == N * N:
            return True
        # MRV cell selection.
        best = None
        best_mask = 0
        best_cnt = 99
        for r in range(N):
            for c in range(N):
                if grid[r][c] == 0:
                    mask = domains[r][c] & ~row_mask[r] & ~col_mask[c] & full
                    cnt = mask.bit_count()
                    if cnt == 0:
                        return False
                    if cnt < best_cnt:
                        best_cnt = cnt
                        best = (r, c)
                        best_mask = mask
                        if cnt == 1:
                            break
            if best_cnt == 1:
                break
        r, c = best
        ci = cells_of[r][c]
        mask = best_mask
        while mask:
            lsb = mask & -mask
            mask ^= lsb
            v = lsb.bit_length() - 1
            grid[r][c] = v
            row_mask[r] |= lsb
            col_mask[c] |= lsb
            if cage_partial_ok(ci) and dfs(filled + 1):
                return True
            row_mask[r] ^= lsb
            col_mask[c] ^= lsb
            grid[r][c] = 0
        return False

    dfs(0)
    return "".join(str(grid[r][c]) for r in range(N) for c in range(N))


def solve(data):
    lines = [ln.strip() for ln in data.decode().splitlines() if ln.strip()]
    pos = 0
    out = []
    total = len(lines)
    while pos < total:
        t = int(lines[pos]); pos += 1
        for _ in range(t):
            parts = lines[pos].split(); pos += 1
            N, K = int(parts[0]), int(parts[1])
            cages = []
            for _k in range(K):
                toks = lines[pos].split(); pos += 1
                op = toks[0]
                target = int(toks[1])
                m = int(toks[2])
                cells = []
                for i in range(m):
                    cells.append((int(toks[3 + 2 * i]),
                                  int(toks[4 + 2 * i])))
                cages.append((op, target, cells))
            out.append(solve_puzzle(N, cages))
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        files = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        files = []
    if files:
        name = sorted(files)[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        result = solve(data)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
