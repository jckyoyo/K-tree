from __future__ import annotations


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    p = 3
    while p * p <= n:
        if n % p == 0:
            return False
        p += 2
    return True


def next_prime(n: int) -> int:
    candidate = max(2, n + 1)
    while not is_prime(candidate):
        candidate += 1
    return candidate


def rank_mod(matrix: list[list[int]], prime: int) -> int:
    if not matrix:
        return 0
    a = [[value % prime for value in row] for row in matrix]
    rows, cols = len(a), len(a[0])
    rank = 0
    for col in range(cols):
        pivot = next((r for r in range(rank, rows) if a[r][col] % prime), None)
        if pivot is None:
            continue
        a[rank], a[pivot] = a[pivot], a[rank]
        inv = pow(a[rank][col], -1, prime)
        a[rank] = [(value * inv) % prime for value in a[rank]]
        for row in range(rows):
            if row != rank and a[row][col]:
                factor = a[row][col]
                a[row] = [(x - factor * y) % prime for x, y in zip(a[row], a[rank])]
        rank += 1
        if rank == rows:
            break
    return rank


def columns_rank(columns: list[list[int]], prime: int) -> int:
    if not columns:
        return 0
    rows = len(columns[0])
    return rank_mod([[columns[col][row] for col in range(len(columns))] for row in range(rows)], prime)

