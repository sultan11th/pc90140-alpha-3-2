"""Catalog of hexagonal-family space groups (trigonal, hexagonal; R in the hexagonal setting).

Point parts: the 24 integer matrices of 6/mmm in the hexagonal basis. Translations: (0, 0, k/6) and the
R-centring vector (2/3, 1/3, 1/3). Units of 1/12. Breadth-first by adding generators, deduplicated by a
conjugation-invariant fingerprint (not complete, as in groups.py).
usage: python3 src/hexgroups.py OUT.json --maxG 48 --levels 3
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

DEN = 12
I3 = np.eye(3, dtype=int)


def enc(M, t):
    return (tuple(int(x) for x in np.asarray(M).ravel()), tuple(int(x) % DEN for x in t))


def closure(gens, maxn=48):
    ops = {enc(I3, (0, 0, 0))}
    frontier = list(ops)
    gl = [(np.array(g[0]).reshape(3, 3), np.array(g[1])) for g in gens]
    while frontier:
        new = []
        for a in frontier:
            Ma = np.array(a[0]).reshape(3, 3)
            ta = np.array(a[1])
            for Mb, tb in gl:
                key = enc(Ma @ Mb, Ma @ tb + ta)
                if key not in ops:
                    ops.add(key)
                    new.append(key)
                    if len(ops) > maxn:
                        return None
        frontier = new
    return ops


def ops_float(ops):
    return [(np.array(M).reshape(3, 3), np.array(t) / DEN) for M, t in sorted(ops)]


def point_group():
    six = np.array([[1, -1, 0], [1, 0, 0], [0, 0, 1]])
    two = np.array([[1, -1, 0], [0, -1, 0], [0, 0, -1]])
    pts = closure([(six, (0, 0, 0)), (two, (0, 0, 0)), (-I3, (0, 0, 0))], maxn=24)
    return [np.array(M).reshape(3, 3) for M, t in pts]


def mat_order(M):
    P = M.copy()
    for n in range(1, 13):
        if (P == I3).all():
            return n
        P = P @ M
    raise ValueError


def op_inv(M, t):
    n = mat_order(M)
    s = np.zeros(3, int)
    P = I3.copy()
    for _ in range(n):
        s += P @ np.asarray(t)
        P = P @ M
    w = tuple(sorted(min(int(x) % (DEN * n), DEN * n - int(x) % (DEN * n)) for x in s))
    return (int(round(np.linalg.det(M))), int(np.trace(M)), n, w)


def fingerprint(ops):
    lst = [(np.array(M).reshape(3, 3), np.array(t)) for M, t in ops]
    inv = [op_inv(M, t) for M, t in lst]
    sig = []
    for a, (Ma, ta) in enumerate(lst):
        nb = sorted((inv[b], op_inv(Ma @ Mb, (Ma @ tb + ta) % DEN)) for b, (Mb, tb) in enumerate(lst))
        sig.append((inv[a], tuple(nb)))
    return str(hash((len(lst), tuple(sorted(sig)))))


def gen_pool():
    pool = []
    for M in point_group():
        for k in range(0, DEN, 2):
            if (M == I3).all() and k == 0:
                continue
            pool.append((M.ravel().tolist(), [0, 0, k]))
    pool.append((I3.ravel().tolist(), [8, 4, 4]))      # R centring (obverse)
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--maxG', type=int, default=48)
    ap.add_argument('--levels', type=int, default=3)
    a = ap.parse_args()
    pool = gen_pool()
    cat = {}
    level = [[]]
    for lev in range(a.levels):
        found = {}
        for gens in level:
            for g in pool:
                ops = closure(gens + [g], a.maxG)
                if ops is None:
                    continue
                # keep only groups with a 3-fold or 6-fold axis (others are covered by groups.py)
                if not any(mat_order(np.array(M).reshape(3, 3)) in (3, 6) for M, t in ops):
                    if lev == a.levels - 1:
                        continue
                fp = fingerprint(ops)
                if fp not in cat and fp not in found:
                    found[fp] = (gens + [g], len(ops))
        level = [v[0] for v in found.values()]
        cat.update(found)
        print('level', lev + 1, 'new', len(found), 'total', len(cat), flush=True)
    rows = []
    for fp, (gens, n) in cat.items():
        ops = closure(gens, a.maxG)
        if not any(mat_order(np.array(M).reshape(3, 3)) in (3, 6) for M, t in ops):
            continue
        cent = sorted(t for M, t in ops if M == tuple(I3.ravel()) and any(t))
        rows.append({'fp': fp, 'G': n, 'centring': [list(t) for t in cent], 'std': True, 'hex': True, 'gens': gens})
    rows.sort(key=lambda r: (r['G'], r['fp']))
    json.dump(rows, open(a.out, 'w'))
    print('hex-family groups by order', sorted(Counter(r['G'] for r in rows).items()))


if __name__ == '__main__':
    main()
