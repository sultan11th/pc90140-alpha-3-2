#!/usr/bin/env python3
"""Independent exact cross-check of a packing.json with the Wang-Wang-Kim criterion (sympy).

For ellipsoids X^T A X <= 0 and X^T B X <= 0 in homogeneous coordinates, the quartic
f(l) = det(l A + B) has two distinct positive roots iff the ellipsoids are separated, one positive
double root iff they touch externally, and no positive root iff the interiors overlap
(two unit spheres at distance d: f = -(l+1)^2 (l^2 - (d^2-2) l + 1)).
Image enumeration is independent of verify.py: a fixed box of shifts from a float bound plus 2,
then an exact distance filter |r|^2 <= 4 a_max^2.

usage: python3 src/crosscheck.py PACKING_DIR_OR_JSON
"""
import itertools
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp

SQ = {'alpha-3-2-beta-0.35': (Fraction(9, 4), Fraction(4, 3), Fraction(1)),
      'self-dual-93-64': (Fraction(93, 64), Fraction(1), Fraction(64, 93)),
      'prolate-sqrt3': (Fraction(3), Fraction(1), Fraction(1))}


def rotq(q):
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    return [[(w * w + x * x - y * y - z * z) / n, 2 * (x * y - w * z) / n, 2 * (x * z + w * y) / n],
            [2 * (x * y + w * z) / n, (w * w - x * x + y * y - z * z) / n, 2 * (y * z - w * x) / n],
            [2 * (x * z - w * y) / n, 2 * (y * z + w * x) / n, (w * w - x * x - y * y + z * z) / n]]


def homog(A, c):
    """4x4 matrix of (x-c)^T A (x-c) - 1."""
    Ac = [sum(A[i][k] * c[k] for k in range(3)) for i in range(3)]
    cAc = sum(c[i] * Ac[i] for i in range(3))
    M = [[A[i][j] for j in range(3)] + [-Ac[i]] for i in range(3)]
    M.append([-Ac[0], -Ac[1], -Ac[2], cAc - 1])
    return M


lam = sp.Symbol('l')


def wwk(Ah, Bh):
    M = sp.Matrix(4, 4, lambda i, j: lam * sp.Rational(Ah[i][j].numerator, Ah[i][j].denominator)
                  + sp.Rational(Bh[i][j].numerator, Bh[i][j].denominator))
    f = sp.Poly(M.det(method='berkowitz'), lam)
    g = sp.Poly(sp.sqf_part(f.as_expr()), lam)
    npos = g.count_roots(0, None)
    if g.eval(0) == 0:
        raise RuntimeError('root at zero')
    return npos


def main():
    p = Path(sys.argv[1])
    if p.is_dir():
        p = p / 'packing.json'
    d = json.loads(p.read_text())
    sq = SQ[d['instance']]
    L = [[Fraction(x) for x in r] for r in d['lattice']]
    ells = [([Fraction(x) for x in e['center']], [Fraction(x) for x in e['quaternion']]) for e in d['ellipsoids']]
    N = len(ells)
    As = []
    for c, q in ells:
        R = rotq(q)
        As.append([[sum(R[i][k] * R[j][k] / sq[k] for k in range(3)) for j in range(3)] for i in range(3)])
    Lf = np.array([[float(x) for x in r] for r in L])
    Linv = np.linalg.inv(Lf)
    amax2 = max(sq)
    reach = 2 * math.sqrt(float(amax2))
    K = [int(math.ceil(reach * np.linalg.norm(Linv[:, k]))) + 2 for k in range(3)]
    Cf = np.array([[float(x) for x in c] for c, _ in ells])
    stats = {'separated': 0, 'touching': 0, 'overlap': 0, 'self_tested': 0}
    worst = None
    for i in range(N):
        for j in range(i, N):
            for n in itertools.product(*[range(-K[k] - 2, K[k] + 3) for k in range(3)]):
                if i == j and n <= (0, 0, 0):
                    continue
                rf = Cf[j] - Cf[i] + np.array(n) @ Lf
                if rf @ rf > 4 * float(amax2) * 1.01 + 1e-6:
                    continue
                shift = [sum(n[k] * L[k][t] for k in range(3)) for t in range(3)]
                cj = [ells[j][0][t] + shift[t] for t in range(3)]
                r = [cj[t] - ells[i][0][t] for t in range(3)]
                if sum(x * x for x in r) > 4 * amax2:
                    continue
                if i == j:
                    stats['self_tested'] += 1
                    v = sum(r[a] * As[i][a][b] * r[b] for a in range(3) for b in range(3))
                    if v < 4:
                        stats['overlap'] += 1
                    elif v == 4:
                        stats['touching'] += 1
                    else:
                        stats['separated'] += 1
                    continue
                npos = wwk(homog(As[i], ells[i][0]), homog(As[j], cj))
                key = {2: 'separated', 1: 'touching', 0: 'overlap'}[npos]
                stats[key] += 1
                if key == 'overlap':
                    worst = (i, j, n)
    stats['valid'] = stats['overlap'] == 0
    stats['N'] = N
    stats['shift_box'] = K
    if worst:
        stats['first_overlap'] = worst
    print(json.dumps(stats))
    return 0 if stats['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
