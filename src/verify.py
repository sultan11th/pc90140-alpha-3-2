#!/usr/bin/env python3
"""Our own exact verifier for PC-90140 packings (periodic packings of identical ellipsoids).

Every accept/reject decision uses exact rational arithmetic (gmpy2.mpq):
  * pair test: Perram-Wertheim quartic P(mu) = mu(1-mu) r^T adj(M) r - det M,
    M = mu S_i + (1-mu) S_j.  Interiors disjoint iff P has a root in (0,1)
    (equivalently max_mu P >= 0).  Certificate: a rational mu with P(mu) > 0.
    Fallback: exact Sturm count of distinct roots of P in (0,1).
  * self images: v^T A v >= 4 for every nonzero lattice vector v.
  * candidate shifts: every integer n with |du_k + n_k| <= H_k, H_k >= 2 a_max |col_k B^-1|
    (a rational upper bound), so every image within 2 a_max is tested.
Density: tau = 4N/(3|det L|) exact, density = pi sqrt(a2 b2 c2) tau with rigorous
rational bounds on pi (Machin series with alternating-series tails) and on the square root.

Usage: python3 -I src/verify.py PACKING.json [--float-prefilter]
"""
import json
import math
import re
import sys
from pathlib import Path

import gmpy2
from gmpy2 import mpq, mpz

sys.set_int_max_str_digits(0) if hasattr(sys, 'set_int_max_str_digits') else None

INSTANCES = {
    'alpha-3-2-beta-0.35': ('9/4', '4/3', '1'),
    'self-dual-93-64': ('93/64', '1', '64/93'),
    'prolate-sqrt3': ('3', '1', '1'),
}
THRESH_FILE = Path(__file__).resolve().parent / 'thresholds.json'
MARGIN = mpq(1, 10 ** 6)

TOKEN = re.compile(r'[+-]?(?:\d+(?:/\d+)?|\d*\.\d+|\d+\.)')


def rat(s):
    if not isinstance(s, str) or not TOKEN.fullmatch(s):
        raise ValueError('bad number token %r' % (s,))
    if '/' in s:
        p, q = s.split('/')
        if int(q) == 0:
            raise ValueError('zero denominator')
        x = mpq(int(p), int(q))
    elif '.' in s:
        sign = -1 if s.startswith('-') else 1
        t = s.lstrip('+-')
        ip, fp = t.split('.')
        ip = ip or '0'
        x = sign * mpq(int(ip + fp) if (ip + fp) else 0, 10 ** len(fp))
    else:
        x = mpq(int(s))
    if max(x.numerator.bit_length(), x.denominator.bit_length()) > 4096:
        raise ValueError('number exceeds 4096 bits')
    return x


def load(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'packing.json'

    def nofloat(tok):
        raise ValueError('JSON float found')

    def pairs(kv):
        d = {}
        for k, v in kv:
            if k in d:
                raise ValueError('duplicate key ' + k)
            d[k] = v
        return d
    data = json.loads(path.read_text(), parse_float=nofloat, parse_constant=nofloat, object_pairs_hook=pairs)
    if set(data) != {'schema', 'instance', 'lattice', 'ellipsoids'} or data['schema'] != 1 or type(data['schema']) is not int:
        raise ValueError('bad top-level keys or schema')
    if data['instance'] not in INSTANCES:
        raise ValueError('unknown instance')
    L = [[rat(x) for x in row] for row in data['lattice']]
    if len(L) != 3 or any(len(r) != 3 for r in L):
        raise ValueError('lattice must be 3x3')
    ells = []
    for e in data['ellipsoids']:
        if set(e) != {'center', 'quaternion'} or len(e['center']) != 3 or len(e['quaternion']) != 4:
            raise ValueError('bad ellipsoid entry')
        c = [rat(x) for x in e['center']]
        q = [rat(x) for x in e['quaternion']]
        if all(x == 0 for x in q):
            raise ValueError('zero quaternion')
        ells.append((c, q))
    if not ells:
        raise ValueError('no ellipsoids')
    return data['instance'], L, ells


# ------------------------------------------------------------------ exact linear algebra

def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def adj3(m):
    return [[m[1][1] * m[2][2] - m[1][2] * m[2][1], m[0][2] * m[2][1] - m[0][1] * m[2][2], m[0][1] * m[1][2] - m[0][2] * m[1][1]],
            [m[1][2] * m[2][0] - m[1][0] * m[2][2], m[0][0] * m[2][2] - m[0][2] * m[2][0], m[0][2] * m[1][0] - m[0][0] * m[1][2]],
            [m[1][0] * m[2][1] - m[1][1] * m[2][0], m[0][1] * m[2][0] - m[0][0] * m[2][1], m[0][0] * m[1][1] - m[0][1] * m[1][0]]]


def inv3(m):
    d = det3(m)
    return [[x / d for x in row] for row in adj3(m)]


def rotation(q):
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    return [[(w * w + x * x - y * y - z * z) / n, 2 * (x * y - w * z) / n, 2 * (x * z + w * y) / n],
            [2 * (x * y + w * z) / n, (w * w - x * x + y * y - z * z) / n, 2 * (y * z - w * x) / n],
            [2 * (x * z - w * y) / n, 2 * (y * z + w * x) / n, (w * w - x * x - y * y + z * z) / n]]


def shape(q, sq):
    R = rotation(q)
    S = [[sum(R[i][k] * sq[k] * R[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
    A = [[sum(R[i][k] * R[j][k] / sq[k] for k in range(3)) for j in range(3)] for i in range(3)]
    return S, A


def quad(M, v):
    return sum(v[i] * M[i][j] * v[j] for i in range(3) for j in range(3))


# ------------------------------------------------------------------ polynomials (coefficient lists, low first)

def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]


def pmul(a, b):
    out = [mpq(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def pscale(a, c):
    return [c * x for x in a]


def pstrip(a):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


def peval(a, x):
    s = mpq(0)
    for c in reversed(a):
        s = s * x + c
    return s


def pw_poly(Si, Sj, r):
    """P(mu) = mu(1-mu) r^T adj(M) r - det M, M = S_j + mu (S_i - S_j)."""
    M = [[[Sj[a][b], Si[a][b] - Sj[a][b]] for b in range(3)] for a in range(3)]

    def cof(a1, b1, a2, b2, a3, b3, a4, b4):
        return padd(pmul(M[a1][b1], M[a2][b2]), pscale(pmul(M[a3][b3], M[a4][b4]), -1))
    adj = [[cof(1, 1, 2, 2, 1, 2, 2, 1), cof(0, 2, 2, 1, 0, 1, 2, 2), cof(0, 1, 1, 2, 0, 2, 1, 1)],
           [None, cof(0, 0, 2, 2, 0, 2, 2, 0), cof(0, 2, 1, 0, 0, 0, 1, 2)],
           [None, None, cof(0, 0, 1, 1, 0, 1, 1, 0)]]
    adj[1][0], adj[2][0], adj[2][1] = adj[0][1], adj[0][2], adj[1][2]
    det = padd(padd(pmul(M[0][0], adj[0][0]), pmul(M[0][1], adj[1][0])), pmul(M[0][2], adj[2][0]))
    qf = [mpq(0)]
    for a in range(3):
        for b in range(3):
            qf = padd(qf, pscale(adj[a][b], r[a] * r[b]))
    P = padd(pmul([mpq(0), mpq(1), mpq(-1)], qf), pscale(det, -1))
    return pstrip(P), pstrip(det)


def sturm_roots_01(P):
    """Number of distinct real roots of P in (0,1); requires P(0) != 0 != P(1)."""
    P = pstrip(P)
    dP = pstrip([k * P[k] for k in range(1, len(P))]) if len(P) > 1 else [mpq(0)]
    seq = [P, dP]
    while len(seq[-1]) > 1 or seq[-1][0] != 0:
        a, b = list(seq[-2]), seq[-1]
        if len(b) == 1:
            break
        while len(a) >= len(b) and any(x != 0 for x in a):
            coef = a[-1] / b[-1]
            sh = len(a) - len(b)
            for i, c in enumerate(b):
                a[i + sh] -= coef * c
            a.pop()
            if not a:
                a = [mpq(0)]
            a = pstrip(a)
        if all(x == 0 for x in a):
            break
        seq.append([-x for x in a])

    def changes(x):
        vals = [peval(s, x) for s in seq]
        vals = [v for v in vals if v != 0]
        return sum(1 for i in range(1, len(vals)) if (vals[i] > 0) != (vals[i - 1] > 0))
    return changes(mpq(0)) - changes(mpq(1))


def float_argmax(P, Dt):
    pf = [float(c) for c in P]
    df = [float(c) for c in Dt]

    def f(x):
        num = sum(c * x ** k for k, c in enumerate(pf))
        den = sum(c * x ** k for k, c in enumerate(df))
        return num / den if den > 0 else -math.inf
    lo, hi = 0.0, 1.0
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = f(a), f(b)
    for _ in range(90):
        if fa < fb:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = f(b)
        else:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = f(a)
    x = (lo + hi) / 2
    return x, f(x)


def exact_argmax_refine(P, mu0, iters=60):
    """Newton on P' in exact rationals (rounded to 2^-200 each step), starting at mu0."""
    dP = [k * P[k] for k in range(1, len(P))]
    d2P = [k * dP[k] for k in range(1, len(dP))]
    x = mpq(round(mu0 * 2 ** 52), 2 ** 52)
    for _ in range(iters):
        g, h = peval(dP, x), peval(d2P, x)
        if h == 0:
            break
        nx = x - g / h
        if not (0 < nx < 1):
            break
        nx = mpq(int(gmpy2.floor(nx * 2 ** 200)), 2 ** 200)
        if nx == x:
            break
        x = nx
    return x


def pair_test(Si, Sj, r):
    """Return ('separated'|'touching'|'overlap', how, float_margin)."""
    P, Dt = pw_poly(Si, Sj, r)
    mu_f, m_f = float_argmax(P, Dt)
    for bits in (30, 52):
        num = min(max(int(round(mu_f * 2 ** bits)), 1), 2 ** bits - 1)
        if peval(P, mpq(num, 2 ** bits)) > 0:
            return 'separated', 'certificate', m_f
    x = exact_argmax_refine(P, mu_f)
    if 0 < x < 1 and peval(P, x) > 0:
        return 'separated', 'certificate-refined', m_f
    n = sturm_roots_01(P)
    if n == 0:
        return 'overlap', 'sturm', m_f
    if n == 1:
        return 'touching', 'sturm', m_f
    if n == 2:
        return 'separated', 'sturm', m_f
    raise RuntimeError('more than two roots')


# ------------------------------------------------------------------ lattice

def lll_float(B):
    """Float LLL on rows; returns an integer unimodular matrix U (list of rows)."""
    import numpy as np
    b = np.array([[float(x) for x in r] for r in B])
    U = np.eye(3, dtype=object)
    U = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    bb = [list(map(float, r)) for r in b]

    def gs(bb):
        bs, mu = [], [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            v = list(bb[i])
            for j in range(i):
                mu[i][j] = sum(bb[i][t] * bs[j][t] for t in range(3)) / sum(x * x for x in bs[j])
                v = [v[t] - mu[i][j] * bs[j][t] for t in range(3)]
            bs.append(v)
        return bs, mu
    k = 1
    it = 0
    while k < 3 and it < 10000:
        it += 1
        bs, mu = gs(bb)
        for j in range(k - 1, -1, -1):
            m = round(mu[k][j])
            if m:
                bb[k] = [bb[k][t] - m * bb[j][t] for t in range(3)]
                U[k] = [U[k][t] - m * U[j][t] for t in range(3)]
                bs, mu = gs(bb)
        if sum(x * x for x in bs[k]) >= (0.75 - mu[k][k - 1] ** 2) * sum(x * x for x in bs[k - 1]):
            k += 1
        else:
            bb[k], bb[k - 1] = bb[k - 1], bb[k]
            U[k], U[k - 1] = U[k - 1], U[k]
            k = max(k - 1, 1)
    return U


def sqrt_upper(x, bits=64):
    """Rational upper bound of sqrt(x) for rational x >= 0."""
    s = mpz(1) << bits
    k = gmpy2.isqrt((x.numerator * s * s) // x.denominator)
    lo = mpq(k, s)
    return lo if lo * lo == x else mpq(k + 1, s)


def sqrt_lower(x, bits=256):
    s = mpz(1) << bits
    return mpq(gmpy2.isqrt((x.numerator * s * s) // x.denominator), s)


def pi_bounds(terms5=90, terms239=30):
    def atan_inv(q, n):
        part = mpq(0)
        for k in range(n):
            part += mpq((-1) ** k, (2 * k + 1) * mpz(q) ** (2 * k + 1))
        nxt = mpq(1, (2 * n + 1) * mpz(q) ** (2 * n + 1))
        # alternating series with decreasing terms: value between part and part +- next term
        return (part, part + nxt) if n % 2 == 0 else (part - nxt, part)
    a0, a1 = atan_inv(5, terms5)
    b0, b1 = atan_inv(239, terms239)
    return 16 * a0 - 4 * b1, 16 * a1 - 4 * b0


def dec(x, upper=False, places=40):
    s = mpz(10) ** places
    z = -((-x.numerator * s) // x.denominator) if upper else (x.numerator * s) // x.denominator
    sign = '-' if z < 0 else ''
    z = abs(z)
    return '%s%d.%0*d' % (sign, z // s, places, z % s)


# ------------------------------------------------------------------ main check

def verify(instance, L, ells, float_prefilter=False, verbose=False):
    sq = [rat(x) for x in INSTANCES[instance]]
    N = len(ells)
    detL = det3(L)
    if detL == 0:
        raise ValueError('singular lattice')
    U = lll_float(L)
    detU = det3([[mpq(x) for x in r] for r in U])
    if abs(detU) != 1:
        raise RuntimeError('LLL transform not unimodular')
    B = [[sum(U[i][k] * L[k][t] for k in range(3)) for t in range(3)] for i in range(3)]
    assert abs(det3(B)) == abs(detL)
    Binv = inv3(B)
    amax2, cmin2 = max(sq), min(sq)
    four_amax2, four_cmin2 = 4 * amax2, 4 * cmin2
    H = [sqrt_upper(four_amax2 * sum(Binv[t][k] ** 2 for t in range(3))) for k in range(3)]
    objs = []
    for c, q in ells:
        u = [sum(c[t] * Binv[t][k] for t in range(3)) for k in range(3)]
        u = [x - gmpy2.floor(x) for x in u]
        cc = [sum(u[k] * B[k][t] for k in range(3)) for t in range(3)]
        S, A = shape(q, sq)
        objs.append((u, cc, S, A))
    stats = {'pairs_tested': 0, 'certificates': 0, 'sturm': 0, 'touching': 0, 'self_vectors': 0,
             'min_pw_margin_float': math.inf}
    # self images
    import itertools
    rng = [range(-int(gmpy2.floor(H[k])), int(gmpy2.floor(H[k])) + 1) for k in range(3)]
    short = []
    for n in itertools.product(*rng):
        if n == (0, 0, 0):
            continue
        v = [n[0] * B[0][t] + n[1] * B[1][t] + n[2] * B[2][t] for t in range(3)]
        if sum(x * x for x in v) <= four_amax2:
            short.append(v)
    stats['self_vectors'] = len(short)
    seenA = {}
    for idx, (u, cc, S, A) in enumerate(objs):
        key = tuple(x for row in A for x in row)
        if key in seenA:
            continue
        seenA[key] = True
        for v in short:
            val = quad(A, v)
            if val < 4:
                return {'valid': False, 'error': 'self-image overlap', 'ellipsoid': idx}
            if val == 4:
                stats['touching'] += 1
            stats['min_pw_margin_float'] = min(stats['min_pw_margin_float'], float(val) / 4 - 1)
    # pairs i<j with all shifts
    Bf = [[float(x) for x in r] for r in B]
    lim_f = float(four_amax2) * (1 + 1e-6) + 1e-9
    for i in range(N):
        ui, ci, Si, Ai = objs[i]
        for j in range(i + 1, N):
            uj, cj, Sj, Aj = objs[j]
            du = [uj[k] - ui[k] for k in range(3)]
            ranges = [range(int(gmpy2.ceil(-H[k] - du[k])), int(gmpy2.floor(H[k] - du[k])) + 1) for k in range(3)]
            base = [cj[t] - ci[t] for t in range(3)]
            basef = [float(x) for x in base]
            for n in itertools.product(*ranges):
                if float_prefilter:
                    rf = [basef[t] + n[0] * Bf[0][t] + n[1] * Bf[1][t] + n[2] * Bf[2][t] for t in range(3)]
                    if rf[0] ** 2 + rf[1] ** 2 + rf[2] ** 2 > lim_f:
                        continue
                r = [base[t] + n[0] * B[0][t] + n[1] * B[1][t] + n[2] * B[2][t] for t in range(3)]
                d2 = r[0] ** 2 + r[1] ** 2 + r[2] ** 2
                if d2 > four_amax2:
                    continue
                if d2 < four_cmin2 or quad(Ai, r) < 1 or quad(Aj, r) < 1:
                    return {'valid': False, 'error': 'overlap (centre test)', 'pair': [i, j, list(n)]}
                st, how, m_f = pair_test(Si, Sj, r)
                stats['pairs_tested'] += 1
                stats['min_pw_margin_float'] = min(stats['min_pw_margin_float'], m_f)
                if how == 'sturm':
                    stats['sturm'] += 1
                else:
                    stats['certificates'] += 1
                if st == 'overlap':
                    return {'valid': False, 'error': 'overlap (Sturm: no root in (0,1))', 'pair': [i, j, list(n)]}
                if st == 'touching':
                    stats['touching'] += 1
    tau = mpq(4 * N, 3) / abs(detL)
    abc2 = sq[0] * sq[1] * sq[2]
    plo, phi = pi_bounds()
    slo = sqrt_lower(abc2)
    shi = slo if slo * slo == abc2 else slo + mpq(1, mpz(1) << 256)
    dlo, dhi = plo * slo * tau, phi * shi * tau
    out = {'valid': True, 'instance': instance, 'N': N, 'tau': str(tau),
           'density_interval': [dec(dlo), dec(dhi, True)], 'density_float': float(dlo)}
    out.update(stats)
    th = json.loads(THRESH_FILE.read_text()).get(instance) if THRESH_FILE.exists() else None
    if th:
        Thi = rat(th['binding_density_interval'][1])
        Tlo = rat(th['binding_density_interval'][0])
        out['binding_threshold'] = th['name']
        out['needed_above'] = dec(Thi + MARGIN, True)
        out['excess_over_T_lower'] = dec(dlo - Thi, False, 15)
        out['success'] = bool(dlo > Thi + MARGIN)
        out['beats_T_strictly'] = bool(dlo > Thi)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    fp = '--float-prefilter' in sys.argv
    inst, L, ells = load(args[0])
    res = verify(inst, L, ells, float_prefilter=fp)
    print(json.dumps(res))
    return 0 if res.get('valid') else 1


if __name__ == '__main__':
    raise SystemExit(main())
