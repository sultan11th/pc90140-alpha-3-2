"""Floating-point tools for periodic ellipsoid packings (search only; decisions use verify.py).

Conventions: lattice B has rows = lattice vectors; centre x = u @ B with fractional u.
Ellipsoid shape matrix S = R diag(a2,b2,c2) R^T (columns of R = body axes).
Perram-Wertheim: F(r) = max_l l(1-l) r^T [(1-l) S_i + l S_j]^{-1} r ; interiors disjoint iff F >= 1.
"""
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

SQ = {
    'alpha-3-2-beta-0.35': np.array([9 / 4, 4 / 3, 1.0]),
    'self-dual-93-64': np.array([93 / 64, 1.0, 64 / 93]),
    'prolate-sqrt3': np.array([3.0, 1.0, 1.0]),
}


def qrot(q):
    """Rotation matrices of quaternions q (...,4) (w,x,y,z), normalised."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([
        np.stack([w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], -1)], -2)
    return R


def rot2quat(R):
    """Quaternion (w,x,y,z) of rotation matrices R (...,3,3)."""
    R = np.asarray(R, float)
    out = []
    for M in R.reshape(-1, 3, 3):
        tr = np.trace(M)
        if tr > 0:
            s = np.sqrt(tr + 1.0) * 2
            q = [0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s]
        elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
            s = np.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2
            q = [(M[2, 1] - M[1, 2]) / s, 0.25 * s, (M[0, 1] + M[1, 0]) / s, (M[0, 2] + M[2, 0]) / s]
        elif M[1, 1] > M[2, 2]:
            s = np.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2
            q = [(M[0, 2] - M[2, 0]) / s, (M[0, 1] + M[1, 0]) / s, 0.25 * s, (M[1, 2] + M[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2
            q = [(M[1, 0] - M[0, 1]) / s, (M[0, 2] + M[2, 0]) / s, (M[1, 2] + M[2, 1]) / s, 0.25 * s]
        out.append(q)
    return np.array(out).reshape(R.shape[:-2] + (4,))


def load_packing(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'packing.json'
    d = json.loads(path.read_text())
    f = lambda s: float(Fraction(s))
    B = np.array([[f(x) for x in r] for r in d['lattice']])
    C = np.array([[f(x) for x in e['center']] for e in d['ellipsoids']])
    Q = np.array([[f(x) for x in e['quaternion']] for e in d['ellipsoids']])
    return d['instance'], B, C, qrot(Q)


def shape_mats(R, sq):
    return np.einsum('nik,k,njk->nij', R, sq, R)


try:
    import numba as _nb

    @_nb.njit(cache=True, inline='always')
    def _solve3(C, b):
        a00, a01, a02 = C[0, 0], C[0, 1], C[0, 2]
        a10, a11, a12 = C[1, 0], C[1, 1], C[1, 2]
        a20, a21, a22 = C[2, 0], C[2, 1], C[2, 2]
        c00 = a11 * a22 - a12 * a21
        c01 = a02 * a21 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c10 = a12 * a20 - a10 * a22
        c11 = a00 * a22 - a02 * a20
        c12 = a02 * a10 - a00 * a12
        c20 = a10 * a21 - a11 * a20
        c21 = a01 * a20 - a00 * a21
        c22 = a00 * a11 - a01 * a10
        det = a00 * c00 + a01 * c10 + a02 * c20
        out = np.empty(3)
        out[0] = (c00 * b[0] + c01 * b[1] + c02 * b[2]) / det
        out[1] = (c10 * b[0] + c11 * b[1] + c12 * b[2]) / det
        out[2] = (c20 * b[0] + c21 * b[1] + c22 * b[2]) / det
        return out

    @_nb.njit(cache=True)
    def _pw_F_nb(r, Si, Sj, iters):
        P = r.shape[0]
        Fo = np.empty(P)
        Lo = np.empty(P)
        Xo = np.empty((P, 3))
        C = np.empty((3, 3))
        D = np.empty((3, 3))
        for p in range(P):
            for a in range(3):
                for b in range(3):
                    D[a, b] = Sj[p, a, b] - Si[p, a, b]
            lam, lo, hi = 0.5, 0.0, 1.0
            rp = r[p]
            for it in range(iters):
                for a in range(3):
                    for b in range(3):
                        C[a, b] = (1 - lam) * Si[p, a, b] + lam * Sj[p, a, b]
                x = _solve3(C, rp)
                Dx = D @ x
                rx = rp[0] * x[0] + rp[1] * x[1] + rp[2] * x[2]
                xDx = x[0] * Dx[0] + x[1] * Dx[1] + x[2] * Dx[2]
                g = (1 - 2 * lam) * rx - lam * (1 - lam) * xDx
                y = _solve3(C, Dx)
                xDy = Dx[0] * y[0] + Dx[1] * y[1] + Dx[2] * y[2]
                h = -2 * rx - 2 * (1 - 2 * lam) * xDx + 2 * lam * (1 - lam) * xDy
                if g > 0:
                    lo = lam
                else:
                    hi = lam
                if h < 0:
                    nl = lam - g / h
                else:
                    nl = 0.5 * (lo + hi)
                if nl <= lo or nl >= hi:
                    nl = 0.5 * (lo + hi)
                if abs(nl - lam) < 1e-15:
                    lam = nl
                    break
                lam = nl
            for a in range(3):
                for b in range(3):
                    C[a, b] = (1 - lam) * Si[p, a, b] + lam * Sj[p, a, b]
            x = _solve3(C, rp)
            Fo[p] = lam * (1 - lam) * (rp[0] * x[0] + rp[1] * x[1] + rp[2] * x[2])
            Lo[p] = lam
            Xo[p] = x
        return Fo, Lo, Xo

    HAVE_NB = True
except Exception:  # numba missing: numpy path only
    HAVE_NB = False


def pw_F(r, Si, Sj, iters=40):
    """PW function: returns F, lam, x (= C^{-1} r).  r (P,3), Si,Sj (P,3,3).  Numba per pair when available."""
    if HAVE_NB and r.shape[0] > 0:
        return _pw_F_nb(np.ascontiguousarray(r, dtype=np.float64), np.ascontiguousarray(Si, dtype=np.float64),
                        np.ascontiguousarray(Sj, dtype=np.float64), iters)
    return pw_F_np(r, Si, Sj, iters)


def pw_F_np(r, Si, Sj, iters=40):
    """Vectorised numpy PW: returns F, lam, x (= C^{-1} r).  r (P,3), Si,Sj (P,3,3)."""
    P = r.shape[0]
    if P == 0:
        return np.zeros(0), np.zeros(0), np.zeros((0, 3))
    lam = np.full(P, 0.5)
    lo = np.zeros(P)
    hi = np.ones(P)
    for _ in range(iters):
        C = (1 - lam)[:, None, None] * Si + lam[:, None, None] * Sj
        x = np.linalg.solve(C, r[:, :, None])[:, :, 0]
        D = Sj - Si
        # f(l) = l(1-l) r^T C^-1 r ; f' = (1-2l) r^T x - l(1-l) x^T D x
        g = (1 - 2 * lam) * np.einsum('pi,pi->p', r, x) - lam * (1 - lam) * np.einsum('pi,pij,pj->p', x, D, x)
        # f'' : derivative of g
        y = np.linalg.solve(C, np.einsum('pij,pj->pi', D, x)[:, :, None])[:, :, 0]   # C^-1 D x
        xDx = np.einsum('pi,pij,pj->p', x, D, x)
        xDy = np.einsum('pi,pij,pj->p', x, D, y)
        h = -2 * np.einsum('pi,pi->p', r, x) - 2 * (1 - 2 * lam) * xDx + 2 * lam * (1 - lam) * xDy
        # maintain bracket on root of g (g decreasing since f concave)
        lo = np.where(g > 0, lam, lo)
        hi = np.where(g <= 0, lam, hi)
        step = np.where(h < 0, -g / np.where(h < 0, h, -1.0), 0.0)
        nl = lam + step
        bad = (nl <= lo) | (nl >= hi) | (h >= 0)
        nl = np.where(bad, 0.5 * (lo + hi), nl)
        if np.max(np.abs(nl - lam)) < 1e-15:
            lam = nl
            break
        lam = nl
    C = (1 - lam)[:, None, None] * Si + lam[:, None, None] * Sj
    x = np.linalg.solve(C, r[:, :, None])[:, :, 0]
    F = lam * (1 - lam) * np.einsum('pi,pi->p', r, x)
    return F, lam, x


def neighbours(B, U, cut):
    """All (i, j, shift) with i<=j (shift>0 lexicographically if i==j) and |r| < cut."""
    N = len(U)
    Binv = np.linalg.inv(B)
    nmax = [int(np.ceil(cut * np.linalg.norm(Binv[:, k]))) + 1 for k in range(3)]
    sh = np.array([(a, b, c) for a in range(-nmax[0], nmax[0] + 1)
                   for b in range(-nmax[1], nmax[1] + 1) for c in range(-nmax[2], nmax[2] + 1)], float)
    I, J, S = [], [], []
    for i in range(N):
        d = (U[i:] - U[i])[:, None, :] + sh[None, :, :]       # (N-i, M, 3)
        r = d @ B
        ok = np.linalg.norm(r, axis=2) < cut
        for jj, m in zip(*np.nonzero(ok)):
            j = i + jj
            s = sh[m]
            if j == i and tuple(s) <= (0, 0, 0):
                continue
            I.append(i); J.append(j); S.append(s)
    return np.array(I, int), np.array(J, int), np.array(S, float).reshape(-1, 3)


def all_F(B, U, R, sq, I, J, Sh):
    S = shape_mats(R, sq)
    r = (U[J] - U[I] + Sh) @ B
    F, lam, x = pw_F(r, S[I], S[J])
    return F


def density(B, N, sq):
    return N * 4 / 3 * np.pi * np.sqrt(np.prod(sq)) / abs(np.linalg.det(B))
