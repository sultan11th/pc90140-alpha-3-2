"""Floppy-box NPT Monte Carlo for hard ellipsoids (numba), used to find candidate dense crystals.

State: lower-triangular lattice B (rows), fractional centres u (N,3), unit quaternions q (N,4).
Moves: particle translation, particle rotation, single lattice-entry change (NPT Metropolis with
reduced pressure p* = beta P v_particle).  Overlap test: Perram-Wertheim F < 1 (float, Newton).
"""
import math

import numba as nb
import numpy as np


@nb.njit(cache=True, fastmath=False)
def quat_to_S(q, sq):
    w, x, y, z = q[0], q[1], q[2], q[3]
    n = w * w + x * x + y * y + z * z
    R = np.empty((3, 3))
    R[0, 0] = (w * w + x * x - y * y - z * z) / n
    R[0, 1] = 2 * (x * y - w * z) / n
    R[0, 2] = 2 * (x * z + w * y) / n
    R[1, 0] = 2 * (x * y + w * z) / n
    R[1, 1] = (w * w - x * x + y * y - z * z) / n
    R[1, 2] = 2 * (y * z - w * x) / n
    R[2, 0] = 2 * (x * z - w * y) / n
    R[2, 1] = 2 * (y * z + w * x) / n
    R[2, 2] = (w * w - x * x - y * y + z * z) / n
    S = np.zeros((3, 3))
    A = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            s = 0.0
            a = 0.0
            for k in range(3):
                s += R[i, k] * sq[k] * R[j, k]
                a += R[i, k] * R[j, k] / sq[k]
            S[i, j] = s
            A[i, j] = a
    return S, A


@nb.njit(cache=True)
def solve3(C, r, out):
    a, b, c = C[0, 0], C[0, 1], C[0, 2]
    d, e, f = C[1, 0], C[1, 1], C[1, 2]
    g, h, i = C[2, 0], C[2, 1], C[2, 2]
    A0 = e * i - f * h
    A1 = c * h - b * i
    A2 = b * f - c * e
    B0 = f * g - d * i
    B1 = a * i - c * g
    B2 = c * d - a * f
    C0 = d * h - e * g
    C1 = b * g - a * h
    C2 = a * e - b * d
    det = a * A0 + b * B0 + c * C0
    out[0] = (A0 * r[0] + A1 * r[1] + A2 * r[2]) / det
    out[1] = (B0 * r[0] + B1 * r[1] + B2 * r[2]) / det
    out[2] = (C0 * r[0] + C1 * r[1] + C2 * r[2]) / det


@nb.njit(cache=True)
def pw_ok(r0, r1, r2, Si, Sj, target):
    """True if F(r) >= target (no overlap when target = 1)."""
    r = np.empty(3)
    r[0], r[1], r[2] = r0, r1, r2
    C = np.empty((3, 3))
    D = Sj - Si
    x = np.empty(3)
    y = np.empty(3)
    Dx = np.empty(3)
    lam = 0.5
    lo, hi = 0.0, 1.0
    for it in range(50):
        for a in range(3):
            for b in range(3):
                C[a, b] = (1 - lam) * Si[a, b] + lam * Sj[a, b]
        solve3(C, r, x)
        rx = r[0] * x[0] + r[1] * x[1] + r[2] * x[2]
        F = lam * (1 - lam) * rx
        if F >= target:
            return True
        for a in range(3):
            Dx[a] = D[a, 0] * x[0] + D[a, 1] * x[1] + D[a, 2] * x[2]
        xDx = x[0] * Dx[0] + x[1] * Dx[1] + x[2] * Dx[2]
        g = (1 - 2 * lam) * rx - lam * (1 - lam) * xDx
        solve3(C, Dx, y)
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
        if abs(nl - lam) < 1e-14:
            # converged: F is max
            for a in range(3):
                for b in range(3):
                    C[a, b] = (1 - nl) * Si[a, b] + nl * Sj[a, b]
            solve3(C, r, x)
            F = nl * (1 - nl) * (r[0] * x[0] + r[1] * x[1] + r[2] * x[2])
            return F >= target
        lam = nl
    return False


@nb.njit(cache=True)
def binv_norms(B):
    # inverse of B and column norms
    Bi = np.linalg.inv(B)
    H = np.empty(3)
    for k in range(3):
        H[k] = math.sqrt(Bi[0, k] ** 2 + Bi[1, k] ** 2 + Bi[2, k] ** 2)
    return H


@nb.njit(cache=True)
def pair_ok(i, j, u, B, S, H, amax, cmin, target):
    """Check particle i against particle j (j != i) and all images."""
    du0 = u[j, 0] - u[i, 0]
    du1 = u[j, 1] - u[i, 1]
    du2 = u[j, 2] - u[i, 2]
    du0 -= math.floor(du0 + 0.5)
    du1 -= math.floor(du1 + 0.5)
    du2 -= math.floor(du2 + 0.5)
    R2 = 4 * amax * amax
    r2min = 4 * cmin * cmin * target
    h0, h1, h2 = 2 * amax * H[0], 2 * amax * H[1], 2 * amax * H[2]
    for n0 in range(int(math.ceil(-h0 - du0)), int(math.floor(h0 - du0)) + 1):
        for n1 in range(int(math.ceil(-h1 - du1)), int(math.floor(h1 - du1)) + 1):
            for n2 in range(int(math.ceil(-h2 - du2)), int(math.floor(h2 - du2)) + 1):
                d0 = du0 + n0
                d1 = du1 + n1
                d2 = du2 + n2
                r0 = d0 * B[0, 0] + d1 * B[1, 0] + d2 * B[2, 0]
                r1 = d0 * B[0, 1] + d1 * B[1, 1] + d2 * B[2, 1]
                r2 = d0 * B[0, 2] + d1 * B[1, 2] + d2 * B[2, 2]
                dd = r0 * r0 + r1 * r1 + r2 * r2
                if dd >= R2 * target:
                    continue
                if dd < r2min:
                    return False
                if not pw_ok(r0, r1, r2, S[i], S[j], target):
                    return False
    return True


@nb.njit(cache=True)
def self_ok(i, B, A, H, amax, target):
    h0, h1, h2 = 2 * amax * H[0], 2 * amax * H[1], 2 * amax * H[2]
    for n0 in range(-int(h0), int(h0) + 1):
        for n1 in range(-int(h1), int(h1) + 1):
            for n2 in range(-int(h2), int(h2) + 1):
                if n0 == 0 and n1 == 0 and n2 == 0:
                    continue
                v0 = n0 * B[0, 0] + n1 * B[1, 0] + n2 * B[2, 0]
                v1 = n0 * B[0, 1] + n1 * B[1, 1] + n2 * B[2, 1]
                v2 = n0 * B[0, 2] + n1 * B[1, 2] + n2 * B[2, 2]
                q = 0.0
                v = (v0, v1, v2)
                for a in range(3):
                    for b in range(3):
                        q += v[a] * A[i, a, b] * v[b]
                if q < 4 * target:
                    return False
    return True


@nb.njit(cache=True)
def all_ok(u, B, S, A, amax, cmin, target):
    N = u.shape[0]
    H = binv_norms(B)
    for i in range(N):
        if not self_ok(i, B, A, H, amax, target):
            return False
        for j in range(i + 1, N):
            if not pair_ok(i, j, u, B, S, H, amax, cmin, target):
                return False
    return True


@nb.njit(cache=True)
def qmul(a, b):
    out = np.empty(4)
    out[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]
    out[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2]
    out[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1]
    out[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]
    return out


@nb.njit(cache=True)
def mc_block(u, q, B, sq, pstar, vpart, sweeps, dtrans, drot, dcell, seed):
    """Run MC sweeps; returns acceptance counts (trans, rot, cell) and attempts."""
    np.random.seed(seed)
    N = u.shape[0]
    amax = math.sqrt(max(sq[0], max(sq[1], sq[2])))
    cmin = math.sqrt(min(sq[0], min(sq[1], sq[2])))
    S = np.empty((N, 3, 3))
    A = np.empty((N, 3, 3))
    for i in range(N):
        Si, Ai = quat_to_S(q[i], sq)
        S[i] = Si
        A[i] = Ai
    acc = np.zeros(3)
    att = np.zeros(3)
    H = binv_norms(B)
    Binv = np.linalg.inv(B)
    for sw in range(sweeps):
        for mv in range(N + 1):
            if mv == N:
                # cell move
                att[2] += 1
                Bn = B.copy()
                k = np.random.randint(6)
                idx = ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))[k]
                Bn[idx[0], idx[1]] += dcell * (2 * np.random.random() - 1)
                V = abs(B[0, 0] * B[1, 1] * B[2, 2])
                Vn = abs(Bn[0, 0] * Bn[1, 1] * Bn[2, 2])
                if Bn[0, 0] <= 0 or Bn[1, 1] <= 0 or Bn[2, 2] <= 0:
                    continue
                arg = -pstar * (Vn - V) / vpart + N * math.log(Vn / V)
                if arg < 0 and np.random.random() > math.exp(arg):
                    continue
                Hn = binv_norms(Bn)
                ok = True
                for i in range(N):
                    if not self_ok(i, Bn, A, Hn, amax, 1.0):
                        ok = False
                        break
                    for j in range(i + 1, N):
                        if not pair_ok(i, j, u, Bn, S, Hn, amax, cmin, 1.0):
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    B[:, :] = Bn
                    H = Hn
                    Binv = np.linalg.inv(B)
                    acc[2] += 1
            else:
                i = np.random.randint(N)
                if np.random.random() < 0.5:
                    att[0] += 1
                    old = u[i].copy()
                    # Cartesian displacement converted to fractional
                    dx = np.empty(3)
                    for a in range(3):
                        dx[a] = dtrans * (2 * np.random.random() - 1)
                    for k in range(3):
                        u[i, k] = old[k] + dx[0] * Binv[0, k] + dx[1] * Binv[1, k] + dx[2] * Binv[2, k]
                        u[i, k] -= math.floor(u[i, k])
                    ok = True
                    for j in range(N):
                        if j != i and not pair_ok(i, j, u, B, S, H, amax, cmin, 1.0):
                            ok = False
                            break
                    if ok:
                        acc[0] += 1
                    else:
                        u[i] = old
                else:
                    att[1] += 1
                    oldq = q[i].copy()
                    oldS = S[i].copy()
                    oldA = A[i].copy()
                    dq = np.empty(4)
                    dq[0] = 1.0
                    for a in range(3):
                        dq[a + 1] = drot * (2 * np.random.random() - 1)
                    nq = qmul(dq, oldq)
                    nrm = math.sqrt(nq[0] ** 2 + nq[1] ** 2 + nq[2] ** 2 + nq[3] ** 2)
                    for a in range(4):
                        q[i, a] = nq[a] / nrm
                    Si, Ai = quat_to_S(q[i], sq)
                    S[i] = Si
                    A[i] = Ai
                    ok = self_ok(i, B, A, H, amax, 1.0)
                    if ok:
                        for j in range(N):
                            if j != i and not pair_ok(i, j, u, B, S, H, amax, cmin, 1.0):
                                ok = False
                                break
                    if ok:
                        acc[1] += 1
                    else:
                        q[i] = oldq
                        S[i] = oldS
                        A[i] = oldA
    return acc, att


# ----------------------------------------------------------------- python-level helpers

def lll_rows(B):
    """Integer unimodular U with U @ B LLL-reduced (rows)."""
    b = B.copy()
    U = np.eye(3, dtype=np.int64)

    def gs(b):
        bs = np.zeros((3, 3))
        mu = np.zeros((3, 3))
        for i in range(3):
            v = b[i].copy()
            for j in range(i):
                mu[i, j] = b[i] @ bs[j] / (bs[j] @ bs[j])
                v -= mu[i, j] * bs[j]
            bs[i] = v
        return bs, mu
    k = 1
    it = 0
    while k < 3 and it < 1000:
        it += 1
        bs, mu = gs(b)
        for j in range(k - 1, -1, -1):
            m = int(round(mu[k, j]))
            if m:
                b[k] -= m * b[j]
                U[k] -= m * U[j]
                bs, mu = gs(b)
        if bs[k] @ bs[k] >= (0.75 - mu[k, k - 1] ** 2) * (bs[k - 1] @ bs[k - 1]):
            k += 1
        else:
            b[[k, k - 1]] = b[[k - 1, k]]
            U[[k, k - 1]] = U[[k - 1, k]]
            k = max(k - 1, 1)
    return U


def quat_mul_np(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def reduce_cell(B, u, q):
    """LLL-reduce the lattice and rotate everything back to lower-triangular form (proper rotation)."""
    from pw import rot2quat
    U = lll_rows(B)
    if round(np.linalg.det(U)) < 0:
        U[2] = -U[2]
    B2 = U @ B
    u2 = u @ np.linalg.inv(U)          # positions x = u B = (u U^{-1}) (U B)
    u2 -= np.floor(u2)
    if np.linalg.det(B2) < 0:
        raise RuntimeError('negative orientation after reduction')
    Qm, Rm = np.linalg.qr(B2.T)        # B2 = Rm^T Qm^T
    D = np.diag(np.sign(np.diag(Rm)))
    Qm, Rm = Qm @ D, D @ Rm
    L = Rm.T
    rot = Qm.T                         # x'_col = rot x_col
    if np.linalg.det(rot) < 0:
        raise RuntimeError('improper rotation')
    rq = rot2quat(rot[None])[0]
    q2 = np.array([quat_mul_np(rq, qi) for qi in q])
    q2 /= np.linalg.norm(q2, axis=1, keepdims=True)
    return L, u2, q2


def random_start(N, sq, phi0, rng):
    vpart = 4 / 3 * np.pi * np.sqrt(np.prod(sq))
    V = N * vpart / phi0
    a = V ** (1 / 3)
    B = np.diag([a, a, a])
    # random but non-overlapping: start very dilute, fill randomly with rejection
    S = np.empty((N, 3, 3))
    A = np.empty((N, 3, 3))
    for _ in range(1000):
        u = rng.random((N, 3))
        q = rng.standard_normal((N, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        for i in range(N):
            S[i], A[i] = quat_to_S(q[i], sq)
        if all_ok(u, B, S, A, np.sqrt(sq.max()), np.sqrt(sq.min()), 1.0):
            return B, u, q
        B = B * 1.05
    raise RuntimeError('no start')
