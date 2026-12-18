"""Symmetry-constrained density maximisation with analytic Jacobians (float; candidates only).

Full model variables xf = [L (6 lower-triangular entries), U (3N fractional, unwrapped), v (3N)], with
R_j = R(q=(1,v_j)) R0_j.  A symmetric configuration is an affine image xf = A p + b of parameters
p = [cell params, x_k (3Z'), v_k (3Z')]:
  U_j = M_g x_k + t_g + w_j           (w_j integer wrap, fixed during one optimisation round)
  v_j = det(M_g) M_g v_k,  R0_j = det(M_g) M_g R0_k     (so S_j = M_g S_k M_g^T exactly)
  cell: orthogonal diag(l_c(0), l_c(1), l_c(2)) with length classes, or monoclinic rows
        (a,0,0), (0,b,0), (L20, 0, L22) with L20, L22 free.
Constraints: Perram-Wertheim F >= 1 for every pair whose first particle is an asymmetric representative.
"""
import itertools
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw import pw_F, shape_mats  # noqa: E402
from relax import dquat_rot, TRI  # noqa: E402
from symsearch import closure, cell_type, random_rot, rotvec  # noqa: E402


class SymOpt:
    def __init__(self, sq, ops, Zp, mono=False):
        self.sq = np.asarray(sq, float)
        self.ops = ops
        self.G = len(ops)
        self.Zp = Zp
        self.N = self.G * Zp
        self.classes, can_mono = cell_type(ops)
        self.mono = bool(mono and can_mono)
        self.ucls = sorted(set(self.classes))
        self.ncell = len(self.ucls) + (1 if self.mono else 0)   # monoclinic: lengths a,b + L20 (c via L22)
        self.Ms = np.array([M for M, t in ops], float)
        self.Mr = self.Ms.copy()     # Cartesian form of the point operations (orientations); = Ms for these cells
        self.dets = np.array([round(np.linalg.det(M)) for M, t in ops], float)
        self.ts = np.array([t for M, t in ops], float)
        self.amax = math.sqrt(self.sq.max())
        self.np = self.ncell + 6 * Zp
        self.nf = 6 + 6 * self.N
        if self.mono:
            # monoclinic needs classes all distinct (a, b, c lengths independent)
            assert len(self.ucls) == 3

    def lenidx(self):
        return [0, 1, 2] if self.mono else list(range(len(self.ucls)))

    def init_cell(self, rng, V, p):
        if self.mono:
            beta = rng.uniform(math.radians(65), math.radians(115))
            l = (V / math.sin(beta)) ** (1 / 3)
            a, b, c = [l * math.exp(rng.uniform(-0.35, 0.35)) for _ in range(3)]
            p[0], p[1], p[2], p[3] = a, b, c * math.sin(beta), c * math.cos(beta)
        else:
            l = V ** (1 / 3)
            for c in range(len(self.ucls)):
                p[c] = l * math.exp(rng.uniform(-0.35, 0.35))

    # ---------------- maps
    def cell_rows(self, p):
        if self.mono:
            a, b, c22, c20 = p[0], p[1], p[2], p[3]
            return np.array([[a, 0, 0], [0, b, 0], [c20, 0, c22]])
        lens = np.array([p[self.ucls.index(c)] for c in self.classes])
        return np.diag(lens)

    def build_A(self, W):
        """Affine map xf = A p + b for current integer wraps W (N,3)."""
        A = np.zeros((self.nf, self.np))
        b = np.zeros(self.nf)
        # lattice entries in TRI order: (0,0),(1,0),(1,1),(2,0),(2,1),(2,2)
        if self.mono:
            A[0, 0] = 1      # L00 = a
            A[2, 1] = 1      # L11 = b
            A[5, 2] = 1      # L22
            A[3, 3] = 1      # L20
        else:
            for k, (r, c) in enumerate(TRI):
                if r == c:
                    A[k, self.ucls.index(self.classes[r])] = 1
        for k in range(self.Zp):
            for g in range(self.G):
                j = k * self.G + g
                rowU = 6 + 3 * j
                rowV = 6 + 3 * self.N + 3 * j
                colx = self.ncell + 3 * k
                colv = self.ncell + 3 * self.Zp + 3 * k
                A[rowU:rowU + 3, colx:colx + 3] = self.Ms[g]
                b[rowU:rowU + 3] = self.ts[g] + W[j]
                A[rowV:rowV + 3, colv:colv + 3] = self.dets[g] * self.Mr[g]
        return A, b

    def R0_full(self, R0):
        out = np.empty((self.N, 3, 3))
        for k in range(self.Zp):
            for g in range(self.G):
                out[k * self.G + g] = self.dets[g] * self.Mr[g] @ R0[k]
        return out

    def unwrapped_U(self, p):
        x = p[self.ncell:self.ncell + 3 * self.Zp].reshape(self.Zp, 3)
        U = np.einsum('gij,kj->kgi', self.Ms, x) + self.ts[None]
        return U.reshape(-1, 3)

    # ---------------- pairs
    def pairs(self, L, U, cut):
        Linv = np.linalg.inv(L)
        nmax = [int(np.ceil(cut * np.linalg.norm(Linv[:, k]))) + 1 for k in range(3)]
        if np.prod([2 * n + 1 for n in nmax]) > 20000:
            raise ValueError('degenerate cell: too many image shifts %s' % nmax)
        sh = np.array(list(itertools.product(*[range(-n, n + 1) for n in nmax])), float)
        I, J, S = [], [], []
        for k in range(self.Zp):
            i = k * self.G
            d = (U - U[i])[:, None, :] + sh[None]
            r = d @ L
            ok = np.linalg.norm(r, axis=2) < cut
            for j, m in zip(*np.nonzero(ok)):
                if j == i and not sh[m].any():
                    continue
                I.append(i); J.append(j); S.append(sh[m])
        return np.array(I, int), np.array(J, int), np.array(S, float).reshape(-1, 3)

    # ---------------- full-model evaluation
    def full_eval(self, xf, R0f, I, J, Sh, want_jac=True):
        N = self.N
        L = np.zeros((3, 3))
        for k, (a, b) in enumerate(TRI):
            L[a, b] = xf[k]
        U = xf[6:6 + 3 * N].reshape(N, 3)
        v = xf[6 + 3 * N:].reshape(N, 3)
        Rv, dRv = dquat_rot(v)
        S0 = shape_mats(R0f, self.sq)
        S = np.einsum('nij,njk,nlk->nil', Rv, S0, Rv)
        d = U[J] - U[I] + Sh
        r = d @ L
        F, lam, xx = pw_F(r, S[I], S[J], iters=40)
        if not want_jac:
            return F - 1, None
        P = len(F)
        Jm = np.zeros((P, self.nf))
        gr = 2 * (lam * (1 - lam))[:, None] * xx
        for k, (a, b) in enumerate(TRI):
            Jm[:, k] = gr[:, b] * d[:, a]
        gu = gr @ L.T
        rows = np.arange(P)
        for t in range(3):
            np.add.at(Jm, (rows, 6 + 3 * J + t), gu[:, t])
            np.add.at(Jm, (rows, 6 + 3 * I + t), -gu[:, t])
        xxT = xx[:, :, None] * xx[:, None, :]
        Gi = -(lam * (1 - lam) ** 2)[:, None, None] * xxT
        Gj = -(lam ** 2 * (1 - lam))[:, None, None] * xxT
        T = np.einsum('nkij,njl,nml->nkim', dRv, S0, Rv)
        ti = 2 * np.einsum('pim,pkmi->pk', Gi, T[I])
        tj = 2 * np.einsum('pim,pkmi->pk', Gj, T[J])
        oo = 6 + 3 * N
        for t in range(3):
            np.add.at(Jm, (rows, oo + 3 * I + t), ti[:, t])
            np.add.at(Jm, (rows, oo + 3 * J + t), tj[:, t])
        return F - 1, Jm

    def volume(self, p):
        return abs(np.linalg.det(self.cell_rows(p)))

    def dvolume(self, p):
        g = np.zeros_like(p)
        L = self.cell_rows(p)
        V = self.volume(p)
        if self.mono:
            # V = a b L22
            g[0], g[1], g[2] = V / p[0], V / p[1], V / p[2]
        else:
            for c in range(3):
                g[self.ucls.index(self.classes[c])] += V / L[c, c]
        return g


class SymOptHex(SymOpt):
    """Hexagonal cell rows (a,0,0), (-a/2, a sqrt3/2, 0), (0,0,c); ops are integer matrices in that basis."""

    def __init__(self, sq, ops, Zp):
        self.sq = np.asarray(sq, float)
        self.ops = ops
        self.G = len(ops)
        self.Zp = Zp
        self.N = self.G * Zp
        self.mono = False
        self.classes, self.ucls = [0, 0, 0], [0]   # only so that SymOpt.build_A runs; lattice rows reset below
        self.ncell = 2
        self.Ms = np.array([M for M, t in ops], float)
        L1 = np.array([[1, 0, 0], [-0.5, math.sqrt(3) / 2, 0], [0, 0, 1]])
        self.Mr = np.array([L1.T @ M @ np.linalg.inv(L1.T) for M in self.Ms])
        err = max(np.abs(Mr @ Mr.T - np.eye(3)).max() for Mr in self.Mr)
        assert err < 1e-12, 'not an isometry of the hexagonal lattice'
        self.dets = np.array([round(np.linalg.det(M)) for M, t in ops], float)
        self.ts = np.array([t for M, t in ops], float)
        self.amax = math.sqrt(self.sq.max())
        self.np = self.ncell + 6 * Zp
        self.nf = 6 + 6 * self.N

    def lenidx(self):
        return [0, 1]

    def init_cell(self, rng, V, p):
        h = math.sqrt(3) / 2
        a = (V / h) ** (1 / 3) * math.exp(rng.uniform(-0.35, 0.35))
        p[0], p[1] = a, V / (h * a * a)

    def cell_rows(self, p):
        a, c = p[0], p[1]
        return np.array([[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0], [0, 0, c]])

    def build_A(self, W):
        A, b = SymOpt.build_A(self, W)
        A[:6, :self.ncell] = 0
        A[0, 0] = 1
        A[1, 0] = -0.5
        A[2, 0] = math.sqrt(3) / 2
        A[5, 1] = 1
        return A, b

    def dvolume(self, p):
        V = self.volume(p)
        g = np.zeros_like(p)
        g[0], g[1] = 2 * V / p[0], V / p[1]
        return g


def optimize(model, rng, phi0=0.35, rounds=60, maxiter=300, verbose=False, R0=None, p0=None, tmax=None):
    """Random symmetric start, then rounds of SLSQP (analytic Jacobian) with a trust region."""
    sq = model.sq
    Zp = model.Zp
    vpart = 4 / 3 * math.pi * math.sqrt(float(np.prod(sq)))
    if R0 is None:
        R0 = np.array([random_rot(rng) for _ in range(Zp)])
    if p0 is None:
        p = np.zeros(model.np)
        V = model.N * vpart / phi0
        model.init_cell(rng, V, p)
        p[model.ncell:model.ncell + 3 * Zp] = rng.random(3 * Zp)
    else:
        p = p0.copy()
    lenidx = model.lenidx()
    R0f = model.R0_full(R0)
    cut = 2 * model.amax

    def feasible_scale(p):
        U = model.unwrapped_U(p)
        L = model.cell_rows(p)
        I, J, Sh = model.pairs(L, U, cut * 1.05)
        if len(I) == 0:
            return 1.0
        W = np.zeros((model.N, 3))
        A, b = model.build_A(W)
        c, _ = model.full_eval(A @ p + b, R0f, I, J, Sh, want_jac=False)
        m = c.min() + 1
        return 1.0 if m >= 1 else 1 / math.sqrt(max(m, 1e-6)) * 1.001

    for _ in range(100):
        s = feasible_scale(p)
        if s == 1.0:
            break
        p[:model.ncell] *= s
        if model.mono:
            p[3] *= 1  # L20 already scaled above with the rest (ncell includes it)
    step = 0.15 * min(p[i] for i in lenidx)
    hist = []
    import time as _time
    t_start = _time.time()
    for rnd in range(rounds):
        if tmax is not None and _time.time() - t_start > tmax:
            break
        Uu = model.unwrapped_U(p)
        W = -np.floor(Uu)
        L = model.cell_rows(p)
        I, J, Sh = model.pairs(L, Uu + W, cut + max(0.3, 2.5 * step))
        A, b = model.build_A(W)
        # Sh is relative to wrapped coordinates U+W: consistent with A p + b (which includes W)
        pp = p.copy()
        pp[model.ncell + 3 * Zp:] = 0.0
        cons = {'type': 'ineq',
                'fun': lambda q: model.full_eval(A @ q + b, R0f, I, J, Sh, want_jac=False)[0] if len(I) else np.ones(1),
                'jac': lambda q: (model.full_eval(A @ q + b, R0f, I, J, Sh)[1] @ A) if len(I) else np.zeros((1, model.np))}
        lb = pp.copy(); ub = pp.copy()
        lb[:model.ncell] -= step; ub[:model.ncell] += step
        for i in lenidx:
            # every lattice vector is at least twice the smallest semi-axis (L22 of a monoclinic cell is not a length)
            floor = 0.2 if (model.mono and i == 2) else 1.9 * math.sqrt(float(sq.min()))
            lb[i] = max(lb[i], min(pp[i], floor))
        o = model.ncell
        lb[o:o + 3 * Zp] -= 0.08; ub[o:o + 3 * Zp] += 0.08
        lb[o + 3 * Zp:] = -0.25; ub[o + 3 * Zp:] = 0.25
        f = lambda q: math.log(model.volume(q))
        df = lambda q: model.dvolume(q) / model.volume(q)
        res = minimize(f, pp, jac=df, method='SLSQP', constraints=[cons], bounds=list(zip(lb, ub)),
                       options={'maxiter': maxiter, 'ftol': 1e-15})
        q = res.x
        if not np.all(np.isfinite(q)):
            step /= 3
            continue
        # validate with a fresh pair list
        Uq = model.unwrapped_U(q)
        Wq = -np.floor(Uq)
        Lq = model.cell_rows(q)
        R0q = R0.copy()
        V_ = q[o + 3 * Zp:].reshape(Zp, 3)
        Rv, _ = dquat_rot(V_)
        R0q = np.einsum('kij,kjl->kil', Rv, R0)
        R0fq = model.R0_full(R0q)
        q2 = q.copy(); q2[o + 3 * Zp:] = 0.0
        I2, J2, Sh2 = model.pairs(Lq, Uq + Wq, cut * 1.01)
        A2, b2 = model.build_A(Wq)
        cm = model.full_eval(A2 @ q2 + b2, R0fq, I2, J2, Sh2, want_jac=False)[0].min() if len(I2) else 1.0
        if cm < -1e-8:
            step /= 3
            if verbose:
                print(rnd, 'reject', cm, res.message)
            if step < 1e-8:
                break
            continue
        dv = model.volume(p) - model.volume(q2)
        moved = max(np.abs(q2[:model.ncell] - p[:model.ncell]).max(), np.abs(q[o:] - pp[o:]).max())
        p, R0, R0f = q2, R0q, R0fq
        dens = model.N * vpart / model.volume(p)
        hist.append(dens)
        if verbose:
            print(rnd, '%.12f' % dens, '%.1e' % cm, res.nit, res.message, 'step %.1e moved %.1e' % (step, moved))
        if rnd > 2 and dv < 1e-13 * model.volume(p):
            break
        if moved < step / 4:
            step = max(moved * 2, 1e-7)
    dens = model.N * vpart / model.volume(p)
    return p, R0, dens


def config(model, p, R0):
    """Full configuration (L, C, R) of the conventional cell."""
    L = model.cell_rows(p)
    U = model.unwrapped_U(p) % 1.0
    R0f = model.R0_full(R0)
    return L, U @ L, R0f
