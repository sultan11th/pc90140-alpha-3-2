"""Local density maximisation of a periodic ellipsoid packing (float, SLSQP with analytic Jacobians).

Variables: lower-triangular lattice L (rows; 6 entries), fractional centres of particles 1..N-1
(particle 0 fixed), and orientation increments v_i (quaternion (1, v_i) composed with R0_i).
Objective: log det L (minimised).  Constraints: Perram-Wertheim F_p >= 1 for all near pairs.
"""
import numpy as np
from scipy.optimize import minimize

from pw import pw_F, neighbours, shape_mats, density, qrot

TRI = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]


def to_lower(B, C, R):
    """Rotate the whole configuration so that the lattice rows form a lower-triangular matrix."""
    # B = Lt Q  with Lt lower triangular: B^T = Q^T Lt^T  (QR of B^T)
    Qm, Rm = np.linalg.qr(B.T)          # B^T = Qm Rm  -> B = Rm^T Qm^T
    D = np.diag(np.sign(np.diag(Rm)))
    Qm, Rm = Qm @ D, D @ Rm
    Lt = Rm.T                            # lower triangular, positive diagonal (if det>0)
    rot = Qm.T                           # new vectors = old @ Qm  (row convention)
    if np.linalg.det(rot) < 0:           # keep proper rotation: flip handedness by reflecting z
        F = np.diag([1, 1, -1.0])
        Lt = Lt @ F
        rot = F @ rot
        # Lt is still lower triangular with diag sign change on (2,2)
    C2 = C @ rot.T
    R2 = np.einsum('ij,njk->nik', rot, R)
    return Lt, C2, R2


def dquat_rot(v):
    """R(q) for q=(1,v)/|.| and dR/dv_k, k=0..2.  v (N,3)."""
    N = len(v)
    q = np.concatenate([np.ones((N, 1)), v], axis=1)
    n = (q * q).sum(1)
    w, x, y, z = q.T
    M = np.stack([
        np.stack([w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], -1)], -2)
    R = M / n[:, None, None]
    # dM/dq for q = (w,x,y,z): we need k = x,y,z
    dMx = np.stack([np.stack([2 * x, 2 * y, 2 * z], -1), np.stack([2 * y, -2 * x, -2 * w], -1),
                    np.stack([2 * z, 2 * w, -2 * x], -1)], -2)
    dMy = np.stack([np.stack([-2 * y, 2 * x, 2 * w], -1), np.stack([2 * x, 2 * y, 2 * z], -1),
                    np.stack([-2 * w, 2 * z, -2 * y], -1)], -2)
    dMz = np.stack([np.stack([-2 * z, -2 * w, 2 * x], -1), np.stack([2 * w, -2 * z, 2 * y], -1),
                    np.stack([2 * x, 2 * y, 2 * z], -1)], -2)
    dR = []
    for k, dM in zip((x, y, z), (dMx, dMy, dMz)):
        dR.append((dM - 2 * k[:, None, None] * R) / n[:, None, None])
    return R, np.stack(dR, 1)          # (N,3,3), (N,3,3,3) [particle, k, i, j]


class Relaxer:
    def __init__(self, sq, B, C, R):
        self.sq = np.asarray(sq, float)
        Lt, C2, R2 = to_lower(np.asarray(B, float), np.asarray(C, float), np.asarray(R, float))
        self.L0 = Lt
        self.U0 = C2 @ np.linalg.inv(Lt)
        self.U0 -= np.floor(self.U0)
        self.R0 = R2
        self.N = len(C2)
        self.amax = np.sqrt(self.sq.max())

    # -------- variable packing
    def nvar(self):
        return 6 + 3 * (self.N - 1) + 3 * self.N

    def x0(self):
        return np.concatenate([[self.L0[a, b] for a, b in TRI], np.zeros(3 * (self.N - 1)), np.zeros(3 * self.N)])

    def unpack(self, x):
        L = np.zeros((3, 3))
        for k, (a, b) in enumerate(TRI):
            L[a, b] = x[k]
        N = self.N
        U = self.U0.copy()
        U[1:] += x[6:6 + 3 * (N - 1)].reshape(N - 1, 3)
        v = x[6 + 3 * (N - 1):].reshape(N, 3)
        return L, U, v

    def config(self, x):
        L, U, v = self.unpack(x)
        Rv, _ = dquat_rot(v)
        R = np.einsum('nij,njk->nik', Rv, self.R0)
        return L, U, R

    def set_pairs(self, x, extra=0.3):
        L, U, _ = self.unpack(x)
        self.I, self.J, self.Sh = neighbours(L, U, 2 * self.amax + extra)

    # -------- objective
    def f(self, x):
        return np.log(x[0] * x[2] * x[5])

    def df(self, x):
        g = np.zeros_like(x)
        g[0], g[2], g[5] = 1 / x[0], 1 / x[2], 1 / x[5]
        return g

    # -------- constraints
    def _eval(self, x):
        L, U, v = self.unpack(x)
        Rv, dRv = dquat_rot(v)
        S0 = shape_mats(self.R0, self.sq)
        S = np.einsum('nij,njk,nlk->nil', Rv, S0, Rv)
        I, J, Sh = self.I, self.J, self.Sh
        d = U[J] - U[I] + Sh
        r = d @ L
        F, lam, xx = pw_F(r, S[I], S[J])
        return L, U, v, Rv, dRv, S0, S, d, r, F, lam, xx

    def c(self, x):
        return self._eval(x)[9] - 1.0

    def jac(self, x):
        L, U, v, Rv, dRv, S0, S, d, r, F, lam, xx = self._eval(x)
        N, P = self.N, len(F)
        I, J = self.I, self.J
        Jm = np.zeros((P, self.nvar()))
        gr = 2 * (lam * (1 - lam))[:, None] * xx                   # dF/dr
        for k, (a, b) in enumerate(TRI):
            Jm[:, k] = gr[:, b] * d[:, a]
        gu = gr @ L.T                                               # dF/du_j = L gr  (row: gr @ L^T)
        off = 6
        for p in range(P):
            i, j = I[p], J[p]
            if j > 0:
                Jm[p, off + 3 * (j - 1): off + 3 * j] += gu[p]
            if i > 0:
                Jm[p, off + 3 * (i - 1): off + 3 * i] -= gu[p]
        # orientation: dF/dS_i = -lam(1-lam)^2 x x^T ; dF/dS_j = -lam^2 (1-lam) x x^T
        xxT = xx[:, :, None] * xx[:, None, :]
        Gi = -(lam * (1 - lam) ** 2)[:, None, None] * xxT
        Gj = -(lam ** 2 * (1 - lam))[:, None, None] * xxT
        # dS/dv_k = dRv_k S0 Rv^T + Rv S0 dRv_k^T ; tr(G dS) = 2 tr(G dRv_k S0 Rv^T)
        T = np.einsum('nkij,njl,nml->nkim', dRv, S0, Rv)            # dRv_k S0 Rv^T  (N,3,3,3)
        oo = off + 3 * (N - 1)
        ti = 2 * np.einsum('pim,pkmi->pk', Gi, T[I])
        tj = 2 * np.einsum('pim,pkmi->pk', Gj, T[J])
        for p in range(P):
            Jm[p, oo + 3 * I[p]: oo + 3 * I[p] + 3] += ti[p]
            Jm[p, oo + 3 * J[p]: oo + 3 * J[p] + 3] += tj[p]
        return Jm

    # -------- driver
    def relax(self, rounds=20, maxiter=500, step=0.05, tol=1e-14, verbose=False, ftol=1e-16):
        x = self.x0()
        hist = []
        for rnd in range(rounds):
            self.set_pairs(x)
            lb = x - step
            ub = x + step
            lb[[0, 2, 5]] = np.maximum(lb[[0, 2, 5]], 1e-3)
            res = minimize(self.f, x, jac=self.df, method='SLSQP',
                           constraints=[{'type': 'ineq', 'fun': self.c, 'jac': self.jac}],
                           bounds=list(zip(lb, ub)), options={'maxiter': maxiter, 'ftol': ftol})
            xn = res.x
            self.set_pairs(xn)
            cmin = self.c(xn).min()
            if not np.all(np.isfinite(xn)) or cmin < -1e-8:
                step /= 3
                if verbose:
                    print('round', rnd, 'rejected', res.message, cmin)
                if step < 1e-9:
                    break
                continue
            moved = np.abs(xn - x).max()
            x = xn
            self.rebase(x)
            x = self.x0()
            dens = self.density()
            hist.append(dens)
            if verbose:
                print('round %d dens %.13f cmin %.2e moved %.2e it %d %s' % (rnd, dens, cmin, moved, res.nit, res.message))
            if moved < tol:
                break
            if moved < step / 10:
                step = max(moved * 5, 1e-6)
        return self.density()

    def rebase(self, x):
        L, U, R = self.config(x)
        self.L0, self.U0, self.R0 = L, U - np.floor(U), R

    def density(self):
        return density(self.L0, self.N, self.sq)

    def min_margin(self):
        x = self.x0()
        self.set_pairs(x)
        return self.c(x).min()

    def state(self):
        return self.L0.copy(), (self.U0 @ self.L0).copy(), self.R0.copy()
