"""Describe a packing: lattice, contacts, orientations, and pairwise orientation relations."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw import *


def analyze(inst, B, C, R, tol=1e-9):
    sq = SQ[inst]
    N = len(C)
    U = C @ np.linalg.inv(B)
    U -= np.floor(U)
    print('instance', inst, 'N', N, 'density %.13f' % density(B, N, sq))
    G = B @ B.T
    ln = np.sqrt(np.diag(G))
    ang = lambda i, j: np.degrees(np.arccos(G[i, j] / np.sqrt(G[i, i] * G[j, j])))
    print('lattice lengths', np.round(ln, 6), 'angles (12,13,23)', np.round([ang(0, 1), ang(0, 2), ang(1, 2)], 4))
    print('cell volume / N', abs(np.linalg.det(B)) / N)
    I, J, Sh = neighbours(B, U, 2 * np.sqrt(sq.max()) * 1.0001)
    F = all_F(B, U, R, sq, I, J, Sh)
    c = F - 1 < tol
    print('pairs', len(F), 'contacts (F-1<%g):' % tol, c.sum(), ' dof 6N+3 =', 6 * N + 3)
    per = np.zeros(N, int)
    for i, j in zip(I[c], J[c]):
        per[i] += 1
        per[j] += 1
    print('contacts per particle', per.tolist())
    print('gaps of non-contacts (smallest 5):', np.sort(F[~c] - 1)[:5])
    print('body axes (columns a,b,c) per particle:')
    for i in range(N):
        print(i, 'u', np.round(U[i], 5), 'a', np.round(R[i][:, 0], 4), 'b', np.round(R[i][:, 1], 4), 'c', np.round(R[i][:, 2], 4))
    print('relative rotations R_i^T R_j (rounded):')
    for i in range(N):
        for j in range(i + 1, N):
            M = R[i].T @ R[j]
            ang_ = np.degrees(np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1)))
            print(i, j, 'angle %.4f' % ang_, np.round(M, 4).tolist())
    return F, I, J, Sh


if __name__ == '__main__':
    p = sys.argv[1]
    if p.endswith('.npz'):
        z = np.load(p)
        inst = sys.argv[2]
        analyze(inst, z['L'], z['C'], z['R'])
    else:
        inst, B, C, R = load_packing(p)
        analyze(inst, B, C, R)
