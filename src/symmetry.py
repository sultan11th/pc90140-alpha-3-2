"""Find point operations (signed permutation matrices in the cell frame) + translations that map a packing
onto itself (positions mod lattice, orientations up to axis signs).  Assumes an orthogonal cell aligned
with the axes (pass the conventional cell).  usage: python3 src/symmetry.py PACKING [tol]"""
import sys, os, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw import load_packing


def same_orient(Ra, Rb, tol):
    return all(abs(abs(Ra[:, k] @ Rb[:, k]) - 1) < tol for k in range(3))


def find_ops(cell, C, R, tol=1e-4):
    X = (C @ np.linalg.inv(cell)) % 1
    N = len(X)
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i in range(3):
                M[i, perm[i]] = signs[i]
            # M acts on Cartesian column vectors; in fractional coords of an orthogonal aligned cell:
            Mf = np.linalg.inv(cell.T) @ M @ cell.T  # x_frac' = Mf x_frac (column)
            if np.abs(Mf - np.round(Mf)).max() > 1e-3:
                continue
            for j in range(N):
                t = (X[j] - Mf @ X[0]) % 1
                ok = True
                for i in range(N):
                    p2 = (Mf @ X[i] + t) % 1
                    o2 = M @ R[i]
                    if not any(np.abs((p2 - X[k] + 0.5) % 1 - 0.5).max() < tol and same_orient(o2, R[k], 1e-3) for k in range(N)):
                        ok = False
                        break
                if ok:
                    ops.append((M.astype(int), np.round(t, 5)))
    return ops


if __name__ == '__main__':
    inst, B, C, R = load_packing(sys.argv[1])
    tol = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4
    print('cell\n', B)
    ops = find_ops(B, C, R, tol)
    print(len(ops), 'operations (incl. translations)')
    for M, t in ops:
        print(M.tolist(), t)
