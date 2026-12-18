"""Carry a packing from one shape to another in log-axis steps, expanding then relaxing at each step.
usage: python3 src/homotopy.py CFG.npz FROM_INSTANCE TO_INSTANCE STEPS OUT.npz [perm e.g. 012]
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw import SQ, density, neighbours, all_F
from relax import Relaxer

cfg, fr, to, steps, out = sys.argv[1:6]
perm = [int(c) for c in sys.argv[6]] if len(sys.argv) > 6 else [0, 1, 2]
z = np.load(cfg)
L, C, R = z['L'], z['C'], z['R']
R = R[:, :, perm]
if np.linalg.det(R[0]) < 0:
    R = R.copy(); R[:, :, 2] *= -1
la0 = 0.5 * np.log(SQ[fr][perm])
la1 = 0.5 * np.log(SQ[to])
steps = int(steps)
for k in range(1, steps + 1):
    t = k / steps
    sq = np.exp(2 * ((1 - t) * la0 + t * la1))
    U = C @ np.linalg.inv(L)
    I, J, Sh = neighbours(L, U - np.floor(U), 2 * np.sqrt(sq.max()) * 1.6)
    m = all_F(L, U - np.floor(U), R, sq, I, J, Sh).min()
    s = 1.0 if m >= 1 else 1 / np.sqrt(m) * (1 + 1e-9)
    rx = Relaxer(sq, L * s, C * s, R)
    d = rx.relax(rounds=30, maxiter=500, step=0.05)
    L, C, R = rx.state()
    print(json.dumps({'t': t, 'sq': sq.tolist(), 'expand': s, 'density': d, 'margin': float(rx.min_margin())}), flush=True)
np.savez(out, L=L, C=C, R=R, sq=SQ[to])
