"""Supercell + random perturbation + relax, to test whether a structure stays a local maximum.
usage: python3 src/supercell.py CFG.npz INSTANCE n1 n2 n3 SEED AMP OUT.jsonl
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw import SQ, density, qrot, rot2quat
from relax import Relaxer


def supercell(L, C, R, n):
    U = C @ np.linalg.inv(L)
    Us, Rs = [], []
    for a in range(n[0]):
        for b in range(n[1]):
            for c in range(n[2]):
                Us.append((U + [a, b, c]) / n)
                Rs.append(R)
    L2 = L * np.array(n)[:, None]
    U2 = np.concatenate(Us)
    return L2, U2 @ L2, np.concatenate(Rs)


def main():
    cfg, inst, n1, n2, n3, seed, amp, out = sys.argv[1:9]
    z = np.load(cfg)
    sq = SQ[inst]
    L, C, R = supercell(z['L'], z['C'], z['R'], (int(n1), int(n2), int(n3)))
    rng = np.random.default_rng(int(seed))
    amp = float(amp)
    N = len(C)
    # expand cell slightly then perturb positions/orientations
    s = 1 + 3 * amp
    L = L * s
    C = C * s + amp * rng.standard_normal(C.shape)
    q = rot2quat(R)
    q = q + 0.5 * amp * rng.standard_normal(q.shape)
    R = qrot(q)
    t = time.time()
    rx = Relaxer(sq, L, C, R)
    m0 = rx.min_margin()
    d = rx.relax(rounds=40, maxiter=600, step=0.02)
    rec = {'cfg': cfg, 'n': [int(n1), int(n2), int(n3)], 'seed': int(seed), 'amp': amp, 'N': N,
           'margin0': float(m0), 'dens': d, 'margin': float(rx.min_margin()), 't': time.time() - t}
    with open(out, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    if d > 0.75686638:
        Lr, Cr, Rr = rx.state()
        np.savez(out.replace('.jsonl', '_n%s%s%s_s%s.npz' % (n1, n2, n3, seed)), L=Lr, C=Cr, R=Rr, sq=sq)
    print(json.dumps(rec))

main()
