"""One floppy-box MC compression run followed by SLSQP polish.  Appends a JSON line per run.

usage: python3 src/search.py INSTANCE N SEED OUTDIR [--blocks 200] [--sweeps 50] [--pmax 1e5]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw import SQ, qrot, density  # noqa: E402
import fbmc  # noqa: E402


def compress(N, sq, seed, blocks=200, sweeps=50, p0=1.0, pmax=1e5, phi0=0.15, log=None):
    rng = np.random.default_rng(seed)
    vpart = 4 / 3 * np.pi * np.sqrt(np.prod(sq))
    B, u, q = fbmc.random_start(N, sq, phi0, rng)
    B, u, q = fbmc.reduce_cell(B, u, q)
    dt, dr, dc = 0.2, 0.2, 0.1 * B[0, 0]
    for k in range(blocks):
        p = p0 * (pmax / p0) ** (k / max(1, blocks - 1))
        acc, att = fbmc.mc_block(u, q, B, sq, p, vpart, sweeps, dt, dr, dc, int(rng.integers(2 ** 31)))
        ra = acc / np.maximum(att, 1)
        dt *= np.clip(ra[0] / 0.3, 0.5, 2.0)
        dr *= np.clip(ra[1] / 0.3, 0.5, 2.0)
        dc *= np.clip(ra[2] / 0.3, 0.5, 2.0)
        dt, dr, dc = min(dt, 1.0), min(dr, 1.0), min(dc, 1.0)
        B, u, q = fbmc.reduce_cell(B, u, q)
        if log is not None and (k % 20 == 0 or k == blocks - 1):
            log.append((k, p, density(B, N, sq), ra.tolist()))
    return B, u, q


def polish(sq, B, u, q, rounds=30):
    from relax import Relaxer
    C = u @ B
    R = qrot(q)
    rx = Relaxer(sq, B, C, R)
    d = rx.relax(rounds=rounds, maxiter=400, step=0.05)
    return rx, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('instance')
    ap.add_argument('N', type=int)
    ap.add_argument('seed', type=int)
    ap.add_argument('outdir')
    ap.add_argument('--blocks', type=int, default=200)
    ap.add_argument('--sweeps', type=int, default=50)
    ap.add_argument('--pmax', type=float, default=1e5)
    ap.add_argument('--p0', type=float, default=1.0)
    ap.add_argument('--save-above', type=float, default=0.75)
    a = ap.parse_args()
    sq = SQ[a.instance]
    t0 = time.time()
    log = []
    B, u, q = compress(a.N, sq, a.seed, a.blocks, a.sweeps, a.p0, a.pmax, log=log)
    d_mc = density(B, a.N, sq)
    t1 = time.time()
    rx, d = polish(sq, B, u, q)
    t2 = time.time()
    rec = {'instance': a.instance, 'N': a.N, 'seed': a.seed, 'dens_mc': d_mc, 'dens': d,
           'margin': float(rx.min_margin()), 't_mc': t1 - t0, 't_polish': t2 - t1, 'log': log}
    os.makedirs(a.outdir, exist_ok=True)
    if d >= a.save_above:
        L, C, R = rx.state()
        np.savez(os.path.join(a.outdir, 'cfg_%s_N%d_s%d.npz' % (a.instance, a.N, a.seed)), L=L, C=C, R=R, sq=sq)
    with open(os.path.join(a.outdir, 'runs.jsonl'), 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(json.dumps({k: rec[k] for k in ('N', 'seed', 'dens_mc', 'dens', 'margin', 't_mc', 't_polish')}))


if __name__ == '__main__':
    main()
