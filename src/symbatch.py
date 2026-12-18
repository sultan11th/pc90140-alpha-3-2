"""Random space-group search with basin hopping (symopt), many workers.

Each job: random group (1-3 generators: signed permutation matrices with translations on the 1/4 grid),
Z' in {1,2}, a few random starts, each followed by basin-hopping cycles.  Writes OUTDIR/sym.jsonl and saves
configurations above --save.

usage: python3 src/symbatch.py INSTANCE OUTDIR --jobs 1000 --workers 20 --seed 0
"""
import argparse
import json
import math
import os
import sys
import time
import traceback
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def random_group(rng, maxG=24):
    import numpy as np
    from symsearch import SP, closure
    for _ in range(200):
        k = rng.integers(1, 4)
        gens = []
        for _ in range(k):
            M = SP[rng.integers(len(SP))]
            t = tuple(int(x) for x in 2 * rng.integers(0, 4, 3))
            gens.append((M, t))
        ops = closure(gens, maxn=maxG)
        if ops is None or len(ops) < 2:
            continue
        return gens, ops
    return None, None


def job(args):
    inst, seed, outdir, save, starts, hops, maxN = args
    import numpy as np
    from pw import SQ
    from symopt import SymOpt, optimize, config
    from symsearch import cell_type
    rng = np.random.default_rng(seed)
    sq = SQ[inst]
    t0 = time.time()
    try:
        gens, ops = random_group(rng)
        if ops is None:
            return {'seed': seed, 'error': 'no group'}
        G = len(ops)
        Zp = 1 if (G > 12 or rng.random() < 0.6) else 2
        if G * Zp > maxN:
            Zp = 1
        classes, can_mono = cell_type(ops)
        mono = bool(can_mono and len(set(classes)) == 3 and rng.random() < 0.5)
        model = SymOpt(sq, ops, Zp, mono=mono)
        best = (0, None, None)
        trace = []
        for s in range(starts):
            p, R0, d = optimize(model, rng, phi0=0.35)
            cur = (d, p, R0)
            for h in range(hops):
                q = cur[1].copy()
                eps = rng.uniform(0.01, 0.06)
                q[:model.ncell] *= (1 + eps)
                o = model.ncell
                q[o:o + 3 * Zp] += rng.normal(0, 0.03, 3 * Zp)
                from symsearch import rotvec
                R0n = np.array([rotvec(rng.normal(0, 0.15, 3)) @ r for r in cur[2]])
                try:
                    p2, R2, d2 = optimize(model, rng, R0=R0n, p0=q)
                except Exception:
                    continue
                if d2 > cur[0] + 1e-10:
                    cur = (d2, p2, R2)
            trace.append(cur[0])
            if cur[0] > best[0]:
                best = cur
        rec = {'instance': inst, 'seed': seed, 'G': G, 'Zp': Zp, 'N': G * Zp, 'mono': mono,
               'gens': [[M.tolist(), list(t)] for M, t in gens], 'dens': best[0], 'trace': trace,
               't': time.time() - t0}
        if best[0] >= save:
            L, C, R = config(model, best[1], best[2])
            np.savez(os.path.join(outdir, 'sym_s%d.npz' % seed), L=L, C=C, R=R, sq=sq, p=best[1], R0=best[2])
        return rec
    except Exception as e:
        return {'seed': seed, 'error': repr(e), 'tb': traceback.format_exc()[-800:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('instance')
    ap.add_argument('outdir')
    ap.add_argument('--jobs', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--save', type=float, default=0.75)
    ap.add_argument('--starts', type=int, default=3)
    ap.add_argument('--hops', type=int, default=8)
    ap.add_argument('--maxN', type=int, default=32)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    jobs = [(a.instance, a.seed + k, a.outdir, a.save, a.starts, a.hops, a.maxN) for k in range(a.jobs)]
    out = open(os.path.join(a.outdir, 'sym.jsonl'), 'a')
    best = 0
    with Pool(a.workers) as pool:
        for rec in pool.imap_unordered(job, jobs):
            out.write(json.dumps(rec) + '\n')
            out.flush()
            if rec.get('dens', 0) > best:
                best = rec['dens']
                print('seed %d G %d Zp %d mono %s best %.12f' % (rec['seed'], rec['G'], rec['Zp'], rec['mono'], best), flush=True)
    print('done best', best)


if __name__ == '__main__':
    main()
