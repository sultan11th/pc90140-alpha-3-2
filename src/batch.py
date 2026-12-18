"""Run many floppy-box MC + polish jobs in parallel.  Results: OUTDIR/runs.jsonl, configs above --save.

usage: python3 src/batch.py INSTANCE OUTDIR --Ns 1,2,4 --seeds 0:100 --workers 150 [--blocks 200 --sweeps 50]
"""
import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def job(args):
    inst, N, seed, outdir, blocks, sweeps, pmax, save = args
    import numpy as np
    from pw import SQ, density
    from search import compress, polish
    sq = SQ[inst]
    t0 = time.time()
    try:
        B, u, q = compress(N, sq, seed, blocks, sweeps, 1.0, pmax)
        d_mc = density(B, N, sq)
        rx, d = polish(sq, B, u, q)
        marg = float(rx.min_margin())
        rec = {'instance': inst, 'N': N, 'seed': seed, 'dens_mc': d_mc, 'dens': d, 'margin': marg,
               't': time.time() - t0}
        if d >= save:
            L, C, R = rx.state()
            np.savez(os.path.join(outdir, 'cfg_N%d_s%d.npz' % (N, seed)), L=L, C=C, R=R, sq=sq)
    except Exception as e:
        rec = {'instance': inst, 'N': N, 'seed': seed, 'error': repr(e), 'tb': traceback.format_exc()[-500:]}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('instance')
    ap.add_argument('outdir')
    ap.add_argument('--Ns', default='1,2,3,4,5,6,7,8')
    ap.add_argument('--seeds', default='0:100')
    ap.add_argument('--workers', type=int, default=150)
    ap.add_argument('--blocks', type=int, default=200)
    ap.add_argument('--sweeps', type=int, default=50)
    ap.add_argument('--pmax', type=float, default=1e5)
    ap.add_argument('--save', type=float, default=0.754)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    s0, s1 = map(int, a.seeds.split(':'))
    Ns = [int(x) for x in a.Ns.split(',')]
    jobs = [(a.instance, N, s, a.outdir, a.blocks, a.sweeps, a.pmax, a.save) for s in range(s0, s1) for N in Ns]
    # heavier jobs first
    jobs.sort(key=lambda j: -j[1])
    out = open(os.path.join(a.outdir, 'runs.jsonl'), 'a')
    best = {}
    with Pool(a.workers) as pool:
        for rec in pool.imap_unordered(job, jobs):
            out.write(json.dumps(rec) + '\n')
            out.flush()
            if 'dens' in rec and rec['dens'] > best.get(rec['N'], 0):
                best[rec['N']] = rec['dens']
                print('N=%d seed=%d best %.12f' % (rec['N'], rec['seed'], rec['dens']), flush=True)
    print('done', json.dumps(best))


if __name__ == '__main__':
    main()
