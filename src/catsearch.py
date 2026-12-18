"""Search every group of a catalog (src/groups.py) at Z' = 1..zmax with random starts plus basin hopping.

usage: python3 src/catsearch.py INSTANCE CATALOG OUTDIR --workers 20 --starts 2 --hops 4 --maxN 48 --zmax 3
Writes OUTDIR/cat.jsonl (one line per (group, Z', rep)) and OUTDIR/cfg_g{gi}_z{Zp}_r{rep}.npz above --save.
"""
import argparse
import itertools
import json
import math
import os
import sys
import time
import traceback
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def prepare_ops(gens, hexa=False):
    """Closure of the generators, relabelled so that a monoclinic angle is allowed when any axis pair permits it."""
    import numpy as np
    if hexa:
        from hexgroups import closure as hclosure, ops_float
        return ops_float(hclosure(gens)), False
    from symsearch import closure, cell_type
    g2 = [(np.array(M).reshape(3, 3), np.array(t)) for M, t in gens]
    ops = closure(g2)
    best = ops
    for perm in itertools.permutations(range(3)):
        P = np.zeros((3, 3), int)
        for i in range(3):
            P[i, perm[i]] = 1
        o2 = [(P @ M @ P.T, P @ t) for M, t in ops]
        classes, mono = cell_type(o2)
        if mono and len(set(classes)) == 3:
            return o2, True
    return best, False


def job(args):
    inst, gi, gens, Zp, rep, seed, outdir, save, starts, hops, tmax, hexa = args
    import numpy as np
    from pw import SQ
    from symopt import SymOpt, SymOptHex, optimize, config
    from symsearch import rotvec
    rng = np.random.default_rng(seed)
    sq = SQ[inst]
    t0 = time.time()
    try:
        ops, mono = prepare_ops(gens, hexa)
        model = SymOptHex(sq, ops, Zp) if hexa else SymOpt(sq, ops, Zp, mono=mono)
        res = []
        trace = []
        for s in range(starts):
            try:
                p, R0, d = optimize(model, rng, phi0=0.35, tmax=tmax)
            except ValueError:
                trace.append(0.0)
                continue
            res.append((d, p, R0))
            trace.append(round(d, 10))
        if not res:
            return {'instance': inst, 'gi': gi, 'Zp': Zp, 'rep': rep, 'G': len(ops), 'N': len(ops) * Zp,
                    'dens': 0.0, 'trace': trace, 'note': 'all starts degenerate', 'hex': bool(hexa), 'mono': mono}
        res.sort(key=lambda x: -x[0])
        best = res[0]
        # basin hopping only from the best distinct minima
        seeds_h = [res[0]] + [r for r in res[1:] if abs(r[0] - res[0][0]) > 1e-7][:1]
        htrace = []
        for cur in seeds_h:
            for h in range(hops):
                q = cur[1].copy()
                q[:model.ncell] *= (1 + rng.uniform(0.01, 0.06))
                o = model.ncell
                q[o:o + 3 * Zp] += rng.normal(0, 0.03, 3 * Zp)
                R0n = np.array([rotvec(rng.normal(0, 0.15, 3)) @ r for r in cur[2]])
                try:
                    p2, R2, d2 = optimize(model, rng, R0=R0n, p0=q, tmax=tmax)
                except Exception:
                    continue
                if d2 > cur[0] + 1e-10:
                    cur = (d2, p2, R2)
            htrace.append(round(cur[0], 10))
            if cur[0] > best[0]:
                best = cur
        trace = trace + ['h'] + htrace
        rec = {'instance': inst, 'gi': gi, 'G': len(ops), 'Zp': Zp, 'N': len(ops) * Zp, 'mono': mono, 'rep': rep,
               'hex': bool(hexa),
               'seed': seed, 'dens': best[0], 'trace': trace, 't': round(time.time() - t0, 1)}
        if best[0] >= save:
            L, C, R = config(model, best[1], best[2])
            np.savez(os.path.join(outdir, 'cfg_g%d_z%d_r%d.npz' % (gi, Zp, rep)), L=L, C=C, R=R, sq=sq,
                     p=best[1], R0=best[2], gens=json.dumps(gens), mono=mono, hexa=hexa)
        return rec
    except Exception as e:
        return {'instance': inst, 'gi': gi, 'Zp': Zp, 'rep': rep, 'error': repr(e), 'tb': traceback.format_exc()[-600:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('instance')
    ap.add_argument('catalog')
    ap.add_argument('outdir')
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--starts', type=int, default=2)
    ap.add_argument('--hops', type=int, default=4)
    ap.add_argument('--maxN', type=int, default=48)
    ap.add_argument('--zmax', type=int, default=3)
    ap.add_argument('--zmin', type=int, default=1)
    ap.add_argument('--bigfirst', action='store_true')
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--rep0', type=int, default=0)
    ap.add_argument('--save', type=float, default=0.75)
    ap.add_argument('--minG', type=int, default=2)
    ap.add_argument('--gmax', type=int, default=0)
    ap.add_argument('--tmax', type=float, default=120.0, help='time cap per local optimisation (s)')
    ap.add_argument('--nocubic', action='store_true')
    ap.add_argument('--skip', default='', help='catalog whose groups are skipped (already searched)')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    cat = json.load(open(a.catalog))
    skip = set(g['fp'] for g in json.load(open(a.skip))) if a.skip else set()
    jobs = []
    for rep in range(a.rep0, a.rep0 + a.reps):
        for gi, g in enumerate(cat):
            if g['G'] < a.minG or not g.get('std', True):
                continue
            if a.gmax and g['G'] > a.gmax:
                continue
            if a.nocubic and g['G'] % 3 == 0 and not g.get('hex', False):
                continue
            if a.skip and g['fp'] in skip:
                continue
            for Zp in range(a.zmin, a.zmax + 1):
                if g['G'] * Zp > a.maxN:
                    break
                seed = 1000003 * rep + 1009 * gi + Zp
                jobs.append((a.instance, gi, g['gens'], Zp, rep, seed, a.outdir, a.save, a.starts, a.hops, a.tmax,
                             bool(g.get('hex', False))))
    done = set()
    fn = os.path.join(a.outdir, 'cat.jsonl')
    if os.path.exists(fn):
        for l in open(fn):
            r = json.loads(l)
            if 'dens' in r:
                done.add((r['gi'], r['Zp'], r['rep']))
    jobs = [j for j in jobs if (j[1], j[3], j[4]) not in done]
    # large jobs first for better load balance
    Gof = {gi: g['G'] for gi, g in enumerate(cat)}
    jobs.sort(key=lambda j: (Gof[j[1]] * j[3], j[1]), reverse=a.bigfirst)   # small cells first unless --bigfirst
    print('jobs', len(jobs), flush=True)
    out = open(os.path.join(a.outdir, 'cat.jsonl'), 'a')
    best = 0
    with Pool(a.workers) as pool:
        for rec in pool.imap_unordered(job, jobs):
            out.write(json.dumps(rec) + '\n')
            out.flush()
            if rec.get('dens', 0) > best:
                best = rec['dens']
                print('gi %d G %d Zp %d mono %s best %.12f' % (rec['gi'], rec['G'], rec['Zp'], rec['mono'], best),
                      flush=True)
    print('done best', best)


if __name__ == '__main__':
    main()
