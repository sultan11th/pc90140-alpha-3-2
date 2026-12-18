"""Round a float packing to exact rationals and write packing.json (schema 1).

Quaternions -> integers of size about 2^QBITS; lattice and centres -> decimals with DIG digits
after the point.  Then the whole configuration is expanded uniformly by a factor s >= 1 chosen
from the float Perram-Wertheim margins of the *rounded* configuration, so that every pair is
strictly separated with relative clearance >= SAFETY.  Validity is then decided by verify.py.

usage: python3 src/export.py CFG.npz INSTANCE OUTDIR [--safety 1e-11]
"""
import argparse
import json
import os
import sys
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw import SQ, rot2quat, qrot, neighbours, all_F  # noqa: E402

getcontext().prec = 60
QBITS = 40
DIG = 20


def dec_str(x, dig=DIG):
    """Exact decimal string of a Fraction rounded to dig digits."""
    q = Fraction(x)
    scale = 10 ** dig
    n = (q.numerator * scale * 2 + q.denominator) // (2 * q.denominator)   # round half up
    sign = '-' if n < 0 else ''
    n = abs(n)
    s = '%s%d.%0*d' % (sign, n // scale, dig, n % scale)
    return s.rstrip('0').rstrip('.') if '.' in s else s


def export(L, C, R, instance, safety=1e-11):
    sq = SQ[instance]
    N = len(C)
    q = rot2quat(R)
    qi = np.round(q * 2 ** QBITS).astype(np.int64)
    Rq = qrot(qi.astype(float))
    # rationalise lattice and fractional coordinates (in float first, for the margin estimate)
    U = C @ np.linalg.inv(L)
    U -= np.floor(U)
    Lr = np.array([[float(Fraction(dec_str(Fraction(x)))) for x in row] for row in L])
    Cr = U @ Lr
    Cr = np.array([[float(Fraction(dec_str(Fraction(x)))) for x in row] for row in Cr])
    Ur = Cr @ np.linalg.inv(Lr)
    I, J, Sh = neighbours(Lr, Ur, 2 * np.sqrt(sq.max()) * 1.01)
    F = all_F(Lr, Ur, Rq, sq, I, J, Sh)
    fmin = F.min()
    s = max(1.0, 1.0 / np.sqrt(fmin)) * (1 + safety)
    sF = Fraction(s).limit_denominator(10 ** 15)
    if sF < Fraction(s):
        sF += Fraction(1, 10 ** 15)
    lat = [[dec_str(Fraction(x) * sF) for x in row] for row in Lr.tolist()]
    # centres: x = u L, with the exact rational lattice; keep decimals (rounding error << safety)
    Lex = [[Fraction(v) for v in row] for row in lat]
    cen = []
    for i in range(N):
        cx = [Fraction(dec_str(Fraction(Cr[i, t]))) * sF for t in range(3)]
        cen.append([dec_str(v) for v in cx])
    data = {'schema': 1, 'instance': instance, 'lattice': lat,
            'ellipsoids': [{'center': cen[i], 'quaternion': [str(int(v)) for v in qi[i]]} for i in range(N)]}
    info = {'fmin_rounded': float(fmin), 'scale': float(sF), 'pairs': int(len(F))}
    return data, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg')
    ap.add_argument('instance')
    ap.add_argument('outdir')
    ap.add_argument('--safety', type=float, default=1e-11)
    a = ap.parse_args()
    z = np.load(a.cfg)
    data, info = export(z['L'], z['C'], z['R'], a.instance, a.safety)
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, 'packing.json'), 'w') as f:
        json.dump(data, f, indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
