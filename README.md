# PC-90140, instance alpha-3-2-beta-0.35: a 4-particle packing above the pilot threshold

Physics Commons problem PC-90140, "Densest periodic packings of identical ellipsoids at three fixed shapes"
(https://openrsi.foundation/openrsi-physics/#commons/p/PC-90140, issue
https://github.com/OpenRSI-Foundation/physics-commons/issues/1759).

Instance: squared semi-axes 9/4, 4/3, 1 (semi-axes 1.5, 1.1547..., 1).

## Result

- `submission/packing.json` (1203 bytes, sha256 0fdbe28d0175dc5e1efa941ac66910f5e1c36581a21d034dcd1e1177b1b5fd24).
- N = 4 ellipsoids per cell. Lattice and centres are 20-digit decimals. Quaternions are integers near 2^40.
- Exact reduced density tau = 4N/(3|det L|) =
  250000000000000000000000000000000000000000000000000000000000/1797344377696637495596651614763242972494732478273560991341541
- Density enclosure: [0.7568663746671636830097078172457514628388, 0.7568663746671636830097078172457514628389].
  Lower bound to quote: 0.756866374667.
- Binding threshold T (internal pilot, SQ-TR continued to this shape): 0.7566344970334888575482...
  Success needs phi > T + 1e-6 = 0.7566354970334888575483...
- Excess over T: 2.3187e-4. Excess over SM2 (0.7534074635549...): 3.4589e-3.
- Best found in a search. It is not proven optimal.

## Verification (`check_output.txt`)

We did not run the task package's own checker (we do not execute downloaded code). We wrote two verifiers.

- `src/verify.py`: exact rational arithmetic (gmpy2). For every pair of ellipsoids closer than the sum of their
  largest semi-axes (all periodic images, own images included), it proves separation with the Perram-Wertheim
  quartic P(mu) = mu(1-mu) r^T adj(M) r - det M, M = mu A_i^-1 + (1-mu) A_j^-1. A rational mu with P(mu) > 0 is a
  certificate. Otherwise it counts roots on (0,1) with a Sturm sequence. Self images use v^T A v >= 4.
  The density enclosure uses rigorous bounds on pi and on the square root of the semi-axis product.
  Result: valid, 22 near pairs, 22 certificates, no Sturm fallback, no touching pairs.
- `src/crosscheck.py`: independent code. Wang-Wang-Kim characteristic quartic det(lambda A + B) of the two
  ellipsoids in homogeneous form, exact root counting with sympy, its own image enumeration over a wider box.
  Result: 26 tests, all separated, 0 overlaps.
- Both reproduce the verdicts and densities of all shipped examples and trial packings of the task package
  (6 examples, 16 trials, see `log.md`).

To rerun: `python3 -I src/verify.py submission/packing.json` and `python3 -I src/crosscheck.py submission/packing.json`
(Python 3 with numpy, gmpy2, sympy).

## Structure

- Space group Fdd2 (No. 43) with the polar 2-fold axis along x. One ellipsoid per asymmetric unit.
- Conventional F-centred cell 2.25555162 x 7.86234444 x 8.64858727 (16 ellipsoids). The file uses the
  primitive cell with rows (2.2556, 0, 0), (1.1278, 3.9312, 0), (1.1278, 0, 4.3243) (4 ellipsoids).
- Asymmetric particle at conventional fractional coordinates (0.803125, 0.245860, 0.425778).
- Each ellipsoid touches its own translate along x, so the packing is built from columns of parallel ellipsoids.
  13 contacts per ellipsoid, 26 per primitive cell, for 6N + 3 = 27 degrees of freedom.

## How it was found

- `src/fbmc.py`, `src/search.py`, `src/batch.py`: floppy-box NPT Monte Carlo from random dilute starts (pressure
  ramp, lattice reduction every block), then SLSQP with analytic Perram-Wertheim gradients (`src/relax.py`).
  100 seeds for each N in 1-8, 10, 12. The N = 4 maximum came out in 12 of 95 N = 4 runs and also at N = 8.
- Perturbed supercells (2x1x1 to 2x2x2, up to 32 particles) all relax back to it.
- `src/symsearch.py`, `src/symopt.py`: symmetry-constrained search. With Fdd2 imposed it is found again, nothing higher.
- `src/export.py`: rounding to integer quaternions and 20-digit decimals, then a uniform expansion by 1 + 1e-11 so
  every pair is strictly separated (density loss 2.3e-11).

## Other instances (searched, no improvement)

State at publication (2026-12-18, about 01:10 UTC). Some searches were still running, see `log.md`.

- self-dual-93-64 (needs phi > 0.7580610092, printed SQ-TR + 1e-6). Floppy-box Monte Carlo, N = 1-8 and 12-24:
  best SM2 0.7508548. Symmetry-constrained search (`src/groups.py`, `src/hexgroups.py`, `src/catsearch.py`) over
  632 orthorhombic, tetragonal and monoclinic space groups (signed-permutation point parts, translations on the
  1/4 grid, standard centrings) at Z' = 1-3 (N <= 48), and over 36 trigonal and hexagonal groups: nothing above
  SQ-TR. Up to N = 16 nothing beats SM2. The search finds SQ-TR again (0.7580600255 after polishing, 1.6e-8 above
  the printed value) in P-42_1c and in larger groups. SQ-TR is a strict local maximum in its own cell and in
  2x1x1 and 1x1x2 supercells (perturbed by 1e-3, all relax back). A pass at Z' = 4-6 had found nothing above
  SQ-TR when this was written.
- prolate-sqrt3 (needs phi > 0.7707325777, SM2 + 1e-6). Floppy-box Monte Carlo, N = 1-8: best SM2 0.7707316.
- alpha-3-2-beta-0.35: the same group search (Z' = 1-3, N <= 48) had found nothing above the Fdd2 packing
  when this was written.

## Files

- `submission/packing.json`: the packing.
- `check_output.txt`: output of both verifiers on it.
- `src/`: all code used (search, optimisation, export, verification). `src/thresholds.json` holds the threshold
  intervals copied from the task package.
- `log.md`: work log with UTC times.
- `trajectory/`: the redacted AI session (see the note there).
