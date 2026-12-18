# PC-90140 log

## 2026-12-17 17:27 UTC, folder set up

Folder created from the problem-selection session. Next: plan step 1 in CLAUDE.md (package, own verifier, reproduce thresholds).

## 2026-12-17 19:27 UTC, step 1: package downloaded and read

- Issue 1759 read again in full (statement, thresholds, checker description, pilot notes). Two comments, both from intake (accepted as PC-90140).
- Hugging Face dataset has no tasks/PC-090140 folder. Used the pinned GitHub package linked from the issue instead:
  yuema137/physics-commons-tasks at 84de40fa972e7c047978d3bf159890bd379ff90a, folder tasks/ellipsoid-packing.
  Fetched 107 blobs through the GitHub API into ref/gh (raw.githubusercontent.com was too slow). All 106 files listed in SHA256SUMS match.
- Read (not run): verifier/check.py, docs/verification.md, docs/pilot-searches.md, docs/literature.md, instances.json,
  internal_pilot/relax.py and homotopy_3_2.py, the pilot log, trial outputs.
- Checker facts that matter for us: exact Perram-Wertheim quartic P(mu), certificate P(k/2^30) > 0 at a float argmax,
  else exact Sturm count on (0,1) (0 roots = overlap, 1 = touching, 2 = separated). Self images: v^T A v >= 4.
  Density compared on a 40-digit enclosure. Success needs d_lo > T_hi + 1e-6. Numbers up to 4096 bits.
- Pilot (alpha-3-2): SQ-TR from Jin et al. carried to (9/4, 4/3, 1) in 6 SLSQP steps (FD Jacobians). Density fell
  monotonically from 0.75806 to 0.756634497034. Threshold to beat: 0.7566354971 (rounded up).
- Tools here: python3 (miniconda) with numpy, scipy (HiGHS via linprog), numba, gmpy2, mpmath. gcc/gfortran. 192 cores, load ~0.

## 2026-12-17 19:37 UTC, own verifier, relaxer, first search hit

- src/verify.py: exact verifier (gmpy2 rationals). PW quartic per near pair, rational certificate P(mu) > 0
  (float argmax, then exact Newton refinement), exact Sturm count as fallback. Self images v^T A v >= 4.
  Rigorous density bounds (Machin pi, isqrt). On all 6 shipped examples and 16 trial packings it gives the
  expected verdicts and the same densities and pair counts. Exact touching, 1e-12 overlap and 1e-12 gap
  cases come out right. The issue's printed pilot tau gives 0.7566344970334888575482912414775431097479.
- src/crosscheck.py: second exact test with no shared code (Wang-Wang-Kim quartic det(l A + B), sympy
  distinct positive root count, own image enumeration). Agrees on controls.
- src/relax.py: SLSQP with analytic PW Jacobians (checked against finite differences, error 6e-10).
  Relaxing the pilot packing gives 0.7566344970342, so the pilot is a converged local maximum.
  It has 148 contacts (F-1 < 1e-10) for 6N+3 = 147 degrees of freedom.
- src/fbmc.py + src/search.py: floppy-box NPT Monte Carlo (numba), pressure ramp p* = 1 to 1e5, then SLSQP polish.
- First test run, N=4, seed 1 (100 blocks x 50 sweeps, about 4 s): polished density 0.75686637469.
  Exported to rationals (src/export.py: integer quaternions ~2^40, 20-digit decimals, uniform expansion
  1 + 1.0e-11). verify.py: valid, density [0.7568663746671636830097..., ...], 2.3188e-4 above the pilot
  threshold, success true. crosscheck.py: valid (26 separated, 0 overlap). Saved in results/alpha32_N4_first/.

## 2026-12-17 19:49 UTC, broad search for alpha-3-2, structure of the N=4 packing

- Batch runs/a32_s1: N = 1-8, 10, 12, 100 seeds each, 200 blocks x 50 sweeps, p* = 1 to 1e5, then SLSQP polish (150 workers, ~6 min).
  Best per N: N=1 0.74048049 (lattice), N=2 0.75340746 (SM2), N=3 0.74048, N=4 0.7568663746902 (12 of 95 runs),
  N=5 0.74462, N=6 0.75340746, N=7 0.74942, N=8 0.7568663746902 (same structure doubled), N=10 0.75336, N=12 0.75340746.
- The N=4 maximum: space group Fdd2 (No. 43, polar 2-fold axis along x), F-centred orthorhombic conventional cell
  2.255552 x 7.862344 x 8.648587, 16 ellipsoids per conventional cell, one per asymmetric unit. Each ellipsoid
  touches its own translate along the short axis (columns of parallel ellipsoids). 13 contacts per particle,
  26 per primitive cell (27 degrees of freedom).
- Supercells 2x1x1 up to 2x2x2 (8-32 particles), random perturbation 3e-3, relaxed: all 19 runs return to 0.7568663746902.
- Shape homotopy of this structure (6 axis assignments): to self-dual 93/64 it reaches 0.74553 (SQ-TR 0.75806),
  to prolate sqrt3 it reaches 0.75659 (SM2 0.77073). So it only helps at this shape.
- Running: self-dual and prolate searches N = 1-8, and alpha-3-2 with a 3x slower ramp for N = 6, 8, 12, 16.

## 2026-12-17 20:25 UTC, other instances (small N), symmetry, symmetric search

- Self-dual, N = 1-8, 100 seeds each (runs/sd_s1): best is SM2 0.7508548 (N = 2, 4, 6, 8). Nothing near SQ-TR 0.75806.
- Prolate, N = 1-8, 100 seeds each (runs/pr_s1): best is SM2 0.7707316 (N = 2, 4, 8). Others 0.76469 (N=6), 0.76038 (N=3).
- Alpha-3-2, 3x slower ramp, N = 6, 8, 12, 16, 50 seeds each (runs/a32_s2): best SM2 0.7534075. The MC ends near
  0.72 for N >= 12 (glassy), so large cells are not searched well by this ramp.
- results/alpha-3-2/: final packing (same file as results/alpha32_N4_first), README with verification and structure.
- src/symmetry.py: the printed SQ-TR has 8 operations, point group -42m, space group P-42_1c (No. 114),
  24 particles = 3 asymmetric units.
- src/symsearch.py: symmetry-constrained random search (generators = signed permutation matrices with translations
  on a 1/8 grid, closure mod 1, Z' independent ellipsoids, SLSQP in symmetric variables, then free polish).
  Test: Fdd2 with Z' = 1 at alpha-3-2 recovers 0.7568664 in about 15 of 175 starts, nothing higher. About 13 s per start.
- From about 20:10 UTC another job on the machine uses most cores.
  Our runs are capped at about 20 processes from now on.

## 2026-12-17 21:15 UTC, analytic symmetric optimiser, group catalog, self-dual search

- src/symopt.py: symmetric optimiser with analytic Jacobians (the symmetric parameters map affinely to the full
  variables, J_sym = J_full A). About 2 s per start for Fdd2 Z'=1 (before: 13 s with finite differences).
- The first P-42_1c test used wrong generators (closure of order 16, a different group). With the standard
  generators (y,-x,-z) and (x+1/2,-y+1/2,-z+1/2) (order 8), Z'=3 at self-dual: 8 of 252 starts reach
  0.7580600255 (printed SQ-TR polished, +1.6e-8), 18 reach a second P-42_1c minimum at 0.7570541688.
- src/symbatch.py (random 1-3 generators, Z' 1-2): about 190-240 jobs per instance, only SM2 found
  (alpha 0.7534075, self-dual 0.7508548, prolate 0.7707316). Stopped, replaced by the catalog search.
- SQ-TR at self-dual, free relaxation of the 24-particle cell after random perturbations (amp 1e-3, 2 seeds):
  both return to 0.758060025547. So it is a strict local maximum in its own cell.
- src/groups.py: catalog of groups generated by signed permutations with translations on the 1/4 grid, built
  by adding one generator at a time, deduplicated by a fingerprint that does not change under axis
  relabelling or origin shifts. Level 1: 70 groups. Level 2: 1186 (561 with standard centring only).
  Level 3 (needed for point group mmm and 4/mmm) is running.
- src/catsearch.py: every catalog group at Z' = 1..3 (N <= 48), 2 random starts with 4 basin hops each.
  Self-dual run on the 267 non-cubic level-2 groups (787 jobs, 24 workers) started (runs/cat_sd).

## 2026-12-17 23:15 UTC, self-dual catalog pass, faster PW kernel

- Group catalog level 3 done: 632 non-cubic groups with standard centring (orders 2: 14, 4: 86, 8: 243,
  16: 242, 32: 47). Orders divisible by 3 contain a 3-fold (cubic) and are skipped for now.
- The other job on the machine (not ours) uses about 165 cores, load 260-275. We run 24 workers only.
- SQ-TR at self-dual is also a strict local maximum in 2x1x1 and 1x1x2 supercells (48 particles, perturbed by
  1e-3): both return to 0.758060025547.
- runs/cat_sd3: self-dual, all 632 groups, Z' = 1..3 (N <= 48), small cells first. All N <= 8 jobs and most
  N = 12, 16 jobs are done: the best is SM2 0.7508548. Nothing above SM2 so far.
- src/pw.py: numba kernel for the Perram-Wertheim function (same Newton/bisection per pair). Agrees with the
  numpy version to 7e-15 in F. Symmetric optimiser 4.4x faster (2.5 s per start for N = 24).
- catsearch now does S quick starts (time cap per local optimisation), then basin hops only from the best two
  distinct minima. Restarted at 6 starts, 3 hops, 60 s cap (resumes, skipping finished jobs).
- results/alpha-3-2/issue_draft.md: draft of the solution form text (not posted).

## 2026-12-18 00:05 UTC, hexagonal-family groups

- src/symopt.py: orientations now transform with the Cartesian form of each operation (Mr). This is the same as
  before for orthogonal and monoclinic cells. New SymOptHex: hexagonal cell (a, c free).
- src/hexgroups.py: catalog of groups with a 3-fold or 6-fold axis (point parts from 6/mmm in the hexagonal
  basis, translations (0,0,k/6) and R centring, units 1/12). 151 groups found, 36 with standard (R) centring:
  orders 3: 2, 6: 10, 9: 1, 12: 13, 18: 5, 24: 3, 36: 2.
- Check: for 5 hexagonal groups the optimised configurations pass a full pair check of the whole cell
  (pw.neighbours, no symmetry used), min F-1 about -1e-12 at contacts, same density.
- runs/hex_sd: self-dual, 36 groups, Z' = 1..3, 6 starts + 3 hops (96 jobs, 6 workers).
- Main pass (runs/cat_sd3): N <= 16 done (best SM2 0.7508548). N = 24 in progress: best so far 0.7541082
  (several tetragonal G = 8, Z' = 3 groups), below SQ-TR.

## 2026-12-18 00:52 UTC, full cores, degenerate-cell fix, more searches

- The other job on the machine was paused, so all cores are available to us.
- Found and fixed a problem in the symmetric optimiser: when a cell collapsed, the image-shift list exploded
  (a few workers used 37-87 GB, and these were the very slow jobs). Fix: cell lengths are bounded below by
  1.9 x the smallest semi-axis (every lattice vector must be at least twice it), and a start is discarded if it
  needs more than 20000 image shifts. Regression: P-42_1c Z'=3 still finds SQ-TR in 9 of 178 starts.
- Main self-dual pass restarted with 166 workers, largest cells first. Jobs now take 40 s (N=32) to 100 s (N=48).
  It re-found SQ-TR (0.758060025547) in a G=16, Z'=3 group (N=48). Nothing denser so far.
- New: runs/cat_a32 (alpha-3-2, all 632 groups, Z' 1-3, N <= 48, 70 workers) and runs/cat_sd_z46 (self-dual,
  groups of order <= 8 at Z' = 4-6, N <= 48, 70 workers).
- release/pc90140-alpha-3-2/: local draft of the materials (README, check_output.txt, src, trajectory note).
  src/redact.py: redaction of the session transcript (e-mail, tokens, unrelated-job details). Nothing published.

## 2026-12-18 01:05 UTC, alpha-3-2 submission prepared (not posted)

- Form fetched again from OpenRSI-Foundation/physics-commons: unchanged. No other issue for PC-90140 besides 1759.
- Both verifiers rerun on the release copy: valid, 22 certificates, no touching pairs, 26 cross-check tests separated.
- Trajectory: src/export_trajectory.py keeps user messages (also queued ones), assistant text, tool calls and results,
  task notices and the compaction summary, with timestamps. It drops metadata records and hidden reasoning,
  removes lines and calls with private details (private term list kept outside the project), and fails if any
  term, address or id value remains. 7 user messages present.
- Searches still running: cat_a32 (alpha-3-2, best so far SM2 0.7534075), cat_sd_z46 (self-dual, best SQ-TR again),
  cat_sd3 and hex_sd tails. Nothing above any threshold besides the Fdd2 packing.
- Release folder release/pc90140-alpha-3-2 ready. Issue text in results/alpha-3-2/issue_body.md. Waiting for the user's yes.

## 2026-12-18 01:11 UTC, publishing the alpha-3-2 result (user said yes)

- Searches at this time: cat_a32 418/1802 (best SM2 0.7534074636), cat_sd_z46 210/1029 and cat_sd3 1795/1802 (best SQ-TR
  0.7580600255). Nothing new above any threshold.
- Trajectory exported again, then the release folder is pushed to the public repository sultan11th/pc90140-alpha-3-2
  and the solution issue is opened in OpenRSI-Foundation/physics-commons.
