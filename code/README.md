# Code for "The neighbours of a typical vertex of the ideal Poisson–Voronoi tessellation"

Repository: https://github.com/yspennstate/ipvt-typical-vertex-neighbours

The scripts below recompute every number in Section 8 of the paper. You need Python 3 with numpy, scipy, sympy and
mpmath. Each run uses one process and one thread, and finishes in under five minutes: `analytic.py` takes about 40 seconds, each `sim.py` run about 4 minutes (the
sampling budget is 240 seconds).

## Files

| file | content |
|------|---------|
| `analytic.py` | Symbolic (sympy) and numerical checks of the identities in the proofs: the boost Jacobian (Lemma 2.1); the Poisson kernel identity; the Palm Jacobian (Lemma 3.2), symbolically at `o` and by finite differences elsewhere; the spherical Jacobian (Lemma 6.1), symbolically for d = 3 and numerically for d = 3, 4, 5; the law of the facet support `c_0` and `Z_d`; the integral (6.1) for `Z_d` against its closed form (Remark 6.3) and the identity `(d−1)^d Z_d IDV_d/(d+1) = 1` with the vertex intensity of D'Achille–Curien–Enriquez–Lyons–Ünel; the Beta(3,5) moments by D-weighted Monte Carlo; the closed forms in d = 2 and 3; the mean edge length for d = 2..5 against the closed forms of D'Achille–Thäle, Corollary 2.4; overlapping caps for the regular simplex. |
| `analytic_out.txt` | Recorded output of `analytic.py`. |
| `sim.py` | Stationary simulation of the tessellation in d = 2 or 3. It samples the corona process, finds all vertices in a ball by a convex hull, and compares Palm averages with the theorems. The Palm computation of the paper is not used. |
| `sim_d2_seed101_out.txt`, `sim_d2_seed102_out.txt`, `sim_d3_seed201_out.txt`, `sim_d3_seed202_out.txt` | Recorded output of the single runs. |
| `sim_d2_pooled_out.txt`, `sim_d3_pooled_out.txt` | Pooled summaries of the two runs per dimension. |
| `make_table.py` | Prints the LaTeX of Table 1 of the paper (label `tab:sim`) from the two pooled summaries. |
| `sim_d*_seed*.npz` | Per-realization records saved by the single runs, read by the `combine` mode. |

## How to rerun

```sh
export OMP_NUM_THREADS=1
python3 analytic.py > analytic_out.txt

python3 sim.py 2 2.0 4.5 240 101 > sim_d2_seed101_out.txt
python3 sim.py 2 2.0 4.5 240 102 > sim_d2_seed102_out.txt
python3 sim.py 3 0.8 2.0 240 201 > sim_d3_seed201_out.txt
python3 sim.py 3 0.8 2.0 240 202 > sim_d3_seed202_out.txt
python3 sim.py combine sim_d2_seed101.npz sim_d2_seed102.npz > sim_d2_pooled_out.txt
python3 sim.py combine sim_d3_seed201.npz sim_d3_seed202.npz > sim_d3_pooled_out.txt
python3 make_table.py
```

Run the commands one after another, not in parallel. The arguments of `sim.py` are the dimension `d`, the radius
`r0` of the ball in which vertices are recorded, the radius `r1` of the ball in which the tessellation is computed
exactly, the sampling time in seconds, and the seed. The simulation samples until the time budget runs out, so the
number of realizations, and hence the last digits, depend on the machine. A fixed seed with the same number of
realizations gives the same output.
