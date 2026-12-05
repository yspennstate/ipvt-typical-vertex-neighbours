"""Stationary simulation of the ideal Poisson--Voronoi tessellation (IPVT) of H^d, d = 2 or 3.

The simulation does not use the Palm computation of the paper. It samples the corona process directly,
finds every vertex of the tessellation inside a hyperbolic ball around o, and records at each vertex the
separation R, the directions U of its d+1 nuclei seen from the vertex, and the lengths of its d+1 edges.
By stationarity, averages over these vertices estimate Palm expectations (ratio estimators).

Model.  Corona points (u, s): u uniform on S^{d-1}, s > 0, intensity sigma(du) ds.  The separation of the
hyperboloid point x = (x0, x') from (u, s) is s (x0 - x'.u)^m, m = d - 1.  With w = s^(1/m) and the Klein
coordinate k = x'/x0, minimising the separation is minimising w (1 - u.k), so the vertices are the lower
facets of the convex hull of the points w (u, 1) in R^(d+1).

Truncation (exact).  Inside the Klein ball |k| <= rho1 = tanh(r1), a nucleus with w > w_min (1+rho1)/(1-rho1)
is never closest.  Vertices are collected inside |k| < rho0 = tanh(r0).  An edge whose other end lies outside
|k| <= rho1 is censored; its length is then larger than r1 - r0, which is at least every threshold tested.

Standard errors treat each realisation as one independent unit (ratio estimator).
The vertex order returned by qhull is not a uniform labelling, so labels are permuted uniformly at random.

usage: python sim.py d r0 r1 seconds seed      (one thread; seconds is the sampling budget)
       python sim.py combine file1.npz file2.npz ...   (pooled summary of saved runs of the same d, r0, r1)
"""
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy import integrate
from scipy.spatial import ConvexHull
from scipy.stats import beta as beta_dist
from scipy.stats import gamma as gamma_dist

if sys.argv[1] == "combine":
    _z = [np.load(f) for f in sys.argv[2:]]
    d, r0, r1 = int(_z[0]["d"]), float(_z[0]["r0"]), float(_z[0]["r1"])
    assert all(int(z["d"]) == d and float(z["r0"]) == r0 and float(z["r1"]) == r1 for z in _z)
    budget, seed = 0.0, -1
else:
    d = int(sys.argv[1])
    r0, r1 = float(sys.argv[2]), float(sys.argv[3])
    budget, seed = float(sys.argv[4]), int(sys.argv[5])
m = d - 1
rng = np.random.default_rng(max(seed, 0))
rho0, rho1 = np.tanh(r0), np.tanh(r1)
fac_w = (1 + rho1) / (1 - rho1)


def unif_sphere(n):
    x = rng.normal(size=(n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def dirs_from(k, U):
    """Directions of the ideal points U (rows) seen from the point with Klein coordinate k,
    expressed in the frame obtained by the pure boost taking that point to o."""
    kk = np.linalg.norm(k)
    if kk == 0:
        return U.copy()
    g = 1 / np.sqrt(1 - kk * kk)
    kh = k / kk
    t = g * (1 - U @ k)
    sp = U + (((g - 1) * (U @ kh) - g * kk)[:, None]) * kh[None, :]
    sp = sp / t[:, None]
    return sp / np.linalg.norm(sp, axis=1, keepdims=True)


def hdist(k1, k2):
    c = (1 - k1 @ k2) / np.sqrt((1 - k1 @ k1) * (1 - k2 @ k2))
    return np.arccosh(max(c, 1.0))


def normals_supports(U):
    """Outward unit normal n_i of the facet opposite U[i] (pointing away from U[i]) and support c_i."""
    n = np.zeros((d + 1, d))
    c = np.zeros(d + 1)
    for i in range(d + 1):
        P = np.delete(U, i, axis=0)
        if d == 2:
            e = P[1] - P[0]
            v = np.array([-e[1], e[0]])
        else:
            v = np.cross(P[1] - P[0], P[2] - P[0])
        v /= np.linalg.norm(v)
        ci = v @ P[0]
        if v @ U[i] > ci:
            v, ci = -v, -ci
        n[i], c[i] = v, ci
    return n, c


# quadrature nodes on S^{d-1} for H(U, t)
if d == 2:
    NV = 6000
    ph = (np.arange(NV) + 0.5) * 2 * np.pi / NV
    VS = np.stack([np.cos(ph), np.sin(ph)], 1)
else:
    NV = 20000
    i = np.arange(NV) + 0.5
    zz = 1 - 2 * i / NV
    th = np.pi * (1 + 5 ** 0.5) * i
    VS = np.stack([np.sqrt(1 - zz * zz) * np.cos(th), np.sqrt(1 - zz * zz) * np.sin(th), zz], 1)


def H_of(n, c, t):
    """H(U,t) = int max{1, max_i [(1 - c_i z_i)/(1 - z_i n_i.v)]^m} sigma(dv), z_i = tanh t_i."""
    z = np.tanh(np.asarray(t, float))
    a = VS @ n.T
    ratio = ((1 - c * z)[None, :] / (1 - a * z[None, :])) ** m
    return np.maximum(1.0, ratio.max(1)).mean()


if d == 2:
    TESTS = [(0.5, 0.5, 0.5), (1.0, 1.0, 1.0), (1.0, 0, 0), (2.0, 0, 0), (0.3, 1.5, 0), (2.5, 2.5, 2.5)]
    TCUT = 2.5
    RGRID = [1, 2, 3, 4, 6]
else:
    TESTS = [(0.2, 0.2, 0.2, 0.2), (0.4, 0.4, 0.4, 0.4), (0.7, 0.7, 0.7, 0.7), (0.5, 0, 0, 0),
             (1.0, 0, 0, 0), (0.6, 0.6, 0, 0), (1.0, 1.0, 1.0, 1.0)]
    TCUT = 1.2
    RGRID = [1, 2, 4, 6, 8]
TESTS = [np.array(t) for t in TESTS]
assert max(t.max() for t in TESTS) <= r1 - r0 and TCUT <= r1 - r0
nT = len(TESTS)

# per-realisation record: [n_vertices, sum R, sum R^2, sum 1{R<=x} (x in RGRID), sum mean_i g_i, sum mean_i g_i^2,
#   sum mean_i min(L_i,TCUT), then for each test: indicator, formula (2), product of marginals, sum of caps]
# g_i is the support c_i of the facet opposite the i-th nucleus
nR = len(RGRID)
COL_IND = 6 + nR
WIDTH = COL_IND + 4 * nT
REC = []
censored = 0
nedges = 0
t_start = time.time()
while seed >= 0 and time.time() - t_start < budget:
    smin = rng.exponential(1.0)
    smax = smin * fac_w ** m
    s = np.concatenate([[smin], rng.uniform(smin, smax, rng.poisson(smax - smin))])
    top = smax
    while len(s) < d + 3:              # qhull needs d+3 points; these extra nuclei never win inside rho1
        top += rng.exponential(1.0)
        s = np.append(s, top)
    U = unif_sphere(len(s))
    w = s ** (1 / m)
    hull = ConvexHull(np.concatenate([w[:, None] * U, w[:, None]], 1))
    eq = hull.equations
    low = eq[:, -2] < 0
    K = np.full((len(eq), d), np.nan)
    K[low] = eq[low, :d] / (-eq[low, d:d + 1])
    nk = np.linalg.norm(K, axis=1)
    inside1 = low & (nk < rho1)
    rec = np.zeros(WIDTH)
    for f in np.where(low & (nk < rho0))[0]:
        k = K[f]
        perm = rng.permutation(d + 1)
        idx = hull.simplices[f][perm]
        x0 = 1 / np.sqrt(1 - k @ k)
        R = (x0 * np.mean(w[idx] * (1 - U[idx] @ k))) ** m
        n, c = normals_supports(dirs_from(k, U[idx]))
        g = c
        L = np.empty(d + 1)
        for j in range(d + 1):         # edge along which nucleus idx[j] is the omitted one
            nb = hull.neighbors[f][perm[j]]
            L[j] = hdist(k, K[nb]) if inside1[nb] else np.inf
        nedges += d + 1
        censored += np.sum(~np.isfinite(L))
        rec[0] += 1
        rec[1] += R
        rec[2] += R * R
        for a, x in enumerate(RGRID):
            rec[3 + a] += R <= x
        rec[3 + nR] += g.mean()
        rec[4 + nR] += (g * g).mean()
        rec[5 + nR] += np.minimum(L, TCUT).mean()
        for a, t in enumerate(TESTS):
            rec[COL_IND + a] += float(np.all(L > t))
            rec[COL_IND + nT + a] += H_of(n, c, t) ** (-(d + 1))
            prod, hsum = 1.0, 1.0
            for j in range(d + 1):
                tj = np.zeros(d + 1)
                tj[j] = t[j]
                hj = H_of(n, c, tj)
                prod *= hj ** (-(d + 1))
                hsum += hj - 1
            rec[COL_IND + 2 * nT + a] += prod
            rec[COL_IND + 3 * nT + a] += hsum ** (-(d + 1))
    REC.append(rec)
elapsed = time.time() - t_start
if seed >= 0:
    np.savez(f"sim_d{d}_seed{seed}.npz", REC=np.array(REC), d=d, r0=r0, r1=r1, seed=seed,
             censored=censored, nedges=nedges, elapsed=elapsed)
    label = f"seed={seed}"
else:
    REC = list(np.concatenate([z["REC"] for z in _z]))
    censored = int(sum(int(z["censored"]) for z in _z))
    nedges = int(sum(int(z["nedges"]) for z in _z))
    elapsed = float(sum(float(z["elapsed"]) for z in _z))
    label = "pooled seeds " + ",".join(str(int(z["seed"])) for z in _z)
REC = np.array(REC)
nb = REC[:, 0]
Nv = nb.sum()
nrep = len(REC)


def ratio(col):
    """ratio estimator sum_r X_r / sum_r n_r and its realisation-clustered standard error"""
    x = REC[:, col] if np.ndim(col) == 0 else col
    p = x.sum() / Nv
    return p, np.sqrt(np.sum((x - p * nb) ** 2)) / Nv


volB = 2 * np.pi * (np.cosh(r0) - 1) if d == 2 else np.pi * (np.sinh(2 * r0) - 2 * r0)
Z = 3 / np.pi if d == 2 else 8 * np.pi / 35
lam = Nv / (nrep * volB)
lam_se = nb.std() * np.sqrt(nrep) / (nrep * volB)
print(f"d={d} r0={r0} r1={r1} {label}: {nrep} realisations, {int(Nv)} vertices, sampling time {elapsed:.0f} s")
print(f"censored edges: {censored}/{nedges} = {censored / nedges:.4f} (all longer than r1-r0={r1 - r0})")
print(f"vertex intensity {lam:.4f} +- {lam_se:.4f}; Theorem: (d-1)^d Z_d/(d+1) = {m ** d * Z / (d + 1):.4f}")
G = gamma_dist(d + 1)
for name, col, ex in [("E R", 1, d + 1), ("E R^2", 2, (d + 1) * (d + 2))]:
    p, e = ratio(col)
    print(f"{name:6s} {p:8.4f} +- {e:.4f}   Gamma(d+1): {ex:8.4f}   z={(p - ex) / e:+.2f}")
for a, x in enumerate(RGRID):
    p, e = ratio(3 + a)
    ex = G.cdf(x)
    print(f"P(R<={x}) {p:.4f} +- {e:.4f}   Gamma(d+1): {ex:.4f}   z={(p - ex) / e:+.2f}")
if d == 2:
    f = lambda al: 4 / (3 * np.pi) * np.sin(al) * ((np.pi - al) * np.cos(al) + np.sin(al))
    m1 = integrate.quad(lambda a: np.cos(a) * f(a), 0, np.pi)[0]
    m2 = integrate.quad(lambda a: np.cos(a) ** 2 * f(a), 0, np.pi)[0]
else:
    m1, m2 = 1 / 4, 1 / 6          # c = 1 - 2q with q ~ Beta(3,5)
lab = "support c"
for name, col, ex in [(f"E {lab}", 3 + nR, m1), (f"E {lab}^2", 4 + nR, m2)]:
    p, e = ratio(col)
    print(f"{name} (pooled over facets) {p:.4f} +- {e:.4f}   law of Theorem: {ex:.4f}   z={(p - ex) / e:+.2f}")
if d == 2:
    def A(t, al):
        gg = 0.5 * (np.exp(-t) * (1 + np.cos(al)) + np.exp(t) * (1 - np.cos(al)))
        return (2 / np.pi) * gg * np.arctan(np.exp(t) * np.tan(al / 2)) - al / np.pi
    surv = lambda t: integrate.quad(lambda al: f(al) * (1 + A(t, al)) ** -3, 0, np.pi)[0]
else:
    surv = lambda t: integrate.quad(lambda q: beta_dist(3, 5).pdf(q) * (1 + q * q * np.expm1(2 * t)) ** -4, 0, 1)[0]
p, e = ratio(5 + nR)
ex = integrate.quad(surv, 0, TCUT)[0]
print(f"E min(L,{TCUT}) (uniform edge) {p:.4f} +- {e:.4f}   formula {ex:.4f}   z={(p - ex) / e:+.2f}")
print("joint survival P(L_i > t_i for all i): empirical | formula (2) | product of marginals | sum of caps")
for a, t in enumerate(TESTS):
    p, e = ratio(COL_IND + a)
    q, _ = ratio(COL_IND + nT + a)
    dif = REC[:, COL_IND + a] - REC[:, COL_IND + nT + a]
    de = np.sqrt(np.sum((dif - dif.sum() / Nv * nb) ** 2)) / Nv
    pi_, _ = ratio(COL_IND + 2 * nT + a)
    ps, _ = ratio(COL_IND + 3 * nT + a)
    print(f"  t={tuple(float(x) for x in t)}: {p:.4f} +- {e:.4f} | {q:.4f} (z={(p - q) / de:+.2f}) | {pi_:.4f} | {ps:.4f}")
print(f"total time {time.time() - t_start:.0f} s")
