"""Analytic and numerical checks for the paper "The neighbours of a typical vertex of the ideal
Poisson--Voronoi tessellation".  One thread, under a minute.  usage: python analytic.py

 1. Lorentz invariance of the corona measure (Lemma 2.1): the boost Jacobian, symbolically.
 2. The Poisson kernel identity int (x0 - x'.v)^(-m) sigma(dv) = 1 at random points (d = 2, 3, 4).
 3. The Jacobian of the vertex parametrisation (Lemma 3.2): (m r)^d D(U) at o symbolically, and by finite
    differences at points other than o (d = 2, 3).
 4. The spherical Jacobian b^(d^2-2d-1) Delta(v) (Lemma 6.1): symbolically for d = 3 (sympy), numerically
    for d = 3, 4, 5 (Gram determinants by finite differences).
 5. The law of c_0, the constant Z_d = E D and the vertex intensity (d-1)^d Z_d/(d+1): exact for d = 2, 3;
    the integral (6.1) against the closed form of Remark 6.3 for d = 2..6, and the identity (d-1)^d Z_d IDV_d/(d+1) = 1
    (vertex intensity 1/IDV_d of D'Achille--Curien--Enriquez--Lyons--Unel).
    D-weighted Monte Carlo of the law of c_0 (d = 3, 4) and the Beta(3,5) moments.
 6. d = 2: closed form A(t, alpha), half-gap density, E L by direct quadrature and by the reversal integral.
 7. d = 3: single-ray integral, conditional law of v, joint density of (q, v), E L = 7/12.
 8. All d: E L = E log((1+c_0)/(1-c_0)) for d = 2..5, against the closed forms of
    D'Achille--Thale, Corollary 2.4.
 9. Overlapping caps for the regular simplex (d >= 3).
10. Accuracy of the sphere quadrature used by sim.py for H in d = 3.
"""
import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import sympy as sp
import mpmath as mp
from scipy import integrate
from scipy.special import gamma as G

T0 = time.time()
rng = np.random.default_rng(20261205)
mp.mp.dps = 30


def head(s):
    print("\n" + s)


# ---------------------------------------------------------------------------------------------- 1
head("1. Lorentz invariance of d^d xi/|xi| on the future null cone (boost along e_1, d = 3)")
t = sp.symbols("t", real=True)
x1, x2, x3 = sp.symbols("x1 x2 x3", real=True)
r = sp.sqrt(x1 ** 2 + x2 ** 2 + x3 ** 2)
psi = sp.Matrix([sp.sinh(t) * r + sp.cosh(t) * x1, x2, x3])
J = psi.jacobian([x1, x2, x3]).det()
rpsi = sp.sqrt(psi.dot(psi))
npsi = sp.sinh(t) * x1 + sp.cosh(t) * r   # positive, since cosh(t)|xi| > |sinh(t) x1|
print("   |psi|^2 - (sinh(t) x1 + cosh(t)|xi|)^2 =", sp.simplify(rpsi ** 2 - npsi ** 2))
print("   so |psi| = sinh(t) x1 + cosh(t)|xi|, and det D psi - |psi|/|xi| =", sp.simplify(J - npsi / r))

# ---------------------------------------------------------------------------------------------- 2
head("2. Poisson kernel identity: int (x0 - x'.v)^(-(d-1)) sigma(dv) = 1")
for d in [2, 3, 4]:
    m = d - 1
    for rad in [0.7, 2.0]:
        e = rng.normal(size=d)
        e /= np.linalg.norm(e)
        xp = np.sinh(rad) * e
        x0 = np.cosh(rad)
        # the integrand depends on v only through a = e.v, whose density is prop. to (1-a^2)^((d-3)/2)
        if d == 2:
            val = integrate.quad(lambda th: (x0 - np.sinh(rad) * np.cos(th)) ** (-m), 0, np.pi)[0] / np.pi
        else:
            w = lambda a: (1 - a * a) ** ((d - 3) / 2)
            val = integrate.quad(lambda a: w(a) * (x0 - np.sinh(rad) * a) ** (-m), -1, 1)[0] / integrate.quad(w, -1, 1)[0]
        print(f"   d={d} dist={rad}: {val:.15f}")


# ---------------------------------------------------------------------------------------------- 3
head("3. Jacobian of (x, r, U) -> nuclei: symbolic at o, finite differences elsewhere")
for d in [2, 3]:
    m = d - 1
    rr = sp.symbols("r", positive=True)
    U = sp.Matrix(d + 1, d, lambda i, j: sp.Symbol(f"u{i}{j}"))
    M = sp.Matrix(d + 1, d + 1, lambda i, j: 1 if j == 0 else m * rr * U[i, j - 1])
    D = sp.Matrix(d + 1, d + 1, lambda i, j: 1 if j == 0 else U[i, j - 1])
    print(f"   d={d}: det[(1, m r u_i)] - (m r)^d det[(1,u_i)] =", sp.expand(M.det() - (m * rr) ** d * D.det()))


def boost(y):
    x0 = np.sqrt(1 + y @ y)
    d = len(y)
    B = np.zeros((d + 1, d + 1))
    B[0, 0] = x0
    B[0, 1:] = y
    B[1:, 0] = y
    B[1:, 1:] = np.eye(d) + np.outer(y, y) / (1 + x0)
    return B


def sph(theta, phi):
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def nuclei_coords(p, d):
    """p = (y (d), r, angles of the frame directions) -> (s_i, angles of the ideal points v_i)."""
    m = d - 1
    y, r = p[:d], p[d]
    ang = p[d + 1:]
    B = boost(y)
    out = []
    for i in range(d + 1):
        u = np.array([np.cos(ang[i]), np.sin(ang[i])]) if d == 2 else sph(ang[2 * i], ang[2 * i + 1])
        xi = (r ** (1 / m)) * (B @ np.concatenate([[1.0], u]))
        s = xi[0] ** m
        v = xi[1:] / xi[0]
        if d == 2:
            out += [s, np.arctan2(v[1], v[0])]
        else:
            out += [s, np.arccos(np.clip(v[2], -1, 1)), np.arctan2(v[1], v[0])]
    return np.array(out)


for d in [2, 3]:
    m = d - 1
    worst = 0
    for trial in range(6):
        y = rng.normal(size=d) * 0.8
        r = rng.uniform(0.5, 3)
        if d == 2:
            ang = rng.uniform(-3, 3, size=3)
            U = np.stack([[np.cos(a), np.sin(a)] for a in ang])
        else:
            ang = np.ravel([[rng.uniform(0.3, 2.8), rng.uniform(-3, 3)] for _ in range(4)])
            U = np.stack([sph(ang[2 * i], ang[2 * i + 1]) for i in range(4)])
        p = np.concatenate([y, [r], ang])
        h = 1e-6
        Jm = np.zeros((len(p), len(p)))
        for k in range(len(p)):
            dp = np.zeros(len(p))
            dp[k] = h
            a1, a2 = nuclei_coords(p + dp, d), nuclei_coords(p - dp, d)
            diff = a1 - a2
            if d == 2:
                diff[1::2] = np.mod(diff[1::2] + np.pi, 2 * np.pi) - np.pi
            else:
                diff[2::3] = np.mod(diff[2::3] + np.pi, 2 * np.pi) - np.pi
            Jm[:, k] = diff / (2 * h)
        x0 = np.sqrt(1 + y @ y)
        val = abs(np.linalg.det(Jm)) * x0          # vol(dx) = dy / x0 in the chart y = x'
        if d == 3:                                 # sigma(dv) / sigma(du) in polar angles
            vang = nuclei_coords(p, d)
            val *= np.prod(np.sin(vang[1::3])) / np.prod(np.sin(ang[0::2]))
        pred = (m * r) ** d * abs(np.linalg.det(np.concatenate([np.ones((d + 1, 1)), U], 1)))
        worst = max(worst, abs(val / pred - 1))
    print(f"   d={d}: max relative deviation of the Jacobian density from (m r)^d D(U) at 6 random points: {worst:.2e}")

# ---------------------------------------------------------------------------------------------- 4
head("4. Spherical Jacobian: prod dA(u_j) = b^(d^2-2d-1) Delta(v) dA(n) dc prod dA(v_j)")
a, b_, c = sp.symbols("a b c", real=True)
ph = sp.symbols("phi1:4", real=True)
bb = sp.sqrt(1 - c ** 2)
n = sp.Matrix([sp.sin(a) * sp.cos(b_), sp.sin(a) * sp.sin(b_), sp.cos(a)])
f1 = sp.Matrix([sp.cos(a) * sp.cos(b_), sp.cos(a) * sp.sin(b_), -sp.sin(a)])
f2 = sp.Matrix([-sp.sin(b_), sp.cos(b_), 0])
params = list(ph) + [a, b_, c]
rows = []
vs = []
for j in range(3):
    v = sp.cos(ph[j]) * f1 + sp.sin(ph[j]) * f2
    vs.append((sp.cos(ph[j]), sp.sin(ph[j])))
    u = c * n + bb * v
    tj = -sp.sin(ph[j]) * f1 + sp.cos(ph[j]) * f2       # unit tangent of the small circle
    ej = (n - c * u) / bb                                  # unit meridian direction
    rows.append([sp.simplify(tj.dot(sp.diff(u, q))) for q in params])
    rows.append([sp.simplify(ej.dot(sp.diff(u, q))) for q in params])
Tm = sp.Matrix(rows)
detT = sp.simplify(Tm.det())
Delta = sp.Matrix([[1, vs[j][0], vs[j][1]] for j in range(3)]).det()
target = bb ** 2 * Delta * sp.sin(a)
print("   d=3, orthonormal tangent frames: det T =", sp.factor(detT))
print("   det T^2 - (b^2 Delta(v) sin a)^2 simplifies to:", sp.simplify(sp.expand(detT ** 2 - target ** 2)))


def frame(nv):
    """smooth orthonormal frame of the orthogonal complement of nv (Gram-Schmidt on fixed vectors)."""
    d = len(nv)
    F = []
    for k in range(d):
        w = np.eye(d)[k] - (np.eye(d)[k] @ nv) * nv
        for f in F:
            w -= (w @ f) * f
        if np.linalg.norm(w) > 1e-3 and len(F) < d - 1:
            F.append(w / np.linalg.norm(w))
    return np.array(F)


def sphere_point(angles):
    """point of S^k from k hyperspherical angles; density of the surface measure: prod sin^(k-i)."""
    k = len(angles)
    x = np.ones(k + 1)
    for i, t in enumerate(angles):
        x[i] *= np.cos(t)
        x[i + 1:] *= np.sin(t)
    return x


def sphere_density(angles):
    k = len(angles)
    return np.prod([np.sin(angles[i]) ** (k - 1 - i) for i in range(k)])


for d in [3, 4, 5]:
    worst = 0
    for trial in range(4):
        n0 = rng.normal(size=d)
        n0 /= np.linalg.norm(n0)
        g = frame(n0)                                    # chart for n near n0: n = normalise(n0 + y.g)
        c0 = rng.uniform(-0.8, 0.8)
        angs = [np.concatenate([rng.uniform(0.4, 2.7, size=d - 3), [rng.uniform(-3, 3)]]) for _ in range(d)]

        def F(p):
            y, cc = p[:d - 1], p[d - 1]
            nv = n0 + y @ g
            nv /= np.linalg.norm(nv)
            fr = frame(nv)
            bb_ = np.sqrt(1 - cc * cc)
            out = []
            for j in range(d):
                aj = p[d + j * (d - 2): d + (j + 1) * (d - 2)]
                out.append(cc * nv + bb_ * (sphere_point(aj) @ fr))
            return np.concatenate(out)

        p0 = np.concatenate([np.zeros(d - 1), [c0]] + angs)
        h = 1e-6
        Jm = np.stack([(F(p0 + h * e) - F(p0 - h * e)) / (2 * h) for e in np.eye(len(p0))], 1)
        gram = np.sqrt(abs(np.linalg.det(Jm.T @ Jm)))
        gram /= np.prod([sphere_density(aj) for aj in angs])
        bb_ = np.sqrt(1 - c0 * c0)
        Y = np.stack([np.concatenate([[1.0], sphere_point(aj)]) for aj in angs])
        pred = bb_ ** (d * d - 2 * d - 1) * abs(np.linalg.det(Y))
        worst = max(worst, abs(gram / pred - 1))
    print(f"   d={d}: max relative deviation at 4 random points: {worst:.2e}")

# ---------------------------------------------------------------------------------------------- 5
head("5. Law of c_0, Z_d = E D, vertex intensity")
cs = sp.symbols("c", real=True)
qs = sp.symbols("q", positive=True)
# d = 3: density of c prop. to (1-c^2)^2 (1+c)^2
w3 = (1 - cs ** 2) ** 2 * (1 + cs) ** 2 / 4
I3 = sp.integrate(w3, (cs, -1, 1))
dens_q = sp.simplify((w3 / I3).subs(cs, 1 - 2 * qs) * 2)
print("   d=3: density of q = (1-c)/2:", sp.factor(dens_q), " (Beta(3,5): 105 q^2 (1-q)^4)")
om = lambda k: 2 * sp.pi ** sp.Rational(k + 1, 2) / sp.gamma(sp.Rational(k + 1, 2))   # |S^k|
Z3 = om(1) ** 3 * om(2) ** (-2) * sp.factorial(3) / 2 ** 2 * I3
print("   d=3: Z_3 =", sp.simplify(Z3), "; vertex intensity 2^3 Z_3/4 =", sp.simplify(8 * Z3 / 4), "(16 pi/35)")
al = sp.symbols("alpha", positive=True)
f_half = sp.sin(al) * ((sp.pi - al) * sp.cos(al) + sp.sin(al))
nrm = sp.integrate(f_half, (al, 0, sp.pi))
print("   d=2: int_0^pi sin a [(pi-a) cos a + sin a] da =", sp.simplify(nrm))
Z2 = sp.Rational(2, 1) / sp.pi ** 2 * 4 * sp.Rational(1, 2) * nrm   # E[4 sin a sin b sin g], uniform simplex
print("   d=2: Z_2 =", sp.simplify(Z2), "; vertex intensity Z_2/3 =", sp.simplify(Z2 / 3), "(1/pi)")


def Zd_numeric(d):
    """Z_d = |S^{d-2}|^d |S^{d-1}|^{-(d-1)} d! (d-1)^{-(d-1)} int (1-c^2)^((d^2-d-2)/2) g_d(c) dc,
    g_d(c) = E (c - a)_+, a = n.u under sigma; written in the angle c = cos(alpha)."""
    omf = lambda k: 2 * mp.pi ** (mp.mpf(k + 1) / 2) / mp.gamma(mp.mpf(k + 1) / 2)
    wa = lambda th: mp.sin(th) ** (d - 2)
    nrm_a = mp.quad(wa, [0, mp.pi])
    gfun = lambda alpha: mp.quad(lambda th: (mp.cos(alpha) - mp.cos(th)) * wa(th), [alpha, mp.pi]) / nrm_a
    integral = mp.quad(lambda alpha: mp.sin(alpha) ** ((d - 2) * (d + 1) + 1) * gfun(alpha), [0, mp.pi])
    return omf(d - 2) ** d * omf(d - 1) ** (-(d - 1)) * mp.factorial(d) / mp.mpf(d - 1) ** (d - 1) * integral


def IDV(d):   # mean volume of the typical ideal Delaunay simplex, DCELU (4.13)
    return (2 * mp.sqrt(mp.pi) * mp.gamma(mp.mpf(d + 1) / 2) ** d * mp.gamma(mp.mpf(d * d) / 2)
            / (((d - 1) * mp.gamma(mp.mpf(d) / 2)) ** (d + 1) * mp.gamma(mp.mpf(d * d - 1) / 2)))


def Zd_closed(d):   # Remark 6.3: closed form from [SW, Thm 8.2.3] as used in D'Achille--Thale
    h = mp.mpf(1) / 2
    return (mp.gamma((d * d + 1) * h) * mp.gamma(d * h) ** (d + 1)
            / (mp.sqrt(mp.pi) * mp.gamma(d * d * h) * mp.gamma((d + 1) * h) ** d))


xx = sp.symbols("x", positive=True)   # x = (d^2-1)/2
expr = 2 * sp.gamma(xx + 1) / (2 * xx * sp.gamma(xx))
print("   Remark 6.3: with x = (d^2-1)/2, 2 Gamma((d^2+1)/2) / ((d^2-1) Gamma((d^2-1)/2)) = Gamma(x+1)/(x Gamma(x)) =",
      sp.gammasimp(expr))
for d in range(2, 7):
    Zd = Zd_numeric(d)
    lam = mp.mpf(d - 1) ** d * Zd / (d + 1)
    print(f"   d={d}: Z_d by (6.1) = {mp.nstr(Zd, 15)}; closed form = {mp.nstr(Zd_closed(d), 15)};"
          f" (d-1)^d Z_d IDV_d/(d+1) = {mp.nstr(mp.mpf(d - 1) ** d * Zd_closed(d) * IDV(d) / (d + 1), 15)}")


def D_weighted_c0(d, N):
    X = rng.normal(size=(N, d + 1, d))
    X /= np.linalg.norm(X, axis=-1, keepdims=True)
    D = np.abs(np.linalg.det(np.concatenate([np.ones((N, d + 1, 1)), X], -1)))
    nc = np.linalg.solve(X[:, 1:, :], np.ones((N, d, 1)))[..., 0]       # n / c
    c0 = 1 / np.linalg.norm(nc, axis=1)
    n0 = nc * c0[:, None]
    flip = np.einsum("ij,ij->i", n0, X[:, 0]) > c0                       # outward: away from u_0
    c0[flip] *= -1
    return D, c0


for d, N in [(3, 1_000_000), (4, 400_000)]:
    D, c0 = D_weighted_c0(d, N)
    wgt = D / D.sum()
    if d == 3:
        q = (1 - c0) / 2
        moms = [np.sum(wgt * q ** k) for k in (1, 2, 3)]
        exact = [sp.Rational(3, 8), sp.Rational(1, 6), sp.Rational(1, 12)]
        print(f"   d=3 Monte Carlo ({N} tuples): E D = {D.mean():.5f} (8 pi/35 = {8 * np.pi / 35:.5f});"
              f" E q^k, k=1,2,3: {', '.join(f'{x:.5f}' for x in moms)}; Beta(3,5): {', '.join(str(e) for e in exact)}")
        hq, eb = np.histogram(q, bins=np.linspace(0, 1, 11), weights=wgt)
        from scipy.stats import beta as beta_dist
        print("      10 bins, max |MC - Beta(3,5)| =", f"{np.max(np.abs(hq - np.diff(beta_dist(3, 5).cdf(eb)))):.1e}")
    else:
        wa = lambda th: np.sin(th) ** (d - 2)
        na = integrate.quad(wa, 0, np.pi)[0]
        gfun = lambda alpha: integrate.quad(lambda th: (np.cos(alpha) - np.cos(th)) * wa(th), alpha, np.pi)[0] / na
        dens = lambda alpha: np.sin(alpha) ** ((d - 2) * (d + 1) + 1) * gfun(alpha)
        Zc = integrate.quad(dens, 0, np.pi)[0]
        ex = [integrate.quad(lambda al_: np.cos(al_) ** k * dens(al_), 0, np.pi)[0] / Zc for k in (1, 2)]
        moms = [np.sum(wgt * c0 ** k) for k in (1, 2)]
        print(f"   d=4 Monte Carlo ({N} tuples): E c_0 = {moms[0]:.4f}, E c_0^2 = {moms[1]:.4f};"
              f" density of Proposition 6.2: {ex[0]:.4f}, {ex[1]:.4f}")

# ---------------------------------------------------------------------------------------------- 6
head("6. The plane")


def A_closed(t, alpha):
    gg = 0.5 * (np.exp(-t) * (1 + np.cos(alpha)) + np.exp(t) * (1 - np.cos(alpha)))   # cosh t - cos(alpha) sinh t
    return (2 / np.pi) * gg * np.arctan(np.exp(t) * np.tan(alpha / 2)) - alpha / np.pi


def A_quad(t, alpha):
    c = np.cos(alpha)
    f = lambda p: (np.cosh(t) - c * np.sinh(t)) / (np.cosh(t) - np.cos(p) * np.sinh(t)) - 1
    return integrate.quad(f, -alpha, alpha, limit=200)[0] / (2 * np.pi)


err = max(abs(A_closed(t, alpha) - A_quad(t, alpha)) / max(1, abs(A_quad(t, alpha)))
          for t in [0.1, 0.5, 1.0, 2.0, 3.0] for alpha in [0.2, 1.0, 1.5, 2.0, 2.8, 3.1])
print(f"   A(t, alpha): closed form vs quadrature of the cap integral, max relative error {err:.1e}")
w_ = sp.symbols("w", real=True)
tt = sp.symbols("t", positive=True)
expr = 2 / (sp.exp(-tt) + sp.exp(tt) * w_ ** 2)
print("   d/dw [2 arctan(e^t w)] - 2/(e^-t + e^t w^2) =", sp.simplify(sp.diff(2 * sp.atan(sp.exp(tt) * w_), w_) - expr))
fh = lambda alpha: 4 / (3 * np.pi) * np.sin(alpha) * ((np.pi - alpha) * np.cos(alpha) + np.sin(alpha))
print("   half-gap density integrates to", integrate.quad(fh, 0, np.pi)[0])
print("   f(a) - f(pi-a) - (4/3) sin a cos a =",
      sp.simplify(sp.Rational(4, 3) / sp.pi * (f_half - f_half.subs(al, sp.pi - al)) - sp.Rational(4, 3) * sp.sin(al) * sp.cos(al)))
surv_mean = lambda alpha: integrate.quad(lambda t: (1 + A_closed(t, alpha)) ** -3, 0, 60, limit=400)[0]
EL2 = integrate.quad(lambda alpha: fh(alpha) * surv_mean(alpha), 0, np.pi, limit=200)[0]
print(f"   E L by direct quadrature of P(L > t) = int f(a) (1 + A(t,a))^-3 da: {EL2:.13f}  (4/3 = {4 / 3:.13f})")
Iint = mp.quad(lambda x: mp.sin(x) * mp.cos(x) * mp.log(mp.cot(x / 2)), [0, mp.pi / 2, mp.pi])
EL2r = 2 * mp.quad(lambda x: 4 / (3 * mp.pi) * mp.sin(x) * ((mp.pi - x) * mp.cos(x) + mp.sin(x)) * mp.log(mp.cot(x / 2)),
                   [0, mp.pi / 2, mp.pi])
print(f"   int_0^pi sin a cos a log cot(a/2) da = {mp.nstr(Iint, 20)};  2 int f g = {mp.nstr(EL2r, 20)}")

# ---------------------------------------------------------------------------------------------- 7
head("7. Three dimensions")
z, a_, c_ = sp.symbols("z a c", real=True)
single = sp.Rational(1, 2) * sp.integrate(((1 - c_ * z) / (1 - a_ * z)) ** 2 - 1, (a_, c_, 1))
print("   (1/2) int_c^1 {[(1-cz)/(1-az)]^2 - 1} da - z(1-c)^2/(2(1-z)) =",
      sp.simplify(single - z * (1 - c_) ** 2 / (2 * (1 - z))))
print("   with z = tanh t, q = (1-c)/2:  z(1-c)^2/(2(1-z)) - q^2(e^{2t}-1) =",
      sp.simplify((z * (1 - c_) ** 2 / (2 * (1 - z))).subs({z: sp.tanh(tt), c_: 1 - 2 * qs}).rewrite(sp.exp)
                  - qs ** 2 * (sp.exp(2 * tt) - 1)))
L_, y_ = sp.symbols("L y", positive=True)
c_root = 1 - 2 * qs
zL = sp.tanh(L_)
c_far = (zL - c_root) / (1 - c_root * zL)
v_far = sp.simplify(((1 - c_far) / 2).rewrite(sp.exp))
print("   v = (1-c')/2 with c' = (z-c)/(1-cz):  v - (1-q)/(1+q(e^{2L}-1)) =",
      sp.simplify(v_far - (1 - qs) / (1 + qs * (sp.exp(2 * L_) - 1))))
v_rel = (1 - qs) / (1 + qs * (sp.exp(2 * L_) - 1))
print("   ((1-q)/q) * ((1-v)/v) - e^{2L} =", sp.simplify((1 - qs) / qs * (1 - v_rel) / v_rel - sp.exp(2 * L_)),
      " (so 2L = log((1-q)/q) + log((1-v)/v))")
# P(v <= y | q) = P(e^{2L} - 1 >= (1-q-y)/(q y) | q) = [1 + q^2 (1-q-y)/(q y)]^-4
cond = (1 + qs ** 2 * (1 - qs - y_) / (qs * y_)) ** -4
print("   P(v <= y | q) - [y/((1-q)(q+y))]^4 =", sp.simplify(cond - (y_ / ((1 - qs) * (qs + y_))) ** 4))
joint = sp.simplify(sp.diff((y_ / ((1 - qs) * (qs + y_))) ** 4, y_) * 105 * qs ** 2 * (1 - qs) ** 4)
print("   joint density of (q, v):", sp.factor(joint))
tot = sp.integrate(sp.integrate(joint, (y_, 0, 1 - qs)), (qs, 0, 1))
print("   total mass:", sp.simplify(tot))
S_, W_ = sp.symbols("S W", positive=True)
print("   in (S, W) = (q+v, q/(q+v)) the density is",
      sp.factor(sp.simplify(joint.subs({qs: S_ * W_, y_: S_ * (1 - W_)}) * S_)), "= 3S^2 * 140 W^3 (1-W)^3")
ELlog = sp.integrate(105 * qs ** 2 * (1 - qs) ** 4 * (sp.log(1 - qs) - sp.log(qs)), (qs, 0, 1))
print("   E log((1-q)/q) under Beta(3,5) =", sp.simplify(ELlog), "; psi(5) - psi(3) =", sp.simplify(sp.digamma(5) - sp.digamma(3)))
ms = lambda q: integrate.quad(lambda t: (1 + q * q * np.expm1(2 * t)) ** -4, 0, 60, limit=200)[0]
EL3 = integrate.quad(lambda q: 105 * q ** 2 * (1 - q) ** 4 * ms(q), 0, 1, limit=200)[0]
print(f"   E L by quadrature of P(L > t) = E[1 + q^2(e^(2t)-1)]^-4: {EL3:.13f} (7/12 = {7 / 12:.13f})")

# ---------------------------------------------------------------------------------------------- 8
head("8. Mean typical edge length E L = E log((1+c_0)/(1-c_0)) in every dimension")


def EL_general(d):
    wa = lambda th: mp.sin(th) ** (d - 2)
    gfun = lambda alpha: mp.quad(lambda th: (mp.cos(alpha) - mp.cos(th)) * wa(th), [alpha, mp.pi])
    dens = lambda alpha: mp.sin(alpha) ** ((d - 2) * (d + 1) + 1) * gfun(alpha)
    Zc = mp.quad(dens, [0, mp.pi])
    return mp.quad(lambda alpha: dens(alpha) * 2 * mp.log(mp.cot(alpha / 2)), [0, mp.pi]) / Zc


# closed forms of D'Achille--Thale, Corollary 2.4 (d = 5 with J_{5,1} = 5/2 from DCELU)
known = {2: mp.mpf(4) / 3, 3: mp.mpf(7) / 12, 4: mp.mpf(524288) / 1486485, 5: mp.mpf(161) / 660}
for d in range(2, 6):
    v = EL_general(d)
    if d in known:
        msg = f"; D'Achille-Thale Cor. 2.4: {mp.nstr(known[d], 30)}; difference {mp.nstr(abs(v - known[d]), 3)}"
    else:
        msg = f"; mp.identify suggests {mp.identify(v)} (numerical only)"
    print(f"   d={d}: {mp.nstr(v, 30)}{msg}")

# ---------------------------------------------------------------------------------------------- 9
head("9. Regular simplex: the caps {n_i.v > c_i} and {n_j.v > c_j} overlap for d >= 3")
for d in range(2, 7):
    print(f"   d={d}: c = 1/d = {1 / d:.4f}; n_i.w for w = normalised n_i + n_j: {np.sqrt((d - 1) / (2 * d)):.4f}")
U = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
nrm_ = -U
cc = np.full(4, 1 / 3)
th_ = np.arccos(1 - 2 * (np.arange(200000) + 0.5) / 200000)
phi_ = np.pi * (1 + 5 ** 0.5) * np.arange(200000)
V = np.stack([np.sin(th_) * np.cos(phi_), np.sin(th_) * np.sin(phi_), np.cos(th_)], 1)


def Hq(tv):
    zv = np.tanh(tv)
    ratio = ((1 - cc * zv)[None, :] / (1 - (V @ nrm_.T) * zv[None, :])) ** 2
    return np.maximum(1, ratio.max(1)).mean()


tv = np.array([0.5, 0.5, 0, 0])
h12 = Hq(tv) - 1
h1 = Hq(np.array([0.5, 0, 0, 0])) - 1
print(f"   tetrahedron, t=(1/2,1/2,0,0): H-1 = {h12:.5f} < 2 x single cap {2 * h1:.5f};"
      f" P = {(1 + h12) ** -4:.5f} > product of marginals {(1 + h1) ** -8:.5f}")

# ---------------------------------------------------------------------------------------------- 10
head("10. Fibonacci quadrature (20000 nodes, as in sim.py) for one edge in d = 3")
NV = 20000
i = np.arange(NV) + 0.5
zz = 1 - 2 * i / NV
th = np.pi * (1 + 5 ** 0.5) * i
VS = np.stack([np.sqrt(1 - zz * zz) * np.cos(th), np.sqrt(1 - zz * zz) * np.sin(th), zz], 1)
worst = 0
for _ in range(20):
    nn = rng.normal(size=3)
    nn /= np.linalg.norm(nn)
    c0 = rng.uniform(-0.9, 0.9)
    t = rng.uniform(0.1, 1.0)
    zt = np.tanh(t)
    Hn = np.maximum(1, ((1 - c0 * zt) / (1 - zt * VS @ nn)) ** 2).mean()
    He = 1 + ((1 - c0) / 2) ** 2 * np.expm1(2 * t)
    worst = max(worst, abs(Hn ** -4 - He ** -4))
print(f"   max |H_quad^-4 - H_exact^-4| over 20 random (n, c, t): {worst:.1e}")
print(f"\ntotal time {time.time() - T0:.0f} s")
