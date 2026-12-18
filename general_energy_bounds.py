"""General-E tidal bound for radial geodesics through the Simpson-Visser throat (referee v0.2, point 2).

Claim (Proposition 1). Write R = sqrt(r^2+a^2) = a*y (y >= 1) and beta = (1-E^2) a/m. For every radial geodesic
that crosses the throat (beta < 2; beta = 2 only in the wormhole branch, where the geodesic sits at the throat), the supremum along the path of max(|K_rad|, |K_ang|) is attained at the throat:
    T(E,a,m) = (m/a^3) * Phi(beta),   Phi(beta) = max(1, |2 - beta|)
           = max( m/a^3 , |2m/a^3 + (E^2-1)/a^2| ).
Dimensionless profiles: a^3 K_rad/m = h(y) = (2y^2-3)/y^5,  a^3 K_ang/m = g(y) = (3-y^2)/y^5 - beta/y^4.
Accessible range: y in [1, 2/beta] for beta > 0 (turning point f = E^2), y in [1, inf) for beta <= 0.
"""
import numpy as np, sympy as sp
from scipy.optimize import brentq
from scipy.constants import c as C

# ---------------------------------------------------------------- 1. symbolic checks of the dimensionless profiles
y, b = sp.symbols("y beta", real=True)
h = (2*y**2 - 3)/y**5
g = (3 - y**2)/y**5 - b/y**4
r, m, a, E = sp.symbols("r m a E", positive=True)
R = sp.sqrt(r**2 + a**2)
Krad = m*(2*r**2 - a**2)/R**5
Kang = -m*(r**2 - 2*a**2)/R**5 + a**2*(E**2 - 1)/R**4
sub = {y: R/a, b: (1 - E**2)*a/m}
assert sp.simplify(Krad - m/a**3*h.subs(sub)) == 0
assert sp.simplify(Kang - m/a**3*g.subs(sub)) == 0
# |h| <= 1 on y >= 1: h(1) = -1, single critical point y^2 = 5/2 (positive maximum 0.2024)
yc = sp.solve(sp.diff(h, y), y)
print("h critical points:", yc, " h there:", [float(h.subs(y, v)) for v in yc if v.is_positive])
# lower bound on g for 0 < beta <= 2 on 1 <= y <= 2/beta:  g >= (3 - y^2 - 2y)/y^5 = -(y+3)(y-1)/y^5
lowb = -(y + 3)*(y - 1)/y**5
crit = [v for v in sp.solve(sp.diff(lowb, y), y) if v.is_real and v > 1]
print("min of -(y+3)(y-1)/y^5 on y>1:", [float(lowb.subs(y, v)) for v in crit])

# ---------------------------------------------------------------- 2. brute-force verification of Phi(beta)
hn = sp.lambdify(y, h, "numpy"); gn = sp.lambdify((y, b), g, "numpy")
worst = 0.0
for beta in np.concatenate([-np.logspace(3, -4, 300), [0.0], np.linspace(1e-4, 2, 400)]):
    ymax = 2/beta if beta > 0 else 1e4
    yy = np.concatenate([np.linspace(1, min(ymax, 10), 20000), np.logspace(1, np.log10(max(ymax, 10.001)), 2000)])
    yy = yy[yy <= ymax]
    num = max(np.abs(hn(yy)).max(), np.abs(gn(yy, beta)).max())
    worst = max(worst, abs(num - max(1, abs(2 - beta)))/max(1, abs(2 - beta)))
print(f"max relative deviation of brute-force sup from Phi(beta): {worst:.2e}")
assert worst < 1e-9

# ---------------------------------------------------------------- 3. a_s(E, M) and M_c(E)
MSUN = 1.32712440018e20/C**2
K_S = 10*9.81/(2.0*C**2)
def T_throat(av, mg, Ev):
    return max(mg/av**3, abs(2*mg/av**3 + (Ev**2 - 1)/av**2))
def a_s(M, Ev):
    """Minimum throat for a traversing radial geodesic; T is strictly decreasing in a."""
    mg = MSUN*M
    lo, hi = 1e-12*mg, 1e6*mg
    if Ev < 1:   # throat must be reachable: (1-E^2) a <= 2m
        hi = min(hi, 2*mg/(1 - Ev**2))
        if T_throat(hi, mg, Ev) > K_S:
            return np.nan
    return brentq(lambda av: T_throat(av, mg, Ev) - K_S, lo, hi, xtol=1e-12*mg, rtol=1e-13)
def M_c(Ev):   # a_s = 2m:  Phi(2(1-E^2)) = max(1, 2E^2)
    return np.sqrt(max(1, 2*Ev**2)/(8*K_S))/MSUN

M_SGR = 4.3e6
a1 = (2*MSUN*M_SGR/K_S)**(1/3)
print(f"\nSgr A*: a_s(E=1) = {a1:.4g} m (analytic); M_c(E=1) = {M_c(1):.4g} Msun")
prev = {0.5: 0.994, 2.0: 1.02, 5.0: 1.18, 10.0: 1.68}   # v0.2 numerical whole-path values (rounded)
for Ev in (0.3, 0.5, 0.9, 1.0, 2.0, 5.0, 10.0):
    v = a_s(M_SGR, Ev)
    print(f"  E = {Ev:4}: a_s = {v:.4g} m, ratio {v/a1:.4f}" + (f"  (v0.2: {prev[Ev]})" if Ev in prev else "")
          + f";  M_c(E) = {M_c(Ev):.4g} Msun")
# radial eigenvalue dominates only if (1-E^2) a_s > m: check at M_c(E) for slow infall
for Ev in (0.0, 0.3, 0.5):
    Mc = M_c(Ev); mg = MSUN*Mc; av = a_s(Mc*1.0001, Ev)
    print(f"  E = {Ev}: at M_c(E) = {Mc:.4g}, beta = {(1-Ev**2)*av/mg:.3f}  (radial dominates iff beta > 1)")
# ultra-relativistic limit: a_s -> E/sqrt(K_S), independent of M
for Ev in (100, 1000):
    print(f"  E = {Ev}: a_s(Sgr A*)/(E/sqrt(K_s)) = {a_s(M_SGR, Ev)/(Ev/np.sqrt(K_S)):.4f}")
