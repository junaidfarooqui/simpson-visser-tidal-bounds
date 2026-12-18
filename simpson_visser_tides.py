"""Simpson-Visser curvature and tidal eigenvalues for radial geodesics of general energy E (symbolic), plus a
whole-path numerical maximisation of the survivable throat for Sgr A*. See general_energy_bounds.py for Proposition 1."""
# %%
import sympy as sp, numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.constants import c as C

t, r, th, ph = sp.symbols("t r theta phi", real=True)
m, a, E = sp.symbols("m a E", positive=True)
X = [t, r, th, ph]
Rr = sp.sqrt(r**2 + a**2)
f = 1 - 2*m/Rr
g = sp.diag(-f, 1/f, Rr**2, Rr**2*sp.sin(th)**2)
gi = g.inv()
N = 4
Gam = [[[sp.simplify(sum(gi[i, l]*(sp.diff(g[l, j], X[k]) + sp.diff(g[l, k], X[j]) - sp.diff(g[j, k], X[l]))
         for l in range(N))/2) for k in range(N)] for j in range(N)] for i in range(N)]
def Riem(i, j, k, l):   # R^i_{jkl}
    v = sp.diff(Gam[i][j][l], X[k]) - sp.diff(Gam[i][j][k], X[l])
    v += sum(Gam[i][k][s]*Gam[s][j][l] - Gam[i][l][s]*Gam[s][j][k] for s in range(N))
    return v
Rdn = [[[[sp.simplify(sum(g[i, s]*Riem(s, j, k, l) for s in range(N))) for l in range(N)] for k in range(N)]
        for j in range(N)] for i in range(N)]

rdot = -sp.sqrt(E**2 - f)
u = [E/f, rdot, 0, 0]
n = [rdot/f, E, 0, 0]
eth = [0, 0, 1/Rr, 0]
def tidal(e):
    s = sum(Rdn[i][j][k][l]*e[i]*u[j]*e[k]*u[l] for i in range(N) for j in range(N) for k in range(N) for l in range(N)
            if e[i] != 0 and u[j] != 0 and e[k] != 0 and u[l] != 0)
    return sp.simplify(-s)

T_rad = sp.simplify(tidal(n))
T_ang = sp.simplify(tidal(eth).subs(th, sp.pi/2))
T_ang1 = sp.simplify(T_ang.subs(E, 1))
extra = sp.simplify(T_ang - T_ang1)
print("radial tide, general E:", sp.factor(T_rad))
print("angular tide, general E = E=1 part +", sp.factor(extra))
assert sp.simplify(T_rad - T_rad.subs(E, 1)) == 0, "radial tide should not depend on E"
assert sp.simplify(T_ang1 + m*(r**2 - 2*a**2)/Rr**5) == 0
print("at throat: angular =", sp.factor(sp.simplify(T_ang.subs(r, 0))))

# Survivable throat vs E for Sgr A*
MSUN = 1.32712440018e20/C**2
K_S = 10*9.81/(2.0*C**2)
Tr_n = sp.lambdify((r, m, a, E), T_rad, "numpy")
Ta_n = sp.lambdify((r, m, a, E), T_ang, "numpy")
def a_s_E(M, Ev):
    mg = MSUN*M
    def peak(av):
        rr = np.concatenate([-np.logspace(np.log10(60*mg), np.log10(1e-6*av), 4000), [0.0],
                             np.logspace(np.log10(1e-6*av), np.log10(60*mg), 4000)])
        if Ev < 1:   # bound orbit: start at its turning point f = E² (outside the horizon)
            Rt = 2*mg/(1 - Ev**2); rt = np.sqrt(max(Rt**2 - av**2, 0))
            rr = rr[np.abs(rr) <= rt*(1 - 1e-12)]
        with np.errstate(invalid="ignore"):
            v = np.maximum(np.abs(Tr_n(rr, mg, av, Ev)), np.abs(Ta_n(rr, mg, av, Ev)))
        return np.nanmax(v)
    return brentq(lambda av: peak(av) - K_S, 1e-3*mg, 1.999*mg, xtol=1e-6*mg)
M = 4.3e6
a1 = (2*MSUN*M/K_S)**(1/3)
print(f"\nSgr A*: analytic a_s(E=1) = {a1:.4g} m")
for Ev in (0.5, 0.9, 1.0, 2.0, 5.0, 10.0):
    print(f"  E = {Ev:5}: numeric a_s = {a_s_E(M, Ev):.4g} m   (ratio to E=1: {a_s_E(M, Ev)/a1:.4f})")

