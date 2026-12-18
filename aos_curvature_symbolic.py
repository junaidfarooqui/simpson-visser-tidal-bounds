"""Self-review: independent check of the AOS curvature at the transition surface.
Method 2: build Riemann directly from the metric ds^2 = -N(T)^2 dT^2 + A(T) dx^2 + B(T) dOmega^2 with generic
functions, then substitute the paper's solutions. No d/dtau shortcut formulas are used."""
import sympy as sp, mpmath as mp
mp.mp.dps = 80
T, x, th, ph = sp.symbols("T x theta phi", real=True)
Nf, Af, Bf = [sp.Function(n)(T) for n in "NAB"]
X = [T, x, th, ph]; g = sp.diag(-Nf**2, Af, Bf, Bf*sp.sin(th)**2); gi = g.inv(); n4 = 4
Gm = [[[sp.simplify(sum(gi[i, l]*(sp.diff(g[l, j], X[k]) + sp.diff(g[l, k], X[j]) - sp.diff(g[j, k], X[l])) for l in range(n4))/2)
        for k in range(n4)] for j in range(n4)] for i in range(n4)]
def Rie(i, j, k, l):
    return sp.simplify(sp.diff(Gm[i][j][l], X[k]) - sp.diff(Gm[i][j][k], X[l]) + sum(Gm[i][k][s]*Gm[s][j][l] - Gm[i][l][s]*Gm[s][j][k] for s in range(n4)))
Rup = {(i, j, k, l): Rie(i, j, k, l) for i in range(n4) for j in range(n4) for k in range(n4) for l in range(n4)}
Ric = sp.Matrix(n4, n4, lambda j, l: sum(Rup[(i, j, i, l)] for i in range(n4)))
Rs = sp.simplify(sum(gi[j, j]*Ric[j, j] for j in range(n4)))
K = 0
for (i, j, k, l), v in Rup.items():
    if v != 0:
        K += (g[i, i]*v)**2 * gi[i, i]*gi[j, j]*gi[k, k]*gi[l, l]   # R_ijkl R^ijkl for diagonal metric
K = sp.simplify(K)

# paper's solutions (same as notebooks/week9), with delta_b and delta_c kept as free symbols for the classical test
Tm = T; m, gam, Dl, db, dc = sp.symbols("m gamma Delta delta_b delta_c", positive=True)
bo = sp.sqrt(1 + gam**2*db**2)
c_ = 2*sp.atan(gam*dc/(8*m)*sp.exp(-2*Tm))/dc
pc = 4*m**2*(sp.exp(2*Tm) + gam**2*dc**2/(64*m**2)*sp.exp(-2*Tm))
b_ = sp.acos(bo*sp.tanh((bo*Tm + 2*sp.atanh(1/bo))/2))/db
pb = -2*sp.sin(dc*c_)/dc*sp.sin(db*b_)/db*pc/(sp.sin(db*b_)**2/db**2 + gam**2)
N = gam*sp.sqrt(pc)*db/sp.sin(db*b_)
sub = {Nf: N, Af: pb**2/pc, Bf: pc}
def concrete(expr):
    e = expr
    for order in (2, 1):
        for F, val in sub.items():
            e = e.subs(sp.Derivative(F, (T, order)), sp.diff(val, T, order))
    for F, val in sub.items():
        e = e.subs(F, val)
    return e
fR = sp.lambdify((T, m, gam, db, dc), concrete(Rs), "mpmath")
fK = sp.lambdify((T, m, gam, db, dc), concrete(K), "mpmath")
fpc = sp.lambdify((T, m, gam, db, dc), pc, "mpmath")

G0 = mp.mpf("0.2375"); D0 = 4*mp.sqrt(3)*mp.pi*G0
# Test A: classical limit (tiny deltas) must give Schwarzschild interior: R = 0, K = 48 m^2 / r^6 with r^2 = p_c
M = mp.mpf(10); Tv = mp.mpf("-0.3"); tiny = mp.mpf("1e-25")
r2 = fpc(Tv, M, G0, tiny, tiny)
print("A. classical limit: R =", mp.nstr(fR(Tv, M, G0, tiny, tiny), 5), "  K/(48 m^2/r^6) =", mp.nstr(fK(Tv, M, G0, tiny, tiny)/(48*M**2/r2**3), 12))

# Test B: large-m prescription (4.6) at the transition surface (3.4)
M = mp.mpf(10)**20
dbv = (mp.sqrt(D0)/(mp.sqrt(2*mp.pi)*G0**2*M))**(mp.mpf(1)/3)
dcv = mp.mpf(0.5)*(G0*D0**2/(4*mp.pi**2*M))**(mp.mpf(1)/3)
Tt = mp.log(G0*dcv/(8*M))/2
unit = mp.pi/(G0**2*D0)
print("B. transition surface: R =", mp.nstr(fR(Tt, M, G0, dbv, dcv)/unit, 10), "x pi/(gamma^2 Delta)   (paper 16, our week-9 code 18)")
print("   K =", mp.nstr(fK(Tt, M, G0, dbv, dcv)/unit**2, 10), "x pi^2/(gamma^4 Delta^2)  (paper 768, our week-9 code 708)")
# Diagnostic: scan nearby T to see whether the curvature maximum sits exactly at T_T
for s in ["0.98", "0.99", "1.0", "1.01", "1.02"]:
    print("   T/T_T =", s, " K =", mp.nstr(fK(Tt*mp.mpf(s), M, G0, dbv, dcv)/unit**2, 8))

# Test C: do the transition-surface values depend on the delta_c normalisation, or only on delta_b?
print("C. sensitivity (R in units of pi/(gamma^2 Delta), K in units of pi^2/(gamma^4 Delta^2)):")
for lab, fb, fc in [("as printed", 1, 1), ("delta_c x2", 1, 2), ("delta_c x1/2", 1, mp.mpf(0.5)), ("delta_b x2^(1/3)", mp.mpf(2)**(mp.mpf(1)/3), 1)]:
    b2, c2 = dbv*fb, dcv*fc
    T2 = mp.log(G0*c2/(8*M))/2
    print(f"   {lab:<18} R = {mp.nstr(fR(T2, M, G0, b2, c2)/unit, 8):>10}   K = {mp.nstr(fK(T2, M, G0, b2, c2)/unit**2, 8)}")
