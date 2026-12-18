"""Referee v0.3 point 3: convergence of the AOS transition-surface curvature for the large-m parameters (4.6).
Fits 708 - K/Q^2 = m^{-4/3} (c0 + c1 L + c2 L^2), L = ln m, and the analogous fit for the exact central roots (m^{-2/3})."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import aos_convergence as A
mp = A.mp

def KT(m):
    db, Ldc = A.deltas_large_m(m)
    cv = A.curvature(A.T_trans(m, Ldc), m, db, Ldc)
    return cv["K"]/A.UNIT**2, cv["A"]/A.UNIT, cv["B"]/A.UNIT

ms = [mp.mpf(10)**k for k in range(3, 41)]
rows = []
for m in ms:
    K, a, b = KT(m)
    rows.append((m, (708 - K)*m**(mp.mpf(4)/3), mp.log(m)))
print(" m       (708-K) m^(4/3)    /ln m       /ln^2 m")
for m, s, L in rows[::4]:
    print(f"1e{int(mp.log10(m)):<3}  {mp.nstr(s, 8):>14}  {mp.nstr(s/L, 6):>10}  {mp.nstr(s/L**2, 6):>10}")
# least-squares fit on m >= 1e10
fit = [(s, L) for m, s, L in rows if m >= mp.mpf(10)**10]
M = mp.matrix([[1, L, L**2] for s, L in fit]); y = mp.matrix([s for s, L in fit])
c = mp.lu_solve(M.T*M, M.T*y)
res = max(abs(s - (c[0] + c[1]*L + c[2]*L**2))/abs(s) for s, L in fit)
print("fit c0, c1, c2 =", [mp.nstr(v, 8) for v in c], " max rel. residual", mp.nstr(res, 3))

# exact central roots: scaled deviation (8 - K_Ttheta) m^{2/3}
print("\nexact central roots:  m   (8-K_Tth) m^(2/3) [L, R]")
for k in (4, 8, 12, 16, 20, 30, 40):
    m = mp.mpf(10)**k
    out = []
    for db in A.exact_roots(m):
        Ldc = A.Ldc_from_45(m, db)
        cv = A.curvature(A.T_trans(m, Ldc), m, db, Ldc)
        out.append(mp.nstr((8 - cv["B"]/A.UNIT)*m**(mp.mpf(2)/3), 8))
    print(f"1e{k:<3}", out)
