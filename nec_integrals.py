"""Volume integral quantifier of NEC violation over one static exterior: coordinate vs proper volume measure."""
import sympy as sp, numpy as np
from scipy.integrate import quad
r, m, a = sp.symbols("r m a", positive=True)
f = 1 - 2*m/sp.sqrt(r**2 + a**2)
rho_pr = -a**2*f/(4*sp.pi*(r**2 + a**2)**2)      # ρ + p_r (G = c = 1)
nec = sp.lambdify((r, m, a), rho_pr, "numpy")
def viq(x, proper):
    rh = np.sqrt(4 - x**2)
    w = (lambda y: 1/np.sqrt(1 - 2/np.sqrt(y**2 + x**2))) if proper else (lambda y: 1.0)
    v, _ = quad(lambda y: nec(y, 1.0, x)*4*np.pi*(y**2 + x**2)*w(y), rh, np.inf, limit=500)
    return v
for x in (0.01, 0.045, 0.1, 0.5):
    ic, ip = viq(x, False), viq(x, True)
    print(f"a/m = {x:6}: |I_coord| = {abs(ic):.4e} (a²/4m = {x**2/4:.4e}, ratio {abs(ic)/(x**2/4):.4f});"
          f"  |I_proper| = {abs(ip):.4e} (ratio to a²/4m: {abs(ip)/(x**2/4):.3f})")


# checks: leading coefficients a^2/(4m) (coordinate) and a^2/(3m) (proper); proper/coordinate -> 4/3
for x in (0.01, 0.045):
    assert abs(abs(viq(x, False))/(x**2/4) - 1) < 0.02
for x in (0.01, 0.045, 0.1, 0.5):
    assert abs(viq(x, True)/viq(x, False)/(4/3) - 1) < 0.01
print("NEC checks passed")
