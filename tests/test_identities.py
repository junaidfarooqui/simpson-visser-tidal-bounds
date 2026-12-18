"""Automated checks (general-E numerical maximisation is in general_energy_bounds.py and simpson_visser_tides.py): Schwarzschild limits, curvature identities, Proposition 1, and that every script's internal asserts pass."""
import subprocess, sys
from pathlib import Path
import numpy as np, sympy as sp

HERE = Path(__file__).resolve().parent.parent


def invariants(A, B, C, D):
    """Kantowski-Sachs invariants from orthonormal sectional curvatures K_Tx=A, K_Ttheta=B, K_xtheta=C, K_thetaphi=D."""
    R = 2*(A + 2*B + 2*C + D)
    Ric2 = (A + 2*B)**2 + (A + 2*C)**2 + 2*(B + C + D)**2
    K = 4*(A**2 + 2*B**2 + 2*C**2 + D**2)
    Weyl2 = K - 2*Ric2 + sp.Rational(1, 3)*R**2
    return R, Ric2, Weyl2, K


def test_aos_limit_invariants():
    assert invariants(-7, 8, 0, 0) == (18, 258, 300, 708)


def test_aos_published_values_from_frozen_pb():
    assert invariants(-8, 8, 0, 0) == (16, 256, sp.Rational(1024, 3), 768)


def test_sv_tides_schwarzschild_limit():
    r, m, a, E = sp.symbols("r m a E", positive=True)
    R = sp.sqrt(r**2 + a**2)
    Krad = m*(2*r**2 - a**2)/R**5
    Kang = -m*(r**2 - 2*a**2)/R**5 + a**2*(E**2 - 1)/R**4
    assert sp.simplify(Krad.subs(a, 0) - 2*m/r**3) == 0
    assert sp.simplify(Kang.subs(a, 0) + m/r**3) == 0
    # Schwarzschild Kretschmann calibration: X = sqrt(48 m^2/r^6 / 12) = 2m/r^3
    assert sp.simplify(sp.sqrt(48*m**2/r**6/12) - 2*m/r**3) == 0


def test_proposition1_bruteforce():
    for beta in np.concatenate([-np.logspace(2, -3, 60), np.linspace(1e-3, 2, 80)]):
        ymax = 2/beta if beta > 0 else 1e3
        y = np.concatenate([np.linspace(1, min(ymax, 10), 20001), np.logspace(1, 3, 500)])
        y = y[y <= ymax]
        h = (2*y**2 - 3)/y**5
        g = (3 - y**2)/y**5 - beta/y**4
        assert np.isclose(max(abs(h).max(), abs(g).max()), max(1, abs(2 - beta)), rtol=1e-12)


def _run(name):
    p = subprocess.run([sys.executable, str(HERE/name)], cwd=HERE, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]


def test_general_energy_bounds(): _run("general_energy_bounds.py")
def test_simpson_visser_tides(): _run("simpson_visser_tides.py")
def test_nec_integrals(): _run("nec_integrals.py")
def test_exterior_observables(): _run("exterior_observables.py")
def test_aos_convergence(): _run("aos_convergence.py")
def test_aos_curvature_symbolic(): _run("aos_curvature_symbolic.py")
def test_aos_log_convergence(): _run("aos_log_convergence.py")


def test_proposition1_boundary_beta2():
    """beta = 2 (wormhole branch, e.g. E = 0.5, a = 8m/3): E^2 - f < 0 for every r != 0, so no crossing geodesic."""
    E, a, m = 0.5, 8/3, 1.0
    r = np.concatenate([-np.logspace(-6, 3, 2000), np.logspace(-6, 3, 2000)])
    f = 1 - 2*m/np.sqrt(r**2 + a**2)
    assert np.all(E**2 - f < 0) and abs(E**2 - (1 - 2*m/a)) < 1e-15
