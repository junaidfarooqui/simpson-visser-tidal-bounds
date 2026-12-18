# %% [markdown]
# # Weeks 10–12: Can the Survivable Passage Be Seen From Outside?
#
# **Model:** the Simpson–Visser black bounce, with the *smallest survivable* throat a_s(M) from Week 8.
# **Question (roadmap, Weeks 10–12):** does that geometry differ from Schwarzschild *outside the horizon* by an amount
# that current observations could detect?
#
# **Key step:** rewrite SV in the areal radius R = √(r² + a²), r > 0:
#
#   ds² = −A dt² + dR² / (A h) + R² dΩ²,   A = 1 − 2m/R,   h = 1 − a²/R²
#
# So g_tt is **exactly** Schwarzschild. Only g_RR changes, by the factor 1/h. Everything that depends on g_tt and R alone
# (photon sphere R = 3m, shadow b_c = 3√3 m, circular orbits, ISCO, orbital frequencies, redshift) is **identical**.
# The differences come only from h, and they scale as (a/R)².

# %%
import sympy as sp
import mpmath as mp
from scipy.constants import c as C_SI

mp.mp.dps = 30
M_SUN_GEO = 1.32712440018e20 / C_SI**2          # GM☉/c², metres
L_BODY, G_EARTH, LIMIT_G = 2.0, 9.81, 10.0
K_S = LIMIT_G*G_EARTH/(L_BODY*C_SI**2)          # survivable tidal curvature, m⁻²

def a_surv(M_sun):
    """Smallest survivable throat: throat tide 2m/a³ ≤ K_s  ->  a = (2m/K_s)^(1/3). Matches Week 8 a_min."""
    return (2*M_SUN_GEO*M_sun/K_S)**(1/3)

# %% [markdown]
# ## 1. Coordinate change check (symbolic)

# %%
r, Rs, m, a = sp.symbols("r R m a", positive=True)
A = 1 - 2*m/Rs
h = 1 - a**2/Rs**2
# dr = (R/r) dR with r = √(R²−a²):  g_RR = (dr/dR)² / f
gRR = sp.simplify((Rs/sp.sqrt(Rs**2 - a**2))**2 / A)
assert sp.simplify(gRR - 1/(A*h)) == 0
print("SV in areal radius: g_RR = 1/(A h) ✓")

# %% [markdown]
# ## 2. Horizon threshold: when does the survivable throat erase the horizon?
# Horizon exists only for a < 2m. Setting a_s = 2m gives M_crit = c·√(c²L/(40 g_lim))/(G M☉/c²)… computed below.

# %%
m_crit = (2/K_S/8)**0.5                          # from (2m/K_s)^(1/3) = 2m  ->  m² = 1/(4 K_s)
M_crit = m_crit/M_SUN_GEO
print(f"M_crit = {M_crit:.3g} M☉   (below this, a survivable SV throat has NO horizon: it is a wormhole)")
# Cross-check: equals the Week 3 horizon-survival mass 1.45e4 M☉ (same tidal criterion at scale 2m).

# %% [markdown]
# ## 3. Observables, analytic leading order, verified numerically
#
# | Observable | Schwarzschild | SV correction |
# |---|---|---|
# | Shadow, photon ring, ISCO, orbital freq. | — | **0 exactly** (g_tt identical) |
# | Weak light deflection α(b) | 4m/b + 15πm²/(4b²) | **+ π a²/(4b²)** |
# | Strong-lensing log coefficient ā | 1 | 1/√(1 − a²/9m²) |
# | Ringdown (eikonal): Re ω | ℓ/(3√3 m) | 0 |
# | Ringdown (eikonal): damping λ | 1/(3√3 m) | × √(1 − a²/9m²) |
# | Periapsis precession per orbit | 6πm/p | **+ π a²(1 + e²/2)/p²** |

# %%
def deflection(b, m_, a_):
    """Exact null deflection for −A dt² + dR²/(A h) + R² dΩ².
    With u = 1/R: dφ = du / (√h · √(G(u0) − G(u))), G(u) = u² − 2m u³, 1/b² = G(u0).
    Substitute u = u0(1 − t²) and factor (u0 − u) exactly, so the integrand is smooth on [0, 1]."""
    R0 = mp.findroot(lambda R: R**2/(1 - 2*m_/R) - b**2, b)
    u0 = 1/R0
    def f(t):
        u = u0*(1 - t**2)
        Q = (u0 + u) - 2*m_*(u0**2 + u0*u + u**2)        # (G(u0) − G(u)) / (u0 − u)
        h_ = 1 - a_**2*u**2
        return 2*u0*t / (mp.sqrt(h_)*mp.sqrt(u0*t**2*Q))
    return 2*mp.quad(f, [0, 1]) - mp.pi

for b_over_m in (1e3, 1e4):
    b = mp.mpf(b_over_m); a_ = mp.mpf("0.5")
    d_num = deflection(b, 1, a_) - deflection(b, 1, 0)
    d_ana = mp.pi*a_**2/(4*b**2)
    print(f"b = {b_over_m:g} m:  Δα numeric = {mp.nstr(d_num, 6)},  π a²/(4b²) = {mp.nstr(d_ana, 6)}")

# Eikonal ringdown: λ² = (A/(2·B·R²))·... computed generally via tortoise coordinate dR* = √(B/A) dR.
Rc = sp.Symbol("R_c", positive=True)
def lyapunov(Afun, Bfun):
    # V_eik = A/R²; λ² = −(1/(2 V)) d²V/dR*² at the peak, with d/dR* = √(A/B) d/dR
    V = Afun/Rs**2
    D = lambda F: sp.sqrt(Afun/Bfun)*sp.diff(F, Rs)
    return sp.sqrt(sp.simplify(-D(D(V))/(2*V))).subs(Rs, 3*m)
lam_S = sp.simplify(lyapunov(A, 1/A))
lam_SV = sp.simplify(lyapunov(A, 1/(A*h)))
print("λ_Schw =", lam_S, "   λ_SV/λ_Schw =", sp.simplify(lam_SV/lam_S))

def precession(m_, a_, p, e):
    """Exact periapsis advance per orbit (rad) minus 2π, for orbit with semi-latus rectum p and eccentricity e."""
    R1, R2 = p/(1+e), p/(1-e)
    A_ = lambda R: 1 - 2*m_/R
    # E, L from turning points: E²/A − 1 − L²/R² = 0 at R1 and R2
    L2 = (A_(R1) - A_(R2)) / (A_(R2)/R2**2 - A_(R1)/R1**2)
    E2 = A_(R1)*(1 + L2/R1**2)
    def dphi(chi):
        R = (R1+R2)/2 - (R2-R1)/2*mp.cos(chi)
        dR = (R2-R1)/2*mp.sin(chi)
        B = 1/(A_(R)*(1 - a_**2/R**2))
        return mp.sqrt(L2)/R**2*mp.sqrt(B)*dR/mp.sqrt(E2/A_(R) - 1 - L2/R**2)
    return 2*mp.quad(dphi, [0, mp.pi/2, mp.pi]) - 2*mp.pi

p_t, e_t, a_t = mp.mpf(2000), mp.mpf("0.5"), mp.mpf(1)
dp_num = precession(1, a_t, p_t, e_t) - precession(1, 0, p_t, e_t)
dp_ana = mp.pi*a_t**2*(1 + e_t**2/2)/p_t**2
print(f"GR check: Schwarzschild advance {mp.nstr(precession(1, 0, p_t, e_t),6)} vs 6πm/p = {mp.nstr(6*mp.pi/p_t,6)} (agrees to O(m/p))")
print(f"precession Δ (p=2000m, e=0.5, a=m): numeric {mp.nstr(dp_num,6)}, analytic {mp.nstr(dp_ana,6)}")

# %% [markdown]
# ## 4. The numbers for real black holes, with the survivable throat a_s

# %%
S2_P_M = 1031 * 1.495978707e11 * (1 - 0.8847**2)   # S2: semi-major ≈ 1031 AU, e = 0.8847 (GRAVITY 2020) [V]
S2_E = 0.8847
rows = []
for name, M in [("10 M☉ (LIGO)", 10), ("1e4 M☉ (IMBH)", 1e4), ("Sgr A*", 4.3e6), ("M87*", 6.5e9)]:
    mg = M_SUN_GEO*M; a_s = a_surv(M); x = a_s/mg
    horizon = x < 2
    ring = (1 - x**2/9)**0.5 - 1 if x < 3 else float("nan")
    rows.append((name, a_s, x, horizon, ring))
    print(f"{name:14s} a_s = {a_s:.3g} m   a_s/m = {x:.3g}   horizon: {horizon}   "
          f"ringdown damping shift = {ring:.2g}   shadow shift = 0")

mg = M_SUN_GEO*4.3e6; a_s = a_surv(4.3e6)
print(f"\nSgr A* / S2: GR precession = {float(6*mp.pi*mg/S2_P_M):.3e} rad/orbit, SV extra = "
      f"{float(mp.pi*a_s**2*(1+S2_E**2/2)/S2_P_M**2):.2e} rad/orbit  (ratio {a_s**2*(1+S2_E**2/2)/(6*mg*S2_P_M):.1e})")
b_eht = 3*3**0.5*mg
print(f"Sgr A* light bending at photon-ring impact (b = 3√3 m): fractional log-coefficient change "
      f"{(1/(1 - (a_s/mg)**2/9)**0.5 - 1):.1e}")
