"""Figure 1: Simpson–Visser parameter space (M, a/m) with general-E bounds, and exterior deviation range for admissible throats."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.constants import c as C

MSUN = 1.32712440018e20 / C**2          # GM_sun/c^2 [m]
K_S = 10*9.81/(2.0*C**2)                # tidal-acceleration bound as curvature [m^-2]
M = np.logspace(2, 11, 500)
m = MSUN*M
x_s = (2*m/K_S)**(1/3)/m                # a_s/m for E = 1
M_c = 1/(2*np.sqrt(K_S))/MSUN

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
top = 1e2
ax[0].fill_between(M, 1e-5, np.minimum(x_s, 2), color="#f4c7c3", label="fails tidal bound ($a<a_s$)")
ax[0].fill_between(M, np.minimum(x_s, 2), 2, where=x_s < 2, color="#c8e6c9", label="meets bound, black bounce ($a_s\\leq a<2m$)")
ax[0].fill_between(M, 2, top, color="0.88", label="horizonless wormhole ($a>2m$)")
ax[0].loglog(M, x_s, c="k", lw=1.5)
ax[0].axhline(2, c="k", ls="--", lw=1)
ax[0].axvline(M_c, c="k", ls=":", lw=1)
ax[0].text(M_c*1.4, 25, f"$M_c\\approx${M_c:.3g} M$_\\odot$", fontsize=8)
from scipy.optimize import brentq
def a_s_E(mg, Ev):   # Proposition 1: T = max(m/a^3, |2m/a^3 + (E^2-1)/a^2|), decreasing in a
    T = lambda av: max(mg/av**3, abs(2*mg/av**3 + (Ev**2 - 1)/av**2)) - K_S
    hi = 1e6*mg if Ev >= 1 else 2*mg/(1 - Ev**2)
    return brentq(T, 1e-12*mg, hi, xtol=1e-14*mg) if T(hi) < 0 else np.nan
for Ev, ls in [(0.5, (0, (1, 1))), (2.0, "-."), (10.0, (0, (5, 2)))]:
    xs = np.array([a_s_E(mm, Ev)/mm for mm in m])
    ax[0].loglog(M, xs, c="C0", lw=1, ls=ls, label=f"$a_s/m$ for $E={Ev:g}$")
for name, Mv in [("Sgr A*", 4.3e6), ("M87*", 6.5e9)]:
    ax[0].axvline(Mv, c="C3", lw=0.7, alpha=0.7)
    ax[0].text(Mv*1.15, 8, name, color="C3", fontsize=8, rotation=90)
ax[0].set_ylim(1e-5, top); ax[0].set_xlim(M[0], M[-1])
ax[0].set_xlabel("black-hole mass  $M$  [M$_\\odot$]"); ax[0].set_ylabel("$a/m$")
ax[0].legend(fontsize=7.5, loc="lower left")
ax[0].set_title("(a) Simpson–Visser parameter space (shading: $E=1$)", fontsize=10)

ok = x_s < 2
dl = 1 - np.sqrt(1 - np.minimum(x_s, 2.9)**2/9)
dl2m = 1 - np.sqrt(1 - 4/9)
ax[1].fill_between(M[ok], dl[ok], dl2m, color="#c8e6c9", alpha=0.6, label="admissible black bounces $a_s\\leq a<2m$")
ax[1].loglog(M[ok], dl[ok], lw=2, label="$|\\delta\\lambda/\\lambda|$ at minimum throat $a=a_s$")
ax[1].loglog(M[ok], (x_s[ok]**2)/18, ls="--", c="C1", lw=1, label="$(a_s/m)^2/18 \\propto M^{-4/3}$")
ax[1].axhline(0.1, c="0.4", ls=":", lw=1)
ax[1].text(1.5e8, 0.035, "typical current precision ~10%", fontsize=8, color="0.2")
for name, Mv in [("Sgr A*", 4.3e6), ("M87*", 6.5e9)]:
    ax[1].axvline(Mv, c="C3", lw=0.7, alpha=0.7)
ax[1].set_xlabel("black-hole mass  $M$  [M$_\\odot$]"); ax[1].set_ylabel(r"$|\delta\lambda/\lambda|$ (eikonal damping-rate shift)")
ax[1].legend(fontsize=8, loc="lower left")
ax[1].set_title("(b) eikonal photon-orbit Lyapunov shift, $E=1$", fontsize=10)
fig.tight_layout()
out = Path(__file__).resolve().parent / "fig1_survival.pdf"
# Journal requires Type 1 fonts only: write SVG with text as paths, then convert to a font-free PDF (cairosvg).
import cairosvg
matplotlib.rcParams["svg.fonttype"] = "path"
svg = out.with_suffix(".svg"); fig.savefig(svg)
cairosvg.svg2pdf(url=str(svg), write_to=str(out)); svg.unlink()
print(out, f"M_c = {M_c:.4g}")
