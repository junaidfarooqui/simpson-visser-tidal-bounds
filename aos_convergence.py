"""AOS (Ashtekar-Olmedo-Singh, PRD 98 126003, arXiv:1806.02406) curvature at the transition surface:
exact (finite-m) vs large-m quantum parameters, convergence in m, and analytic isolation of the -7 vs -8 discrepancy.

Units: G = hbar = c = 1 (l_P = 1), fiducial L_o = 1 (only L_o*delta_c and p_b/L_o are invariant).
Metric (2.8):  ds^2 = -N^2 dT^2 + p_b^2/(p_c L_o^2) dx^2 + p_c dOmega^2,   lapse (2.17): N = gamma sqrt(p_c) delta_b / sin(delta_b b)
Solutions (2.21)-(2.25). Transition surface T_T: p_c minimal (pdot_c = 0), eq. (3.4): T_T = (1/2) ln(gamma L_o delta_c/(8m)).
Exact delta's: area-gap conditions (4.4) 2 pi delta_b delta_c |p_b|_T = Delta and (4.5) 4 pi delta_b^2 p_c|_T = Delta.
Large-m delta's: (4.6).
Sectional curvatures (orthonormal frame, sign: de Sitter > 0), in units pi/(gamma^2 Delta):
  A = K_Tx = a''/a (proper time), a = |p_b|/sqrt(p_c);  B = K_T-theta = r''/r, r = sqrt(p_c);
  C = K_x-theta = a' r'/(a r);  D = K_theta-phi = (1 + r'^2)/r^2.
  R = 2(A + 2B + 2C + D);  Ric^2 = (A+2B)^2 + (A+2C)^2 + 2(B+C+D)^2;  Kretschmann = 4(A^2 + 2B^2 + 2C^2 + D^2).
"""
import mpmath as mp
import sympy as sp

mp.mp.dps = 120
GAM = mp.mpf("0.2375")
DEL = 4 * mp.sqrt(3) * mp.pi * GAM
UNIT = mp.pi / (GAM**2 * DEL)          # pi/(gamma^2 Delta)


# ---------------------------------------------------------------- phase-space solution and derivatives (in T)
def state(T, m, db, Ldc):
    """Exact solution (2.21)-(2.25) and its first/second T-derivatives from Hamilton's equations (2.19)-(2.20)."""
    k = (GAM * db) ** 2
    bo = mp.sqrt(1 + k)
    eps = GAM * Ldc / (8 * m)
    thc = 2 * mp.atan(eps * mp.exp(-2 * T))                     # delta_c c, (2.21), branch (0, pi)
    pc = 4 * m**2 * (mp.exp(2 * T) + eps**2 * mp.exp(-2 * T))   # (2.22)
    cb = bo * mp.tanh((bo * T + 2 * mp.atanh(1 / bo)) / 2)      # cos(delta_b b), (2.23)
    sb = mp.sqrt(1 - cb**2)                                     # sin(delta_b b) > 0, branch (0, pi)
    pb = -2 * mp.sin(thc) / Ldc * (sb / db) * pc / (sb**2 / db**2 + GAM**2)   # (2.25), L_o = 1
    # derivatives
    thc1 = -2 * mp.sin(thc)                                     # (2.19): d(delta_c c)/dT
    pc1 = 2 * pc * mp.cos(thc)                                  # (2.20)
    pc2 = 2 * pc1 * mp.cos(thc) - 2 * pc * mp.sin(thc) * thc1
    thb1 = -(sb + k / sb) / 2                                   # (2.19): d(delta_b b)/dT
    g = cb * (1 - k / sb**2) / 2
    gp = (-sb * (1 - k / sb**2) + cb * 2 * k * cb / sb**3) / 2
    pb1 = pb * g                                                # (2.20)
    pb2 = pb1 * g + pb * gp * thb1
    N = GAM * mp.sqrt(pc) * db / sb                             # (2.17)
    N1 = N * (pc1 / (2 * pc) - cb * thb1 / sb)
    return dict(pc=pc, pc1=pc1, pc2=pc2, pb=pb, pb1=pb1, pb2=pb2, N=N, N1=N1, sb=sb, cb=cb, thc=thc)


def curvature(T, m, db, Ldc):
    s = state(T, m, db, Ldc)
    pc, pc1, pc2, pb, pb1, pb2, N, N1 = (s[k] for k in ("pc", "pc1", "pc2", "pb", "pb1", "pb2", "N", "N1"))
    la1 = pb1 / pb - pc1 / (2 * pc)                             # (ln a)'
    la2 = pb2 / pb - (pb1 / pb) ** 2 - pc2 / (2 * pc) + (pc1 / pc) ** 2 / 2
    lr1 = pc1 / (2 * pc)                                        # (ln r)'
    lr2 = pc2 / (2 * pc) - (pc1 / pc) ** 2 / 2
    nN = N1 / N
    A = (la2 + la1**2 - la1 * nN) / N**2
    B = (lr2 + lr1**2 - lr1 * nN) / N**2
    C = la1 * lr1 / N**2
    D = 1 / pc + lr1**2 / N**2
    R = 2 * (A + 2 * B + 2 * C + D)
    Ric2 = (A + 2 * B) ** 2 + (A + 2 * C) ** 2 + 2 * (B + C + D) ** 2
    K = 4 * (A**2 + 2 * B**2 + 2 * C**2 + D**2)
    return dict(A=A, B=B, C=C, D=D, R=R, Ric2=Ric2, K=K, W=K - 2 * Ric2 + R**2 / 3)


# ---------------------------------------------------------------- quantum parameters
def deltas_large_m(m):                                         # (4.6)
    db = (mp.sqrt(DEL) / (mp.sqrt(2 * mp.pi) * GAM**2 * m)) ** (mp.mpf(1) / 3)
    Ldc = (GAM * DEL**2 / (4 * mp.pi**2 * m)) ** (mp.mpf(1) / 3) / 2
    return db, Ldc


def Ldc_from_45(m, db):                                        # (4.5) with p_c|_T = gamma m L_o delta_c (exact)
    return DEL / (4 * mp.pi * GAM * m * db**2)


def T_trans(m, Ldc):                                           # (3.4)
    return mp.log(GAM * Ldc / (8 * m)) / 2


def residual_44(db, m):
    """(4.4) divided by Delta, after (4.5).  Using sin(delta_c c) p_c = gamma L_o delta_c m (Dirac observable (2.26)),
    p_b|_T = -2 gamma m db s/(s^2 + gamma^2 db^2), s = sin(delta_b b)|_T, so (4.4) <=> s/(s^2+gamma^2 db^2) = 1."""
    Ldc = Ldc_from_45(m, db)
    st = state(T_trans(m, Ldc), m, db, Ldc)
    lhs = 2 * mp.pi * db * Ldc * abs(st["pb"])
    return lhs / DEL - 1


def x_T(db, m):                                                # tanh argument of (2.23) at T_T
    bo = mp.sqrt(1 + (GAM * db) ** 2)
    return (bo * T_trans(m, Ldc_from_45(m, db)) + 2 * mp.atanh(1 / bo)) / 2


def _root_fn(m, sigma, branch):
    """tanh x_T(db) - sigma*sqrt(1-s^2)/b_o, with s = s_+ (central, branch=+1) or s_- (outer, branch=-1),
    s_pm = (1 +- sqrt(1-4 gamma^2 db^2))/2 the two solutions of (4.4)+(4.5): s^2 - s + gamma^2 db^2 = 0."""
    def h(db):
        k = (GAM * db) ** 2
        bo = mp.sqrt(1 + k)
        s = (1 + branch * mp.sqrt(1 - 4 * k)) / 2
        return mp.tanh(x_T(db, m)) - sigma * mp.sqrt(1 - s**2) / bo
    return h


def _bisect(h, lo, hi, n=400):
    flo = h(lo)
    assert mp.sign(flo) != mp.sign(h(hi)), "no bracket"
    for _ in range(n):
        mid = (lo + hi) / 2
        fm = h(mid)
        if mp.sign(fm) == mp.sign(flo):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


def all_roots(m):
    """All four roots of (4.4)+(4.5) (paper App. B, Fig. 5): leftmost, two central, rightmost.
    x_T(db) decreases monotonically in db (T_T = (1/2) ln(Delta/(32 pi m^2 db^2)), atanh(1/b_o) decreasing), so each
    branch is bracketed: T_T = 0 (x_T = atanh(1/b_o), s = 0) at db_lo; x_T = -atanh(1/b_o) at db_hi."""
    db0, _ = deltas_large_m(m)
    db_lo = mp.sqrt(DEL / (32 * mp.pi)) / m * (1 + mp.mpf(10) ** -40)
    edge = lambda d: x_T(d, m) + mp.atanh(1 / mp.sqrt(1 + (GAM * d) ** 2))
    hi = db0
    while edge(hi) > 0:
        hi *= 2
    db_hi = _bisect(edge, db0, hi) * (1 - mp.mpf(10) ** -40)
    left = _bisect(_root_fn(m, +1, -1), db_lo, db0)
    c1 = _bisect(_root_fn(m, +1, +1), db_lo, db0)
    c2 = _bisect(_root_fn(m, -1, +1), db0, db_hi)
    right = _bisect(_root_fn(m, -1, -1), db0, db_hi)
    return left, c1, c2, right


def exact_roots(m):
    """The two central roots (the physical ones, paper App. B); bracketed within a factor 2 of (4.6)."""
    db0, _ = deltas_large_m(m)
    return _bisect(_root_fn(m, +1, +1), db0 / 2, db0), _bisect(_root_fn(m, -1, +1), db0, 2 * db0)


def argmax_K(m, db, Ldc):
    """Location of the Kretschmann maximum near T_T (golden-section on |K|), returned as T - T_T."""
    Tt = T_trans(m, Ldc)
    f = lambda u: -curvature(Tt + u, m, db, Ldc)["K"]
    a, b = mp.mpf(-2), mp.mpf(2)
    phi = (mp.sqrt(5) - 1) / 2
    for _ in range(200):
        c, d = b - phi * (b - a), a + phi * (b - a)
        if f(c) < f(d):
            b = d
        else:
            a = c
    return (a + b) / 2


# ---------------------------------------------------------------- 0. sanity checks
def sanity():
    # (i) derivative formulas vs numerical differentiation
    m = mp.mpf(10) ** 6
    db, Ldc = deltas_large_m(m)
    T0 = T_trans(m, Ldc) + mp.mpf("0.3")
    st = state(T0, m, db, Ldc)
    num_pb2 = mp.diff(lambda t: state(t, m, db, Ldc)["pb"], T0, 2)
    num_N1 = mp.diff(lambda t: state(t, m, db, Ldc)["N"], T0, 1)
    num_pc2 = mp.diff(lambda t: state(t, m, db, Ldc)["pc"], T0, 2)
    assert abs(num_pb2 / st["pb2"] - 1) < 1e-30 and abs(num_N1 / st["N1"] - 1) < 1e-30 and abs(num_pc2 / st["pc2"] - 1) < 1e-30
    # (ii) constraint H_eff = 0 (2.18) and mass observable (2.27) = m
    k = (GAM * db) ** 2
    O1 = -(st["sb"] / db + GAM**2 * db / st["sb"]) * st["pb"] / (2 * GAM)
    assert abs(O1 / m - 1) < 1e-50
    # (iii) classical limit: R -> 0, K -> 48 m^2 / p_c^3
    m = mp.mpf(10); tiny = mp.mpf("1e-25"); T0 = mp.mpf("-0.3")
    cv = curvature(T0, m, tiny, tiny); pc = state(T0, m, tiny, tiny)["pc"]
    assert abs(cv["R"]) < 1e-20 and abs(cv["K"] / (48 * m**2 / pc**3) - 1) < 1e-20
    # (iv) reproduce the week-9 self-check number at m = 1e20 with (4.6): K = 708.x, R = 18.x
    m = mp.mpf(10) ** 20; db, Ldc = deltas_large_m(m)
    cv = curvature(T_trans(m, Ldc), m, db, Ldc)
    assert abs(cv["K"] / UNIT**2 - 708) < 0.1 and abs(cv["R"] / UNIT - 18) < 0.01
    print("sanity checks passed: Hamilton-eq. derivatives, H_eff=0 & m=(2.27), classical limit (R=0, K=48m^2/r^6), week-9 value")


# ---------------------------------------------------------------- 1. convergence table
def table():
    masses = [mp.mpf(10) ** e for e in (3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40)]
    hdr = f"{'m':>6} {'set':>6} {'delta_b':>10} {'L delta_c':>10} {'s_T':>12} {'R':>9} {'Ric^2':>9} {'Weyl^2':>9} {'Kretsch':>9} {'K_Tx':>8} {'K_Tth':>8} {'K_xth':>9} {'K_thph':>9} {'uKmax':>9} {'Kmax/K_T-1':>11} {'dev':>9} {'maxtide':>8}"
    print("\nCurvature at T_T (R, K_ij in pi/(gamma^2 Delta); Ric^2, Weyl^2, Kretschmann in pi^2/(gamma^4 Delta^2)); "
          "uKmax = T(max K) - T_T")
    print("paper (4.13)-(4.16): R = 16, Ric^2 = 256, Weyl^2 = 341.33, K = 768  (i.e. K_Tx = -8, K_Tth = 8)")
    print("dev = max(|K_Tx + 7|, |K_Tth - 8|);  maxtide = max over |T-T_T|<3 of max(|K_Tx|,|K_Tth|) (sets the peak tidal stress)")
    print(hdr)
    rows = []
    for m in masses:
        dbL, LdcL = deltas_large_m(m)
        sets = [("4.6", dbL, LdcL)]
        try:
            r1, r2 = exact_roots(m)
            for lab, r in (("exL", r1), ("exR", r2)):
                assert abs(residual_44(r, m)) < 1e-60
                sets.append((lab, r, Ldc_from_45(m, r)))
        except Exception as e:  # noqa
            print(f"   m=1e{int(mp.log10(m))}: exact root search failed: {e}")
        for lab, db, Ldc in sets:
            Tt = T_trans(m, Ldc)
            cv = curvature(Tt, m, db, Ldc)
            st = state(Tt, m, db, Ldc)
            assert abs(st["pc1"]) / st["pc"] < 1e-50          # T_T is the minimum of p_c
            u = argmax_K(m, db, Ldc)
            Kmax = curvature(Tt + u, m, db, Ldc)["K"]
            dev = max(abs(cv["A"] / UNIT + 7), abs(cv["B"] / UNIT - 8))          # distance from the (-7, 8) limit
            tide = max(max(abs(c["A"]), abs(c["B"])) for c in (curvature(Tt + mp.mpf(j) / 20, m, db, Ldc) for j in range(-60, 61))) / UNIT
            rows.append((m, lab, cv))
            print(f"1e{int(mp.log10(m)):<4} {lab:>6} {mp.nstr(db, 4):>10} {mp.nstr(Ldc, 4):>10} {mp.nstr(st['sb'], 8):>12} "
                  f"{mp.nstr(cv['R']/UNIT, 6):>9} {mp.nstr(cv['Ric2']/UNIT**2, 6):>9} {mp.nstr(cv['W']/UNIT**2, 6):>9} "
                  f"{mp.nstr(cv['K']/UNIT**2, 6):>9} {mp.nstr(cv['A']/UNIT, 5):>8} {mp.nstr(cv['B']/UNIT, 5):>8} "
                  f"{mp.nstr(cv['C']/UNIT, 3):>9} {mp.nstr(cv['D']/UNIT, 3):>9} {mp.nstr(u, 3):>9} {mp.nstr(Kmax/cv['K']-1, 3):>11} "
                  f"{mp.nstr(dev, 3):>9} {mp.nstr(tide, 5):>8}")
    # convergence assertions at m = 1e40
    for m, lab, cv in rows:
        if m == mp.mpf(10) ** 40:
            assert abs(cv["A"] / UNIT + 7) < 1e-8 and abs(cv["B"] / UNIT - 8) < 1e-8
            assert abs(cv["K"] / UNIT**2 - 708) < 1e-6 and abs(cv["R"] / UNIT - 18) < 1e-7
    return rows


# ---------------------------------------------------------------- 2. analytic large-m limit
def analytic():
    """Exact facts (no approximation): with u = T - T_T,
         p_c = p_c|_T cosh(2u);   cos(delta_b b) = b_o tanh(b_o u/2 + x_T);
         p_b = -2 gamma L_o m delta_b s/(s^2 + gamma^2 delta_b^2), s = sin(delta_b b)   [sin(delta_c c) p_c = gamma L_o delta_c m];
         1/N^2 at T_T = s_T^2/(gamma^2 delta_b^2 p_c|_T) = 4 pi s_T^2/(gamma^2 Delta)   [by (4.5)].
       Large m: b_o -> 1, gamma^2 delta_b^2 -> 0, x_T -> 0 (central roots and (4.6) alike), 1/p_c|_T -> 0. Then
         s = sech(u/2),  a ∝ cosh(u/2)/sqrt(cosh 2u),  N ∝ sqrt(cosh 2u) cosh(u/2),  r ∝ sqrt(cosh 2u)."""
    u, x0, f = sp.symbols("u x0 f", real=True)
    def KS(a, r, n):   # sectional curvatures in units of 1/N_T^2 ... multiplied by 4 => units pi/(gamma^2 Delta)
        A = sp.diff(sp.diff(a, u) / n, u) / (n * a)
        B = sp.diff(sp.diff(r, u) / n, u) / (n * r)
        return A, B
    print("\nAnalytic large-m limit (units pi/(gamma^2 Delta)); 4 = gamma^2 Delta/(pi N_T^2) from (4.5) with s_T = 1")
    variants = {
        "exact limit: a=cosh(u/2)/sqrt(cosh2u), N=sqrt(cosh2u)cosh(u/2)":
            (sp.cosh(u / 2) / sp.sqrt(sp.cosh(2 * u)), sp.sqrt(sp.cosh(2 * u)), sp.sqrt(sp.cosh(2 * u)) * sp.cosh(u / 2)),
        "sin(delta_b b) frozen at 1 in p_b only (p_b = const)":
            (1 / sp.sqrt(sp.cosh(2 * u)), sp.sqrt(sp.cosh(2 * u)), sp.sqrt(sp.cosh(2 * u)) * sp.cosh(u / 2)),
        "sin(delta_b b) frozen at 1 in p_b and N":
            (1 / sp.sqrt(sp.cosh(2 * u)), sp.sqrt(sp.cosh(2 * u)), sp.sqrt(sp.cosh(2 * u))),
    }
    res = {}
    for lab, (a, r, n) in variants.items():
        A, B = KS(a, r, n)
        A0, B0 = sp.nsimplify(4 * A.subs(u, 0)), sp.nsimplify(4 * B.subs(u, 0))
        Rv = 2 * (A0 + 2 * B0); Kv = 4 * (A0**2 + 2 * B0**2); Ric2 = (A0 + 2 * B0) ** 2 + A0**2 + 2 * B0**2
        res[lab] = (A0, B0)
        print(f"  {lab:<66} K_Tx = {A0}, K_Tth = {B0}, R = {Rv}, Ric^2 = {Ric2}, Weyl^2 = {sp.nsimplify(Kv - 2*Ric2 + Rv**2/3)}, K = {Kv}")
    # decomposition of K_Tx: ln a = ln(1/s) - (1/2) ln p_c ; N'(T_T) = 0 so K_Tx = 4 [ (ln a)'' + ((ln a)')^2 ] at u=0
    t1 = 4 * sp.diff(sp.log(sp.cosh(u / 2)), u, 2).subs(u, 0)
    t2 = 4 * sp.diff(-sp.log(sp.cosh(2 * u)) / 2, u, 2).subs(u, 0)
    print(f"  decomposition at T_T: K_Tx = 4[(ln p_b)'' - (1/2)(ln p_c)''] = {sp.nsimplify(t1)} (from p_b''/p_b, i.e. sin(delta_b b)(T)) "
          f"+ ({sp.nsimplify(t2)}) (from p_c''/p_c)")
    # general offset x0 of the b-bounce relative to T_T: shows K_Tth = 8 forces x0 = 0
    a = sp.cosh(u / 2 + x0) / sp.sqrt(sp.cosh(2 * u)); r = sp.sqrt(sp.cosh(2 * u)); n = sp.sqrt(sp.cosh(2 * u)) * sp.cosh(u / 2 + x0)
    A, B = KS(a, r, n)
    print(f"  with b-bounce offset x0 (N_T normalised as at s_T=1): K_Tth = {sp.simplify(4*B.subs(u,0))}, "
          f"K_Tx = {sp.simplify(4*A.subs(u,0))}")
    assert res[list(variants)[0]] == (-7, 8) and res[list(variants)[1]] == (-8, 8)
    return res


if __name__ == "__main__":
    sanity()
    analytic()
    m = mp.mpf(10) ** 4
    rts = all_roots(m)
    for r in rts:
        assert abs(residual_44(r, m)) < 1e-30 and mp.im(state(T_trans(m, Ldc_from_45(m, r)), m, r, Ldc_from_45(m, r))["sb"]) == 0
    print(f"\nm = 1e4: the 4 roots of (4.4)+(4.5) in delta_b (paper Fig. 5): {[mp.nstr(r, 8) for r in rts]}; "
          f"(4.6) gives {mp.nstr(deltas_large_m(m)[0], 8)}")
    table()
