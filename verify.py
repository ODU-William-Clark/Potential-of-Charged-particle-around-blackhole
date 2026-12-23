"""Reproducible checks. Run from this directory with: python verify.py

These checks do not alter the field to enforce any of the expected values.
The Maxwell and flux tests differentiate the full four-potential numerically.
All reported "max" values refer only to the sample points stated in the code.
"""
from math import pi

import numpy as np
from numpy.polynomial.legendre import leggauss

from kerr_charge import horizon, potentials, potential
from legendre_modes import radial_modes, series_potential, teukolsky_psi
import schwarzschild as sch


def diff(f, x, h):
    """Fourth-order centered finite difference, for a scalar or array function."""
    return (f(x-2*h) - 8*f(x-h) + 8*f(x+h) - f(x+2*h)) / (12*h)


def flux_components(r, theta, a, b, *, angular=False, step=0.0004):
    """sqrt(-g) (F^{t i}, F^{phi i}), i = r or theta. M = q = 1.

    F = dA, A_t = -V, so F_ti = V_,i and F_phi i = -A_phi,i.
    These are the fluxes whose coordinate divergences vanish in vacuum.
    """
    def pair(x, th):
        return np.asarray(potentials(x, th, a=a, b=b))

    if angular:
        dv, dp = diff(lambda t: pair(r, t), theta, step)
    else:
        dv, dp = diff(lambda x: pair(x, theta), r, step)
    s = np.sin(theta)
    sigma = r*r + a*a*np.cos(theta)**2
    delta = r*r - 2*r + a*a
    big_a = (r*r+a*a)**2 - a*a*delta*s*s
    factor = s / sigma / (delta if angular else 1.)
    return np.array([factor*(-big_a*dv + 2*a*r*dp),
                     factor*(-2*a*r*dv - (delta-a*a*s*s)*dp/(s*s))])


def enclosed_charge(r, a, b, *, order=128):
    """Gauss integral (4pi)^(-1) int sqrt(-g) F^{tr} dtheta dphi."""
    mu, w = leggauss(order)
    th = np.arccos(mu)
    f = flux_components(r, th, a, b)[0]
    return .5*np.dot(w, f / np.sin(th))


def maxwell_residual(r, theta, a, b, h=.0004):
    """Vacuum divergences d_r(flux_r) + d_theta(flux_theta)."""
    fr = diff(lambda x: flux_components(x, theta, a, b, step=h), r, h)
    ft = diff(lambda t: flux_components(r, t, a, b, angular=True, step=h), theta, h)
    return fr + ft


def psi_exact(r, theta, a, b):
    """Léauté (2.5), independent of the Legendre basis and mode normalization."""
    x, y, k2 = r-1, b-1, 1-a*a
    R = np.sqrt(x*x+y*y-2*x*y*np.cos(theta)-k2*np.sin(theta)**2)
    return -(np.sin(theta)*(x*x-k2)*(y*y-k2) /
             (2*np.sqrt(2)*(b+1j*a)*R**3))


def trace_limits(theta, eps, *, a=0., b=4.):
    """Separate quadratic extrapolations to b, using three samples per side."""
    def fit(sign):
        ys = [potential(b+sign*n*eps, theta, a=a, b=b) for n in (1, 2, 3)]
        f0 = 3*ys[0] - 3*ys[1] + ys[2]
        slope = sign*(-5*ys[0]+8*ys[1]-3*ys[2]) / (2*eps)
        return f0, slope

    return fit(-1), fit(+1)


def raw_forward_Q(z, n):
    """Deliberately unstable scheme for the round-off example, not for plotting."""
    Q = np.empty(n+1)
    Q[0] = .5*np.log1p(2/(z-1))
    Q[1] = z*Q[0] - 1
    for ell in range(1, n):
        Q[ell+1] = ((2*ell+1)*z*Q[ell] - ell*Q[ell-1]) / (ell+1)
    return Q


def reference_Q(z, n):
    """Independent positive convergent expansion of Q_n(z), for z well above 1.

    Q_n(z) = 1/2 int_{-1}^1 P_n(t)/(z-t) dt. Integrate n times by parts
    with Rodrigues' formula. The result has a positive integrand and no
    cancellation between alternating Legendre lobes.
    """
    u, weights = leggauss(100)
    return .5*np.dot(weights, ((1-u*u)/(2*(z-u)))**n / (z-u))


def check_max(label, values, tol):
    error = np.max(np.abs(values))
    print(f"  {label:<52s} {error:.4e}    limit {tol:g}")
    if not np.isfinite(error) or error > tol:
        raise AssertionError(label)


def main():
    print("M = q = 1, polar angles in radians unless degrees are specified.")
    a, b = 0., 4.
    theta = np.arccos(1/3)
    print("\nSchwarzschild. Crossing the sphere at cos(theta)=1/3, b=4")
    for r in (3.9999, 4., 4.0001):
        print(f"  {r:.4f}   {sch.potential(r, theta):.12f}")
    x, z = sch.contour(9/40, b)
    r = np.hypot(x,z)
    check_max(f"V on {len(r)} points of the V=9/40 contour",
              sch.potential(r, np.arctan2(x,z))-9/40, 1.e-13)
    i = np.argmin(abs(r-b))
    check_max("exact crossing (x,z) = (8 sqrt(2)/3, 4/3)",
              [x[i]-8*np.sqrt(2)/3, z[i]-4/3], 2.e-14)
    check_max("analytic radial derivative at crossing, -117/4000",
              diff(lambda rr: sch.potential(rr, theta), b, 1.e-4)+117/4000, 1.e-11)
    for radius in (2.01, 2.5, 4., 8., 100.):
        error = []
        for lv in np.array([.4,.47,.54,.61,.66,.72,.78,.84,.95,.98,1.,
                            1.04,1.12,1.24,1.4,1.64,2.,2.5,3.3,4.6,7.])/radius:
            x, z = sch.contour(lv, radius)
            rr = np.hypot(x,z)
            phi = sch.potential(rr, np.arctan2(x,z), b=radius)
            error.append(np.max(abs(phi/lv-1)))
        check_max(f"21 contour levels, b={radius:g} (relative error)", error, 5.e-11)
    angles = np.deg2rad(np.arange(15., 181., 1.))
    for eps in (1e-3, 1e-4, 1e-5):
        (vi, si), (vo, so) = trace_limits(angles, eps)
        print(f"  h={eps:g}   max |Vi-Vo|={max(abs(vi-vo)):.3e}"
              f"    max |slope_i-slope_o|={max(abs(si-so)):.3e}")
    check_max("extrapolated potential difference", vi-vo, 2.e-12)
    check_max("extrapolated slope difference", si-so, 1.e-8)

    for spin in (0., .8):
        print(f"\nFlux / q through coordinate spheres, a={spin:g}, b=4")
        for r in (2.5, 3., 5., 8.):
            value = enclosed_charge(r, spin, b)
            print(f"  r/M = {r:4.1f}    Q/q = {value: .13f}")
            check_max("Gauss error", value - float(r>b), 2.e-10)
    print("\nMax errors in limits, field equations and Legendre reconstruction")
    th = np.linspace(0, pi, 201)
    r = np.array([2.1, 3.1, 4., 5.2, 30.])[:, None]
    u = np.cos(th)
    R = np.sqrt((r-1)**2+(b-1)**2-2*(r-1)*(b-1)*u-np.sin(th)**2)
    with np.errstate(divide='ignore'):
        schwarz = (1+((r-1)*(b-1)-u)/R)/(b*r)
    v0, p0 = potentials(r, th, a=0)
    keep = np.isfinite(schwarz)
    check_max("Schwarzschild, independent Copson-Linet expression", (v0-schwarz)[keep], 2.e-10)
    check_max("Schwarzschild vs a=0 Kerr field", (v0-sch.potential(r,th))[keep], 3.e-14)
    check_max("Schwarzschild horizon, V=q/b", sch.potential(2., th)-.25, 3.e-15)
    check_max("south axis V=q/(r+b-2M)", sch.potential(r, pi)-1/(r+b-2), 3.e-15)
    check_max("Schwarzschild flat-space limit at fixed distances",
              sch.potential(3., th, M=1.e-12)-1/np.sqrt(25.-24*u), 4.e-12)
    check_max("Schwarzschild, magnetic potential", p0[keep], 1.e-15)
    check_max("scaled on-axis pole strength (approach both sides)",
              potential(b+np.array([-1.e-8, 1.e-8]), 0., a=a)*1.e-8 -
              (b*b-2*b+a*a)/(b*b+a*a), 2.e-8)
    if not (np.isnan(sch.potential(b, 0.)) and np.isnan(sch.potential(1., 1.))):
        raise AssertionError("The horizon interior and the particle must be masked.")
    check_max("scale covariance, M and a,b,r scaled by 7, q=-3",
              potential(21., th, M=7., a=5.6, b=28., q=-3.) +
              3/7*potential(3., th, a=.8), 3.e-14)
    spins = (0., .8, -.8, .999, 1.)
    err_h, err_a, err_inf, err_kn, res = [], [], [], [], []
    err_jump, err_equal, err_d, err_psi, err_acc, err_raw = [], [], [], [], [], []
    for spin in spins:
        rp = horizon(a=spin)
        vh, ph = potentials(rp, th, a=spin)
        omega = spin/(rp*rp+spin*spin)
        err_h.append(vh-omega*ph - b/(b*b+spin*spin))
        err_a.append(potentials(3., np.array([0., pi]), a=spin)[1])
        err_inf.append(1.e8*potential(1.e8, th, a=spin)-1.)
        vk, pk = potentials(5., th, a=spin, b=rp+1.e-9)
        target = 5./(25.+spin*spin*u**2)
        err_kn.extend((vk-target, pk-spin*(1-u*u)*target))
        for radius in (2.5, 4., 5.5):
            res.append(maxwell_residual(radius, np.array([.55, 1., 1.9, 2.7]), spin, b))
        ci, cpi, di = radial_modes(b, 128, a=spin, side='inner')
        co, cpo, do = radial_modes(b, 128, a=spin, side='outer')
        err_jump.append(cpo-cpi + 2*np.arange(len(ci))+1)
        err_equal.append(co-ci)
        err_d.append(do-di)
        for radius in (2.5, 6.):
            err_psi.append(teukolsky_psi(radius, th, 112, a=spin) -
                           psi_exact(radius, th, spin, b))
            err_raw.append(series_potential(radius, th, 112, a=spin,
                                            method='raw')-potential(radius, th, a=spin))
        for radius in (3.97, 4., 4.03):
            err_acc.append(series_potential(radius, angles, 64, a=spin) -
                           potential(radius, angles, a=spin))
    check_max("horizon generator V - Omega_H A_phi", err_h, 1.e-14)
    check_max("A_phi on both halves of the axis", err_a, 1.e-14)
    check_max("far field r V/q - 1 (r=10^8)", err_inf, 5.e-8)
    check_max("Kerr-Newman limit b = r_+ + 10^-9", err_kn, 1.e-9)
    check_max("vacuum divergence, t component (finite differences)", np.array(res)[:, 0], 1.e-6)
    check_max("vacuum divergence, phi component (finite differences)", np.array(res)[:, 1], 1.e-6)
    check_max("c'_l jump plus 2l+1, l=0,...,128", err_jump, 1.e-10)
    check_max("c_l inner-outer at the source radius", err_equal, 1.e-14)
    check_max("d_l inner-outer at the source radius", err_d, 1.e-12)
    check_max("Cohen et al. (28) vs 1977 eq. (2.5), r=2.5 and 6", err_psi, 2.e-13)
    check_max("raw series vs exact V at r=2.5 and 6, L=112", err_raw, 5.e-13)
    check_max("accelerated V at r=3.97,4,4.03, L=64, 15-180 deg", err_acc, 2.e-12)
    print("\nLargest absolute errors on b=4, a=0, theta=15,...,180 degrees")
    exact = sch.potential(b, angles)
    for L in (8, 16, 32, 64, 128):
        raw = series_potential(b, angles, L, method='raw')
        local = series_potential(b, angles, L, method='local')
        fast = series_potential(b, angles, L)
        print(f"  L={L:3d}    raw {max(abs(raw-exact)):.5e}   local {max(abs(local-exact)):.5e}"
              f"   fit {max(abs(fast-exact)):.5e}")
    for xx in (3.,5.):
        print(f"\nForward recurrence for Q_l at x={xx:g} (deliberately unstable)")
        forward = raw_forward_Q(xx, 16)
        for ell in (4, 6, 8, 10, 12, 16):
            ref = reference_Q(xx, ell)
            print(f"  l={ell:2d}   forward {forward[ell]: .6e}   integral {ref:.6e}"
                  f"   relative error {abs(forward[ell]/ref-1):.3e}")
    print("\nAll numerical checks passed.")


if __name__ == "__main__":
    main()
