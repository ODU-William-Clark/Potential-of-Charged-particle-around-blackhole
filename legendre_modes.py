"""Reconstruct the axial electric potential from matched Legendre modes.

This is a second calculation, for studying the original convergence problem.
Use kerr_charge.potential for routine contour maps. No SciPy required.

Notation: x = r-M, y = b-M, k^2 = M^2-a^2, mu = cos(theta).
The two angular kernels are C = M + (xy-k^2 mu)/R and D = (x-y mu)/R.
The series below computes their coefficients without evaluating R or V.
The acceleration step sums elementary model series for the large-l tail.

See the accompanying notes and the representation formula in Bini, Geralico
& Ruffini, arXiv:gr-qc/0609041, eq. (34). For Kerr, apply the identity to
x/k and y/k. The reconstructed D modes follow from dD/dmu = -dC/dr.
"""
import math
import operator

import numpy as np
from numpy.polynomial.legendre import legval, legder

from kerr_charge import _parameters


def _count(n):
    n = operator.index(n)
    if n < 0:
        raise ValueError("The highest degree must be nonnegative.")
    return n


def _outer_ratios(k, Y, n, gap):
    """s_l = Q_l(Y/k) / (k Q_{l-1}(Y/k)), via backward recurrence.

    Return the ratios and Q_0(Y/k)/k. In the extremal limit k = 0,
    use the finite limit of the scaled recurrence. The unscaled Q_l
    themselves are never needed. gap = r_> - r_+ is strictly positive.
    """
    s = np.zeros(n + 2)
    if k == 0.0:
        ell = np.arange(1, n+1)
        s[1:n+1] = ell / ((2*ell+1)*Y)
        return s, 1/Y
    w0 = math.log1p(2*k / gap) / (2*k)
    eta = math.asinh(math.sqrt(gap*(Y+k)) / k)
    if eta * (n+1) < 1.0:
        # Extremely close to the horizon, the two solutions have not yet
        # separated exponentially at any requested degree. This avoids
        # taking an arbitrarily long tail in the backward recurrence.
        s[1] = (Y - 1/w0) / k**2
        for ell in range(1, n):
            s[ell+1] = ((2*ell+1)*Y - ell/s[ell]) / ((ell+1)*k**2)
    else:
        # Push the arbitrary zero seed well past the wanted range.
        # Error decreases roughly as exp(-2 * padding * eta).
        padding = max(12, math.ceil(24 / eta))
        ratio = 0.
        for ell in range(n + padding, 0, -1):
            ratio = ell / ((2*ell+1)*Y - (ell+1)*k*k*ratio)
            if ell <= n:
                s[ell] = ratio
    return s, w0


def radial_modes(r, L=32, *, a=0., b=4., M=1., side='outer'):
    """Coefficients c_l of C, their r derivatives, and coefficients d_l of D.

    Scalar r >= r_+. At r=b, side='inner' or 'outer' chooses the derivative
    limit. Both c_l and d_l agree across b, while c'_l has jump -(2l+1).
    c_0=min(r,b). For l>=1, c_l=G_l(min(r,b))*F_l(max(r,b)) in Eqs. 17-18
    of Cohen et al. (1974). Their field variable is NOT the electric potential.
    """
    L = _count(L)
    rp = _parameters(M, a, b, 1.)
    r = float(r)
    if not math.isfinite(r) or r < rp or side not in ('inner', 'outer'):
        raise ValueError("Use finite r >= r_+ and side='inner' or 'outer'.")
    inner = r < b or (r == b and side == 'inner')
    small, big = min(r, b), max(r, b)
    k = math.sqrt((M-a)*(M+a))
    X, Y = small-M, big-M
    delta = (small-rp) * (X+k)
    s, w = _outer_ratios(k, Y, L+1, big-rp)
    c, cp = np.empty(L+2), np.empty(L+2)
    c[0], cp[0] = small, float(inner)
    # p_l = k P_l(X/k)/P_{l-1}(X/k). Recur on p_l-X for accuracy at r_+.
    # w = P_{l-1}(X/k) Q_{l-1}(Y/k)/k stays small even at high degrees.
    shift = 0.0
    for ell in range(1, L+2):
        p = X + shift
        gp = ell * (delta + X*shift)       # l (X p_l - k^2)
        fq = ell * (1.0 - Y*s[ell])        # l (1 - Y s_l)
        scale = (2*ell+1)*w
        c[ell] = scale * gp * fq / (ell*(ell+1))
        cp[ell] = scale * (p*fq if inner else -gp*s[ell])
        w *= p*s[ell]
        shift = gp / ((ell+1)*p) if p else 0.

    # Integrate -C_r from mu=-1 (where D=1), then group LIKE angular
    # degrees before truncating. The coefficient at L needs c'_{L+1}.
    h = cp / (2*np.arange(L+2)+1)
    d = h[1:].copy()
    d[0] += 1.0 - cp[0]
    d[1:] -= h[:L]
    return c[:L+1], cp[:L+1], d


def _model_columns(t, L):
    """Legendre coefficients of W^(-1/2), W^(1/2), W^(3/2) through L.

    W = 1 - 2t mu + t^2. The generating function gives the first column
    exactly. Multiplication by W mixes only adjacent Legendre degrees.
    Two spare modes prevent any loss at the top of the requested range.
    """
    ell = np.arange(L+3)
    f = t**ell
    modes = [f[:L+1]]
    for _ in range(2):
        j = ell[:len(f)-1]
        mu_times_f = (j+1)/(2*j+3)*f[1:]
        mu_times_f[1:] += j[1:]/(2*j[1:]-1)*f[:-2]
        f = (1+t*t)*f[:-1] - 2*t*mu_times_f
        modes.append(f[:L+1])
    return np.column_stack(modes)


def _resum(c, d, r, theta, a, b, M, method):
    """Subtract a short tail model, sum the residual and add the model back."""
    L = len(c)-1
    mu = np.cos(theta)
    k2 = (M-a)*(M+a)
    k = math.sqrt(k2)
    rp = M+k
    x, y = r-M, b-M
    sr = math.sqrt((r-rp)*(x+k))
    sb = math.sqrt((b-rp)*(y+k))
    S = sr*sb
    t = min(x+sr, y+sb) / max(x+sr, y+sb)
    # Away from the matching sphere the original series already falls off
    # geometrically. At the horizon the solution has only low angular modes.
    if method == 'raw' or S == 0 or t**(L+1) < 1.e-16:
        return legval(mu, c), legval(mu, d)
    root = np.hypot(1-t, 2*math.sqrt(t)*np.sin(.5*theta))
    root = np.where(root > 0, root, np.nan)
    modes = _model_columns(t, L)
    if method == 'fit':
        # Fit only the computed coefficients. No samples of the exact V,
        # C or D are used. Spacing the three nodes improves conditioning.
        idx = L - np.arange(3)*max(1, L//8)
        design = modes[idx]
        # Remove the common exponential and scale columns before solving.
        scale = t**idx[:, None]
        design = design / scale
        size = np.max(abs(design), axis=0)
        target = np.column_stack((c[idx], d[idx])) / scale
        coeff = np.linalg.solve(design/size, target) / size[:, None]
    else:
        # Optional analytic two-term model, from expanding at W = 0.
        # Its asymptotics are not uniform for b approaching the horizon.
        lam = k2/(4*t*S)
        dstar = (r-b) - y*(1-t)**2/(2*t)
        c0 = math.sqrt(t*S)
        c1 = 1.5*lam*c0
        d0 = math.sqrt(t/S)*dstar
        d1 = math.sqrt(t/S)*(y/(2*t) - .5*lam*dstar)
        coeff = np.array([[c0, d0], [c1, d1], [0., 0.]])
    residual = np.column_stack((c, d)) - modes @ coeff

    def evaluate(i):
        p, s, h = coeff[:, i]
        return legval(mu, residual[:, i]) + p/root + s*root + h*root**3

    return evaluate(0), evaluate(1)


def series_potential(r, theta, L=32, *, a=0., b=4., M=1., q=1.,
                     method='fit', side='outer'):
    """V from the series, at one radius and any number of polar angles.

    method='raw' applies the plain sharp cutoff through degree L.
    method='fit' (default, L>=6) fits three elementary model series to high
    degrees. 'local' uses two terms from the analytic singular expansion.
    The latter can be inaccurate if b is extremely close to the horizon.
    All are approximations. Check convergence with L, especially close
    to the pole or horizon. Prefer the closed solution for production maps.
    """
    L = _count(L)
    _parameters(M, a, b, q)
    if method not in ('raw', 'local', 'fit'):
        raise ValueError("method must be 'raw', 'local' or 'fit'.")
    if method == 'fit' and L < 6:
        raise ValueError("The fitted tail needs L >= 6.")
    r = float(r)
    theta = np.asarray(theta, dtype=float)
    if np.any((theta < 0) | (theta > np.pi)):
        raise ValueError("theta must lie between 0 and pi.")
    mu = np.cos(theta)
    c, _, d = radial_modes(r, L, a=a, b=b, M=M, side=side)
    C, D = _resum(c, d, r, theta, a, b, M, method)
    V = q*((b*r+a*a*mu)*C + a*a*(r-b*mu)*D) / ((b*b+a*a)*(r*r+a*a*mu*mu))
    return np.where((r == b) & (theta == 0.), np.nan, V)


def teukolsky_psi(r, theta, L=48, *, a=0., b=4., M=1., q=1.):
    """The actual Eq. (28) series for psi = phi_2 / rho^2, off r=b.

    Angular differentiation amplifies truncation error. At r=b a raw
    differentiated series need not converge pointwise. Use the smooth
    expression in Léauté (2.5) there, except at the singularity.
    """
    if float(r) == b:
        raise ValueError("Use the analytic derivative on the matching sphere.")
    L = _count(L)
    c = radial_modes(r, L, a=a, b=b, M=M)[0]
    theta = np.asarray(theta, dtype=float)
    dC = -np.sin(theta)*legval(np.cos(theta), legder(c))
    return q*dC / (2*np.sqrt(2)*(b+1j*a))


if __name__ == "__main__":
    from kerr_charge import potential
    theta = np.arccos(1/3)
    print("Schwarzschild, b/M=4, cos(theta)=1/3. Absolute error in M V/q")
    print(" r/M     L       raw           local         fit")
    for radius in (3., 3.99, 4., 4.01, 5.):
        ref = potential(radius, theta, a=0.)
        for degree in (8, 16, 32, 64, 128):
            raw = series_potential(radius, theta, degree, method='raw')
            local = series_potential(radius, theta, degree, method='local')
            acc = series_potential(radius, theta, degree)
            print(f"{radius:5.2f}  {degree:4}      {abs(raw-ref):.3e}     "
                  f"{abs(local-ref):.3e}     {abs(acc-ref):.3e}")
