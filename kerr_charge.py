"""Electric equipotentials of an axial point charge outside a neutral Kerr hole.

Quick start (Python 3.10 or newer):
    python -m pip install numpy matplotlib
    python kerr_charge.py
    python kerr_charge.py --spin 0 --radius 4 --output schwarzschild.png
    python kerr_charge.py --spin .95 --radius 3 --explore

The functions take Boyer-Lindquist r and theta (radians). Geometric units
G = c = 1. The CLI uses M = 1 and plots the normalized potential M V/q.
This is a stationary test field with the charge held on the north axis.

Reference: B. Léauté, Ann. Inst. H. Poincaré A 27, 167 (1977), Eqs. 2.13–14
https://www.numdam.org/item/AIHPA_1977__27_2_167_0.pdf#page=7
We use signature (-+++), so the covector is A = -V dt + Aphi dphi.
Léauté uses (+---) and both covector components have the opposite signs.
"""

import argparse
from pathlib import Path

import numpy as np


def horizon(M=1.0, a=0.8):
    """Outer horizon r_+. The spin parameter a has dimensions of length."""
    if not np.isfinite([M, a]).all() or M <= 0 or abs(a) > M:
        raise ValueError("Require M > 0 and |a| <= M.")
    return M + np.sqrt((M - a) * (M + a))


def _parameters(M, a, b, q):
    rp = horizon(M, a)
    if not np.isfinite([q, b]).all() or b <= rp:
        raise ValueError(f"Use finite q and b, with b > r_+ = {rp:.10g}.")
    return rp


def potentials(r, theta, *, a=0.8, b=4.0, M=1.0, q=1.0):
    """Return (V, A_phi), where V = -A_t and V(infinity) = 0.

    r and theta are broadcastable scalars or arrays, with 0 <= theta <= pi.
    b is the source radius. The horizon is evaluated by its exterior limit.
    The interior and the singular point (b,0) are returned as NaN.
    In the Schwarzschild limit a = 0 this is the Copson-Linet potential.
    """
    rp = _parameters(M, a, b, q)
    r = np.asarray(r, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if np.any((theta < 0) | (theta > np.pi)):
        raise ValueError("theta is a polar angle in radians, from 0 to pi.")
    ok = (r >= rp) & np.isfinite(r) & np.isfinite(theta)
    r = np.where((r >= rp) & np.isfinite(r), r, rp)
    mu = np.cos(theta)
    g = 2.0 * np.sin(0.5 * theta)**2       # 1 - mu, accurate near the source
    s2 = np.where(theta == np.pi, 0.0, np.sin(theta)**2)
    k = np.sqrt((M - a) * (M + a))
    delta_b = (b - rp) * (b - M + k)
    B = b*b + a*a
    sigma = r*r + a*a * mu*mu

    # R^2 = H^2 + Delta(b) sin^2(theta) is a sum of nonnegative terms.
    # No branch switch or subtraction of nearly equal squared distances.
    H = (r - b) + (b - M) * g
    R = np.hypot(H, np.sqrt(delta_b) * np.sqrt(s2))
    R = np.where(ok & (R > 0.0), R, np.nan)
    N = (r - rp) * (b - M) + k * (b - rp) + k*k * g
    C = M + N / R
    D = H / R

    # Léauté (2.13), with the same formula on both sides of r = b.
    V = q / (B * sigma) * ((b*r + a*a*mu) * C
                           + a*a * ((r - b) + b*g) * D)
    # (2.14) rearranged using R^2 - H^2 = Delta(b) sin^2(theta).
    Aphi = a * (s2 * V - q / B * (delta_b * s2 / R + M * g * (1 - D)))
    return V, Aphi


def potential(r, theta, *, a=0.8, b=4.0, M=1.0, q=1.0):
    """Electric Killing potential alone. Example: potential(4, np.pi/3)."""
    return potentials(r, theta, a=a, b=b, M=M, q=q)[0]


def meridian(x, z, *, a=0.8, b=4.0, M=1.0, q=1.0):
    """Coordinates x = +/-r sin(theta), z = r cos(theta), not proper distances."""
    return potential(np.hypot(x, z), np.arctan2(np.abs(x), z),
                     a=a, b=b, M=M, q=q)


def contour_levels(b):
    """Dimensionless levels of M V/q for M = 1, denser near the horizon value."""
    return np.array([.34, .40, .48, .56, .62, .70, .80, .88, .94, .98,
                     1.04, 1.12, 1.28, 1.44, 1.60, 1.92, 2.40, 3., 4., 6.]) / b


def draw_map(ax, a=.8, b=4.0, *, samples=851, extent=None, levels=None,
             show_labels=True, show_key=True, show_boundary=True):
    """Draw a single grid on the supplied Matplotlib axes. Returns the contours.

    Uses dimensionless M = q = 1. The paper's test-field normalization is linear
    in q, so this is a plot of M V/q for ANY nonzero test charge.
    """
    import matplotlib as mpl
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D

    rp = _parameters(1., a, b, 1.)
    extent = float(extent) if extent is not None else max(1.55*b, 4.1)
    if extent <= b or samples < 101:
        raise ValueError("Use extent > b and at least 101 samples.")
    levels = contour_levels(b) if levels is None else np.asarray(levels)
    if len(levels) < 2 or np.any(levels <= 0) or np.any(np.diff(levels) <= 0):
        raise ValueError("Use at least two strictly increasing positive levels.")
    t = np.linspace(-extent, extent, samples)
    v = meridian(t[None, :], t[:, None], a=a, b=b)
    # Only the hole and, when sampled exactly, the true point source are masked.
    # A single call uses identical levels on the inner and outer domains.
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'axial', ['#f3f8fb', '#cce8ef', '#77c4c1', '#218787', '#15556c', '#112a46'])
    norm = mpl.colors.LogNorm(levels[0], levels[-1], clip=True)
    ax.set_facecolor('#f4f9fc')
    edge = extent + (t[1] - t[0])/2
    ax.imshow(v, extent=(-edge, edge, -edge, edge), origin='lower',
              interpolation='bilinear', cmap=cmap, norm=norm, zorder=0)
    colors = ['#235573' if norm(lv) < .49 else '#f4fffc' for lv in levels]
    lines = ax.contour(t, t, v, levels=levels, colors=colors, linewidths=.88,
                       zorder=2, corner_mask=True)
    if show_labels:
        # Pick one label per selected level. Keep text inside the visible map.
        targets = [(.55, -.75), (-.55, -.37), (.43, .28), (-.21, .44), (.02, .83)]
        used = []
        for index, target in zip((3, 6, 7, 12, 15), targets):
            if index >= len(levels):
                break
            paths = [vtx for vtx in lines.allsegs[index] if len(vtx) >= 25]
            if not paths:
                continue
            xy = np.vstack(paths)
            rad = np.hypot(xy[:, 0], xy[:, 1])
            keep = ((np.max(abs(xy), axis=1) < .89*extent) &
                    (rad > rp+.08*extent) & (abs(rad-b) > .08*extent))
            for prev in used:
                keep &= np.linalg.norm(xy - prev, axis=1) > .16*extent
            xy = xy[keep]
            if len(xy):
                point = xy[np.argmin(np.sum((xy - np.array(target)*extent)**2, axis=1))]
                used.append(point)
                ax.clabel(lines, levels=[levels[index]], manual=[point], inline=True,
                          inline_spacing=3, fontsize=9, fmt=lambda lv: f'{lv:.3g}')
    if show_boundary:
        ax.add_patch(Circle((0, 0), b, fill=False, ec='#b54c16', lw=1.6,
                            linestyle=(0, (4, 3)), zorder=3))
    ax.add_patch(Circle((0, 0), rp, fc='#10243a', ec='#10243a', lw=1.5, zorder=4))
    if rp/extent > .126:
        ax.text(0, 0, 'Horizon\n' + rf'$r_+ = {rp:.2f}\,M$', color='white',
                ha='center', va='center', linespacing=1.4, fontsize=9, zorder=5)
    ax.plot(0, b, 'o', ms=10, mfc='#ef7c32', mec='white', mew=1.4, zorder=6)
    if show_key:
        items = [Line2D([], [], marker='o', ls='', ms=7, color='#e0641a',
                        label=r'Point charge $q$')]
        if show_boundary:
            items.append(Line2D([], [], color='#b54c16', lw=1.6, ls='--',
                                label=r'Source radius $r=b$'))
        items.append(Line2D([], [], color='#235573', lw=1.3, label=r'Constant $M V/q$'))
        ax.legend(handles=items, frameon=False, ncol=len(items), fontsize=9,
                  loc='upper center', bbox_to_anchor=(.5, -.115), handlelength=1.8)
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect='equal',
           xlabel=r'$x/M$', ylabel=r'$z/M$')
    for spine in ax.spines.values():
        spine.set_color('#9fb7c2')
    ax.tick_params(colors='#364d61', length=3)
    return lines


def make_figure(a=.8, b=4., *, samples=851, explore=False):
    """Create a printable map, optionally with live sliders."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7.4, 9.25 if explore else 8.15), facecolor='white')
    ax = fig.add_axes([.11, .27 if explore else .145, .82, .65 if explore else .74])
    fig.text(.52, .964, 'Equipotentials of an axial charge', ha='center',
             fontsize=16, weight='bold', color='#10243a')
    subtitle = fig.text(.52, .927 if not explore else .936, '', ha='center',
                        fontsize=10.5, color='#34536a')

    def refresh(spin, radius):
        ax.clear()
        draw_map(ax, spin, radius, samples=samples)
        tag = 'Kerr' if spin else 'Schwarzschild'
        subtitle.set_text(rf'{tag}   $a/M={spin:.2f}$     $b/M={radius:.2f}$'
                          r'     $V=-A_t$     $V(\infty)=0$')
        fig.canvas.draw_idle()

    refresh(a, b)
    if explore:
        from matplotlib.widgets import Slider
        spin_slider = Slider(fig.add_axes([.20, .102, .60, .023]), 'a/M', 0, 1,
                             valinit=abs(a), valstep=.01, color='#218787')
        gap_slider = Slider(fig.add_axes([.20, .051, .60, .023]), r'$(b-r_+)/M$',
                            .01, max(7., b - 1.), valinit=b - horizon(a=a),
                            valfmt='%.3f', color='#c55e21')

        def change(_):
            spin = spin_slider.val
            refresh(spin, horizon(a=spin) + gap_slider.val)

        spin_slider.on_changed(change)
        gap_slider.on_changed(change)
        fig.kerr_controls = (spin_slider, gap_slider)  # keep widgets alive
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--spin', type=float, default=.8, help='a/M in [-1,1]')
    parser.add_argument('--radius', type=float, default=4., help='b/M, outside r_+')
    parser.add_argument('--samples', type=int, help='grid width (default 851, live 451)')
    parser.add_argument('--output', type=Path, default=Path('equipotentials.png'))
    parser.add_argument('--explore', action='store_true', help='open interactive sliders')
    args = parser.parse_args()
    try:
        rp = _parameters(1., args.spin, args.radius, 1.)
        if args.explore and args.radius < rp + .01:
            parser.error('Use b/M >= r_+/M + 0.01 with the live sliders.')
        import matplotlib
        if not args.explore:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        n = args.samples if args.samples is not None else (451 if args.explore else 851)
        fig = make_figure(args.spin, args.radius, samples=n, explore=args.explore)
        if args.explore:
            plt.show()
        else:
            fig.savefig(args.output, dpi=220, bbox_inches='tight', pad_inches=.20)
            print(f'Wrote {args.output.resolve()}')
        plt.close(fig)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
