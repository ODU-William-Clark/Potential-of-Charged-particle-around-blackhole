"""Recreate the matched and truncated maps, with one common set of levels.

    python compare.py
    python compare.py --spin 0 --radius 4 --degree 24 --output zero_spin.png

Near the charge, or when it is extremely near the horizon, use the exact
potential in kerr_charge.py as the reference for convergence studies.
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from kerr_charge import horizon, potential
from legendre_modes import series_potential

NAVY, BLUE, TURQ, ORANGE, SLATE = '#102d44', '#21597b', '#06786f', '#be4b13', '#465e73'


def polar_grids(a, b, L, outer, samples):
    """Put r=b on the radial grid once. Avoid the singularity by staggering theta."""
    rp = horizon(a=a)
    t = (np.arange(2*samples) + .5) * np.pi/samples
    th = np.minimum(t, 2*np.pi-t)
    # Evaluate only one side of the axis. Mirror it, then close the seam.
    one = th[:samples]
    n = max(60, int(samples*(b-rp)/(outer-rp)))
    radii = np.r_[np.linspace(rp, b, n+1)[:-1],
                  np.linspace(b, outer, max(60, samples-n)+1)]
    raw = np.array([series_potential(r, one, L, a=a, b=b, method='raw')
                    for r in radii])
    fit = np.array([series_potential(r, one, L, a=a, b=b) for r in radii])
    theta = np.r_[t, t[0]+2*np.pi]
    xx, zz = radii[:, None]*np.sin(theta), radii[:, None]*np.cos(theta)

    def mirror(field):
        return np.column_stack([field, field[:, ::-1], field[:, :1]])

    return xx, zz, mirror(raw), mirror(fit)


def comparison(a=0., b=4., L=32, samples=480):
    rp = horizon(a=a)
    if b <= rp or L < 6:
        raise ValueError("Need b outside the horizon, L >= 6.")
    limit = 1.37*b
    xx, zz, raw, fit = polar_grids(a, b, L, limit*np.sqrt(2)*1.015, samples)
    levels = np.array([.40, .48, .56, .60, .65, .70, .75, .80, .85, .90,
                       .95, 1.04, 1.16, 1.32, 1.56, 1.88, 2.4, 3.2, 4.8])/b
    fig = plt.figure(figsize=(11, 9.25), facecolor='white')
    fig.text(.061, .926, 'Why a smooth potential can look broken',
             fontsize=22, color=NAVY, weight='bold')
    name = 'Schwarzschild' if a == 0. else rf'Kerr   $a/M={a:.2f}$'
    fig.text(.062, .884, name + rf'      $b/M={b:.2f}$      $L={L}$'
             '      Same contour values and coordinate scales',
             fontsize=12, color=SLATE)

    axes = [fig.add_axes([left, .305, .414, .493]) for left in (.068, .556)]
    theta = np.arccos(1/3)
    titles = ['Direct partial sum', 'Sum with the fitted tail']
    for i, (ax, values, title) in enumerate(zip(axes, (raw, fit), titles)):
        ax.set_facecolor('#f4f8fa')
        ax.set_title(title, color=NAVY, loc='left', pad=9, fontsize=14, weight='bold')
        ax.contour(xx, zz, values, levels=levels, linewidths=.99,
                   colors=BLUE if i == 0 else TURQ, zorder=2)
        # Mark the sphere on which the two branches are matched.
        ax.add_patch(Circle((0, 0), b, fill=False, ec=ORANGE,
                            lw=1.5, linestyle=(0, (4, 3)), zorder=3))
        ax.add_patch(Circle((0, 0), rp, fc=NAVY, ec=NAVY, lw=.8, zorder=4))
        ax.plot(0, b, 'o', ms=8.5, mfc='#e76520', mec='white', mew=1.1, zorder=5)
        if rp > .17*limit:
            ax.text(0, 0, 'Horizon', color='white', ha='center', va='center',
                    fontsize=10.5, zorder=6)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect='equal',
               xlabel=r'$x/M$', ylabel=r'$z/M$')
        ax.yaxis.set_label_coords(-.08, .5)
        ax.tick_params(colors=SLATE, labelsize=9, length=3, pad=3)
        for spine in ax.spines.values():
            spine.set_color('#aac1cc')
        rad = np.array([max(rp, b*.8), 1.2*b])
        ax.plot(rad*np.sin(theta), rad*np.cos(theta), color='white', lw=3, zorder=5)
        ax.plot(rad*np.sin(theta), rad*np.cos(theta), color=NAVY, lw=1.25, zorder=6)
        ax.plot(b*np.sin(theta), b*np.cos(theta), marker='o', color=NAVY, ms=5.8,
                mec='white', mew=1., zorder=7)

    ax = fig.add_axes([.09, .076, .879, .125])
    left, right = max(rp, b*.8), b*1.2
    r = np.sort(np.unique(np.r_[np.linspace(left, right, 397), b]))
    v_raw = [series_potential(t, theta, L, a=a, b=b, method='raw') for t in r]
    ref = potential(r, theta, a=a, b=b)
    sample = np.sort(np.unique(np.r_[np.linspace(left, right, 17), b]))
    v_fit = [series_potential(t, theta, L, a=a, b=b) for t in sample]
    ax.grid(axis='y', color='#d6e1e8', lw=.7)
    ax.axvline(b, color=ORANGE, lw=1.5, dashes=(4, 3))
    ax.plot(r, v_raw, color=BLUE, lw=1.7, ls=(0, (3, 2)))
    ax.plot(r, ref, color=NAVY, lw=1.8)
    ax.plot(sample, v_fit, ls='', marker='o', ms=5.6, mfc='white', mec=TURQ, mew=1.4)
    pad = .01*(right-left)
    ax.set(xlim=(left-pad, right+pad), xlabel=r'$r/M$', ylabel=r'$M V/q$')
    ax.set_title(r'Radial cut at $\cos\theta=1/3$', color=NAVY, loc='left',
                 pad=8, fontsize=12.2, weight='bold')
    items = [Line2D([], [], color=BLUE, ls='--', label='Direct'),
             Line2D([], [], color=NAVY, label='Exact'),
             Line2D([], [], ls='', marker='o', mec=TURQ, mfc='white', mew=1.5,
                    markersize=5.6, label='Fitted'),
             Line2D([], [], color=ORANGE, ls='--', label=r'$r=b$')]
    ax.legend(handles=items, ncol=4, loc='lower right', bbox_to_anchor=(1.01, 1.015),
              borderaxespad=0, handlelength=2.1, fontsize=10, frameon=False,
              handletextpad=.55, columnspacing=1.65)
    ax.tick_params(colors=SLATE, labelsize=9.5, length=3)
    ax.spines[['right', 'top']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#aac1cc')
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--spin', type=float, default=0.)
    parser.add_argument('--radius', type=float, default=4.)
    parser.add_argument('--degree', type=int, default=32)
    parser.add_argument('--output', type=Path, default=Path('matching.png'))
    args = parser.parse_args()
    plt.switch_backend('Agg')
    plate = comparison(args.spin, args.radius, args.degree)
    plate.savefig(args.output, dpi=215, bbox_inches='tight', pad_inches=.25)
    plt.close(plate)
    print(f'Wrote {args.output.resolve()}')
