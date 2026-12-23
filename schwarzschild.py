"""A static point charge outside a neutral, nonrotating black hole.

    python -m pip install numpy matplotlib
    python schwarzschild.py
    python schwarzschild.py --radius 3 --output closer.png
    python schwarzschild.py --explore

Distances are in units of M in the plotting functions. The function potential
also accepts dimensional r,b,M in consistent geometric units. Theta is in
radians, measured from the direction of the charge. Set V(infinity) = 0.
Reference for the potential: https://arxiv.org/pdf/gr-qc/0609041#page=7
See Eqs. (32)-(36). The direct contour inversion below follows by squaring.
"""
import argparse
import numpy as np


def potential(r, theta, *, b=4., M=1., q=1.):
    """Copson-Linet V = -A_t. Returns NaN at the charge or inside r=2M."""
    if not np.isfinite([M, b, q]).all() or M <= 0 or b <= 2*M:
        raise ValueError("Use M > 0, b > 2M and finite charge q.")
    r = np.asarray(r, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if np.any((theta < 0) | (theta > np.pi)):
        raise ValueError("Use a polar angle in radians between 0 and pi.")
    r = np.where((r >= 2*M) & np.isfinite(r), r, np.nan)
    g = 2*np.sin(theta/2)**2                 # 1 - cos(theta)
    H = (r-b) + (b-M)*g
    R = np.hypot(H, np.sqrt(b*(b-2*M))*np.sin(theta))
    N = (r-2*M)*(b-M) + M*(b-2*M) + M*M*g  # (r-M)(b-M) - M^2 cos(theta)
    R = np.where(R == 0, np.nan, R)          # only the point (b,0) is singular
    return q/(r*b) * (M + N/R)


def contour(level, b=4., samples=1201):
    """Trace the right half of a contour, including r=b whenever it crosses.

    Here r,b are measured in M and level is M*V/q. Returns x/M and z/M
    with x = r sin(theta) and z = r cos(theta). Reflect x to get the other
    half. At level=1/b there is also the entire horizon, drawn separately.
    """
    if not np.isfinite([level, b]).all() or level <= 0 or b <= 2 or samples < 3:
        raise ValueError("Require level > 0, b > 2 and samples >= 3.")
    # The endpoints lie on the axis, or on the horizon for level = 1/b.
    t = 1/level
    rmax = .5*(b+t + np.sqrt((b-t)**2 + 4*(b-2)*t))
    rmin = t-b+2 if level < 1/b else b-(b-2)*t/b
    r = rmin + (rmax-rmin)*np.sin(np.linspace(0., np.pi/2, samples))**2
    if rmin < b < rmax:
        r = np.sort(np.append(r, b))
    if level == 1/b:
        # The first point is on the limiting horizon. One floating-point
        # step outward keeps a Cartesian round trip from falling inside.
        r[0] = np.nextafter(2., np.inf)
        g = 1 - (r-1)/(b-1 + np.sqrt(b*(b-2)))
    else:
        # W=N/R, and N^2-R^2 = r(r-2)b(b-2). Use the positive root.
        W = b*r*level - 1
        N = W*np.sqrt(r*(r-2)*b*(b-2)/((W-1)*(W+1)))
        # cos(theta) = (r-1)*(b-1) - N. Rationalize g=1-cos(theta)
        # to preserve small angles even for a distant source.
        A = (r-2)*(b-1)+(b-2)
        g = ((A-W*(r-b))*(A+W*(r-b))) / ((W-1)*(W+1)*(N+A))
        g[0] = 2. if level < 1/b else 0.
    g[-1] = 0.
    g = np.clip(g, 0., 2.)                    # endpoint round-off
    return r*np.sqrt(g*(2-g)), r*(1-g)


def draw(ax, b=4.):
    """One continuous family of levels. A marked contour crosses at cos(theta)=1/3."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle
    from matplotlib import colormaps
    ax.clear()
    navy, teal, rust = '#102a43', '#007468', '#bf4c17'
    mark = float(potential(b, np.arccos(1/3), b=b))
    xm, zm = contour(mark, b)
    top, bottom = max(1.46*b, 1.07*zm[-1]), -1.30*b
    lim = (top-bottom)/2
    ax.set(xlim=(-lim, lim), ylim=(bottom, top), aspect='equal',
           xlabel=r'$x/M$', ylabel=r'$z/M$')
    ax.set_facecolor('#f4f8fa')
    # Plot V itself on a grid for the shaded backdrop. No branch at r=b.
    t = np.linspace(-lim, lim, 575)
    x, z = t[None, :], np.linspace(bottom, top, len(t))[:, None]
    V = potential(np.hypot(x,z), np.arctan2(abs(x), z), b=b)
    pad = .5*(t[1]-t[0])
    ax.imshow(np.log(b*V), origin='lower',
              extent=(-lim-pad,lim+pad,bottom-pad,top+pad),
              cmap='Blues', vmin=np.log(.32), vmax=np.log(4.), alpha=.36)
    levels = np.array([.40,.47,.54,.61,.66,.72,.78,.84,.95,.98,
                       1.04,1.12,1.24,1.40,1.64,2.,2.5,3.3,4.6,7.])/b
    labels = []
    for i, lv in enumerate(levels):
        if abs(lv-mark) < .038/b:
            continue
        xx, zz = contour(lv, b)
        ax.plot(np.r_[-xx[::-1], xx], np.r_[zz[::-1], zz], lw=1., c='#375e7d')
        if i in (2,5,12,15):
            pos = zz[0] if i != 15 else zz[-1]
            if (bottom+.07*b < pos < top-.07*b and abs(pos) > 2+.06*b
                    and abs(abs(pos)-b) > .07*b and abs(pos-zm[0]) > .09*b
                    and abs(pos-zm[-1]) > .09*b):
                labels.append((pos,lv))
    ax.add_patch(Circle((0, 0), b, fill=False, ec=rust, linewidth=1.6,
                        linestyle=(0, (4, 3)), zorder=3))
    for sign in (-1, 1):
        ax.plot(sign*xm, zm, lw=2.5, color=teal, zorder=4)
    placed = []
    for height, lv in labels:
        if any(abs(height-previous) < .11*b for previous in placed):
            continue
        color = np.array(colormaps['Blues'](np.log(b*lv/.32)/np.log(4/.32))[:3])
        bg = .64*np.array([244,248,250])/255 + .36*color
        ax.text(0, height, f'{lv:.3g}', color=navy, fontsize=8.8, zorder=5,
                ha='center', va='center', bbox=dict(fc=bg, ec='none', pad=1.0))
        placed.append(height)
    ax.add_patch(Circle((0, 0), 2., facecolor=navy, edgecolor=navy, zorder=5))
    if b < 10:
        ax.text(0, 0, 'Horizon\n' + r'$r = 2M$', color='white', fontsize=10,
                ha='center', va='center', linespacing=1.35, zorder=6)
    ax.plot(0, b, 'o', ms=10.5, mfc='#e9651b', mec='white', mew=1.4, zorder=8)
    ax.plot(np.array([-1,1])*b*np.sqrt(8)/3, [b/3]*2, 'o', ms=6.6,
            mfc='white', mec=teal, mew=2, zorder=7)
    ax.set_title(rf'Charge at $b={b:.4g}M$     |     $M V/q={mark:.5g}$ at both marked crossings',
                 fontsize=10, color='#344f64', pad=13)
    key = [Line2D([],[],ls='',marker='o',color='#e9651b',label=r'Charge $q$'),
           Line2D([],[],ls='--',color=rust,label=r'$r=b$'),
           Line2D([],[],lw=2.3,color=teal,marker='o',mfc='white',mew=1.5,
                  label=r'$\cos\theta=1/3$ at crossings')]
    ax.legend(handles=key, loc='upper center', ncol=3, frameon=False,
              bbox_to_anchor=(.5,-.11), fontsize=9.5)
    for edge in ax.spines.values():
        edge.set_color('#a4bac7')
    ax.tick_params(colors='#365068', length=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--radius', type=float, default=4., help='source b/M > 2')
    parser.add_argument('--output', default='schwarzschild.png')
    parser.add_argument('--explore', action='store_true', help='move the charge with a slider')
    args = parser.parse_args()
    if not np.isfinite(args.radius) or args.radius <= 2:
        parser.error('The charge must be held outside the horizon, b/M > 2.')
    import matplotlib
    if not args.explore:
        matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig = plt.figure(figsize=(7.4, 9.1 if args.explore else 8.2))
    fig.text(.515,.952,'Schwarzschild equipotentials', ha='center', color='#102a43',
             fontsize=17, weight='bold')
    ax = fig.add_axes([.10, .24 if args.explore else .15, .83, .67 if args.explore else .735])
    draw(ax, args.radius)
    if args.explore:
        from matplotlib.widgets import Slider
        slider = Slider(fig.add_axes([.20,.066,.62,.026]), 'b/M',
                        min(2.01, args.radius), max(9., args.radius),
                        valinit=args.radius, color='#007468')

        def update(value):
            draw(ax, value)
            fig.canvas.draw_idle()

        slider.on_changed(update)
        plt.show()
    else:
        fig.savefig(args.output, dpi=220, bbox_inches='tight', pad_inches=.24)
        print(f'Wrote {args.output}')
    plt.close(fig)


if __name__ == '__main__':
    main()
