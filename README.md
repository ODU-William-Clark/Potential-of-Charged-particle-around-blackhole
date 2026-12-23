# Potential of Charged particle around blackhole

What happens where the inner and outer solutions for the electric potential meet? This project plots a point charge held still outside a **neutral Schwarzschild black hole**. It compares the exact solution with a Legendre series, then extends the calculation to a charge on the rotation axis of a neutral Kerr black hole.

[View the notebook](start_here.ipynb) · [Read the derivation (PDF)](schwarzschild_notes.pdf) · [Browse the plots](figures/) · [Download the project (ZIP)](https://github.com/ODU-William-Clark/Potential-of-Charged-particle-around-blackhole/archive/refs/heads/main.zip)

**Try it without Python.** Extract the ZIP and open [explorer.html](explorer.html) in a browser. Move the charge and choose the angle where a contour crosses its radius. The explorer works offline.

![Schwarzschild equipotentials for a charge held at 4M. The highlighted contour crosses the dashed source circle at both white markers.](figures/schwarzschild.png)

The orange dot is the charge. The dashed circle marks its radius **b = 4M**, and the horizon is at **2M**. The green contour crosses the circle smoothly at both white markers, where **MV/q = 9/40**. The potential vanishes at infinity. The axes show ±r sin θ and r cos θ in units of M.

## Make the plot

With Python 3.10 or newer, run these commands in a terminal in the project folder.

    python -m pip install -r requirements.txt
    python schwarzschild.py
    python schwarzschild.py --explore

The first plotting command writes a PNG in the current folder. The second opens a slider in a graphical Python environment. On Windows you can also use the Python launcher, `py`, in place of `python`.

To move the charge closer, try

    python schwarzschild.py --radius 2.5 --output closer.png

For an editable walkthrough, open [start_here.ipynb](start_here.ipynb) in Jupyter or VS Code from the project folder. The notebook includes its example output. The scripts run without Jupyter.

### Use just the formula

The file **schwarzschild.py** works by itself. Only NumPy is needed to import its functions. They expect polar angles in radians.

    import numpy as np
    from schwarzschild import potential, contour

    theta = np.arccos(1/3)
    print(potential(np.array([3.9999, 4, 4.0001]), theta))
    x, z = contour(0.225, b=4)

Expect approximately 0.225002925, 0.225000000 and 0.224997075. The sampled right half of the 0.225 contour contains the point (8√2/3, 4/3). Reflect x to see the left half. `contour` and the command line use distances divided by M. `potential` also accepts general M, q and b in geometric units and returns V. The limiting horizon potential is q/b. The particle and the region inside the horizon are masked.

## Reproduce the matching problem

The left plot shows the ripples that appear when the Legendre series stops at degree 32. The right plot adds an estimate of the omitted terms. Both plots use the same grid and contour levels. The radial cut below them compares the two calculations with the exact potential.

![Spurious ripples along the source radius disappear after summing a fitted tail. The corrected radial cut follows the exact curve.](figures/schwarzschild_matching.png)

    python compare.py
    python legendre_modes.py
    python verify.py

* **compare.py** uses the same levels and mesh for both plots and adds a radial cut. Set `--degree 16` or `--degree 64` to change the truncation. The default is 32.
* **legendre_modes.py** reconstructs the potential without sampling the exact answer. Its `series_potential` function accepts one radius, one or more angles and a maximum degree. For example, `series_potential(4, theta, 32, method="raw")` gives about 0.24361037 at the marked point. Change `"raw"` to `"fit"` to recover 0.225 to the displayed precision. The optional `"local"` method subtracts two known singular terms. Both accelerated methods are numerical approximations. Compare several cutoffs with the exact formula near the charge or horizon.
* **verify.py** checks the contour coordinates, derivative limits, radial jumps, Gauss flux, far field, horizon potential and vacuum Maxwell equations. It includes an intentionally unstable forward calculation of Q for comparison. [checks.txt](checks.txt) records a run. A change in platform or elementary function rounding can change that unstable example considerably.

### Why the seam can appear

1. Use orthogonality in the polar angle. The radial pair is fixed by regularity at the horizon, decay at infinity and the point-source jump. The scalar monopole is q/max(r,b). Double-counting it or dropping it changes the boundary values.
2. Use the real radial argument (r−M)/M for Schwarzschild and the real decaying Q branch. For x > 1, Q₀(x) = ½ log((x+1)/(x−1)). A forward recurrence can pick up the rapidly growing P solution through round-off.
3. Even a stable partial sum can develop a kink. Its derivative jump is spread out in angle. At the matching radius high degrees matter. At the antipode ordinary partial sums can alternate indefinitely. The fitted method analytically sums a model for the missing terms. For plotting, use the closed form.
4. A genuine value discontinuity at a fixed cutoff suggests a different error. Check the ordered product of the radial functions, the 1/M factor in the radial derivative, shared contour levels, the monopole and the treatment of samples exactly at r=b. Equal radial arguments must not activate both branches twice.

## Optional rotation

[Kerr equipotentials](figures/kerr.png) · [Kerr series comparison](figures/kerr_matching.png)

    python kerr_charge.py --spin 0.8 --radius 4 --output kerr.png
    python kerr_charge.py --spin 0.8 --radius 4 --explore
    python compare.py --spin 0.8 --radius 4 --output kerr_matching.png

**kerr_charge.py** defaults to the illustrative rotating case with a/M = 0.8. `--spin 0` recovers Schwarzschild. For this extension the charge lies on the rotation axis and the hole remains neutral. The plot is the stationary electric potential −A_t. Its companion A_phi is needed to test the rotating horizon. The live slider adjusts the gap between b and the horizon. `compare.py` and `legendre_modes.py` default to zero spin.

The calculation neglects backreaction, motion of the particle and any pre-existing charge or imposed field on the hole. The point singularity is never softened. At very small source–horizon separation a plotted marker can exceed the visible separation, and floating-point precision limits evaluation extremely close to the singularity.

## References

The starting point is [Cohen and Wald (1971)](https://doi.org/10.1063/1.1665812). The [derivation](schwarzschild_notes.pdf) includes a guide to the relevant equations in each paper.

* [Linet (1976)](https://doi.org/10.1088/0305-4470/9/7/010) gives the correction to the Schwarzschild potential.
* [Bini, Geralico and Ruffini, equations (32)–(36)](https://arxiv.org/pdf/gr-qc/0609041#page=7) give the Schwarzschild series, identity and closed form.
* [Cohen, Kegeles, Vishveshwara and Wald (1974)](https://doi.org/10.1016/0003-4916%2874%2990127-4) treat the matching problem for an axial charge in Kerr spacetime.
* [Léauté, equations (2.13) and (2.14)](https://www.numdam.org/item/AIHPA_1977__27_2_167_0.pdf#page=7) give the axial Kerr four-potential in the opposite signature.
* [NIST DLMF on Q](https://dlmf.nist.gov/14.7#E7), [recurrences](https://dlmf.nist.gov/3.6) and [the generating function](https://dlmf.nist.gov/18.12#E11) cover the numerical identities used here.
