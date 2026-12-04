"""
Fits the sample spectrum through fit_runner (no GUI) and checks that the
true values from make_sample_data.py come out again.

    C:/Users/a/anaconda3/python.exe dev/test_fit.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import matplotlib
matplotlib.use("Agg")
import fit_runner as fr  # noqa: E402

import tempfile  # noqa: E402
import make_sample_data as msd  # noqa: E402

DATA = os.path.join(HERE, "sample_data")
# Noise-free copy of the sample spectrum: the fit must give back the true values.
# (With Poisson noise, the sqrt(N) weighting of pleps pulls the 2000 ps component
# low, to about 1750 ps, so the noisy file is no good as an exact check.)
msd.OUT = tempfile.mkdtemp()
spec, _ = fr.load_spectrum(msd.write_spectrum("noise_free", np.round(msd.model())))
header = fr.find_header([DATA], spec.energy)
assert header, "header not found"
rf, _ = fr.load_header(header)
gauss = [fr.IrfGaussian(w, a, s) for w, a, s in zip(rf.fwhms, rf.amps, rf.shifts)]
bg = 20.0   # true background; a fixed background estimated from data biases the long lifetime


def check(name, req):
    """Lifetimes within 2 %, intensities within 3 % (relative) of the truth."""
    fit, log = fr.run_fit(req, spec)
    print(f"--- {name}: chi2 = {fit.chi2:.3f}")
    print(fr.results_table(fit))
    for t, dt, ref in zip(fit.result_lifetimes, fit.fit_err_lt, [145, 400, 2000]):
        assert abs(t - ref) < 0.02 * ref, (name, t, ref)
    for I, dI, ref in zip(fit.result_intensities, fit.fit_err_int, [85, 13, 2]):
        assert abs(I - ref) < 0.03 * ref, (name, I, ref)
    return fit


comps = [fr.Component(150), fr.Component(450), fr.Component(1800)]
check("header IRF, bg fixed", fr.FitRequest(comps, gauss, 0.5, 6000, background=bg, fix_background=True))
check("free bg, exclusion", fr.FitRequest(comps, gauss, 0.5, 6000, exclusions=[(3000, 3100)], background=bg))
# Width of the main Gaussian 10 % off and free. (Freeing all widths and shifts at once
# runs into a local minimum here: the IRF and the lifetimes are strongly correlated.)
free = [fr.IrfGaussian(g.fwhm * (1.1 if j == 0 else 1), g.weight, g.shift,
                       {"fwhms": j == 0, "amps": False, "shifts": False}) for j, g in enumerate(gauss)]
check("IRF width 1 fitted", fr.FitRequest(comps, free, 0.5, 6000, background=bg, fix_background=True))
fixed = [fr.Component(145, True), fr.Component(450), fr.Component(1800, intensity=2.0)]
check("fixed tau1 and I3", fr.FitRequest(fixed, gauss, 0.5, 6000, background=bg, fix_background=True))

try:
    fr.run_fit(fr.FitRequest(comps, gauss, 0.5, 99999), spec)
    raise AssertionError("bad stop channel accepted")
except fr.PlepsError as e:
    print("expected error:", e)
print("\nall checks passed")
