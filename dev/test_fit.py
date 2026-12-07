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
# (With Poisson noise, the sqrt(N) weighting of pleps biases the long component,
# so the noisy file is no good as an exact check.)
msd.OUT = tempfile.mkdtemp()
spec, _ = fr.load_spectrum(msd.write_spectrum("noise_free", np.round(msd.model())))
header = fr.find_header([DATA], spec.energy)
assert header, "header not found"
rf, _ = fr.load_header(header)
gauss = [fr.IrfGaussian(w, a, s) for w, a, s in zip(rf.fwhms, rf.amps, rf.shifts)]
bg = msd.BACKGROUND   # true background; one estimated from data biases the long lifetime
TAU, INT = msd.LIFETIMES, msd.INTENSITIES


def check(name, req):
    """Lifetimes within 2 %, intensities within 3 % (relative) of the truth."""
    fit, log = fr.run_fit(req, spec)
    print(f"--- {name}: chi2 = {fit.chi2:.3f}")
    print(fr.results_table(fit))
    for t, dt, ref in zip(fit.result_lifetimes, fit.fit_err_lt, TAU):
        assert abs(t - ref) < 0.02 * ref, (name, t, ref)
    for I, dI, ref in zip(fit.result_intensities, fit.fit_err_int, INT):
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
fixed = [fr.Component(TAU[0], True), fr.Component(450), fr.Component(1800, intensity=INT[2])]
check("fixed tau1 and I3", fr.FitRequest(fixed, gauss, 0.5, 6000, background=bg, fix_background=True))

try:
    fr.run_fit(fr.FitRequest(comps, gauss, 0.5, 99999), spec)
    raise AssertionError("bad stop channel accepted")
except fr.PlepsError as e:
    print("expected error:", e)
# MePS format: one header line "Name_E keV_T K_N Mio_cw ns", counts in time order
with tempfile.TemporaryDirectory() as tmp:
    mp = os.path.join(tmp, "3_Test-Sample_11.00keV_293.15K_5.0Mio_PALS_01.12.26_10.00.00.dat")
    with open(mp, "w") as f:
        f.write(f"3_Test-Sample_11.00keV_293.15K_5.0Mio_{spec.channel_width:g}ns\n")
        f.write("\n".join(str(int(v)) for v in spec.spect) + "\n")
    m, _ = fr.load_spectrum(mp)
    assert m.format == "MePS" and m.temperature == 293.15 and m.energy == 11.0
    assert np.array_equal(m.spect, spec.spect) and m.peak_channel == spec.peak_channel
    assert m.file_name == os.path.basename(mp) and m.path == tmp + os.sep
    fit, _ = fr.run_fit(fr.FitRequest(comps, gauss, 0.5, 6000, background=bg, fix_background=True), m)
    assert abs(fit.result_lifetimes[0] - TAU[0]) < 3, fit.result_lifetimes
    bad = os.path.join(tmp, "x_Measurement_Parameter.dat")
    with open(bad, "w") as f:
        f.write("Date                         22.11.26\n")
    try:
        fr.load_spectrum(bad)
        raise AssertionError("unknown format accepted")
    except fr.PlepsError as e:
        assert "unknown spectrum format" in str(e)
print("MePS spectrum: same data as the PLEPS file, fit ok")

# plain data: only numbers (text lines at the top, two columns), channel width set by hand
with tempfile.TemporaryDirectory() as tmp:
    pp = os.path.join(tmp, "lab_22Na_sample.txt")
    with open(pp, "w") as f:
        f.write("measured 2026-12-01\nchannel counts\n")
        f.write("\n".join(f"{i}\t{int(v)}" for i, v in enumerate(spec.spect)) + "\n")
    try:
        fr.load_spectrum(pp)
        raise AssertionError("plain data read without settings")
    except fr.PlainDataNeeded:
        pass
    plain = fr.PlainData(True, spec.channel_width * 1000)
    m, _ = fr.load_spectrum(pp, plain)
    assert np.array_equal(m.spect, spec.spect) and np.isnan(m.energy) and m.format.startswith("plain")
    assert fr.find_header([DATA], m.energy) is None and fr.fmt_energy(m.energy) == "unknown energy"
    fit, _ = fr.run_fit(fr.FitRequest(comps, gauss, 0.5, 6000, background=bg, fix_background=True), m)
    assert abs(fit.result_lifetimes[0] - TAU[0]) < 3, fit.result_lifetimes
    rp = os.path.join(tmp, "reversed.dat")                # reversed time order, with energy
    with open(rp, "w") as f:
        f.write("\n".join(str(int(v)) for v in spec.spect[::-1]) + "\n")
    m2, _ = fr.load_spectrum(rp, fr.PlainData(True, 3.0, 11.0, reverse=True))
    assert np.array_equal(m2.spect, spec.spect) and m2.energy == 11.0
print("plain data: read with the channel width set by hand, fit ok")
print("\nall checks passed")
