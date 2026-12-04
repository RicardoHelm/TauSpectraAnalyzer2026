"""
Thin layer between the GUI and the pleps library (pleps.py, unchanged copy).

- loads spectra / header files with the library and captures its console output
- turns the values entered in the GUI into pleps.fit_settings and runs pleps.fit
No Qt in here, so it can be tested without the GUI (dev/test_fit.py).
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np

import pleps

ANSI = re.compile(r"\x1b\[[0-9;]*m")
IRF_KEYS = ("fwhms", "amps", "shifts")


class PlepsError(Exception):
    """Error from the library, with the console output it printed until then."""

    def __init__(self, message: str, log: str = ""):
        super().__init__(message)
        self.log = log


def run_captured(func, *args, **kwargs):
    """Call func and return (result, printed text). Errors become PlepsError.
    Numpy/scipy warnings (e.g. overflow while the fit explores parameters) go
    into the text instead of the console, once per message."""
    buf = io.StringIO()

    def text():
        out = ANSI.sub("", buf.getvalue())
        seen = list(dict.fromkeys(f"Warning: {w.message}" for w in caught))
        return out + ("\n".join(seen) + "\n" if seen else "")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with contextlib.redirect_stdout(buf):
                result = func(*args, **kwargs)
        except PlepsError:
            raise
        except Exception as exc:
            raise PlepsError(f"{type(exc).__name__}: {exc}", text()) from exc
    return result, text()


def _split(path: str):
    """pleps joins path + file name as strings, so the folder needs a trailing separator."""
    folder, name = os.path.split(os.path.abspath(path))
    return name, folder + os.sep


def load_spectrum(path: str):
    return run_captured(pleps.spectrum, *_split(path))


def load_header(path: str):
    return run_captured(pleps.resfunction, *_split(path))


HEADER_RE = re.compile(r"^header[_\- ]?(\d+(?:\.\d+)?)\.dat$", re.IGNORECASE)


def find_header(folders, energy: float):
    """First header file in folders whose name carries the given energy
    (header11.00.dat, header_11.0.dat, header11.dat, ...)."""
    for folder in folders:
        if not folder or not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            m = HEADER_RE.match(name)
            if m and np.isclose(float(m.group(1)), energy, atol=1e-6):
                return os.path.join(folder, name)
    return None


def start_channel(spect, fraction: float) -> int:
    """Same rule as pleps.fit: first channel left of the peak at or below fraction * peak."""
    i = int(np.argmax(spect))
    threshold = fraction * spect[i]
    while i > 0 and spect[i] > threshold:
        i -= 1
    return i


@dataclass
class Component:
    lifetime: float                     # ps (start value, or the value if fixed)
    fix_lifetime: bool = False
    intensity: float | None = None      # % if the intensity is fixed, else None


@dataclass
class IrfGaussian:
    fwhm: float                         # ps
    weight: float                       # %
    shift: float = 0.0                  # ps
    free: dict = field(default_factory=lambda: {k: False for k in IRF_KEYS})


@dataclass
class FitRequest:
    components: list
    gaussians: list
    start_fraction: float = 0.5
    stop_channel: int = 0
    exclusions: list = field(default_factory=list)   # [(first, last), ...] channels
    background: float = 1.0
    fix_background: bool = False
    fixed_t0: float | None = None


def build_settings(req: FitRequest, spectrum):
    """Returns (pleps.fit_settings, pleps.resfunction, component order).

    pleps numbers components with fixed lifetimes first, then free ones;
    order[k] is the index in req.components of pleps component k+1."""
    if not req.components:
        raise PlepsError("Add at least one lifetime component.")
    if any(not (c.lifetime > 0) for c in req.components):
        raise PlepsError("Lifetimes must be positive.")
    n_ch = len(spectrum.spect)
    if not 0 < req.start_fraction <= 1:
        raise PlepsError("Start fraction must be between 0 and 1.")
    start = start_channel(spectrum.spect, req.start_fraction)
    if not start < req.stop_channel < n_ch:
        raise PlepsError(f"Stop channel must lie between the start channel ({start}) and {n_ch - 1}.")

    order = ([i for i, c in enumerate(req.components) if c.fix_lifetime]
             + [i for i, c in enumerate(req.components) if not c.fix_lifetime])
    fixed = [req.components[i].lifetime for i in order if req.components[i].fix_lifetime]
    free = [req.components[i].lifetime for i in order if not req.components[i].fix_lifetime]
    fixed_int = {k + 1: req.components[i].intensity for k, i in enumerate(order)
                 if req.components[i].intensity is not None}

    exrange = []
    for a, b in sorted(req.exclusions):
        if not start < a < b <= req.stop_channel:
            raise PlepsError(f"Exclusion range {a}-{b} must lie inside the fit range "
                             f"({start + 1}-{req.stop_channel}).")
        exrange += [int(a), int(b)]

    if not req.gaussians:
        raise PlepsError("The resolution function needs at least one Gaussian.")
    fwhms = np.array([g.fwhm for g in req.gaussians], float)
    amps = np.array([g.weight for g in req.gaussians], float)
    shifts = np.array([g.shift for g in req.gaussians], float)
    if abs(amps.sum() - 100) > 0.5:
        raise PlepsError(f"IRF weights sum to {amps.sum():.3f} %, they must sum to 100 %.")
    amps = amps * 100 / amps.sum()
    fit_irf = {k: [j + 1 for j, g in enumerate(req.gaussians) if g.free[k]] for k in IRF_KEYS}
    fit_irf = {k: v for k, v in fit_irf.items() if v}

    def make():
        rf = pleps.resfunction.from_values(spectrum, fwhms, amps, shifts)
        st = pleps.fit_settings(req.start_fraction, int(req.stop_channel), free, fixed=fixed,
                                background=req.background, fix_bg=req.fix_background,
                                exrange=exrange or None, fixed_intensities=fixed_int or None,
                                fit_irf=fit_irf or None, fixed_t0=req.fixed_t0)
        return st, rf

    (settings, resfunc), _ = run_captured(make)
    return settings, resfunc, order


def run_fit(req: FitRequest, spectrum):
    """Run pleps.fit. Returns (fit, console output)."""
    settings, resfunc, _ = build_settings(req, spectrum)
    return run_captured(pleps.fit, settings, spectrum, resfunc)


def results_table(fit):
    """Plain-text table of the fit results, tab separated (pastes into Excel)."""
    rows = [["", "value", "error"],
            ["reduced chi2", f"{fit.chi2:.4f}", ""],
            ["t0 (channel)", f"{fit.result_t0:.3f}", f"{fit.fit_err_t0:.3f}"],
            ["background (counts)", f"{fit.result_bg:.3f}", f"{fit.fit_err_bg:.3f}"],
            ["mean lifetime (ps)", f"{fit.result_mean_lifetime:.2f}", f"{fit.fit_err_mean_lifetime:.2f}"]]
    for i, (t, dt, I, dI) in enumerate(zip(fit.result_lifetimes, fit.fit_err_lt,
                                          fit.result_intensities, fit.fit_err_int), 1):
        rows.append([f"tau{i} (ps)", f"{t:.2f}", f"{dt:.2f}"])
        rows.append([f"I{i} (%)", f"{I:.2f}", f"{dI:.2f}"])
    for j, (w, a, s) in enumerate(zip(fit.result_irf_fwhms, fit.result_irf_amps,
                                      fit.result_irf_shifts), 1):
        rows.append([f"IRF{j} FWHM (ps)", f"{w:.3f}", ""])
        rows.append([f"IRF{j} weight (%)", f"{a:.4f}", ""])
        rows.append([f"IRF{j} shift (ps)", f"{s:.3f}", ""])
    return "\n".join("\t".join(r) for r in rows)
