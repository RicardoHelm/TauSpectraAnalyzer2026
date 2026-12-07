"""
Thin layer between the GUI and the pleps library (pleps.py, unchanged copy).

- loads spectra / header files with the library and captures its console output;
  besides PLEPS .asc files it reads MePS spectra (one header line
  "Name_E keV_T K_N Mio_cw ns", then one count per line) without converting them on disk
- turns the values entered in the GUI into pleps.fit_settings and runs pleps.fit
No Qt in here, so it can be tested without the GUI (dev/test_fit.py).
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import tempfile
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


# MePS (HZDR/ELBE) header line, e.g. "1_MoS2-B1P1_0.50keV_295.15K_10.0Mio_0.003ns":
# sample name (may contain "_"), energy, temperature, counts in millions, channel width
MEPS_RE = re.compile(r"^(?P<name>.+)_(?P<energy>\d+(?:\.\d+)?)keV_(?P<temp>-?\d+(?:\.\d+)?|NAN)K_"
                     r"(?P<counts>\d+(?:\.\d+)?)Mio_(?P<cw>\d+(?:\.\d+)?)ns\s*$", re.IGNORECASE)
TEMP_RE = re.compile(r"_(\d+(?:\.\d+)?)K(?:_|$)")


def spectrum_format(path: str) -> str:
    """'pleps', 'meps' or '' (unknown), from the first lines of the file."""
    with open(path, encoding="utf-8", errors="replace") as f:
        head = [f.readline() for _ in range(6)]
    if any(line.strip().startswith(("[Probe]", "[Daten]")) for line in head):
        return "pleps"
    if MEPS_RE.match(head[0].strip()):
        return "meps"
    return ""


def fmt_energy(e) -> str:
    """'11 keV', or 'unknown' (plain data files carry no energy)."""
    return f"{e:g} keV" if e is not None and np.isfinite(e) else "unknown energy"


def _via_pleps(path: str, name: str, channel_width_ns: float, energy, data_time_order, kind: str):
    """Spectrum from data in time order: written as a temporary PLEPS file (reversed,
    as pleps reverses it again) and read by the library, so it behaves like any
    PLEPS spectrum. energy None -> NaN."""
    text = ("[Probe]\n" f"Name= {name}\n" f"Kanalbreite= {float(channel_width_ns)}\n"
            f"Eingestellter Wert= {float(energy or 0):.2f}\n" "[Daten]\n"
            + "\n".join(str(v) for v in data_time_order[::-1]) + "\n")
    fd, tmp = tempfile.mkstemp(suffix=".asc", prefix=kind + "_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        spec, log = run_captured(pleps.spectrum, *_split(tmp))
    finally:
        os.remove(tmp)
    folder, fname = os.path.split(os.path.abspath(path))
    spec.file_name, spec.path = fname, folder + os.sep
    if energy is None:
        spec.energy = float("nan")
    return spec, log


@dataclass
class PlainData:
    """How to read files without PLEPS/MePS header ("plain data": only the counts).
    Set by the GUI (Data -> Plain data files); used by load_spectrum for every file
    of unknown format."""
    enabled: bool = False
    channel_width_ps: float = 0.0
    energy: float = None          # keV; None: unknown (header file chosen by hand)
    reverse: bool = False         # file holds the counts in reversed time order (like PLEPS)


PLAIN = PlainData()


class PlainDataNeeded(PlepsError):
    """The file looks like plain data, but plain data reading is not set up."""


def read_plain_numbers(path: str):
    """Counts of a plain data file: one number per line; with several columns the last
    one (e.g. "channel counts"); text lines (a header at the top) are skipped.
    None if the file does not look like that."""
    vals, text = [], 0
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.replace(";", " ").split()
                if not parts:
                    continue
                try:
                    vals.append(float(parts[-1]))
                except ValueError:
                    text += 1
    except OSError:
        return None
    if len(vals) < 100 or text > max(50, 0.1 * len(vals)):
        return None
    return vals


def _load_plain(path: str, plain: PlainData):
    vals = read_plain_numbers(path)
    if vals is None:
        raise PlepsError(f"{os.path.basename(path)}: not a spectrum (no PLEPS/MePS header and not "
                         "one number per line)")
    data = [int(round(v)) for v in vals]
    if plain.reverse:
        data = data[::-1]
    stem = os.path.splitext(os.path.basename(path))[0]
    spec, log = _via_pleps(path, stem, plain.channel_width_ps / 1000.0, plain.energy, data, "plain")
    spec.format = f"plain data (channel width {plain.channel_width_ps:g} ps set by hand)"
    m = TEMP_RE.search(stem)
    spec.temperature = float(m.group(1)) if m else None
    return spec, (f"Plain data file {os.path.basename(path)}: {len(data)} channels, channel width "
                  f"{plain.channel_width_ps:g} ps, {fmt_energy(plain.energy)}"
                  + (", reversed" if plain.reverse else "") + "\n" + log)


def _load_meps(path: str):
    """MePS spectrum: written as a temporary PLEPS file (data reversed, as pleps
    reverses it again) and read by the library, so it behaves like any PLEPS spectrum."""
    with open(path, encoding="utf-8", errors="replace") as f:
        first = f.readline().strip()
        rest = f.read().split("\n")
    m = MEPS_RE.match(first)
    try:
        data = [int(round(float(x.split()[0]))) for x in rest if x.strip()]
    except ValueError as e:
        raise PlepsError(f"MePS spectrum {os.path.basename(path)}: data must be one number per line ({e})")
    if not data:
        raise PlepsError(f"MePS spectrum {os.path.basename(path)}: no data below the header line")
    stem = os.path.splitext(os.path.basename(path))[0]
    spec, log = _via_pleps(path, stem, float(m["cw"]), float(m["energy"]), data, "meps")
    name = os.path.basename(path)
    spec.format = "MePS"
    spec.temperature = None if m["temp"].upper() == "NAN" else float(m["temp"])
    return spec, f"MePS spectrum {name}: {len(data)} channels, read as PLEPS spectrum\n" + log


def load_spectrum(path: str, plain: PlainData = None):
    """PLEPS (.asc), MePS or plain data spectrum -> (pleps.spectrum, library output).
    The spectrum gets .format and .temperature (K, None if unknown). Files without
    PLEPS/MePS header are read as plain data if plain (default: PLAIN) is enabled."""
    plain = plain or PLAIN
    try:
        kind = spectrum_format(path)
    except OSError as e:
        raise PlepsError(str(e))
    if kind == "meps":
        return _load_meps(path)
    if kind != "pleps":
        looks_plain = read_plain_numbers(path) is not None
        if looks_plain and plain.enabled and plain.channel_width_ps > 0:
            return _load_plain(path, plain)
        if looks_plain:
            raise PlainDataNeeded(f"{os.path.basename(path)} has no PLEPS/MePS header, only numbers. To read "
                                  "it as plain data, set the channel width (Data → Plain data files…).")
        raise PlepsError(f"{os.path.basename(path)}: unknown spectrum format. Expected a PLEPS file "
                         "([Probe] ... [Daten]), a MePS spectrum whose first line is\n"
                         "Name_<E>keV_<T>K_<N>Mio_<channel width>ns, or plain data (one number per line)")
    spec, log = run_captured(pleps.spectrum, *_split(path))
    spec.format = "PLEPS"
    m = TEMP_RE.search(spec.name or "")
    spec.temperature = float(m.group(1)) if m else None
    return spec, log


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


def cut_ranges(exclusions, start, stop):
    """Cut-out ranges (first, last channel, both included) prepared for pleps:
    sorted, overlapping or touching ranges merged, clipped to the fit range
    start+1 ... stop-1, ranges outside the fit range dropped.
    Returns (ranges, notes) with a note for every change."""
    notes = []
    merged = []
    for a, b in sorted((int(min(a, b)), int(max(a, b))) for a, b in exclusions):
        # pleps needs a kept channel between two ranges (and before the first one)
        if merged and a <= merged[-1][1] + 1:
            notes.append(f"{a}-{b} merged with {merged[-1][0]}-{merged[-1][1]}")
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        a2, b2 = max(a, start + 1), min(b, stop - 1)
        if a2 > b2:
            notes.append(f"{a}-{b} lies outside the fit range ({start}-{stop}), ignored")
            continue
        if (a2, b2) != (a, b):
            notes.append(f"{a}-{b} clipped to the fit range: {a2}-{b2}")
        out.append((a2, b2))
    return out, notes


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

    ranges, _ = cut_ranges(req.exclusions, start, req.stop_channel)
    # pleps removes the channels from the first up to (not including) the second value
    exrange = [int(v) for a, b in ranges for v in (a, b + 1)]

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
    fit, log = run_captured(pleps.fit, settings, spectrum, resfunc)
    # pleps skips a cut-out range it cannot apply with only a console note: check
    start = start_channel(spectrum.spect, req.start_fraction)
    ranges, notes = cut_ranges(req.exclusions, start, req.stop_channel)
    for a, b in ranges:
        if np.any((fit.channels >= a) & (fit.channels <= b)):
            raise PlepsError(f"The cut-out range {a}-{b} was not applied by pleps.", log)
    if notes:
        log += "Cut-out ranges: " + "; ".join(notes) + "\n"
    return fit, log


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


# ---------------------------------------------------------------------------
# Resolution function (IRF) fit with a reference sample of known lifetimes

DEFAULT_HEADER_PATTERN = "header_{E:.2f}.dat"


def start_gaussians(n: int, fwhm: float, free=("fwhms", "amps", "shifts"), fixed_t0=False):
    """Start values for an IRF of n Gaussians around one start FWHM (ps):
    widths fwhm ... 1.8 fwhm, weights falling geometrically, shifts 0 ... 0.4 fwhm
    (the pattern of the pleps defaults, scaled). With a free t0 the shift of
    Gaussian 1 stays fixed, it defines the time origin."""
    if n == 1:
        fwhms, amps, shifts = np.array([fwhm]), np.array([100.0]), np.array([0.0])
    else:
        fwhms = fwhm * np.linspace(1.0, 1.8, n)
        amps = np.geomspace(1.0, 0.1, n)
        amps = 100 * amps / amps.sum()
        shifts = np.linspace(0.0, 0.4 * fwhm, n)
    out = []
    for j in range(n):
        f = {k: k in free for k in IRF_KEYS}
        if n == 1:
            f["amps"] = False          # a single weight is always 100 %
        if j == 0 and not fixed_t0:
            f["shifts"] = False
        out.append(IrfGaussian(float(fwhms[j]), float(amps[j]), float(shifts[j]), f))
    return out


def effective_fwhm(fwhms, amps, shifts):
    """FWHM (ps) of the summed Gaussians, found numerically."""
    fwhms, amps, shifts = (np.asarray(x, float) for x in (fwhms, amps, shifts))
    sig = fwhms / (2 * np.sqrt(2 * np.log(2)))
    t = np.linspace((shifts - 4 * sig).min(), (shifts + 4 * sig).max(), 20001)
    y = sum(a / s * np.exp(-0.5 * ((t - sh) / s) ** 2) for s, a, sh in zip(sig, amps, shifts))
    above = np.nonzero(y >= y.max() / 2)[0]
    return float(t[above[-1]] - t[above[0]])


def header_file_name(pattern: str, spectrum) -> str:
    """File name from a pattern with {E} (energy in keV, format spec allowed) and {name}."""
    name = re.sub(r'[\/:*?"<>|]', "_", str(spectrum.name))
    return pattern.format(E=spectrum.energy, name=name)


def shifted_request(template: FitRequest, template_peak: int, spectrum,
                    bg_range=None) -> FitRequest:
    """Copy of template for another spectrum: stop channel and exclusion ranges keep
    their distance to the peak; the background is the mean of bg_range if given."""
    d = int(spectrum.peak_channel) - int(template_peak)
    n = len(spectrum.spect)
    req = FitRequest(
        components=[Component(c.lifetime, c.fix_lifetime, c.intensity) for c in template.components],
        gaussians=[IrfGaussian(g.fwhm, g.weight, g.shift, dict(g.free)) for g in template.gaussians],
        start_fraction=template.start_fraction,
        stop_channel=min(n - 1, template.stop_channel + d),
        exclusions=[(a + d, b + d) for a, b in template.exclusions],
        background=template.background, fix_background=template.fix_background,
        fixed_t0=None if template.fixed_t0 is None else template.fixed_t0 + d)
    if bg_range is not None:
        lo, hi = bg_range
        if not 0 <= lo < hi < n:
            raise PlepsError(f"Background range {lo}-{hi} lies outside the spectrum (0-{n - 1}).")
        req.background = float(np.mean(spectrum.spect[lo:hi + 1]))
    return req


def irf_series(paths, template: FitRequest, template_peak: int, out_dir: str,
               pattern: str = DEFAULT_HEADER_PATTERN, bg_range=None, chain=True,
               progress=None, cancelled=lambda: False):
    """IRF fit of several reference spectra, one header file each.

    Spectra are fitted in order of energy. With chain, each fit starts from the IRF
    of the previous successful fit. progress(i, n, text) is called before each file.
    Returns a list of dicts (one per file) with the results or the error."""
    loaded = []
    rows = []
    for p in paths:
        try:
            spec, _ = load_spectrum(p)
            loaded.append((spec.energy, p, spec))
        except PlepsError as e:
            rows.append({"file": os.path.basename(p), "path": p, "energy": np.nan, "error": str(e),
                         "log": e.log})
    loaded.sort(key=lambda x: (not np.isfinite(x[0]), x[0]))
    start = [IrfGaussian(g.fwhm, g.weight, g.shift, dict(g.free)) for g in template.gaussians]
    for i, (energy, p, spec) in enumerate(loaded):
        if cancelled():
            break
        if progress:
            progress(i, len(loaded), os.path.basename(p))
        row = {"file": os.path.basename(p), "path": p, "energy": energy, "spectrum": spec,
               "temperature": spec.temperature}
        try:
            req = shifted_request(template, template_peak, spec, bg_range)
            req.gaussians = [IrfGaussian(g.fwhm, g.weight, g.shift, dict(g.free)) for g in start]
            row.update(request=req, bg_range=_shift_range(bg_range, 0))
            fit, log = run_fit(req, spec)
            header = os.path.join(out_dir, header_file_name(pattern, spec))
            _, hlog = run_captured(fit.save_header, header)
            row.update(fit=fit, header=header, log=log + hlog, chi2=fit.chi2,
                       eff_fwhm=effective_fwhm(fit.result_irf_fwhms, fit.result_irf_amps,
                                               fit.result_irf_shifts))
            if chain:
                for g, w, a, s in zip(start, fit.result_irf_fwhms, fit.result_irf_amps,
                                      fit.result_irf_shifts):
                    g.fwhm, g.weight, g.shift = float(w), float(a), float(s)
        except PlepsError as e:
            row.update(error=str(e), log=e.log)
        rows.append(row)
    return rows


def series_table(rows):
    """Tab-separated table of irf_series results."""
    n = max((len(r["fit"].result_irf_fwhms) for r in rows if "fit" in r), default=0)
    head = ["file", "E (keV)", "chi2", "eff. FWHM (ps)", "t0 (ch)"]
    for j in range(1, n + 1):
        head += [f"FWHM{j} (ps)", f"weight{j} (%)", f"shift{j} (ps)"]
    head += ["header / error"]
    lines = ["\t".join(head)]
    for r in rows:
        if "fit" in r:
            f = r["fit"]
            cells = [r["file"], f"{r['energy']:g}", f"{r['chi2']:.4f}", f"{r['eff_fwhm']:.1f}",
                     f"{f.result_t0:.2f}"]
            for w, a, s in zip(f.result_irf_fwhms, f.result_irf_amps, f.result_irf_shifts):
                cells += [f"{w:.2f}", f"{a:.3f}", f"{s:.2f}"]
            cells += [""] * (3 * (n - len(f.result_irf_fwhms))) + [r["header"]]
        else:
            cells = [r["file"], f"{r['energy']:g}"] + [""] * (3 + 3 * n) + ["ERROR: " + r["error"]]
        lines.append("\t".join(cells))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Series of sample spectra with the same fit settings, headers by energy

def _shift_range(r, d):
    return None if r is None else (int(r[0]) + d, int(r[1]) + d)


def sample_series(paths, template: FitRequest, template_peak: int, header_folder: str,
                  bg_range=None, irf_free=None, progress=None, cancelled=lambda: False, headers=None):
    """Lifetime fit of several spectra with the same settings. Each spectrum gets the
    header of its energy from header_folder; the 'fit' marks of the IRF table are
    kept when the header has as many Gaussians. Stop channel and cut-out ranges keep
    their distance to the peak; the background is the mean of bg_range if given.
    irf_free ({"fwhms": bool, "amps": bool, "shifts": bool}) applies to all Gaussians
    of every header instead of the template's marks. headers ({path: header file})
    gives the header of single spectra directly, the others come from header_folder.
    Returns a list of dicts (one per file) with the results or the error."""
    loaded, rows = [], []
    for p in paths:
        try:
            spec, _ = load_spectrum(p)
            loaded.append((spec.energy, p, spec))
        except PlepsError as e:
            rows.append({"file": os.path.basename(p), "path": p, "energy": np.nan, "error": str(e),
                         "log": e.log})
    loaded.sort(key=lambda x: (not np.isfinite(x[0]), x[0]))
    for i, (energy, p, spec) in enumerate(loaded):
        if cancelled():
            break
        if progress:
            progress(i, len(loaded), os.path.basename(p))
        row = {"file": os.path.basename(p), "path": p, "energy": energy, "spectrum": spec,
               "temperature": spec.temperature}
        try:
            header = (headers or {}).get(p) or (find_header([header_folder], energy)
                                                 if header_folder else None)
            if header is None:
                raise PlepsError(f"No header for {fmt_energy(energy)}" + (f" in {header_folder}" if header_folder
                                                                   else " (no header folder given)"))
            rf, hlog = load_header(header)
            req = shifted_request(template, template_peak, spec, bg_range)
            same = len(rf.fwhms) == len(template.gaussians)
            req.gaussians = [IrfGaussian(w, a, s, dict(irf_free) if irf_free is not None
                                         else dict(template.gaussians[j].free) if same else None)
                             for j, (w, a, s) in enumerate(zip(rf.fwhms, rf.amps, rf.shifts))]
            for g in req.gaussians:
                if g.free is None:
                    g.free = {k: False for k in IRF_KEYS}
            row.update(header=header, request=req, bg_range=bg_range)
            fit, log = run_fit(req, spec)
            row.update(fit=fit, log=hlog + log, chi2=fit.chi2)
        except PlepsError as e:
            row.update(error=str(e), log=e.log)
        rows.append(row)
    return rows


TAB = "\t"


def sample_series_table(rows):
    """Tab-separated table of sample_series results."""
    n = max((len(r["fit"].result_lifetimes) for r in rows if "fit" in r), default=0)
    head = ["file", "E (keV)", "T (K)", "chi2", "mean tau (ps)", "+/-"]
    for i in range(1, n + 1):
        head += [f"tau{i} (ps)", "+/-", f"I{i} (%)", "+/-"]
    head += ["background", "t0 (ch)", "header / error"]
    lines = [TAB.join(head)]
    for r in rows:
        if "fit" in r:
            f = r["fit"]
            cells = [r["file"], f"{r['energy']:g}".replace("nan", ""), (f"{r['temperature']:g}" if r.get("temperature") is not None else ""), f"{f.chi2:.4f}",
                     f"{f.result_mean_lifetime:.2f}",
                     f"{f.fit_err_mean_lifetime:.2f}"]
            for t, dt, I, dI in zip(f.result_lifetimes, f.fit_err_lt, f.result_intensities, f.fit_err_int):
                cells += [f"{t:.2f}", f"{dt:.2f}", f"{I:.3f}", f"{dI:.3f}"]
            cells += [""] * (4 * (n - len(f.result_lifetimes)))
            cells += [f"{f.result_bg:.3f}", f"{f.result_t0:.2f}", r["header"]]
        else:
            cells = ([r["file"], f"{r['energy']:g}".replace("nan", ""), (f"{r['temperature']:g}" if r.get("temperature") is not None else "")]
                     + [""] * (3 + 4 * n + 2) + ["ERROR: " + r["error"]])
        lines.append(TAB.join(cells))
    return "\n".join(lines)
