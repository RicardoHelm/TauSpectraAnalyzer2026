"""
Fit log next to each spectrum: <spectrum name>_fitlog.txt in the spectrum's folder.

Created when a spectrum is loaded for the first time. Every fit (also series fits
and failed fits) appends one entry: date, kind of fit, the start parameters and the
results, readable as text. Each entry also holds its settings as one JSON line
("settings-json: {...}") so the last used settings can be loaded again.
Entries of a series fit are marked "SERIES FIT" and carry a "series:" block (series
id = start time, position in the series, folders, where the settings came from);
the same information is in the JSON line under "series".
No Qt in here.
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np

import fit_runner as fr

SUFFIX = "_fitlog.txt"
SETTINGS_TAG = "settings-json: "
ENTRY_LINE = "=" * 78


def log_path(spectrum_path: str) -> str:
    return os.path.splitext(spectrum_path)[0] + SUFFIX


def ensure_log(spectrum_path: str, spectrum, app_name: str):
    """Create the log if it does not exist. Returns (text, created)."""
    path = log_path(spectrum_path)
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(), False
    text = (f"Fit log of {os.path.basename(spectrum_path)}\n"
            f"created {datetime.now():%Y-%m-%d %H:%M:%S} by {app_name}\n"
            f"sample: {spectrum.name}   energy: {fr.fmt_energy(spectrum.energy)}   "
            + (f"temperature: {spectrum.temperature:g} K   "
               if getattr(spectrum, "temperature", None) is not None else "")
            + f"format: {getattr(spectrum, 'format', 'PLEPS')}   "
            f"channel width: {spectrum.channel_width * 1000:g} ps   channels: {len(spectrum.spect)}   "
            f"counts: {int(np.sum(spectrum.spect))}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text, True


def read_log(spectrum_path: str) -> str:
    path = log_path(spectrum_path)
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


# ------------------------------------------------------------- settings dict
def settings_dict(mode: str, req: fr.FitRequest, header: str = "", bg_range=None,
                  reference: dict | None = None) -> dict:
    """Everything needed to repeat a fit, as plain JSON types."""
    return {
        "mode": mode,
        "components": [[c.lifetime, c.fix_lifetime, c.intensity] for c in req.components],
        "gaussians": [[g.fwhm, g.weight, g.shift, g.free["fwhms"], g.free["amps"], g.free["shifts"]]
                      for g in req.gaussians],
        "header": header or "",
        "start_fraction": req.start_fraction,
        "stop_channel": int(req.stop_channel),
        "cut_out": [[int(a), int(b)] for a, b in req.exclusions],
        "background": float(req.background),
        "fix_background": bool(req.fix_background),
        "bg_range": list(bg_range) if bg_range else None,
        "fixed_t0": req.fixed_t0,
        "reference": reference,
    }


def request_from_settings(d: dict) -> fr.FitRequest:
    return fr.FitRequest(
        components=[fr.Component(t, bool(f), i) for t, f, i in d["components"]],
        gaussians=[fr.IrfGaussian(w, a, s, {"fwhms": bool(ff), "amps": bool(fa), "shifts": bool(fs)})
                   for w, a, s, ff, fa, fs in d["gaussians"]],
        start_fraction=d["start_fraction"], stop_channel=d["stop_channel"],
        exclusions=[tuple(x) for x in d.get("cut_out", [])], background=d["background"],
        fix_background=d["fix_background"], fixed_t0=d.get("fixed_t0"))


def last_settings(spectrum_path: str, mode: str):
    """Settings of the last entry of this mode ('sample' or 'irf'), or None."""
    found = None
    for line in read_log(spectrum_path).splitlines():
        if line.startswith(SETTINGS_TAG):
            try:
                d = json.loads(line[len(SETTINGS_TAG):])
            except ValueError:
                continue
            if d.get("mode") == mode:
                found = d
    return found


def series_info(started: str, index: int, total: int, settings_from: str,
                spectra_folder: str = "", header_folder: str = "", files=None, extra: str = "") -> dict:
    """The 'series' entry of a settings dict: marks a fit as part of a series."""
    return {"started": started, "index": index, "total": total, "settings_from": settings_from,
            "spectra_folder": spectra_folder, "header_folder": header_folder,
            "files": list(files or []), "extra": extra}


def _series_lines(s: dict) -> list:
    out = [f"series started: {s['started']}   (series id; all spectra of this series have it)",
           f"spectrum {s['index']} of {s['total']} (in order of energy)",
           f"fit settings from: {s['settings_from']}"]
    if s.get("spectra_folder"):
        many = "; " in s["spectra_folder"]
        out.append(f"spectra folder{'s' if many else ''}: {s['spectra_folder']}")
    if s.get("files"):
        out.append(f"spectra of the series: {', '.join(s['files'])}")
    if s.get("header_folder"):
        out.append(f"header folder: {s['header_folder']}")
    if s.get("extra"):
        out.append(s["extra"])
    return out


# ---------------------------------------------------------------- entries
def _start_lines(d: dict, spectrum) -> list:
    out = []
    if d.get("reference"):
        ref = d["reference"]
        out.append(f"reference sample: {ref.get('name', '')}")
    comps = d["components"]
    for i, (t, fix, inten) in enumerate(comps, 1):
        txt = f"component {i}: tau = {t:g} ps " + ("(fixed)" if fix else "(start value)")
        txt += f", I = {inten:g} % (fixed)" if inten is not None else ", I free"
        out.append(txt)
    out.append("resolution function: " + (d["header"] or "start values (no header file)"))
    for j, (w, a, s, ff, fa, fs) in enumerate(d["gaussians"], 1):
        def tag(free):
            return " fit" if free else ""
        out.append(f"  Gaussian {j}: FWHM {w:.3f} ps{tag(ff)}, weight {a:.4f} %{tag(fa)}, "
                   f"shift {s:.3f} ps{tag(fs)}")
    start = fr.start_channel(spectrum.spect, d["start_fraction"])
    out.append(f"fit range: start at {d['start_fraction']:g} of the peak (channel {start}), "
               f"stop channel {d['stop_channel']}")
    cut, notes = fr.cut_ranges(d.get("cut_out", []), start, d["stop_channel"])
    out.append("cut out: " + (", ".join(f"{a}-{b}" for a, b in cut) if cut else "none")
               + (f"  ({'; '.join(notes)})" if notes else ""))
    bg = f"background: {d['background']:.4g} counts " + ("(fixed)" if d["fix_background"] else "(start value)")
    if d.get("bg_range"):
        bg += f", mean of channels {d['bg_range'][0]}-{d['bg_range'][1]}"
    out.append(bg)
    out.append("time zero: " + (f"{d['fixed_t0']:g} (fixed)" if d.get("fixed_t0") is not None else "free"))
    return out


def _result_lines(fit) -> list:
    out = [f"reduced chi2: {fit.chi2:.4f}",
           f"t0: {fit.result_t0:.3f} +/- {fit.fit_err_t0:.3f} channels",
           f"background: {fit.result_bg:.4f} +/- {fit.fit_err_bg:.4f} counts",
           f"mean lifetime: {fit.result_mean_lifetime:.2f} +/- {fit.fit_err_mean_lifetime:.2f} ps"]
    for i, (t, dt, I, dI) in enumerate(zip(fit.result_lifetimes, fit.fit_err_lt,
                                          fit.result_intensities, fit.fit_err_int), 1):
        out.append(f"tau{i} = {t:.2f} +/- {dt:.2f} ps   I{i} = {I:.3f} +/- {dI:.3f} %")
    if fit.fit_irf:
        eff = fr.effective_fwhm(fit.result_irf_fwhms, fit.result_irf_amps, fit.result_irf_shifts)
        out.append(f"resolution function (effective FWHM {eff:.1f} ps):")
        for j, (w, a, s) in enumerate(zip(fit.result_irf_fwhms, fit.result_irf_amps,
                                          fit.result_irf_shifts), 1):
            out.append(f"  Gaussian {j}: FWHM {w:.3f} ps, weight {a:.4f} %, shift {s:.3f} ps")
    return out


KIND_TEXT = {"sample": "lifetime fit", "irf": "resolution function fit"}


def append_entry(spectrum_path: str, spectrum, settings: dict, fit=None, error: str = "",
                 note: str = "") -> str:
    """Append one fit entry and return its text."""
    kind = KIND_TEXT.get(settings["mode"], settings["mode"])
    series = settings.get("series")
    if series:
        kind += f"  –  SERIES FIT ({series['index']} of {series['total']})"
    lines = ["", ENTRY_LINE, f"{datetime.now():%Y-%m-%d %H:%M:%S}  {kind}" + (f"  ({note})" if note else ""),
             ENTRY_LINE]
    if series:
        lines.append("series:")
        lines += ["  " + x for x in _series_lines(series)]
    lines.append("start parameters:")
    lines += ["  " + x for x in _start_lines(settings, spectrum)]
    if fit is not None:
        lines.append("results:")
        lines += ["  " + x for x in _result_lines(fit)]
    else:
        lines.append(f"FIT FAILED: {error}")
    lines.append(SETTINGS_TAG + json.dumps(settings))
    text = "\n".join(lines) + "\n"
    with open(log_path(spectrum_path), "a", encoding="utf-8") as f:
        f.write(text)
    return text


def append_note(spectrum_path: str, text: str):
    with open(log_path(spectrum_path), "a", encoding="utf-8") as f:
        f.write(f"\n{datetime.now():%Y-%m-%d %H:%M:%S}  {text}\n")
