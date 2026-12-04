# Tau Spectra Analyzer

PyQt5/matplotlib GUI for fitting positron lifetime spectra with the `pleps` library
(M. Dickmann, version 3.1): PLEPS spectra (.asc), resolution function from a header file or
start values (widths, weights and shifts can be fitted), lifetime components with fixed
lifetimes or intensities, fit range with exclusion ranges, background (fixed or free) and
time zero. Shows data, fit, components, resolution function and residuals; saves results,
a new header file and the plot. Same setup as the Tau Spectra Viewer (Tau_Spectra_Viewer2026).

Tab "Resolution function" (own fit range and settings): with a reference sample of known lifetimes (saved as presets) the
Gaussians of the resolution function are fitted and written as header file — for one spectrum,
or as a series over several reference spectra (e.g. all energies of a beam time) with one header
per energy and a table/plot of the widths versus energy. Sample spectra loaded afterwards pick
up their header by energy.

Cut-out ranges: channel ranges (e.g. backscatter peaks) can be left out of the fit, typed in or
picked in the plot; overlapping ranges are merged.

Series: many spectra fitted with the same settings; each spectrum gets the header of its energy
from a header folder. Results as table and plots versus energy.

Fit log: next to each spectrum, `<name>_fitlog.txt` is created when the spectrum is loaded for the
first time. Every fit (single, series, failed) appends its start parameters and results. When a
spectrum with a fit log is loaded again, the last fit settings are loaded from it.

## Layout

- `src/pleps.py` – the fitting library (unchanged copy of `PALS_Auswertungen/pleps/pleps.py`)
- `src/fit_runner.py` – connects GUI and library, series (no Qt; tested by `dev/test_fit.py`)
- `src/fitlog.py` – fit log next to each spectrum (write, read, last settings)
- `src/tau_analyzer.py` – the GUI
- `dev/` – start from source, sample data, tests (see `dev/README.txt`)
- `build_exe.ps1` – builds `dist\TauSpectraAnalyzer\` with PyInstaller

## On a new computer

1. Install Python 3 with numpy, scipy, matplotlib and PyQt5 (Anaconda already has them).
2. Clone the repository:
   `git clone https://github.com/RicardoHelm/TauSpectraAnalyzer2026.git`
3. Start from source: double-click `dev\run_dev.bat`.
4. Build the standalone exe (optional, creates `.buildenv` on the first run):
   `powershell -ExecutionPolicy Bypass -File build_exe.ps1`

Build output (`dist`, `.build`, `.buildenv`) is not in the repository.

## Updating the library

Copy the new `pleps.py` into `src/`, then run `dev\test_fit.py` and `dev\test_gui.py`.

## Working on two computers

- Before you start: `git pull`
- When you are done: `git add -A`, `git commit -m "…"`, `git push`
