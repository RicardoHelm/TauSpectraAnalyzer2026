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
up their header by energy. The number of Gaussians, the start FWHM and the "Fit" checkboxes
refill the start value table as soon as they are changed (the fit uses that table; values from
a header or an earlier fit are then replaced, the status bar says so).

Icon: `src/icons/Icon_tauSA2026.svg` (Inkscape); `python dev/make_icon.py` turns it into
the .ico/.png used for the exe, the window and the taskbar.

Spectrum formats: PLEPS (.asc) and MePS spectra (HZDR/ELBE, `*PALS*.dat`: one header line
`Name_<E>keV_<T>K_<N>Mio_<channel width>ns`, then one count per line) are read directly, no
conversion needed; the temperature is shown, logged and can be the x axis of a series.
Plain data files (e.g. lab measurements with a 22Na source: only the counts, one per line, or
"channel counts" columns; text lines at the top are skipped) are read with the channel width
set by hand under Data → Plain data files… (also offered when such a file is opened); energy
and reversed time order are optional. Without an energy the header file is chosen by hand.
In a series folder, files that are no spectrum (e.g. MePS parameter files) are left out.

Fitting IRF parameters needs the rising edge of the spectrum in the fit: with a fit start above
0.05 of the peak a warning is shown (otherwise the fit can end in a wrong minimum, e.g. after a
cut-out, with a shoulder left of the peak where no data constrain the model).

Cut-out ranges: channel ranges (e.g. backscatter peaks) can be left out of the fit, typed in or
picked in the plot; overlapping ranges are merged.

Plot: mouse wheel zooms around the cursor (Shift: x only, Ctrl: y only, over the residuals: x
only); the Home button returns to the automatic view, which shows at least 2 ns before the peak.

The cut-out and header boxes fold up to one summary line (click the title); active cut-outs and
a header that does not match the spectrum are shown in orange even when folded. The fit button
stays visible below the settings.

Series tab: choose the folder with the spectra (file filter, e.g. `*.asc`) and the header folder;
the table lists every spectrum with its energy and matching header, tick the ones to fit. Single
spectra from any folder can be added ("Add spectra…" or drop files on the tab); they stay in the
list when the folder is scanned again. The header file of single spectra can be chosen by hand
("Set header for selected…", double-click the header cell or right-click); then no header folder
is needed. Added spectra and hand-chosen headers are kept between sessions. All are
fitted with the same settings, chosen in the tab: either those of the Spectrum analysis tab (set
up there with one spectrum of the series) or own series settings (components, start fraction,
stop channel / cut-outs / time zero relative to each spectrum's peak, background range or value,
which IRF parameters to fit); "Copy from Spectrum analysis tab" fills these in as a starting
point. Each spectrum gets the header of its energy. Results as table and plots versus energy,
and every spectrum's fit log gets the entry. Double-click a row to open it in the analysis tab.

Dark mode is the default; View > Dark mode (Ctrl+D) switches to light mode, the choice is
remembered. Saved plots look like the screen.

Fit log: next to each spectrum, `<name>_fitlog.txt` is created when the spectrum is loaded for the
first time. Every fit (single, series, failed) appends its start parameters and results. When a
spectrum with a fit log is loaded again, the last fit settings are loaded from it. Entries from a series
fit are marked "SERIES FIT (i of n)" and list the series start time (series id), the spectra
and header folders and where the settings came from (Spectrum analysis tab or own series settings).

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
