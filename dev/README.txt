Development / fast testing (no exe build needed)
================================================

run_dev.bat      Double-click: starts the analyzer straight from ..\src with
                 the sample spectrum loaded (the header is found by energy).
                 Drop your own spectrum (and header) onto run_dev.bat instead.
                 Python errors appear in the console window.

test_fit.py      Checks the fit layer (src\fit_runner.py + pleps) without the GUI
                 on a noise-free copy of the sample spectrum:
                   C:\Users\a\anaconda3\python.exe dev\test_fit.py

test_gui.py      Drives both tabs (fits, cut-outs, fit logs and restored settings,
                 both kinds of series, bad input) on copies of sample_data and saves
                 screenshots to dev\screenshots (not in git):
                   C:\Users\a\anaconda3\python.exe dev\test_gui.py
                 Without a visible window (no fonts in the screenshots):
                   set QT_QPA_PLATFORM=offscreen

sample_data\     synthetic_11.00keV.asc  synthetic PLEPS spectrum, 3 ps x 8192 ch,
                                         145 ps 85 %, 400 ps 13 %, 2000 ps 2 %,
                                         IRF 250 ps (80 %) + 420 ps (20 %, +30 ps)
                 header11.00.dat         the matching header (true IRF)
                 reference\             synthetic reference sample (180 ps / 380 ps,
                                         80 / 20 %) at 2, 6 and 11 keV, IRF getting
                                         wider with energy: test data for the
                                         resolution function fit and series

make_sample_data.py
                 Regenerates sample_data (true values at the top of the script):
                   C:\Users\a\anaconda3\python.exe dev\make_sample_data.py

When you are happy with a change, rebuild the exe from the project folder:
    powershell -ExecutionPolicy Bypass -File build_exe.ps1
