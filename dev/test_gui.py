"""
Drives the GUI without showing it: loads the sample spectrum and header, runs a fit,
switches the plot options and saves screenshots to dev/screenshots (not in git).

    C:/Users/a/anaconda3/python.exe dev/test_gui.py
"""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from PyQt5 import QtCore, QtWidgets  # noqa: E402

import tau_analyzer as ta  # noqa: E402

OUT = os.path.join(HERE, "screenshots")
os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(HERE, "sample_data")

app = QtWidgets.QApplication(sys.argv)
# never touch the user's real settings
ta.SETTINGS_KEY = "TauSpectraAnalyzer_test"
QtCore.QSettings(ta.SETTINGS_KEY, ta.SETTINGS_KEY).clear()
errors = []
ta.MainWindow._error = lambda self, title, msg: errors.append(f"{title}: {msg}")

w = ta.MainWindow()
w.resize(1450, 900)
w.show()
w.load_spectrum(os.path.join(DATA, "synthetic_11.00keV.asc"))
assert w.header_path.endswith("header11.00.dat"), "header not auto-loaded"
assert w.irf_table.rowCount() == 2


def wait_fit():
    w.run_fit()
    while w.worker is not None and w.worker.isRunning():
        app.processEvents()
        w.worker.wait(50)
    app.processEvents()


def shot(name):
    app.processEvents()
    w.redraw()
    app.processEvents()
    w.grab().save(os.path.join(OUT, name + ".png"))


shot("1_loaded")
wait_fit()
assert not errors, errors
assert w.fit is not None
print("fit 1: chi2 = %.3f, tau =" % w.fit.chi2, w.fit.result_lifetimes.round(1))
shot("2_fit")

w.excl_edit.setText("3000-3100")
w.cb_irf.setChecked(True)
w.x_combo.setCurrentIndex(1)
wait_fit()
assert not errors, errors
shot("3_fit_time_axis_irf")

# bad input must give a message, not a crash
w.excl_edit.setText("abc")
w.run_fit()
assert errors and "Exclusion" in errors[-1], errors
errors.clear()
w.excl_edit.setText("")

w.use_results()
print("start values after 'Use fit results':",
      [w.comp_table.value(r, 0) for r in range(w.comp_table.rowCount())])
for name, func in (("results.txt", w.fit.save), ("header_test.dat", w.fit.save_header)):
    ta.fr.run_captured(func, os.path.join(OUT, name))
print("saved results and header to", OUT)
# ---- resolution function fit with the synthetic reference (180 / 380 ps, IRF 255 + 420 ps at 6 keV)
REF = os.path.join(DATA, "reference")
w.load_spectrum(os.path.join(REF, "reference_6.00keV.asc"))
w.ref_combo.setEditText("synthetic reference")
w.ref_lifetimes.setText("180, 380")
w.ref_intensities.setText("")
w.save_reference()
w.irf_n.setValue(2)
w.irf_fwhm0.setValue(250)
w.setup_irf_fit()
assert w.comp_table.rowCount() == 2 and w.comp_table.value(0, 1), "reference lifetimes not fixed"
w.bg_lo.setValue(6144)
w.bg_hi.setValue(8191)
w.apply_bg_range()
wait_fit()
assert not errors, errors
f = w.fit
print("IRF fit: chi2 = %.3f, FWHM =" % f.chi2, f.result_irf_fwhms.round(1), "weights =",
      f.result_irf_amps.round(1), "shifts =", f.result_irf_shifts.round(1))
assert abs(f.result_irf_fwhms[0] - 255) < 8 and abs(f.result_irf_fwhms[1] - 420) < 40, f.result_irf_fwhms
shot("4_irf_fit")

# series over all three energies, file dialogs answered by the test
hdr = os.path.join(OUT, "headers")
os.makedirs(hdr, exist_ok=True)
QtWidgets.QFileDialog.getOpenFileNames = staticmethod(
    lambda *a, **k: ([os.path.join(REF, n) for n in sorted(os.listdir(REF))], ""))
QtWidgets.QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: hdr)
shown = []


def fake_exec(dlg):
    shown.append(dlg)
    dlg.resize(1000, 650)
    dlg.show()
    app.processEvents()
    dlg.grab().save(os.path.join(OUT, "5_series.png"))


ta.SeriesDialog.exec_ = fake_exec
w.run_irf_series()
while w.series_worker.isRunning():
    app.processEvents()
    w.series_worker.wait(50)
app.processEvents()
assert shown, "series dialog not shown"
rows = shown[0].rows
assert all("fit" in r for r in rows), [r.get("error") for r in rows]
print(ta.fr.series_table(rows))
assert sorted(os.listdir(hdr)) == ["header_11.00.dat", "header_2.00.dat", "header_6.00.dat"]

# a sample spectrum now finds its header from the series folder
w.restore_sample_setup()
w.load_spectrum(os.path.join(REF, "reference_11.00keV.asc"))
assert os.path.dirname(w.header_path) == hdr, w.header_path
w.close()
print("GUI test passed")
