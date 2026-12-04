"""
Drives the GUI: both tabs (spectrum analysis, resolution function), fits,
plot options, bad input, header series. Screenshots go to dev/screenshots (not in git).

    C:/Users/a/anaconda3/python.exe dev/test_gui.py
Without a visible window (no fonts in the screenshots):
    set QT_QPA_PLATFORM=offscreen
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from PyQt5 import QtCore, QtWidgets  # noqa: E402

import tau_analyzer as ta  # noqa: E402

OUT = os.path.join(HERE, "screenshots")
os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(HERE, "sample_data")
REF = os.path.join(DATA, "reference")

app = QtWidgets.QApplication(sys.argv)
# never touch the user's real settings
ta.SETTINGS_KEY = "TauSpectraAnalyzer_test"
QtCore.QSettings(ta.SETTINGS_KEY, ta.SETTINGS_KEY).clear()
errors = []
ta.FitPage._error = lambda self, title, msg: errors.append(f"{title}: {msg}")

w = ta.MainWindow()
w.resize(1450, 900)
w.show()
s, r = w.sample, w.irf


def wait_fit(page):
    page.run_fit()
    while page.busy():
        app.processEvents()
        page.worker.wait(50)
    app.processEvents()


def shot(page, name):
    w.pages.setCurrentWidget(page)
    app.processEvents()
    page.redraw()
    app.processEvents()
    w.grab().save(os.path.join(OUT, name + ".png"))


# ---------------- spectrum analysis tab
s.load_spectrum(os.path.join(DATA, "synthetic_11.00keV.asc"))
assert s.header_path.endswith("header11.00.dat"), "header not auto-loaded"
assert s.irf_table.rowCount() == 2
shot(s, "1_loaded")
wait_fit(s)
assert not errors, errors
print("sample fit: chi2 = %.3f, tau =" % s.fit.chi2, s.fit.result_lifetimes.round(1))
shot(s, "2_fit")

s.excl_edit.setText("3000-3100")
s.cb_irf.setChecked(True)
s.x_combo.setCurrentIndex(1)
wait_fit(s)
assert not errors, errors
shot(s, "3_fit_time_axis_irf")

# bad input must give a message, not a crash
s.excl_edit.setText("abc")
s.run_fit()
assert errors and "Exclusion" in errors[-1], errors
errors.clear()
s.excl_edit.setText("")
s.use_results()
for name, func in (("results.txt", s.fit.save), ("header_test.dat", s.fit.save_header)):
    ta.fr.run_captured(func, os.path.join(OUT, name))

# ---------------- resolution function tab
# own settings: loading a reference must not change the analysis tab
sample_frac, sample_stop = s.start_frac.value(), s.stop_ch.value()
w.pages.setCurrentWidget(r)
r.ref_combo.setEditText("synthetic reference")
r.ref_lifetimes.setText("180, 380")
r.ref_intensities.setText("")
r.save_reference()
r.irf_n.setValue(2)
r.irf_fwhm0.setValue(250)
r.generate_start_values()
r.load_spectrum(os.path.join(REF, "reference_6.00keV.asc"))
assert r.start_frac.value() == 0.0004, r.start_frac.value()
assert r.stop_ch.value() < 3000, ("stop channel not set for the reference", r.stop_ch.value())
r.bg_lo.setValue(6144)
r.bg_hi.setValue(8191)
r.apply_bg_range()
assert (s.start_frac.value(), s.stop_ch.value()) == (sample_frac, sample_stop), "tabs share settings"
shot(r, "4_irf_loaded")
wait_fit(r)
assert not errors, errors
f = r.fit
print("IRF fit: chi2 = %.3f, FWHM =" % f.chi2, f.result_irf_fwhms.round(1), "weights =",
      f.result_irf_amps.round(1), "shifts =", f.result_irf_shifts.round(1))
assert abs(f.result_irf_fwhms[0] - 255) < 8 and abs(f.result_irf_fwhms[1] - 420) < 40, f.result_irf_fwhms
shot(r, "5_irf_fit")
r.use_results()
assert abs(r.irf_table.value(0, 0) - f.result_irf_fwhms[0]) < 0.01

# series over all three energies, file dialogs answered by the test
hdr = os.path.join(OUT, "headers")
os.makedirs(hdr, exist_ok=True)
for old in os.listdir(hdr):
    os.remove(os.path.join(hdr, old))
QtWidgets.QFileDialog.getOpenFileNames = staticmethod(
    lambda *a, **k: ([os.path.join(REF, n) for n in sorted(os.listdir(REF))], ""))
QtWidgets.QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: hdr)
shown = []


def fake_exec(dlg):
    shown.append(dlg)
    dlg.resize(1000, 650)
    dlg.show()
    app.processEvents()
    dlg.grab().save(os.path.join(OUT, "6_series.png"))


ta.SeriesDialog.exec_ = fake_exec
r.run_irf_series()
while r.series_worker.isRunning():
    app.processEvents()
    r.series_worker.wait(50)
app.processEvents()
assert shown, "series dialog not shown"
rows = shown[0].rows
assert all("fit" in x for x in rows), [x.get("error") for x in rows]
print(ta.fr.series_table(rows))
assert sorted(os.listdir(hdr)) == ["header_11.00.dat", "header_2.00.dat", "header_6.00.dat"]

# the analysis tab now finds the new header by energy
s.load_spectrum(os.path.join(REF, "reference_11.00keV.asc"))
assert os.path.dirname(s.header_path) == hdr, s.header_path
w.close()
print("GUI test passed")
