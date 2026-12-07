"""
Drives the GUI: all tabs (spectrum analysis, series, resolution function), fits,
cut-out ranges, fit logs (written, reloaded, last settings restored), the resolution
function series, the Series tab (spectra folder + header folder), bad input. Works on copies of the sample data in dev/screenshots/work, so no fit
logs end up in dev/sample_data. Screenshots go to dev/screenshots (not in git).

    C:/Users/a/anaconda3/python.exe dev/test_gui.py
Without a visible window (no fonts in the screenshots):
    set QT_QPA_PLATFORM=offscreen
"""

import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from PyQt5 import QtCore, QtWidgets  # noqa: E402

import fitlog  # noqa: E402
import tau_analyzer as ta  # noqa: E402

OUT = os.path.join(HERE, "screenshots")
WORK = os.path.join(OUT, "work")
shutil.rmtree(WORK, ignore_errors=True)
shutil.copytree(os.path.join(HERE, "sample_data"), WORK,   # without fit logs from own trials
                ignore=shutil.ignore_patterns("*" + fitlog.SUFFIX))
DATA, REF = WORK, os.path.join(WORK, "reference")
HDR = os.path.join(WORK, "headers")
os.makedirs(HDR)

app = QtWidgets.QApplication(sys.argv)
# never touch the user's real settings
ta.SETTINGS_KEY = "TauSpectraAnalyzer_test"
QtCore.QSettings(ta.SETTINGS_KEY, ta.SETTINGS_KEY).clear()
errors = []
ta.FitPage._error = lambda self, title, msg: errors.append(f"{title}: {msg}")
shown = []


def fake_exec(dlg):
    shown.append(dlg)
    dlg.resize(1100, 700)
    dlg.show()
    app.processEvents()
    dlg.grab().save(os.path.join(OUT, f"series_{len(shown)}.png"))


ta.SeriesDialog.exec_ = fake_exec

w = ta.MainWindow()
w.resize(1450, 900)
w.show()
s, r = w.sample, w.irf


def wait(page, series=False):
    if not series:
        page.run_fit()
    worker = page.series_worker if series else page.worker
    while worker is not None and worker.isRunning():
        app.processEvents()
        worker.wait(50)
    app.processEvents()


def shot(page, name):
    w.pages.setCurrentWidget(page)
    app.processEvents()
    page.redraw()
    app.processEvents()
    w.grab().save(os.path.join(OUT, name + ".png"))


def entries(path):
    return fitlog.read_log(path).count(fitlog.SETTINGS_TAG)


# dark mode is the default; View > Dark mode switches to light and back
assert w.dark_action.isChecked() and ta.fg() == "#dcdcdc"
assert app.palette().color(app.palette().Window).value() < 128

# ---------------- spectrum analysis tab, fit log
spec_path = os.path.join(DATA, "synthetic_11.00keV.asc")
s.load_spectrum(spec_path)
assert os.path.exists(fitlog.log_path(spec_path)), "fit log not created on first load"
assert s.header_path.endswith("header11.00.dat"), ("header not auto-loaded", s.header_path)
wait(s)
assert not errors, errors
print("sample fit: chi2 = %.3f, tau =" % s.fit.chi2, s.fit.result_lifetimes.round(1))
shot(s, "1_fit")

# cut out a range (as a backscatter peak would be), time axis, IRF overlay
s.set_exclusions([(3000, 3100), (3050, 3150)])          # overlapping: merged
s.cb_irf.setChecked(True)
s.x_combo.setCurrentIndex(1)
wait(s)
assert not errors, errors
assert not ((s.fit.channels >= 3000) & (s.fit.channels <= 3150)).any(), "cut-out not applied"
shot(s, "2_fit_cut_out")
# automatic view shows at least 2 ns before the peak (time axis: t0 near 0)
ax = s._ax
assert ax.get_xlim()[0] <= -1.9, ax.get_xlim()
# mouse wheel: Shift zooms x only, Ctrl y only, over the residuals x only
x0, y0 = ax.get_xlim(), ax.get_ylim()
cx, cy = ax.transAxes.transform((0.5, 0.5))
s._on_wheel(cx, cy, 2, QtCore.Qt.ShiftModifier)
assert ax.get_ylim() == y0 and (ax.get_xlim()[1] - ax.get_xlim()[0]) < 0.8 * (x0[1] - x0[0])
x1 = ax.get_xlim()
s._on_wheel(cx, cy, -1, QtCore.Qt.ControlModifier)
assert ax.get_xlim() == x1 and ax.get_ylim() != y0
s._on_wheel(*s._axr.transAxes.transform((0.5, 0.5)), 1, QtCore.Qt.NoModifier)
assert ax.get_xlim() != x1
s._home()
assert s._ax.get_xlim()[0] <= -1.9

# collapsed boxes keep a summary; the fit button stays outside the scroll area
assert not s.cut_box.is_expanded() and not s.irf_box.is_expanded() and r.irf_box.is_expanded()
assert "151 channels cut" in s.cut_box.summary.text(), s.cut_box.summary.text()
assert "header11.00.dat" in s.irf_box.summary.text() and "2 Gaussians" in s.irf_box.summary.text()
assert not isinstance(s.fit_btn.parent().parent(), QtWidgets.QScrollArea)
assert s.fit_btn.visibleRegion().boundingRect().height() > 30, "fit button not visible"
s.cut_box.button.click()
assert s.cut_box.is_expanded() and s.cut_table.isVisible()
assert QtCore.QSettings(ta.SETTINGS_KEY, ta.SETTINGS_KEY).value("collapsed/cut_box") in (False, "false")
shot(s, "2b_cut_box_open")
s.cut_box.button.click()
assert entries(spec_path) == 2, fitlog.read_log(spec_path)

# bad input gives a message, not a crash
s.cut_table.add_row([None, 4200])
s.run_fit()
assert errors and "Cut-out" in errors[-1], errors
errors.clear()
s.cut_table.remove_selected()

# reloading restores the last fit settings from the log
s.start_frac.setValue(0.3)
s.set_exclusions([])
s.comp_table.set_rows([[100, False, None]])
s.load_spectrum(spec_path)
assert s.start_frac.value() == 0.5, s.start_frac.value()
assert s.read_exclusions() == [(3000, 3100), (3050, 3150)], s.read_exclusions()
assert s.comp_table.rowCount() == 3
assert "lifetime fit" in s.fitlog_view.toPlainText()
print("last settings restored from", fitlog.log_path(spec_path))

# fitting IRF widths with the fit start at 0.5 of the peak gives a warning
s._set_gaussians([ta.fr.IrfGaussian(g.fwhm, g.weight, g.shift, {"fwhms": True, "amps": False, "shifts": False})
                  for g in s.read_gaussians()], "header")
assert "fit start" in s.irf_box.summary.text(), s.irf_box.summary.text()
s.start_frac.setValue(0.01)
assert "fit start" not in s.irf_box.summary.text()
s.start_frac.setValue(0.5)
s.load_spectrum(spec_path)                                 # back to the logged settings

# plain data file (lab measurement: only counts), channel width set by hand, header by hand
PLAIN_FILE = os.path.join(WORK, "lab_sample.txt")
with open(PLAIN_FILE, "w") as f:
    f.write("\n".join(str(int(v)) for v in s.spectrum.spect) + "\n")
cw_ps = s.spectrum.channel_width * 1000
w.plain_data_dialog = lambda name="": False                # dialog cancelled: nothing loaded
s.load_spectrum(PLAIN_FILE)
assert s.spectrum_path == spec_path
ta.fr.PLAIN = ta.fr.PlainData(True, cw_ps)
s.load_spectrum(PLAIN_FILE)
assert s.spectrum_path == PLAIN_FILE and "unknown energy" in s.spec_info.text(), s.spec_info.text()
s.load_header(os.path.join(DATA, "header11.00.dat"))
s.run_fit()
wait(s)
assert not errors, errors
assert "plain data" in fitlog.read_log(PLAIN_FILE) and "unknown energy" in fitlog.read_log(PLAIN_FILE)
s.load_spectrum(spec_path)

# ---------------- resolution function tab
sample_frac = s.start_frac.value()
w.pages.setCurrentWidget(r)
r.ref_combo.setEditText("synthetic reference")
r.ref_lifetimes.setText("180, 380")
r.ref_intensities.setText("")
r.save_reference()
r.irf_n.setValue(2)
r.irf_fwhm0.setValue(250)
assert r.irf_table.rowCount() == 2, "table follows the Gaussians count"
ref6 = os.path.join(REF, "reference_6.00keV.asc")
r.load_spectrum(ref6)
assert r.start_frac.value() == 0.0004 and r.stop_ch.value() < 3000
r.bg_lo.setValue(6144)
r.bg_hi.setValue(8191)
r.apply_bg_range()
assert s.start_frac.value() == sample_frac, "tabs share settings"
wait(r)
assert not errors, errors
f = r.fit
print("IRF fit: chi2 = %.3f, FWHM =" % f.chi2, f.result_irf_fwhms.round(1), "weights =",
      f.result_irf_amps.round(1))
assert abs(f.result_irf_fwhms[0] - 255) < 8 and abs(f.result_irf_fwhms[1] - 420) < 40
assert "resolution function fit" in fitlog.read_log(ref6)
shot(r, "3_irf_fit")

# resolution function series -> headers
ref_files = [os.path.join(REF, n) for n in sorted(os.listdir(REF)) if n.endswith(".asc")]
QtWidgets.QFileDialog.getOpenFileNames = staticmethod(lambda *a, **k: (ref_files, ""))
QtWidgets.QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: HDR)
r.run_irf_series()
wait(r, series=True)
rows = shown[-1].rows
assert all("fit" in x for x in rows), [x.get("error") for x in rows]
assert sorted(os.listdir(HDR)) == ["header_11.00.dat", "header_2.00.dat", "header_6.00.dat"]
print(ta.fr.series_table(rows))

# ---------------- series tab: spectra folder + header folder, settings from the analysis tab
w.pages.setCurrentWidget(s)
s.load_spectrum(os.path.join(REF, "reference_2.00keV.asc"))
s.comp_table.set_rows([[150, False, None], [400, False, None]])
s.start_frac.setValue(0.5)
s.stop_ch.setValue(s.spectrum.peak_channel + 3000)
s.set_exclusions([])
s.bg_lo.setValue(6144)
s.bg_hi.setValue(8191)
s.apply_bg_range()
ser = w.series
ser._error = lambda title, msg: errors.append(f"{title}: {msg}")
w.pages.setCurrentWidget(ser)
ser.spec_dir.setText(REF)
ser.filter_edit.setText("*.asc")
ser.header_dir.setText(HDR)
ser.scan()
assert [e["file"] for e in ser.entries] == [os.path.basename(p) for p in sorted(
    ref_files, key=lambda p: float(p.split("_")[-1][:-7]))], [e["file"] for e in ser.entries]
assert all(e["header"] for e in ser.entries), ser.header_info.text()
assert "reference_2.00keV.asc" in ser.settings_info.text()
before = {p: entries(p) for p in ref_files}
ser.table.item(0, 0).setCheckState(QtCore.Qt.Unchecked)   # leave out 2 keV
ser.run_fit()
wait(ser, series=True)
assert not errors, errors
rows = ser.rows
assert len(rows) == 2 and all("fit" in x for x in rows), [x.get("error") for x in rows]
print(ta.fr.sample_series_table(rows))
for e in ser.entries:
    p = e["path"]
    n = 0 if e["file"].startswith("reference_2.00") else 1
    assert entries(p) == before[p] + n, ("series entry in fit log", p)
    if n:
        assert fitlog.last_settings(p, "sample")["header"].startswith(HDR)
        assert e["result_status"].startswith("χ²"), e
assert ser.table.columnCount() > 4
w.grab().save(os.path.join(OUT, "4_series_tab.png"))
# own series settings: copied from the analysis tab, then independent of it
ser.copy_from_analysis()
assert ser.src_own.isChecked() and ser.src_stack.currentIndex() == 1
own = ser.own_settings()
assert own["stop_offset"] == 3000 and own["bg_mode"] == "range" and own["bg_lo"] == 6144, own
assert [c[0] for c in own["components"]] == [150, 400], own
s.comp_table.set_rows([[999, True, None]])                # must not affect the series now
s.start_frac.setValue(0.2)
ser.own_cut.add_row([2500, 2600])                        # cut-out relative to the peak
ser.own_irf["fwhms"].setChecked(True)
ser._check_all(True)
before = {p: entries(p) for p in ref_files}
ser.run_fit()
wait(ser, series=True)
assert not errors, errors
rows = ser.rows
assert len(rows) == 3 and all("fit" in x for x in rows), [x.get("error") for x in rows]
for x in rows:
    peak = x["spectrum"].peak_channel
    assert x["request"].exclusions == [(peak + 2500, peak + 2600)], x["request"].exclusions
    assert x["request"].stop_channel == peak + 3000
    assert x["request"].start_fraction == 0.5
    assert all(g.free["fwhms"] and not g.free["amps"] for g in x["request"].gaussians)
    assert abs(x["fit"].result_lifetimes[0] - 180) < 15, x["fit"].result_lifetimes
for p in ref_files:
    assert entries(p) == before[p] + 1
    log = fitlog.read_log(p)
    assert "SERIES FIT (" in log and "fit settings from: own series settings" in log, log[-1500:]
    ser_d = fitlog.last_settings(p, "sample")["series"]
    assert ser_d["total"] == 3 and ser_d["settings_from"].startswith("own") and ser_d["header_folder"] == HDR
# all spectra of one series share the series id
assert len({fitlog.last_settings(p, "sample")["series"]["started"] for p in ref_files}) == 1
irf_log = fitlog.read_log(ref6)
assert "resolution function fit  –  SERIES FIT (2 of 3)" in irf_log, irf_log[-2500:]
assert "fit settings from: Resolution function tab (set up with reference_6.00keV.asc)" in irf_log
print(ta.fr.sample_series_table(rows))
ser.save_settings()
st = QtCore.QSettings(ta.SETTINGS_KEY, ta.SETTINGS_KEY)
assert st.value("series/use_own") in (True, "true")
assert '"cut_out": [[2500, 2600]]' in st.value("series/own_settings")
w.grab().save(os.path.join(OUT, "5_series_own_settings.png"))
w.dark_action.setChecked(False)                          # light mode
assert ta.fg() == "#000000" and app.palette().color(app.palette().Window).value() > 128
assert QtCore.QSettings(ta.SETTINGS_KEY, ta.SETTINGS_KEY).value("dark_mode") in (False, "false")
w.grab().save(os.path.join(OUT, "6_light_mode.png"))
w.pages.setCurrentWidget(s)
app.processEvents()
w.grab().save(os.path.join(OUT, "7_light_mode_fit.png"))
w.dark_action.setChecked(True)
w.pages.setCurrentWidget(ser)
ser.src_analysis.setChecked(True)
assert ser.src_stack.currentIndex() == 0

# MePS spectra (other beam system): a temperature series at 6 keV, read without conversion
MEPS = os.path.join(WORK, "meps")
os.makedirs(MEPS)
data6 = ta.fr.load_spectrum(ref6)[0].spect                # time order
for i, temp in enumerate((150.0, 295.15, 400.0), 1):
    with open(os.path.join(MEPS, f"{i}_Ref_6.00keV_{temp:.2f}K_5.0Mio_PALS_01.12.26_1{i}.00.00.dat"), "w") as f:
        f.write(f"{i}_Ref_6.00keV_{temp:.2f}K_5.0Mio_0.003ns\n" + "\n".join(str(int(v)) for v in data6) + "\n")
    with open(os.path.join(MEPS, f"{i}_Ref_6.00keV_{temp:.2f}K_5.0Mio_Measurement_Parameter_01.12.26.dat"),
              "w") as f:
        f.write("Date                         01.12.26\n")
ser.spec_dir.setText(MEPS)
ser.filter_edit.setText("*.asc;*PALS*.dat")
ser.header_dir.setText(HDR)
ser.scan()
assert len(ser.entries) == 3 and all(e["header"] for e in ser.entries), [e.get("error") for e in ser.entries]
assert [ser.table.item(i, 2).text() for i in range(3)] == ["150", "295.15", "400"]
ser.src_own.setChecked(True)                             # own series settings
ser.run_fit()
wait(ser, series=True)
assert not errors, errors
assert all("fit" in x for x in ser.rows), [x.get("error") for x in ser.rows]
assert ser.x_combo.currentData() == "temperature"
assert ser.figure.axes[0].get_xlabel() == "temperature (K)"
mlog = fitlog.read_log(ser.entries[0]["path"])
assert "temperature: 150 K" in mlog and "format: MePS" in mlog and "SERIES FIT (1 of 3)" in mlog
print(ta.fr.sample_series_table(ser.rows))
w.grab().save(os.path.join(OUT, "8_meps_temperature_series.png"))
s.load_spectrum(ser.entries[1]["path"])
assert "Temperature: 295.15 K" in s.spec_info.text() and "Format: MePS" in s.spec_info.text()
w.pages.setCurrentWidget(ser)

# single spectra from different folders, header files chosen by hand, no header folder
meps_path = ser.entries[0]["path"]
ser.clear_list()
assert not ser.entries and ser.spec_dir.text() == ""
ser.header_dir.setText(os.path.join(WORK, "nope"))
ser.add_files([ref_files[1], meps_path])
ser.add_files([meps_path])                                 # no duplicates
assert len(ser.entries) == 2 and "from 2 folders" in ser.table_info.text(), ser.table_info.text()
assert all(e["header"] is None for e in ser.entries)
for i, e in enumerate(ser.entries):
    assert ser.set_header([i], ta.fr.find_header([HDR], e["energy"]))
assert all(e["manual_header"] for e in ser.entries) and "(by hand)" in ser.table.item(0, 3).text()
assert "2 set by hand" in ser.header_info.text(), ser.header_info.text()
ser._check_all(True)
ser.run_fit()
wait(ser, series=True)
assert not errors, errors
assert len(ser.rows) == 2 and all("fit" in x for x in ser.rows), [x.get("error") for x in ser.rows]
mlog = fitlog.read_log(meps_path)
assert "spectra folders:" in mlog and "header files chosen by hand for 2 of 2 spectra" in mlog, mlog[-1500:]
# kept between sessions
import json
assert os.path.normcase(os.path.abspath(meps_path)) in [
    os.path.normcase(x) for x in json.loads(ser.settings.value("series/added_files"))]
ser.spec_dir.setText(REF)                                  # scanning keeps the added MePS spectrum
ser.filter_edit.setText("*.asc")
ser.scan()
assert len(ser.entries) == len(ref_files) + 1, len(ser.entries)
assert ser.entries[[e["path"] for e in ser.entries].index(meps_path)]["manual_header"]
ser.table.selectRow(0)
ser.remove_selected()
assert len(ser.entries) == len(ref_files)
ser.reset_headers(range(len(ser.entries)))
assert not ser.manual_headers
w.grab().save(os.path.join(OUT, "9_series_single_files.png"))

# plain data file in the series: header by hand
ser.add_files([PLAIN_FILE])
i = [e["path"] for e in ser.entries].index(os.path.abspath(PLAIN_FILE))
assert ser.entries[i]["header"] is None and ser.table.item(i, 1).text() == ""
assert ser.set_header([i], os.path.join(DATA, "header11.00.dat"))
ser._check_all(False)
ser.table.item(i, 0).setCheckState(QtCore.Qt.Checked)
ser.run_fit()
wait(ser, series=True)
assert not errors, errors
assert len(ser.rows) == 1 and "fit" in ser.rows[0], ser.rows[0].get("error")
ser.table.selectRow([e["path"] for e in ser.entries].index(os.path.abspath(PLAIN_FILE)))
ser.remove_selected()
ta.fr.PLAIN = ta.fr.PlainData()

# missing header folder gives a message
ser.header_dir.setText(os.path.join(WORK, "nope"))
ser.update_headers()
ser.run_fit()
assert errors and "header folder" in errors[-1], errors
errors.clear()
w.close()
print("GUI test passed")
