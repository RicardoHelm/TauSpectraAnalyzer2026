"""
Tau Spectra Analyzer - GUI for fitting positron lifetime spectra with the pleps library.

Load a PLEPS spectrum (.asc) and a resolution function (header file or start
values), set lifetime start values, fit range and background, run the fit and
look at data, model, components and residuals. Results, header and plot can be saved.

Run:  python tau_analyzer.py [spectrum.asc] [header.dat]
Requires: numpy, scipy, matplotlib, PyQt5
"""

from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

import fit_runner as fr

APP_NAME = "Tau Spectra Analyzer"
SETTINGS_KEY = "TauSpectraAnalyzer"
SPECTRUM_FILTER = "PLEPS spectra (*.asc *.dat);;All files (*)"
HEADER_FILTER = "Header files (header*.dat *.dat);;All files (*)"
COMPONENT_COLORS = ["#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf"]

DEFAULT_COMPONENTS = [fr.Component(150), fr.Component(400), fr.Component(1800)]
DEFAULT_GAUSSIANS = [fr.IrfGaussian(250.0, 100.0, 0.0)]
# reference samples for the resolution function fit: name -> (lifetimes ps, intensities % or None)
DEFAULT_REFERENCES = {"YSZ (178, 380 ps)": ([178.0, 380.0], None)}


def fmt_pm(v: float, s: float) -> str:
    """'value ± sigma', rounded to 2 significant digits of sigma."""
    if not (np.isfinite(s) and s > 0):
        return f"{v:.6g}"
    d = max(0, 1 - int(np.floor(np.log10(s))))
    return f"{v:.{d}f} ± {s:.{d}f}"


def spin(lo, hi, value, decimals=0, step=1.0, suffix=""):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    w.setKeyboardTracking(False)
    if suffix:
        w.setSuffix(suffix)
    return w


class FitWorker(QtCore.QThread):
    """Runs pleps.fit outside the GUI thread."""
    done = QtCore.pyqtSignal(object, str)
    failed = QtCore.pyqtSignal(str, str)

    def __init__(self, request, spectrum):
        super().__init__()
        self.request, self.spectrum = request, spectrum

    def run(self):
        try:
            fit, log = fr.run_fit(self.request, self.spectrum)
        except fr.PlepsError as e:
            self.failed.emit(str(e), e.log)
        except Exception as e:      # never let an error kill the thread silently
            self.failed.emit(f"{type(e).__name__}: {e}", "")
        else:
            self.done.emit(fit, log)


class SeriesWorker(QtCore.QThread):
    """Runs fit_runner.irf_series outside the GUI thread."""
    progress = QtCore.pyqtSignal(int, int, str)
    done = QtCore.pyqtSignal(object)

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.cancel = False

    def run(self):
        try:
            rows = fr.irf_series(progress=self.progress.emit, cancelled=lambda: self.cancel,
                                 **self.kwargs)
        except Exception as e:      # report instead of losing the thread
            rows = [{"file": "-", "path": "", "energy": np.nan, "error": f"{type(e).__name__}: {e}",
                     "log": ""}]
        self.done.emit(rows)


class SeriesDialog(QtWidgets.QDialog):
    """Results of a resolution function series: table and effective FWHM vs energy."""

    def __init__(self, parent, rows, out_dir):
        super().__init__(parent)
        self.setWindowTitle("Resolution function series")
        self.resize(1000, 650)
        self.rows = rows
        lay = QtWidgets.QVBoxLayout(self)
        ok = [r for r in rows if "fit" in r]
        lay.addWidget(QtWidgets.QLabel(
            f"{len(ok)} of {len(rows)} reference spectra fitted, header files written to <b>{out_dir}</b>"))
        text = fr.series_table(rows).split("\n")
        head, body = text[0].split("\t"), [line.split("\t") for line in text[1:]]
        t = QtWidgets.QTableWidget(len(body), len(head))
        t.setHorizontalHeaderLabels(head)
        t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for i, cells in enumerate(body):
            for j, c in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(c)
                if c.startswith("ERROR"):
                    item.setForeground(QtGui.QColor("#d62728"))
                    item.setToolTip(c)
                t.setItem(i, j, item)
        t.resizeColumnsToContents()
        split = QtWidgets.QSplitter(Qt.Vertical)
        split.addWidget(t)
        if ok:
            fig = Figure(figsize=(6, 3), layout="constrained")
            canvas = FigureCanvasQTAgg(fig)
            ax = fig.add_subplot(111)
            e = [r["energy"] for r in ok]
            ax.plot(e, [r["eff_fwhm"] for r in ok], "o-", color="black", label="effective FWHM")
            n = max(len(r["fit"].result_irf_fwhms) for r in ok)
            for j in range(n):
                pts = [(r["energy"], r["fit"].result_irf_fwhms[j]) for r in ok
                       if len(r["fit"].result_irf_fwhms) > j]
                ax.plot(*zip(*pts), "s--", ms=4, lw=0.8, label=f"FWHM Gaussian {j + 1}")
            ax.set_xlabel("energy (keV)")
            ax.set_ylabel("FWHM (ps)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            split.addWidget(canvas)
        lay.addWidget(split, 1)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Copy table")
        b.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(fr.series_table(rows)))
        row.addWidget(b)
        b = QtWidgets.QPushButton("Open header folder")
        b.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(out_dir)))
        row.addWidget(b)
        row.addStretch(1)
        b = QtWidgets.QPushButton("Close")
        b.clicked.connect(self.accept)
        row.addWidget(b)
        lay.addLayout(row)


class CheckCell(QtWidgets.QWidget):
    """Centered check box for a table cell."""
    toggled = QtCore.pyqtSignal(bool)

    def __init__(self, checked=False, tooltip=""):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setAlignment(Qt.AlignCenter)
        self.box = QtWidgets.QCheckBox()
        self.box.setChecked(checked)
        self.box.setToolTip(tooltip)
        self.box.toggled.connect(self.toggled)
        lay.addWidget(self.box)

    def isChecked(self):
        return self.box.isChecked()

    def setChecked(self, on):
        self.box.setChecked(on)


class NumTable(QtWidgets.QTableWidget):
    """Table of number cells and check boxes; columns given as (title, kind, tooltip)
    with kind 'num' or 'check'."""
    changed = QtCore.pyqtSignal()

    def __init__(self, columns):
        super().__init__(0, len(columns))
        self.kinds = [c[1] for c in columns]
        self.setHorizontalHeaderLabels([c[0] for c in columns])
        for i, c in enumerate(columns):
            self.horizontalHeaderItem(i).setToolTip(c[2])
        hh = self.horizontalHeader()
        for i, kind in enumerate(self.kinds):
            hh.setSectionResizeMode(i, QtWidgets.QHeaderView.Stretch if kind == "num"
                                    else QtWidgets.QHeaderView.ResizeToContents)
        self.verticalHeader().setDefaultSectionSize(24)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.itemChanged.connect(lambda *_: self.changed.emit())

    def add_row(self, values):
        r = self.rowCount()
        self.blockSignals(True)
        self.insertRow(r)
        for c, (kind, v) in enumerate(zip(self.kinds, values)):
            if kind == "num":
                self.setItem(r, c, QtWidgets.QTableWidgetItem("" if v is None else f"{v:.6g}"))
            else:
                cell = CheckCell(bool(v))
                cell.toggled.connect(lambda *_: self.changed.emit())
                self.setCellWidget(r, c, cell)
        self.blockSignals(False)
        self.fit_height()
        self.changed.emit()

    def set_rows(self, rows):
        self.blockSignals(True)
        self.setRowCount(0)
        self.blockSignals(False)
        for row in rows:
            self.add_row(row)
        self.fit_height()
        self.changed.emit()

    def remove_selected(self):
        rows = sorted({i.row() for i in self.selectedIndexes()}, reverse=True) or [self.rowCount() - 1]
        for r in rows:
            if r >= 0:
                self.removeRow(r)
        self.fit_height()
        self.changed.emit()

    def fit_height(self):
        h = self.horizontalHeader().height() + 24 * max(self.rowCount(), 1) + 2 * self.frameWidth()
        self.setFixedHeight(h + 2)

    def value(self, r, c):
        """Number in cell (r, c), None if empty. Raises ValueError for text."""
        if self.kinds[c] == "check":
            return self.cellWidget(r, c).isChecked()
        item = self.item(r, c)
        text = item.text().strip().replace(",", ".") if item else ""
        if not text:
            return None
        v = float(text)
        if not np.isfinite(v):
            raise ValueError(text)
        return v


class PlotToolbar(NavigationToolbar2QT):
    """Matplotlib toolbar whose Home button rescales to the current data."""

    def __init__(self, canvas, parent, on_home):
        self._on_home = on_home
        super().__init__(canvas, parent)

    def home(self, *args):
        self._on_home()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1450, 900)
        self.setAcceptDrops(True)
        self.settings = QtCore.QSettings(SETTINGS_KEY, SETTINGS_KEY)
        self.spectrum = None          # pleps.spectrum
        self.spectrum_path = ""
        self.header_path = ""
        self.irf_source = "start values"
        self.fit = None               # last successful pleps.fit
        self.fit_spectrum = None      # spectrum object the fit belongs to
        self.worker = None
        self.pick = None              # (kind, first channel or None) while picking in the plot
        self._keep_view = False       # keep zoom on the next redraw
        self._redraw_timer = QtCore.QTimer(self, singleShot=True, interval=60)
        self._redraw_timer.timeout.connect(self.redraw)
        self._build_ui()
        self._restore()
        self.redraw()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        panel = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(panel)
        pv.setContentsMargins(4, 4, 4, 4)

        # ---- spectrum
        box = QtWidgets.QGroupBox("Spectrum")
        bl = QtWidgets.QVBoxLayout(box)
        b = QtWidgets.QPushButton("Open spectrum…")
        b.clicked.connect(self.open_spectrum_dialog)
        bl.addWidget(b)
        self.spec_info = QtWidgets.QLabel("No spectrum loaded.\nDrop a .asc file on the window.")
        self.spec_info.setWordWrap(True)
        self.spec_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bl.addWidget(self.spec_info)
        pv.addWidget(box)

        # ---- resolution function
        box = QtWidgets.QGroupBox("Resolution function (Gaussians)")
        bl = QtWidgets.QVBoxLayout(box)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Open header…")
        b.clicked.connect(self.open_header_dialog)
        row.addWidget(b)
        self.auto_header_cb = QtWidgets.QCheckBox("Auto-load by energy")
        self.auto_header_cb.setToolTip("When a spectrum is loaded, look for header<energy>.dat in the\n"
                                       "folder of the last header and in the spectrum folder.")
        row.addWidget(self.auto_header_cb)
        bl.addLayout(row)
        self.irf_label = QtWidgets.QLabel()
        self.irf_label.setWordWrap(True)
        bl.addWidget(self.irf_label)
        self.irf_table = NumTable([
            ("FWHM (ps)", "num", "Full width at half maximum of the Gaussian"),
            ("fit", "check", "Fit this width"),
            ("weight (%)", "num", "Area weight; all weights must sum to 100 %"),
            ("fit", "check", "Fit this weight"),
            ("shift (ps)", "num", "Position relative to time zero"),
            ("fit", "check", "Fit this shift (one shift must stay fixed unless t0 is fixed)"),
        ])
        self.irf_table.changed.connect(self._on_irf_edited)
        bl.addWidget(self.irf_table)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("+", lambda: self.irf_table.add_row([300.0, False, 0.0, False, 0.0, False])),
                           ("−", self.irf_table.remove_selected)):
            b = QtWidgets.QToolButton(text=text)
            b.clicked.connect(slot)
            row.addWidget(b)
        self.irf_sum = QtWidgets.QLabel()
        row.addWidget(self.irf_sum, 1)
        b = QtWidgets.QPushButton("Reload header")
        b.setToolTip("Discard edits and load the values of the header file again")
        b.clicked.connect(lambda: self.header_path and self.load_header(self.header_path))
        row.addWidget(b)
        bl.addLayout(row)
        pv.addWidget(box)

        # ---- resolution function fit with a reference sample
        box = QtWidgets.QGroupBox("Resolution function fit (reference sample)")
        box.setToolTip("Fit the Gaussians of the resolution function to a reference sample with\n"
                       "known lifetimes and save the result as header file(s).")
        gl = QtWidgets.QGridLayout(box)
        self.ref_combo = QtWidgets.QComboBox()
        self.ref_combo.setEditable(True)
        self.ref_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.ref_combo.setToolTip("Reference sample; type a new name and press Save to add one")
        self.ref_combo.activated.connect(self._on_ref_selected)
        gl.addWidget(QtWidgets.QLabel("Reference:"), 0, 0)
        gl.addWidget(self.ref_combo, 0, 1, 1, 2)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Save", self.save_reference), ("Delete", self.delete_reference)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        gl.addLayout(row, 0, 3)
        self.ref_lifetimes = QtWidgets.QLineEdit()
        self.ref_lifetimes.setPlaceholderText("e.g. 178, 380")
        self.ref_lifetimes.setToolTip("Known lifetimes of the reference sample (ps); fixed in the fit")
        gl.addWidget(QtWidgets.QLabel("Lifetimes (ps):"), 1, 0)
        gl.addWidget(self.ref_lifetimes, 1, 1, 1, 3)
        self.ref_intensities = QtWidgets.QLineEdit()
        self.ref_intensities.setPlaceholderText("free (empty) or e.g. 80, 20")
        self.ref_intensities.setToolTip("Known intensities (%), one per lifetime; leave empty to fit them")
        gl.addWidget(QtWidgets.QLabel("Intensities (%):"), 2, 0)
        gl.addWidget(self.ref_intensities, 2, 1, 1, 3)
        self.irf_n = QtWidgets.QSpinBox()
        self.irf_n.setRange(1, 7)
        self.irf_n.setValue(3)
        self.irf_fwhm0 = spin(10, 5000, 250, 0, 10, " ps")
        self.irf_fwhm0.setToolTip("Start FWHM; the other Gaussians start wider and weaker")
        gl.addWidget(QtWidgets.QLabel("Gaussians:"), 3, 0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.irf_n)
        row.addWidget(QtWidgets.QLabel("start FWHM"))
        row.addWidget(self.irf_fwhm0, 1)
        gl.addLayout(row, 3, 1, 1, 3)
        row = QtWidgets.QHBoxLayout()
        self.irf_free = {}
        for key, text in (("fwhms", "widths"), ("amps", "weights"), ("shifts", "shifts")):
            cb = QtWidgets.QCheckBox(text)
            cb.setChecked(True)
            self.irf_free[key] = cb
            row.addWidget(cb)
        row.addStretch(1)
        gl.addWidget(QtWidgets.QLabel("Fit:"), 4, 0)
        gl.addLayout(row, 4, 1, 1, 3)
        self.irf_start_frac = spin(0.0001, 1.0, 0.0004, 4, 0.0001)
        self.irf_start_frac.setToolTip("Start fraction of the peak for the IRF fit; low, so the rising\n"
                                       "edge (which shows the resolution best) is in the fit")
        gl.addWidget(QtWidgets.QLabel("Start fraction:"), 5, 0)
        gl.addWidget(self.irf_start_frac, 5, 1)
        self.header_pattern = QtWidgets.QLineEdit(fr.DEFAULT_HEADER_PATTERN)
        self.header_pattern.setToolTip("Header file name: {E} = energy in keV (e.g. {E:.2f} → 4.00),\n"
                                       "{name} = sample name")
        gl.addWidget(QtWidgets.QLabel("Header name:"), 6, 0)
        gl.addWidget(self.header_pattern, 6, 1, 1, 3)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Set up IRF fit")
        b.setToolTip("Put the reference lifetimes (fixed) and IRF start values into the tables;\n"
                     "then check fit range and background and press Run fit")
        b.clicked.connect(self.setup_irf_fit)
        row.addWidget(b)
        b = QtWidgets.QPushButton("Fit series…")
        b.setToolTip("Fit several reference spectra (e.g. all energies) with the current settings\n"
                     "and write one header file each. Stop channel and exclusions keep their\n"
                     "distance to the peak, the background is the mean of the background range.")
        b.clicked.connect(self.run_irf_series)
        row.addWidget(b)
        b = QtWidgets.QPushButton("Restore sample")
        b.setToolTip("Put back the lifetime components and start fraction from before 'Set up IRF fit'")
        b.clicked.connect(self.restore_sample_setup)
        row.addWidget(b)
        gl.addLayout(row, 7, 0, 1, 4)
        pv.addWidget(box)

        # ---- lifetime components
        box = QtWidgets.QGroupBox("Lifetime components")
        bl = QtWidgets.QVBoxLayout(box)
        self.comp_table = NumTable([
            ("τ (ps)", "num", "Start value of the lifetime (or its value if fixed)"),
            ("fix τ", "check", "Keep this lifetime fixed"),
            ("I (%)", "num", "Fixed intensity in %; leave empty for a free intensity"),
        ])
        self.comp_table.changed.connect(self._settings_changed)
        bl.addWidget(self.comp_table)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("+", lambda: self.comp_table.add_row([1000.0, False, None])),
                           ("−", self.comp_table.remove_selected)):
            b = QtWidgets.QToolButton(text=text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        b = QtWidgets.QPushButton("Use fit results")
        b.setToolTip("Copy the fitted lifetimes and IRF values into the start values")
        b.clicked.connect(self.use_results)
        row.addWidget(b)
        bl.addLayout(row)
        pv.addWidget(box)

        # ---- fit range
        box = QtWidgets.QGroupBox("Fit range")
        fl = QtWidgets.QGridLayout(box)
        self.start_frac = spin(0.0001, 1.0, 0.5, 4, 0.05)
        self.start_frac.setToolTip("The fit starts at the first channel left of the peak where the\n"
                                   "counts fall to this fraction of the peak.")
        self.start_ch_label = QtWidgets.QLabel()
        fl.addWidget(QtWidgets.QLabel("Start at fraction of peak:"), 0, 0)
        fl.addWidget(self.start_frac, 0, 1)
        fl.addWidget(self.start_ch_label, 0, 2)
        self.stop_ch = spin(1, 10 ** 6, 1000, 0, 10)
        fl.addWidget(QtWidgets.QLabel("Stop channel:"), 1, 0)
        fl.addWidget(self.stop_ch, 1, 1)
        fl.addWidget(self._pick_button("stop", "Click in the plot to set the stop channel"), 1, 2)
        self.excl_edit = QtWidgets.QLineEdit()
        self.excl_edit.setPlaceholderText("e.g. 3000-3100, 5200-5300")
        self.excl_edit.setToolTip("Channel ranges left out of the fit")
        fl.addWidget(QtWidgets.QLabel("Exclude channels:"), 2, 0)
        fl.addWidget(self.excl_edit, 2, 1)
        fl.addWidget(self._pick_button("excl", "Click twice in the plot to add an exclusion range"), 2, 2)
        for w in (self.start_frac, self.stop_ch):
            w.valueChanged.connect(self._settings_changed)
        self.excl_edit.editingFinished.connect(self._settings_changed)
        pv.addWidget(box)

        # ---- background and t0
        box = QtWidgets.QGroupBox("Background and time zero")
        gl = QtWidgets.QGridLayout(box)
        self.bg_value = spin(0, 1e9, 1.0, 3, 1.0, " counts")
        self.bg_fixed = QtWidgets.QCheckBox("fixed")
        gl.addWidget(QtWidgets.QLabel("Background:"), 0, 0)
        gl.addWidget(self.bg_value, 0, 1)
        gl.addWidget(self.bg_fixed, 0, 2)
        self.bg_lo = spin(0, 10 ** 6, 0, 0, 100)
        self.bg_hi = spin(0, 10 ** 6, 0, 0, 100)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.bg_lo)
        row.addWidget(QtWidgets.QLabel("–"))
        row.addWidget(self.bg_hi)
        gl.addWidget(QtWidgets.QLabel("Mean of channels:"), 1, 0)
        gl.addLayout(row, 1, 1)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Apply")
        b.setToolTip("Set the background to the mean counts of this channel range")
        b.clicked.connect(self.apply_bg_range)
        row.addWidget(b)
        row.addWidget(self._pick_button("bg", "Click twice in the plot to choose the range"))
        gl.addLayout(row, 1, 2)
        self.t0_fixed = QtWidgets.QCheckBox("fixed")
        self.t0_value = spin(-10 ** 6, 10 ** 6, 0, 2, 0.5, " ch")
        self.t0_value.setToolTip("Time zero channel; only used when fixed (otherwise it is fitted)")
        gl.addWidget(QtWidgets.QLabel("Time zero:"), 2, 0)
        gl.addWidget(self.t0_value, 2, 1)
        gl.addWidget(self.t0_fixed, 2, 2)
        for w in (self.bg_value, self.bg_lo, self.bg_hi, self.t0_value):
            w.valueChanged.connect(self._settings_changed)
        for w in (self.bg_fixed, self.t0_fixed):
            w.toggled.connect(self._settings_changed)
        pv.addWidget(box)

        self.fit_btn = QtWidgets.QPushButton("Run fit  (F5)")
        self.fit_btn.setMinimumHeight(36)
        f = self.fit_btn.font()
        f.setBold(True)
        self.fit_btn.setFont(f)
        self.fit_btn.clicked.connect(self.run_fit)
        QtWidgets.QShortcut(QtGui.QKeySequence("F5"), self, activated=self.run_fit)
        pv.addWidget(self.fit_btn)
        pv.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(430)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # ---- plot
        plot_w = QtWidgets.QWidget()
        plv = QtWidgets.QVBoxLayout(plot_w)
        plv.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(8, 6), layout="none")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("button_press_event", self._on_plot_click)
        self.toolbar = PlotToolbar(self.canvas, self, self._home)
        opts = QtWidgets.QHBoxLayout()
        opts.addWidget(QtWidgets.QLabel("X axis:"))
        self.x_combo = QtWidgets.QComboBox()
        self.x_combo.addItems(["channel", "time (ns)"])
        self.x_combo.setToolTip("Time axis: (channel − t0) × channel width; t0 from the fit\n"
                                "(or the fixed value / peak channel before a fit)")
        opts.addWidget(self.x_combo)
        self.cb_components = QtWidgets.QCheckBox("components")
        self.cb_irf = QtWidgets.QCheckBox("resolution function")
        self.cb_legend = QtWidgets.QCheckBox("legend")
        self.cb_logy = QtWidgets.QCheckBox("log y")
        self.cb_fitrange = QtWidgets.QCheckBox("zoom to fit range")
        for cb, on in ((self.cb_components, True), (self.cb_irf, False), (self.cb_legend, True),
                       (self.cb_logy, True), (self.cb_fitrange, True)):
            cb.setChecked(on)
            cb.toggled.connect(self.redraw)
            opts.addWidget(cb)
        self.x_combo.currentIndexChanged.connect(self.redraw)
        opts.addStretch(1)
        plv.addWidget(self.toolbar)
        plv.addLayout(opts)
        plv.addWidget(self.canvas, 1)

        # ---- results and log
        tabs = QtWidgets.QTabWidget()
        res_w = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(res_w)
        rl.setContentsMargins(4, 4, 4, 4)
        self.res_summary = QtWidgets.QLabel("No fit yet.")
        self.res_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.res_summary.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.res_summary.setWordWrap(True)
        res_row = QtWidgets.QHBoxLayout()
        res_row.addWidget(self.res_summary, 1)
        self.res_table = QtWidgets.QTableWidget(0, 2)
        self.res_table.setHorizontalHeaderLabels(["τ (ps)", "I (%)"])
        self.res_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.res_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.res_table.verticalHeader().setDefaultSectionSize(22)
        res_row.addWidget(self.res_table, 1)
        rl.addLayout(res_row, 1)
        row = QtWidgets.QHBoxLayout()
        for text, slot, tip in (
                ("Copy results", self.copy_results, "Copy all values as a tab-separated table (Excel)"),
                ("Save results…", self.save_results, "Fit settings and results as text (pleps fit.save)"),
                ("Save header…", self.save_header, "PLEPS header file with the fitted IRF and lifetimes"),
                ("Save plot…", self.save_plot, "Save the figure (PDF, PNG, SVG)")):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        rl.addLayout(row)
        tabs.addTab(res_w, "Results")
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        tabs.addTab(self.log, "Log")
        self.tabs = tabs

        self.right_split = QtWidgets.QSplitter(Qt.Vertical)
        self.right_split.addWidget(plot_w)
        self.right_split.addWidget(tabs)
        self.right_split.setStretchFactor(0, 3)
        self.right_split.setStretchFactor(1, 1)
        self.main_split = QtWidgets.QSplitter(Qt.Horizontal)
        self.main_split.addWidget(scroll)
        self.main_split.addWidget(self.right_split)
        self.main_split.setStretchFactor(1, 1)
        self.setCentralWidget(self.main_split)
        self.statusBar()

    def _pick_button(self, kind, tip):
        b = QtWidgets.QToolButton(text="⌖ pick")
        b.setToolTip(tip + " (Esc cancels)")
        b.clicked.connect(lambda: self.start_pick(kind))
        return b

    # ------------------------------------------------------------ settings
    def _restore(self):
        s = self.settings
        geo = s.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        self.main_split.setSizes([440, 1000])
        self.right_split.setSizes([620, 260])
        for key, split in (("main_split", self.main_split), ("right_split", self.right_split)):
            state = s.value(key)
            if state is not None:
                split.restoreState(state)
        self.start_frac.setValue(float(s.value("start_fraction", 0.5)))
        self.auto_header_cb.setChecked(str(s.value("auto_header", "true")).lower() == "true")
        self.bg_fixed.setChecked(str(s.value("bg_fixed", "true")).lower() == "true")
        try:
            refs = json.loads(str(s.value("references", "")) or "null")
        except ValueError:
            refs = None
        self.references = refs if isinstance(refs, dict) and refs else dict(DEFAULT_REFERENCES)
        self._fill_ref_combo(str(s.value("reference", "")))
        self.irf_n.setValue(int(s.value("irf_n", 3)))
        self.irf_fwhm0.setValue(float(s.value("irf_fwhm0", 250)))
        self.irf_start_frac.setValue(float(s.value("irf_start_fraction", 0.0004)))
        self.header_pattern.setText(str(s.value("header_pattern", fr.DEFAULT_HEADER_PATTERN)))
        for key, cb in self.irf_free.items():
            cb.setChecked(str(s.value(f"irf_free_{key}", "true")).lower() == "true")
        self._sample_setup = None     # components etc. saved by 'Set up IRF fit'
        comps = s.value("components")
        try:
            rows = [[float(t), f == "1", None if i == "" else float(i)]
                    for t, f, i in (c.split("|") for c in comps.split(";"))] if comps else None
        except ValueError:
            rows = None
        self.comp_table.set_rows(rows or [[c.lifetime, c.fix_lifetime, c.intensity]
                                          for c in DEFAULT_COMPONENTS])
        self._set_gaussians(DEFAULT_GAUSSIANS, "start values")

    def closeEvent(self, event):
        s = self.settings
        s.setValue("geometry", self.saveGeometry())
        s.setValue("main_split", self.main_split.saveState())
        s.setValue("right_split", self.right_split.saveState())
        s.setValue("start_fraction", self.start_frac.value())
        s.setValue("auto_header", self.auto_header_cb.isChecked())
        s.setValue("bg_fixed", self.bg_fixed.isChecked())
        s.setValue("references", json.dumps(self.references))
        s.setValue("reference", self.ref_combo.currentText())
        s.setValue("irf_n", self.irf_n.value())
        s.setValue("irf_fwhm0", self.irf_fwhm0.value())
        s.setValue("irf_start_fraction", self.irf_start_frac.value())
        s.setValue("header_pattern", self.header_pattern.text())
        for key, cb in self.irf_free.items():
            s.setValue(f"irf_free_{key}", cb.isChecked())
        if self._sample_setup is not None:
            # leave the window with the sample components, not the reference ones
            self.restore_sample_setup()
        try:
            s.setValue("components", ";".join(
                f"{c.lifetime}|{int(c.fix_lifetime)}|{'' if c.intensity is None else c.intensity}"
                for c in self.read_components()))
        except ValueError:
            pass
        if self.worker is not None and self.worker.isRunning():
            self.worker.wait(30000)
        super().closeEvent(event)

    # ----------------------------------------------------------- loading
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        headers = [p for p in paths if os.path.basename(p).lower().startswith("header")]
        spectra = [p for p in paths if p not in headers]
        if spectra:
            self.load_spectrum(spectra[0])
        if headers:
            self.load_header(headers[0])

    def open_spectrum_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open spectrum", str(self.settings.value("spectrum_dir", "")), SPECTRUM_FILTER)
        if path:
            self.load_spectrum(path)

    def open_header_dialog(self):
        start = str(self.settings.value("header_dir", "")) or os.path.dirname(self.spectrum_path)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open header", start, HEADER_FILTER)
        if path:
            self.load_header(path)

    def load_spectrum(self, path):
        try:
            spec, log = fr.load_spectrum(path)
        except fr.PlepsError as e:
            self._log(e.log)
            self._error("Open spectrum", f"Could not read {os.path.basename(path)}:\n{e}\n\n"
                        "Expected a PLEPS file with [Probe], Kanalbreite=, Eingestellter Wert= and [Daten].")
            return
        self._log(log)
        self.spectrum, self.spectrum_path = spec, path
        self.settings.setValue("spectrum_dir", os.path.dirname(path))
        n = len(spec.spect)
        self.spec_info.setText(
            f"<b>{os.path.basename(path)}</b><br>Sample: {spec.name}<br>"
            f"Energy: {spec.energy:g} keV &nbsp; Channel width: {spec.channel_width * 1000:g} ps<br>"
            f"Channels: {n} &nbsp; Peak: {spec.peak_channel} &nbsp; Counts: {int(np.sum(spec.spect)):,}")
        self.setWindowTitle(f"{APP_NAME} – {os.path.basename(path)}")
        # sensible defaults for this spectrum
        for w in (self.stop_ch, self.bg_lo, self.bg_hi):
            w.blockSignals(True)
            w.setMaximum(n - 1)
        if not self.stop_ch.value() or self.stop_ch.value() <= spec.peak_channel or self.stop_ch.value() >= n:
            self.stop_ch.setValue(min(n - 1, spec.peak_channel + int(0.6 * (n - spec.peak_channel))))
        if self.bg_hi.value() <= self.bg_lo.value() or self.bg_hi.value() >= n:
            # the last quarter of the spectrum, usually flat background
            self.bg_lo.setValue(int(0.75 * n))
            self.bg_hi.setValue(n - 1)
        for w in (self.stop_ch, self.bg_lo, self.bg_hi):
            w.blockSignals(False)
        if not self.t0_fixed.isChecked():
            self.t0_value.setValue(spec.peak_channel)
        self.apply_bg_range(quiet=True)
        self.fit = None
        self._show_results()
        if self.auto_header_cb.isChecked():
            folders = [str(self.settings.value("header_dir", "")), os.path.dirname(path),
                       os.path.join(os.path.dirname(os.path.dirname(path)), "Header_Files")]
            header = fr.find_header(folders, spec.energy)
            if header and os.path.abspath(header) != os.path.abspath(self.header_path or ""):
                self.load_header(header)
        self._on_irf_edited(edited=False)     # refreshes the header / spectrum mismatch warning
        self.redraw()
        self.statusBar().showMessage(f"Loaded {path}", 5000)

    def load_header(self, path):
        try:
            rf, log = fr.load_header(path)
        except fr.PlepsError as e:
            self._log(e.log)
            self._error("Open header", f"Could not read {os.path.basename(path)}:\n{e}")
            return
        self._log(log)
        self.header_path = path
        self.header_rf = rf
        self.settings.setValue("header_dir", os.path.dirname(path))
        gauss = [fr.IrfGaussian(w, a, s) for w, a, s in zip(rf.fwhms, rf.amps, rf.shifts)]
        self._set_gaussians(gauss, "header")
        self.statusBar().showMessage(f"Loaded header {path}", 5000)

    def _set_gaussians(self, gaussians, source):
        self.irf_table.blockSignals(True)
        self.irf_table.set_rows([[g.fwhm, g.free["fwhms"], g.weight, g.free["amps"],
                                  g.shift, g.free["shifts"]] for g in gaussians])
        self.irf_table.blockSignals(False)
        self.irf_source = source
        self._on_irf_edited(edited=False)

    def _on_irf_edited(self, edited=True):
        if edited and self.irf_source == "header":
            self.irf_source = "header (edited)"
        try:
            total = sum(self.irf_table.value(r, 2) or 0 for r in range(self.irf_table.rowCount()))
            ok = abs(total - 100) <= 0.5
            self.irf_sum.setText(f"Σ weights = {total:.3f} %" + ("" if ok else "  ⚠ must be 100 %"))
        except ValueError:
            self.irf_sum.setText("⚠ invalid number")
        if self.irf_source.startswith("header"):
            text = f"From {os.path.basename(self.header_path)}"
            if self.irf_source != "header":
                text += " (edited)"
        else:
            text = "Start values (no header loaded)"
        self.irf_label.setText(text)
        self._check_header_match()
        self._settings_changed()

    def _check_header_match(self):
        rf = getattr(self, "header_rf", None)
        if self.spectrum is None or rf is None or not self.irf_source.startswith("header"):
            return
        warn = []
        if not np.isclose(rf.energy, self.spectrum.energy):
            warn.append(f"energy {rf.energy:g} keV ≠ spectrum {self.spectrum.energy:g} keV")
        if not np.isclose(rf.channel_width, self.spectrum.channel_width):
            warn.append(f"channel width {rf.channel_width * 1000:g} ps ≠ spectrum "
                        f"{self.spectrum.channel_width * 1000:g} ps")
        if warn:
            self.irf_label.setText(self.irf_label.text() + "<br><span style='color:#d62728'>⚠ Header "
                                   + "; ".join(warn) + "</span>")

    # ------------------------------------------------------ fit settings
    def read_components(self):
        t = self.comp_table
        comps = []
        for r in range(t.rowCount()):
            tau = t.value(r, 0)
            if tau is None:
                raise ValueError(f"Component {r + 1}: enter a lifetime.")
            comps.append(fr.Component(tau, t.value(r, 1), t.value(r, 2)))
        return comps

    def read_gaussians(self):
        t = self.irf_table
        out = []
        for r in range(t.rowCount()):
            w, a, s = t.value(r, 0), t.value(r, 2), t.value(r, 4)
            if w is None or a is None:
                raise ValueError(f"Gaussian {r + 1}: enter FWHM and weight.")
            out.append(fr.IrfGaussian(w, a, s or 0.0, {"fwhms": t.value(r, 1), "amps": t.value(r, 3),
                                                        "shifts": t.value(r, 5)}))
        return out

    def read_exclusions(self):
        out = []
        text = self.excl_edit.text().strip()
        for part in filter(None, (p.strip() for p in text.replace(";", ",").split(","))):
            try:
                a, b = (int(round(float(x))) for x in part.split("-"))
            except ValueError:
                raise ValueError(f"Exclusion range '{part}': write first-last, e.g. 3000-3100.")
            out.append((min(a, b), max(a, b)))
        return out

    def build_request(self):
        return fr.FitRequest(
            components=self.read_components(), gaussians=self.read_gaussians(),
            start_fraction=self.start_frac.value(), stop_channel=int(self.stop_ch.value()),
            exclusions=self.read_exclusions(), background=self.bg_value.value(),
            fix_background=self.bg_fixed.isChecked(),
            fixed_t0=self.t0_value.value() if self.t0_fixed.isChecked() else None)

    def _settings_changed(self, *_):
        if self.spectrum is not None:
            start = fr.start_channel(self.spectrum.spect, self.start_frac.value())
            self.start_ch_label.setText(f"= channel {start}")
        self._keep_view = True
        self._redraw_timer.start()

    def apply_bg_range(self, quiet=False):
        if self.spectrum is None:
            return
        lo, hi = int(self.bg_lo.value()), int(self.bg_hi.value())
        if hi <= lo:
            if not quiet:
                self._error("Background", "The range end must be larger than its start.")
            return
        mean, _ = fr.run_captured(self.spectrum.mean, lo, hi + 1)
        self.bg_value.setValue(mean)
        if not quiet:
            self.statusBar().showMessage(f"Background = mean of channels {lo}–{hi} = {mean:.3f}", 5000)

    # ---------------------------------------------------------------- fit
    def run_fit(self):
        if self.worker is not None and self.worker.isRunning():
            return
        if self.spectrum is None:
            self._error("Fit", "Load a spectrum first.")
            return
        try:
            req = self.build_request()
        except ValueError as e:
            self._error("Fit settings", str(e))
            return
        self.fit_btn.setEnabled(False)
        self.fit_btn.setText("Fitting…")
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        self.statusBar().showMessage("Fitting…")
        self.worker = FitWorker(req, self.spectrum)
        self.worker.done.connect(self._fit_done)
        self.worker.failed.connect(self._fit_failed)
        self.worker.finished.connect(self._fit_finished)
        self.worker.start()

    def _fit_finished(self):
        QtWidgets.QApplication.restoreOverrideCursor()
        self.fit_btn.setEnabled(True)
        self.fit_btn.setText("Run fit  (F5)")

    def _fit_done(self, fit, log):
        self._log(log)
        self.fit, self.fit_spectrum = fit, self.worker.spectrum
        if not self.t0_fixed.isChecked():
            # show the fitted t0, ready to be fixed for the next fit
            self.t0_value.blockSignals(True)
            self.t0_value.setValue(fit.result_t0)
            self.t0_value.blockSignals(False)
        self._show_results()
        self._keep_view = False
        self.redraw()
        msg = f"Fit done: reduced χ² = {fit.chi2:.4f}"
        warn = []
        if fit.chi2 >= 2:
            warn.append("bad χ²")
        if np.any(fit.result_intensities < 0):
            warn.append("negative intensities")
        self.statusBar().showMessage(msg + (" – " + ", ".join(warn) if warn else ""), 10000)
        self.tabs.setCurrentIndex(0)

    def _fit_failed(self, msg, log):
        self._log(log)
        self.statusBar().showMessage("Fit failed", 10000)
        self._error("Fit failed", msg + "\n\nThe Log tab shows the library output.")

    def _show_results(self):
        fit = self.fit
        t = self.res_table
        if fit is None:
            self.res_summary.setText("No fit yet.")
            t.setRowCount(0)
            return
        t.setRowCount(len(fit.result_lifetimes))
        t.setVerticalHeaderLabels([str(i + 1) for i in range(len(fit.result_lifetimes))])
        for i, (tau, dtau, I, dI) in enumerate(zip(fit.result_lifetimes, fit.fit_err_lt,
                                                 fit.result_intensities, fit.fit_err_int)):
            for c, text in enumerate((fmt_pm(tau, dtau), fmt_pm(I, dI))):
                item = QtWidgets.QTableWidgetItem(text)
                item.setForeground(QtGui.QColor(COMPONENT_COLORS[i % len(COMPONENT_COLORS)]))
                t.setItem(i, c, item)
        lines = [f"<b>reduced χ² = {fit.chi2:.4f}</b> &nbsp; τ<sub>mean</sub> = "
                 f"{fmt_pm(fit.result_mean_lifetime, fit.fit_err_mean_lifetime)} ps",
                 f"t0 = {fmt_pm(fit.result_t0, fit.fit_err_t0)} ch &nbsp; background = "
                 f"{fmt_pm(fit.result_bg, fit.fit_err_bg)} counts{' (fixed)' if fit.fix_bg else ''}",
                 f"fit channels {fit.start_ch}–{fit.stop_ch}"]
        if fit.fit_irf:
            eff = fr.effective_fwhm(fit.result_irf_fwhms, fit.result_irf_amps, fit.result_irf_shifts)
            lines.append(f"IRF (effective FWHM {eff:.1f} ps): " + "; ".join(
                f"{w:.1f} ps / {a:.2f} % / {s:+.1f} ps" for w, a, s in
                zip(fit.result_irf_fwhms, fit.result_irf_amps, fit.result_irf_shifts)))
        if fit.chi2 >= 2 or np.any(fit.result_intensities < 0):
            lines.append("<span style='color:#d62728'>⚠ check the fit (χ² ≥ 2 or negative intensity)</span>")
        self.res_summary.setText("<br>".join(lines))

    def use_results(self):
        fit = self.fit
        if fit is None:
            return
        try:
            comps = self.read_components()
        except ValueError as e:
            self._error("Use fit results", str(e))
            return
        if len(comps) == len(fit.result_lifetimes):
            # fixed lifetimes stay as they are; free rows (by start value) get the
            # remaining fitted lifetimes (sorted), which keeps their check boxes
            results = list(fit.result_lifetimes)
            for c in comps:
                if c.fix_lifetime:
                    k = int(np.argmin([abs(r - c.lifetime) for r in results]))
                    results.pop(k)
            free_rows = sorted((i for i, c in enumerate(comps) if not c.fix_lifetime),
                               key=lambda i: comps[i].lifetime)
            for i, tau in zip(free_rows, results):
                comps[i].lifetime = float(np.round(tau, 2))
            self.comp_table.set_rows([[c.lifetime, c.fix_lifetime, c.intensity] for c in comps])
        if fit.fit_irf:
            try:
                gauss = self.read_gaussians()
            except ValueError:
                gauss = []
            if len(gauss) == len(fit.result_irf_fwhms):
                for g, w, a, s in zip(gauss, fit.result_irf_fwhms, fit.result_irf_amps,
                                      fit.result_irf_shifts):
                    g.fwhm, g.weight, g.shift = (float(np.round(w, 3)), float(np.round(a, 4)),
                                                 float(np.round(s, 3)))
                self._set_gaussians(gauss, "fit result")
        if not fit.fix_bg:
            self.bg_value.setValue(fit.result_bg)
        self.statusBar().showMessage("Fit results copied into the start values", 5000)

    # ------------------------------------------- resolution function fit
    def _fill_ref_combo(self, current=""):
        self.ref_combo.blockSignals(True)
        self.ref_combo.clear()
        self.ref_combo.addItems(sorted(self.references))
        if current in self.references:
            self.ref_combo.setCurrentText(current)
        self.ref_combo.blockSignals(False)
        self._on_ref_selected()

    def _on_ref_selected(self, *_):
        ref = self.references.get(self.ref_combo.currentText())
        if ref is None:
            return
        lifetimes, intensities = ref
        self.ref_lifetimes.setText(", ".join(f"{t:g}" for t in lifetimes))
        self.ref_intensities.setText(", ".join(f"{i:g}" for i in intensities) if intensities else "")

    @staticmethod
    def _parse_list(text):
        """Numbers separated by commas, semicolons or spaces (decimal point)."""
        return [float(x) for x in re.split(r"[;,\s]+", text.strip()) if x]

    def read_reference(self):
        try:
            lifetimes = self._parse_list(self.ref_lifetimes.text())
            intensities = self._parse_list(self.ref_intensities.text()) or None
        except ValueError:
            raise ValueError("Reference lifetimes / intensities: numbers separated by commas.")
        if not lifetimes or any(t <= 0 for t in lifetimes):
            raise ValueError("Enter the positive lifetimes of the reference sample.")
        if intensities is not None:
            if len(intensities) != len(lifetimes):
                raise ValueError("Give one intensity per reference lifetime (or none).")
            if abs(sum(intensities) - 100) > 0.01:
                raise ValueError(f"Reference intensities sum to {sum(intensities):g} %, not 100 %.")
        return lifetimes, intensities

    def save_reference(self):
        name = self.ref_combo.currentText().strip()
        if not name:
            self._error("Reference", "Type a name for the reference sample.")
            return
        try:
            self.references[name] = list(self.read_reference())
        except ValueError as e:
            self._error("Reference", str(e))
            return
        self._fill_ref_combo(name)
        self.statusBar().showMessage(f"Reference '{name}' saved", 5000)

    def delete_reference(self):
        name = self.ref_combo.currentText()
        if name in self.references and len(self.references) > 1:
            del self.references[name]
            self._fill_ref_combo()

    def setup_irf_fit(self):
        """Reference lifetimes (fixed) and IRF start values into the tables."""
        try:
            lifetimes, intensities = self.read_reference()
        except ValueError as e:
            self._error("Resolution function fit", str(e))
            return
        if self._sample_setup is None:
            try:
                comps = self.read_components()
            except ValueError:
                comps = list(DEFAULT_COMPONENTS)
            self._sample_setup = ([[c.lifetime, c.fix_lifetime, c.intensity] for c in comps],
                                  self.start_frac.value())
        # with all intensities known only the IRF, t0 and background are fitted
        self.comp_table.set_rows([[t, True, None if intensities is None else i]
                                  for t, i in zip(lifetimes, intensities or [None] * len(lifetimes))])
        free = [k for k, cb in self.irf_free.items() if cb.isChecked()]
        self._set_gaussians(fr.start_gaussians(self.irf_n.value(), self.irf_fwhm0.value(), free,
                                               fixed_t0=self.t0_fixed.isChecked()), "IRF start values")
        self.start_frac.setValue(self.irf_start_frac.value())
        self.cb_irf.setChecked(True)
        self.statusBar().showMessage("IRF fit set up: check fit range and background, then Run fit "
                                     "and Save header", 10000)

    def restore_sample_setup(self):
        if self._sample_setup is None:
            return
        rows, frac = self._sample_setup
        self._sample_setup = None
        self.comp_table.set_rows(rows)
        self.start_frac.setValue(frac)
        self.statusBar().showMessage("Sample components restored", 5000)

    def run_irf_series(self):
        if self.spectrum is None:
            self._error("Fit series", "Load one reference spectrum first and set up the fit with it\n"
                        "(Set up IRF fit, fit range, background). The series uses these settings.")
            return
        try:
            template = self.build_request()
            fr.header_file_name(self.header_pattern.text(), self.spectrum)
        except (ValueError, KeyError, IndexError) as e:
            self._error("Fit series", f"Check the settings: {e}")
            return
        if not any(g.free[k] for g in template.gaussians for k in fr.IRF_KEYS):
            ok = QtWidgets.QMessageBox.question(
                self, "Fit series", "No IRF parameter is marked 'fit', so the headers would only\n"
                "copy the start values. Continue anyway?")
            if ok != QtWidgets.QMessageBox.Yes:
                return
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Reference spectra for the series", os.path.dirname(self.spectrum_path), SPECTRUM_FILTER)
        if not paths:
            return
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Folder for the header files",
            str(self.settings.value("header_dir", "")) or os.path.dirname(self.spectrum_path))
        if not out_dir:
            return
        lo, hi = int(self.bg_lo.value()), int(self.bg_hi.value())
        self.series_dialog = QtWidgets.QProgressDialog("Fitting…", "Cancel", 0, len(paths), self)
        self.series_dialog.setWindowTitle("Resolution function series")
        self.series_dialog.setWindowModality(Qt.WindowModal)
        self.series_dialog.setMinimumDuration(0)
        self.series_worker = SeriesWorker(
            paths=paths, template=template, template_peak=int(self.spectrum.peak_channel),
            out_dir=out_dir, pattern=self.header_pattern.text(),
            bg_range=(lo, hi) if hi > lo else None, chain=True)
        self.series_worker.progress.connect(
            lambda i, n, name: (self.series_dialog.setMaximum(n), self.series_dialog.setValue(i),
                                self.series_dialog.setLabelText(f"Fitting {name}  ({i + 1} of {n})")))
        self.series_dialog.canceled.connect(lambda: setattr(self.series_worker, "cancel", True))
        self.series_worker.done.connect(lambda rows: self._series_done(rows, out_dir))
        self.series_worker.start()

    def _series_done(self, rows, out_dir):
        self.series_dialog.reset()
        for r in rows:
            self._log(f"=== {r['file']} ===\n" + r.get("log", ""))
        self.settings.setValue("header_dir", out_dir)
        SeriesDialog(self, rows, out_dir).exec_()

    # ------------------------------------------------------------- saving
    def _need_fit(self):
        if self.fit is None:
            self._error("No fit", "Run a fit first.")
            return False
        return True

    def _default_name(self, ext):
        base = os.path.splitext(os.path.basename(self.spectrum_path))[0] if self.spectrum_path else "fit"
        return os.path.join(str(self.settings.value("results_dir", os.path.dirname(self.spectrum_path))),
                            base + ext)

    def copy_results(self):
        if self._need_fit():
            QtWidgets.QApplication.clipboard().setText(fr.results_table(self.fit))
            self.statusBar().showMessage("Results copied to the clipboard", 5000)

    def save_results(self):
        if not self._need_fit():
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save results", self._default_name(".txt"),
                                                        "Text (*.txt)")
        if path:
            try:
                fr.run_captured(self.fit.save, path)
            except fr.PlepsError as e:
                self._error("Save results", str(e))
                return
            self.settings.setValue("results_dir", os.path.dirname(path))
            self.statusBar().showMessage(f"Saved {path}", 5000)

    def save_header(self):
        if not self._need_fit():
            return
        try:
            name = fr.header_file_name(self.header_pattern.text(), self.fit_spectrum)
        except (KeyError, ValueError, IndexError):
            name = f"header_{self.fit.energy:.2f}.dat"
        start = os.path.join(str(self.settings.value("header_dir", "")) or os.path.dirname(self.spectrum_path),
                             name)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save header", start, "Header (*.dat)")
        if path:
            try:
                fr.run_captured(self.fit.save_header, path)
            except fr.PlepsError as e:
                self._error("Save header", str(e))
                return
            # sample spectra loaded later find their header here (auto-load by energy)
            self.settings.setValue("header_dir", os.path.dirname(path))
            self.statusBar().showMessage(f"Saved {path}", 5000)

    def save_plot(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save plot", self._default_name(".pdf"), "PDF (*.pdf);;PNG (*.png);;SVG (*.svg)")
        if path:
            self.figure.savefig(path, dpi=200)
            self.settings.setValue("results_dir", os.path.dirname(path))
            self.statusBar().showMessage(f"Saved {path}", 5000)

    # ------------------------------------------------------- plot picking
    def start_pick(self, kind):
        if self.spectrum is None:
            return
        self.pick = (kind, None)
        self.toolbar.mode and self._toolbar_off()
        hint = {"stop": "Click in the plot to set the stop channel",
                "excl": "Click the first channel of the exclusion range",
                "bg": "Click the first channel of the background range"}[kind]
        self.statusBar().showMessage(hint + " (Esc cancels)")
        self.canvas.setCursor(Qt.CrossCursor)

    def _toolbar_off(self):
        # leave zoom / pan mode so the click goes to the picker
        if self.toolbar.mode == "zoom rect":
            self.toolbar.zoom()
        elif self.toolbar.mode == "pan/zoom":
            self.toolbar.pan()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self.pick:
            self._end_pick("Cancelled")
        else:
            super().keyPressEvent(e)

    def _end_pick(self, msg=""):
        self.pick = None
        self.canvas.unsetCursor()
        self.statusBar().showMessage(msg, 4000)

    def _to_channel(self, x):
        if self.x_combo.currentIndex() == 1:
            return x / (self.spectrum.channel_width) + self._t0()
        return x

    def _on_plot_click(self, event):
        if not self.pick or event.xdata is None or event.button != 1:
            return
        ch = int(round(self._to_channel(event.xdata)))
        ch = max(0, min(len(self.spectrum.spect) - 1, ch))
        kind, first = self.pick
        if kind == "stop":
            self.stop_ch.setValue(ch)
            self._end_pick(f"Stop channel = {ch}")
        elif first is None:
            self.pick = (kind, ch)
            self.statusBar().showMessage("Click the last channel of the range (Esc cancels)")
        else:
            a, b = sorted((first, ch))
            if kind == "bg":
                self.bg_lo.setValue(a)
                self.bg_hi.setValue(b)
                self.apply_bg_range()
                self._end_pick(f"Background range {a}–{b}, mean = {self.bg_value.value():.3f}")
            else:
                text = self.excl_edit.text().strip()
                self.excl_edit.setText((text + ", " if text else "") + f"{a}-{b}")
                self._settings_changed()
                self._end_pick(f"Excluded channels {a}–{b}")

    # --------------------------------------------------------------- plot
    def _t0(self):
        if self.fit is not None and self.fit_spectrum is self.spectrum:
            return float(self.fit.result_t0)
        if self.t0_fixed.isChecked():
            return self.t0_value.value()
        return float(self.spectrum.peak_channel)

    def _home(self):
        self._keep_view = False
        self.redraw()

    def redraw(self):
        keep = self._keep_view and self.figure.axes
        old = (self.figure.axes[0].get_xlim(), self.figure.axes[0].get_ylim()) if keep else None
        same_x = keep and getattr(self, "_drawn_xmode", None) == self.x_combo.currentIndex()
        self._keep_view = False
        self.figure.clear()
        spec = self.spectrum
        if spec is None:
            ax = self.figure.add_subplot(111)
            ax.text(0.5, 0.5, "Open or drop a PLEPS spectrum (.asc)", ha="center", va="center",
                    transform=ax.transAxes, color="grey")
            ax.set_xticks([])
            ax.set_yticks([])
            self.canvas.draw_idle()
            return

        fit = self.fit if self.fit_spectrum is spec else None
        time_axis = self.x_combo.currentIndex() == 1
        t0, cw = self._t0(), spec.channel_width

        def X(ch):
            ch = np.asarray(ch, float)
            return (ch - t0) * cw if time_axis else ch

        if fit is not None:
            gs = self.figure.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.06)
            ax = self.figure.add_subplot(gs[0])
            axr = self.figure.add_subplot(gs[1], sharex=ax)
        else:
            ax = self.figure.add_subplot(111)
            axr = None

        n = len(spec.spect)
        ch = np.arange(n)
        y = spec.spect
        try:
            stop = int(self.stop_ch.value())
            start = fr.start_channel(y, self.start_frac.value())
            excl = self.read_exclusions()
        except ValueError:
            start, stop, excl = 0, n - 1, []

        ax.plot(X(ch), y, ".", ms=2, color="#1f77b4", label=f"data: {spec.name} ({spec.energy:g} keV)")
        ax.axvspan(X(start), X(stop), color="#2ca02c", alpha=0.07, lw=0, label="fit range")
        for xx in (start, stop):
            ax.axvline(X(xx), color="#2ca02c", lw=0.8, ls="--")
        for i, (a, b) in enumerate(excl):
            ax.axvspan(X(a), X(b), color="#d62728", alpha=0.15, lw=0, label="excluded" if i == 0 else None)
        lo, hi = self.bg_lo.value(), self.bg_hi.value()
        if hi > lo:
            ax.axvspan(X(lo), X(hi), color="grey", alpha=0.10, lw=0, label="background range")
        ax.axhline(self.bg_value.value(), color="grey", lw=0.8, ls=":",
                   label=None if fit is not None else f"background {self.bg_value.value():.3g}")

        if fit is not None:
            fch = np.arange(fit.start_ch, fit.stop_ch)
            ax.plot(X(fch), fit.complete_fit, "-", color="black", lw=1.2,
                    label=f"fit: χ² = {fit.chi2:.4f}, τ$_{{mean}}$ = "
                          f"{fmt_pm(fit.result_mean_lifetime, fit.fit_err_mean_lifetime)} ps")
            if self.cb_components.isChecked():
                for i, comp in enumerate(fit.full_model[:-2]):
                    ax.plot(X(ch), comp, "--", lw=0.9, color=COMPONENT_COLORS[i % len(COMPONENT_COLORS)],
                            label=f"τ$_{i + 1}$ = {fmt_pm(fit.result_lifetimes[i], fit.fit_err_lt[i])} ps, "
                                  f"I$_{i + 1}$ = {fmt_pm(fit.result_intensities[i], fit.fit_err_int[i])} %")
                ax.plot(X(ch), fit.full_model[-2], ":", lw=0.9, color="grey",
                        label=f"background {fit.result_bg:.3g}{' (fixed)' if fit.fix_bg else ''}")
            if self.cb_irf.isChecked():
                self._plot_irf(ax, fit, X, ch)
            axr.plot(X(fit.channels), fit.residuals, ".", ms=2, color="#ff7f0e")
            axr.axhline(0, color="black", lw=0.6)
            for v in (-3, 3):
                axr.axhline(v, color="grey", lw=0.5, ls="--")
            m = max(4.0, float(np.nanmax(np.abs(fit.residuals))) * 1.1)
            axr.set_ylim(-m, m)
            axr.set_ylabel("residuals (σ)")
            axr.grid(alpha=0.3)
            ax.tick_params(labelbottom=False)
        elif self.cb_irf.isChecked():
            try:
                self._plot_irf(ax, None, X, ch)
            except ValueError:
                pass

        ax.set_yscale("log" if self.cb_logy.isChecked() else "linear")
        ax.set_ylabel("counts / channel")
        (axr or ax).set_xlabel("time (ns)" if time_axis else f"channel ({cw * 1000:g} ps/channel)")
        ax.grid(alpha=0.3)
        if self.cb_legend.isChecked():
            ax.legend(fontsize=7, loc="upper right", framealpha=0.85)

        if old is not None and same_x:
            ax.set_xlim(old[0])
            ax.set_ylim(old[1])
        else:
            if self.cb_fitrange.isChecked():
                margin = 0.05 * (stop - start)
                ax.set_xlim(X(max(0, start - margin)), X(min(n - 1, stop + margin)))
            else:
                ax.set_xlim(X(0), X(n - 1))
            if self.cb_logy.isChecked():
                pos = y[y > 0]
                ax.set_ylim(max(0.5, 0.5 * (pos.min() if pos.size else 1)), 2 * y.max())
        self._drawn_xmode = self.x_combo.currentIndex()
        self.figure.subplots_adjust(left=0.08, right=0.98, top=0.98, bottom=0.08)
        self.canvas.draw_idle()

    def _plot_irf(self, ax, fit, X, ch):
        """Gaussians of the resolution function at t0, scaled to the peak height."""
        if fit is not None:
            fwhms, amps, shifts = fit.result_irf_fwhms, fit.result_irf_amps, fit.result_irf_shifts
        else:
            g = self.read_gaussians()
            fwhms = np.array([x.fwhm for x in g])
            amps = np.array([x.weight for x in g])
            shifts = np.array([x.shift for x in g])
        ps = self.spectrum.channel_width * 1000
        t = (ch - self._t0()) * ps
        sig = np.asarray(fwhms) / (2 * np.sqrt(2 * np.log(2)))
        parts = [a / 100 / s * np.exp(-0.5 * ((t - sh) / s) ** 2) for s, a, sh in zip(sig, amps, shifts)]
        total = np.sum(parts, axis=0)
        scale = self.spectrum.spect.max() / total.max()
        if len(parts) > 1:
            for j, p in enumerate(parts):
                ax.plot(X(ch), p * scale, ":", lw=0.8, color="#7f7f7f",
                        label=f"IRF {j + 1}: {fwhms[j]:.1f} ps, {amps[j]:.2f} %, {shifts[j]:+.1f} ps")
        ax.plot(X(ch), total * scale, "-.", lw=0.9, color="#7f7f7f", label="resolution function (scaled)")

    # -------------------------------------------------------------- misc
    def _log(self, text):
        if text:
            self.log.appendPlainText(text.rstrip())

    def _error(self, title, msg):
        QtWidgets.QMessageBox.warning(self, title, msg)


def main():
    QtCore.QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    w = MainWindow()
    w.show()
    for arg in sys.argv[1:]:
        if os.path.basename(arg).lower().startswith("header"):
            w.load_header(arg)
        elif os.path.isfile(arg):
            w.load_spectrum(arg)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
