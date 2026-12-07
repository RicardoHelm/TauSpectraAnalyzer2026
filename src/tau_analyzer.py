"""
Tau Spectra Analyzer - GUI for fitting positron lifetime spectra with the pleps library.

Tab "Spectrum analysis": load a PLEPS spectrum (.asc) and a resolution function
(header file or start values), set lifetime start values, fit range and background,
run the fit and look at data, model, components and residuals; save results, header, plot.

Tab "Resolution function": fit the Gaussians of the resolution function to a reference
sample with known lifetimes (own fit range and settings) and write header files, for one
spectrum or a series of energies.

Run:  python tau_analyzer.py [spectrum.asc] [header.dat]
Requires: numpy, scipy, matplotlib, PyQt5
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import sys
from datetime import datetime

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

import fit_runner as fr
import fitlog

APP_NAME = "Tau Spectra Analyzer"
SETTINGS_KEY = "TauSpectraAnalyzer"
SPECTRUM_FILTER = "Spectra: PLEPS, MePS (*.asc *.dat);;All files (*)"
HEADER_FILTER = "Header files (header*.dat *.dat);;All files (*)"
MPL_THEMES = {
    False: dict(fig="#ffffff", ax="#ffffff", fg="#000000", grid="#b0b0b0", legend="#ffffff", edge="#cccccc"),
    True: dict(fig="#2b2b2b", ax="#1e1e1e", fg="#dcdcdc", grid="#6a6a6a", legend="#2b2b2b", edge="#5a5a5a"),
}
_theme = {"dark": True}


def fg():
    """Foreground colour of the plots (black in light mode, light grey in dark mode)."""
    return MPL_THEMES[_theme["dark"]]["fg"]


def apply_mpl_theme(dark):
    """Matplotlib colours for all figures and axes created from now on."""
    _theme["dark"] = bool(dark)
    t = MPL_THEMES[bool(dark)]
    matplotlib.rcParams.update({
        "figure.facecolor": t["fig"], "axes.facecolor": t["ax"], "axes.edgecolor": t["fg"],
        "axes.labelcolor": t["fg"], "text.color": t["fg"], "xtick.color": t["fg"],
        "ytick.color": t["fg"], "grid.color": t["grid"], "legend.facecolor": t["legend"],
        "legend.edgecolor": t["edge"], "savefig.facecolor": "auto"})


def dark_palette() -> QtGui.QPalette:
    p = QtGui.QPalette()
    C = QtGui.QColor
    for role, col in (
        (QtGui.QPalette.Window, C(53, 53, 53)), (QtGui.QPalette.WindowText, C(220, 220, 220)),
        (QtGui.QPalette.Base, C(35, 35, 35)), (QtGui.QPalette.AlternateBase, C(53, 53, 53)),
        (QtGui.QPalette.ToolTipBase, C(25, 25, 25)), (QtGui.QPalette.ToolTipText, C(220, 220, 220)),
        (QtGui.QPalette.Text, C(220, 220, 220)), (QtGui.QPalette.Button, C(53, 53, 53)),
        (QtGui.QPalette.ButtonText, C(220, 220, 220)), (QtGui.QPalette.BrightText, C(255, 80, 80)),
        (QtGui.QPalette.Link, C(42, 130, 218)), (QtGui.QPalette.Highlight, C(42, 130, 218)),
        (QtGui.QPalette.HighlightedText, C(255, 255, 255)),
    ):
        p.setColor(role, col)
    for role in (QtGui.QPalette.Text, QtGui.QPalette.ButtonText, QtGui.QPalette.WindowText):
        p.setColor(QtGui.QPalette.Disabled, role, C(127, 127, 127))
    return p


class DarkStyle(QtWidgets.QProxyStyle):
    """Fusion with lighter check boxes and radio buttons: with the dark palette their
    unchecked indicators are hardly visible (above all in tables)."""
    INDICATORS = (QtWidgets.QStyle.PE_IndicatorCheckBox, QtWidgets.QStyle.PE_IndicatorRadioButton,
                  QtWidgets.QStyle.PE_IndicatorItemViewItemCheck)

    def __init__(self):
        super().__init__("Fusion")

    def drawPrimitive(self, element, option, painter, widget=None):
        if element in self.INDICATORS:
            option = type(option)(option)
            option.palette.setColor(QtGui.QPalette.Base, QtGui.QColor(95, 95, 95))
            option.palette.setColor(QtGui.QPalette.Window, QtGui.QColor(150, 150, 150))
        super().drawPrimitive(element, option, painter, widget)


COMPONENT_COLORS = ["#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf"]

DEFAULT_COMPONENTS = [fr.Component(150), fr.Component(400), fr.Component(1800)]
DEFAULT_GAUSSIANS = [fr.IrfGaussian(250.0, 100.0, 0.0)]
# Fitting IRF parameters needs the rising edge in the fit: above this start fraction the
# fit easily runs into a wrong minimum (e.g. after a cut-out) and the model shows a
# shoulder left of the peak, where no data constrain it.
IRF_FIT_MAX_START = 0.05
IRF_START_WARNING = (f"fitting the IRF needs the rising edge: set the fit start to "
                     f"≤ {IRF_FIT_MAX_START:g} of the peak")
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
    """Runs a series function of fit_runner (irf_series, sample_series) outside the GUI thread."""
    progress = QtCore.pyqtSignal(int, int, str)
    done = QtCore.pyqtSignal(object)

    def __init__(self, func, **kwargs):
        super().__init__()
        self.func = func
        self.kwargs = kwargs
        self.cancel = False

    def run(self):
        try:
            rows = self.func(progress=self.progress.emit, cancelled=lambda: self.cancel, **self.kwargs)
        except Exception as e:      # report instead of losing the thread
            rows = [{"file": "-", "path": "", "energy": np.nan, "error": f"{type(e).__name__}: {e}",
                     "log": ""}]
        self.done.emit(rows)


def draw_lifetime_series(fig, rows, x="energy"):
    """Lifetimes (with mean lifetime) and intensities of fitted series rows versus
    energy (x="energy") or temperature (x="temperature")."""
    fig.clear()
    ok = sorted((r for r in rows if "fit" in r and r.get(x) is not None), key=lambda r: r[x])
    ax1, ax2 = fig.add_subplot(121), fig.add_subplot(122)
    if ok:
        n = max(len(r["fit"].result_lifetimes) for r in ok)
        for j in range(n):
            sel = [r for r in ok if len(r["fit"].result_lifetimes) > j]
            e = [r[x] for r in sel]
            color = COMPONENT_COLORS[j % len(COMPONENT_COLORS)]
            ax1.errorbar(e, [r["fit"].result_lifetimes[j] for r in sel],
                         [r["fit"].fit_err_lt[j] for r in sel], fmt="o-", ms=4, color=color,
                         label=f"τ{j + 1}")
            ax2.errorbar(e, [r["fit"].result_intensities[j] for r in sel],
                         [r["fit"].fit_err_int[j] for r in sel], fmt="o-", ms=4, color=color,
                         label=f"I{j + 1}")
        ax1.errorbar([r[x] for r in ok], [r["fit"].result_mean_lifetime for r in ok],
                     [r["fit"].fit_err_mean_lifetime for r in ok], fmt="s--", ms=4, color=fg(),
                     label="τ mean")
        ax1.set_yscale("log")
        for ax in (ax1, ax2):
            ax.legend(fontsize=8)
    ax1.set_ylabel("lifetime (ps)")
    ax2.set_ylabel("intensity (%)")
    for ax in (ax1, ax2):
        ax.set_xlabel("temperature (K)" if x == "temperature" else "energy (keV)")
        ax.grid(alpha=0.3)


class SeriesDialog(QtWidgets.QDialog):
    """Results of a series: table, and values versus energy.
    mode "irf": resolution function series (widths), "sample": lifetime series."""

    def __init__(self, parent, rows, out_dir, mode="irf"):
        super().__init__(parent)
        irf = mode == "irf"
        self.setWindowTitle("Resolution function series" if irf else "Spectrum series")
        self.resize(1100, 700)
        self.rows = rows
        table_text = fr.series_table(rows) if irf else fr.sample_series_table(rows)
        lay = QtWidgets.QVBoxLayout(self)
        ok = [r for r in rows if "fit" in r]
        if irf:
            info = f"{len(ok)} of {len(rows)} reference spectra fitted, header files written to <b>{out_dir}</b>"
        else:
            info = (f"{len(ok)} of {len(rows)} spectra fitted with headers from <b>{out_dir}</b>; "
                    "each spectrum's fit log has the entry")
        lay.addWidget(QtWidgets.QLabel(info))
        text = table_text.split("\n")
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
        if ok and not irf:
            fig = Figure(figsize=(6, 3), layout="constrained")
            draw_lifetime_series(fig, rows)
            split.addWidget(FigureCanvasQTAgg(fig))
        elif ok:
            fig = Figure(figsize=(6, 3), layout="constrained")
            canvas = FigureCanvasQTAgg(fig)
            ax = fig.add_subplot(111)
            e = [r["energy"] for r in ok]
            ax.plot(e, [r["eff_fwhm"] for r in ok], "o-", color=fg(), label="effective FWHM")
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
        b.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(table_text))
        row.addWidget(b)
        b = QtWidgets.QPushButton("Save table…")
        b.clicked.connect(lambda: self._save(table_text, rows))
        row.addWidget(b)
        if irf:
            b = QtWidgets.QPushButton("Open header folder")
            b.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(out_dir)))
            row.addWidget(b)
        row.addStretch(1)
        b = QtWidgets.QPushButton("Close")
        b.clicked.connect(self.accept)
        row.addWidget(b)
        lay.addLayout(row)

    def _save(self, text, rows):
        folder = next((os.path.dirname(r["path"]) for r in rows if r.get("path")), "")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save table", os.path.join(folder, "series_results.txt"), "Text (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text + "\n")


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


class CollapsibleBox(QtWidgets.QFrame):
    """Group box that folds up to one line: title plus a short summary of its content.
    Lay out the content in self.body. Open/closed is remembered under settings key."""

    def __init__(self, title, settings, key, expanded=True):
        super().__init__()
        self.settings, self.key = settings, "collapsed/" + key
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 4)
        lay.setSpacing(2)
        head = QtWidgets.QHBoxLayout()
        self.button = QtWidgets.QToolButton(text=title)
        self.button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.button.setAutoRaise(True)
        self.button.setToolTip("Click to show or hide")
        self.button.clicked.connect(lambda: self.set_expanded(not self._open))
        head.addWidget(self.button)
        self.summary = QtWidgets.QLabel()
        self.summary.setTextFormat(Qt.RichText)
        self.summary.setWordWrap(True)
        head.addWidget(self.summary, 1)
        head.addStretch(0)
        lay.addLayout(head)
        self.body = QtWidgets.QWidget()
        lay.addWidget(self.body)
        stored = settings.value(self.key)
        open_ = expanded if stored is None else str(stored).lower() == "false"
        self.set_expanded(open_)

    def set_expanded(self, on):
        self._open = bool(on)
        self.button.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.body.setVisible(on)
        self.summary.setVisible(not on)
        self.settings.setValue(self.key, not on)

    def is_expanded(self):
        return self._open

    def set_summary(self, text, warn=False):
        self.summary.setText(f"<span style='color:#e8803a'><b>{text}</b></span>" if warn else text)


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


class PlotCanvas(FigureCanvasQTAgg):
    """Canvas that hands wheel events with the Qt modifiers on. Reading them from Qt is
    reliable without keyboard focus, and Shift+wheel still arrives when the system
    turns it into a horizontal scroll."""
    wheel = QtCore.pyqtSignal(float, float, float, object)   # x, y (display px), steps, modifiers

    def wheelEvent(self, event):
        d = event.angleDelta()
        delta = d.y() or d.x()
        if delta:
            x, y = self.mouseEventCoords(event)
            self.wheel.emit(x, y, delta / 120.0, event.modifiers())
        event.accept()


def zoom_axis(ax, which, center, factor):
    """Zoom one axis of ax around center (data units) by factor (<1 zooms in);
    log axes zoom in log space."""
    lo, hi = ax.get_xlim() if which == "x" else ax.get_ylim()
    log = (ax.get_xscale() if which == "x" else ax.get_yscale()) == "log"
    if log:
        if lo <= 0 or hi <= 0 or center <= 0:
            return
        lo, hi, center = np.log10(lo), np.log10(hi), np.log10(center)
    nlo, nhi = center + (lo - center) * factor, center + (hi - center) * factor
    if log:
        nlo, nhi = 10 ** nlo, 10 ** nhi
    (ax.set_xlim if which == "x" else ax.set_ylim)(nlo, nhi)


class PlotToolbar(NavigationToolbar2QT):
    """Matplotlib toolbar whose Home button rescales to the current data."""

    def __init__(self, canvas, parent, on_home):
        self._on_home = on_home
        super().__init__(canvas, parent)

    def home(self, *args):
        self._on_home()

    def refresh_icons(self):
        """Icons again after a theme change (matplotlib draws them light on dark backgrounds)."""
        for _text, _tip, image, callback in self.toolitems:
            if callback in self._actions:
                self._actions[callback].setIcon(self._icon(image + ".png"))


class FitPage(QtWidgets.QWidget):
    """One tab of the window: spectrum, fit settings, plot and results.

    mode "sample": lifetime analysis of a sample spectrum with a known
                   resolution function (header file).
    mode "irf":    resolution function fit with a reference sample of known
                   lifetimes; writes header files (single or a series)."""

    def __init__(self, window, mode):
        super().__init__()
        self.win = window
        self.irf_mode = mode == "irf"
        self.prefix = "irf/" if self.irf_mode else ""
        self.settings = window.settings
        self.spectrum = None          # pleps.spectrum
        self.spectrum_path = ""
        self.header_path = ""
        self.header_rf = None
        self.irf_source = "start values"
        self.fit = None               # last successful pleps.fit
        self.fit_spectrum = None      # spectrum object the fit belongs to
        self.worker = None
        self.series_worker = None
        self._run_log = None          # (spectrum path, spectrum, settings) of the running fit
        self.pick = None              # (kind, first channel or None) while picking in the plot
        self._keep_view = False       # keep zoom on the next redraw
        self._drawn_xmode = None
        self._redraw_timer = QtCore.QTimer(self, singleShot=True, interval=60)
        self._redraw_timer.timeout.connect(self.redraw)
        self._build_ui()
        self._restore()
        self.redraw()

    # ------------------------------------------------------------- helpers
    def key(self, name):
        return self.prefix + name

    def value(self, name, default):
        return self.settings.value(self.key(name), default)

    def status(self, msg, ms=5000):
        self.win.statusBar().showMessage(msg, ms)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        panel = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(panel)
        pv.setContentsMargins(4, 4, 4, 4)

        # ---- spectrum
        box = QtWidgets.QGroupBox("Reference spectrum" if self.irf_mode else "Spectrum")
        bl = QtWidgets.QVBoxLayout(box)
        b = QtWidgets.QPushButton("Open reference spectrum…" if self.irf_mode else "Open spectrum…")
        b.clicked.connect(self.open_spectrum_dialog)
        bl.addWidget(b)
        self.spec_info = QtWidgets.QLabel("No spectrum loaded.\nDrop a .asc file on the window.")
        self.spec_info.setWordWrap(True)
        self.spec_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bl.addWidget(self.spec_info)
        pv.addWidget(box)

        if self.irf_mode:
            self._build_reference_box(pv)
        self._build_irf_box(pv)
        if not self.irf_mode:
            self._build_components_box(pv)

        # ---- fit range
        box = QtWidgets.QGroupBox("Fit range")
        fl = QtWidgets.QGridLayout(box)
        self.start_frac = spin(0.0001, 1.0, 0.0004 if self.irf_mode else 0.5, 4, 0.0001 if self.irf_mode else 0.05)
        self.start_frac.setToolTip("The fit starts at the first channel left of the peak where the\n"
                                   "counts fall to this fraction of the peak."
                                   + ("\nFor the resolution function keep it low, so the rising\n"
                                      "edge (which shows the resolution best) is in the fit."
                                      if self.irf_mode else ""))
        self.start_frac.valueChanged.connect(lambda *_: hasattr(self, "irf_sum") and
                                             self._on_irf_edited(edited=False))
        self.start_ch_label = QtWidgets.QLabel()
        fl.addWidget(QtWidgets.QLabel("Start at fraction of peak:"), 0, 0)
        fl.addWidget(self.start_frac, 0, 1)
        fl.addWidget(self.start_ch_label, 0, 2)
        self.stop_ch = spin(1, 10 ** 6, 1000, 0, 10)
        fl.addWidget(QtWidgets.QLabel("Stop channel:"), 1, 0)
        fl.addWidget(self.stop_ch, 1, 1)
        fl.addWidget(self._pick_button("stop", "Click in the plot to set the stop channel"), 1, 2)
        self.stop_label = QtWidgets.QLabel()
        fl.addWidget(self.stop_label, 2, 1, 1, 2)
        for w in (self.start_frac, self.stop_ch):
            w.valueChanged.connect(self._settings_changed)
        pv.addWidget(box)

        # ---- cut-out ranges
        box = self.cut_box = CollapsibleBox("Cut out of the fit", self.settings, self.prefix + "cut_box",
                                            expanded=False)
        box.setToolTip("Channel ranges left out of the fit, e.g. backscatter peaks")
        bl = QtWidgets.QVBoxLayout(box.body)
        bl.setContentsMargins(4, 0, 4, 0)
        self.cut_table = NumTable([
            ("from (ch)", "num", "First channel left out of the fit"),
            ("to (ch)", "num", "Last channel left out of the fit"),
        ])
        self.cut_table.setToolTip("These channels are not fitted (data and residuals shown grey).\n"
                                  "Overlapping ranges are merged, parts outside the fit range ignored.")
        self.cut_table.changed.connect(self._settings_changed)
        bl.addWidget(self.cut_table)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self._pick_button("excl", "Click on both ends of a peak in the plot to cut it out"))
        b = QtWidgets.QToolButton(text="+")
        b.setToolTip("Add a range to type in")
        b.clicked.connect(lambda: self.cut_table.add_row([None, None]))
        row.addWidget(b)
        b = QtWidgets.QToolButton(text="−")
        b.setToolTip("Remove the selected range")
        b.clicked.connect(self.cut_table.remove_selected)
        row.addWidget(b)
        b = QtWidgets.QPushButton("Clear")
        b.clicked.connect(lambda: self.cut_table.set_rows([]))
        row.addWidget(b)
        row.addStretch(1)
        self.cut_label = QtWidgets.QLabel()
        row.addWidget(self.cut_label)
        bl.addLayout(row)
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

        self.fit_btn = QtWidgets.QPushButton("Fit resolution function  (F5)" if self.irf_mode
                                             else "Run fit  (F5)")
        self.fit_btn.setMinimumHeight(36)
        f = self.fit_btn.font()
        f.setBold(True)
        self.fit_btn.setFont(f)
        self.fit_btn.clicked.connect(self.run_fit)

        if self.irf_mode:
            self._build_series_box(pv)
        pv.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(430)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # the fit button stays visible below the scrolling settings
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 4)
        ll.addWidget(scroll, 1)
        ll.addWidget(self.fit_btn)

        # ---- plot
        plot_w = QtWidgets.QWidget()
        plv = QtWidgets.QVBoxLayout(plot_w)
        plv.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(8, 6), layout="none")
        self.canvas = PlotCanvas(self.figure)
        self.canvas.wheel.connect(self._on_wheel)
        self.canvas.setToolTip("Mouse wheel: zoom around the cursor (Shift: x only, Ctrl: y only;\n"
                               "over the residuals: x only). Home button: back to the full view.")
        self._ax = self._axr = None
        self.canvas.mpl_connect("button_press_event", self._on_plot_click)
        self.canvas.mpl_connect("key_press_event", lambda e: e.key == "escape" and self.cancel_pick())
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
        for cb, on in ((self.cb_components, True), (self.cb_irf, self.irf_mode), (self.cb_legend, True),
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
        cols = ["FWHM (ps)", "weight (%)", "shift (ps)"] if self.irf_mode else ["τ (ps)", "I (%)"]
        self.res_table = QtWidgets.QTableWidget(0, len(cols))
        self.res_table.setHorizontalHeaderLabels(cols)
        self.res_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.res_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.res_table.verticalHeader().setDefaultSectionSize(22)
        res_row.addWidget(self.res_table, 1)
        rl.addLayout(res_row, 1)
        row = QtWidgets.QHBoxLayout()
        buttons = [("Copy results", self.copy_results, "Copy all values as a tab-separated table (Excel)")]
        if self.irf_mode:
            buttons += [("Use as start values", self.use_results,
                         "Copy the fitted Gaussians into the start value table"),
                        ("Save header…", self.save_header,
                         "PLEPS header file with the fitted resolution function")]
        else:
            buttons += [("Save results…", self.save_results,
                         "Fit settings and results as text (pleps fit.save)"),
                        ("Save header…", self.save_header,
                         "PLEPS header file with the fitted IRF and lifetimes")]
        buttons.append(("Save plot…", self.save_plot, "Save the figure (PDF, PNG, SVG)"))
        for text, slot, tip in buttons:
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        rl.addLayout(row)
        tabs.addTab(res_w, "Results")
        mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        log_w = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(log_w)
        ll.setContentsMargins(4, 4, 4, 4)
        row = QtWidgets.QHBoxLayout()
        self.fitlog_label = QtWidgets.QLabel("No spectrum loaded.")
        self.fitlog_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self.fitlog_label, 1)
        b = QtWidgets.QPushButton("Open in editor")
        b.clicked.connect(self.open_fitlog)
        row.addWidget(b)
        ll.addLayout(row)
        self.fitlog_view = QtWidgets.QPlainTextEdit()
        self.fitlog_view.setReadOnly(True)
        self.fitlog_view.setFont(mono)
        self.fitlog_view.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        ll.addWidget(self.fitlog_view)
        tabs.addTab(log_w, "Fit log")
        tabs.setTabToolTip(1, "Start parameters and results of every fit of this spectrum,\n"
                              "saved next to the spectrum as <name>_fitlog.txt")
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(mono)
        tabs.addTab(self.log, "Library output")
        self.tabs = tabs

        self.right_split = QtWidgets.QSplitter(Qt.Vertical)
        self.right_split.addWidget(plot_w)
        self.right_split.addWidget(tabs)
        self.right_split.setStretchFactor(0, 3)
        self.right_split.setStretchFactor(1, 1)
        self.main_split = QtWidgets.QSplitter(Qt.Horizontal)
        self.main_split.addWidget(left)
        self.main_split.addWidget(self.right_split)
        self.main_split.setStretchFactor(1, 1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.main_split)

    def _build_reference_box(self, pv):
        box = QtWidgets.QGroupBox("Reference sample (known lifetimes)")
        gl = QtWidgets.QGridLayout(box)
        self.ref_combo = QtWidgets.QComboBox()
        self.ref_combo.setEditable(True)
        self.ref_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.ref_combo.setToolTip("Reference sample; type a new name and press Save to add one")
        self.ref_combo.activated.connect(self._on_ref_selected)
        gl.addWidget(QtWidgets.QLabel("Reference:"), 0, 0)
        gl.addWidget(self.ref_combo, 0, 1)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Save", self.save_reference), ("Delete", self.delete_reference)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        gl.addLayout(row, 0, 2)
        self.ref_lifetimes = QtWidgets.QLineEdit()
        self.ref_lifetimes.setPlaceholderText("e.g. 178, 380")
        self.ref_lifetimes.setToolTip("Known lifetimes of the reference sample (ps); fixed in the fit")
        gl.addWidget(QtWidgets.QLabel("Lifetimes (ps):"), 1, 0)
        gl.addWidget(self.ref_lifetimes, 1, 1, 1, 2)
        self.ref_intensities = QtWidgets.QLineEdit()
        self.ref_intensities.setPlaceholderText("free (empty) or e.g. 80, 20")
        self.ref_intensities.setToolTip("Known intensities (%), one per lifetime; leave empty to fit them")
        gl.addWidget(QtWidgets.QLabel("Intensities (%):"), 2, 0)
        gl.addWidget(self.ref_intensities, 2, 1, 1, 2)
        for w in (self.ref_lifetimes, self.ref_intensities):
            w.editingFinished.connect(self._settings_changed)
        pv.addWidget(box)

    def _build_irf_box(self, pv):
        title = "Resolution function start values" if self.irf_mode else "Resolution function (header)"
        box = self.irf_box = CollapsibleBox(title, self.settings, self.prefix + "irf_box",
                                            expanded=self.irf_mode)
        bl = QtWidgets.QVBoxLayout(box.body)
        bl.setContentsMargins(4, 0, 4, 0)
        if self.irf_mode:
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("Gaussians:"))
            self.irf_n = QtWidgets.QSpinBox()
            self.irf_n.setRange(1, 7)
            self.irf_n.setValue(3)
            self.irf_n.setToolTip("Number of Gaussians of the resolution function.\n"
                                  "Changing it refills the start value table below.")
            row.addWidget(self.irf_n)
            row.addWidget(QtWidgets.QLabel("start FWHM:"))
            self.irf_fwhm0 = spin(10, 5000, 250, 0, 10, " ps")
            self.irf_fwhm0.setToolTip("Start FWHM; the other Gaussians start wider and weaker.\n"
                                      "Changing it refills the start value table below.")
            row.addWidget(self.irf_fwhm0, 1)
            bl.addLayout(row)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("Fit:"))
            self.irf_free = {}
            for key, text in (("fwhms", "widths"), ("amps", "weights"), ("shifts", "shifts")):
                cb = QtWidgets.QCheckBox(text)
                cb.setChecked(True)
                cb.setToolTip(f"Fit the {text} of the Gaussians (refills the start value table)")
                self.irf_free[key] = cb
                row.addWidget(cb)
            row.addStretch(1)
            bl.addLayout(row)
            row = QtWidgets.QHBoxLayout()
            b = QtWidgets.QPushButton("Load header…")
            b.setToolTip("Use the Gaussians of an existing header as start values")
            b.clicked.connect(self.open_header_dialog)
            row.addWidget(b)
            bl.addLayout(row)
        else:
            row = QtWidgets.QHBoxLayout()
            b = QtWidgets.QPushButton("Open header…")
            b.clicked.connect(self.open_header_dialog)
            row.addWidget(b)
            self.auto_header_cb = QtWidgets.QCheckBox("Auto-load by energy")
            self.auto_header_cb.setToolTip("When a spectrum is loaded, look for a header with its energy in\n"
                                           "the header folder (last header loaded or saved, also by the\n"
                                           "Resolution function tab) and in the spectrum folder.")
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
        if not self.irf_mode:
            b = QtWidgets.QPushButton("Reload header")
            b.setToolTip("Discard edits and load the values of the header file again")
            b.clicked.connect(lambda: self.header_path and self.load_header(self.header_path))
            row.addWidget(b)
        bl.addLayout(row)
        pv.addWidget(box)

    def _build_components_box(self, pv):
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
        b.setToolTip("Copy the fitted lifetimes (and IRF values, if fitted) into the start values")
        b.clicked.connect(self.use_results)
        row.addWidget(b)
        bl.addLayout(row)
        pv.addWidget(box)

    def _build_series_box(self, pv):
        box = QtWidgets.QGroupBox("Header files")
        gl = QtWidgets.QGridLayout(box)
        self.header_pattern = QtWidgets.QLineEdit(fr.DEFAULT_HEADER_PATTERN)
        self.header_pattern.setToolTip("Header file name: {E} = energy in keV (e.g. {E:.2f} → 4.00),\n"
                                       "{name} = sample name")
        gl.addWidget(QtWidgets.QLabel("File name:"), 0, 0)
        gl.addWidget(self.header_pattern, 0, 1)
        self.chain_cb = QtWidgets.QCheckBox("each fit starts from the previous result")
        self.chain_cb.setChecked(True)
        self.chain_cb.setToolTip("Series: spectra are fitted in order of energy; with this option the\n"
                                 "fitted Gaussians of one energy are the start values of the next")
        gl.addWidget(self.chain_cb, 1, 0, 1, 2)
        b = QtWidgets.QPushButton("Fit series…")
        b.setToolTip("Fit several reference spectra (e.g. all energies) with the current settings\n"
                     "and write one header file each. Stop channel and exclusions keep their\n"
                     "distance to the peak, the background is the mean of the background range.")
        b.clicked.connect(self.run_irf_series)
        gl.addWidget(b, 2, 0, 1, 2)
        pv.addWidget(box)

    def _pick_button(self, kind, tip):
        b = QtWidgets.QToolButton(text="⌖ pick")
        b.setToolTip(tip + " (Esc cancels)")
        b.clicked.connect(lambda: self.start_pick(kind))
        return b

    # ------------------------------------------------------------ settings
    def _restore(self):
        s = self.settings
        self.main_split.setSizes([440, 1000])
        self.right_split.setSizes([620, 260])
        for name, split in (("main_split", self.main_split), ("right_split", self.right_split)):
            state = self.value(name, None)
            if state is not None:
                split.restoreState(state)
        self.start_frac.setValue(float(self.value("start_fraction", 0.0004 if self.irf_mode else 0.5)))
        self.bg_fixed.setChecked(str(self.value("bg_fixed", "true")).lower() == "true")
        if self.irf_mode:
            try:
                refs = json.loads(str(s.value("references", "")) or "null")
            except ValueError:
                refs = None
            self.references = refs if isinstance(refs, dict) and refs else dict(DEFAULT_REFERENCES)
            self._fill_ref_combo(str(s.value("reference", "")))
            self.irf_n.setValue(int(self.value("irf_n", 3)))
            self.irf_fwhm0.setValue(float(self.value("irf_fwhm0", 250)))
            self.header_pattern.setText(str(self.value("header_pattern", fr.DEFAULT_HEADER_PATTERN)))
            self.chain_cb.setChecked(str(self.value("chain", "true")).lower() == "true")
            for k, cb in self.irf_free.items():
                cb.setChecked(str(self.value(f"irf_free_{k}", "true")).lower() == "true")
            self.generate_start_values()
            # the settings above the table fill it directly: what is shown is what gets fitted
            self.irf_n.valueChanged.connect(self._regenerate)
            self.irf_fwhm0.valueChanged.connect(self._regenerate)
            for cb in self.irf_free.values():
                cb.toggled.connect(self._regenerate)
        else:
            self.auto_header_cb.setChecked(str(self.value("auto_header", "true")).lower() == "true")
            comps = self.value("components", "")
            try:
                rows = [[float(t), f == "1", None if i == "" else float(i)]
                        for t, f, i in (c.split("|") for c in comps.split(";"))] if comps else None
            except ValueError:
                rows = None
            self.comp_table.set_rows(rows or [[c.lifetime, c.fix_lifetime, c.intensity]
                                              for c in DEFAULT_COMPONENTS])
            self._set_gaussians(DEFAULT_GAUSSIANS, "start values")

    def save_settings(self):
        s = self.settings
        s.setValue(self.key("main_split"), self.main_split.saveState())
        s.setValue(self.key("right_split"), self.right_split.saveState())
        s.setValue(self.key("start_fraction"), self.start_frac.value())
        s.setValue(self.key("bg_fixed"), self.bg_fixed.isChecked())
        if self.irf_mode:
            s.setValue("references", json.dumps(self.references))
            s.setValue("reference", self.ref_combo.currentText())
            s.setValue(self.key("irf_n"), self.irf_n.value())
            s.setValue(self.key("irf_fwhm0"), self.irf_fwhm0.value())
            s.setValue(self.key("header_pattern"), self.header_pattern.text())
            s.setValue(self.key("chain"), self.chain_cb.isChecked())
            for k, cb in self.irf_free.items():
                s.setValue(self.key(f"irf_free_{k}"), cb.isChecked())
        else:
            s.setValue(self.key("auto_header"), self.auto_header_cb.isChecked())
            try:
                s.setValue(self.key("components"), ";".join(
                    f"{c.lifetime}|{int(c.fix_lifetime)}|{'' if c.intensity is None else c.intensity}"
                    for c in self.read_components()))
            except ValueError:
                pass

    def busy(self):
        return any(w is not None and w.isRunning() for w in (self.worker, self.series_worker))

    # ----------------------------------------------------------- loading
    def handle_drop(self, paths):
        headers = [p for p in paths if os.path.basename(p).lower().startswith("header")]
        spectra = [p for p in paths if p not in headers]
        if spectra:
            self.load_spectrum(spectra[0])
        if headers:
            self.load_header(headers[0])

    def open_spectrum_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open spectrum", str(self.value("spectrum_dir", "")), SPECTRUM_FILTER)
        if path:
            self.load_spectrum(path)

    def open_header_dialog(self):
        start = str(self.settings.value("header_dir", "")) or os.path.dirname(self.spectrum_path)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open header", start, HEADER_FILTER)
        if path:
            self.load_header(path)

    def load_spectrum(self, path):
        try:
            try:
                spec, log = fr.load_spectrum(path)
            except fr.PlainDataNeeded:
                if not self.win.plain_data_dialog(os.path.basename(path)):
                    return
                spec, log = fr.load_spectrum(path)
        except fr.PlepsError as e:
            self._log(e.log)
            self._error("Open spectrum", f"Could not read {os.path.basename(path)}:\n{e}\n\n"
                        "Readable: PLEPS files ([Probe] … [Daten]), MePS spectra and plain data "
                        "(Data → Plain data files…).")
            return
        self._log(log)
        self.spectrum, self.spectrum_path = spec, path
        self.settings.setValue(self.key("spectrum_dir"), os.path.dirname(path))
        n = len(spec.spect)
        self.spec_info.setText(
            f"<b>{os.path.basename(path)}</b><br>Sample: {spec.name}<br>"
            f"Energy: {fr.fmt_energy(spec.energy)} &nbsp; "
            + (f"Temperature: {spec.temperature:g} K &nbsp; " if spec.temperature is not None else "")
            + f"Channel width: {spec.channel_width * 1000:g} ps<br>"
            f"Format: {spec.format} &nbsp; "
            f"Channels: {n} &nbsp; Peak: {spec.peak_channel} &nbsp; Counts: {int(np.sum(spec.spect)):,}")
        self.win.update_title()
        # sensible defaults for this spectrum
        for w in (self.stop_ch, self.bg_lo, self.bg_hi):
            w.blockSignals(True)
            w.setMaximum(n - 1)
        if self.irf_mode:
            # the reference decays fast: stop about 10 longest lifetimes after the peak
            try:
                tau_max = max(self.read_reference()[0])
            except ValueError:
                tau_max = 400.0
            self.stop_ch.setValue(min(n - 1, spec.peak_channel + int(10 * tau_max / (spec.channel_width * 1000))))
        elif not self.stop_ch.value() or self.stop_ch.value() <= spec.peak_channel or self.stop_ch.value() >= n:
            # 60 % of the range after the peak, at most 20 ns (MePS spectra have ~200000 channels)
            after = min(0.6 * (n - spec.peak_channel), 20.0 / spec.channel_width)
            self.stop_ch.setValue(min(n - 1, spec.peak_channel + int(after)))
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
        if not self.irf_mode and self.auto_header_cb.isChecked():
            folders = [str(self.settings.value("header_dir", "")), os.path.dirname(path),
                       os.path.join(os.path.dirname(os.path.dirname(path)), "Header_Files")]
            header = fr.find_header(folders, spec.energy)
            if header and os.path.abspath(header) != os.path.abspath(self.header_path or ""):
                self.load_header(header)
        note = self._open_fitlog()
        self._on_irf_edited(edited=False)     # refreshes the header / spectrum mismatch warning
        self._settings_changed()
        self._keep_view = False
        self.redraw()
        self.status(f"Loaded {path}" + (f" – {note}" if note else ""), 8000)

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
        if not self.irf_mode:
            self.settings.setValue("header_dir", os.path.dirname(path))
        if self.irf_mode:
            # start values: keep the 'fit' choices of the settings above
            free = {k: cb.isChecked() for k, cb in self.irf_free.items()}
            gauss = []
            for j, (w, a, s) in enumerate(zip(rf.fwhms, rf.amps, rf.shifts)):
                f = dict(free)
                if len(rf.amps) == 1:
                    f["amps"] = False
                if j == 0 and not self.t0_fixed.isChecked():
                    f["shifts"] = False
                gauss.append(fr.IrfGaussian(w, a, s, f))
            self._set_gaussians(gauss, "header")
        else:
            self._set_gaussians([fr.IrfGaussian(w, a, s) for w, a, s in zip(rf.fwhms, rf.amps, rf.shifts)],
                                "header")
        self.status(f"Loaded header {path}")

    def _set_gaussians(self, gaussians, source):
        self.irf_table.blockSignals(True)
        self.irf_table.set_rows([[g.fwhm, g.free["fwhms"], g.weight, g.free["amps"],
                                  g.shift, g.free["shifts"]] for g in gaussians])
        self.irf_table.blockSignals(False)
        self.irf_source = source
        self._on_irf_edited(edited=False)

    def _on_irf_edited(self, edited=True):
        if edited and self.irf_source in ("header", "fit result", "generated", "fit log"):
            self.irf_source += " (edited)"
        try:
            total = sum(self.irf_table.value(r, 2) or 0 for r in range(self.irf_table.rowCount()))
            ok = abs(total - 100) <= 0.5
            self.irf_sum.setText(f"Σ weights = {total:.3f} %" + ("" if ok else "  ⚠ must be 100 %"))
        except ValueError:
            self.irf_sum.setText("⚠ invalid number")
        src = self.irf_source
        if src.startswith("fit log"):
            text = "From the fit log (last fit)" + (" (edited)" if src.endswith("(edited)") else "")
        elif src.startswith("header"):
            text = f"From {os.path.basename(self.header_path)}" + (" (edited)" if src.endswith("(edited)") else "")
        elif src.startswith("fit result"):
            text = "From the last fit" + (" (edited)" if src.endswith("(edited)") else "")
        elif src.startswith("generated"):
            text = "Generated start values" + (" (edited)" if src.endswith("(edited)") else "")
        else:
            text = "Start values (no header loaded)"
        self.irf_label.setText(text)
        warn = self._check_header_match()
        n = self.irf_table.rowCount()
        free = []
        for c, name in ((1, "widths"), (3, "weights"), (5, "shifts")):
            if any(self.irf_table.value(r, c) for r in range(n)):
                free.append(name)
        bad_sum = "⚠" in self.irf_sum.text()
        unstable = bool(free) and self.start_frac.value() > IRF_FIT_MAX_START
        if unstable:
            self.irf_label.setText(self.irf_label.text() + f"<br><span style='color:#e8803a'>⚠ "
                                   f"{IRF_START_WARNING}</span>")
        summary = (f"{text}, {n} Gaussian{'s' if n != 1 else ''}"
                   + (f", fit: {', '.join(free)}" if free else ""))
        if warn:
            summary += " – ⚠ header does not match the spectrum"
        elif bad_sum:
            summary += " – " + self.irf_sum.text().strip()
        elif unstable:
            summary += f" – ⚠ fit start ≤ {IRF_FIT_MAX_START:g} needed"
        self.irf_box.set_summary(summary, warn=bool(warn or bad_sum or unstable))
        self._settings_changed()

    def _check_header_match(self):
        rf = self.header_rf
        if (self.irf_mode or self.spectrum is None or rf is None
                or not self.irf_source.startswith("header")):
            return []
        warn = []
        if np.isfinite(self.spectrum.energy) and not np.isclose(rf.energy, self.spectrum.energy):
            warn.append(f"energy {rf.energy:g} keV ≠ spectrum {self.spectrum.energy:g} keV")
        if not np.isclose(rf.channel_width, self.spectrum.channel_width):
            warn.append(f"channel width {rf.channel_width * 1000:g} ps ≠ spectrum "
                        f"{self.spectrum.channel_width * 1000:g} ps")
        if warn:
            self.irf_label.setText(self.irf_label.text() + "<br><span style='color:#d62728'>⚠ Header "
                                   + "; ".join(warn) + "</span>")
        return warn

    # ------------------------------------------------------ fit settings
    def read_components(self):
        if self.irf_mode:
            lifetimes, intensities = self.read_reference()
            return [fr.Component(t, True, None if intensities is None else i)
                    for t, i in zip(lifetimes, intensities or [None] * len(lifetimes))]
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
        t = self.cut_table
        for r in range(t.rowCount()):
            try:
                a, b = t.value(r, 0), t.value(r, 1)
            except ValueError:
                raise ValueError(f"Cut-out range {r + 1}: enter channel numbers.")
            if a is None and b is None:
                continue
            if a is None or b is None:
                raise ValueError(f"Cut-out range {r + 1}: enter the first and the last channel.")
            a, b = int(round(a)), int(round(b))
            out.append((min(a, b), max(a, b)))
        return out

    def set_exclusions(self, ranges):
        self.cut_table.set_rows([[a, b] for a, b in ranges])

    def build_request(self):
        return fr.FitRequest(
            components=self.read_components(), gaussians=self.read_gaussians(),
            start_fraction=self.start_frac.value(), stop_channel=int(self.stop_ch.value()),
            exclusions=self.read_exclusions(), background=self.bg_value.value(),
            fix_background=self.bg_fixed.isChecked(),
            fixed_t0=self.t0_value.value() if self.t0_fixed.isChecked() else None)

    def _settings_changed(self, *_):
        if not hasattr(self, "cut_box"):          # still building the panel
            return
        try:
            ranges = self.read_exclusions()
            n = len(ranges)
            self.cut_box.set_summary(f"{n} range{'s' if n != 1 else ''} active" if n else "none", warn=bool(n))
        except ValueError:
            self.cut_box.set_summary("⚠ check the ranges", warn=True)
        if self.spectrum is not None:
            start = fr.start_channel(self.spectrum.spect, self.start_frac.value())
            ps = self.spectrum.channel_width * 1000
            peak = self.spectrum.peak_channel
            self.start_ch_label.setText(f"= channel {start}")
            self.stop_label.setText(f"{(start - peak) * ps / 1000:+.2f} … "
                                    f"{(self.stop_ch.value() - peak) * ps / 1000:+.2f} ns from the peak")
            try:
                cuts, notes = fr.cut_ranges(self.read_exclusions(), start, int(self.stop_ch.value()))
                n_cut = sum(b - a + 1 for a, b in cuts)
                self.cut_label.setText(f"{n_cut} channels cut" if cuts else "")
                self.cut_label.setToolTip("\n".join(notes))
                if cuts:
                    self.cut_box.set_summary(f"{len(cuts)} range{'s' if len(cuts) != 1 else ''}, "
                                             f"{n_cut} channels cut", warn=True)
            except ValueError:
                self.cut_label.setText("⚠ check the ranges")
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
            self.status(f"Background = mean of channels {lo}–{hi} = {mean:.3f}")

    # ------------------------------------------- reference sample (irf tab)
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
        self._settings_changed()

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
        self.status(f"Reference '{name}' saved")

    def delete_reference(self):
        name = self.ref_combo.currentText()
        if name in self.references and len(self.references) > 1:
            del self.references[name]
            self._fill_ref_combo()

    def _regenerate(self, *_):
        """A generator setting changed: refill the table, saying so if that replaced
        values from a header, a fit or the fit log."""
        old = self.irf_source
        self.generate_start_values()
        if old and not old.startswith("generated"):
            self.status("Start value table regenerated from the settings (replaced the values "
                        f"from {old})")

    def generate_start_values(self):
        """Fill the table from the Gaussians count, start FWHM and Fit checkboxes.
        With a free t0 the shift of Gaussian 1 stays fixed (time origin)."""
        free = [k for k, cb in self.irf_free.items() if cb.isChecked()]
        self._set_gaussians(fr.start_gaussians(self.irf_n.value(), self.irf_fwhm0.value(), free,
                                               fixed_t0=self.t0_fixed.isChecked()), "generated")

    # ---------------------------------------------------------------- fit
    def run_fit(self):
        if self.busy():
            return
        if self.spectrum is None:
            self._error("Fit", "Load a spectrum first.")
            return
        try:
            req = self.build_request()
        except ValueError as e:
            self._error("Fit settings", str(e))
            return
        if self.irf_mode and not any(g.free[k] for g in req.gaussians for k in fr.IRF_KEYS):
            self._error("Fit", "No parameter of the resolution function is marked 'fit'.")
            return
        self.fit_btn.setEnabled(False)
        self.fit_btn.setText("Fitting…")
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        self.status("Fitting…", 0)
        try:
            self._run_log = (self.spectrum_path, self.spectrum, self.settings_dict(req))
        except ValueError:
            self._run_log = None
        self.worker = FitWorker(req, self.spectrum)
        self.worker.done.connect(self._fit_done)
        self.worker.failed.connect(self._fit_failed)
        self.worker.finished.connect(self._fit_finished)
        self.worker.start()

    def _fit_finished(self):
        QtWidgets.QApplication.restoreOverrideCursor()
        self.fit_btn.setEnabled(True)
        self.fit_btn.setText("Fit resolution function  (F5)" if self.irf_mode else "Run fit  (F5)")

    def _fit_done(self, fit, log):
        self._log(log)
        if self._run_log:
            self._write_log(*self._run_log, fit=fit)
        self.fit, self.fit_spectrum = fit, self.worker.spectrum
        if not self.t0_fixed.isChecked():
            # show the fitted t0, ready to be fixed for the next fit
            self.t0_value.blockSignals(True)
            self.t0_value.setValue(fit.result_t0)
            self.t0_value.blockSignals(False)
        self._show_results()
        self._keep_view = False
        self.redraw()
        warn = []
        if fit.chi2 >= 2:
            warn.append("bad χ²")
        if np.any(fit.result_intensities < 0):
            warn.append("negative intensities")
        self.status(f"Fit done: reduced χ² = {fit.chi2:.4f}" + (" – " + ", ".join(warn) if warn else ""), 10000)
        self.tabs.setCurrentIndex(0)

    def _fit_failed(self, msg, log):
        self._log(log)
        if self._run_log:
            self._write_log(*self._run_log, error=msg)
        self.status("Fit failed", 10000)
        self._error("Fit failed", msg + "\n\nThe Log tab shows the library output.")

    def _show_results(self):
        fit = self.fit
        t = self.res_table
        if fit is None:
            self.res_summary.setText("No fit yet.")
            t.setRowCount(0)
            return
        if self.irf_mode:
            rows = [(f"{w:.2f}", f"{a:.3f}", f"{s:+.2f}") for w, a, s in
                    zip(fit.result_irf_fwhms, fit.result_irf_amps, fit.result_irf_shifts)]
            colors = [None] * len(rows)
        else:
            rows = [(fmt_pm(tau, dtau), fmt_pm(I, dI)) for tau, dtau, I, dI in
                    zip(fit.result_lifetimes, fit.fit_err_lt, fit.result_intensities, fit.fit_err_int)]
            colors = [COMPONENT_COLORS[i % len(COMPONENT_COLORS)] for i in range(len(rows))]
        t.setRowCount(len(rows))
        t.setVerticalHeaderLabels([str(i + 1) for i in range(len(rows))])
        for i, cells in enumerate(rows):
            for c, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if colors[i]:
                    item.setForeground(QtGui.QColor(colors[i]))
                t.setItem(i, c, item)
        bg = f"{fmt_pm(fit.result_bg, fit.fit_err_bg)} counts{' (fixed)' if fit.fix_bg else ''}"
        if self.irf_mode:
            eff = fr.effective_fwhm(fit.result_irf_fwhms, fit.result_irf_amps, fit.result_irf_shifts)
            lines = [f"<b>reduced χ² = {fit.chi2:.4f}</b> &nbsp; effective FWHM = <b>{eff:.1f} ps</b>",
                     "reference: " + ", ".join(f"{tau:g} ps ({fmt_pm(I, dI)} %)" for tau, I, dI in
                                               zip(fit.result_lifetimes, fit.result_intensities,
                                                   fit.fit_err_int)),
                     f"t0 = {fmt_pm(fit.result_t0, fit.fit_err_t0)} ch &nbsp; background = {bg}",
                     f"fit channels {fit.start_ch}–{fit.stop_ch}"]
        else:
            lines = [f"<b>reduced χ² = {fit.chi2:.4f}</b> &nbsp; τ<sub>mean</sub> = "
                     f"{fmt_pm(fit.result_mean_lifetime, fit.fit_err_mean_lifetime)} ps",
                     f"t0 = {fmt_pm(fit.result_t0, fit.fit_err_t0)} ch &nbsp; background = {bg}",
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
        if not self.irf_mode:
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
        self.status("Fit results copied into the start values")

    # ------------------------------------------------- series (irf tab)
    def run_irf_series(self):
        if self.busy():
            return
        if self.spectrum is None:
            self._error("Fit series", "Load one reference spectrum first and set up the fit with it\n"
                        "(fit range, background, start values). The series uses these settings.")
            return
        try:
            template = self.build_request()
            fr.header_file_name(self.header_pattern.text(), self.spectrum)
        except (ValueError, KeyError, IndexError) as e:
            self._error("Fit series", f"Check the settings: {e}")
            return
        if not any(g.free[k] for g in template.gaussians for k in fr.IRF_KEYS):
            self._error("Fit series", "No parameter of the resolution function is marked 'fit'.")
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
        self._start_series(fr.irf_series, paths, out_dir, out_dir=out_dir, pattern=self.header_pattern.text(),
                           template=template, chain=self.chain_cb.isChecked())

    def _start_series(self, func, paths, result_dir, **kwargs):
        self._series_started = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        self._series_template = os.path.basename(self.spectrum_path)
        self._series_total = len(paths)
        lo, hi = int(self.bg_lo.value()), int(self.bg_hi.value())
        self.series_dialog = QtWidgets.QProgressDialog("Fitting…", "Cancel", 0, len(paths), self)
        self.series_dialog.setWindowTitle("Resolution function series" if self.irf_mode else "Spectrum series")
        self.series_dialog.setWindowModality(Qt.WindowModal)
        self.series_dialog.setMinimumDuration(0)
        self.series_worker = SeriesWorker(func, paths=paths, template_peak=int(self.spectrum.peak_channel),
                                          bg_range=(lo, hi) if hi > lo else None, **kwargs)
        self.series_worker.progress.connect(
            lambda i, n, name: (self.series_dialog.setMaximum(n), self.series_dialog.setValue(i),
                                self.series_dialog.setLabelText(f"Fitting {name}  ({i + 1} of {n})")))
        self.series_dialog.canceled.connect(lambda: setattr(self.series_worker, "cancel", True))
        self.series_worker.done.connect(lambda rows: self._series_done(rows, result_dir))
        self.series_worker.start()

    def _series_done(self, rows, out_dir):
        self.series_dialog.reset()
        mode = "irf" if self.irf_mode else "sample"
        try:
            ref = self.reference_dict() if self.irf_mode else None
        except ValueError:
            ref = None
        files = [r["file"] for r in rows]
        for i, r in enumerate(rows, 1):
            self._log(f"=== {r['file']} ===\n" + r.get("log", ""))
            if "request" not in r:
                continue
            header = "" if self.irf_mode else r.get("header", "")
            d = fitlog.settings_dict(mode, r["request"], header, r.get("bg_range"), ref)
            d["series"] = fitlog.series_info(
                self._series_started, i, self._series_total,
                f"Resolution function tab (set up with {self._series_template})",
                spectra_folder=os.path.dirname(r["path"]), header_folder=out_dir, files=files,
                extra="start values chained from the previous energy" if self.chain_cb.isChecked()
                else "same start values for every energy")
            note = f"header written: {os.path.basename(r['header'])}" if "fit" in r else ""
            self._write_log(r["path"], r["spectrum"], d, fit=r.get("fit"), error=r.get("error", ""),
                            note=note, ensure=True)
        if self.irf_mode and any("fit" in r for r in rows):
            self.settings.setValue("header_dir", out_dir)
        SeriesDialog(self, rows, out_dir, mode).exec_()

    # ------------------------------------------------------------ fit log
    def reference_dict(self):
        lifetimes, intensities = self.read_reference()
        return {"name": self.ref_combo.currentText(), "lifetimes": lifetimes, "intensities": intensities}

    def settings_dict(self, req):
        lo, hi = int(self.bg_lo.value()), int(self.bg_hi.value())
        header = self.header_path if self.irf_source.startswith("header") else ""
        return fitlog.settings_dict("irf" if self.irf_mode else "sample", req, header,
                                    (lo, hi) if hi > lo else None,
                                    self.reference_dict() if self.irf_mode else None)

    def _open_fitlog(self):
        """Create or read the fit log of the loaded spectrum; load its last settings.
        Returns a short note for the status bar."""
        path = fitlog.log_path(self.spectrum_path)
        self.fitlog_label.setText(path)
        try:
            text, created = fitlog.ensure_log(self.spectrum_path, self.spectrum, APP_NAME)
        except OSError as e:
            self.fitlog_view.setPlainText(f"The fit log cannot be written here:\n{e}")
            return "fit log cannot be written"
        self._show_fitlog(text)
        if created:
            return "new fit log created"
        last = fitlog.last_settings(self.spectrum_path, "irf" if self.irf_mode else "sample")
        if last is None:
            return "fit log loaded (no earlier fit of this kind)"
        try:
            self.apply_settings(last)
        except (KeyError, TypeError, ValueError) as e:
            return f"last settings in the fit log could not be used ({e})"
        return "last fit settings loaded from the fit log"

    def _show_fitlog(self, text):
        self.fitlog_view.setPlainText(text)
        self.fitlog_view.moveCursor(QtGui.QTextCursor.End)

    def _write_log(self, path, spectrum, settings, fit=None, error="", note="", ensure=False):
        try:
            if ensure:
                fitlog.ensure_log(path, spectrum, APP_NAME)
            fitlog.append_entry(path, spectrum, settings, fit=fit, error=error, note=note)
        except OSError as e:
            self.status(f"⚠ Fit log not written: {e}", 10000)
            return
        if os.path.abspath(path) == os.path.abspath(self.spectrum_path or ""):
            self._show_fitlog(fitlog.read_log(path))

    def apply_settings(self, d):
        """Put settings from the fit log into the widgets."""
        req = fitlog.request_from_settings(d)
        if self.irf_mode:
            ref = d.get("reference") or {}
            if ref.get("name"):
                self.ref_combo.setEditText(ref["name"])
            lifetimes = ref.get("lifetimes") or [c.lifetime for c in req.components]
            intensities = ref.get("intensities")
            self.ref_lifetimes.setText(", ".join(f"{t:g}" for t in lifetimes))
            self.ref_intensities.setText(", ".join(f"{i:g}" for i in intensities) if intensities else "")
        else:
            self.comp_table.set_rows([[c.lifetime, c.fix_lifetime, c.intensity] for c in req.components])
        header = d.get("header") or ""
        if header and os.path.exists(header):
            if os.path.abspath(header) != os.path.abspath(self.header_path or ""):
                self.load_header(header)
            self._set_gaussians(req.gaussians, "header")
        else:
            self._set_gaussians(req.gaussians, "fit log")
        self.start_frac.setValue(req.start_fraction)
        self.stop_ch.setValue(req.stop_channel)
        self.set_exclusions(req.exclusions)
        if d.get("bg_range"):
            self.bg_lo.setValue(d["bg_range"][0])
            self.bg_hi.setValue(d["bg_range"][1])
        self.bg_value.setValue(req.background)
        self.bg_fixed.setChecked(req.fix_background)
        self.t0_fixed.setChecked(req.fixed_t0 is not None)
        if req.fixed_t0 is not None:
            self.t0_value.setValue(req.fixed_t0)

    def open_fitlog(self):
        if self.spectrum_path:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(fitlog.log_path(self.spectrum_path)))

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
            self.status("Results copied to the clipboard")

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
            self.status(f"Saved {path}")

    def save_header(self):
        if not self._need_fit():
            return
        pattern = self.header_pattern.text() if self.irf_mode else fr.DEFAULT_HEADER_PATTERN
        try:
            name = fr.header_file_name(pattern, self.fit_spectrum)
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
            self.status(f"Saved {path}" + (" – the Spectrum analysis tab finds it by energy"
                                           if self.irf_mode else ""), 8000)

    def save_plot(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save plot", self._default_name(".pdf"), "PDF (*.pdf);;PNG (*.png);;SVG (*.svg)")
        if path:
            self.figure.savefig(path, dpi=200)
            self.settings.setValue("results_dir", os.path.dirname(path))
            self.status(f"Saved {path}")

    # ------------------------------------------------------- plot picking
    def start_pick(self, kind):
        if self.spectrum is None:
            return
        self.pick = (kind, None)
        self._toolbar_off()
        hint = {"stop": "Click in the plot to set the stop channel",
                "excl": "Click the first channel of the exclusion range",
                "bg": "Click the first channel of the background range"}[kind]
        self.status(hint + " (Esc cancels)", 0)
        self.canvas.setCursor(Qt.CrossCursor)
        self.canvas.setFocus()

    def _toolbar_off(self):
        # leave zoom / pan mode so the click goes to the picker
        if self.toolbar.mode == "zoom rect":
            self.toolbar.zoom()
        elif self.toolbar.mode == "pan/zoom":
            self.toolbar.pan()

    def cancel_pick(self):
        if self.pick:
            self._end_pick("Cancelled")
            return True
        return False

    def _end_pick(self, msg=""):
        self.pick = None
        self.canvas.unsetCursor()
        self.status(msg, 4000)

    def _to_channel(self, x):
        if self.x_combo.currentIndex() == 1:
            return x / self.spectrum.channel_width + self._t0()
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
            self.status("Click the last channel of the range (Esc cancels)", 0)
        else:
            a, b = sorted((first, ch))
            if kind == "bg":
                self.bg_lo.setValue(a)
                self.bg_hi.setValue(b)
                self.apply_bg_range()
                self._end_pick(f"Background range {a}–{b}, mean = {self.bg_value.value():.3f}")
            else:
                self.cut_table.add_row([a, b])
                self._end_pick(f"Cut out channels {a}–{b}")

    # --------------------------------------------------------------- plot
    def _t0(self):
        if self.fit is not None and self.fit_spectrum is self.spectrum:
            return float(self.fit.result_t0)
        if self.t0_fixed.isChecked():
            return self.t0_value.value()
        return float(self.spectrum.peak_channel)

    def _on_wheel(self, xd, yd, steps, mods):
        """Wheel over the plot: zoom around the cursor. Shift: x only, Ctrl: y only.
        Over the residual plot: x only (shared axis)."""
        ax, axr = self._ax, self._axr
        if ax is None:
            return
        factor = 0.85 ** steps                     # wheel up zooms in
        if axr is not None and axr.bbox.contains(xd, yd):
            zoom_axis(ax, "x", axr.transData.inverted().transform((xd, yd))[0], factor)
        elif ax.bbox.contains(xd, yd):
            xc, yc = ax.transData.inverted().transform((xd, yd))
            if not mods & Qt.ControlModifier:
                zoom_axis(ax, "x", xc, factor)
            if not mods & Qt.ShiftModifier:
                zoom_axis(ax, "y", yc, factor)
        else:
            return
        self.canvas.draw_idle()

    def _home(self):
        self._keep_view = False
        self.redraw()

    def redraw(self):
        keep = self._keep_view and self.figure.axes
        old = (self.figure.axes[0].get_xlim(), self.figure.axes[0].get_ylim()) if keep else None
        same_x = keep and self._drawn_xmode == self.x_combo.currentIndex()
        self._keep_view = False
        self.figure.clear()
        spec = self.spectrum
        if spec is None:
            ax = self.figure.add_subplot(111)
            text = ("Open or drop the spectrum of the reference sample (PLEPS .asc or MePS .dat)"
                    if self.irf_mode else "Open or drop a spectrum (PLEPS .asc or MePS .dat)")
            self._ax = self._axr = None
            ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, color="grey")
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

        ax.plot(X(ch), y, ".", ms=2, color="#1f77b4", label=f"data: {spec.name} ({fr.fmt_energy(spec.energy)})")
        ax.axvspan(X(start), X(stop), color="#2ca02c", alpha=0.07, lw=0, label="fit range")
        for xx in (start, stop):
            ax.axvline(X(xx), color="#2ca02c", lw=0.8, ls="--")
        for i, (a, b) in enumerate(excl):
            ax.axvspan(X(a), X(b), color="#d62728", alpha=0.12, lw=0, label="cut out" if i == 0 else None)
            sel = slice(max(0, a), min(n, b + 1))
            ax.plot(X(ch[sel]), y[sel], ".", ms=2, color="#9a9a9a")
        lo, hi = self.bg_lo.value(), self.bg_hi.value()
        if hi > lo:
            ax.axvspan(X(lo), X(hi), color="grey", alpha=0.10, lw=0, label="background range")
        ax.axhline(self.bg_value.value(), color="grey", lw=0.8, ls=":",
                   label=None if fit is not None else f"background {self.bg_value.value():.3g}")

        if fit is not None:
            fch = np.arange(fit.start_ch, fit.stop_ch)
            label = f"fit: χ² = {fit.chi2:.4f}"
            if self.irf_mode:
                eff = fr.effective_fwhm(fit.result_irf_fwhms, fit.result_irf_amps, fit.result_irf_shifts)
                label += f", effective FWHM = {eff:.1f} ps"
            else:
                label += (f", τ$_{{mean}}$ = "
                          f"{fmt_pm(fit.result_mean_lifetime, fit.fit_err_mean_lifetime)} ps")
            ax.plot(X(fch), fit.complete_fit, "-", color=fg(), lw=1.2, label=label)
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
            axr.axhline(0, color=fg(), lw=0.6)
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
                # the fit starts close to the peak; show at least 2 ns before the peak
                margin = 0.05 * (stop - start)
                left = min(start, spec.peak_channel - 2.0 / cw) - margin
                ax.set_xlim(X(max(0, left)), X(min(n - 1, stop + margin)))
            else:
                ax.set_xlim(X(0), X(n - 1))
            if self.cb_logy.isChecked():
                pos = y[y > 0]
                ax.set_ylim(max(0.5, 0.5 * (pos.min() if pos.size else 1)), 2 * y.max())
        self._drawn_xmode = self.x_combo.currentIndex()
        self._ax, self._axr = ax, axr
        self.figure.subplots_adjust(left=0.08, right=0.98, top=0.98, bottom=0.08)
        self.canvas.draw_idle()

    def _plot_irf(self, ax, fit, X, ch):
        """Gaussians of the resolution function at t0, scaled to the peak height."""
        if fit is not None:
            fwhms, amps, shifts = fit.result_irf_fwhms, fit.result_irf_amps, fit.result_irf_shifts
        else:
            g = self.read_gaussians()
            if not g:
                return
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


class SeriesPage(QtWidgets.QWidget):
    """Tab 'Series': all spectra of a folder fitted with the same settings, either
    those of the 'Spectrum analysis' tab or own series settings (stop channel, cut-outs
    and time zero relative to the peak). The header of each energy comes from a header
    folder."""

    BASE_COLS = ["file", "E (keV)", "T (K)", "header", "status"]

    def __init__(self, window):
        super().__init__()
        self.win = window
        self.settings = window.settings
        self.spectrum_path = ""       # (interface shared with FitPage)
        self.worker = None
        self.series_worker = None
        self.entries = []             # dicts: path, file, energy, header, error, row (result)
        # spectra added one by one (any folder) and header files set by hand, kept between sessions
        self.manual_headers = self._json_setting("series/manual_headers", {})
        added = self._json_setting("series/added_files", [])
        self._build_ui()
        self.spec_dir.setText(str(self.settings.value("series/spectra_dir", "")))
        flt = str(self.settings.value("series/filter", "*.asc;*PALS*.dat"))
        # "*.asc" was the default before MePS spectra could be read
        self.filter_edit.setText("*.asc;*PALS*.dat" if flt.strip() == "*.asc" else flt)
        self.header_dir.setText(str(self.settings.value("series/header_dir", "")
                                    or self.settings.value("header_dir", "")))
        own = self.settings.value("series/own_settings", "")
        try:
            self.set_own_settings(json.loads(own) if own else self.DEFAULT_OWN)
        except (ValueError, TypeError, KeyError):
            self.set_own_settings(self.DEFAULT_OWN)
        use_own = str(self.settings.value("series/use_own", "false")).lower() == "true"
        (self.src_own if use_own else self.src_analysis).setChecked(True)
        self._on_source()
        if self.spec_dir.text():
            self.scan()
        if added:
            self.add_files([p for p in added if os.path.isfile(p)], quiet=True)

    def _json_setting(self, key, default):
        try:
            v = json.loads(str(self.settings.value(key, "")) or "null")
        except ValueError:
            v = None
        return v if isinstance(v, type(default)) else default

    DEFAULT_OWN = {"components": [[150.0, False, None], [400.0, False, None], [2000.0, False, None]],
                   "start_fraction": 0.5, "stop_offset": 3000, "cut_out": [],
                   "bg_mode": "range", "bg_lo": 0, "bg_hi": 0, "bg_value": 1.0, "fix_bg": True,
                   "t0_fixed": False, "t0_offset": 0.0,
                   "irf_free": {"fwhms": False, "amps": False, "shifts": False}}

    def status(self, msg, ms=5000):
        self.win.statusBar().showMessage(msg, ms)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        panel = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(panel)
        pv.setContentsMargins(4, 4, 4, 4)

        box = QtWidgets.QGroupBox("Spectra")
        gl = QtWidgets.QGridLayout(box)
        self.spec_dir = QtWidgets.QLineEdit()
        self.spec_dir.setPlaceholderText("folder with the spectra of the series (optional)")
        self.spec_dir.editingFinished.connect(self.scan)
        gl.addWidget(QtWidgets.QLabel("Folder:"), 0, 0)
        gl.addWidget(self.spec_dir, 0, 1)
        b = QtWidgets.QToolButton(text="…")
        b.clicked.connect(lambda: self._choose(self.spec_dir, "Folder with the spectra"))
        gl.addWidget(b, 0, 2)
        self.filter_edit = QtWidgets.QLineEdit("*.asc;*PALS*.dat")
        self.filter_edit.setToolTip("File name patterns, separated by ';'.\n"
                                    "PLEPS spectra: *.asc   MePS spectra: *PALS*.dat\n"
                                    "(the MePS folders also hold *Measurement_Parameter* and *PHS* files)")
        self.filter_edit.editingFinished.connect(self.scan)
        gl.addWidget(QtWidgets.QLabel("Files:"), 1, 0)
        gl.addWidget(self.filter_edit, 1, 1, 1, 2)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Scan again", self.scan), ("All", lambda: self._check_all(True)),
                           ("None", lambda: self._check_all(False))):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        gl.addLayout(row, 2, 0, 1, 3)
        row = QtWidgets.QHBoxLayout()
        for text, slot, tip in (
                ("Add spectra…", self.add_files_dialog,
                 "Add single spectra from any folder to the list (or drop files on this tab).\n"
                 "They stay in the list when the folder is scanned again."),
                ("Remove selected", self.remove_selected, "Remove the selected rows from the list"),
                ("Clear list", self.clear_list, "Empty the list and the folder field")):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        gl.addLayout(row, 3, 0, 1, 3)
        pv.addWidget(box)

        box = QtWidgets.QGroupBox("Header files")
        gl = QtWidgets.QGridLayout(box)
        self.header_dir = QtWidgets.QLineEdit()
        self.header_dir.setPlaceholderText("folder with one header file per energy")
        self.header_dir.setToolTip("Each spectrum gets the header of its energy from this folder\n"
                                   "(header_4.00.dat, header4.00.dat, header_4.0.dat, …), e.g. the\n"
                                   "folder the Resolution function tab wrote its series to")
        self.header_dir.editingFinished.connect(self.update_headers)
        gl.addWidget(QtWidgets.QLabel("Folder:"), 0, 0)
        gl.addWidget(self.header_dir, 0, 1)
        b = QtWidgets.QToolButton(text="…")
        b.clicked.connect(lambda: self._choose(self.header_dir, "Folder with the header files"))
        gl.addWidget(b, 0, 2)
        self.header_info = QtWidgets.QLabel()
        self.header_info.setWordWrap(True)
        gl.addWidget(self.header_info, 1, 0, 1, 3)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Set header for selected…")
        b.setToolTip("Choose the header file of the selected spectra yourself\n"
                     "(also: double-click the header cell, or right-click in the list)")
        b.clicked.connect(self.set_header_dialog)
        row.addWidget(b)
        b = QtWidgets.QPushButton("Header from folder")
        b.setToolTip("The selected spectra get the header of their energy from the folder again")
        b.clicked.connect(lambda: self.reset_headers(self._selected_rows()))
        row.addWidget(b)
        gl.addLayout(row, 2, 0, 1, 3)
        pv.addWidget(box)

        box = QtWidgets.QGroupBox("Fit settings")
        bl = QtWidgets.QVBoxLayout(box)
        self.src_analysis = QtWidgets.QRadioButton("From the Spectrum analysis tab")
        self.src_analysis.setToolTip("Use what is set in the Spectrum analysis tab at the moment\n"
                                     "the series starts (set up there with one spectrum of the series)")
        self.src_own = QtWidgets.QRadioButton("Own series settings")
        self.src_own.setToolTip("Settings of this tab only; stop channel, cut-outs and time zero\n"
                                "are given relative to the peak of each spectrum")
        grp = QtWidgets.QButtonGroup(self)
        grp.addButton(self.src_analysis)
        grp.addButton(self.src_own)
        bl.addWidget(self.src_analysis)
        bl.addWidget(self.src_own)
        self.src_stack = QtWidgets.QStackedWidget()

        # page 0: summary of the analysis tab
        w0 = QtWidgets.QWidget()
        l0 = QtWidgets.QVBoxLayout(w0)
        l0.setContentsMargins(0, 0, 0, 0)
        self.settings_info = QtWidgets.QLabel()
        self.settings_info.setWordWrap(True)
        self.settings_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        l0.addWidget(self.settings_info)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Set up with selected spectrum")
        b.setToolTip("Open the selected spectrum in the Spectrum analysis tab to set up\n"
                     "start values, fit range, cut-outs and background there")
        b.clicked.connect(self.open_selected)
        row.addWidget(b)
        b = QtWidgets.QPushButton("Refresh")
        b.clicked.connect(self.update_settings_info)
        row.addWidget(b)
        l0.addLayout(row)
        l0.addStretch(1)
        self.src_stack.addWidget(w0)

        # page 1: own settings
        self.src_stack.addWidget(self._build_own_settings())
        bl.addWidget(self.src_stack)
        self.src_analysis.toggled.connect(self._on_source)
        pv.addWidget(box)

        self.run_btn = QtWidgets.QPushButton("Fit series  (F5)")
        self.run_btn.setMinimumHeight(36)
        f = self.run_btn.font()
        f.setBold(True)
        self.run_btn.setFont(f)
        self.run_btn.clicked.connect(self.run_fit)
        run_row = row = QtWidgets.QHBoxLayout()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setFormat("%v / %m")
        row.addWidget(self.progress, 1)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        row.addWidget(self.cancel_btn)
        pv.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(430)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 4)
        ll.addWidget(scroll, 1)
        ll.addWidget(self.run_btn)
        ll.addLayout(run_row)

        right = QtWidgets.QSplitter(Qt.Vertical)
        tw = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(tw)
        tl.setContentsMargins(0, 0, 0, 0)
        self.table = QtWidgets.QTableWidget(0, len(self.BASE_COLS))
        self.table.setHorizontalHeaderLabels(self.BASE_COLS)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setToolTip("Tick the spectra to fit. Double-click: open in the Spectrum analysis tab;\n"
                              "on the header cell: choose the header file. Right-click: more")
        self.table.cellDoubleClicked.connect(self._on_double_click)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        tl.addWidget(self.table)
        row = QtWidgets.QHBoxLayout()
        self.table_info = QtWidgets.QLabel()
        row.addWidget(self.table_info, 1)
        row.addWidget(QtWidgets.QLabel("Plot versus:"))
        self.x_combo = QtWidgets.QComboBox()
        self.x_combo.addItem("energy", "energy")
        self.x_combo.addItem("temperature", "temperature")
        self.x_combo.setToolTip("x axis of the plots: energy series or temperature series")
        self.x_combo.currentIndexChanged.connect(self.apply_theme)
        row.addWidget(self.x_combo)
        for text, slot in (("Copy table", self.copy_table), ("Save table…", self.save_table),
                           ("Save plot…", self.save_plot)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        tl.addLayout(row)
        right.addWidget(tw)
        self.figure = Figure(figsize=(8, 3), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        draw_lifetime_series(self.figure, [])
        right.addWidget(self.canvas)
        right.setSizes([450, 400])

        split = QtWidgets.QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([440, 1000])
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)

    def _build_own_settings(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        b = QtWidgets.QPushButton("Copy from Spectrum analysis tab")
        b.setToolTip("Fill in the settings of the Spectrum analysis tab (stop channel,\n"
                     "cut-outs and time zero converted to channels from its peak)")
        b.clicked.connect(self.copy_from_analysis)
        lay.addWidget(b)

        lay.addWidget(QtWidgets.QLabel("<b>Lifetime components</b>"))
        self.own_comp = NumTable([
            ("τ (ps)", "num", "Start value of the lifetime (or its value if fixed)"),
            ("fix τ", "check", "Keep this lifetime fixed"),
            ("I (%)", "num", "Fixed intensity in %; leave empty for a free intensity"),
        ])
        lay.addWidget(self.own_comp)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("+", lambda: self.own_comp.add_row([1000.0, False, None])),
                           ("−", self.own_comp.remove_selected)):
            b = QtWidgets.QToolButton(text=text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

        gl = QtWidgets.QGridLayout()
        self.own_start = spin(0.0001, 1.0, 0.5, 4, 0.05)
        self.own_start.setToolTip("The fit starts at the first channel left of the peak where the\n"
                                  "counts fall to this fraction of the peak.")
        gl.addWidget(QtWidgets.QLabel("Start at fraction of peak:"), 0, 0)
        gl.addWidget(self.own_start, 0, 1)
        self.own_stop = spin(1, 10 ** 6, 3000, 0, 10, " ch")
        self.own_stop.setToolTip("Stop channel = peak channel of each spectrum + this many channels")
        self.own_stop_label = QtWidgets.QLabel()
        self.own_stop.valueChanged.connect(self._update_own_labels)
        gl.addWidget(QtWidgets.QLabel("Stop after the peak:"), 1, 0)
        gl.addWidget(self.own_stop, 1, 1)
        gl.addWidget(self.own_stop_label, 1, 2)
        lay.addLayout(gl)

        lay.addWidget(QtWidgets.QLabel("<b>Cut out of the fit</b> (channels from the peak)"))
        self.own_cut = NumTable([
            ("from (ch)", "num", "First channel left out, counted from the peak (negative: before it)"),
            ("to (ch)", "num", "Last channel left out, counted from the peak"),
        ])
        self.own_cut.setToolTip("Each spectrum gets these ranges shifted to its own peak channel")
        lay.addWidget(self.own_cut)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QToolButton(text="+")
        b.clicked.connect(lambda: self.own_cut.add_row([None, None]))
        row.addWidget(b)
        b = QtWidgets.QToolButton(text="−")
        b.clicked.connect(self.own_cut.remove_selected)
        row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

        lay.addWidget(QtWidgets.QLabel("<b>Background and time zero</b>"))
        gl = QtWidgets.QGridLayout()
        self.own_bg_range = QtWidgets.QRadioButton("Mean of channels:")
        self.own_bg_range.setToolTip("Background of each spectrum = mean counts of this channel range")
        self.own_bg_lo = spin(0, 10 ** 6, 0, 0, 100)
        self.own_bg_hi = spin(0, 10 ** 6, 0, 0, 100)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.own_bg_lo)
        row.addWidget(QtWidgets.QLabel("–"))
        row.addWidget(self.own_bg_hi)
        gl.addWidget(self.own_bg_range, 0, 0)
        gl.addLayout(row, 0, 1)
        self.own_bg_val = QtWidgets.QRadioButton("Value:")
        self.own_bg_value = spin(0, 1e9, 1.0, 3, 1.0, " counts")
        gl.addWidget(self.own_bg_val, 1, 0)
        gl.addWidget(self.own_bg_value, 1, 1)
        grp = QtWidgets.QButtonGroup(w)
        grp.addButton(self.own_bg_range)
        grp.addButton(self.own_bg_val)
        self.own_bg_fixed = QtWidgets.QCheckBox("fixed")
        self.own_bg_fixed.setToolTip("Keep the background fixed (otherwise it is a start value)")
        gl.addWidget(self.own_bg_fixed, 0, 2)
        self.own_t0_fixed = QtWidgets.QCheckBox("fixed")
        self.own_t0 = spin(-10 ** 5, 10 ** 5, 0, 2, 0.5, " ch")
        self.own_t0.setToolTip("Time zero = peak channel + this offset; only used when fixed")
        gl.addWidget(QtWidgets.QLabel("Time zero (from peak):"), 2, 0)
        gl.addWidget(self.own_t0, 2, 1)
        gl.addWidget(self.own_t0_fixed, 2, 2)
        lay.addLayout(gl)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Fit IRF from header:"))
        self.own_irf = {}
        for key, text in (("fwhms", "FWHMs"), ("amps", "weights"), ("shifts", "shifts")):
            cb = QtWidgets.QCheckBox(text)
            cb.setToolTip(f"Fit the {text} of all Gaussians of each header (otherwise kept fixed)")
            self.own_irf[key] = cb
            cb.toggled.connect(self._update_irf_warning)
            row.addWidget(cb)
        row.addStretch(1)
        lay.addLayout(row)
        self.own_irf_warn = QtWidgets.QLabel()
        self.own_irf_warn.setWordWrap(True)
        self.own_irf_warn.setStyleSheet("color: #e8803a")
        self.own_irf_warn.setVisible(False)
        lay.addWidget(self.own_irf_warn)
        self.own_start.valueChanged.connect(self._update_irf_warning)
        return w

    def _update_irf_warning(self, *_):
        on = any(cb.isChecked() for cb in self.own_irf.values()) and self.own_start.value() > IRF_FIT_MAX_START
        self.own_irf_warn.setText("⚠ " + IRF_START_WARNING)
        self.own_irf_warn.setVisible(on)

    def _on_source(self, *_):
        self.src_stack.setCurrentIndex(0 if self.src_analysis.isChecked() else 1)
        self.settings.setValue("series/use_own", self.src_own.isChecked())
        self.update_settings_info()

    def _channel_ps(self):
        for e in self.entries:
            if e.get("channel_width"):
                return e["channel_width"] * 1000
        p = self.win.sample
        return p.spectrum.channel_width * 1000 if p.spectrum is not None else None

    def _update_own_labels(self, *_):
        ps = self._channel_ps()
        self.own_stop_label.setText(f"= {self.own_stop.value() * ps / 1000:.2f} ns" if ps else "")

    # ---------------------------------------------------- own series settings
    def own_settings(self):
        """Own settings as a plain dict (stored in QSettings). Raises ValueError for bad input."""
        t = self.own_comp
        comps = []
        for r in range(t.rowCount()):
            try:
                tau, fix, inten = t.value(r, 0), t.value(r, 1), t.value(r, 2)
            except ValueError:
                raise ValueError(f"Component {r + 1}: enter numbers.")
            if tau is None:
                raise ValueError(f"Component {r + 1}: enter a lifetime.")
            comps.append([tau, fix, inten])
        cuts = []
        for r in range(self.own_cut.rowCount()):
            try:
                a, b = self.own_cut.value(r, 0), self.own_cut.value(r, 1)
            except ValueError:
                raise ValueError(f"Cut-out range {r + 1}: enter channel numbers.")
            if a is None and b is None:
                continue
            if a is None or b is None:
                raise ValueError(f"Cut-out range {r + 1}: enter the first and the last channel.")
            a, b = int(round(a)), int(round(b))
            cuts.append([min(a, b), max(a, b)])
        return {"components": comps, "start_fraction": self.own_start.value(),
                "stop_offset": int(self.own_stop.value()), "cut_out": cuts,
                "bg_mode": "range" if self.own_bg_range.isChecked() else "value",
                "bg_lo": int(self.own_bg_lo.value()), "bg_hi": int(self.own_bg_hi.value()),
                "bg_value": self.own_bg_value.value(), "fix_bg": self.own_bg_fixed.isChecked(),
                "t0_fixed": self.own_t0_fixed.isChecked(), "t0_offset": self.own_t0.value(),
                "irf_free": {k: cb.isChecked() for k, cb in self.own_irf.items()}}

    def set_own_settings(self, d):
        self.own_comp.set_rows([[c[0], bool(c[1]), c[2]] for c in d["components"]])
        self.own_start.setValue(float(d["start_fraction"]))
        self.own_stop.setValue(int(d["stop_offset"]))
        self.own_cut.set_rows([[a, b] for a, b in d["cut_out"]])
        (self.own_bg_range if d["bg_mode"] == "range" else self.own_bg_val).setChecked(True)
        self.own_bg_lo.setValue(int(d["bg_lo"]))
        self.own_bg_hi.setValue(int(d["bg_hi"]))
        self.own_bg_value.setValue(float(d["bg_value"]))
        self.own_bg_fixed.setChecked(bool(d["fix_bg"]))
        self.own_t0_fixed.setChecked(bool(d["t0_fixed"]))
        self.own_t0.setValue(float(d["t0_offset"]))
        for k, cb in self.own_irf.items():
            cb.setChecked(bool(d.get("irf_free", {}).get(k, False)))
        self._update_own_labels()

    def own_template(self):
        """(template, template_peak, bg_range, irf_free) from the own settings: the template
        is relative to peak channel 0, so sample_series shifts it to each spectrum's peak."""
        d = self.own_settings()
        if not d["components"]:
            raise ValueError("Enter at least one lifetime component.")
        bg_range = None
        if d["bg_mode"] == "range":
            if d["bg_hi"] <= d["bg_lo"]:
                raise ValueError("Background: the channel range end must be larger than its start.")
            bg_range = (d["bg_lo"], d["bg_hi"])
        req = fr.FitRequest(
            components=[fr.Component(t, f, i) for t, f, i in d["components"]],
            gaussians=[], start_fraction=d["start_fraction"], stop_channel=d["stop_offset"],
            exclusions=[tuple(c) for c in d["cut_out"]], background=d["bg_value"],
            fix_background=d["fix_bg"], fixed_t0=d["t0_offset"] if d["t0_fixed"] else None)
        return req, 0, bg_range, d["irf_free"]

    def copy_from_analysis(self):
        p = self.win.sample
        if p.spectrum is None:
            self._error("Copy settings", "Load a spectrum in the Spectrum analysis tab first.")
            return
        try:
            req = p.build_request()
        except ValueError as e:
            self._error("Copy settings", f"Settings of the Spectrum analysis tab: {e}")
            return
        peak = int(p.spectrum.peak_channel)
        lo, hi = int(p.bg_lo.value()), int(p.bg_hi.value())
        free = {k: any(g.free.get(k) for g in req.gaussians) for k in ("fwhms", "amps", "shifts")}
        self.set_own_settings({
            "components": [[c.lifetime, c.fix_lifetime, c.intensity] for c in req.components],
            "start_fraction": req.start_fraction, "stop_offset": req.stop_channel - peak,
            "cut_out": [[a - peak, b - peak] for a, b in req.exclusions],
            "bg_mode": "range" if hi > lo else "value", "bg_lo": lo, "bg_hi": hi,
            "bg_value": req.background, "fix_bg": req.fix_background,
            "t0_fixed": req.fixed_t0 is not None,
            "t0_offset": 0.0 if req.fixed_t0 is None else req.fixed_t0 - peak, "irf_free": free})
        self.src_own.setChecked(True)
        self.status(f"Settings copied from {os.path.basename(p.spectrum_path)} (peak channel {peak})")

    def _choose(self, edit, title):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, title, edit.text())
        if d:
            edit.setText(d)
            self.scan() if edit is self.spec_dir else self.update_headers()

    def showEvent(self, e):
        self.update_settings_info()
        super().showEvent(e)

    # -------------------------------------------------------------- spectra
    @staticmethod
    def _norm(path):
        return os.path.normcase(os.path.abspath(path))

    def _read_entry(self, path, added=False):
        n = os.path.basename(path)
        try:
            spec, _ = fr.load_spectrum(path)
            e = {"path": path, "file": n, "energy": spec.energy, "temperature": spec.temperature,
                 "channel_width": spec.channel_width, "format": spec.format}
        except fr.PlainDataNeeded as ex:
            e = {"path": path, "file": n, "energy": np.nan, "error": f"not readable: {ex}", "plain": True}
        except fr.PlepsError as ex:
            e = {"path": path, "file": n, "energy": np.nan, "error": f"not readable: {ex}",
                 "unknown": "unknown spectrum format" in str(ex) or "not a spectrum" in str(ex)}
        e["added"] = added
        return e

    def _sort_entries(self):
        self.entries.sort(key=lambda x: (np.isnan(x["energy"]), x["energy"],
                                         x.get("temperature") or 0, x["file"], x["path"]))

    def scan(self):
        """Spectra of the folder (file patterns); spectra added one by one stay in the list."""
        folder = self.spec_dir.text().strip()
        found = []
        if os.path.isdir(folder):
            pats = [p.strip() for p in self.filter_edit.text().split(";") if p.strip()] or ["*"]
            names = sorted(n for n in os.listdir(folder)
                           if os.path.isfile(os.path.join(folder, n)) and not n.endswith(fitlog.SUFFIX)
                           and any(fnmatch.fnmatch(n.lower(), p.lower()) for p in pats))
            QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                found = [self._read_entry(os.path.join(folder, n)) for n in names]
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            # files that are no spectrum at all (MePS parameter files, notes, …) are left out
            self._skipped = sum(1 for e in found if e.get("unknown"))
            found = [e for e in found if not e.get("unknown")]
        if os.path.isdir(folder) or not folder:
            self.settings.setValue("series/spectra_dir", folder)
            self.settings.setValue("series/filter", self.filter_edit.text())
        have = {self._norm(e["path"]) for e in found}
        self.entries = found + [e for e in self.entries if e.get("added") and self._norm(e["path"]) not in have]
        self._sort_entries()
        self._update_own_labels()
        self.update_headers()

    def add_files(self, paths, quiet=False):
        """Add single spectra (any folder) to the list."""
        have = {self._norm(e["path"]) for e in self.entries}
        new = [p for p in dict.fromkeys(os.path.abspath(p) for p in paths) if self._norm(p) not in have]
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.entries += [self._read_entry(p, added=True) for p in new]
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        need = [e for e in self.entries if e.get("plain")]
        if need and not quiet and self.win.plain_data_dialog(need[0]["file"]):
            self.reread_plain()
            return
        self._sort_entries()
        self._save_list()
        self._update_own_labels()
        self.update_headers()
        if not quiet:
            self.status(f"Added {len(new)} spectr{'um' if len(new) == 1 else 'a'}"
                        + (f" ({len(paths) - len(new)} already in the list)" if len(paths) > len(new) else ""))

    def reread_plain(self):
        """Plain data settings changed: read the plain data files of the list again."""
        for i, e in enumerate(self.entries):
            if e.get("plain") or str(e.get("format", "")).startswith("plain"):
                self.entries[i] = self._read_entry(e["path"], e.get("added", False))
        self._sort_entries()
        self.update_headers()

    def add_files_dialog(self):
        start = str(self.settings.value("series/add_dir", "") or self.spec_dir.text())
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Add spectra to the series", start,
                                                          SPECTRUM_FILTER)
        if paths:
            self.settings.setValue("series/add_dir", os.path.dirname(paths[0]))
            self.add_files(paths)

    def _selected_rows(self):
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def remove_selected(self):
        rows = set(self._selected_rows())
        if not rows:
            self.status("Select the rows to remove")
            return
        gone = [e for i, e in enumerate(self.entries) if i in rows]
        self.entries = [e for i, e in enumerate(self.entries) if i not in rows]
        for e in gone:
            self.manual_headers.pop(e["path"], None)
        self._save_list()
        self.fill_table()
        n_folder = sum(not e.get("added") for e in gone)
        self.status(f"Removed {len(gone)} spectra"
                    + (f" ({n_folder} from the folder come back with 'Scan again')" if n_folder else ""))

    def clear_list(self):
        self.entries = []
        self.manual_headers = {}
        self.spec_dir.clear()
        self.settings.setValue("series/spectra_dir", "")
        self._save_list()
        self.update_headers()

    def _save_list(self):
        paths = {e["path"] for e in self.entries}
        self.manual_headers = {k: v for k, v in self.manual_headers.items() if k in paths}
        self.settings.setValue("series/added_files",
                               json.dumps([e["path"] for e in self.entries if e.get("added")]))
        self.settings.setValue("series/manual_headers", json.dumps(self.manual_headers))

    # -------------------------------------------------------------- headers
    def set_header(self, rows, header):
        """Header file chosen by hand for the spectra in these rows."""
        try:
            fr.load_header(header)
        except fr.PlepsError as e:
            self._error("Header file", f"{os.path.basename(header)} cannot be read as header file:\n{e}")
            return False
        for i in rows:
            self.manual_headers[self.entries[i]["path"]] = header
        self._save_list()
        self.update_headers()
        return True

    def reset_headers(self, rows):
        for i in rows:
            self.manual_headers.pop(self.entries[i]["path"], None)
        self._save_list()
        self.update_headers()

    def set_header_dialog(self, rows=None):
        rows = self._selected_rows() if rows is None else rows
        if not rows:
            self.status("Select the spectra (rows) first")
            return
        start = str(self.settings.value("series/manual_header_dir", "") or self.header_dir.text())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, f"Header file for {len(rows)} spectr{'um' if len(rows) == 1 else 'a'}", start,
            "Header files (*.dat *.txt);;All files (*)")
        if path:
            self.settings.setValue("series/manual_header_dir", os.path.dirname(path))
            self.set_header(rows, path)

    def _on_double_click(self, row, col):
        if col == 3:
            self.set_header_dialog([row])
        else:
            self.open_selected()

    def _table_menu(self, pos):
        rows = self._selected_rows()
        if not rows:
            return
        m = QtWidgets.QMenu(self)
        m.addAction("Open in the Spectrum analysis tab", self.open_selected)
        m.addSeparator()
        m.addAction("Set header file…", lambda: self.set_header_dialog(rows))
        a = m.addAction("Header from folder (by energy)", lambda: self.reset_headers(rows))
        a.setEnabled(any(self.entries[i]["path"] in self.manual_headers for i in rows))
        m.addSeparator()
        m.addAction("Remove from list", self.remove_selected)
        m.exec_(self.table.viewport().mapToGlobal(pos))

    def update_headers(self):
        folder = self.header_dir.text().strip()
        self.settings.setValue("series/header_dir", folder)
        found = 0
        for e in self.entries:
            e["manual_header"] = self.manual_headers.get(e["path"])
            e["header"] = e["manual_header"] or (fr.find_header([folder], e["energy"])
                                                 if os.path.isdir(folder) and np.isfinite(e["energy"]) else None)
            found += e["header"] is not None
        n_manual = sum(1 for e in self.entries if e["manual_header"])
        manual = f" ({n_manual} set by hand)" if n_manual else ""
        missing = sorted({f"{e['energy']:g}" for e in self.entries
                          if e["header"] is None and np.isfinite(e["energy"])}, key=float)
        if not os.path.isdir(folder) and missing:
            self.header_info.setText(f"headers for {found} of {len(self.entries)} spectra{manual}<br>"
                                     "⚠ choose the folder or set headers by hand")
        else:
            self.header_info.setText(f"headers for {found} of {len(self.entries)} spectra{manual}"
                                     + (f" – missing: {', '.join(missing)} keV" if missing else ""))
        self.fill_table()

    def fill_table(self, rows=None):
        """Spectra list; with rows (series results) the result columns are added."""
        res_head, res_by_path = [], {}
        if rows:
            text = fr.sample_series_table(rows).split("\n")
            head = text[0].split("\t")
            keep = [i for i, h in enumerate(head) if h not in ("file", "E (keV)", "T (K)", "header / error")]
            res_head = [head[i] for i in keep]
            for r, line in zip(rows, text[1:]):
                cells = line.split("\t")
                res_by_path[r["path"]] = [cells[i] for i in keep] if "fit" in r else []
        checked = {e["path"] for e in self.entries if e.get("checked", True)}
        t = self.table
        t.clear()
        cols = self.BASE_COLS + res_head
        t.setColumnCount(len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.setRowCount(len(self.entries))
        for i, e in enumerate(self.entries):
            status = e.get("result_status", "")
            if e.get("error"):
                status = e["error"]
            elif e.get("header") is None:
                status = "no header for this energy (double-click the header cell to choose one)"
            hdr = os.path.basename(e["header"]) if e.get("header") else "—"
            if e.get("manual_header"):
                hdr += "  (by hand)"
            cells = [e["file"], "" if np.isnan(e["energy"]) else f"{e['energy']:g}",
                     f"{e['temperature']:g}" if e.get("temperature") is not None else "", hdr, status]
            cells += res_by_path.get(e["path"], e.get("result_cells", []))
            for j, c in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(c)
                if j == 0:
                    item.setToolTip(e["path"] + ("\n(added by hand)" if e.get("added") else ""))
                    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                    usable = not e.get("error", "").startswith("not readable") and e.get("header")
                    item.setCheckState(Qt.Checked if usable and e["path"] in checked else Qt.Unchecked)
                if j == 3 and e.get("header"):
                    item.setToolTip(e["header"] + ("\n(chosen by hand)" if e.get("manual_header") else
                                                   "\n(from the header folder, by energy)"))
                if j == 4 and (e.get("error") or e.get("header") is None):
                    item.setForeground(QtGui.QColor("#d62728"))
                    item.setToolTip(c)
                t.setItem(i, j, item)
            if e["path"] in res_by_path:
                e["result_cells"] = res_by_path[e["path"]]
        t.resizeColumnsToContents()
        n_ok = sum(1 for e in self.entries if e.get("header") and not e.get("error"))
        n_dirs = len({os.path.dirname(e["path"]) for e in self.entries})
        skipped = getattr(self, "_skipped", 0)
        self.table_info.setText(f"{len(self.entries)} spectra" + (f" from {n_dirs} folders" if n_dirs > 1 else "")
                                + f", {n_ok} with header"
                                + (f" ({skipped} other files of the folder are no spectra)" if skipped else ""))

    def _check_all(self, on):
        for i in range(self.table.rowCount()):
            self.table.item(i, 0).setCheckState(Qt.Checked if on else Qt.Unchecked)

    def checked_entries(self):
        out = []
        for i, e in enumerate(self.entries):
            item = self.table.item(i, 0)
            e["checked"] = item is not None and item.checkState() == Qt.Checked
            if e["checked"]:
                out.append(e)
        return out

    def open_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows and self.entries:
            rows = [0]
        if rows:
            self.win.pages.setCurrentWidget(self.win.sample)
            self.win.sample.load_spectrum(self.entries[rows[0]]["path"])

    # ------------------------------------------------------------- settings
    def update_settings_info(self):
        self._update_own_labels()
        p = self.win.sample
        if p.spectrum is None:
            self.settings_info.setText("<span style='color:#d62728'>Load one spectrum of the series in the "
                                       "Spectrum analysis tab and set up the fit there (or select a "
                                       "spectrum here and press 'Set up with selected spectrum').</span>")
            return
        try:
            req = p.build_request()
        except ValueError as e:
            self.settings_info.setText(f"<span style='color:#d62728'>⚠ {e}</span>")
            return
        comps = ", ".join(f"{c.lifetime:g}{' fixed' if c.fix_lifetime else ''}"
                          + (f" (I {c.intensity:g} %)" if c.intensity is not None else "") for c in req.components)
        peak = p.spectrum.peak_channel
        ps = p.spectrum.channel_width * 1000
        cuts = ", ".join(f"{a - peak:+d}…{b - peak:+d}" for a, b in req.exclusions) or "none"
        lo, hi = int(p.bg_lo.value()), int(p.bg_hi.value())
        free_irf = [k for g in req.gaussians for k, v in g.free.items() if v]
        self.settings_info.setText(
            f"set up with <b>{os.path.basename(p.spectrum_path)}</b><br>"
            f"lifetimes (ps): {comps}<br>"
            f"fit range: start {req.start_fraction:g} of the peak, stop peak {req.stop_channel - peak:+d} ch "
            f"({(req.stop_channel - peak) * ps / 1000:+.2f} ns)<br>"
            f"cut out (ch from the peak): {cuts}<br>"
            f"background: " + (f"mean of channels {lo}–{hi}" if hi > lo else f"{req.background:g}")
            + (" (fixed)" if req.fix_background else " (start value)") + "<br>"
            f"time zero: {'fixed' if req.fixed_t0 is not None else 'free'}; IRF from the header of each energy"
            + (f", fitted: {', '.join(sorted(set(free_irf)))}" if free_irf else ""))

    # ------------------------------------------------------------------ run
    def busy(self):
        return self.series_worker is not None and self.series_worker.isRunning()

    def run_fit(self):
        if self.busy():
            return
        p = self.win.sample
        sel = self.checked_entries()
        folder = self.header_dir.text().strip()
        problems = []
        if not sel:
            if any(e.get("header") is None for e in self.entries):
                problems.append("Spectra without header cannot be fitted: choose the header folder or\n"
                                "set the header files by hand (double-click the header cell).")
            else:
                problems.append("Tick the spectra to fit.")
        template = None
        if self.src_own.isChecked():
            try:
                template, peak, bg_range, irf_free = self.own_template()
                self.save_settings()
            except ValueError as e:
                problems.append(f"Series settings: {e}")
        elif p.spectrum is None:
            problems.append("Set up the fit in the Spectrum analysis tab with one spectrum of the series\n"
                            "or choose 'Own series settings'.")
        else:
            try:
                template = p.build_request()
                peak, irf_free = int(p.spectrum.peak_channel), None
                lo, hi = int(p.bg_lo.value()), int(p.bg_hi.value())
                bg_range = (lo, hi) if hi > lo else None
            except ValueError as e:
                problems.append(f"Fit settings: {e}")
        if problems:
            self._error("Fit series", "\n".join(problems))
            return
        for e in self.entries:
            e.pop("result_status", None)
            e.pop("result_cells", None)
        self.fill_table()
        self.progress.setRange(0, len(sel))
        self.progress.setValue(0)
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self._series_started = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        self._series_total = len(sel)
        self._series_from = ("own series settings (Series tab)" if self.src_own.isChecked() else
                             f"Spectrum analysis tab (set up with {os.path.basename(p.spectrum_path)})")
        dirs = sorted({os.path.dirname(e["path"]) for e in sel})
        by_hand = [e for e in sel if e.get("manual_header")]
        self._series_dirs = ("; ".join(dirs), folder if len(by_hand) < len(sel) else "")
        self._series_files = [os.path.basename(e["path"]) if len(dirs) == 1 else e["path"] for e in sel]
        self._series_extra = (f"header files chosen by hand for {len(by_hand)} of {len(sel)} spectra"
                              if by_hand else "")
        self.series_worker = SeriesWorker(
            fr.sample_series, paths=[e["path"] for e in sel], template=template,
            template_peak=peak, header_folder=folder if os.path.isdir(folder) else "", bg_range=bg_range,
            irf_free=irf_free, headers={e["path"]: e["manual_header"] for e in by_hand})
        self.series_worker.progress.connect(self._on_progress)
        self.series_worker.done.connect(self._done)
        self.series_worker.start()

    def _on_progress(self, i, n, name):
        self.progress.setValue(i)
        self.status(f"Series: fitting {name} ({i + 1} of {n})", 0)

    def cancel(self):
        if self.series_worker is not None:
            self.series_worker.cancel = True
            self.status("Series: stopping after the current spectrum…", 0)

    def _done(self, rows):
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress.setValue(self.progress.maximum() if not self.series_worker.cancel else self.progress.value())
        self.rows = rows
        p = self.win.sample
        by_path = {e["path"]: e for e in self.entries}
        order = {self._norm(r["path"]): i for i, r in enumerate(rows)}
        files = sorted(self._series_files, key=lambda f: order.get(
            self._norm(f if os.path.isabs(f) else os.path.join(self._series_dirs[0], f)), 1e9))
        cancelled = self.series_worker.cancel and len(rows) < self._series_total
        for i, r in enumerate(rows, 1):
            p._log(f"=== series: {r['file']} ===\n" + r.get("log", ""))
            e = by_path.get(r["path"])
            if e is not None:
                e["result_status"] = (f"χ² = {r['chi2']:.3f}" if "fit" in r else "FAILED: " + r.get("error", ""))
            if "request" in r:
                d = fitlog.settings_dict("sample", r["request"], r.get("header", ""), r.get("bg_range"))
                d["series"] = fitlog.series_info(
                    self._series_started, i, self._series_total, self._series_from,
                    spectra_folder=self._series_dirs[0], header_folder=self._series_dirs[1], files=files,
                    extra="; ".join(x for x in (self._series_extra, "series cancelled after this spectrum"
                                                if cancelled and i == len(rows) else "") if x))
                p._write_log(r["path"], r["spectrum"], d, fit=r.get("fit"), error=r.get("error", ""),
                             ensure=True)
        self.fill_table(rows)
        temps = {r.get("temperature") for r in rows if "fit" in r}
        energies = {r["energy"] for r in rows if "fit" in r}
        if len(energies) == 1 and len(temps) > 1 and None not in temps:
            self.x_combo.setCurrentIndex(1)                 # a temperature series
        elif len(energies) > 1:
            self.x_combo.setCurrentIndex(0)
        draw_lifetime_series(self.figure, rows, self.x_combo.currentData())
        self.canvas.draw_idle()
        ok = sum("fit" in r for r in rows)
        self.status(f"Series done: {ok} of {len(rows)} spectra fitted"
                    + (" (cancelled)" if self.series_worker.cancel else "") + " – each fit log has the entry", 10000)

    def apply_theme(self):
        self.figure.set_facecolor(MPL_THEMES[_theme["dark"]]["fig"])
        draw_lifetime_series(self.figure, getattr(self, "rows", []), self.x_combo.currentData())
        self.canvas.draw_idle()

    # --------------------------------------------------------------- output
    def _table_text(self):
        rows = getattr(self, "rows", None)
        return fr.sample_series_table(rows) if rows else ""

    def copy_table(self):
        if self._table_text():
            QtWidgets.QApplication.clipboard().setText(self._table_text())
            self.status("Series table copied to the clipboard")

    def save_table(self):
        if not self._table_text():
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save table", os.path.join(self._out_dir(), "series_results.txt"), "Text (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self._table_text() + "\n")
            self.status(f"Saved {path}")

    def _out_dir(self):
        if os.path.isdir(self.spec_dir.text()):
            return self.spec_dir.text()
        return os.path.dirname(self.entries[0]["path"]) if self.entries else ""

    def save_plot(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save plot", os.path.join(self._out_dir(), "series_results.pdf"),
            "PDF (*.pdf);;PNG (*.png);;SVG (*.svg)")
        if path:
            self.figure.savefig(path, dpi=200)
            self.status(f"Saved {path}")

    # ------------------------------------------------- FitPage interface
    def handle_drop(self, paths):
        folders = [x for x in paths if os.path.isdir(x)]
        files = [x for x in paths if os.path.isfile(x)]
        if folders:
            self.spec_dir.setText(folders[0])
            self.scan()
        if files:
            self.add_files(files)

    def cancel_pick(self):
        return False

    def save_settings(self):
        try:
            self.settings.setValue("series/own_settings", json.dumps(self.own_settings()))
        except ValueError:
            pass
        self.settings.setValue("series/use_own", self.src_own.isChecked())
        self.settings.setValue("series/spectra_dir", self.spec_dir.text())
        self.settings.setValue("series/filter", self.filter_edit.text())
        self.settings.setValue("series/header_dir", self.header_dir.text())

    def _error(self, title, msg):
        QtWidgets.QMessageBox.warning(self, title, msg)


class MainWindow(QtWidgets.QMainWindow):
    """Tabs: lifetime analysis of a sample spectrum, series of spectra with the same
    settings, and the resolution function fit with a reference sample (creates the
    header files the analysis uses)."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1450, 900)
        self.setAcceptDrops(True)
        self.settings = QtCore.QSettings(SETTINGS_KEY, SETTINGS_KEY)
        self._load_plain_settings()
        self.statusBar()
        self.pages = QtWidgets.QTabWidget()
        self.sample = FitPage(self, "sample")
        self.irf = FitPage(self, "irf")
        self.series = SeriesPage(self)
        self.pages.addTab(self.sample, "Spectrum analysis")
        self.pages.addTab(self.series, "Series")
        self.pages.addTab(self.irf, "Resolution function")
        self.pages.setTabToolTip(1, "Fit all spectra of a folder with the settings of the Spectrum\n"
                                    "analysis tab; headers by energy from a header folder")
        self.pages.setTabToolTip(2, "Fit the resolution function to a reference sample with known\n"
                                    "lifetimes and write header files (one energy or a series)")
        self.pages.currentChanged.connect(self.update_title)
        self.setCentralWidget(self.pages)
        QtWidgets.QShortcut(QtGui.QKeySequence("F5"), self, activated=lambda: self.page().run_fit())
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        self.pages.setCurrentIndex(int(self.settings.value("tab", 0)))

        app = QtWidgets.QApplication.instance()
        self._light_style = app.style().objectName()
        self._light_palette = QtGui.QPalette(app.palette())
        dm = self.menuBar().addMenu("&Data")
        a = dm.addAction("Plain data files…")
        a.setToolTip("How to read spectra without PLEPS/MePS header (only the counts)")
        a.triggered.connect(lambda: self.plain_data_dialog())
        vm = self.menuBar().addMenu("&View")
        self.dark_action = vm.addAction("Dark mode")
        self.dark_action.setCheckable(True)
        self.dark_action.setShortcut("Ctrl+D")
        self.dark_action.setToolTip("Switch between dark and light mode")
        self.dark_action.toggled.connect(self.apply_theme)
        # dark mode is the default; the last choice is remembered
        dark = str(self.settings.value("dark_mode", "true")).lower() == "true"
        self.dark_action.setChecked(dark)
        if not dark:
            self.apply_theme(False)

    def _load_plain_settings(self):
        s = self.settings
        e = str(s.value("plain/energy", ""))
        fr.PLAIN = fr.PlainData(enabled=str(s.value("plain/enabled", "false")).lower() == "true",
                                channel_width_ps=float(s.value("plain/channel_width_ps", 0) or 0),
                                energy=float(e) if e else None,
                                reverse=str(s.value("plain/reverse", "false")).lower() == "true")

    def plain_data_dialog(self, file_name=""):
        """Settings for spectra without PLEPS/MePS header. True if plain data reading is
        set up afterwards (and the settings changed or were confirmed)."""
        p = fr.PLAIN
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Plain data files")
        lay = QtWidgets.QVBoxLayout(d)
        info = QtWidgets.QLabel(
            (f"<b>{file_name}</b> has no PLEPS or MePS header.<br><br>" if file_name else "")
            + "Files without header are read as plain data: one number (counts) per line; with "
              "several columns the last one is used, text lines at the top are skipped.<br>"
              "The file does not tell the channel width, so give it here. Without an energy the header "
              "file (resolution function) is chosen by hand: <i>Open header…</i> in the Spectrum analysis "
              "tab, <i>Set header for selected…</i> in the Series tab.")
        info.setWordWrap(True)
        info.setMinimumWidth(460)
        lay.addWidget(info)
        on = QtWidgets.QCheckBox("Read files without header as plain data")
        on.setChecked(p.enabled or bool(file_name))
        lay.addWidget(on)
        form = QtWidgets.QFormLayout()
        cw = spin(0.001, 100000, p.channel_width_ps or 0, 4, 1, " ps")
        cw.setSpecialValueText("—")
        cw.setMinimum(0)
        cw.setToolTip("Time per channel of the measurement (e.g. from the TAC/digitizer settings)")
        form.addRow("Channel width:", cw)
        en = spin(0, 1000, p.energy or 0, 2, 0.5, " keV")
        en.setSpecialValueText("unknown")
        en.setToolTip("Positron energy, if all plain data files have the same one (otherwise 'unknown').\n"
                      "With an energy the header can also be found by energy in a header folder.")
        form.addRow("Energy:", en)
        lay.addLayout(form)
        rev = QtWidgets.QCheckBox("Counts in reversed time order (the last number is the earliest time)")
        rev.setChecked(p.reverse)
        lay.addWidget(rev)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        lay.addWidget(bb)

        def check():
            if on.isChecked() and cw.value() <= 0:
                QtWidgets.QMessageBox.warning(d, "Plain data files", "Enter the channel width.")
                return
            d.accept()
        bb.accepted.disconnect()
        bb.accepted.connect(check)
        if d.exec_() != QtWidgets.QDialog.Accepted:
            return False
        fr.PLAIN = fr.PlainData(on.isChecked(), cw.value(), en.value() or None, rev.isChecked())
        s = self.settings
        s.setValue("plain/enabled", fr.PLAIN.enabled)
        s.setValue("plain/channel_width_ps", fr.PLAIN.channel_width_ps)
        s.setValue("plain/energy", "" if fr.PLAIN.energy is None else fr.PLAIN.energy)
        s.setValue("plain/reverse", fr.PLAIN.reverse)
        if not file_name and hasattr(self, "series"):
            self.series.reread_plain()
        return fr.PLAIN.enabled

    def apply_theme(self, dark):
        app = QtWidgets.QApplication.instance()
        if dark:
            app.setStyle(DarkStyle())
            app.setPalette(dark_palette())
        else:
            app.setStyle(QtWidgets.QStyleFactory.create(self._light_style))
            app.setPalette(self._light_palette)
        apply_mpl_theme(dark)
        self.settings.setValue("dark_mode", bool(dark))

        for p in (self.sample, self.irf):
            p.figure.set_facecolor(MPL_THEMES[bool(dark)]["fig"])
            p.toolbar.refresh_icons()
            p.redraw()
        self.series.apply_theme()

    def page(self) -> FitPage:
        return self.pages.currentWidget()

    def update_title(self, *_):
        p = self.page()
        self.setWindowTitle(f"{APP_NAME} – {os.path.basename(p.spectrum_path)}" if p.spectrum_path else APP_NAME)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        self.page().handle_drop(paths)

    def keyPressEvent(self, e):
        if not (e.key() == Qt.Key_Escape and self.page().cancel_pick()):
            super().keyPressEvent(e)

    def closeEvent(self, event):
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("tab", self.pages.currentIndex())
        self.series.save_settings()
        if self.series.busy():
            self.series.series_worker.cancel = True
            self.series.series_worker.wait(60000)
        for p in (self.sample, self.irf):
            p.save_settings()
            for w in (p.worker, p.series_worker):
                if w is not None and w.isRunning():
                    if w is p.series_worker:
                        w.cancel = True
                    w.wait(60000)
        super().closeEvent(event)


def icon_path(ext="ico"):
    """App icon (made from the SVG by dev/make_icon.py); in the exe it sits in the
    PyInstaller data folder."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "icons", f"tauSA2026.{ext}")


def main():
    if sys.platform == "win32":
        # own taskbar entry and icon instead of the one of python.exe
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("TauSpectraAnalyzer.2026")
        except Exception:
            pass
    QtCore.QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    if os.path.isfile(icon_path()):
        app.setWindowIcon(QtGui.QIcon(icon_path()))
    w = MainWindow()
    w.show()
    for arg in sys.argv[1:]:
        if os.path.basename(arg).lower().startswith("header"):
            w.sample.load_header(arg)
        elif os.path.isfile(arg):
            w.sample.load_spectrum(arg)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
