"""Builds src/icons/tauSA2026.png and .ico from src/icons/tauSA2026_original.svg
(Inkscape file on an A4 page; the icon is the square at the top left).

Run once after changing the SVG:  python dev/make_icon.py
(not with QT_QPA_PLATFORM=offscreen: that platform has no system fonts, the text
would come out as boxes)
"""
import os
import re
import sys

from PIL import Image
from PyQt5 import QtCore, QtGui, QtSvg, QtWidgets

HERE = os.path.dirname(os.path.abspath(__file__))
ICONS = os.path.join(HERE, "..", "src", "icons")
SRC = os.path.join(ICONS, "tauSA2026_original.svg")


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    svg = open(SRC, encoding="utf8").read()
    # crop the A4 page to the square image (x, y = 0.529 mm, 209.55 mm wide)
    svg = re.sub(r'width="210mm"\s+height="297mm"\s+viewBox="0 0 210 297"',
                 'width="209.55mm" height="209.55mm" viewBox="0.529 0.529 209.55 209.55"', svg, count=1)
    assert "209.55mm" in svg, "SVG page size not found"
    renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg.encode("utf8")))
    assert renderer.isValid()
    big = 1024
    img = QtGui.QImage(big, big, QtGui.QImage.Format_ARGB32)
    img.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(img)
    p.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.TextAntialiasing
                     | QtGui.QPainter.SmoothPixmapTransform)
    renderer.render(p)
    p.end()
    tmp = os.path.join(ICONS, "_render.png")
    img.save(tmp)
    im = Image.open(tmp).convert("RGBA")
    os.remove(tmp)
    im.resize((256, 256), Image.LANCZOS).save(os.path.join(ICONS, "tauSA2026.png"))
    im.save(os.path.join(ICONS, "tauSA2026.ico"),
            sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("icons written to", os.path.abspath(ICONS))


if __name__ == "__main__":
    main()
