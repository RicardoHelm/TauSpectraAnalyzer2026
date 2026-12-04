"""
Writes a synthetic PLEPS spectrum (.asc) and the matching header file into dev/sample_data.
The true values are set below, so a fit must find them again.

    C:/Users/a/anaconda3/python.exe dev/make_sample_data.py
"""

import os
from datetime import date

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "sample_data")

ENERGY = 11.0                 # keV
CHANNEL_WIDTH = 0.003         # ns
CHANNELS = 8192
T0 = 1500.3                   # channel of time zero
LIFETIMES = [145.0, 400.0, 2000.0]      # ps
INTENSITIES = [85.0, 13.0, 2.0]         # %
IRF_FWHMS = [250.0, 420.0]              # ps
IRF_WEIGHTS = [80.0, 20.0]              # %
IRF_SHIFTS = [0.0, 30.0]                # ps
COUNTS = 5e6
BACKGROUND = 20.0                       # counts per channel
SEED = 1


def model():
    """Binned lifetime spectrum: sum of exponentials convolved with the Gaussian IRF."""
    ps = CHANNEL_WIDTH * 1000
    sub = 10                                        # sub-steps per channel
    t = (np.arange(CHANNELS * sub) / sub - T0) * ps    # ps, left edges of sub-steps
    dt = ps / sub
    decay = np.zeros_like(t)
    for tau, I in zip(LIFETIMES, INTENSITIES):
        decay += np.where(t >= 0, I / 100 / tau * np.exp(-np.clip(t, 0, None) / tau), 0)
    k = np.arange(-int(2000 / dt), int(2000 / dt) + 1) * dt
    irf = np.zeros_like(k)
    for w, a, s in zip(IRF_FWHMS, IRF_WEIGHTS, IRF_SHIFTS):
        sig = w / (2 * np.sqrt(2 * np.log(2)))
        irf += a / 100 * np.exp(-0.5 * ((k - s) / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
    conv = np.convolve(decay, irf, mode="same") * dt * dt
    return COUNTS * conv.reshape(CHANNELS, sub).sum(axis=1) + BACKGROUND


def write_spectrum(name, data):
    path = os.path.join(OUT, name + ".asc")
    with open(path, "w") as f:
        f.write("[Probe]\n")
        f.write(f"Name= {name}\n")
        f.write(f"Kanalbreite= {CHANNEL_WIDTH}\n")
        f.write(f"Eingestellter Wert= {ENERGY}\n")
        f.write("[Daten]\n")
        for v in data[::-1]:                        # PLEPS files store the time axis reversed
            f.write(f"{int(v)}\n")
    return path


def write_header(spec_file):
    """Header in the format written by pleps.fit.save_header."""
    def row(values, weight_row=False):
        values = list(values) + [0.0] * (7 - len(values))
        if weight_row:
            return "".join(("  " if v >= 10 else "   ") + "%.5f" % v for v in values) + "\n"
        return "".join("%10.5f" % v for v in values) + "\n"

    width = int(round(CHANNEL_WIDTH * 100000))
    path = os.path.join(OUT, f"header{ENERGY:.2f}.dat")
    with open(path, "w") as h:
        h.write("99   11800synthetic\n")
        h.write("  %-3d  %d    %d    670     1     1\n" % (width, int(T0) * 10, int(BACKGROUND) * 10))
        h.write(f" FILE   : {spec_file}\n SAMPLE : synthetic\n Date   : {date.today().isoformat()}\n")
        h.write(f" E (keV): {ENERGY}\n TEMP   : NAN \n COMMENT: synthetic test header \n")
        h.write("001%4d%4d%d%d0100   0   0   0   0\n" % (1400, 7000, len(IRF_FWHMS), len(LIFETIMES)))
        h.write(row(np.array(IRF_FWHMS) / 1000))
        h.write(row(IRF_WEIGHTS, weight_row=True))
        h.write(row(np.array(IRF_SHIFTS) / 1000))
        h.write(row(np.array(LIFETIMES) / 1000))
        h.write("   0.0       0.0       0.0       0.0       0.00000   0.00000   0.00000")
    return path


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    name = f"synthetic_{ENERGY:.2f}keV"
    spec = write_spectrum(name, rng.poisson(model()))
    print("wrote", spec)
    print("wrote", write_header(name + ".asc"))
