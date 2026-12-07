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
LIFETIMES = [110.0, 400.0, 2000.0]      # ps
INTENSITIES = [75.0, 15.0, 10.0]        # %
IRF_FWHMS = [210.0, 270.0, 400.0]       # ps; effective FWHM of the sum: 219.5 ps
IRF_WEIGHTS = [80.0, 15.0, 5.0]         # %
IRF_SHIFTS = [0.0, 25.0, 60.0]          # ps
COUNTS = 5e6
BACKGROUND = 1.0                        # counts per channel
SEED = 1


def model(lifetimes=None, intensities=None, fwhms=None, weights=None, shifts=None, background=None):
    """Binned lifetime spectrum: sum of exponentials convolved with the Gaussian IRF."""
    lifetimes = LIFETIMES if lifetimes is None else lifetimes
    intensities = INTENSITIES if intensities is None else intensities
    fwhms = IRF_FWHMS if fwhms is None else fwhms
    weights = IRF_WEIGHTS if weights is None else weights
    shifts = IRF_SHIFTS if shifts is None else shifts
    ps = CHANNEL_WIDTH * 1000
    sub = 10                                        # sub-steps per channel
    t = (np.arange(CHANNELS * sub) / sub - T0) * ps    # ps, left edges of sub-steps
    dt = ps / sub
    decay = np.zeros_like(t)
    for tau, I in zip(lifetimes, intensities):
        decay += np.where(t >= 0, I / 100 / tau * np.exp(-np.clip(t, 0, None) / tau), 0)
    k = np.arange(-int(2000 / dt), int(2000 / dt) + 1) * dt
    irf = np.zeros_like(k)
    for w, a, s in zip(fwhms, weights, shifts):
        sig = w / (2 * np.sqrt(2 * np.log(2)))
        irf += a / 100 * np.exp(-0.5 * ((k - s) / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
    conv = np.convolve(decay, irf, mode="same") * dt * dt
    return COUNTS * conv.reshape(CHANNELS, sub).sum(axis=1) + (BACKGROUND if background is None else background)


def write_spectrum(name, data, energy=None, folder=None):
    energy = ENERGY if energy is None else energy
    path = os.path.join(folder or OUT, name + ".asc")
    with open(path, "w") as f:
        f.write("[Probe]\n")
        f.write(f"Name= {name}\n")
        f.write(f"Kanalbreite= {CHANNEL_WIDTH}\n")
        f.write(f"Eingestellter Wert= {energy:.2f}\n")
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


# Reference sample for the resolution function fit: known lifetimes, the IRF gets
# wider with energy (values made up for testing).
REF_LIFETIMES = [180.0, 380.0]          # ps
REF_INTENSITIES = [80.0, 20.0]          # %
REF_BACKGROUND = 20.0                   # counts per channel
REF_SERIES = {                          # energy (keV): (FWHMs, weights, shifts)
    2.0: ([240.0, 400.0], [85.0, 15.0], [0.0, 25.0]),
    6.0: ([255.0, 420.0], [80.0, 20.0], [0.0, 30.0]),
    11.0: ([270.0, 450.0], [75.0, 25.0], [0.0, 35.0]),
}


def write_reference_series(rng):
    folder = os.path.join(OUT, "reference")
    os.makedirs(folder, exist_ok=True)
    for energy, (w, a, s) in REF_SERIES.items():
        data = rng.poisson(model(REF_LIFETIMES, REF_INTENSITIES, w, a, s, REF_BACKGROUND))
        print("wrote", write_spectrum(f"reference_{energy:.2f}keV", data, energy, folder))


if __name__ == "__main__":
    # sample spectrum + header; the reference spectra only with --reference
    # (they have their own random numbers, so the sample can change without them)
    import sys
    os.makedirs(OUT, exist_ok=True)
    name = f"synthetic_{ENERGY:.2f}keV"
    spec = write_spectrum(name, np.random.default_rng(SEED).poisson(model()))
    print("wrote", spec)
    print("wrote", write_header(name + ".asc"))
    if "--reference" in sys.argv:
        write_reference_series(np.random.default_rng(SEED + 1))
