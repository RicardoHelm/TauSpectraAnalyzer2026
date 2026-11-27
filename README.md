# Tau Spectra Analyzer

Analysis software for positron lifetime spectra: a GUI (PyQt5/matplotlib) on top of the
existing Python fitting library, built as a standalone Windows exe – same setup as the
Spectra Viewer (Tau_Spectra_Viewer2026).

## Layout

- `src/` – library and GUI source
- `dev/` – development helpers, sample data and tests (start from source without building the exe)
- `build_exe.ps1` – builds `dist\TauSpectraAnalyzer\` with PyInstaller (to be added with the GUI)

Build output (`dist`, `.build`, `.buildenv`) is not in the repository.

## Working on two computers

- Before you start: `git pull`
- When you are done: `git add -A`, `git commit -m "…"`, `git push`
