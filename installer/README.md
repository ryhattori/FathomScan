# The Windows installer

`FathomScan-Setup-<version>-<commit>.exe` installs FathomScan, with DEPTH for the atlas registration, for one
Windows user, with no administrator rights, into `%LOCALAPPDATA%\Programs\FathomScan`, with a Start-menu shortcut, a
desktop shortcut (optional) and an uninstaller (Settings > Apps). DEPTH's installer is built the same way, by the
same files.

It is an *online* installer (about 100 MB, most of it DEPTH's networks): it holds FathomScan and DEPTH and
[uv](https://docs.astral.sh/uv/), and downloads Python 3.10 and the pinned packages (about 1 GB) while it installs.
So:

- the PC needs internet while installing; no Python, conda or git is needed;
- the vendor pieces are installed from the vendors, as for any install: the **[Spinnaker SDK](https://www.teledynevisionsolutions.com/products/spinnaker-sdk/)**
  (Teledyne FLIR) and **[Zaber Launcher](https://www.zaber.com/zaber-launcher#download)**. A page of the installer asks for the **PySpin wheel** from the Spinnaker download
  (`spinnaker_python-<version>-cp310-cp310-win_amd64.whl`; it finds one unzipped in Downloads by itself) and installs
  it into FathomScan's environment. Left empty, FathomScan starts without the camera; running the installer again
  with the wheel adds it;
- installing needs no access to GitHub;
- the Updates button of an installed copy takes the newest versions of FathomScan and DEPTH from GitHub's main
  branches (as archives, so no git is needed), once the repositories are public.

The environment (`env` in the install folder) is a whole standalone Python with the packages installed into it, not
a venv: a venv's `python.exe` on Windows is a stub that starts the real interpreter as a second process, so the
process ids recorded for worker processes would name the stub. The C++ runtime that PySide6 ships is copied beside
`python.exe`, so numba's parallel loops use OpenMP (thread-safe) as they do in a conda environment.

Uninstalling removes the install folder; scans, settings and calibration stay.

## Building it

Needs git, [uv](https://docs.astral.sh/uv/) (`winget install astral-sh.uv`), [Inno Setup 6](https://jrsoftware.org/isinfo.php)
(`winget install JRSoftware.InnoSetup`) and a DEPTH checkout beside this one. From checkouts with nothing
uncommitted, with Python 3.10 or newer:

```bat
python installer\build_installer.py
```

It writes `installer\dist\FathomScan-Setup-<version>-<commit>.exe` and prints its SHA-256 (`--depth <folder>` names
another DEPTH checkout).

| File | What it is |
|---|---|
| `build_installer.py` | exports the committed code, stamps it with its commit, builds the wheels, pins the packages, runs Inno Setup |
| `constraints.txt` | the package versions the programs are tested with; the build holds the pins to them |
| `fathomscan.iss` | the Inno Setup script: files, the PySpin page, shortcuts, uninstall, running `install_env.ps1` |
| `install_env.ps1` | runs on the user's PC: Python, the environment, the packages, PySpin, a check; log in `setup\install.log` |
| `install_window.ps1` | the window shown while `install_env.ps1` runs (the update window's look): steps, how much has been downloaded, the output on request, Stop |
| `make_wizard_images.py` | draws `wizard/*.bmp`, the mark beside and above the setup wizard's pages (dark, as the windows) |

`build_installer.py`, `constraints.txt`, `install_env.ps1`, `install_window.ps1` and `make_wizard_images.py` are the same in both repositories.

A silent install (for several PCs): `FathomScan-Setup-....exe /VERYSILENT /SUPPRESSMSGBOXES /PYSPIN="<wheel>"`; the
exit code is 1 when the environment could not be built.

The installer is not code-signed, so Windows SmartScreen shows "unknown publisher" (More info > Run anyway).
