# Installing

## Hardware

FathomScan was developed and tested on the following hardware:

- **Zaber Nucleus** stage: X-ADR130B100B (XY), X-LDA025A (focus), X-FCR06C-S (filter turret),
  X-LCA4 (three-channel LED illuminator)
- **Teledyne FLIR** camera: any monochrome model Spinnaker drives that accepts a software trigger;
  developed on a Blackfly S BFS-U3-123S6M
- optionally a **Zaber HL04** laser autofocus, and a **Zaber X-JOY3** joystick, which drives the
  stage and the filter turret directly and is worth having

### What can differ

FathomScan reads most of what it needs from the devices, so other versions of these parts work:

| part | other versions | what to check |
|---|---|---|
| slide holder | any number of slides (4 or 8 slots, for example) | save each coverslip once as part of the slide holder; one *Slots* button per coverslip |
| XY stage | other Zaber Nucleus stage options, faster or slower motors | if fields are soft along the direction of travel, raise *Extra settle* (see [During a scan](focus.md#during-a-scan)) |
| camera | other monochrome Spinnaker cameras, USB 3 or GigE | check *Sensor pixel* against the camera's data sheet: it is filled in for known Blackfly S models and otherwise stays at 3.45 µm |
| LED illuminator, filter turret | other channels and filter counts | each LED's wavelength and the number of filters are read from the devices |
| objectives | other magnifications | calibrate each lens once (see [Changing objective](focus.md#changing-objective)) |
| laser autofocus | none | optional: focus then comes from the image alone |

### The computer

**The computer is not the expensive part.** FathomScan is developed and run on a low-cost mini PC:

| | developed and run on |
|---|---|
| CPU | Ryzen 5 5500U, 6 cores / 12 threads |
| RAM | 16 GB |
| Disk | 512 GB SSD |
| GPU | integrated, unused |
| OS | Windows 11 Pro, 64-bit |

Ports matter more than speed: **USB 3** for the camera, a USB port for the Zaber chain, and
**Ethernet** for the HL04, which appears on a link-local address of its own.

## Vendor software

Two pieces must be installed separately; neither can be redistributed with FathomScan.

| | why | where |
|---|---|---|
| **Spinnaker SDK** + PySpin wheel | the camera drivers and their Python binding; not on PyPI | [Teledyne FLIR](https://www.teledynevisionsolutions.com/products/spinnaker-sdk/) (free account needed to download) |
| **Zaber Launcher** | provides the serial message router the application connects through | [Zaber](https://www.zaber.com/zaber-launcher#download) |

The PySpin wheel must match both the Spinnaker SDK build and the Python version:
`spinnaker_python-4.3.0.190-cp310` for Python 3.10.

## The installer

The simplest way: install the two vendor pieces above
([Spinnaker SDK](https://www.teledynevisionsolutions.com/products/spinnaker-sdk/),
[Zaber Launcher](https://www.zaber.com/zaber-launcher#download)), unzip the PySpin wheel from the Spinnaker download (into
Downloads is fine), then download `FathomScan-Setup-<version>.exe` from the
[Releases](https://github.com/ryhattori/FathomScan/releases) page and run it. It needs no administrator rights and
no Python, conda or Git: it sets up its own Python in `%LOCALAPPDATA%\Programs\FathomScan` (it downloads about
1 GB, so keep the computer online), with DEPTH for the atlas registration, and adds FathomScan to the Start menu
and, if you like, the desktop.

One page asks for the PySpin wheel (it finds one in Downloads by itself) and installs it into FathomScan's Python.
Left empty, FathomScan starts without the camera. To add it later, install the Spinnaker SDK, press
**Install PySpin...** under Camera and choose the wheel (or its zip; one in Downloads is found by itself), then
**Restart FathomScan**. Running the installer again with the wheel works too. If the stage does not connect, its
message has a **Get Zaber Launcher...** button. The
**Updates** button installs newer versions of FathomScan and DEPTH; uninstall from Settings > Apps (scans, settings
and calibration stay).

The installer is not signed with a code-signing certificate, so Windows and your browser treat it with caution:

- **The browser may hold the download.** Chrome and Edge keep a program that few people have downloaded under a
  name like `Unconfirmed 123456.crdownload` until you confirm it. Open the downloads list (**Ctrl+J**) and choose
  **Keep**, then **Keep anyway**; the file then gets its own name.
- **Windows may warn about an unknown publisher** when you run it: **More info > Run anyway**.

## Python environment

For working on FathomScan's code, or without the installer.

You need [Miniconda](https://docs.conda.io/en/latest/miniconda.html) and, to clone the repository,
[Git for Windows](https://git-scm.com/download/win): Miniconda does not include Git (it can also
be added with `conda install -c conda-forge git`). In a terminal where `conda` works — the
*Anaconda Prompt* that Miniconda installs is one:

```bash
git clone https://github.com/ryhattori/FathomScan.git
cd FathomScan
conda create -n fathomscan --override-channels -c conda-forge python=3.10 pip
conda activate fathomscan
pip install -e .
```

**Without Git**, download the repository from its GitHub page instead (**Code → Download ZIP**),
unzip it, and run the last three commands from inside the unzipped folder (`FathomScan-main`).
Git only makes later updates easier: `git pull` in that folder fetches the newest version.

This gives Python 3.10 from conda-forge and every dependency (PySide6, NumPy 1.x, SciPy, tifffile,
zaber-motion, Pillow, numba) from pip. `--override-channels -c conda-forge` keeps conda away from
Anaconda's own channels, which a fresh Miniconda lists by default and which would first ask you to
accept their Terms of Service. (`conda env create -f environment.yml` builds the same environment,
but it can stop on that question.)

Then the vendor pieces:

1. install the **[Spinnaker SDK](https://www.teledynevisionsolutions.com/products/spinnaker-sdk/)**
   (the camera drivers; a free Teledyne account is needed to download);
2. from the same download, install the **PySpin wheel** for your SDK build and Python 3.10:
   `pip install spinnaker_python-<version>-cp310-cp310-win_amd64.whl`;
3. install **[Zaber Launcher](https://www.zaber.com/zaber-launcher#download)**.

[Brain atlas registration](atlas.md) is done by
[DEPTH](https://github.com/ryhattori/DEPTH), a program of its own that FathomScan opens. Install it
into the same environment: `pip install -e .[atlas]` from the repository folder. It is optional:
without it FathomScan scans, stitches and shows as usual, and says what to install when the atlas is
asked for.

NumPy stays below 2 on purpose: the PySpin wheel is built against the NumPy 1.x ABI, and NumPy 2
stops it importing.

## Starting FathomScan

Double-click **`run_fathomscan.bat`**, or from the environment:

```bash
python -m fathomscan
```

`run_fathomscan.bat` looks for a conda environment named `fathomscan` under
`miniconda3`, `anaconda3` or `miniforge3` in your user folder; edit the folders at its top if yours
lives elsewhere. A desktop shortcut to it
starts FathomScan like any other program.

**Close SpinView first.** Spinnaker gives one program at a time control of a camera. Zaber
Launcher can stay open: the stage connection goes through its message router rather than claiming
the port.

## Updating

The **Updates** button looks for a newer version on GitHub when FathomScan starts (at most once a day, in the
background) and reads **Update available** when there is one. Click it to see what is installed and what
is new, and press **Update and restart**: FathomScan closes, the update runs in a window of its own,
and FathomScan starts again. *Check again* looks at once.

How it updates follows how it was installed: a copy installed with pip from the repository's address is
upgraded by pip, with the extras it has now; a clone of the repository is updated with
`git pull --ff-only`. A clone with changes of its own is reported and left alone: update it with git.

The same button keeps DEPTH (the atlas part) up to date when it is installed. It does not update while a
scan is running or being stitched.

## Without the hardware

FathomScan starts without a camera or a stage. It says so once, in the log, and everything that
does not need them still works: opening, merging and exporting earlier scans, and every setting.
