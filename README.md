<p align="center">
  <img src="docs/banner.png" width="820"
       alt="FathomScan - tile-scan acquisition and stitching for whole-slide fluorescence microscopy">
</p>

<p align="center">
  <b>Whole-slide fluorescence scanning for the
  <a href="https://www.zaber.com/products/microscopes">Zaber Nucleus microscope</a>.</b><br>
  FathomScan turns a motorized microscope into an adaptive whole-slide scanner that needs no setting up for
  each slide. Load the slides, choose the wavelengths and click once: it finds the tissue, brings
  every field into focus by predicting it, and stitches the slide while it scans. Brain sections
  are then registered to a 3D atlas and measured by region, from the same click and within minutes.
</p>

<p align="center">
  <img src="docs/examples/slide.jpg" width="100%"
       alt="A whole slide of twelve coronal mouse brain sections, three fluorescence channels merged">
  <br>
  <sub>A whole slide, edge to edge: twelve mouse brain sections, 168 fields × 3 channels
  (385 / 473 / 568 nm) through a 4x objective, stitched into one 50 × 25 mm image at 1.69 µm per
  pixel.
  <a href="docs/examples.md">More examples</a></sub>
</p>

## Why FathomScan

Scanning a slide is slow or blurred for one reason: focus. A scanner either refocuses at every field,
which is slow, or trusts a focus map or a reflection from the glass, which misses tissue that is not
flat. And the image is not ready when the scan ends, because stitching and flat-field correction come
afterwards.

- **Adaptive focus: a prediction whose error is measured.** A field's focus is predicted from the fields
  around it. FathomScan checks the prediction on the image itself, sweeps only as far as its recent
  errors call for, and once predictions keep holding it images fields without sweeping at all, while
  spot checks go on and one miss brings the checking back. The effort follows the specimen: little
  where the tissue is smooth, more where it is not.
- **It focuses on the tissue, not on the glass.** Focus is judged from the picture of the specimen.
  There is no focus map to build before the scan, no starting focus to set by hand, and the laser
  autofocus is only a fallback.
- **The image is finished when the scan is.** Every seam is registered as soon as both of its fields
  exist, and the stitched, illumination-corrected slide is written during the scan. There is no
  stitching step afterwards.
- **Checked against ground truth.** Focus was scored against z-stacks of the same fields and stitching
  against an extra frame taken on every seam, references that do not depend on FathomScan. In those
  tests it focused more accurately than focus maps and than sweeping every field, and placed
  neighboring fields more accurately than offline stitching tools given the same tiles ([preprint](https://www.biorxiv.org/content/10.64898/2026.12.12.773439v1);
  see [Citation](#citation)).
- **One click from slides to a measured 3D brain.** It finds the tissue on the slides, scans it, and
  hands the stitched slides to [DEPTH](https://github.com/ryhattori/DEPTH), which registers every
  section to the atlas, including torn sections and sections in pieces. No area is drawn and nothing
  is aligned by hand.
- **Commercially available hardware.** An off-the-shelf motorized microscope and a small PC without a
  graphics card. FathomScan and DEPTH are open source.

## What it does

<img src="docs/figures/oneclick.png" width="100%"
     alt="Four steps: find the tissue on the slides, scan and stitch it, register each brain section to the atlas, measure by region and rebuild the brain in 3D.">

<img src="docs/figures/overview.png" width="100%"
     alt="The microscope (camera, LEDs, filters, laser autofocus, objective, XY stage), FathomScan's four jobs, and the files it writes">

- **One program drives the whole instrument** — stage, focus, lamps, filter turret and camera — so
  every image is saved already tagged with where it was taken and in which channel.
- **It finds the tissue.** With a low-magnification objective, a quick look over the slides finds
  the sections and proposes the smallest areas that hold them, so no section is cut off and no
  empty glass is scanned. You can also mark an area by two of its corners.
- **Focus follows the specimen, not the coverslip.** An image sweep finds the specimen at the first
  field (or the slide's middle), with the laser autofocus only as a fallback; after that each
  field's focus is predicted from its neighbors and confirmed on the image itself.
  There is no focus-map pass and nothing to set up beforehand.
- **A finished slide is a finished image.** Fields are registered and stitched while the scan runs,
  so there is no stitching step to wait for afterwards.
- **Calibrated, not assumed.** The field of view, the camera's angle and the lamps' uneven
  illumination are measured once per objective and applied to every scan.
- **From slides to brain regions.** Mouse brain sections are found on the stitched slides, placed
  in a 3D atlas by [DEPTH](https://github.com/ryhattori/DEPTH) (Damage-robust Estimation of Placement in Three-dimensional Histology), and measured region by region:
  areas, intensities and cells. The sections are rebuilt as one brain in 3D.
- **One click for all of it.** Tick two options and one button finds the tissue, scans it and
  registers the sections. Each step can also be run on its own and checked before the next.

## How a scan works

<img src="docs/figures/scan.png" width="100%"
     alt="Left: an area as a grid of overlapping fields, visited row by row in a snake. Right: every field is moved to, focused, imaged in each wavelength, and registered on its seams and stitched.">

## Using it

<img src="docs/figures/workflow.png" width="100%"
     alt="Measured once: field of view, camera angle, illumination profile, dark reference. Then one click: load the slides, choose the channels, click once, and FathomScan finds the tissue, scans and stitches it and registers the sections. Or by hand: look, set the area, scan, register.">

<img src="docs/shots/window.png" width="100%"
     alt="The FathomScan window during a scan: control sections on the left, the lamps above the image, the slide's mosaic filling in, and the image controls below it.">

The area to scan is set in one of two ways:

- **Find the tissue** (objectives up to 5×): FathomScan looks over the slides in the holder and
  proposes one area per slide. You check the proposal, or let the scan start without asking.
- **Two corners**: drive to one corner of the specimen and mark it, then the opposite one.

The [manual](docs/MANUAL.md) goes through every step with screenshots.

<img src="docs/shots/atlas.png" width="100%"
     alt="The atlas window: the slides and sections on the left, a section with the atlas's region outlines over it in the middle, and the three steps of the work on the right.">

<img src="docs/shots/atlas3d.png" width="100%"
     alt="The 3D explorer: a section with the atlas's outlines, slices through the rebuilt brain, and the brain in 3D.">

## Install

The simplest way is the installer: `FathomScan-Setup-<version>.exe` from
[Releases](https://github.com/ryhattori/FathomScan/releases), which sets up its own Python, FathomScan and DEPTH
(no administrator rights, nothing else needed first, except the vendor pieces below). See
[Installing](docs/installation.md#the-installer).

From the source, on Windows, with [Miniconda](https://docs.conda.io/en/latest/miniconda.html) and
[Git for Windows](https://git-scm.com/download/win) (Miniconda does not include Git):

```bash
git clone https://github.com/ryhattori/FathomScan.git
cd FathomScan
conda create -n fathomscan --override-channels -c conda-forge python=3.10 pip
conda activate fathomscan
pip install -e .
```

No Git? Download the repository instead (**Code → Download ZIP** on this page), unzip it, and run
the last three commands from inside the unzipped folder.

Then add the two vendor pieces, which cannot be redistributed with FathomScan:

1. the **[Spinnaker SDK](https://www.teledynevisionsolutions.com/products/spinnaker-sdk/)** from Teledyne
   FLIR (a free account is needed to download) and, from the same download, the **PySpin wheel** for
   Python 3.10 (`pip install spinnaker_python-<version>-cp310-cp310-win_amd64.whl`);
2. **[Zaber Launcher](https://www.zaber.com/zaber-launcher#download)**, whose message router the stage connects through.

For the brain atlas registration, add DEPTH to the same environment (optional; FathomScan scans
and stitches without it):

```bash
pip install -e .[atlas]
```

Start it with **`run_fathomscan.bat`**, or:

```bash
python -m fathomscan
```

Close SpinView first: only one program at a time can hold the camera. Details, including the
hardware it was built on, are in [Installing](docs/installation.md).

## Requirements

| | |
|---|---|
| Stage | Zaber Nucleus: X-ADR130B100B (XY), X-LDA025A (focus), X-FCR06C-S (filter turret), X-LCA4 (LEDs) |
| Camera | a Teledyne FLIR monochrome camera with software trigger; developed on a Blackfly S BFS-U3-123S6M |
| Optional | Zaber HL04 laser autofocus, Zaber X-JOY3 joystick |
| Computer | Windows 11 with USB 3 and Ethernet. A low-cost mini PC is plenty |
| Software | Python 3.10, Spinnaker SDK with PySpin, Zaber Launcher |

No camera attached? FathomScan still starts, and can open, re-stitch and export earlier scans.

## Documentation

**[The FathomScan manual](https://ryhattori.github.io/FathomScan/)** (online; the same pages are in
[docs](docs/MANUAL.md)) covers everything past the quick start:

- [the window](docs/main_window.md), part by part
- [a scan, step by step](docs/scan.md)
- [find the tissue](docs/find_tissue.md): the survey that proposes the areas to scan, and
  [one click](docs/one_click.md) from slides to atlas
- [calibration](docs/calibration.md): field of view, camera angle, illumination and dark references
- [focus](docs/focus.md): the laser, the image sweep, and when each is used
- [binning](docs/binning.md) and [speed](docs/speed.md)
- [what a scan leaves on disk](docs/output.md) and [example images](docs/examples.md)
- [brain atlas registration](docs/atlas.md): sections placed in the atlas and measured by region,
  [bleed-through correction](docs/bleed_through.md), and [the brain in 3D](docs/brain_3d.md)
- [troubleshooting](docs/troubleshooting.md)
- [for developers](docs/developers.md): code layout, tests, and how these pictures are made

The same manual opens inside FathomScan: **Help → User manual** (F1), or the **Manual** button at
the right of the menu bar. The **Updates** button beside it installs newer versions.

## License

FathomScan is free software under the **GNU General Public License, version 3
or later** — see [LICENSE](LICENSE). You may use, study, modify and
redistribute it; if you distribute a modified version, that version must also
be free software under the same terms.

The vendor SDKs it talks to (Teledyne FLIR Spinnaker, Zaber Launcher) are
covered by their own licences and are not distributed here.

The brain atlases and DEPTH's network weights are not part of FathomScan and
are not under the GPL. An atlas is downloaded from the BrainGlobe atlas
repository the first time it is chosen; the weights come with DEPTH. Each is
under its source's own terms:

- **The Allen Mouse Brain Common Coordinate Framework (CCFv3)**, the space every
  atlas here uses (the Kim atlas's reference brain is Allen's). Under the
  Allen Institute's [Terms of Use](https://alleninstitute.org/terms-of-use/) it is
  free for research and other non-commercial use; commercial use needs the
  Allen Institute's permission.
- **The Kim lab's unified atlas** (Chon et al., 2019); its second version is
  CC BY 4.0.
- **DEPTH's network weights**, under the DINOv3 License, a copy of which comes
  with DEPTH. They are trained in part on Allen Institute data.

FathomScan builds its atlases with the olfactory bulb's front on your PC from
two downloaded atlases; it does not distribute them. If you publish work that
uses the atlas registration, cite the atlas you used: Chon et al., *Nat.
Commun.* 10, 5067 (2019), and for the CCFv3 and the bulb's front Wang et al.,
*Cell* 181, 936–953 (2020), as the
[Allen Institute's citation policy](https://alleninstitute.org/citation-policy/) asks.

## Citation

If you use FathomScan in your research, please cite the following paper:

Zamudio F\*, Lekah E\*, Sohn K\*, Amrein Almira A\*, Hattori R. From slides to atlas in minutes: adaptive slide scanning and damage-robust 3D brain registration. *bioRxiv* (2026).
[doi:10.64898/2026.12.12.773439](https://www.biorxiv.org/content/10.64898/2026.12.12.773439v1)

\* These authors contributed equally.
