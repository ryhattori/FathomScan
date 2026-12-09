# How FathomScan works

![Four steps: find the tissue on the slides, scan and stitch it, register each brain section to the atlas, measure by region and rebuild the brain in 3D](figures/oneclick.png){ .diagram }

A run has up to four parts, and one button can run them one after the other
([One click](one_click.md)):

1. **Find the tissue.** With a low-magnification objective, a quick look over the slides finds the
   sections and proposes the areas to scan ([Find the tissue](find_tissue.md)). Or you mark an area
   yourself, by two of its corners.
2. **Scan and stitch.** Every field of every area is focused, imaged in each channel, and joined
   into one image per wavelength while the scan runs ([A scan, step by step](scan.md)).
3. **Register to the atlas.** Mouse brain sections are found on the stitched slides and each is
   placed in a 3D atlas ([Brain atlas registration](atlas.md)). This part is optional, and is done
   by DEPTH (Damage-robust Estimation of Placement in Three-dimensional Histology), a program of its own that FathomScan opens.
4. **Measure and rebuild.** Areas, intensities and cells are measured for every atlas region, and
   the sections are rebuilt as one brain ([The brain in 3D](brain_3d.md)).

## The instrument and the files

![The microscope FathomScan drives, the four things it does, and the files it writes](figures/overview.png){ .diagram }

A camera sees only a few millimeters of slide at a time, so a whole slide is imaged as a grid of
**fields** — one camera image each — and joined afterwards. FathomScan runs the whole of that
from one window: it drives the stage, focus, lamps, filter turret and camera, and joins the
fields into one image per wavelength while the scan is still running.

## What happens during a scan

![An area as a grid of overlapping fields, visited in a snake; each field is moved to, focused, imaged, and registered on its seams and stitched](figures/scan.png){ .diagram }

- **An area is a rectangle of slide.** Find the tissue proposes one for each slide, drawn around
  its sections; or you mark two opposite corners, A and B. Marked corners are field *centers*, so
  the scanned rectangle reaches half a field beyond each of them.
- **Neighboring fields overlap** (5 % by default). The overlap is what lets each field be
  registered against its neighbors and blended into them without a visible seam.
- **The stage snakes** along the rows, so it never travels back across the slide empty.
- **Every field gets the same four steps**: move, focus, image each channel, stitch.

A few words used throughout:

| | |
|---|---|
| **field** | one camera image's worth of slide: a few millimeters across through a 4x objective |
| **channel** | one wavelength: an LED, a filter position, an exposure and a gain |
| **area** | a rectangle of slide to scan, proposed by Find the tissue or marked by two corners; several can be queued in one run |
| **slide holder** | the saved places of the coverslips, where Find the tissue looks |
| **section** | one slice of tissue on a slide; the atlas registration places each one |
| **mosaic** | the on-screen picture of the scan as it fills in; the files on disk are full resolution |
