# A scan, step by step

![Measured once: field of view, camera angle, illumination profile, dark reference. Then one click: load the slides, choose the channels, click once, and FathomScan finds the tissue, scans and stitches it and registers the sections. Or by hand: look, set the area, scan, register.](figures/workflow.png){ .diagram }

The calibrations in the top band describe the optics rather than the specimen, so they are
measured once per objective and kept — see [Calibration](calibration.md). On an instrument that
has them, a run is [one click](one_click.md), or the five steps below, each done and checked by hand.

## Step 1 — Connect

![The Stage connection section](shots/connect.png){ .screenshot style="width:380px" }

The stage and the camera connect by themselves when FathomScan starts. A failure is logged rather
than shown in a dialog, so the window still comes up with the instrument off; *Connect stage* and
*Connect camera* are there for when something was switched on late. The status chips show what
is connected.

After a power cut the stage axes lose their reference. With *Home axes if unreferenced* ticked,
connecting homes them, which **moves the stage**: make sure nothing is in its way.

## Step 2 — Look

Press **Start live**, then a wavelength on the strip. The preview runs at that channel's own
exposure and gain, and is binned as the scan's images will be (**Binning**, at the top of the
window), so what you see is what the scan will record. Watch the readout and the red pixels: the
brightest tissue should stay below saturation. Or let **Auto exposure**, at the top of the window,
set every ticked channel from the field in view.

Then press **Auto focus** on a field with tissue in it. It finds the coverslip, then the
specimen under it, and remembers the offset between the two (see [Focus](focus.md)).

**385 nm is invisible to the eye.** Confirm that it is on from the camera image or the log,
never by looking at the slide.

## Step 3 — Set the area

![The Scan region section: the two corners, the list of areas, and Find the tissue with its options](shots/region.png){ .screenshot style="width:430px" }

There are two ways, both in the *Scan region* section.

**Let FathomScan find the tissue** (objectives up to 5×). Press **Find the tissue**: the stage
looks over the slides in the holder, and the sections found are shown with one proposed area per
slide. **Use these areas** takes them. See [Find the tissue](find_tissue.md); with *Then scan the
areas found, without asking* ticked, the scan starts by itself ([One click](one_click.md)).

**Or mark two corners.** Drive to one corner of the specimen — joystick, arrow keys, or the
*Stage* section — and press **Mark corner A here**; drive to the opposite corner and press
**Mark corner B here**. This works with every objective.

- Corners are field **centers**, so the scan reaches half a field past each.
- For several separate specimens, press **Add this area** after marking each pair. Every area is
  scanned and stitched on its own, into its own subfolder of the run.
- **Minimum overlap** is the share of each frame neighbors have in common (5 % by default). Less
  is allowed, down to 0 % (fields that just meet), but it saves fields only where a whole row or
  column drops out: a 25 × 55 mm slide takes 184 fields at 5 % and 200 at 10 %. Thin overlaps
  leave the calibrated stage geometry to place the fields, so use 10 % for a scan you will run
  **Check geometry** on (after changing the objective, for instance), and whenever the stage has
  not been calibrated yet. Below 5 % each seam's blend band narrows with the overlap (50–70 µm
  at 2 % with the 4× objective).
  **Use center of frame** crops the fields to their middle, for optics whose edges are poor.

## Step 4 — Choose the channels

![The channel table: On, nm, LED, Filter, Power, Exp. (ms), Gain](shots/channels.png){ .screenshot style="width:507px" }

The table is read from the illuminator when the stage connects, so each row is named by the
wavelength its LED actually emits. For each channel:

| column | |
|---|---|
| **On** | whether the scan captures it |
| **nm** | the LED's wavelength |
| **LED** | the illuminator's channel number; it need not follow wavelength order |
| **Filter** | the turret position to use |
| **Power** | LED intensity, as a fraction of its maximum |
| **Exp. (ms)** | exposure, in milliseconds |
| **Gain** | camera gain in dB, for this channel only |

**Leave gain at 0 dB** unless a channel is so dim that a practical exposure cannot reach it: gain
amplifies the read noise along with the signal, and the grain it adds looks like poor focus.
There is no camera-wide gain; every exposure, live or scanned, uses its own channel's.

## Step 5 — Start the scan

![The scan summary above Start scan and Abort](shots/startscan.png){ .screenshot style="width:507px" }

The summary shows the grid, the overlap actually achieved, the area and the number of images.
Before a long run, check **Binning** at the top of the window: it sets the resolution of the
saved images and is the one choice that cannot be changed afterwards (see [Binning](binning.md)). Then press
**Start scan**.

While it runs, the mosaic fills in field by field and the clock in the status bar counts.
**Abort** finishes the current field and stops. The fields imaged so far stay on disk, and a
stitched file that was not finished keeps `.part` in its name.

With **Then register the brain sections to an atlas** ticked (under the saving options), the
atlas window opens when the scan ends and places the sections: see
[Brain atlas registration](atlas.md).

Each field is focused once and then imaged in every channel before the stage moves on.
