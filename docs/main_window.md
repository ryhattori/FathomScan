# The window

![The window with six numbered parts: control sections, illumination strip, image, readout, log and image controls, status chips](shots/window_annotated.png){ .screenshot }

1. **Control sections.** Everything you set, as opposed to watch, in sections that fold. They
   start folded; the ones you open are remembered between sessions, and the panel widens to fit
   what is open. *View → Expand all / Collapse all* does the lot.
2. **The illumination strip**, directly above the image, where you need it while framing.
3. **The image**: the live camera, or during a scan the mosaic of everything imaged so far.
   Scroll to zoom, drag to pan, double-click to fit. The scale bar follows the zoom.
4. **The readout**: minimum, maximum, mean and the percentage of saturated pixels in the live
   frame, with a warning as soon as clipping starts. Saturated pixels are also drawn red in the
   image. Set exposure by these, not by how the image looks: the picture is stretched to fill the
   screen's range, so it looks well exposed even when much of it is clipped.
5. **Log and Image controls.** The log says what the instrument is doing and why. The image
   controls appear with the first scan: see [below](#the-image-controls).
6. **Status chips**: stage, camera and autofocus at a glance. During a scan a clock joins them —
   time elapsed and roughly how long is left, then how long the scan took while the stitch
   finishes.

## The objective bar

Under the menu, **Objective** says which objective is on the microscope. After swapping the lens,
choose the new one there (*Other...* for a magnification not listed). It brings the objective's
whole set with it: its magnification (also sent to the HL04), its field of view, its geometry,
rotation, frame tilt and illumination references, its focus history and closest focus, its reach
limits, and the channels' exposures, intensities and gains as you last used them with it. The
line beside it says what that objective still needs — *needs: closest focus, Measure
illumination*, say — or *ready*, with its closest focus and reach limits. See
[Changing objective](focus.md#changing-objective).

Beside it, **Binning** chooses *Full resolution* (no binning) or *2x2 binning*. The scan's images
and the live view are binned the same way; see [Binning](binning.md).

**Auto exposure** sets each ticked channel's exposure from the field in view. It aims to put the
brightest structures at about half the camera's range, which leaves room for brighter fields
elsewhere on the slide, and it ignores the brightest 0.1 % of the picture (dust, a hot pixel). Each
lamp is lit in turn and measured as the scan will take it: at the binning beside it, and at that
channel's power and gain. A clipped frame is shortened and a dark one lengthened, then the exposure
is read off a straight line through two frames: two to four frames per channel. Nothing moves, so
put a typical or bright part of the specimen in view, in focus, first. The window then lists each
channel's old and new exposure, with a note on any channel that is dim even at 2 s (raise its power),
too bright at the shortest, or has little but background in view.

## The illumination strip

![The strip: 385, 473 and 568 nm, each with its intensity and exposure, the filter selector, Auto focus, Home XY, Start live and Capture](shots/illumination.png){ .screenshot }

- **One button per wavelength**, each with its own **intensity** (a fraction of that LED's
  maximum) and **exposure**. Press `473 nm` and it stays on until you press it again. Only one
  lamp is on at a time: two LEDs through one multiband filter would mix wavelengths in one
  exposure.
- Changing intensity while a lamp is on takes effect at once. The values are the channel table's
  own, so what you settle on here is what the scan uses.
- **Filter** selects the turret position.
- **Auto focus** finds the specimen under the coverslip in one press (see [Focus](focus.md)).
- **Home XY** drives X and Y to their home sensors (it asks first).
- **Start live** starts and stops the camera preview.
- **Capture** saves the frame on screen at full resolution and 16 bits, into a `captures` folder
  beside the scan output, named for the time and the lamp that was on.

When the window is too narrow for one row, the strip wraps: the filter and the four actions drop
to a second row, whole, rather than running off the edge.

## The control sections

| Section | What it holds |
|---|---|
| **Stage connection** | serial port, HL04 address (with *Find*), *Use HL04 autofocus*, *Home axes if unreferenced*, *Connect stage* |
| **Calibration** | *Field of view* and *Illumination reference*, the measurements that belong to an objective (see [Calibration](calibration.md)) |
| **Camera** | device, pixel format, orientation, *Connect camera*, *Start live*, *Square camera* |
| **Stage** | live X / Y / Z position, jog steps, the jog pad with *STOP*, a typed *Go to position*, *Set reference here* |
| **Scan region** | *Find the tissue* and its options, *Mark corner A here*, *Mark corner B here*, extra areas, the overlap |
| **Acquisition** | the channel table, the output folder, what to save, focus settings, the scan summary, *Start scan* and *Abort* |

  ![Stage connection section](shots/connect.png){ .screenshot style="width:32%" }
  ![Camera section](shots/camera.png){ .screenshot style="width:32%" }
  ![Stage section](shots/stage.png){ .screenshot style="width:32%" }

## The image controls

![Image controls: Live / Mosaic, Flip X, Flip Y, Align seams, Rotate, Stitch on, Flat-field, Blend, Check geometry, Auto all; a level slider per channel; Denoise, Deblur, No background, Gamma](shots/mosaic_controls.png){ .screenshot }

These change what is **shown**, never what is saved — except where noted.

- **Live / Mosaic** switches the image between the camera and the scan.
- **One row per channel**: a tick to show or hide it, a two-handled slider for its black and white
  points, and *Auto* to set them from the fields acquired so far. *Auto all* does every channel.
- **Denoise, Deblur, No background, Gamma**: display processing, shared with the image viewer.
- **Bleed-through…** takes a fixed fraction of one channel off another - for a fluorophore that also
  shows in another channel, such as tdTomato in a green channel through a multiband filter
  ([Bleed-through](bleed_through.md)). Here it corrects the picture (and the zoomed view); once the scan
  has finished it is kept beside its images, so the image window and the atlas window show the same,
  and the stitched files are left as scanned. *Measure* finds the fraction from the scan's preview;
  *Apply after every scan* applies the rule at the end of each scan from then on (the label beside the
  button says so).
- **Flip X / Flip Y, Rotate, Align seams, Stitch on, Flat-field, Blend** describe how fields are
  placed and joined. They are set up once for an instrument and are used for the stitched files
  too, so leave them alone unless a calibration says otherwise.
- **Check geometry** measures the stage-to-image mapping from a finished scan: which flips belong
  ticked, whether the field of view is right, and whether the camera is square. It also measures
  the pixel size and camera angle from every seam of the scan, and
  offers that as the calibration when it differs by more than its own uncertainty — at a 3 mm
  step, 0.035 % and 0.025° are 1.5 µm at every seam.

## Keyboard and menus

- **Arrow keys** jog X and Y; **PgUp / PgDn** (and **Z ▲ / Z ▼**) raise and lower the objective - up is away from the slide. The step sizes are in the *Stage* section.
- **File → View the last scan** opens what the last scan produced in a viewer of its own; **View
  images…** (Ctrl+I) opens any saved images there. Its *Bleed-through…* corrects a channel there as
  everywhere else ([Bleed-through](bleed_through.md)): what it shows and saves is corrected, and the rule
  is kept beside the images when they are all in one folder;
  **Save settings…** (Ctrl+S) and **Load settings…** (Ctrl+O) write and read the whole
  configuration as JSON.
- **DEPTH → Register the last scan (automatic)** places every slide of the last scan in the atlas and
  rebuilds the brain in 3D, in one click; **Register scans or images…** opens the slides you choose
  in the atlas window ([Brain atlas registration](atlas.md)).
- **View → Expand all / Collapse all** folds the control sections.
- **Help → User manual** (F1), or the **Manual** button at the right-hand end of the menu bar,
  opens this manual in your web browser: the copy that came with the running FathomScan, so it
  matches the version in use and needs no network, search included.
- **Help → Check for updates…**, or the **Updates** button beside *Manual*, shows what is installed
  and what is new, and installs it ([Updating](installation.md#updating)). The button reads
  **Update available** when a newer FathomScan or DEPTH is on GitHub.
