# Calibration

![Field of view from a feature crossing the frame; camera angle from doubled features at seams; illumination from the same tissue at two positions, and the dark frame](figures/calibration.png){ .diagram }

Four things describe the optics rather than the specimen. Each is measured once, stored **per
objective**, and used by every later scan with that objective. A value that has not been measured
is stored as absent rather than guessed, and changing the objective swaps the whole set. The
panel says which objective it is showing and what is still to be measured.

## Field of view — how big one image is

![The Field of view section](shots/fov.png){ .screenshot style="width:430px" }

*Calibration → Field of view.* Choosing an objective in the bar at the top sets the field of view
by itself: the one last used with that objective, or else the nominal value from the camera's
pixels. *Compute from objective* gives the nominal value from the sensor's pixel size and the
objective's magnification. Measuring is better: pick one recognisable feature,
put it in the **top-left** of the image and press step 1; move the stage until the **same
feature** reaches the **bottom-right** and press step 2. The distance the stage traveled is the
size of one frame.

Measure rather than calculate: an objective is rarely exactly its nominal power, and a wrong
field of view eats the overlap margin at every seam. The log prints the implied micrometers per
pixel as a sanity check.

## Camera angle

![The Square camera button](shots/square.png){ .screenshot style="width:380px" }

*Camera → Square camera.* The camera is never perfectly square to the stage, and the error is not
cosmetic: it displaces each field from its neighbor by the step times the angle. Half a degree
over a 1.7 mm step is about 15 µm — features doubled at every seam, in an image that otherwise
looks fine.

*Square camera* images a small patch where the stage is and reports how far the camera sits off
square. Keep its window open while you turn the camera in its mount: it says whether each turn
helped, which is how you find the direction. Afterwards, **Check geometry** (in the image controls)
measures what is left from a real scan's seams.

If seams start doubling on an instrument that was fine yesterday, check the camera mount before
touching the calibration. A rigid rotation makes the X seams and the Y seams agree to a few
thousandths of a degree; when they disagree, something is loose.

## Illumination reference — an even field

![The Illumination reference section](shots/flatref.png){ .screenshot style="width:450px" }

*Calibration → Illumination reference.* The lamps never light the field evenly, and the fall-off
differs by wavelength, so each channel gets its own profile. Left uncorrected, it shows as a
brightness step at every seam — a band you can see even when the fields line up perfectly.

The panel gives the order:

1. **Take dark reference** (below).
2. With a uniform fluorescent slide — the best reference: put an even, bright part of it under the
   objective, focus on it and press **Measure on a uniform slide**. The focus moves away from the
   slide (about 740 µm at 4×, 300 µm at 10×, 130 µm at 20×) so its grain blurs out while its light
   does not, and for each channel the stage visits a 5 × 5 grid around that spot and four
   half-frame pairs along X and Y. The grid gives the profile's shape; the pairs, which see the
   same patch of slide at two places in the frame, give its tilt, which a slide that is brighter
   at one end would otherwise pass off as the lamp's. Each channel's exposure is set on the slide
   itself; a channel the slide barely lights is left alone and the summary says so. Stage, focus
   and laser return to where they were.
3. Without one: focus on tissue with plenty of structure and press **Measure illumination (move
   specimen)**. It images the same field at 16 positions for each channel and works out the lamp
   from how the same tissue's brightness changes with its place in the frame.

**Store from this scan** keeps the profile a scan of a uniform slide estimated from its own tiles;
it cannot tell a sloped slide from a tilted lamp, so prefer step 2.

Every later scan divides by the stored profile. A profile from the walk (step 3) is fine-tuned by
each completed scan from its own frames; one measured on a uniform slide is left as measured,
because a scan sees the lamp only through its specimen. A channel whose stain leaves much of each frame as bare
glass is never fine-tuned, and the log says so. The panel shows where each stored profile came from
and when. **Forget** removes the profile. Redo after changing the objective, moving an LED, or
changing camera settings.

## Dark reference

*Take dark reference*, in the same panel. With every lamp off, it records what the camera reads
by itself: its black level and any dark current. That pedestal is subtracted before the
illumination profile divides, because dividing it too would multiply it exactly where the field
is dimmest. The stitched images subtract it pixel by pixel, so the sensor's hot pixels come off
too. Nothing moves and nothing is switched on, so it takes seconds and needs no slide. One
reference is kept for each gain the channels use.
