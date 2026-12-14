# The brain in 3D

*Explore in 3D…* rebuilds the brain from every placed section of the series in the atlas's space, on
a grid of 10-, 20- (the default), 25- or 50-µm cubes, and shows it in the window's *Brain in 3D* tab, with a
progress window until it is ready. A series opened again with every section placed opens on that tab by itself.
The shrunk sections and the bent sections' grids are kept in each slide's `atlas_cache`, so reopening a series
does not read its stitched images again.

![The 3D explorer: an original coronal section with the atlas's outlines over a labeled injection, sagittal and horizontal slices through the rebuilt brain, and the brain in 3D with the injected areas picked out in color](shots/atlas3d.png){ .screenshot }

## How it is rebuilt

Each voxel is filled from the section nearest to it - measured along that
section's own tilted plane - with what the section shows where the voxel falls on it (where there is
tissue). *Nearest section* lets each section fill the space halfway to its neighbors: nothing is
made up, and along the series the resolution is the spacing between sections. *Blended between
sections* mixes the two sections either side by distance: smoother, but the space between them is
invented. Either way a section reaches no further than half a spacing past the ends of the series,
and a gap of more than two spacings (lost sections) is left partly empty. A whole brain at 20 µm
takes about 300 MB a channel; at 10 µm, four times that.

## Exploring

Coronal, sagittal and horizontal views meet at the crosshair: click in any of them to
move it, and the other two follow. The view in the plane the series was cut in shows the original
sections themselves - full resolution as you zoom in, with the atlas as registered - and its slider
steps from section to section; the other two are slices through the rebuilt brain, and their sliders
(or Page Up / Page Down, or Shift and the wheel) move them along. The letters at each view's edges
are its sides: D and V, A and P, and R and L for the animal's right and left (the views keep the
atlas's orientation: the animal's left on the right). Hovering names the region, reads each channel
and says which section filled that point; a right-click picks the region out, in every view and in
3D, or *Region* finds one by name or acronym and moves the crosshair into it. Ctrl+right-click (or
*Pick several*, ticked) adds a region to those picked out instead - the layers of an area, or CA1, CA3
and the dentate gyrus - and they are shown together as one area; the list under it names them (double-click
one to go to it, *Take out* drops those selected there, *Let go* drops them all). *Views* shows, instead of a slice
through the crosshair, every slice along each view's axis at once - their mean (over the tissue) or their brightest
- so an injection's extent shows in all three directions, the brain and the regions picked out outlined through it.
Below it, a range for each axis (AP, DV, ML; the atlas's millimeters, the whole brain to start with) limits the
projections to that box - one hemisphere, or the slices around an injection - and the views' titles say so;
*Whole brain* sets them back.
*Names* writes the
regions' acronyms over every view.

## Regions colored by a measure

![The 3D tab colored by a measure: labeled % in 568, dark to bright, in the coronal, sagittal and horizontal views, with the measure's list, its color scale, Measure again and Plots and summary under Atlas](shots/brain3d_measure.png){ .screenshot }

*Draw* > *By a measure* colors every region by what was measured in it over the whole series, as set
under *Measurement options*: cells or positive cells per mm², the share positive, labeled %, a mean
intensity, an area or a volume. The list under *Draw* chooses the measure. The colors run from dark
to bright (viridis), from the 2nd to the 98th percentile of the regions' values, and the scale under the
list gives the two ends. A region not measured is gray. Hovering gives the region's value. The regions
are as measured: at a coarser level of the atlas, a region's subregions take its color. *Measure
again* measures anew after the options or a placement change. The numbers are those of
[Plots and summary](atlas.md#plots-and-summary), with both hemispheres together.

*Plots and summary…* under *Atlas* opens the same plots and summary table as the button in step
3, in a Plots tab beside this one. Numbers already measured here are used as they are; otherwise the
sections are measured first.

## 3D

The fourth view draws the rebuilt brain on the graphics card: each voxel as opaque as it is
bright above the *Threshold*, the brain's outline faintly, the regions picked out each in a color, and
frames where the three slices are. Drag to turn it and scroll to zoom; *Reset the view* goes back.
Where 3D cannot be drawn (a remote session without a graphics card, say), the view says so and
*Open in napari* does it instead.

## Saving it

Each view's *Save…* (in its title row) saves it as it is shown - its zoom and position,
colors, outlines, names, the regions picked out and the crosshair; the 3D view as turned - as a PNG or TIFF,
drawn again at *Image size* (by default four times what the screen shows, its lines, names and scale
bar with it; the 3D view drawn again by the graphics card at that size).
*Save the views…* saves all four at once, and each slice view's channels as 32-bit TIFFs of the values it
shows (the slice, or the mean or brightest along its axis), with `views.json` saying what each is.
*Save the volume…* writes a 16-bit TIFF stack per channel - ImageJ's format, slices
from front to back, with the voxel size in micrometers, so Fiji opens it to scale - the atlas's labels
on the same grid, `volume.json` (where the grid sits in the atlas, what it was rebuilt from) and
`open_in_napari.py`. *Open in napari* saves them to a scratch folder and opens them in napari, run in
a Python of its own: a `napari-venv` in your home folder is found by itself (or choose its
`python.exe` with *napari's Python…*). To make one, in a terminal:

```bash
python -m venv %USERPROFILE%\napari-venv
%USERPROFILE%\napari-venv\Scripts\pip install "napari[all]" tifffile
```
