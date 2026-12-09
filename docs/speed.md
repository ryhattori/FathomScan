# Speed

A scan's time is its number of fields times what one field takes: the focus, the move to the next
field, and each channel's exposure with its readout. The stitched images are written while the scan
runs, so they are on disk when the last field is.

The biggest saving is in the area: scan the tissue, not the slide. An area drawn around the
sections takes fewer fields than the slide edge to edge, and so less time.
[Find the tissue](find_tissue.md) draws such areas for you.

What sets the time, roughly in order:

- **the exposures** you choose, times the number of channels;
- **focus**: a sweep costs *Steps* exposures at the *Focus exposure*; adaptive focus skips most of
  them once the neighbors agree;
- **readout**: shorter binned (see [Binning](binning.md));
- **stage moves**, which the camera's readout and the focus overlap wherever they can.

The summary's time estimate uses what the last completed scan with the same channels and image
mode actually took per field.
