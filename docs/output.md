# Output

Each run creates `scan_YYYYmmdd_HHMMSS/` in the output folder — with several areas, one subfolder
each (`area1`, `area2`, …):

| file | contents |
|---|---|
| `stitched_chWWW.tif` | the stitched slide for one channel: 16-bit, with its pixel size in the resolution tags, so it opens at the right scale |
| `acquisition.json` | the full configuration, the grid, the camera, every image's record, and a summary |
| `records.jsonl` | one line per image, written as it goes, so it survives a crash |
| `TileConfiguration_chWWW.txt` | field positions for Fiji's Grid/Collection stitching, one per channel: the calibrated stage positions |
| `registered_offsets.json` | how far each field was moved from its stage position to where its seams agree, in µm, and how closely the seams agree afterwards |
| `rNNN_cNNN_chWWW.tif` | the single fields, if *Save individual tile images* is ticked: 16-bit, with stage position and channel in the description |

The stitched images are FathomScan's own, written during the scan. Each seam's overlap is
registered while the scan runs, every field is placed where its seams agree (solved for all the
fields together, so errors cannot pile up along a row), and the fields are corrected for dark and
illumination and blended across the overlaps. Placed this way the seams of a whole slide agree more
closely than at the stage positions alone; *Align seams* turns it off. Each field's brightness is leveled per channel from the same
seams, and a lamp that brightens or dims between rows in one channel - one still settling on a
run's first slide, say - is found from the rows' seams against the other channels' and leveled
too; the status bar and the log say which channel changed, by how much and from which row.
At 1.69 µm per
pixel a channel takes about 0.7 MB per mm² of slide; *Full resolution* takes four times that.

## Opening a scan

*File → View the last scan* shows the stitched channels merged, with
the same level and processing controls as the scan view; *Save as…* writes what is on screen.

![The image viewer showing a stitched three-channel slide](shots/imagewindow.png){ .screenshot }

## Stitching elsewhere

The `TileConfiguration` files are for Fiji: Plugins → Stitching →
Grid/Collection stitching → *Positions from file* → *Defined by TileConfiguration*. They need the
single fields, so tick *Save individual tile images* for a scan you mean to stitch there.
