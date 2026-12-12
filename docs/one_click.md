# One click: find, scan and register

![Four steps: find the tissue on the slides, scan and stitch it, register each brain section to the atlas, measure by region and rebuild the brain in 3D](figures/oneclick.png){ .diagram }

**After finding** (under *Find the tissue*, in *Scan region*) says what one click does once the
tissue is found, and the button's name follows it:

- **show the areas for approval** (button *Find the tissue*): the proposed areas are drawn for a
  look; start the scan with *Start*.
- **scan them** (*Find the tissue and scan*): the areas are used as they are, without showing them
  for approval, and the scan starts at once. The overviews are still saved for a look later.
- **scan them and register to an atlas** (*Find, scan and register*): see
  [Brain atlas registration](atlas.md). *Sections mounted* below it says whether the sections lie
  on each slide in rows or in columns, the order they are numbered and placed in. This choice
  ticks **Then register the brain sections to an atlas** under *Acquisition*, which also registers
  scans started with *Start*.

With **scan them and register to an atlas**, one click finds the tissue, scans
it, places the sections in the atlas, snaps their outlines to the tissue and rebuilds the brain in
3D. Set the channels and their exposures first, as for any scan. No focus has to be set by hand: if
nothing has been focused yet, FathomScan runs Auto focus by itself before it looks for the tissue.
