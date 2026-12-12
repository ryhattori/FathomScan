# One click: find, scan and register

![Four steps: find the tissue on the slides, scan and stitch it, register each brain section to the atlas, measure by region and rebuild the brain in 3D](figures/oneclick.png){ .diagram }

Two options run the steps in sequence on their own:

- **Then scan the areas found, without asking** (under *Find the tissue*): the proposed areas are
  used as they are, without showing them for approval, and the scan starts at once. The overviews
  are still saved for a look later.
- **Then register the brain sections to an atlas** (under the saving options): see
  [Brain atlas registration](atlas.md). *Sections mounted* under it says whether the sections lie on
  each slide in rows or in columns, the order they are numbered and placed in.

With both ticked, the button reads **Find, scan and register**. One click finds the tissue, scans
it, places the sections in the atlas, snaps their outlines to the tissue and rebuilds the brain in
3D. Set the channels and their exposures first, as for any scan. No focus has to be set by hand: if
nothing has been focused yet, FathomScan runs Auto focus by itself before it looks for the tissue.
