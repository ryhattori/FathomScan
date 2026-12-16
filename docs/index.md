---
hide:
  - toc
---

# FathomScan

![FathomScan - tile-scan acquisition and stitching for whole-slide fluorescence microscopy](banner.png){ .banner }

<div class="docs-hero" markdown>
FathomScan scans whole slides on a Zaber Nucleus fluorescence microscope. Load the slides and choose
the wavelengths: it finds the tissue, focuses every field, images it in every channel, and stitches
the slide while it scans. Brain sections can then be registered to a 3D atlas and measured by
region. One program drives the stage, focus, lamps, filter turret and camera, and one click can run
all of it.
</div>

<div class="docs-steps">
<a class="docs-step" href="installation.html"><span class="n">1</span><span class="t">Install</span><span class="d">The hardware, the vendor software and the Python environment</span></a>
<a class="docs-step" href="atlas.html#mounting-the-sections"><span class="n">2</span><span class="t">Mount the sections</span><span class="d">In the order they were cut, by rows or by columns, at any angle</span></a>
<a class="docs-step" href="scan.html"><span class="n">3</span><span class="t">Scan a slide</span><span class="d">Connect, look, find the tissue, choose the channels, start</span></a>
<a class="docs-step" href="atlas.html"><span class="n">4</span><span class="t">Register brain sections</span><span class="d">Sections placed in the atlas, measured, rebuilt in 3D</span></a>
</div>

![A whole stitched slide of twelve coronal mouse brain sections, three fluorescence channels merged](examples/slide.jpg){ .screenshot }

![Four steps: find the tissue on the slides, scan and stitch it, register each brain section to the atlas, measure by region and rebuild the brain in 3D](figures/oneclick.png){ .diagram }

## What do you want to do?

<div class="grid cards" markdown>

-   :material-play-circle-outline:{ .lg .middle } __Scan a slide__

    ---

    The five steps from connecting the stage to the stitched images.

    [:octicons-arrow-right-24: A scan, step by step](scan.md)

-   :material-image-search-outline:{ .lg .middle } __Let FathomScan find the tissue__

    ---

    A quick survey of the slides proposes the areas to scan.

    [:octicons-arrow-right-24: Find the tissue](find_tissue.md)

-   :material-gesture-tap-button:{ .lg .middle } __Do it all in one click__

    ---

    Find the tissue, scan it, and register the sections to an atlas.

    [:octicons-arrow-right-24: One click](one_click.md)

-   :material-ruler-square:{ .lg .middle } __Calibrate an objective__

    ---

    Field of view, camera angle, illumination and dark references.

    [:octicons-arrow-right-24: Calibration](calibration.md)

-   :material-image-filter-center-focus:{ .lg .middle } __Understand and tune focus__

    ---

    The laser, the image sweep, and what happens at every field.

    [:octicons-arrow-right-24: Focus](focus.md)

-   :material-speedometer:{ .lg .middle } __Make scans faster__

    ---

    Binning, exposures, and scanning the tissue instead of the slide.

    [:octicons-arrow-right-24: Speed](speed.md)

-   :material-folder-outline:{ .lg .middle } __Find and open the files__

    ---

    What a scan leaves on disk, and how to open it elsewhere.

    [:octicons-arrow-right-24: Output](output.md)

-   :material-brain:{ .lg .middle } __Measure by brain region__

    ---

    Sections placed in a 3D atlas; areas, intensities and cells by region.

    [:octicons-arrow-right-24: Brain atlas registration](atlas.md)

-   :material-wrench-outline:{ .lg .middle } __Fix a problem__

    ---

    Connections, seams, soft fields, saturation.

    [:octicons-arrow-right-24: Troubleshooting](troubleshooting.md)

</div>

!!! note "About this manual"
    *Help → User manual* in FathomScan (F1, or the **Manual** button) opens the copy installed with
    your version; it works offline, search included.

## Citation

If you use FathomScan in your research, please cite the following paper:

Zamudio F\*, Lekah E\*, Sohn K\*, Amrein Almira A\*, Hattori R. From slides to atlas in minutes: adaptive slide scanning and damage-robust 3D brain registration. *bioRxiv* (2026).
[doi:10.64898/2026.12.12.773439](https://www.biorxiv.org/content/10.64898/2026.12.12.773439v1)

\* These authors contributed equally.
