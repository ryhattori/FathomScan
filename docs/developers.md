# For developers

## Code layout

```
fathomscan/
  gui.py            the PySide6 window
  widgets.py        collapsible sections, status chips, the stylesheet, spin boxes
  hardware.py       the Zaber stage, focus, filter turret, LEDs and HL04
  camera.py         the FLIR camera, through PySpin
  acquisition.py    the scan engine: move, focus, image every channel, save
  adaptivefocus.py  predicting focus from neighbours: the learn / verify / trust tiers
  finefocus.py      the image sweep
  focus.py          a focus plane fitted from a few focused points
  tiling.py         grid geometry and Fiji TileConfiguration output
  regions.py        scan areas
  findtissue.py     Find the tissue: the quick survey and the areas it proposes
  mosaic.py         the live mosaic: placing and registering fields as they arrive
  stream.py         writing the stitched image while the scan runs
  stitch.py         stitched images at full resolution
  seamwarp.py       seam registration (each field placed where its seams agree) and
                    seam-local warping, so overlapping fields agree where they mix
  seamscore.py      scoring a seam on the picture the user sees
  stitchcheck.py    Check geometry: the stage-to-image mapping from a finished scan
  detail.py         full resolution for the part of the mosaic on screen
  _render_kernel.py its compiled inner loop (numba; numpy draws the same without it)
  calibration.py    per-objective calibration storage
  darkframe.py      the dark reference
  shiftcal.py       the illumination profile, from moving any specimen
  lampcal.py        refining the profile from a finished scan's own frames
  flatpost.py       keeping a stored profile honest
  compose.py        merging saved channels
  imagewindow.py    the viewer for saved images
  atlas.py          brain atlas registration: series of slides, sections, placements in any
                    cutting plane, how each section lies (any angle, face down), the atlas,
                    measuring by region, the brain rebuilt in 3D
  atlaswindow.py    its window (the DEPTH menu)
  atlas3d.py        the rebuilt brain explored: three linked slice views and a 3D view
  _atlas_kernel.py  their compiled inner loops (numba; numpy and scipy do the same without it)
  manual.py         opens this manual (Help → User manual)
  enhance.py        display processing: denoise, deblur, background, gamma
  accel.py          picks the compute backend: GPU if there is one, cores if not
  waits.py          short sleeps that last as asked (Windows' own round to 16 ms)
```

## Tests

Each file in `tests/` is a plain script that exits non-zero on failure, and none of them needs
hardware:

```bash
python tests/test_tiling.py
```

GUI tests run headless with `QT_QPA_PLATFORM=offscreen`, and every test that builds a window
imports `tests/_isolate.py` first, which points the settings and the calibration at scratch
copies.

## The pictures in this manual

All of them are generated, so they can be remade after any change:

| | |
|---|---|
| `python tools/make_docs_figures.py` | the schematics: `docs/figures/*.svg` → PNG |
| `python tools/make_docs_shots.py [SCAN_DIR --refs DIR --objective 4]` | the screenshots, from the real window with no hardware; given a scan, its fields are replayed into the mosaic |
| `python tools/make_docs_examples.py SCAN_DIR` | the example images, from a scan's stitched files |
| `python tools/make_docs_atlas.py SCAN_AREA_DIR [--section N]` | the atlas window, its sections placed (by DEPTH where its network is downloaded), and the brain rebuilt from them in the 3D explorer |
| `python tools/make_banner.py` | the README banner |
