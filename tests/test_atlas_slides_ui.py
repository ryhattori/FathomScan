"""Choosing slides several at once, slides made from images, and the atlas's look and pictures.

  - every scanned area under a folder is found, a whole scan's in the order they were scanned
  - an image file (a slide scanned elsewhere, sections photographed) made a slide of its own: gray -> one channel,
    RGB -> red, green and blue; its pixel size kept; made once, again only when the image changes
  - the picker: a scan's folder and an image added at once, ticked, in order; an image without its pixel size
    asks for it; the slides already in the series left unticked; the ticked ones are what it gives
  - the atlas window: slides added from what the picker gives (an image's slide too, its sections found)
  - the outlines' color chosen: drawn in it (and kept); the opacity kept
  - Export images: every placed section, or this one, as PNG or TIFF at the pixel size chosen, the atlas drawn
    as on screen, with or without the caption

    python tests/test_atlas_slides_ui.py
"""

import os
import sys
os.environ["FATHOMSCAN_GROUP_BY_MODEL"] = "0"     # the rules: drawn slides are no tissue the slide model knows
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from PIL import Image  # noqa: E402

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_slides_ui_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
S.make_atlas(TMP / "brainglobe")
from fathomscan import atlas as A  # noqa: E402
A.ATLASES[S.NAME] = "Synthetic test atlas, 50 µm"

BOX = (420, 600)
TRUTH = [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth") for ap in (2400.0, 3000.0, 3600.0, 4200.0)]

print("== scanned areas found under a folder ==")
scan = TMP / "scan_20261017_101010"
S.make_slide(scan / "slot1", TRUTH[:2], BOX)
S.make_slide(scan / "slot2", TRUTH[2:], BOX)
(scan / "notes").mkdir()
found = A.find_slide_folders(TMP)
check("both areas, in scan order", [f.name for f in found] == ["slot1", "slot2"], str(found))

print("\n== slides made from images ==")
grey = tifffile.imread(str(scan / "slot1" / "stitched_ch385.tif"))
img_dir = TMP / "photos"
img_dir.mkdir()
g8 = np.clip(grey / max(1, grey.max()) * 255, 0, 255).astype(np.uint8)
Image.fromarray(g8).save(img_dir / "slideA.png")
Image.fromarray(np.stack([g8, g8 // 2, g8 // 3], -1)).save(img_dir / "slideB.jpg")
tifffile.imwrite(str(img_dir / "slideC.tif"), grey, resolution=(1e4 / S.UM_PX, 1e4 / S.UM_PX),
                 resolutionunit="CENTIMETER")
check("a TIFF says its pixel size, a PNG does not",
      abs((A.image_pixel_size(img_dir / "slideC.tif") or 0) - S.UM_PX) < 1e-6
      and A.image_pixel_size(img_dir / "slideA.png") is None)
fa = A.slide_from_image(img_dir / "slideA.png", S.UM_PX)
sa = A.Slide.from_folder(fa)
check("a gray image: one channel, 'gray', its pixel size kept",
      sa.channels == ["gray"] and abs(sa.um_per_px - S.UM_PX) < 1e-6 and sa.shape == g8.shape, str(sa.channels))
fb = A.slide_from_image(img_dir / "slideB.jpg", S.UM_PX)
del sa                                          # its files let go (Windows keeps them open)
check("an RGB image: red, green and blue", sorted(A.Slide.from_folder(fb).channels) == ["blue", "green", "red"])
t0 = (fa / "stitched_chgray.tif").stat().st_mtime_ns
A.slide_from_image(img_dir / "slideA.png", S.UM_PX)
check("made once: not again while the image is the same", (fa / "stitched_chgray.tif").stat().st_mtime_ns == t0)
check("its folder beside the image, not taken for a scanned area", fa == img_dir / "slideA_atlas"
      and A.find_slide_folders(img_dir) == [fa, fb])

print("\n== the picker ==")
from PySide6.QtWidgets import QApplication  # noqa: E402
app = QApplication.instance() or QApplication([])
from fathomscan import atlaswindow as AW  # noqa: E402
AW._settings().setValue("atlas/name", S.NAME)
for _n in ("warning", "information", "critical"):              # never a dialog waiting for a click
    setattr(AW.QMessageBox, _n, staticmethod(lambda *a, **k: print('   message:', a[1:3])))
AW.QMessageBox.question = staticmethod(lambda *a, **k: AW.QMessageBox.Yes)
pk = AW.SlidePicker(None, "test", str(TMP), existing=[scan / "slot1"],
                    paths=[scan, img_dir / "slideC.tif", img_dir / "slideA.png"])
rows = [(pk.list.item(i).data(AW.Qt.UserRole + 1), pk.list.item(i).checkState() == AW.Qt.Checked)
        for i in range(pk.list.count())]
check("a scan's areas and two images listed, the slide already in the series unticked",
      rows == [("scan", False), ("scan", True), ("image", True), ("image", True)], str(rows))
check("an image without its pixel size asks for it", pk.row_px.isVisibleTo(pk))
pk.sp_px.setValue(S.UM_PX)
got = pk.chosen()
check("the ticked ones, in order, the images made slides",
      [Path(g).resolve() for g in got] == [(scan / "slot2").resolve(),
                                           A.image_slide_folder(img_dir / "slideC.tif").resolve(),
                                           A.image_slide_folder(img_dir / "slideA.png").resolve()], str(got))

print("\n== the atlas window ==")
w = AW.AtlasWindow(scan / "slot1")
w.resize(1400, 900)
n0 = len(w.entries)
w.add_slide(scan / "slot2")
check("a slide added, its sections found", len(w.entries) == n0 + 1 and len(w.entries[-1].sections) == 2,
      str([len(e.sections) for e in w.entries]))
wi = AW.AtlasWindow(A.image_slide_folder(img_dir / "slideC.tif"))
wi.add_slide(A.image_slide_folder(img_dir / "slideA.png"))
check("a series of images' slides: opened, added, their sections found",
      len(wi.entries) == 2 and [len(e.sections) for e in wi.entries] == [2, 2], str([len(e.sections) for e in wi.entries]))
wi.close()
for e in w.entries:
    for k, s in enumerate(e.sections):
        s.placement = A.Placement.from_dict(TRUTH[k].to_dict())
w._placements_changed()
check("the summary says what is placed", "placed" in w.lbl_summary.text(), w.lbl_summary.text())
w._set_line_colour("#00ff00")
check("the outlines' color chosen: drawn in it, and kept",
      AW.LINE_RGB == (0.0, 255.0, 0.0) and w.settings.value("atlas/line_colour") == "#00ff00")
lab = np.zeros((40, 40), np.int64)
lab[10:30, 10:30] = 1
pic = AW.overlay_rgb8(np.zeros((40, 40), np.uint8), lab, w.atlas, "Outlines", 1.0)
edge = A.boundaries(lab)
check("the outlines in that color", tuple(pic[edge][0]) == (0, 255, 0), str(pic[edge][0]))
w.sld_alpha.setValue(40)
check("the opacity kept", int(w.settings.value("atlas/opacity")) == 40)
outs = AW.export_overlays_items(TMP / "png", w.items(placed_only=True), w.atlas, "385", 10.0, mode="Outlines",
                                strength=0.4, caption=False, fmt="png")
check("every placed section as a PNG", len(outs) == len(w.items(placed_only=True)) and all(p.exists() for p in outs))
tifs = AW.export_overlays_items(TMP / "tif", w.items(placed_only=True)[:1], w.atlas, "385", 20.0, mode="Regions",
                                strength=0.7, caption=True, fmt="tiff")
t = tifffile.imread(str(tifs[0]))
from fathomscan.compose import pixel_size_of  # noqa: E402
check("one as TIFF: RGB, its pixel size in it", t.ndim == 3 and t.shape[2] == 3
      and abs((pixel_size_of(tifs[0]) or 0) - 20.0) < 0.5, f"{t.shape} {pixel_size_of(tifs[0])}")
# in color (12 Nov 2026): the channels displayed, merged in their colors, the outlines drawn in
one = w.items(placed_only=True)[:1]
col = AW.export_overlays_items(TMP / "col", one, w.atlas, "385", 10.0, mode="Outlines", strength=1.0, caption=False,
                               fmt="png", display=[("385", (0, 0, 255), 1.0), ("473", (255, 0, 0), 1.0)])
grey = AW.export_overlays_items(TMP / "grey", one, w.atlas, "385", 10.0, mode="Outlines", strength=1.0, caption=False,
                                fmt="png")
from PIL import Image  # noqa: E402
c_, g_ = np.asarray(Image.open(col[0]).convert("RGB")), np.asarray(Image.open(grey[0]).convert("RGB"))
line = np.asarray(AW.LINE_RGB, np.uint8)
check("in color: the two channels in their colors (blue and red), not gray",
      c_[..., 2].max() > 100 and c_[..., 0].max() > 100 and not np.array_equal(c_[..., 0], c_[..., 1]))
check("and the outlines drawn in, as in gray", (np.all(c_ == line, axis=-1).sum() > 0)
      and abs(int(np.all(c_ == line, axis=-1).sum()) - int(np.all(g_ == line, axis=-1).sum())) < 0.2 * np.all(g_ == line, axis=-1).sum())
w.close()

print("")
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
