"""Bleed-through everywhere (13 Nov 2026): the rule kept beside a scan's images (bleedthrough.json) and taken off in
the scan window's preview and zoomed view, the image window and the atlas window alike - the files never changed.

  - unmix.apply: compiled = numpy to the last bit, = the atlas's Slide reading; apply_u16 in bands the same
  - the rule file: clean, write/read, an explicit none; a scan's folders (one area, several)
  - the atlas reads it: Slide.from_folder, and load_registration (the file over the registration's own rule)
  - the image window: corrects the target layer on Bleed-through, keeps the rule beside the images, applies it
    when the images are opened again, puts the file's pixels back with none, saves the corrected channel
  - the preview (Mosaic.set_unmix): the shown plane corrected, its levels from it; a source's new tile shows
  - the zoomed view (DetailRenderer.render): the target corrected from the source read alongside; the stitched
    files' path (render_planes) never
  - the scan window: the rule set for every scan applied when a scan finishes and kept beside its images (each
    area's folder), shown in an image window open on it

    python tests/test_unmix_windows.py
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan import atlas as A  # noqa: E402
from fathomscan import unmix as U  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
TMP = Path(tempfile.mkdtemp(prefix="fathomscan_unmix_windows_"))
H, W = 600, 900
rng = np.random.default_rng(7)
yy, xx = np.mgrid[0:H, 0:W]
tissue = ((yy - 300) / 220.0) ** 2 + ((xx - 450) / 330.0) ** 2 < 1
blob = np.exp(-(((yy - 250) / 30.0) ** 2 + ((xx - 420) / 40.0) ** 2)) * 30000.0
red = np.clip(np.rint(650 + tissue * 1100 + blob + rng.normal(0, 20, (H, W))), 0, 65535).astype(np.uint16)
green_own = np.clip(np.rint(2100 + tissue * 6400 + rng.normal(0, 40, (H, W))), 0, 65535).astype(np.uint16)
green = np.clip(np.rint(green_own + 0.4 * blob), 0, 65535).astype(np.uint16)
red[:, :30] = 0
green[:, :30] = 0
green_own[:, :30] = 0
RULE = {"473": {"568": 0.4}}


def scan_folder(name):
    d = TMP / name
    d.mkdir(parents=True)
    tifffile.imwrite(str(d / "stitched_ch473.tif"), green)
    tifffile.imwrite(str(d / "stitched_ch568.tif"), red)
    (d / "acquisition.json").write_text("{}")
    return d


print("== the arithmetic ==")
bg = U.tissue_level(U.small(red))
fast = U.apply(green, [(red, 0.4, bg)])
slow = U.apply(green, [(red, 0.4, bg)], compiled=False)
check("compiled = numpy, to the last bit", np.array_equal(fast, slow))
check("in bands as uint16: the same", np.array_equal(U.apply_u16(green, [(red, 0.4, bg)], band_px=5000),
                                                     fast.astype(np.uint16)))
inside = blob > 3000
check("the blob gone (within the noise)", np.abs(fast[inside] - green_own[inside]).mean() < 60,
      f"{np.abs(fast[inside] - green_own[inside]).mean():.1f}")
check("unimaged pixels stay 0", (fast[:, :30] == 0).all())
d0 = scan_folder("plain")
sl = A.Slide.from_folder(d0)
sl.set_unmix(RULE)
sl._unmix_bg["568"] = bg                                           # the same level as above
check("= the atlas's Slide reading", np.array_equal(sl.crop("473", 0, H, 0, W), fast))

print("== the rule file ==")
check("clean: one step, channels kept", U.clean({"473": {"568": 0.4}, "568": {"473": 0.1}}, ["473", "568"])
      == {"473": {"568": 0.4}})
d1 = scan_folder("one")
check("nothing kept: None", U.read(d1) is None)
U.write(d1, RULE)
check("written and read back", U.read(d1) == RULE)
U.write(d1, {})
check("an explicit none: {}", U.read(d1) == {})
multi = TMP / "multi"
for a in ("slot1", "slot2"):
    (multi / a).mkdir(parents=True)
    (multi / a / "acquisition.json").write_text("{}")
check("a scan of several areas: each area's folder", [p.name for p in U.scan_folders(multi)] == ["slot1", "slot2"])
check("a scan of one area: its own", U.scan_folders(d1) == [d1])

print("== the atlas reads it ==")
U.write(d1, RULE)
check("Slide.from_folder takes the kept rule", A.Slide.from_folder(d1).unmix == RULE)
s1 = A.Slide.from_folder(d1)
s1.set_unmix({"473": {"568": 0.2}})
A.save_registration(d1 / "atlas_registration.json", s1, [A.Section(1, (0, 0, H, W), 1.0)], A.DEFAULT_ATLAS)
check("the registration keeps its own, but the file beside the images wins",
      A.load_registration(d1 / "atlas_registration.json")[0].unmix == RULE)
(d1 / U.RULES_FILE).unlink()
check("no file: the registration's own", A.load_registration(d1 / "atlas_registration.json")[0].unmix
      == {"473": {"568": 0.2}})

print("== the image window ==")
from fathomscan.imagewindow import open_images  # noqa: E402
d2 = scan_folder("images")
paths = [str(d2 / "stitched_ch473.tif"), str(d2 / "stitched_ch568.tif")]
win = open_images(None, paths)
g = next(lay for lay in win.composite.layers if lay.name == "473")
r = next(lay for lay in win.composite.layers if lay.name == "568")
check("opened as the files are", np.array_equal(g.data, green))
win.set_rule(RULE)
want = U.apply_u16(green, [(red, 0.4, U.tissue_level(U.small(red)))])
check("Bleed-through: the 473 layer corrected", np.array_equal(g.data, want))
check("the 568 layer untouched", np.array_equal(r.data, red))
check("kept beside the images", U.read(d2) == RULE)
check("the readout says so", "corrected" in win.lbl.text(), win.lbl.text())
r.visible = False
out = win.composite.save(str(TMP / "saved.tif"), keep_16bit=True)
check("one channel saved 16-bit: the corrected one", np.array_equal(tifffile.imread(str(out)), want))
r.visible = True
win.close()
win2 = open_images(None, paths)
g2 = next(lay for lay in win2.composite.layers if lay.name == "473")
check("opened again: the kept rule applied", win2.rule == RULE and np.array_equal(g2.data, want))
win2.set_rule({})
check("none: the file's pixels again", np.array_equal(g2.data, green) and U.read(d2) == {})
win2.close()

print("== the preview ==")
from fathomscan.mosaic import Mosaic  # noqa: E402
m = Mosaic([(0.0, 0.0), (1000.0, 0.0)], (1000.0, 800.0), ["385", "473", "568"])
mh, mw = m.planes["473"].shape
small_g = np.clip(np.rint(np.resize(green, (mh, mw))), 0, 65535).astype(np.uint16)
small_r = np.clip(np.rint(np.resize(red, (mh, mw))), 0, 65535).astype(np.uint16)
m.planes["473"][:] = small_g
m.planes["568"][:] = small_r
m.covered[:] = True
for n in ("473", "568"):
    m._plane_version[n] = m._plane_version.get(n, 0) + 1
before = m.render().copy()
m.set_unmix(RULE)
lv = U.tissue_level(small_r)
check("the shown 473 plane corrected", np.array_equal(m.display_plane("473"),
                                                      U.apply(small_g, [(small_r, 0.4, lv)]).astype(np.uint16)))
check("the planes themselves untouched", np.array_equal(m.planes["473"], small_g))
check("the picture changes", not np.array_equal(m.render(), before))
m.auto_levels("473")
check("Auto: levels from the corrected plane",
      abs(m.views["473"].white * 65535 - np.percentile(m.display_plane("473")[m.covered], 99.6)) < 400)
v0 = m._display_version("473")
m.planes["568"][:5] += 1
m._plane_version["568"] += 1
check("a source's new tile: the shown target redone", m._display_version("473") != v0)
m.set_unmix({})
check("none: the plane itself", m.display_plane("473") is m.planes["473"])

print("== the zoomed view ==")
from fathomscan.detail import DetailPlan, DetailRenderer  # noqa: E402
rend = DetailRenderer()
raw_planes = {"473": green.astype(np.float32), "568": red.astype(np.float32)}
asked = []


def fake_planes(plan, x0, y0, x1, y1, ow, oh, channels=None):
    asked.append(list(channels))
    return {c: raw_planes[c].copy() for c in channels}


rend.render_planes = fake_planes
plan = DetailPlan(tiles=[], tile_px=(10, 10),
                  channels={"473": {"colour": (0, 255, 0), "black": 0.0, "white": 1.0, "visible": True},
                            "568": {"colour": (255, 0, 0), "black": 0.0, "white": 1.0, "visible": False}},
                  unmix={"473": [("568", 0.4, bg)]})
rgb = rend.render(plan, 0, 0, 10, 10, W, H)
check("the hidden source read alongside", asked and set(asked[-1]) == {"473", "568"}, str(asked))
from fathomscan.detail import _lut  # noqa: E402
lut = _lut(0.0, 1.0, (0, 255, 0), plan.enhance)
check("the target shown corrected", np.array_equal(rgb, np.clip(lut[np.clip(fast, 0, 65535).astype(np.uint16)],
                                                                 0, 255).astype(np.uint8)))
src = open(Path(U.__file__).parent / "stitch.py", encoding="utf-8").read()
check("the stitched files' plan never carries it", "plan.unmix = {}" in src)

print("== the scan window ==")
from fathomscan.gui import MainWindow  # noqa: E402
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w.mosaic = m
w._unmix_root = None
w.settings.setValue("unmix/rule", json.dumps(RULE))
w.settings.setValue("unmix/after_scan", True)
for a in ("slot1", "slot2"):
    for f, arr in (("stitched_ch473.tif", green), ("stitched_ch568.tif", red)):
        tifffile.imwrite(str(multi / a / f), arr)
iw = open_images(None, [str(multi / "slot1" / "stitched_ch473.tif"), str(multi / "slot1" / "stitched_ch568.tif")])
w._image_windows.append(iw)
w._unmix_after_scan(SimpleNamespace(output_dir=multi))
check("after the scan: the preview corrected", m.unmix == RULE)
check("kept beside every area's images", all(U.read(multi / a) == RULE for a in ("slot1", "slot2")))
check("an image window open on it shows it", iw.rule == RULE)
check("the bar says so", "corrected" in w.lbl_unmix.text(), w.lbl_unmix.text())
m.set_unmix({})
w.settings.setValue("unmix/after_scan", False)
d3 = scan_folder("next")
w._unmix_after_scan(SimpleNamespace(output_dir=d3))
check("not set for every scan: nothing applied, nothing kept", m.unmix == {} and U.read(d3) is None)
iw.close()
w.close()

shutil.rmtree(TMP, ignore_errors=True)
print("")
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
