"""The atlas screenshots for the manual, from a scan's stitched images.

    python tools/make_docs_atlas.py SCAN_AREA_DIR [--section N] [--registration FILE] [--region ACRONYM]

Opens the real atlas window (DEPTH -> Register scans or images) on the scan, places its sections as
the window does - with DEPTH when its network is downloaded, otherwise with the built-in search (each
stood upright first), then the face-down ones turned over - or as a saved registration
(--registration) has them, shows section N with the atlas's outlines over it, a
region picked out and the one under a point named, and saves docs/shots/atlas.png. Then rebuilds the
brain from the sections and opens it in the 3D explorer, the region (--region, default CA) found by name
and the regions' names drawn, and saves docs/shots/atlas3d.png. NOTE: the atlas3d.png in the manual is the 3D explorer panel of the paper, kept by hand - do not commit this one over it.
Likewise the atlas.png in the manual is DEPTH's (DEPTH/docs/shots/atlas.png, from its tools/make_docs_shots.py), copied here - do not commit this one over it either.

The windows work in a scratch folder holding hard links to the stitched images (copies where a link
cannot be made), so nothing is written into the scan's folder. As in make_docs_shots.py: the real
"windows" platform, for its fonts and for the 3D view, and the windows are never put on the screen.
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

os.environ["QT_QPA_PLATFORM"] = "windows"
import _isolate  # noqa: E402,F401  - keeps this off the real settings

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan import atlas as A  # noqa: E402
from fathomscan.atlas3d import BrainExplorer  # noqa: E402
from fathomscan.atlaswindow import REGISTRATION_FILE, AtlasWindow  # noqa: E402
from fathomscan.widgets import build_stylesheet  # noqa: E402

OUT = ROOT / "docs" / "shots" / "atlas.png"
OUT3D = ROOT / "docs" / "shots" / "atlas3d.png"
WINDOW_SIZE = (1680, 1000)


def spin(app, seconds: float = 0.0, n: int = 20) -> None:
    t = time.time()
    while True:
        for _ in range(n):
            app.processEvents()
        if time.time() - t >= seconds:
            return
        time.sleep(0.05)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scan", help="the folder of one scanned area (its stitched_ch*.tif)")
    ap.add_argument("--section", type=int, default=6, help="the section to show")
    ap.add_argument("--registration", help="a saved atlas_registration.json to show instead of placing")
    ap.add_argument("--region", default="CA", help="the region to pick out (an acronym)")
    args = ap.parse_args()

    scan = Path(args.scan)
    scratch = Path(tempfile.mkdtemp(prefix="fathomscan_docs_atlas_"))
    work = scratch / scan.parent.name / scan.name                    # named as the scan is, for the pictures
    work.mkdir(parents=True)
    for f in scan.glob("stitched_ch*.tif"):
        try:
            os.link(f, work / f.name)
        except OSError:
            shutil.copy2(f, work / f.name)
    if args.registration:
        shutil.copy2(args.registration, work / REGISTRATION_FILE)

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(build_stylesheet())
    w = AtlasWindow(work)
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    w.resize(*WINDOW_SIZE)
    w.show()
    spin(app)
    if not args.registration:
        ch = w.cmb_auto_channel.currentText()
        if w._engine() == "depth":                                    # noqa: SLF001
            n, _flags = A.place_items_depth(w.items(), ch, "order")
            how = "DEPTH"
        else:
            n = A.place_items_builtin(w.items(), ch, w.atlas, w.plane, orient=True)
            how = "the built-in search, stood up first"
        faces = A.detect_face_down(w.items(), w.atlas, w.entries[0].slide.channels, mask_channel=ch)
        A.turn_over(w.items(), w.atlas, [f.item for f in faces if f.flip])
        print(f"  {n} of {len(w.sections)} sections placed by {how}; turned over: "
              f"{[f.item.number for f in faces if f.flip]}")
        w._refresh_list()                                             # noqa: SLF001
    w._draw_overview()                                                # noqa: SLF001
    w._select(w.sections[min(args.section, len(w.sections)) - 1])     # noqa: SLF001
    spin(app)
    w.overview.fit()
    w.view.fit()
    spin(app)
    gh, gw = w._labels.shape                                          # noqa: SLF001
    w._clicked(gw * 0.36, gh * 0.30)                                  # noqa: SLF001 - a region picked out
    w._hover(gw * 0.36, gh * 0.42)                                    # noqa: SLF001
    spin(app)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pix = w.grab()
    pix.save(str(OUT))
    print(f"  {OUT.relative_to(ROOT)}  {pix.width()} x {pix.height()}")

    ex = BrainExplorer(w.items(placed_only=True), w.atlas, w.entries[0].slide.channels, w.colours(),
                       spacing_um=w.sp_spacing.value(), voxel_um=20.0, fill="nearest",
                       tissue_channel=w.cmb_auto_channel.currentText(), name=w._series_name(),  # noqa: SLF001
                       auto_build=False)
    ex.setAttribute(Qt.WA_DontShowOnScreen, True)
    ex.resize(*WINDOW_SIZE)
    ex.show()
    ex.rebuild(wait=True)
    spin(app, 1.0)
    idx = next((i for i in range(ex.cmb_region.count())
                if ex.cmb_region.itemText(i).split("  -  ")[0] == args.region), -1)
    ex._region_chosen(idx)                                            # noqa: SLF001
    ex.chk_names.setChecked(True)
    spin(app, 3.0)
    for p in ex.panels.values():
        p.view.fit()
    ex.render_all()
    spin(app, 2.0)
    pix = ex.grab()
    pix.save(str(OUT3D))
    print(f"  {OUT3D.relative_to(ROOT)}  {pix.width()} x {pix.height()}   (3D drawn: {ex.view3d.available})")
    ex.close()
    ex.deleteLater()

    w.slide.maps.clear()                                              # let go of the images
    w.close()
    w.deleteLater()
    spin(app)
    del w, ex
    gc.collect()
    shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
