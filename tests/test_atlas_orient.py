"""Sections at any angle, and face down: how a section lies on the slide, found and composed into its placement.

With the synthetic atlas of atlas_synthetic.py:

  - a placement holds any in-plane map: composed with a turn and a mirror (turned()), described in another
    plane's terms, written as QuickNII or JSON and read back, it maps every point where it did; one written
    before the stretch had axes of its own still means what it meant
  - turned over (swapped_sides), a placement maps every point to its mirror image across the midline; twice
    is no change
  - a coronal section's mirror axis is found at any angle; a series lying at random angles is stood upright
    (orient_items) and placed upright by the built-in search; a sagittal series' faces too
  - sections mounted face down are found by their neighbors when something one-sided runs through them,
    and none is turned over when nothing does
  - the registration window stands sections up and turns face-down ones over when it places them, checks the
    faces on its own, swaps every section's left for right, and its face-down box turns a section over

    python tests/test_atlas_orient.py
"""

import math
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_atlas_orient_test_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
sys.modules["depth_registration"] = None    # the built-in search is tested here: DEPTH reads mouse brains, not this one
from fathomscan import atlas as A  # noqa: E402

S.make_atlas(TMP / "brainglobe")
atlas = A.Atlas.load(S.NAME)
MID = atlas.midline_ml_um


def turn_points(xy, deg, flip):
    """Points of an image turned clockwise on screen by `deg` about its center (then mirrored): where they go."""
    t = math.radians(deg)
    out = np.stack([math.cos(t) * xy[:, 0] - math.sin(t) * xy[:, 1],
                    math.sin(t) * xy[:, 0] + math.cos(t) * xy[:, 1]], -1)
    if flip:
        out[:, 0] = -out[:, 0]
    return out


def angle_off(a, b, period=360.0):
    return abs((a - b + period / 2.0) % period - period / 2.0)


print("== a placement holds any in-plane map ==")
rng = np.random.default_rng(4)
w_turn = w_plane = w_q = w_json = 0.0
for i in range(80):
    plane = list(A.PLANES)[i % 3]
    p = A.Placement(*rng.uniform(1500, 6000, 3), *rng.uniform(-15, 15, 2), rng.uniform(-170, 170),
                    *rng.uniform(0.7, 1.4, 2), bool(i % 2), [], "x", plane, float(rng.uniform(-40, 40)))
    xy = rng.uniform(-3000, 3000, (12, 2))
    deg, flip = float(rng.uniform(0, 360)), bool(i % 4 < 2)
    q = A.turned(p, deg, flip)
    w_turn = max(w_turn, float(np.abs(q.plane_points(xy) - p.plane_points(turn_points(xy, deg, flip))).max()))
    for other in A.PLANES:
        w_plane = max(w_plane, float(np.abs(p.in_plane(other).plane_points(xy) - p.plane_points(xy)).max()))
    r = A.placement_from_quicknii(A.placement_to_quicknii(p, 700, 500, 9.0), 700, 500, 9.0, plane=plane)
    w_q = max(w_q, float(np.abs(r.plane_points(xy) - p.plane_points(xy)).max()))
    w_json = max(w_json, float(np.abs(A.Placement.from_dict(p.to_dict()).plane_points(xy)
                                      - p.plane_points(xy)).max()))
check("turned (and mirrored), a stretched placement maps every point where it did", w_turn < 1e-6, f"{w_turn:.2e} um")
check("described in another plane's terms: the same points", w_plane < 1e-6, f"{w_plane:.2e} um")
check("as QuickNII and back: the same points", w_q < 1e-6, f"{w_q:.2e} um")
check("as JSON and back: the same points", w_json < 1e-9, f"{w_json:.2e} um")
p = A.Placement(5000, 3000, 4000, 2.0, -3.0, 30.0, 1.0, 1.3)
xy = rng.uniform(-3000, 3000, (12, 2))
bx, by = p.basis()
t = math.radians(30.0)
ux, uy = math.cos(t) * bx + math.sin(t) * by, -math.sin(t) * bx + math.cos(t) * by
own = p.centre + 1.0 * (math.cos(t) * xy[:, :1] - math.sin(t) * xy[:, 1:]) * bx \
    + 1.3 * (math.sin(t) * xy[:, :1] + math.cos(t) * xy[:, 1:]) * by
check("a new placement stretches along the section's own axes (turned first)",
      np.allclose(p.plane_points(xy), own, atol=1e-6))
old = {k: v for k, v in p.to_dict().items() if k != "scale_axis_deg"}
before = p.centre + 1.0 * xy[:, :1] * ux + 1.3 * xy[:, 1:] * uy
check("one written before: stretched along the slide's x and y, as it was then",
      np.allclose(A.Placement.from_dict(old).plane_points(xy), before, atol=1e-6))
pts = rng.uniform(-3000, 3000, (12, 2))
q = A.Placement(5000, 3000, 4000, 4.0, 7.0, 25.0, 1.05, 1.25, False, [[1.0, 2.0, 3.0, 4.0]], "x", "coronal", 10.0)
sw = q.swapped_sides(MID)
mirror = q.plane_points(pts) * np.array([1.0, 1.0, -1.0]) + np.array([0.0, 0.0, 2.0 * MID])
check("turned over: every point to its mirror image across the midline, the landmarks kept",
      np.allclose(sw.plane_points(pts), mirror, atol=1e-6) and sw.mirrored and sw.landmarks == q.landmarks)
check("and twice: no change", np.allclose(sw.swapped_sides(MID).plane_points(pts), q.plane_points(pts), atol=1e-6)
      and not sw.swapped_sides(MID).mirrored)

print("\n== a coronal section stood upright, at any angle ==")
ANG = [0.0, 37.0, 95.0, 180.0, 250.0, 320.0]
APS = [1500.0, 2200.0, 2900.0, 3600.0, 4300.0, 5000.0]
truth = [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], rotation_deg=a, source="truth") for ap, a in zip(APS, ANG)]
boxes = S.make_slide(TMP / "angles", truth, (720, 720))            # square boxes: room at any angle
slide = A.Slide.from_folder(TMP / "angles")
axes_ok = []
for b, a in zip(boxes, ANG):
    img, upx = A.section_cutout(slide, A.Section(1, b), "385", A.ORIENT_UM)
    found = A.symmetry_angles(img)[0][0]
    axes_ok.append(angle_off(found, a, 180.0))
check("its mirror axis found within a degree (which end is up left open)", max(axes_ok) < 1.0,
      str(np.round(axes_ok, 2)))
secs = [A.Section(i + 1, b) for i, b in enumerate(boxes)]
stood = A.orient_items(A.slide_items(slide, secs), "385", atlas, "coronal")
offs = [angle_off(stood[i + 1][0], a) for i, a in enumerate(ANG)]       # drawn turned a: stood up by a
check("a series at random angles stood upright, the right way up, within a degree", max(offs) < 1.0
      and not any(m for _d, m in stood.values()), str(np.round(offs, 2)))
A.place_items_builtin(A.slide_items(slide, secs), "385", atlas, "coronal", 100.0, orient=True)
centre_xy = np.zeros((1, 2))
far = np.array([[1500.0, 1000.0], [-1500.0, -800.0]])
errs = [float(np.abs(s.placement.plane_points(far) - t.plane_points(far)).max()) for s, t in zip(secs, truth)]
check("and placed upright by the built-in search: points 2 mm out land within 0.3 mm", max(errs) < 300.0,
      str(np.round(errs)))

print("\n== a sagittal series, some face down ==")
MLS = [4200.0, 4800.0, 5400.0, 6000.0]
SANG = [0.0, 120.0, 210.0, 300.0]
SMIR = [False, True, False, True]
struth = [A.Placement(S.CENTRE[0], S.CENTRE[1], ml, rotation_deg=a, mirrored=m, source="truth", plane="sagittal")
          for ml, a, m in zip(MLS, SANG, SMIR)]
sboxes = S.make_slide(TMP / "sag", struth, (900, 900))
sslide = A.Slide.from_folder(TMP / "sag")
ssecs = [A.Section(i + 1, b) for i, b in enumerate(sboxes)]
sstood = A.orient_items(A.slide_items(sslide, ssecs), "385", atlas, "sagittal")
ok = all(m == mir and angle_off(d, a) < 4.0
         for (d, m), a, mir in zip((sstood[i + 1] for i in range(4)), SANG, SMIR))
check("each stood upright and its face found", ok, str(sstood))

print("\n== face down, judged by the neighbors ==")
FACE_APS = [1500.0 + 500.0 * i for i in range(8)]
DOWN = {3, 6}
for blob, tag in (((np.array([3000.0, 2200.0, 4700.0]), 1800.0, 1500.0), "an injection on one side"),
                  (None, "nothing one-sided")):
    r2 = np.random.default_rng(11)
    ftruth = [A.Placement(ap, S.CENTRE[1] + r2.uniform(-40, 40), S.CENTRE[2] + r2.uniform(-40, 40),
                          rotation_deg=r2.uniform(-3, 3), mirrored=(i + 1) in DOWN, source="truth")
              for i, ap in enumerate(FACE_APS)]
    folder = TMP / ("inj" if blob is not None else "sym")
    fboxes = S.make_slide(folder, ftruth, (480, 680), blob=blob, per_row=4)
    fslide = A.Slide.from_folder(folder)
    # registered as a face-up reading would be: the fit right, the sides of the face-down ones swapped
    fsecs = [A.Section(i + 1, b, placement=(t.swapped_sides(MID) if (i + 1) in DOWN else
                                            A.Placement.from_dict(t.to_dict())))
             for i, (b, t) in enumerate(zip(fboxes, ftruth))]
    fitems = A.slide_items(fslide, fsecs)
    res = A.detect_face_down(fitems, atlas, ["385", "473"])
    turned_ = {f.item.number for f in res if f.flip}
    if blob is not None:
        check(f"{tag}: a face-down section found and turned over, none wrongly",
              turned_ and turned_ <= DOWN, str([(f.item.number, f.status, round(f.evidence, 1)) for f in res]))
        # Check faces, after the snap, decides as placing did before it (the snap's warp set aside: _unsnapped)
        # (placed a little off - 150 um and 4 degrees - for the snap to have something to do)
        kept = [s.placement for s in fsecs]
        for s in fsecs:
            s.placement = A.Placement.from_dict(s.placement.to_dict())
            s.placement.dv_um += 150.0
            s.placement.rotation_deg += 4.0
        res1 = A.detect_face_down(fitems, atlas, ["385", "473"])
        A.snap_all(fitems, atlas, "385")
        warped = sum(bool(s.placement.landmarks) for s in fsecs)
        res2 = A.detect_face_down(fitems, atlas, ["385", "473"])
        check("snapped, the same faces found, with the same evidence",
              warped > 0 and [(f.item.number, f.flip, round(f.evidence, 6)) for f in res2]
              == [(f.item.number, f.flip, round(f.evidence, 6)) for f in res1],
              f"{warped} warped; " + str([(f.item.number, f.status, round(f.evidence, 1)) for f in res1])
              + " / " + str([(f.item.number, f.status, round(f.evidence, 1)) for f in res2]))
        for s, pl in zip(fsecs, kept):
            s.placement = pl
        A.turn_over(fitems, atlas, [f.item for f in res if f.flip])
        pts2 = np.array([[300.0, -200.0], [-1500.0, 600.0], [2000.0, 400.0]])
        fixed = [n for n in turned_ if np.abs(fsecs[n - 1].placement.plane_points(pts2)
                                                 - ftruth[n - 1].plane_points(pts2)).max() < 1.0]
        check("turned over, it is where it was cut", sorted(fixed) == sorted(turned_))
    else:
        check(f"{tag}: nothing turned over", not turned_,
              str([(f.item.number, f.status, round(f.evidence, 1)) for f in res]))

# five sections, the third face down, a faint cue: too little to decide by - left unclear, never turned wrongly
r2 = np.random.default_rng(12)
struth = [A.Placement(ap, S.CENTRE[1] + r2.uniform(-40, 40), S.CENTRE[2] + r2.uniform(-40, 40),
                      rotation_deg=r2.uniform(-3, 3), mirrored=(i == 2), source="truth")
          for i, ap in enumerate(FACE_APS[:5])]
sboxes = S.make_slide(TMP / "short", struth, (480, 680), blob=(np.array([3000.0, 2200.0, 4700.0]), 1800.0, 600.0))
sslide = A.Slide.from_folder(TMP / "short")
ssecs = [A.Section(i + 1, b, placement=(t.swapped_sides(MID) if i == 2 else A.Placement.from_dict(t.to_dict())))
         for i, (b, t) in enumerate(zip(sboxes, struth))]
res = A.detect_face_down(A.slide_items(sslide, ssecs), atlas, ["385", "473"])
said_s = str([(f.item.number, f.status, round(f.evidence, 1)) for f in res])
check("a short series with a faint cue: none turned wrongly", all(f.item.number == 3 for f in res if f.flip), said_s)
check("and what it cannot decide is left unclear", any(f.status == "unsure" for f in res)
      and all(f.status in ("unsure", "turned over") for f in res if f.item.number == 3), said_s)

print("\n== the registration window ==")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
app = QApplication.instance() or QApplication([])
A.ATLASES[S.NAME] = "Synthetic test atlas, 50 µm"
from fathomscan import atlaswindow as AW  # noqa: E402
AW._settings().setValue("atlas/name", S.NAME)
said = []
QMessageBox.information = staticmethod(lambda *a, **k: (said.append(a[2] if len(a) > 2 else ""), QMessageBox.Ok)[1])
QMessageBox.question = staticmethod(lambda *a, **k: (said.append(a[2] if len(a) > 2 else ""), QMessageBox.Yes)[1])
QMessageBox.warning = staticmethod(lambda *a, **k: (said.append(a[2] if len(a) > 2 else ""), QMessageBox.Ok)[1])
# eight sections, the fourth face down: two neighbors either way to judge it by (FACE_REACH)
WANG = [10.0, 70.0, 150.0, 230.0, 300.0, 40.0, 190.0, 260.0]
WAPS = [2300.0 + 300.0 * k for k in range(8)]
wtruth = [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], rotation_deg=a, mirrored=(k == 3), source="truth")
          for k, (ap, a) in enumerate(zip(WAPS, WANG))]
wdir = TMP / "win" / "area1"
wboxes = S.make_slide(wdir, wtruth, (720, 720), blob=(np.array([3350.0, 2200.0, 7500.0]), 3800.0, 2500.0))
w = AW.AtlasWindow(wdir)
w.show()
app.processEvents()
check("the window offers to find how sections lie and which are face down, both on",
      w.chk_orient.isChecked() and w.chk_faces.isChecked() and w.cmb_face_channel.currentData() == "")
w._ds_python = None                                    # the built-in search, whatever is installed here
w._auto_place()
if w._worker is not None:
    w._worker.wait(600000)
for _ in range(30):
    app.processEvents()


# the window may show the slide turned (sections looking taller than wide): the truth turned with it
werr = [(angle_off(sec.placement.rotation_deg, t.rotation_deg - 90.0 * w.slide.turn),
         abs(sec.placement.ap_um - t.ap_um), sec.placement.mirrored == t.mirrored)
        for sec, t in zip(w.sections, wtruth)]
check("placing: every section stood up (within 3 degrees) and placed (within 0.2 mm), the face-down one turned over",
      len(w.sections) == 8 and all(a < 3.0 and d < 200.0 and m for a, d, m in werr), str(werr))
check("and told: section 4 turned over", any("Turned over (mounted face down): 4." in m for m in said), str(said[-1:]))
check("the list says so", "face down" in w._item_text(w.sections[3]))
w._select(w.sections[1])
before = w.sections[1].placement.plane_points(np.array([[1000.0, 500.0]]))
w.chk_mirror.setChecked(True)
after = w.sections[1].placement.plane_points(np.array([[1000.0, 500.0]]))
check("the face-down box turns a section over: its points mirrored across the midline",
      np.allclose(after, before * np.array([1, 1, -1]) + np.array([0, 0, 2 * MID]), atol=1e-6)
      and w.sections[1].placement.mirrored)
w.chk_mirror.setChecked(False)
said.clear()
pts3 = np.array([[700.0, -300.0]])
was = [s.placement.plane_points(pts3) for s in w.sections]
w._swap_sides()
now = [s.placement.plane_points(pts3) for s in w.sections]
check("swap left and right: every section turned over, asked first",
      said and all(np.allclose(n, b * np.array([1, 1, -1]) + np.array([0, 0, 2 * MID]), atol=1e-6)
                   for n, b in zip(now, was)))
w._swap_sides()
said.clear()
w._check_faces()
if w._worker is not None:
    w._worker.wait(600000)
for _ in range(30):
    app.processEvents()
check("check faces: nothing left the other way round", said and "None lies the other way round" in said[-1],
      str(said[-1:]))
w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print("all passed")
