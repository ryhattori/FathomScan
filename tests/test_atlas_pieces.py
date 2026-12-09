"""Sections that came apart on the slide, the way a series' numbers run, and one turn for a series of slides.

With the synthetic atlas of atlas_synthetic.py:

  - a coronal section cut down its midline, one half turned (and, again, turned over) and laid beside the other,
    is found as two pieces and put back together (group_pieces): its frame matches the section as cut
  - two whole sections side by side are left as two
  - the frame reads like a slide: any window of it is the same pixels as the whole; a section in pieces is
    written and read back with its pieces; it is placed and measured like any other
  - a series whose first sections were placed far off follows its numbers the known way (follow_direction):
    the misplaced ones moved onto the line, the series monotonic
  - the registration window: slides of one series opened afresh are all turned the same way (the majority's);
    halves found are joined; Split takes a section apart and Join puts it back together

    python tests/test_atlas_pieces.py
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

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_atlas_pieces_test_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
from fathomscan import atlas as A  # noqa: E402

S.make_atlas(TMP / "brainglobe")
atlas = A.Atlas.load(S.NAME)
BOX = (720, 720)


def write_slide(folder: Path, view: np.ndarray, turn_on_disk: bool = False) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    view = view + rng.normal(0, 15, view.shape).astype(np.float32)
    for ch, gain in (("385", 1.0), ("473", 0.5)):
        data = np.clip(view * gain, 0, 65535)
        if turn_on_disk:
            data = np.rot90(data, 1)
        tifffile.imwrite(str(folder / f"stitched_ch{ch}.tif"), data.astype(np.uint16),
                         resolution=(1e4 / S.UM_PX, 1e4 / S.UM_PX), resolutionunit="CENTIMETER")


def split_slide(folder: Path, ap: float, turn_deg: float, mirror: bool, gap: int = 70) -> np.ndarray:
    """A section cut down its midline: the left half as it is, the right half turned (and mirrored) beside it.
    Returns the section as cut (its image)."""
    truth = A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth")
    img, _drawn, _x = S.draw_section(truth, BOX)
    h, w = img.shape
    left, right = img[:, :w // 2], img[:, w // 2:]
    right = A.rotate_image(right, turn_deg, order=1, cval=S.GLASS)
    if mirror:
        right = right[:, ::-1]
    H = max(left.shape[0], right.shape[0]) + 200
    W = left.shape[1] + gap + right.shape[1] + 200
    view = np.full((H, W), S.GLASS, np.float32)
    view[100:100 + left.shape[0], 100:100 + left.shape[1]] = left
    r0 = 100 + (left.shape[0] - right.shape[0]) // 2
    # the halves' tissue `gap` pixels apart (the turned half's canvas is wider than its tissue)
    lt, rt = np.nonzero(tissue(left).any(0))[0], np.nonzero(tissue(right).any(0))[0]
    c0 = 100 + lt.max() + 1 + gap - rt.min()
    sub = view[max(0, r0):max(0, r0) + right.shape[0], c0:c0 + right.shape[1]]
    view[max(0, r0):max(0, r0) + right.shape[0], c0:c0 + right.shape[1]] = np.maximum(sub, right)
    write_slide(folder, view)
    return img


def shifted_match(a_mask: np.ndarray, b_mask: np.ndarray) -> float:
    """The overlap (intersection over union) of two masks at the shift that lines them up best."""
    H, W = max(a_mask.shape[0], b_mask.shape[0]) * 2, max(a_mask.shape[1], b_mask.shape[1]) * 2
    fa = np.fft.rfft2(a_mask.astype(float), (H, W))
    fb = np.fft.rfft2(b_mask.astype(float), (H, W))
    cc = np.fft.irfft2(fa * np.conj(fb), (H, W))
    dy, dx = np.unravel_index(int(np.argmax(cc)), cc.shape)
    dy, dx = (dy if dy < H // 2 else dy - H), (dx if dx < W // 2 else dx - W)
    big = np.zeros((H * 2, W * 2), bool)
    other = np.zeros_like(big)
    big[H:H + a_mask.shape[0], W:W + a_mask.shape[1]] = a_mask
    other[H + dy:H + dy + b_mask.shape[0], W + dx:W + dx + b_mask.shape[1]] = b_mask
    return float((big & other).sum() / max(1, (big | other).sum()))


def tissue(img: np.ndarray) -> np.ndarray:
    return np.asarray(img) > (S.GLASS + 300.0)


print("== a section in two halves, one turned ==")
for label, turn_deg, mirror in (("turned 37 degrees", 37.0, False), ("turned 200 degrees and face down", 200.0, True)):
    folder = TMP / f"halves_{int(turn_deg)}"
    cut = split_slide(folder, 3000.0, turn_deg, mirror)
    slide = A.Slide.from_folder(folder)
    ov, step = slide.overview("385", 2400)
    found = A.find_sections(ov, step, slide.um_per_px)
    secs = A.group_pieces(slide, found, "385")
    check(f"{label}: found as two pieces, made one section", len(found) == 2 and len(secs) == 1
          and len(secs[0].pieces) == 2, f"found {len(found)}, sections {len(secs)}")
    if len(secs) != 1 or not secs[0].pieces:
        continue
    sec = secs[0]
    pb = sec.pieces[1]
    want = (-turn_deg) % 360.0 if not mirror else turn_deg % 360.0
    off = abs((pb.turn_deg - want + 180.0) % 360.0 - 180.0)
    check(f"{label}: the half turned back (within 3 degrees) and face down only if it was",
          off < 3.0 and pb.mirror == mirror, f"turn {pb.turn_deg:.1f} (want {want:.1f}), mirror {pb.mirror}")
    vs, vsec = A.section_view(slide, sec)
    frame, upx = A.section_image(vs, vsec, "385", S.UM_PX, margin_um=0.0)
    iou = shifted_match(tissue(frame), tissue(cut))
    check(f"{label}: the frame matches the section as cut (tissue overlap {iou:.2f})", iou > 0.9, f"{iou:.3f}")

print("\n== two whole sections side by side ==")
two = [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth") for ap in (2500.0, 3500.0)]
S.make_slide(TMP / "two", two, BOX, gap=40)
slide2 = A.Slide.from_folder(TMP / "two")
ov2, st2 = slide2.overview("385", 2400)
f2 = A.find_sections(ov2, st2, slide2.um_per_px)
check("left as two sections", len(A.group_pieces(slide2, f2, "385")) == 2 == len(f2))

print("\n== the frame as a slide ==")
folder = TMP / "halves_37"
slide = A.Slide.from_folder(folder)
ov, step = slide.overview("385", 2400)
sec = A.group_pieces(slide, A.find_sections(ov, step, slide.um_per_px), "385")[0]
vs, vsec = A.section_view(slide, sec)
H, W = vs.shape
whole = vs.crop("385", 0, H, 0, W, 1)
part = vs.crop("385", 100, 400, 50, 300, 1)
check("any window of it is the same pixels as the whole", np.array_equal(part, whole[100:400, 50:300]))
# several channels at once (crop_many: where each pixel comes from worked out once, bands side by side): the same
# pixels, to the last bit, as each channel's crop
chs2 = list(vs.channels)[:2] if len(vs.channels) > 1 else list(vs.channels) * 2
many = vs.crop_many(chs2, 0, H, 0, W, 1)
check("crop_many: each channel the same as its own crop", all(np.array_equal(many[c], vs.crop(c, 0, H, 0, W, 1))
                                                             for c in chs2))
many4 = vs.crop_many(chs2, 37, H - 11, 5, W - 3, 4)
check("... every 4th pixel of a window too", all(np.array_equal(many4[c], vs.crop(c, 37, H - 11, 5, W - 3, 4))
                                                for c in chs2))
# a marker's signals worked out before the cells are known (signal_map, then signals_at): cell_signals' own
_rc = A.detect_cells(whole, 4.0)
check("signal_map + signals_at: cell_signals to the last bit", len(_rc) > 0 and np.array_equal(
    A.signals_at(A.signal_map(whole), _rc)[0], A.cell_signals(whole, _rc)[0]))
check("its box is the frame, its slide's channels and pixel size the slide's",
      vsec.box == (0, 0, H, W) and vs.channels == slide.channels and vs.um_per_px == slide.um_per_px)
# a frame whose tissue is dim inside (a bright rim, as a cortex's or a bulb's): its cut-out keeps every pixel drawn
# from a piece - found again in the frame, against its one glass level, the threshold fell above the dim tissue
# and only the rim was left (16 Oct 2026: 66 % of this one)
from scipy import ndimage  # noqa: E402
raw = tifffile.imread(str(folder / "stitched_ch385.tif")).astype(np.float32)
inner = ndimage.binary_erosion(ndimage.binary_opening(raw > S.GLASS + 80, iterations=2), iterations=12)
raw[inner] = S.GLASS + 0.15 * (raw[inner] - S.GLASS)
write_slide(TMP / "halves_dim", raw)
dvs, dvsec = A.section_view(A.Slide.from_folder(TMP / "halves_dim"), sec)
dimg, dupx = A.section_image(dvs, dvsec, "385", A.DEPTH_UM, margin_um=0.0, average=True)
drawn = dimg != np.float32(dvs.glass("385"))
dcut, _u = A.section_cutout(dvs, dvsec, "385", A.DEPTH_UM)
dstack, _u = A._section_stack_now(dvs, dvsec, ["385", "473"], A.DEPTH_UM, sub=1)
check("a frame dim inside: its cut-out keeps all its pieces' tissue, for DEPTH and the faces alike",
      drawn.mean() > 0.2 and np.array_equal(dcut > 0, drawn) and np.array_equal(dstack[0] > 0, drawn),
      f"drawn {drawn.mean():.3f}, kept {(dcut > 0).mean():.3f}")
# the same on a slide whose glass reads 0 (inverted brightfield, a background-subtracted image): the threshold is
# found with the 0s, so the dim tissue stays - found among the lit pixels only, it fell inside the tissue and DEPTH
# was given a hemisphere's bright rim (damage benchmark, 28 Oct 2026)
yy, xx = np.mgrid[0:240, 0:240]
rr = np.hypot(yy - 120, xx - 120)
zimg = np.where(rr < 90, np.where(rr > 78, 200.0, 40.0), 0.0) + np.random.default_rng(3).uniform(0, 4, rr.shape) * (rr < 90)
zkeep = A._cutout_mask(zimg.astype(np.float32), 10.0)
check("glass at 0, dim inside: the cut-out keeps the whole section", zkeep is not None
      and zkeep[rr < 88].mean() > 0.99 and zkeep[rr > 96].mean() < 0.01,
      f"kept {zkeep[rr < 88].mean() if zkeep is not None else 0:.3f} of it")
back = A.Section.from_dict(sec.to_dict())
vs2, vsec2 = A.section_view(slide, back)
check("written and read back: the same pieces, the same frame",
      back.pieces == sec.pieces and back.frame == sec.frame
      and np.array_equal(vs2.crop("385", 0, H, 0, W, 4), vs.crop("385", 0, H, 0, W, 4)))
items = A.slide_items(slide, [sec])
check("a series item sees the frame", isinstance(items[0].section, A.SectionInFrame)
      and items[0].section.box == (0, 0, H, W) and A.real_section(items[0].section) is sec)
A.place_items_builtin(items, "385", atlas, "coronal", 100.0)
check("placed like any section (the built-in search: within 0.3 mm of where it was cut)",
      sec.placement is not None and abs(sec.placement.ap_um - 3000.0) < 300.0,
      f"{sec.placement.ap_um if sec.placement else None}")
# a piece set wrongly into the frame (a bulb or a half DEPTH read off): fitted to the atlas's brain, it goes back
# where the brain is, and the section's tissue covers the brain as well as before (fit_pieces_to_atlas)
fsec = A.Section.from_dict(sec.to_dict())
fit_item = A.slide_items(slide, [fsec])[0]
fit_item.section.placement = A.Placement.from_dict(sec.placement.to_dict())
right = A.real_section(fit_item.section).pieces
good_dice = A._arrangement_dice(fit_item, atlas)
k1 = 1 if right[1].area_mm2 <= right[0].area_mm2 else 0
t15 = np.radians(15.0)
R15 = np.array([[np.cos(t15), -np.sin(t15)], [np.sin(t15), np.cos(t15)]])
c1 = np.array([right[k1].at[1], right[k1].at[0]])
off_px = 500.0 / slide.um_per_px
bad = [A.Piece.from_dict(q.to_dict()) for q in right]
bad[k1] = A.moved_piece(bad[k1], R15, c1 - R15 @ c1 + np.array([off_px, 0.6 * off_px]))
fsec.pieces, fsec.frame = bad, fsec.frame
fit_item.slide, fit_item.section = A.section_view(slide, fsec)
bad_dice = A._arrangement_dice(fit_item, atlas)
moved_ = A.fit_pieces_to_atlas(fit_item, atlas)
fit_dice = A._arrangement_dice(fit_item, atlas)
check("a piece set 0.5 mm and 15 degrees off, fitted to the atlas's brain: the section covers it as before",
      moved_ is not None and bad_dice < good_dice - 0.05 and fit_dice > good_dice - 0.02,
      f"Dice right {good_dice:.3f}, off {bad_dice:.3f}, fitted {fit_dice:.3f}")
# a piece with several cuts (one of several islands in its box) written and read back
pc = A.Piece((0, 0, 300, 400), cut=((150.0, 200.0, 0.0, -1.0), (100.0, 50.0, 1.0, 0.0)))
check("a piece with several cuts: written and read back the same",
      A.Piece.from_dict(pc.to_dict()) == pc and A.cut_lines(pc.cut) == list(pc.cut)
      and A.cut_lines(A.Piece((0, 0, 1, 1), cut=(1.0, 2.0, 0.0, 1.0)).cut) == [(1.0, 2.0, 0.0, 1.0)])
# a box holding two islands of tissue (the two halves, apart): each made a piece of its own, the same tissue shown
whole_box = A._union_box(p.box for p in A.real_section(fit_item.section).pieces)
isl = A.Section(1, whole_box, sum(p.area_mm2 for p in right))
isl_item = A.slide_items(slide, [isl])[0]
one_piece = A.PiecedSlide(slide, A.Section(1, whole_box, isl.area_mm2, pieces=[A.Piece(
    whole_box, at=((whole_box[2] - whole_box[0]) / 2.0, (whole_box[3] - whole_box[1]) / 2.0))],
    frame=(whole_box[2] - whole_box[0], whole_box[3] - whole_box[1])))
drawn0 = A._frame_cover(one_piece, A.FIT_UM)[0].any(0).sum()
was_ = A.split_islands(isl_item)
drawn1 = A._frame_cover(isl_item.slide, A.FIT_UM)[0].any(0).sum() if was_ is not None else 0
check("a box of two islands: each a piece of its own cells, none of its tissue lost, none shared",
      was_ is not None and len(isl.pieces) == 2 and all(p.own is not None and p.cut is None for p in isl.pieces)
      and not (A.own_mask(isl.pieces[0].own) & A.own_mask(isl.pieces[1].own)).any()
      and A.Piece.from_dict(isl.pieces[0].to_dict()) == isl.pieces[0]
      and abs(int(drawn1) - int(drawn0)) <= 0.02 * drawn0, f"{len(isl.pieces)} pieces, drawn {drawn0} -> {drawn1}")
rows = A.measure_items(items, atlas, A.MeasureOptions(channels=("385",), intensity=("mean", "median")))
check("and measured: its regions' areas add up to its tissue",
      rows and abs(sum(r["area_mm2"] for r in rows) - tissue(frame).sum() * (S.UM_PX / 1000.0) ** 2)
      < 0.15 * tissue(frame).sum() * (S.UM_PX / 1000.0) ** 2, f"{len(rows)} rows")

print("\n== a series that follows its numbers the known way ==")
nums = np.arange(1, 21)
ap_true = 2000.0 + 100.0 * nums
fake = []
for n, ap in zip(nums, ap_true):
    sec_ = A.Section(int(n), (0, 0, 10, 10))
    sec_.placement = A.Placement(float(ap + (5000.0 if n <= 4 else np.random.default_rng(n).normal(0, 20))),
                                 2500.0, 3500.0, rotation_deg=3.0)
    fake.append(A.Item(None, sec_, int(n)))
moved = A.follow_direction(fake, +1)
got = np.array([it.section.placement.ap_um for it in fake])
check("the four misplaced first sections moved back onto the series (within 0.1 mm)",
      np.abs(got[:4] - ap_true[:4]).max() < 100.0, str(np.round(got[:4])))
check("the series monotonic in its numbers, the rest left within 50 um, turns kept",
      np.all(np.diff(got) >= 0) and np.abs(got[4:] - ap_true[4:]).max() < 50.0
      and all(it.section.placement.rotation_deg == 3.0 for it in fake), f"moved {moved}")
rev = []
for n, ap in zip(nums, ap_true):
    sec_ = A.Section(int(n), (0, 0, 10, 10))
    sec_.placement = A.Placement(float(ap), 2500.0, 3500.0)
    rev.append(A.Item(None, sec_, int(n)))
A.follow_direction(rev, -1, spacing_um=100.0)
got = np.array([it.section.placement.ap_um for it in rev])
check("told the other way, with its spacing: made to run that way", np.all(np.diff(got) <= 0))

print("\n== the registration window ==")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
app = QApplication.instance() or QApplication([])
A.ATLASES[S.NAME] = "Synthetic test atlas, 50 µm"
from fathomscan import atlaswindow as AW  # noqa: E402
AW._settings().setValue("atlas/name", S.NAME)
AW._settings().remove("atlas/turn")
said = []
QMessageBox.information = staticmethod(lambda *a, **k: (said.append(a[2] if len(a) > 2 else ""), QMessageBox.Ok)[1])
QMessageBox.question = staticmethod(lambda *a, **k: (said.append(a[2] if len(a) > 2 else ""), QMessageBox.Yes)[1])
QMessageBox.warning = staticmethod(lambda *a, **k: (said.append(a[2] if len(a) > 2 else ""), QMessageBox.Ok)[1])
# three slides of one series: two laid out as usual, and one of a section in halves - by itself it looks as if it
# stood on end (each half taller than wide)
ser = TMP / "series"
S.make_slide(ser / "s1", [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth") for ap in (2500.0, 3000.0)], BOX)
S.make_slide(ser / "s2", [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth") for ap in (3500.0, 4000.0)], BOX)
split_slide(ser / "s3", 4500.0, 37.0, False)
A.save_series(ser / "s1" / A.SERIES_FILE, [ser / "s1", ser / "s2", ser / "s3"], {"plane": "coronal"})
w = AW.AtlasWindow(ser / "s1")
w.show()
app.processEvents()
turns = [e.slide.turn for e in w.entries]
check("slides of one series opened afresh are turned alike (as most would be)", turns == [0, 0, 0], str(turns))
e3 = w.entries[2]
check("the halves on the third slide found as one section of two pieces",
      len(e3.sections) == 1 and len(e3.sections[0].pieces) == 2, str([len(s.pieces) for s in e3.sections]))
w._select_entry(e3)
app.processEvents()
w._split_selected()
check("Split: two sections again", len(w.sections) == 2 and not any(s.pieces for s in w.sections))
for i in range(w.list.count()):
    w.list.item(i).setSelected(True)
w._join_selected()
check("Join: one section of two pieces, matched again",
      len(w.sections) == 1 and len(w.sections[0].pieces) == 2 and "matched" in w.sections[0].note,
      w.sections[0].note if w.sections else "")
check("the list says it is in pieces", "2 pieces" in w._item_text(w.sections[0]))
w.wait_drawn()
check("the window draws it from its frame", w._sec_cache is not None
      and w._sec_cache[1].shape[0] * w._sec_cache[2] > 0.9 * w.sections[0].frame[0] * S.UM_PX)
check("the numbers' direction is offered, named for the plane",
      [w.cmb_direction.itemData(i) for i in range(w.cmb_direction.count())] == [0, 1, -1]
      and "anterior" in w.cmb_direction.itemText(1))
w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print("all passed")
