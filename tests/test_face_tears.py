"""The face-down step's tear cue: a block that tears, tears on one side through its sections, so a torn section
whose tear lies on the other side from the torn sections around it lies the other way up (_tear_faces,
tear_side). No Qt, no atlas files, no DEPTH: the tear sides, the snap's image and the atlas there are stood in for.

  - torn L L R L L R L R L L (slide 3 of the 29 Oct 2026 scan): the three R sections turned over, nothing else
  - two blocks torn on opposite sides: nothing turned (only neighbors vote)
  - a section the images already turned over counts its tear reversed; one they decided against the tears is
    left unsure, not turned; fewer than 3 torn sections, or torn ones too far apart: the faces as they were
  - lone_side / _lone_faces: a section with one cortex left keeps the side the series' left-right cut keeps (the
    plane's front side in the brain's back half, its back side in the front half); kept on the other side ->
    turned over; nothing for a square cut; unsure where the images decided
  - tear_side: a crack and a pushed-out piece on the animal's right -> right; the same image mirrored -> left;
    an untorn section -> none; where the atlas's hemispheres lie apart (bulbs) -> none; where only a cortex lies
    apart from a midbrain spanning the midline -> counted

    python tests/test_face_tears.py
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import fathomscan.atlas as A  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


SIDES = {}
_TEAR_SIDE = A.tear_side


def faces(sides, flips=(), decided=()):
    """Faces as detect_face_down's for sections 1..n torn on `sides` ('L', 'R' or '.' for not torn); those in
    `flips` turned over by the images, those in `decided` decided by them (turned over or kept)."""
    SIDES.clear()
    out = []
    for k, s in enumerate(sides, 1):
        SIDES[k] = {"L": 1, "R": -1}.get(s, 0)
        it = SimpleNamespace(number=k, section=SimpleNamespace(placement=SimpleNamespace(mirrored=False)))
        fl = k in flips
        status = ("turned over" if fl else "kept") if (k in decided or fl) else "unsure"
        out.append(A.Face(it, fl, 6.0 if k in decided or fl else 2.0, status))
    return out


def turned(fs):
    return [f.item.number for f in fs if f.flip]


A.tear_side = lambda it, atlas, channel: SIDES[it.number]

print("slide 3 of the 29 Oct scan, torn L L R L L R L R L L:")
out = A._tear_faces(faces("LLRLLRLRLL"), None, "568")
check("3, 6 and 8 turned over", turned(out) == [3, 6, 8], turned(out))
check("their status 'turned over'", all(out[i].status == "turned over" for i in (2, 5, 7)))
check("the rest as they were", all(out[i].status == "unsure" for i in range(10) if i not in (2, 5, 7)))

print("two blocks torn on opposite sides:")
check("nothing turned", turned(A._tear_faces(faces("LLLLLRRRRR"), None, "568")) == [])
check("nor with untorn sections between", turned(A._tear_faces(faces("LLL..LRRR.RR"), None, "568")) == [])

print("the images' own calls:")
check("a section they turned over counts its tear reversed",
      turned(A._tear_faces(faces("LLLRLLL", flips=(4,)), None, "568")) == [4])
out = A._tear_faces(faces("LLLRLLL", decided=(4,)), None, "568")
check("one they kept against the tears: unsure, not turned", out[3].flip is False and out[3].status == "unsure",
      [(f.item.number, f.flip, f.status) for f in out])
check("fewer than 3 torn: as they were", turned(A._tear_faces(faces("L.R...."), None, "568")) == [])
check("torn sections too far apart do not vote",
      turned(A._tear_faces(faces("L......R......L......L"), None, "568")) == [])
check("no channel: as they were", turned(A._tear_faces(faces("LLRLL"), None, None)) == [])
A.tear_side = _TEAR_SIDE

print("tear_side on a drawn section (20 um pixels; the animal's left on the image's left):")
H, W, UPX = 200, 300, 20.0
yy, xx = np.mgrid[0:H, 0:W]
brain = ((xx - 150) / 120.0) ** 2 + ((yy - 100) / 80.0) ** 2 <= 1.0


def image(tear, rng=np.random.default_rng(1), cortex_apart=False):
    tissue = brain.copy()
    if cortex_apart:
        tissue[:, 75:85] = False
    if tear:                                     # a crack 4 px wide on the right, its piece pushed 15 px out
        piece = brain & (xx > 225)
        tissue &= ~(brain & (xx > 221))
        tissue |= np.roll(piece, 15, axis=1)
    return np.where(tissue, 1000.0, 30.0) + rng.normal(0, 5, (H, W))


def atlas_here(split=False, cortex_apart=False):
    labels = np.where(brain, 100, 0)
    if split:                                    # two pieces: the hemispheres apart
        labels[:, 145:155] = 0
    if cortex_apart:                             # the left cortex apart from a midbrain across the midline
        labels[:, 75:85] = 0
    hemi = np.where(xx < 150, 1, -1)
    return labels, hemi, UPX


class Plane:
    """A placement standing in: the section's x running to the animal's right (-ML), cut `slope` um of AP per um of
    ML, at `ap`."""
    def __init__(self, ap=8000.0, slope=0.0):
        self.ap_um, self.slope, self.mirrored = ap, slope, False

    def plane_points(self, xy):
        xy = np.asarray(xy, float)
        ml = MID - xy[..., 0]
        return np.stack([self.ap_um + self.slope * (ml - MID), np.zeros_like(ml), ml], -1)

    def normal(self):
        n = np.array([1.0, 0.0, -self.slope])
        return n / np.linalg.norm(n)


MID = 5700.0
ATLAS = SimpleNamespace(midline_ml_um=MID, extent_um=np.array([13200.0, 8000.0, 11400.0]))


def item_at(n=1, ap=8000.0, slope=0.0):
    return SimpleNamespace(number=n, slide=SimpleNamespace(um_per_px=UPX),
                           section=SimpleNamespace(placement=Plane(ap, slope), box=(0, 0, H, W)))


item = item_at()
_SNAP, _LABELS, _WIDE = A.snap_image, A.section_labels, A._atlas_ml_wide
state = {}
A.snap_image = lambda view, sec, ch, um=None: (state["img"], UPX)
A.section_labels = lambda slide, sec, atlas, upx, margin_um=0.0: state["atlas"]


def wide_ml(pl, atlas, box_w, box_h):
    """_atlas_ml_wide standing in: the atlas over the whole plane (state["wide"], else the box's own atlas)."""
    labels = state.get("wide")
    labels = state["atlas"][0] if labels is None else labels
    gy, gx = np.nonzero(labels > 0)
    xs = (np.arange(labels.shape[1]) + 0.5) * UPX - labels.shape[1] * UPX / 2.0
    ys = (np.arange(labels.shape[0]) + 0.5) * UPX - labels.shape[0] * UPX / 2.0
    return pl.plane_points(np.stack([xs[gx], ys[gy]], -1))[:, 2] - MID


A._atlas_ml_wide = wide_ml
state.update(img=image(True), atlas=atlas_here())
check("torn on the right -> -1", A.tear_side(item, ATLAS, "568") == -1, A._tear_amounts(item, ATLAS, "568"))
state.update(img=image(True)[:, ::-1])
check("the same section mirrored -> +1", A.tear_side(item, ATLAS, "568") == 1, A._tear_amounts(item, ATLAS, "568"))
state.update(img=image(False))
check("untorn -> 0", A.tear_side(item, ATLAS, "568") == 0, A._tear_amounts(item, ATLAS, "568"))
state.update(img=image(True), atlas=atlas_here(split=True))
check("the atlas's hemispheres apart there -> 0", A.tear_side(item, ATLAS, "568") == 0)
state.update(img=image(True, cortex_apart=True), atlas=atlas_here(cortex_apart=True))
check("a cortex apart from a midbrain across the midline: counted (-1)", A.tear_side(item, ATLAS, "568") == -1,
      A._tear_amounts(item, ATLAS, "568"))

print("one cortex ended (lone_side, _lone_faces; the animal's left on the image's left):")


def lone_image(keep_right=True):
    tissue = brain & ((xx > 80) if keep_right else (xx < 220))
    return np.where(tissue, 1000.0, 30.0) + np.random.default_rng(2).normal(0, 5, (H, W))


def atlas_lone(keep_right=True):
    """The atlas where the cut has passed one cortex's end: it too reaches less far on that side (0.75 of the other)."""
    labels, hemi, upx = atlas_here()
    labels = np.where(brain & ((xx > 60) if keep_right else (xx < 240)), 100, 0)
    return labels, hemi, upx


state.update(img=lone_image(True), atlas=atlas_lone(True))
check("only the right cortex left -> -1", A.lone_side(item, ATLAS, "568") == -1)
state.update(img=lone_image(False), atlas=atlas_lone(False))
check("only the left -> +1", A.lone_side(item, ATLAS, "568") == 1)
state.update(img=image(False), atlas=atlas_here())
check("both cortices -> 0", A.lone_side(item, ATLAS, "568") == 0)
state.update(img=lone_image(True), atlas=atlas_here())
check("a hemisphere lost where the atlas reaches out on both sides -> 0 (damage, not a cortex ended)",
      A.lone_side(item, ATLAS, "568") == 0)
crop_atlas = atlas_here()
crop_atlas = (np.where(xx > 80, crop_atlas[0], 0), crop_atlas[1], crop_atlas[2])
state.update(img=lone_image(True), atlas=crop_atlas, wide=atlas_here()[0])
check("a lone hemisphere's own box (its atlas cut off there), the atlas whole across the plane -> 0",
      A.lone_side(item, ATLAS, "568") == 0)
state.update(wide=None)
check("... the same box with the plane's atlas ended too -> -1", A.lone_side(item, ATLAS, "568") == -1)


def lone_faces(img, ap, slope, status="unsure", atlas=None):
    keep_right = img is right
    state.update(img=img, atlas=atlas if atlas is not None else atlas_lone(keep_right))
    its = [item_at(k, ap, slope) for k in (1, 2, 3)]
    fs = [A.Face(it, False, 2.0, status if k == 1 else "unsure") for k, it in enumerate(its)]
    state["imgs"] = None
    return A._lone_faces(fs, ATLAS, "568")


# the back half, the animal's left (+ML) cut further back: the left cortex ends first, the right is kept
right, left = lone_image(True), lone_image(False)
check("back half, left cut further back: right cortex kept -> as placed",
      turned(lone_faces(right, 10000.0, 0.0055)) == [])
check("left cortex kept -> turned over", turned(lone_faces(left, 10000.0, 0.0055)) == [1, 2, 3])
check("the cut the other way: the left kept is right", turned(lone_faces(left, 10000.0, -0.0055)) == [])
check("the front half: the other way round", turned(lone_faces(right, 3000.0, 0.0055)) == [1, 2, 3])
check("a square cut: nothing said", turned(lone_faces(left, 10000.0, 0.001)) == [])
check("a hemisphere lost (the atlas whole there): nothing said",
      turned(lone_faces(left, 10000.0, 0.0055, atlas=atlas_here())) == [])
out = lone_faces(left, 10000.0, 0.0055, status="kept")
check("one the images kept: unsure, not turned", out[1].flip is False and out[1].status == "unsure",
      [(f.item.number, f.flip, f.status) for f in out])
A.snap_image, A.section_labels, A._atlas_ml_wide = _SNAP, _LABELS, _WIDE

print()
print("FAILED: " + ", ".join(FAILURES) if FAILURES else "all passed")
sys.exit(1 if FAILURES else 0)
