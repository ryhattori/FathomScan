"""The checks of a placed series against itself and against the atlas, and the flaps grouped with their sections.
No Qt and no DEPTH: sections, placements and masks made here.

  - _out_of_line: a section turned upside down against its neighbors is out of line, as is a whole one set 2 mm off
    the midline its neighbors share; a piece's own turn counts with its frame's; a lone half (half the
    neighbors' size) off the midline is not; a series too short is not judged
  - _inside_atlas: a section set in front of the atlas's brain is moved to the first plane holding enough of it,
    one behind the last plane to the last; one inside is not moved
  - _join_flaps: a curved piece beside a larger section joins it; a round one does not, nor a curved one that is a
    section of its own size, nor one too far, nor one the size of the slide's usual section
  - _flap_masks with islands: a piece lying apart is the flap; without islands, none; a crack closed at both
    ends under the surface gives the cortex beyond it, a ventricle deep inside does not
  - _out_of_line on a section with a flap swung out to one side: judged by its body's middle and its box's; off by
    one alone, a neighbor's pose is kept only where it fits better (_out_of_line_lean)
  - _beside_larger: two crescents side by side, each beside a larger section, are both flaps (not halves of one)
  - _poor_fits: a section fitting the atlas far worse than its neighbors is found; one a little worse is not

    python tests/test_atlas_series_checks.py
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402

import fathomscan.atlas as A  # noqa: E402

FAILURES = []
MID = 5700.0


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def item(k, rot=0.0, ml=MID, area=20.0, pieces=(), ap=None):
    sec = A.Section(k, (0, 0, 1000, 1000), area, pieces=list(pieces))
    sec.placement = A.Placement(ap if ap is not None else 150.0 * k, 4000.0, ml, rotation_deg=rot)
    return SimpleNamespace(number=k, section=sec)


def line(items):
    return A._out_of_line(items, [({}, None)] * len(items), MID)


def out_of_line():
    print("\n== out of line ==")
    rots = [5, -3, 2, 178, 0, -4, 3]
    got = line([item(k, r) for k, r in enumerate(rots, 1)])
    check("the section turned 178 deg is out of line, no other", set(got) == {3}, str(got))
    got = line([item(k, ml=MID + (2000 if k == 4 else 100 * (-1) ** k)) for k in range(1, 8)])
    check("a whole section 2 mm off the midline is out of line", set(got) == {3}, str(got))
    got = line([item(k, ml=MID + (2000 if k == 4 else 0), area=9.0 if k == 4 else 20.0) for k in range(1, 8)])
    check("a half (half the neighbors' size) off the midline is not", not got, str(got))
    turned = [A.Piece((0, 0, 10, 10), turn_deg=180.0, area_mm2=20.0)]
    got = line([item(k, 0.0, pieces=turned if k == 4 else ()) for k in range(1, 8)])
    check("a piece's own turn counts with its frame's", set(got) == {3}, str(got))
    got = line([item(k, 180.0 if k == 2 else 0.0) for k in range(1, 4)])
    check("a series too short is not judged", not got, str(got))
    # a medulla in the left of its box, a cerebellar flap swung out to its right: the box's middle 1.2 mm off
    body = A.Piece((0, 0, 600, 600), at=(500.0, 300.0), area_mm2=16.0)
    flap = A.Piece((0, 0, 400, 150), at=(500.0, 925.0), area_mm2=5.0)
    its = [item(k, ml=MID + (1200.0 if k == 4 else 0.0), area=21.0 if k == 4 else 20.0,
                pieces=[body, flap] if k == 4 else ()) for k in range(1, 8)]
    its[3].section.frame = (1000, 1000)
    its[3].section.placement.ml_um = MID + 200.0                # the box's middle: 200 um right of the body's
    for it in its:
        it.slide = SimpleNamespace(um_per_px=1.0)
    got = line(its)
    check("a section with a flap to one side, its body on the midline: not out of line", not got, str(got))
    its[3].section.placement.ml_um = MID + 1400.0              # its body 1.2 mm off
    got = line(its)
    check("... its body 1.2 mm off: out of line", set(got) == {3}, str(got))
    lean = {k: A._out_of_line_lean(why) for k, why in got.items()}
    check("... and a neighbor's pose may fit a little worse", lean.get(3) == A.OUT_OF_LINE_MARGIN, str(lean))
    its[3].section.placement.ml_um = MID + 1150.0              # its box 1.15 mm off, its body 0.95 mm
    got = line(its)
    check("its box alone off the midline: out of line, by its box alone", "box alone" in got.get(3, ""), str(got))
    check("... a neighbor's pose must fit better", A._out_of_line_lean(got.get(3, "")) == -A.FIT_NEIGHBOUR_GAIN)
    its[3].section.placement.ml_um = MID - 900.0               # its body 1.1 mm off, its box 0.9 mm
    got = line(its)
    check("its body alone off the midline: by its body alone", "body alone" in got.get(3, ""), str(got))
    check("a section turned: a neighbor's pose may fit worse by the turn's margin",
          A._out_of_line_lean("turned 170 deg from its neighbors") == A.OUT_OF_LINE_TURN_MARGIN)


def poor_fits():
    print("\n== poor fits ==")
    its = [item(k) for k in range(1, 9)]
    dice = {1: 0.85, 2: 0.86, 3: 0.84, 4: 0.62, 5: 0.85, 6: 0.80, 7: 0.86, 8: 0.85}
    real = A._arrangement_dice
    A._arrangement_dice = lambda it, atlas, straddle=False, kinds=None: dice[it.number]
    try:
        got = A._poor_fits(its, [({}, None)] * len(its), None, {})
    finally:
        A._arrangement_dice = real
    check("the section fitting 0.62 among 0.85s is found, the one at 0.80 not", set(got) == {3}, str(got))


class Brain:
    """An atlas of 100 planes 20 um apart, its brain growing from nothing at the front to 20 mm2 by plane 10."""
    resolution = (20.0, 20.0, 20.0)

    def __init__(self):
        ann = np.zeros((100, 300, 300), np.int32)
        for k in range(1, 100):
            side = int(min(k, 10) / 10.0 * 223)                 # 223 x 223 voxels of 20 um: 19.9 mm2
            ann[k, :side, :side] = 1
        self.annotation = ann


def inside_atlas():
    print("\n== inside the atlas ==")
    brain = Brain()
    its = [item(1, ap=-180.0, area=10.0), item(2, ap=600.0, area=10.0), item(3, ap=2500.0, area=10.0)]
    for it in its:
        it.section.placement.scale_x = it.section.placement.scale_y = 1.2
    A._inside_atlas(its, brain)
    # 0.6 x 10 mm2 x 1.44 = 8.6 mm2 of brain: plane 7 (9.8 mm2) is the first that holds it
    check("in front of the brain: moved to the first plane holding enough",
          abs(its[0].section.placement.ap_um - 140.0) < 1e-6, str(its[0].section.placement.ap_um))
    check("a note says so", "inside the atlas" in its[0].section.note, its[0].section.note)
    check("inside it: not moved", its[1].section.placement.ap_um == 600.0)
    check("behind the last plane: moved to it", its[2].section.placement.ap_um == 99 * 20.0,
          str(its[2].section.placement.ap_um))


def disc(h, w, r):
    yy, xx = np.mgrid[:h, :w]
    return (yy - h / 2) ** 2 + (xx - w / 2) ** 2 <= r * r


def crescent(h, w):
    yy, xx = np.mgrid[:h, :w]
    outer = (yy - h / 2) ** 2 + (xx - w) ** 2 <= (0.95 * w) ** 2
    inner = (yy - h / 2) ** 2 + (xx - 1.3 * w) ** 2 <= (0.95 * w) ** 2
    return outer & ~inner


def flaps():
    print("\n== flaps ==")
    um = 2.0                                                    # um per slide pixel; masks at 1 pixel = 1 slide px

    def sec(box, area):
        return A.Section(0, box, area)
    body = sec((0, 3000, 3000, 6000), 30.0)
    flap = sec((200, 1800, 2800, 2700), 6.0)                    # 300 px = 600 um to the body's left
    other = sec((0, 9000, 3000, 12000), 30.0)
    far = sec((200, 7400, 2800, 8300), 6.0)                     # 700 px = 1.4 mm from both
    masks = {0: disc(300, 300, 140), 1: crescent(260, 90), 2: disc(300, 300, 140), 3: crescent(260, 90)}
    secs = [body, flap, other, far]
    groups = [[0], [1], [2], [3]]
    A._join_flaps(secs, groups, masks, um)
    check("the curved piece beside the body joins it", [0, 1] in groups, str(groups))
    check("the one too far stays a section of its own", [3] in groups, str(groups))
    masks_round = dict(masks)
    masks_round[1] = disc(260, 90, 40)
    groups = [[0], [1], [2], [3]]
    A._join_flaps(secs, groups, masks_round, um)
    check("a round piece beside it does not join", [1] in groups and [0] in groups, str(groups))
    same = [body, sec((200, 1800, 2800, 2700), 25.0), other, far]
    groups = [[0], [1], [2], [3]]
    A._join_flaps(same, groups, masks, um)
    check("a curved one nearly as large as the body is a section of its own", [1] in groups, str(groups))
    # two crescents side by side between two bodies, each 400 um from its own: flaps of those two, not halves
    left, right = sec((200, 3200, 2800, 4100), 6.0), sec((200, 4300, 2800, 5200), 6.0)
    pair = [sec((0, 0, 3000, 3000), 30.0), left, right, sec((0, 5400, 3000, 8400), 30.0)]
    m2 = {0: disc(300, 300, 140), 1: crescent(260, 90), 2: crescent(260, 90), 3: disc(300, 300, 140)}
    check("two crescents side by side, each beside a larger section: both flaps",
          A._beside_larger(pair, m2, um) == {1, 2}, str(A._beside_larger(pair, m2, um)))
    m2[1] = m2[2] = disc(260, 90, 40)
    check("... round pieces there: neither", not A._beside_larger(pair, m2, um))


def flap_masks():
    print("\n== flap masks ==")
    t = np.zeros((200, 300), bool)
    t[20:180, 20:200] = disc(160, 180, 78)
    t[30:170, 230:290] = True                                   # 60 x 140 cells of 20 um: 3.4 mm2, apart
    got = A._flap_masks(t, 20.0, islands=True)
    check("islands: the piece lying apart is the flap", got is not None and bool(got[1][100, 260])
          and not got[1][100, 100], "none" if got is None else "")
    check("without islands: no flap", A._flap_masks(t, 20.0) is None)
    # a brain 6 x 4 mm (20 um cells), a crack closed at both ends 1 mm under its right side, 3 mm long; and a hole
    # 1.2 mm long deep in its middle (a ventricle)
    yy, xx = np.mgrid[:240, :340]
    brain = ((yy - 120) / 100.0) ** 2 + ((xx - 170) / 150.0) ** 2 <= 1.0
    crack = (np.abs(np.hypot((yy - 120) / 100.0, (xx - 170) / 150.0) - 0.72) < 0.03) & (xx > 250) & (np.abs(yy - 120) < 75)
    got = A._flap_masks(brain, 20.0, holes=crack)
    check("a crack closed at both ends under the surface: the cortex beyond it the flap",
          got is not None and bool(got[1][120, 305]) and not got[1][120, 170] and bool(got[2][120, 278]),
          "none" if got is None else f"flap {int(got[1].sum())} cells")
    vent = (np.abs(xx - 170) < 4) & (np.abs(yy - 120) < 30)
    check("a hole deep inside (a ventricle): no flap", A._flap_masks(brain, 20.0, holes=vent) is None)


out_of_line()
inside_atlas()
flaps()
flap_masks()
poor_fits()
if FAILURES:
    print(f"\nFAILED: {len(FAILURES)}")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print("\nall passed")
