"""The face-down step's second cue: a section is not turned over where its own DEPTH reading's cutting tilt says it
lies as the rest of its series (_tilt_vetoed, _own_tilt). No Qt and no DEPTH: the readings are put in the store.

  - a series cut with a tilt: the section whose own tilt has the series' sign is left unsure, not turned over;
    the one whose tilt has the opposite sign is turned over; nothing else changes
  - a placement already turned over counts its tilt reversed
  - no reading, a series too short, one cut with no tilt, or tilt_sd 0: the faces as they were

    python tests/test_face_tilt.py
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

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


def series(tilts, flips, mirrored=()):
    """Faces as detect_face_down's, its sections' readings in the store (None: no reading)."""
    A._DEPTH_READINGS.clear()
    faces = []
    for k, (t, fl) in enumerate(zip(tilts, flips), 1):
        it = SimpleNamespace(number=k, section=SimpleNamespace(placement=SimpleNamespace(mirrored=k in mirrored)))
        if t is not None:
            A._DEPTH_READINGS[f"key{k}"] = ({"plane": {"ap_c": 0.0, "ml_tilt": t, "dv_tilt": 0.0}}, 10.0)
        faces.append(A.Face(it, fl, 6.0 if fl else 1.0, "turned over" if fl else "kept"))
    return faces


A.depth_reading_key = lambda it, channel: f"key{it.number}"
A._depth_cache_file = lambda it, channel, key: Path(__file__).parent / "no such reading.pkl"


def said(faces):
    return [(f.item.number, f.flip, f.status) for f in faces]


print("a series cut 2 degrees to one side, sections 3 and 6 thought face down:")
tilts = [2.1, 1.8, 2.3, 2.0, 1.9, -2.2, 2.2, 1.7]
faces = series(tilts, [False, False, True, False, False, True, False, False])
out = A._tilt_vetoed(faces, "ch", 1.0)
check("section 3 (its tilt the series') left unsure", out[2].flip is False and out[2].status == "unsure", said(out))
check("section 6 (its tilt reversed) turned over", out[5].flip is True and out[5].status == "turned over", said(out))
check("the rest as they were", [said([f]) for i, f in enumerate(out) if i not in (2, 5)]
      == [said([f]) for i, f in enumerate(faces) if i not in (2, 5)])
check("the evidence kept", out[2].evidence == faces[2].evidence)

print("section 3 already turned over (its placement mirrored): its tilt counts reversed")
faces = series([2.1, 1.8, -2.3, 2.0, 1.9, -2.2, 2.2, 1.7], [False, False, True, False, False, True, False, False],
               mirrored={3})
out = A._tilt_vetoed(faces, "ch", 1.0)
check("section 3 left unsure, 6 turned over", said(out)[2] == (3, False, "unsure") and out[5].flip, said(out))

print("nothing to go by:")
flips = [False, False, True, False, False, True, False, False]
check("tilt_sd 0", said(A._tilt_vetoed(series(tilts, flips), "ch", 0.0)) == said(series(tilts, flips)))
check("no channel", said(A._tilt_vetoed(series(tilts, flips), None, 1.0)) == said(series(tilts, flips)))
check("no readings", said(A._tilt_vetoed(series([None] * 8, flips), "ch", 1.0)) == said(series([None] * 8, flips)))
check("a reading missing: that section as it was",
      said(A._tilt_vetoed(series([2.1, 1.8, None, 2.0, 1.9, -2.2, 2.2, 1.7], flips), "ch", 1.0))[2]
      == (3, True, "turned over"))
check("two readings only", said(A._tilt_vetoed(series([2.0, 2.0], [False, True]), "ch", 1.0))
      == [(1, False, "kept"), (2, True, "turned over")])
check("a series cut with no tilt (median 0)",
      said(A._tilt_vetoed(series([0.0, 0.0, 0.1, 0.0, -0.1], [False, True, False, False, False]), "ch", 1.0))[1]
      == (2, True, "turned over"))
check("a tilt within the spread: turned over still (never more turned, only fewer)",
      said(A._tilt_vetoed(series([0.4, 0.2, 0.3, 0.5, 0.2], [False, False, True, False, False]), "ch", 1.0))[2]
      == (3, True, "turned over"))
A._DEPTH_READINGS.clear()

print()
print("FAILED: " + ", ".join(FAILURES) if FAILURES else "all passed")
sys.exit(1 if FAILURES else 0)
