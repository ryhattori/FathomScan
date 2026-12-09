"""The bracket must not accept a peak that sits on its own window edge.

`sweep()` gates on CONTRAST alone: a window catching the rising flank of a
peak returns moved=True with at_edge=True and merely appends a note to the
detail. On 2026-08-21 the hunt accepted such a flank on its first window
(best sample last, "interpolated peak at 21761.3 um (+100.0 um from the
start)"), stopped searching, and stored a reference far enough off that the
scan's laser then failed to lock at all and the run aborted.

So: at_edge means "the peak is past this window", and since the windows are
contiguous the next one out holds it. A flank is kept only as a last resort.

    python tests/test_coarse_accept.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from fathomscan.finefocus import FineFocusResult  # noqa: E402
from fathomscan.gui import COARSE_SPAN_UM, COARSE_STEPS, MainWindow  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class Info:
    focus_limits_um = (0.0, 50_000.0)


class FakeScope:
    """Records where the hunt looked, and serves a synthetic specimen."""

    info = Info()

    def __init__(self, specimen_z, window=200.0):
        self.specimen_z = specimen_z
        self.window = window
        self.visited = []
        self.hunted = []
        self.z = 0.0

    def move_focus(self, z, wait=True):
        self.z = float(z)

    def set_autofocus_reference(self, band):
        return f"reference {self.z:.1f} um, band {band:.0f} um"

    def all_leds_off(self):
        pass

    def position_um(self):
        return (0.0, 0.0, self.z)

    def close(self):
        pass

    def sweep_at(self, centre):
        """What sweep() would return for a window centered here.

        at_edge is modeled the way the real sweep computes it: the best
        SAMPLE is the first or last of COARSE_STEPS across the span, so a peak
        within (half - one sample step) of the center is bracketed and one
        beyond that is a flank.
        """
        self.visited.append(centre)
        half = self.window / 2.0
        sample = self.window / (COARSE_STEPS - 1)
        d = self.specimen_z - centre
        if abs(d) > half + sample:
            return FineFocusResult(start_z=centre, best_z=centre, scores=[],
                                   moved=False, empty=True,
                                   detail="nothing to focus on in this field")
        if abs(d) <= half - sample:                      # bracketed
            return FineFocusResult(start_z=centre, best_z=self.specimen_z,
                                   moved=True, at_edge=False, contrast=1.8,
                                   scores=[1.0, 1.8, 1.0], detail="peak")
        return FineFocusResult(start_z=centre,           # rising flank only
                               best_z=centre + half * (1 if d > 0 else -1),
                               moved=True, at_edge=True, contrast=1.32,
                               scores=[1.0, 1.1, 1.32], detail="edge peak")


def run_hunt(window, specimen_offset, glass_z=21726.0):
    """Drive the real _do_auto_focus bracket loop against the fake sweep."""
    for _n in ("warning", "information", "question", "critical"):
        setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
    w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    scope = FakeScope(glass_z + specimen_offset, window)
    w.scope = scope
    def fine(spec, params):
        # Only the HUNT's windows count as hunting. The refining and polish
        # passes carry a span too (40 um for the polish, since 2026-08-23),
        # so "has a span" no longer identifies a hunt window - the coarse
        # span does.
        if params.get("span_um") == COARSE_SPAN_UM:
            scope.hunted.append(scope.z)
        return scope.sweep_at(scope.z)
    w._do_fine_focus = fine
    w._do_go_to_glass = lambda anchor_z=None: (True, "", glass_z, glass_z, True)
    w.camera = object()
    try:
        result = w._do_auto_focus(object(), {}, 500.0)
    finally:
        w.scope = None
        w.camera = None
        w.close()
    return result, scope


def test_flank_is_not_accepted():
    print("a peak on the window edge does not end the hunt")
    # Reproduce 2026-08-21: specimen +59 um from the lock, so the first
    # window (-65) catches only its flank.
    result, scope = run_hunt(200.0, +59.0)
    coarse = result["coarse"]
    check("the hunt did not stop on the first window",
          len(scope.hunted) > 1, f"hunted {scope.hunted}")
    check("a coarse result was still produced", coarse is not None)
    if coarse is not None:
        check("and it is a bracketed peak, not an edge one",
              not coarse.at_edge, f"at_edge={coarse.at_edge}")


def test_bracketed_peak_stops_immediately():
    print("a properly bracketed peak ends the hunt at once")
    result, scope = run_hunt(200.0, -65.0)          # dead center of window 1
    check("stopped on the first window", len(scope.hunted) == 1,
          f"hunted {scope.hunted}")
    check("reported moved", result["coarse"] is not None
          and result["coarse"].moved)
    check("not flagged at_edge", result["coarse"] is not None
          and not result["coarse"].at_edge)


def test_laser_miss_still_focuses():
    """A failed coverslip lock must not end Auto focus.

    The laser's ability to see the glass is field-dependent - on 2026-08-21 one
    run failed at r000_c000 and locked cleanly at r011_c003 - and the SCAN
    already handles that by focusing from the image alone. The button used to
    give up instead, which is why it could not find focus on a slide the scan
    was focusing perfectly.
    """
    print("a failed coverslip lock falls back to the image")
    for _n in ("warning", "information", "question", "critical"):
        setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
    w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    start = 21720.0
    scope = FakeScope(start + 30.0, 200.0)
    scope.z = start
    w.scope = scope
    w.camera = object()

    def fine(spec, params):
        if "span_um" in params:
            scope.hunted.append(scope.z)
        return scope.sweep_at(scope.z)
    w._do_fine_focus = fine
    # The laser found nothing: ok=False, glass_z is NaN, as the real one gives.
    w._do_go_to_glass = lambda anchor_z=None: (False, "Limit Error (FE)", start,
                                 float("nan"), False)
    try:
        result = w._do_auto_focus(object(), {}, 500.0)
    finally:
        w.scope = None
        w.camera = None
        w.close()

    check("it still hunted", len(scope.hunted) >= 1, f"{scope.hunted}")
    check("it hunted around the CURRENT height, not a NaN lock",
          all(abs(z - start) < 1500 for z in scope.hunted), f"{scope.hunted}")
    check("it found the specimen", result["coarse"] is not None)
    check("and stored a reference anyway", result["reference"] is not None)
    check("origin recorded for reporting", "origin" in result
          and result["origin"] == start, f"{result.get('origin')}")


def test_flank_is_the_fallback_when_nothing_better_exists():
    print("a flank is used only when no bracketed peak is found anywhere")
    # Put the specimen far outside the searched band so every window that
    # sees anything sees only a flank.
    result, scope = run_hunt(200.0, +100000.0)
    check("hunt ran to exhaustion", len(scope.hunted) >= 5,
          f"hunted {len(scope.hunted)}")
    check("no bracketed peak claimed", result["coarse"] is None
          or result["coarse"].at_edge)


def main():
    app = QApplication.instance() or QApplication([])
    test_flank_is_not_accepted()
    test_bracketed_peak_stops_immediately()
    test_laser_miss_still_focuses()
    test_flank_is_the_fallback_when_nothing_better_exists()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("all coarse-accept checks passed")
    del app
    return 0


if __name__ == "__main__":
    sys.exit(main())
