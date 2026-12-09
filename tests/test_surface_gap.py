"""Recovering from a lock on the wrong glass surface.

The stack offers the laser two reflections about a millimeter apart and the
specimen sits just above the lower one. If the lock takes the wrong one, the
specimen is a millimeter from where the hunt looks - and crossing that with
image windows costs ~22 s where re-aiming the lock costs ~4.

The separation is slide plus coverslip, so it changes with the consumables:
it is LEARNED from what the instrument sees, seeded with the 1.26 mm measured
on 2026-08-23 so the recovery works before it has learned anything.

    python tests/test_surface_gap.py
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import SURFACE_GAP_SEED_UM, MainWindow  # noqa: E402

# A widget cannot exist without one of these; building MainWindow first
# takes the whole process down with 0xC0000409 and no output at all.
_APP = QApplication.instance() or QApplication([])

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class StubScope:
    """Two glass surfaces; a lock succeeds only near one of them."""

    def __init__(self, surfaces, tolerance=250.0, limits=(0.0, 25000.0)):
        self.surfaces = list(surfaces)
        self.tolerance = tolerance
        self.z = surfaces[0]
        self.asked = []
        self.info = type("I", (), {"focus_limits_um": limits})()

    def position_um(self):
        return (0.0, 0.0, self.z)

    def lock_from_below(self, anchor_z=None):
        self.asked.append(anchor_z)
        near = min(self.surfaces, key=lambda s: abs(s - anchor_z))
        if abs(near - anchor_z) > self.tolerance:
            return (False, f"nothing within {self.tolerance:.0f} um")
        self.z = near
        return (True, f"locked {near:.1f}")


# ONE window for the whole file: building several in a single process
# crashed the Qt runtime outright (0xC0000409, no output at all). Reset its
# memory between cases instead.
_W = MainWindow(restore=False, auto_camera=False, auto_stage=False)


def window():
    _W._surface_gap_log().clear()
    _W.scope = None
    return _W


print("== the remembered separation ==")
w = window()
check("with nothing observed, the seed stands",
      w._surface_gap() == SURFACE_GAP_SEED_UM, str(w._surface_gap()))
for g in (1180.0, 1260.0, 1310.0):
    w._note_surface_gap(g)
check("once observed, the median of what was seen is used",
      w._surface_gap() == 1260.0, str(w._surface_gap()))
check("the sign does not matter - it is a separation",
      (w._note_surface_gap(-1240.0) or w._surface_gap()) > 0)

w = window()
w._note_surface_gap(12.0)
check("a few micrometers is the same surface twice, not a gap",
      w._surface_gap() == SURFACE_GAP_SEED_UM, str(w._surface_gap()))
w._note_surface_gap(9000.0)
check("and 9 mm is not a microscope slide",
      w._surface_gap() == SURFACE_GAP_SEED_UM, str(w._surface_gap()))

print("")
print("== re-aiming the lock at the other surface ==")
LOW, HIGH = 21589.0, 22849.0          # the pair measured on 2026-08-23
w = window()
w.scope = StubScope([LOW, HIGH])
w.scope.z = HIGH                      # the lock took the WRONG one
got = w._relock_other_surface(HIGH)
check("it finds the other surface", got is not None and abs(got - LOW) < 1e-6,
      str(got))
check("it aimed a gap away from the first lock",
      w.scope.asked and abs(w.scope.asked[0] - (HIGH - SURFACE_GAP_SEED_UM)) < 1e-6,
      str(w.scope.asked))
check("and it LEARNED the separation it just measured",
      abs(w._surface_gap() - (HIGH - LOW)) < 1e-6, str(w._surface_gap()))

w = window()
w.scope = StubScope([LOW, HIGH])
w.scope.z = LOW                       # locked the lower one; other is above
got = w._relock_other_surface(LOW)
check("it works upward too, when the other surface is above",
      got is not None and abs(got - HIGH) < 1e-6, str(got))

w = window()
w.scope = StubScope([LOW])            # a single surface: nothing to move to
check("with only one surface it reports failure rather than inventing one",
      w._relock_other_surface(LOW) is None)

w = window()
w.scope = StubScope([LOW, HIGH], limits=(21000.0, 22000.0))
w.scope.z = LOW
check("it will not aim outside the focus travel",
      w._relock_other_surface(LOW) is None, "HIGH is outside the limits")

w = window()
w.scope = object()                    # a scope with no laser at all
check("a scope that cannot lock is handled, not crashed on",
      w._relock_other_surface(21589.0) is None)

print("")
print("All surface-gap checks passed." if not FAILURES
      else "FAILED: " + ", ".join(FAILURES))
sys.exit(1 if FAILURES else 0)
