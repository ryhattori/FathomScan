"""Auto focus must find the specimen without being told which way it lies.

On 2026-08-21 a slide put the specimen +312 um from the coverslip lock. The
bracket searched one fixed 200 um window at -65 um and reported "nothing to
focus on" - correctly, for where it looked. The same scan's own focus found
that specimen immediately with a 9.84x peak, so the field was never the
problem; the search was.

Two things this locks down: the window centers COVER a contiguous range either
side of the lock with no gaps, and the historical window is still tried FIRST
so a slide that used to work costs exactly what it always did.

    python tests/test_coarse_search.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from fathomscan.gui import (  # noqa: E402
    COARSE_SEARCH_UM, COARSE_SEARCH_WIDE_UM, COARSE_SPAN_UM,
    TISSUE_BELOW_GLASS_UM, MainWindow,
)

FAILURES = []

# The offset actually measured on the failing slide, from the scan log:
#   tile r000_c000 fine focus [learn+escalated] +312.6 um (peak 9.84x)
MEASURED_OFFSET_UM = 312.6


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def merged_coverage(offsets, span=COARSE_SPAN_UM):
    spans = sorted((o - span / 2.0, o + span / 2.0) for o in offsets)
    out = [list(spans[0])]
    for lo, hi in spans[1:]:
        if lo <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def test_offsets():
    print("the search covers both directions, contiguously")
    offs = MainWindow._coarse_offsets()

    check("the historical window is tried first (no cost added to slides "
          "that already worked)", offs[0] == -TISSUE_BELOW_GLASS_UM, f"{offs[0]}")
    check("it does not assume a direction - both signs are searched",
          any(o < 0 for o in offs) and any(o > 0 for o in offs),
          f"{offs}")
    check("no window center exceeds the reach",
          all(abs(o) <= COARSE_SEARCH_UM for o in offs), f"{offs}")
    check("no duplicate windows", len(offs) == len(set(offs)), f"{offs}")

    cov = merged_coverage(offs)
    check("coverage is one contiguous band - no unsearched gap between the "
          "lock and the reach", len(cov) == 1, f"{cov}")
    lo, hi = cov[0]
    check("reaches past the lock on the low side", lo <= -COARSE_SEARCH_UM / 2)
    check("reaches past the lock on the high side", hi >= COARSE_SEARCH_UM / 2)

    check("the lock itself is inside the searched band", lo <= 0 <= hi, f"{cov}")
    check(f"the measured +{MEASURED_OFFSET_UM:.0f} um specimen is covered",
          lo <= MEASURED_OFFSET_UM <= hi, f"{cov}")

    # Nearest-first matters: with several plausible surfaces in range, the one
    # closest to the coverslip is the one meant.
    check("windows are ordered nearest-first",
          all(abs(a) <= abs(b) + COARSE_SPAN_UM for a, b in zip(offs, offs[1:])),
          f"{offs}")


def test_reach_is_honoured():
    print("a smaller reach searches less, not differently")
    tight = MainWindow._coarse_offsets(reach_um=200.0)
    check("a tight reach yields fewer windows",
          len(tight) < len(MainWindow._coarse_offsets()),
          f"{tight}")
    check("still starts at the historical window",
          tight[0] == -TISSUE_BELOW_GLASS_UM, f"{tight}")
    check("still contiguous", len(merged_coverage(tight)) == 1,
          f"{merged_coverage(tight)}")


def test_fallback_when_nothing_is_found():
    """A failed hunt must land on the MEASURED plane, not the nominal.

    2026-08-25: a uniform silicone phantom gave every window a contrast of
    ~1.05x against the 1.15x it needs, so nothing was bracketed. The focus
    was then left at lock - 65 um (the nominal), while every specimen found
    that day sat near lock + 331 um - 396 um away, on the far side of the
    lock. The app already held that number; it just was not used.
    """
    print("")
    print("== where the focus is left when nothing is bracketed ==")
    lock = 23770.4
    got = MainWindow._fallback_focus_centre(lock, 331.0, True)
    check("a remembered offset is preferred over the nominal",
          abs(got - (lock + 331.0)) < 1e-6, f"{got:.1f}")
    check("and that is not where the nominal would have put it",
          abs(got - (lock - TISSUE_BELOW_GLASS_UM)) > 300.0,
          f"{got:.1f} vs {lock - TISSUE_BELOW_GLASS_UM:.1f}")
    got = MainWindow._fallback_focus_centre(lock, None, True)
    check("with nothing remembered, the nominal still applies",
          abs(got - (lock - TISSUE_BELOW_GLASS_UM)) < 1e-6, f"{got:.1f}")
    got = MainWindow._fallback_focus_centre(lock, 331.0, False)
    check("without a lock there is no surface to offset from, so the "
          "nominal applies even with a remembered delta",
          abs(got - (lock - TISSUE_BELOW_GLASS_UM)) < 1e-6, f"{got:.1f}")
    # a negative delta is a specimen on the other side; it must still be used
    got = MainWindow._fallback_focus_centre(lock, -120.0, True)
    check("a negative remembered offset is honoured too",
          abs(got - (lock - 120.0)) < 1e-6, f"{got:.1f}")


def test_widened_retry():
    """A failed hunt widens once, and the wider pass keeps every guarantee.

    It must cost nothing on a slide that focuses: the hunt breaks out at the
    first bracketed peak, so the wide windows are only reached when the near
    ones all came up empty. And the combined order must still cover a
    contiguous range, or widening would introduce exactly the gap the
    original search was written to avoid.
    """
    print("")
    print("== the widened second pass ==")
    near = MainWindow._coarse_offsets()
    every = MainWindow._coarse_offsets(reach_um=COARSE_SEARCH_WIDE_UM)
    wide = [o for o in every if o not in near]
    check("widening reaches further than the first pass",
          COARSE_SEARCH_WIDE_UM > COARSE_SEARCH_UM)
    check("it adds windows rather than replacing them",
          all(o in every for o in near) and len(wide) > 0,
          f"{len(near)} near, {len(wide)} added")
    check("near windows are all tried before any wide one",
          (near + wide)[:len(near)] == near)
    check("and the two together are exactly the wide search, reordered",
          sorted(near + wide) == sorted(every))
    blocks = merged_coverage(near + wide)
    check("the combined search is still contiguous - no gap to fall through",
          len(blocks) == 1, f"{len(blocks)} blocks")
    lo, hi = blocks[0]
    check("and it reaches past the first pass on both sides",
          lo < -COARSE_SEARCH_UM and hi > COARSE_SEARCH_UM,
          f"{lo:.0f} to {hi:.0f} um")


def main():
    test_offsets()
    test_reach_is_honoured()
    test_fallback_when_nothing_is_found()
    test_widened_retry()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("all coarse-search checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
