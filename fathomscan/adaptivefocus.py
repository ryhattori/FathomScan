"""Spend focusing time only where the answer is not already known.

What a field needs is the height at which its tissue is sharp. Nearby fields
share it: a section sits on a slide that is flat to a few micrometers over a
field or two, so a neighbor that has been swept already answers most of the
question, and sweeping the full width at every field re-buys what the previous
fields paid for.

The prediction is of the ABSOLUTE focus height, not of an offset from the
laser lock. Measured on this instrument (2026-08-19, three scans): predicting
a field from its scanned neighbors' absolute heights misses by a median 5 um,
while predicting it as "this field's lock plus the neighbors' offset from
THEIR locks" misses by 8-12 um and by up to 63 um at the tail. The laser
measures the coverslip; what we need is the tissue, and the gap between them
varies enough that routing the prediction through the lock adds noise instead
of removing it. Predicting absolutely is both better and - the point of it -
possible without the laser at all.

Three tiers, escalating only on evidence:

  learn   nothing known nearby - full sweep, as a non-adaptive scan does.
  verify  neighbors known - jump to the predicted height, then a short sweep
          to confirm it. A few steps instead of nine.
  trust   the last few verifications matched the prediction - go straight to
          the predicted height with no sweep at all; re-verify every few
          fields.

Any surprise - a verification missing by more than the tolerance, or a peak at
the edge of its sweep - drops back down and, for an edge hit, escalates to the
full sweep on the spot. The state machine is pure bookkeeping with no hardware
in it, so every transition is testable.

Note that a successful sweep MEASURES the height rather than inheriting it, so
errors do not accumulate along the scan: the prediction only decides where to
look, and a field that finds its own peak is anchored by that peak. It is a
failed sweep that needs an outside anchor, which is what the laser is kept for.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .focus import fit_plane

log = logging.getLogger(__name__)


@dataclass
class FocusPlan:
    """What to do at one field."""

    mode: str                 # "learn" | "verify" | "trust"
    target_um: float = 0.0    # predicted absolute focus height
    span_um: float = 0.0      # 0 = no sweep
    steps: int = 0
    known: bool = False       # whether target_um came from a prediction


@dataclass
class AdaptiveFocus:
    """Decides, per field, how much focusing work the evidence still requires."""

    full_span_um: float
    full_steps: int
    # A verification within this of the prediction counts as agreement. The
    # depth of field at 5x is about +/-6 um, so agreement to 5 um means the
    # prediction alone would already have been in focus.
    tol_um: float = 5.0
    trust_after: int = 3          # agreeing verifications before trusting
    verify_every: int = 4         # trusted fields between re-verifications
    # Neighbors farther than this say nothing. It must comfortably exceed
    # verify_every fields of travel (~9 mm at a 2.3 mm step): trusted fields
    # record no measurement, so the recorded frontier lags the scan by a full
    # cadence, and a shorter reach would drop to a needless full re-learn
    # mid-row. Mounting-medium thickness varies over centimetres, so a 12 mm
    # neighborhood is still local.
    reach_um: float = 12_000.0
    # A verify sweep needs enough samples that the peak lands on an INTERIOR
    # one. With three, the best sample sits at an end for any truth not nearest
    # the middle - a quarter of the time even when the prediction is good - and
    # `at_edge` then costs a full sweep AND resets the agreement streak, so the
    # no-sweep tier never engages. Measured on scan_20260819_125408: half of
    # every field escalated, 36% of them for this reason alone. Five samples
    # over a window of 2.5x the typical miss puts that under 2%.
    # Measured on brain sections, 2026-08-20, in two rounds. First the SPAN:
    # focus there varies 33 um across a 6 mm region and the per-field
    # correction runs to +/-21 um, so the old 40 um span (+/-20) put real
    # corrections on the bracket's own edge - which is precisely what
    # `at_edge` escalates on. 58% of fields escalated, several with the peak
    # dead center. At 60 um that fell to 17%. Then the STEP COUNT: against a
    # dense 13-step reference at three tissue positions, 5 steps x 15 um finds
    # the same peak as 7 x 10 um (worst error 4.0 vs 4.3 um, a third of the
    # ~11 um depth of field) for 340 ms less. It was the narrow span that hurt
    # accuracy, never the count.
    verify_steps: int = 5
    min_span_um: float = 60.0     # a sweep narrower than this cannot verify
    # Measurements within reach before the neighbors are worth focusing from
    # without an outside anchor. One neighbor is enough to place a sweep, not
    # enough to establish how much the height varies here.
    confident_after: int = 3

    points: list = field(default_factory=list)     # (x_um, y_um, focus_z_um)
    _streak: int = 0
    _trusted_since_verify: int = 0
    # Consecutive clean STRONG audits since trust was earned. Each one earns a
    # longer run of trusted fields before the next audit - the prediction has
    # kept proving itself, so keep asking costs sweeps and answers nothing new.
    # Any strong miss or at_edge drops straight back to the base cadence.
    _audit_runs: int = 0
    # How many agreements the CURRENT situation demands before trusting.
    # First qualification is the full trust_after - the model has never been
    # tested. After trust has been earned at full strength, a single strong
    # miss is a local anomaly (a fold, a section edge), not model failure:
    # one agreeing verify re-qualifies. A second miss before full strength is
    # restored, or any at_edge, is model failure and demands the full course
    # again. Whole-slide 2026-08-23: the flat 3-verify rebuild after every
    # miss was most of the run's 77 verifies.
    _required: int = -1                        # -1: use trust_after
    _ever_trusted: bool = False
    _plane_cache: tuple = ()

    # ---------------------------------------------------------------- predict

    def _near(self, x_um: float, y_um: float, k: int = 4) -> list:
        """The k closest measurements within reach, as (distance, point)."""
        near = [(float(np.hypot(p[0] - x_um, p[1] - y_um)), p) for p in self.points]
        near = [n for n in near if n[0] <= self.reach_um]
        near.sort(key=lambda n: n[0])
        return near[:k]

    def _plane(self):
        """The fitted focus plane, or None if the points do not support one.

        Refitted only when a measurement has been added - a scan asks for this
        several times per field.
        """
        if len(self.points) < 4:
            return None
        if self._plane_cache and self._plane_cache[0] == len(self.points):
            return self._plane_cache[1]
        plane = None
        try:
            fitted = fit_plane(self.points)
            # Only a plane that genuinely holds its own points is worth
            # extrapolating from. A looser gate (3x the tolerance) was tried
            # against three real scans and was WORSE than simply averaging the
            # nearest neighbors - median miss 6.3 um against 4.5 - because a
            # mounted section is planar to a few micrometers at most, and a
            # sloppy global fit drags every prediction toward distant fields.
            # With this gate the plane is used where the slide really is flat
            # (and extrapolates the tilt properly) and ignored where it is not.
            if fitted.residual_um <= self.tol_um:
                plane = fitted
        except ValueError:
            plane = None
        self._plane_cache = (len(self.points), plane)
        return plane

    def predict(self, x_um: float, y_um: float) -> Optional[float]:
        """Expected focus height here, or None if nothing nearby says.

        A slide is close to planar - this one is tilted 6.5 um/mm - so with
        enough spread-out points the plane extrapolates better than any
        average, and it is the tilt that makes averaging poor at a distance.
        The first serpentine row is collinear, which fit_plane rejects;
        inverse-distance weighting covers that and every other thin case.
        """
        near = self._near(x_um, y_um)
        if not near:
            return None
        plane = self._plane()
        if plane is not None:
            return float(plane.z_at(x_um, y_um))
        weights = [1.0 / (d + 1.0) for d, _ in near]
        return float(sum(w * p[2] for w, (_, p) in zip(weights, near)) / sum(weights))

    def _local_spread(self, x_um: float, y_um: float, predicted: float) -> float:
        """How much the nearby measurements disagree with the local model.

        Residuals from the fitted plane where there is one, not raw
        differences from the value here: on a slide tilted 6.5 um/mm the
        neighbors sit 10-15 um above and below this field because of the tilt
        alone, and counting that as unpredictability would widen every verify
        sweep for something the plane already accounts for.
        """
        near = self._near(x_um, y_um)
        if not near:
            return 0.0
        plane = self._plane()
        if plane is not None:
            return max(abs(p[2] - plane.z_at(p[0], p[1])) for _, p in near)
        return max(abs(p[2] - predicted) for _, p in near)

    # Running record of how far the truth landed from the prediction. This is
    # the honest measure of how much a verify window has to cover: on a slide
    # whose mounting depth drifts tens of micrometers over a few fields, the
    # window sized from neighbors' scatter alone was too narrow, the truth
    # kept landing at its edge, and every field escalated to the full sweep -
    # the tiers thrashing instead of saving anything.
    _misses: list = field(default_factory=list)

    def _typical_miss(self) -> float:
        """How far predictions have been landing from the truth, lately.

        Before there is a record of that, assume they miss by twice the
        tolerance rather than not at all: measured on this instrument, a
        prediction from scanned neighbors misses by a median 5 um and by
        12-17 um at the 90th percentile, so a window sized for a perfect
        prediction lands on its own edge and escalates - which costs a full
        sweep to save four steps.
        """
        if len(self._misses) < 2:
            return 2.0 * self.tol_um
        recent = self._misses[-8:]
        return float(np.percentile(np.abs(recent), 90))

    # ------------------------------------------------------------------- plan

    def plan(self, x_um: float, y_um: float) -> FocusPlan:
        predicted = self.predict(x_um, y_um)
        if predicted is None:
            return FocusPlan("learn", 0.0, self.full_span_um, self.full_steps, False)

        required = self._required if self._required > 0 else self.trust_after
        if self._streak >= required and \
                self._trusted_since_verify < self._cadence():
            self._trusted_since_verify += 1
            self._ever_trusted = True
            return FocusPlan("trust", predicted, 0.0, 0, True)

        # Wide enough for the local disagreement AND for how far predictions
        # have actually been missing lately, plus the tolerance both ways.
        # Never wider than the full sweep, never too narrow to see a peak.
        # A verify that would be nearly as wide as the full sweep buys
        # nothing - run the full sweep and learn from it properly.
        spread = max(self._local_spread(x_um, y_um, predicted), self._typical_miss())
        span = min(self.full_span_um,
                   max(self.min_span_um, 2.0 * spread + 4.0 * self.tol_um))
        if span >= 0.8 * self.full_span_um:
            return FocusPlan("learn", predicted, self.full_span_um, self.full_steps, True)
        steps = max(self.verify_steps,
                    int(round(self.full_steps * span / self.full_span_um)))
        return FocusPlan("verify", predicted, span, steps, True)

    def _cadence(self) -> int:
        """Trusted fields between audits, growing as audits keep passing."""
        return min(self.verify_every * (1 + self._audit_runs),
                   self.verify_every * 4)

    # ---------------------------------------------------------------- observe

    def observe(self, x_um: float, y_um: float,
                measured_um: Optional[float],
                predicted_um: Optional[float] = None,
                at_edge: bool = False,
                weak: bool = False) -> None:
        """Feed back the focus height a sweep actually found.

        A sweep that declined to move (nothing to focus on) teaches nothing:
        pass measured None and the state is left exactly as it was, so one
        empty field neither builds nor breaks trust.

        `weak` marks a measurement the CALLER already discounted: a peak too
        shallow to trust, whose applied height was clamped toward the
        prediction (smooth_focus). Such a measurement must not RESET the
        streak - its miss is what its own noise looks like, and on the
        2026-08-23 whole-slide run 43 of 146 verifies were weak, each one
        wiping the streak the strong fields had built. The scan spent 65% of
        its fields verifying and only 30% trusting because of it. A weak
        measurement that AGREES still counts: a noisy instrument agreeing is
        weak evidence for the prediction, a noisy instrument disagreeing is
        mostly evidence about the noise. It never enters the miss ledger
        either - the ledger sizes verify spans for real drift, and letting
        noise widen the spans made every verify pay extra steps.
        """
        if measured_um is None:
            # Nothing was measured, so nothing was learned - not even that the
            # prediction was wrong. This MUST come before the at_edge reset:
            # the other order punished exactly the fields that teach nothing,
            # because an empty field is precisely the one that runs out of
            # sweep and reports at_edge, and one gap between sections then
            # wiped out the confidence built from every field before it.
            return
        if at_edge:
            # The truth was outside the window - whatever confidence existed
            # was misplaced. Full re-qualification, no shortcut.
            self._streak = 0
            self._trusted_since_verify = 0
            self._audit_runs = 0
            self._required = self.trust_after
        if predicted_um is not None and not weak:
            self._misses.append(measured_um - predicted_um)
            del self._misses[:-32]
        if predicted_um is not None and not at_edge:
            # Only a verification of ESTABLISHED trust is an audit. The
            # agreements that build the streak in the first place are the
            # qualifying exam, not the re-checks - counting them stretched
            # the first trusted run to 4x before the prediction had ever
            # been tested at trust, which the cadence test caught.
            established = self._streak >= self.trust_after
            if abs(measured_um - predicted_um) <= self.tol_um:
                self._streak += 1
                if not weak and established:
                    self._audit_runs = min(self._audit_runs + 1, 3)
                if self._streak >= self.trust_after:
                    # Full strength restored: the next isolated miss earns
                    # the one-verify shortcut again.
                    self._required = self.trust_after
            elif not weak:
                # An isolated strong miss after trust was earned at full
                # strength re-qualifies with ONE agreement; a second miss
                # before strength is back demands the full course.
                soft = (self._ever_trusted
                        and (self._required <= 0
                             or self._required >= self.trust_after))
                self._streak = 0
                self._audit_runs = 0
                self._required = 1 if soft else self.trust_after
        self._trusted_since_verify = 0
        self.points.append((float(x_um), float(y_um), float(measured_um)))
        if len(self.points) > 400:                 # bound the plane-fit cost
            del self.points[0]
        self._plane_cache = ()

    def describe(self) -> str:
        return (f"{len(self.points)} field(s) learned, agreement streak "
                f"{self._streak} (trusting at {self.trust_after}), audit "
                f"cadence {self._cadence()}")

    def confident(self, x_um: float, y_um: float) -> bool:
        """Whether this field can be focused from its neighbors alone.

        What the laser is for, when it is not run at every field: the fields
        this returns False for - the opening ones, and anywhere the scan has
        jumped beyond the reach of what it has measured.
        """
        return len(self._near(x_um, y_um, k=self.confident_after)) >= self.confident_after
