"""Per-machine, per-objective calibration, stored beside the user's data.

FathomScan began life with one microscope's measurements baked in as code
constants - fov_scale 0.9846, a Y anisotropy, a 0.20 deg camera rotation.
On any other instrument every one of those is wrong, and the failure is
silent: tiles land at the wrong pitch and the user sees ghosted seams with
no hint that a calibration was never made. That is the same class of
failure that cost 2026-08-21 to diagnose, just shipped to strangers.

So calibration lives here instead, in a human-readable JSON the user can
inspect, back up, and share when comparing machines:

    Documents/FathomScan/calibration.json

Semantics that matter:

- A value that was never measured is ABSENT, and reads back as None. The
  caller decides what "uncalibrated" means (place at nominal scale and say
  so) - this module never invents a plausible number, because a wrong
  correction is worse than none.
- Values are per OBJECTIVE, keyed by a tag like "5x" or "20x": true
  magnification, anisotropy and mount angle all change with the objective.
- Every write stamps `measured_at`, so a status panel can show not just
  whether an objective is calibrated but how stale that calibration is.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

# The fields an objective may carry. Anything else in the file is preserved
# on rewrite (forward compatibility) but not interpreted.
FIELDS = ("fov_scale", "fov_scale_y_ratio", "rotation_deg",
          "seam_tilt_x", "seam_tilt_y")


@dataclass
class ObjectiveCal:
    """One objective's calibration; None = never measured."""

    fov_scale: Optional[float] = None
    fov_scale_y_ratio: Optional[float] = None
    # How much brighter one edge of a frame reads than the opposite edge of
    # its neighbor, for the same tissue: the residual slope of the lamp
    # reference, measured from a finished run's seams. A property of the
    # optics - the same to a tenth of a percent across three runs - so it is
    # measured once and reused, like the scale and the angle.
    seam_tilt_x: Optional[float] = None
    seam_tilt_y: Optional[float] = None
    rotation_deg: Optional[float] = None
    measured_at: Optional[dict] = None      # field -> ISO timestamp

    @property
    def geometry_calibrated(self) -> bool:
        return self.fov_scale is not None

    @property
    def rotation_calibrated(self) -> bool:
        return self.rotation_deg is not None

    def when(self, field: str) -> Optional[str]:
        return (self.measured_at or {}).get(field)


class Calibration:
    """The calibration file. Load once, read often, write on measurement."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._data: dict = {"version": 1, "objectives": {}}
        self.load()

    # ------------------------------------------------------------------ io

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("objectives"), dict):
                self._data = raw
        except FileNotFoundError:
            pass
        except Exception as exc:  # noqa: BLE001
            # A corrupt file must not take the application down, but silently
            # starting over would discard measurements - keep the wreck.
            backup = self.path.with_suffix(".json.broken")
            try:
                self.path.replace(backup)
                log.error("calibration file unreadable (%s) - moved to %s and "
                          "starting fresh", exc, backup.name)
            except Exception:  # noqa: BLE001
                log.error("calibration file unreadable (%s)", exc)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2, sort_keys=True),
                             encoding="utf-8")

    # ------------------------------------------------------------- access

    def objectives(self) -> list[str]:
        return sorted(self._data["objectives"].keys())

    def get(self, tag: str) -> ObjectiveCal:
        raw = self._data["objectives"].get(tag, {})
        return ObjectiveCal(
            fov_scale=raw.get("fov_scale"),
            fov_scale_y_ratio=raw.get("fov_scale_y_ratio"),
            seam_tilt_x=raw.get("seam_tilt_x"),
            seam_tilt_y=raw.get("seam_tilt_y"),
            rotation_deg=raw.get("rotation_deg"),
            measured_at=dict(raw.get("measured_at", {})),
        )

    def set_value(self, tag: str, field: str, value: Optional[float]) -> None:
        """Record one measured value (or forget it with None) and persist."""
        if field not in FIELDS:
            raise ValueError(f"unknown calibration field {field!r}")
        obj = self._data["objectives"].setdefault(tag, {})
        stamps = obj.setdefault("measured_at", {})
        if value is None:
            obj.pop(field, None)
            stamps.pop(field, None)
        else:
            obj[field] = float(value)
            stamps[field] = datetime.now().isoformat(timespec="seconds")
        self.save()

    def forget(self, tag: str) -> None:
        if self._data["objectives"].pop(tag, None) is not None:
            self.save()
