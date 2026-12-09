"""Back up and restore every writable Zaber device setting.

Any change to a Zaber device is PERSISTENT - it survives a power cycle and
lives in the controller, not in this application's config. So nothing here
touches a setting until the originals are on disk and a one-command restore
exists. Run `backup` before an optimisation session and `restore` if anything
turns out worse than it started.

    python tools/device_settings.py backup  [file.json]
    python tools/device_settings.py show    [file.json]
    python tools/device_settings.py restore  file.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.hardware import Scope

# Every setting worth capturing for motion behavior. Read failures are
# skipped - not all peripherals implement all of them.
SETTINGS = [
    "maxspeed", "accel", "motion.accelonly", "motion.decelonly",
    "cloop.mode", "cloop.enable", "cloop.settle.period", "cloop.settle.tolerance",
    "cloop.counts", "cloop.steps", "cloop.timeout", "cloop.stalltimeout",
    "cloop.followerror.max", "cloop.displacetolerance", "cloop.servo.effort",
    "cloop.p", "cloop.i", "cloop.d", "cloop.ff", "cloop.pid.p", "cloop.pid.i",
    "cloop.pid.d", "cloop.pid.ff", "cloop.servo.p", "cloop.servo.i",
    "cloop.servo.d", "cloop.servo.fc", "cloop.servo.ff",
    "encoder.mode", "encoder.filter", "driver.current.run", "driver.current.hold",
    "limit.approach.maxspeed", "limit.detect.maxspeed", "peripheral.id",
]

DEFAULT = (Path(__file__).resolve().parent.parent / "examples"
           / "device_settings_backup.json")


def axes(scope):
    m = scope.scope
    return [("x", m.x_axis), ("y", m.y_axis), ("focus", m.focus_axis)]


def read_all(scope) -> dict:
    out = {}
    for name, ax in axes(scope):
        vals = {}
        for key in SETTINGS:
            try:
                vals[key] = float(ax.settings.get(key))
            except Exception:
                pass
        out[name] = vals
    return out


def backup(path: Path) -> dict:
    sc = Scope(port="COM3")
    sc.connect(use_autofocus=False)
    try:
        data = {"captured": time.strftime("%Y-%m-%d %H:%M:%S"),
                "devices": sc.info.devices,
                "axes": read_all(sc)}
    finally:
        sc.close()
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"backed up {sum(len(v) for v in data['axes'].values())} settings "
          f"across {len(data['axes'])} axes -> {path}")
    return data


def restore(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    sc = Scope(port="COM3")
    sc.connect(use_autofocus=False)
    changed = failed = same = 0
    try:
        for name, ax in axes(sc):
            want = data["axes"].get(name, {})
            for key, value in want.items():
                try:
                    now = float(ax.settings.get(key))
                    if abs(now - value) < 1e-9:
                        same += 1
                        continue
                    ax.settings.set(key, value)
                    print(f"  {name}.{key}: {now} -> {value}")
                    changed += 1
                except Exception as exc:
                    failed += 1
                    print(f"  {name}.{key}: could not restore ({exc})")
    finally:
        sc.close()
    print(f"restored {changed} setting(s), {same} already correct, {failed} failed")


def show(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"captured {data['captured']}")
    keys = sorted({k for v in data["axes"].values() for k in v})
    print(f"{'setting':28s} {'x':>14s} {'y':>14s} {'focus':>14s}")
    for k in keys:
        row = [data["axes"].get(a, {}).get(k) for a in ("x", "y", "focus")]
        cells = "".join(f"{('-' if v is None else f'{v:g}'):>15s}" for v in row)
        print(f"{k:28s}{cells}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "backup"
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT
    if cmd == "backup":
        backup(target)
    elif cmd == "restore":
        restore(target)
    elif cmd == "show":
        show(target)
    else:
        print(__doc__)
        sys.exit(2)
