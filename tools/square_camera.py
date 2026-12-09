"""Measure how far the camera sits off square, for turning it in its mount.

Run it, turn the camera a little, run it again. It remembers the last reading
and says whether you improved it, which is the only way to establish WHICH WAY
to turn: the measurement gives a magnitude, not a sign, because the sign flips
between the X and Y pairs and again on a mirrored axis (see stitchcheck.py) -
so averaging signed values canceled a real 3.7 degree rotation to zero.

    python tools/square_camera.py            # measure, compare to last time
    python tools/square_camera.py --reset    # forget the history, start over

Why it is worth turning at all: Fiji's Grid/Collection stitching only
translates, so an off-square camera accumulates - 3.70 deg is ~65 um of drift
per millimeter traveled, and across a 55 mm slide nothing in software undoes
it. The mosaic's rotation setting fixes the PREVIEW only; the saved tiles and
TileConfiguration.txt go to Fiji un-rotated.

It does NOT make scans faster. Overlap that the rotation frees up buys margin,
not time: 10% and 7% min_overlap measured within 0.2% of each other over six
interleaved paired runs, because a wider step costs as much in focus
prediction as it saves in fields.

A 3x3 patch of tissue is enough - it needs neighbors along both stage axes,
and featureless fields simply do not correlate.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings

from fathomscan.acquisition import Acquisition, ScanConfig
from fathomscan.camera import Camera
from fathomscan.hardware import ChannelSpec, Scope
from fathomscan.stitchcheck import measure_geometry, resolve_rotation_sign

# Somewhere with specimen in it. Override on the command line if the slide
# sits elsewhere: --at X,Y uses that as the first tile center.
DEFAULT_AT = (10000.0, 65000.0)
PATCH_UM = (4000.0, 3000.0)      # -> 3x3 tiles at 20% overlap
OVERLAP = 0.20
FOCUS_Z = 21790.0
FILTER = 3

OUT = Path(__file__).resolve().parent / "_square_camera_scan"
STATE = Path(__file__).resolve().parent / ".square_camera_history.json"


def measure(at: tuple[float, float]) -> dict:
    raw = QSettings("FathomScan", "FathomScan").value("config/last")
    cfg = json.loads(raw) if isinstance(raw, str) else raw
    if not cfg:
        raise SystemExit("no saved FathomScan config - run the GUI once first")
    channels = [ChannelSpec(name=c["name"], led_channel=c["led_channel"],
                            filter_position=c["filter_position"],
                            intensity=c["intensity"], exposure_us=c["exposure_us"])
                for c in cfg["channels"]]
    channels = channels[:1]                      # one channel is enough
    fov = (float(cfg["fov_x"]), float(cfg["fov_y"]))

    shutil.rmtree(OUT, ignore_errors=True)
    scan = ScanConfig(corner_a=at,
                      corner_b=(at[0] + PATCH_UM[0], at[1] + PATCH_UM[1]),
                      fov_um=fov, channels=channels, output_dir=OUT,
                      min_overlap=OVERLAP, autofocus=False, laser_af_mode="off",
                      fine_focus=True, adaptive_focus=True,
                      pixel_format="Mono16", gain_db=0.0,
                      save_tiles=True, save_stitched=False)
    scan.validate()

    sc = Scope(port=cfg.get("port", "COM3"))
    sc.connect(use_autofocus=False)
    cam = Camera()
    try:
        cam.open()
        sc.scope.filter_changer.change(FILTER)
        sc._filter_pos = FILTER
        sc.move_focus(FOCUS_Z)
        summary = Acquisition(sc, cam, scan).run()
    finally:
        try:
            sc.all_leds_off()
        except Exception:                        # noqa: BLE001
            pass
        cam.close()
        sc.close()

    report = measure_geometry(summary.output_dir)
    print("\n".join(report.describe()))
    scale = None
    seen = [a.um_per_px for a in (report.x, report.y) if a.measured]
    if seen and report.um_per_px_configured:
        scale = float(sum(seen) / len(seen)) / report.um_per_px_configured
    # The measurement gives a magnitude only; resolve the SIGN on the patch's
    # own tiles before they are deleted, so the number printed is the number
    # to type into the Rotate box - the user was otherwise discovering the
    # sign by trying both and looking at the stitch.
    signed = None
    if report.rotation_deg is not None:
        resolved = resolve_rotation_sign(
            summary.output_dir, report.rotation_deg, fov,
            flip_x=bool(cfg.get("flip_x", True)),
            flip_y=bool(cfg.get("flip_y", False)),
            fov_scale=float(cfg.get("fov_scale") or 1.0),
            channel=channels[0].name)
        if resolved is not None:
            signed, advantage = resolved
            print(f"sign resolved on the patch (seam resolution): Rotate box wants {signed:+.2f} "
                  f"(the other sign agrees {(advantage-1)*100:.1f}% worse)")
    shutil.rmtree(OUT, ignore_errors=True)
    return {"rotation_deg": report.rotation_deg, "rotation_signed": signed,
            "fov_scale": scale}


def main() -> None:
    args = sys.argv[1:]
    if "--reset" in args:
        STATE.unlink(missing_ok=True)
        print("history cleared")
        return
    at = DEFAULT_AT
    if "--at" in args:
        x, y = args[args.index("--at") + 1].split(",")
        at = (float(x), float(y))

    now = measure(at)
    rot = now["rotation_deg"]
    if rot is None:
        raise SystemExit(
            "\nnot measurable - the patch had no specimen in it. Point it at "
            "tissue with --at X,Y (first tile center, stage micrometers).")

    history = json.loads(STATE.read_text()) if STATE.exists() else []
    print(f"\n{'=' * 58}\n  camera is {rot:.2f} deg off square")
    if now["fov_scale"]:
        print(f"  implied fov_scale {now['fov_scale']:.4f}")

    if history:
        prev = history[-1]["rotation_deg"]
        delta = rot - prev
        if abs(delta) < 0.1:
            verdict = "NO REAL CHANGE - turn it further, this is inside the noise"
        elif delta < 0:
            verdict = f"BETTER by {-delta:.2f} deg - keep turning the same way"
        else:
            verdict = f"WORSE by {delta:.2f} deg - turn the OTHER way"
        print(f"  last time {prev:.2f} deg  ->  {verdict}")
    else:
        print("  no previous reading; turn it a little either way and rerun -\n"
              "  the sign is not measurable, so which way is found by trying")

    if rot < 0.5:
        print("\n  Under 0.5 deg: square enough. Now, in the GUI,")
        if now.get("rotation_signed") is not None:
            print(f"    - set the Rotate box to {now['rotation_signed']:+.2f} "
                  f"to remove the residual")
        else:
            print("    - set the tile rotation spin box to 0.00")
        if now["fov_scale"]:
            print(f"    - re-check the FoV: fov_scale reads "
                  f"{now['fov_scale']:.4f} and wants to be ~1.000")
    print("=" * 58)

    history.append(now)
    STATE.write_text(json.dumps(history, indent=2))
    print(f"reading {len(history)} saved to {STATE.name}")


if __name__ == "__main__":
    main()
