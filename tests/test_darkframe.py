"""The camera's own pedestal must come off before the lamp profile divides.

Frames on this rig never read below ~1600 counts, and the stored lamp
profile falls to 0.21 in one corner. Dividing without subtracting first
multiplies that pedestal five-fold in the corner and no lamp reference can
undo it - it is additive, and the reference is a multiplier. This builds a
synthetic frame with a known pedestal and a known profile and requires the
corrected picture to be the flat specimen it started as.

    python tests/test_darkframe.py
"""

import sys
import time
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Before any MainWindow: keeps the test off the real settings.ini
# and calibration.json (tests/_isolate.py).
import _isolate  # noqa: F401,E402
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from fathomscan.darkframe import DarkReference, from_captures  # noqa: E402
from fathomscan.detail import DetailPlan, DetailRenderer, TilePlacement  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


H, W = 60, 80
DARK = 1600.0
SPECIMEN = 8000.0
# A profile as lopsided as the real one: 1.0 at one edge, 0.21 at the far
# corner, which is what makes the pedestal matter.
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
PROFILE = (0.21 + 0.79 * (1.0 - (xx / (W - 1)) * 0.5 - (yy / (H - 1)) * 0.5))
PROFILE = (PROFILE / PROFILE.mean()).astype(np.float32)
FRAME = (DARK + PROFILE * SPECIMEN).astype(np.float32)

print("== the model ==")
plain = FRAME / PROFILE
check("dividing alone leaves the pedestal shaped like 1/profile",
      float(plain.max() - plain.min()) > 0.4 * SPECIMEN,
      f"spread {float(plain.max() - plain.min()):.0f} counts")
corrected = (FRAME - DARK) / PROFILE
check("subtracting first recovers the flat specimen",
      float(np.abs(corrected - SPECIMEN).max()) < 1.0,
      f"worst error {float(np.abs(corrected - SPECIMEN).max()):.2f} counts")

print("\n== building a reference from captures ==")
one = from_captures({50_000.0: np.full((H, W), DARK, np.float32)})
check("a single exposure gives an offset and no slope",
      one is not None and abs(float(one.at(50_000.0).mean()) - DARK) < 1e-3
      and float(np.abs(one.rate).max()) == 0.0)
# Dark current: 200 counts per second, so 10 ms differs from 100 ms.
caps = {t: np.full((H, W), DARK + 200.0 * t / 1e6, np.float32)
        for t in (10_000.0, 100_000.0)}
two = from_captures(caps)
check("two exposures recover the dark current",
      two is not None and abs(float(np.median(two.rate)) - 200.0) < 1.0,
      f"rate {float(np.median(two.rate)) if two else 0:.1f} counts/s")
check("and the offset at zero exposure",
      abs(float(np.median(two.offset)) - DARK) < 1.0,
      f"offset {float(np.median(two.offset)):.1f}")
check("it reads back at an exposure between the two",
      abs(float(np.median(two.at(55_000.0))) - (DARK + 200.0 * 0.055)) < 1.0)

print("\n== it refuses what is not dark ==")
lit = np.full((H, W), DARK, np.float32)
lit[10:20, 10:20] = DARK * 3
check("a light leak is rejected rather than stored",
      from_captures({50_000.0: lit}) is None)
check("frames of different sizes are rejected",
      from_captures({1.0: np.zeros((4, 4), np.float32),
                     2.0: np.zeros((5, 5), np.float32)}) is None)
check("nothing at all gives nothing", from_captures({}) is None)

print("\n== round trip through a file ==")
# Its OWN directory. This fixture used to share `tmp` with the button test
# below, which points the app's reference directory at it - so the file the
# button was supposed to write collided with this one, and the checks on
# "what the button stored" were reading THIS map instead (its rate of 200.0
# is what they matched). Found 2026-08-25 when a gain guard refused the
# fixture's 1.5 dB against the channels' 0.0.
rt_dir = Path(tempfile.mkdtemp(prefix="fathomscan_dark_rt_"))
tmp = Path(tempfile.mkdtemp(prefix="fathomscan_dark_"))
path = rt_dir / "dark_reference_bin1.npz"
DarkReference(offset=np.full((H, W), DARK, np.float32),
              rate=np.full((H, W), 200.0, np.float32), binning=2,
              gain_db=1.5, exposures_us=(10_000.0, 100_000.0)).save(path)
back = DarkReference.load(path)
check("what was saved comes back",
      back is not None and back.binning == 2 and abs(back.gain_db - 1.5) < 1e-6
      and abs(float(np.median(back.at(0.0))) - DARK) < 1e-3)
check("a missing file is not an error", DarkReference.load(tmp / "nope.npz") is None)

print("\n== the renderer subtracts it ==")
tile = TilePlacement(channel="385", source="synthetic", left=0.0, top=0.0,
                     tile_w=W, tile_h=H)


def render(darks):
    plan = DetailPlan(tiles=[tile], tile_px=(W, H), rotation_deg=0.0,
                      ramp_px=(4, 4), blend=False,
                      channels={"385": {}}, profiles={"385": PROFILE},
                      darks=darks)
    ren = DetailRenderer(loader=lambda _p: FRAME.astype(np.uint16))
    return ren.render_planes(plan, 0, 0, W, H, W, H, ["385"])["385"]


without = render(None)
with_dark = render({"385": np.full((H, W), DARK, np.float32)})


def spread(img):
    """Range over the pixels a tile actually covers - the outermost row and
    column fall outside the tile's own extent and render as zero."""
    inner = img[1:-1, 1:-1]
    return float(np.percentile(inner, 99) - np.percentile(inner, 1))


flat_without = spread(without)
flat_with = spread(with_dark)
check("the rendered field is far flatter once the pedestal is subtracted",
      flat_with < 0.1 * flat_without,
      f"spread {flat_without:.0f} -> {flat_with:.0f} counts")
check("and it sits at the specimen's real level",
      abs(float(np.median(with_dark[1:-1, 1:-1])) - SPECIMEN) < 20,
      f"{float(np.median(with_dark)):.0f} vs {SPECIMEN:.0f}")

print("\n== a hot pixel comes off where it is, and only there ==")
# Until 2026-10-02 the dark reached the mosaic already shrunk to the tile
# slot by DarkReference.at(shape), which PICKS one pixel per slot - and on
# this camera the picks landed on hot pixels (15-28 of the 7,128 slots per
# channel), taking that much too much off a whole slot of every tile. The
# mosaic now keeps the frame-size dark: the stitch subtracts it pixel for
# pixel, and the thumbnails get it box-averaged the way a frame is.
from fathomscan.mosaic import Mosaic  # noqa: E402

FH, FW = 376, 504                         # a frame 8x its 47 x 63 slot
m = Mosaic([(0.0, 0.0), (360.0, 0.0)], (400.0, 300.0), ["385"], max_px=120,
           align=False, flatten=True, blend=False)
stw, sth = m.tile_px()
check("(the fixture's slot is 63 x 47, an 8 x 8 box per slot pixel)",
      (stw, sth) == (63, 47) and FH // sth == 8 and FW // stw == 8, f"{stw} x {sth}")
dref = DarkReference(offset=np.full((FH, FW), 16.0, np.float32),
                     rate=np.zeros((FH, FW), np.float32))
pick_y = np.linspace(0, FH - 1, sth).astype(np.intp)
pick_x = np.linspace(0, FW - 1, stw).astype(np.intp)
hot = (int(pick_y[5]), int(pick_x[9]))    # exactly where the old pick looks
dref.offset[hot] = 3016.0
box = (hot[0] // 8, hot[1] // 8)
picked = dref.at(0.0, (sth, stw))
check("(the old pick reads that one hot pixel as its whole slot's dark)",
      float(picked.max()) == 3016.0, f"{float(picked.max()):.0f}")
m.set_dark_frame("385", dref.at(0.0))
check("the mosaic keeps the dark at the frame's resolution",
      m.dark_frames["385"].shape == (FH, FW), str(m.dark_frames["385"].shape))
slot = m._slot_dark("385", (sth, stw))
others = np.delete(slot.ravel(), box[0] * stw + box[1]) if slot is not None else None
check("its thumbnail-size dark is the frame's box average: the hot pixel "
      "counts for 1/64 of its slot",
      slot is not None and slot.shape == (sth, stw)
      and abs(float(slot[box]) - (16.0 + 3000.0 / 64)) < 1e-3
      and float(np.abs(others - 16.0).max()) < 1e-4,
      f"{float(slot[box]) if slot is not None else 0:.2f}")
SPEC = np.round(3000.0 + 1000.0 * np.sin(np.arange(FW) / 9.0))[None, :] \
    * np.ones((FH, 1))
frame = (SPEC + dref.at(0.0)).astype(np.uint16)
thumb = m._corrected(m.thumbnail(frame), "385", np.ones((sth, stw), np.float32))
clean = m.thumbnail(SPEC.astype(np.uint16)).astype(np.float64)
check("and the thumbnails come out as if there were no pedestal, the hot "
      "pixel's slot too",
      float(np.abs(thumb - clean).max()) <= 1.0,
      f"worst {float(np.abs(thumb - clean).max()):.1f} counts")


def stitch_with(darks):
    plan = DetailPlan(
        tiles=[TilePlacement(channel="385", source="f", left=0.0, top=0.0,
                             tile_w=stw, tile_h=sth)],
        tile_px=(stw, sth), tile_pxf=(float(stw), float(sth)), rotation_deg=0.0,
        ramp_px=(4, 4), blend=False, channels={"385": {}},
        profiles={"385": np.ones((sth, stw), np.float32)}, darks=darks)
    out = DetailRenderer(loader=lambda _p: frame).render_planes(
        plan, 0, 0, stw, sth, FW, FH, ["385"])["385"]
    # the last slot pixel's 8 source rows and columns lie past the tile's
    # inside test
    return np.abs(out[:-8, :-8] - SPEC[:-8, :-8])


err = stitch_with({"385": m.dark_frames["385"]})
check("the stitch takes each pixel's own pedestal off: the hot pixel and "
      "everything around it come out as the specimen",
      float(err.max()) == 0.0, f"worst {float(err.max()):.2f} counts")
old = stitch_with({"385": picked})
check("(where the old slot-size dark carved a hole ~2,600 counts deep around it)",
      float(old.max()) > 2000.0, f"worst {float(old.max()):.0f}")

print("")
print("== the button actually runs ==")
# It did not, the first time: the handler reached for self._live, which does
# not exist (the preview lives on self.live), and the whole capture died in a
# dialog. Everything the button touches is exercised here against a stub
# camera, on a real window.
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import MainWindow  # noqa: E402
from fathomscan.mosaic import Mosaic  # noqa: E402


class _StubCamera:
    """Answers exactly what the capture asks of a camera, and counts it."""

    def __init__(self):
        self.configured = []
        self.starts = 0
        self.stops = 0
        self.binnings = []

    def set_binning(self, factor):
        self.binnings.append(int(factor))

    def configure(self, exposure_us=0.0, gain_db=0.0, pixel_format="Mono16",
                  trigger=None, trigger_line="Line0"):
        self.configured.append(float(exposure_us))
        return None

    def start(self):
        self.starts += 1

    def stop(self):
        self.stops += 1

    def grab(self, timeout_ms=10_000, software_trigger=True):
        t = self.configured[-1] if self.configured else 50_000.0
        return (DARK + 200.0 * t / 1e6
                + np.zeros((H, W), np.float32)).astype(np.uint16)


app = QApplication.instance() or QApplication([])
# auto_camera/auto_stage OFF: a test that opens the real camera and
# COM3 fights the running application for them. Three of mine did,
# on 2026-08-24, and froze the user's session mid-experiment.
w = MainWindow(restore=False, auto_camera=False,
                auto_stage=False)
w.camera = _StubCamera()
w.mosaic = Mosaic([(0.0, 0.0), (100.0, 0.0)], (100.0, 80.0), ["385"],
                  align=False, flatten=True, blend=False)
w._flat_ref_dir = lambda: tmp
# The scans' binning, not the full frame configure() resets to.
w.image_mode.setCurrentIndex(1)
binned = w.image_binning()

took = w._take_dark_reference()
app.processEvents()
deadline = time.monotonic() + 30
while not w.dark_reference_path().exists() and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.02)

check("the button stored a dark reference", w.dark_reference_path().exists(),
      str(w.dark_reference_path()))
check("it grabbed at two exposures",
      len(set(w.camera.configured)) == 2, str(sorted(set(w.camera.configured))))
check("the camera is never left running",
      w.camera.starts == 2 and w.camera.stops >= w.camera.starts,
      f"{w.camera.starts} starts, {w.camera.stops} stops")
check("the dark is taken at the scans' binning, after each configure",
      binned > 1 and w.camera.binnings == [binned, binned],
      f"binning {binned}, set {w.camera.binnings}")
stored = DarkReference.load(w.dark_reference_path())
check("the stored map has the pedestal in it",
      stored is not None and abs(float(np.median(stored.at(0.0))) - DARK) < 50,
      f"{float(np.median(stored.at(0.0))) if stored else 0:.0f} vs {DARK:.0f}")
check("and it recovered the dark current",
      stored is not None and abs(float(np.median(stored.rate)) - 200.0) < 20,
      f"{float(np.median(stored.rate)) if stored else 0:.1f} counts/s")
w._apply_dark_reference()
check("the mosaic received a dark frame per channel",
      "385" in w.mosaic.dark_frames,
      str(sorted(w.mosaic.dark_frames)))
check("at the frame's own resolution, for the stitch to subtract pixel for pixel",
      stored is not None and w.mosaic.dark_frames["385"].shape == stored.offset.shape,
      f"{w.mosaic.dark_frames['385'].shape} vs "
      f"{stored.offset.shape if stored is not None else None}")
slot_dark = w.mosaic._slot_dark("385", tuple(w.mosaic.tile_px()[::-1]))
check("and at the tile-slot size for the thumbnails",
      slot_dark is not None and slot_dark.shape == tuple(w.mosaic.tile_px()[::-1]),
      f"{None if slot_dark is None else slot_dark.shape} vs {w.mosaic.tile_px()[::-1]}")

print("")
print("== a backup file is not a channel ==")
# flat_reference_5x_ch385.npy.pre_tilt.npy matched the loader's glob and was
# installed as a channel called "385.npy.pre_tilt" (2026-08-24).
ref_dir = tmp / "refs"
ref_dir.mkdir(exist_ok=True)
w._flat_ref_dir = lambda: ref_dir
prof = np.full((16, 20), 1.0, np.float32)
np.save(ref_dir / "flat_reference_5x_ch385.npy", prof)
np.save(ref_dir / "flat_reference_5x_ch385.npy.pre_tilt.npy", prof)
np.save(ref_dir / "flat_reference_5x_ch385.npy.previous.npy", prof)
w.mosaic = Mosaic([(0.0, 0.0), (100.0, 0.0)], (100.0, 80.0), ["385"],
                  align=False, flatten=True, blend=False)
w._objective_tag = lambda: "5x"
w._apply_flat_references()
check("only the real channel was loaded",
      sorted(w.mosaic.reference_profiles) == ["385"],
      str(sorted(w.mosaic.reference_profiles)))
w.close()

for f in sorted(tmp.rglob("*"), reverse=True):
    try:
        f.unlink()
    except OSError:
        pass
try:
    tmp.rmdir()
except OSError:
    pass

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)

print("")
print("== a dark taken at one gain must not be applied at another ==")
# 2026-08-25: the 568 nm channel ran at 23 dB while the stored reference was
# measured at 0 dB. Analog gain amplifies the sensor's own dark signal too,
# so the subtraction removed about a fourteenth of the real pedestal - and
# nothing in the log said so. The file name already keys the reference by
# BINNING; gain was the dimension nobody checked.
gui_src = Path(__import__("fathomscan.gui", fromlist=["gui"]).__file__)     .read_text(encoding="utf-8")
i0 = gui_src.index("def _apply_dark_reference")
apply_src = gui_src[i0:gui_src.index("    def ", i0 + 10)]   # the whole method
check("the channel's gain is compared with the reference's",
      "ref.gain_db" in apply_src and "gain_db" in apply_src)
check("a mismatched channel gets NO dark rather than a wrong one",
      "set_dark_frame(spec.name, None)" in apply_src)
check("and it is reported, naming the channel and its gain",
      "running without one" in apply_src and "nm at %.1f dB" in apply_src)
check("a matching channel still gets its dark, at the frame's resolution",
      "mine.at(spec.exposure_us)" in apply_src
      and "mine.at(spec.exposure_us, shape)" not in apply_src)

# the ratio quoted in the warning
check("23 dB against 0 dB is reported as about 14x",
      abs(10.0 ** ((23.0 - 0.0) / 20.0) - 14.13) < 0.05,
      f"{10.0 ** (23.0 / 20.0):.2f}")


print("")
print("== one dark map per gain, not one per binning ==")
# With per-channel gain (568 nm at 23 dB against 385/473 at 0), a single map
# per binning can be correct for one channel or the others, never both. The
# guard alone would have left 568 with no dark at all and no way to get one.
wd = w
check("0 dB keeps the original name, so existing darks are still found",
      wd.dark_reference_path(0.0).name
      == f"dark_reference_bin{wd.image_binning()}.npz",
      str(wd.dark_reference_path(0.0).name))
hi = wd.dark_reference_path(23.0).name
check("a gain of 23 dB gets its own file", hi != wd.dark_reference_path(0.0).name,
      hi)
check("and the name says which gain it is", "23" in hi, hi)
check("the same gain always maps to the same file",
      wd.dark_reference_path(23.0) == wd.dark_reference_path(23.0))
check("a decimal gain does not produce a second dot in the name",
      wd.dark_reference_path(1.5).name.count(".") == 1,
      wd.dark_reference_path(1.5).name)


print("")
print("== structure at a LONG exposure is dark current, not a leak ==")
# 2026-08-25, the instrument at 23 dB: the 5 ms frame was flat to 9% across
# blocks; the 1025 ms frame spanned 274..597 - 118% - with the SAME median
# (316 against 319). Nothing lifted the whole frame; a contiguous region grew
# with integration time. That is amplifier glow and dark current, which is
# exactly what the map is meant to record - and refusing it left the rig
# unable to store the map that would have corrected it.
#
# A light leak shines whatever the exposure, so it puts structure into the
# SHORTEST frame too, where dark current cannot. Judging the shortest frame
# separates them and needs no new constant.
import numpy as _np2  # noqa: E402
from fathomscan.darkframe import from_captures as _from_captures  # noqa: E402

HB, WB = 300, 400


def _glow(counts, floor=316.0):
    """A contiguous glow along one edge, as an amplifier produces."""
    f = _np2.full((HB, WB), float(floor), _np2.float32)
    f[:, :WB // 4] += float(counts)
    return f


check("a clean short frame with a glowing long one is accepted",
      _from_captures({5_000.0: _glow(14), 1_025_000.0: _glow(280)},
                     binning=2, gain_db=23.0) is not None,
      "that glow is the dark current the map exists to record")
check("but structure in the SHORT frame is still refused",
      _from_captures({5_000.0: _glow(240), 1_025_000.0: _glow(300)},
                     binning=2, gain_db=23.0) is None,
      "light shines whatever the exposure")

hot = _np2.full((HB, WB), 255.0, _np2.float32)
_idx = _np2.random.default_rng(0).choice(HB * WB, size=int(HB * WB * 0.02),
                                         replace=False)
hot.ravel()[_idx] = 1539.0
check("scattered hot pixels are accepted at any gain",
      _from_captures({5_000.0: hot, 100_000.0: hot.copy()},
                     binning=2, gain_db=23.0) is not None,
      "six times the floor, but isolated - blocks average them away")

leak = _np2.full((HB, WB), 255.0, _np2.float32)
leak[40:80, 40:80] = 765.0
check("a contiguous patch at three times the floor is refused",
      _from_captures({5_000.0: leak, 100_000.0: leak.copy()},
                     binning=2, gain_db=23.0) is None,
      "half the hot pixels' amplitude, but a shape, and at the short exposure")

flat = _np2.full((HB, WB), 500.0, _np2.float32)
check("a uniform offset is accepted, as it was before",
      _from_captures({5_000.0: flat, 100_000.0: flat.copy()},
                     binning=2, gain_db=0.0) is not None,
      "structured light is the danger, not a constant")

# The camera linear (2026-09-30): the floor is 16 counts at 0 dB and ~33 at
# 23 dB, where amplifier structure spans ~18 counts. Judged as a fraction of
# that small floor it read as a 54% leak; a leak is still hundreds of counts.
low = _glow(18, floor=33.0)
check("a linear camera's small floor with amplifier structure is accepted",
      _from_captures({5_000.0: low, 1_025_000.0: _glow(40, floor=33.0)},
                     binning=2, gain_db=23.0) is not None,
      "18 counts of structure over a 33-count floor")
low_leak = _np2.full((HB, WB), 33.0, _np2.float32)
low_leak[40:200, 40:200] += 150.0
check("but a leak over a small floor is still refused",
      _from_captures({5_000.0: low_leak, 100_000.0: low_leak.copy()},
                     binning=2, gain_db=0.0) is None,
      "150 counts of contiguous light")

if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All dark-frame checks passed.")
