"""Display processing: denoise, deblur, background, gamma.

None of it may touch what a scan writes - it is how a picture is shown - and
both windows must apply exactly the same arithmetic, or a picture adjusted
while a scan runs would change when it is re-opened.

    python tests/test_enhance.py
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from synthetic import gaussian_blur  # noqa: E402
from fathomscan.compose import Composite, Layer, load_layers  # noqa: E402
from fathomscan.enhance import (  # noqa: E402
    Enhancement, gaussian, median3, richardson_lucy, unsharp,
)
from fathomscan.mosaic import Mosaic  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
rng = np.random.default_rng(3)

# A specimen-like picture: soft blobs on a background, with noise and a few
# dead-hot pixels, plus a slow gradient standing in for uneven illumination.
H, W = 256, 320
truth = np.zeros((H, W), np.float32)
for _ in range(60):
    y, x = rng.integers(10, H - 10), rng.integers(10, W - 10)
    truth[y, x] = rng.uniform(6000, 20000)
truth = gaussian_blur(truth, 2.0) + 1200.0
gradient = np.linspace(0, 3000, W, dtype=np.float32)[None, :] * np.ones((H, 1), np.float32)
clean = truth + gradient
noisy = clean + rng.normal(0, 260, clean.shape).astype(np.float32)
hot = noisy.copy()
hot[rng.integers(0, H, 40), rng.integers(0, W, 40)] = 65000.0
IMAGE = np.clip(hot, 0, 65535).astype(np.uint16)


def noise_of(a):
    """How far a picture sits from the noiseless truth, per pixel."""
    return float(np.sqrt(np.mean((a.astype(np.float32) - clean) ** 2)))


print("== nothing on means nothing done ==")
plain = Enhancement()
check("identity is recognised", plain.is_identity() and not plain.is_spatial())
check("and the pixels come back untouched",
      plain.apply(IMAGE) is IMAGE or np.array_equal(plain.apply(IMAGE), IMAGE))
check("it describes itself honestly", plain.describe() == "no processing", plain.describe())

print("\n== denoise removes noise and hot pixels, and keeps the edges ==")
den = Enhancement(denoise="median").apply(IMAGE)
check("hot pixels are gone", den.max() < IMAGE.max() * 0.85,
      f"{IMAGE.max()} -> {den.max()}")
check("the picture is closer to the truth", noise_of(den) < noise_of(IMAGE) * 0.8,
      f"{noise_of(IMAGE):.0f} -> {noise_of(den):.0f}")
edge_before = np.abs(np.diff(clean, axis=1)).max()
edge_after = np.abs(np.diff(den.astype(np.float32), axis=1)).max()
check("a real edge survives it", edge_after > 0.5 * edge_before,
      f"{edge_before:.0f} -> {edge_after:.0f}")
soft = Enhancement(denoise="median + smooth").apply(IMAGE)
check("the stronger setting is quieter still", noise_of(soft) < noise_of(den),
      f"{noise_of(den):.0f} -> {noise_of(soft):.0f}")

print("\n== deblur puts back detail a blur took out ==")
blurred = np.clip(gaussian(clean, 1.6), 0, 65535).astype(np.uint16)


def detail_of(a):
    """High-frequency content: what a blur destroys and a deblur restores."""
    f = a.astype(np.float32)
    return float(np.mean(np.abs(f - gaussian(f, 2.0))))


check("the blurred copy really is softer", detail_of(blurred) < detail_of(clean) * 0.75,
      f"{detail_of(clean):.0f} vs {detail_of(blurred):.0f}")
sharp = Enhancement(deblur="sharpen", deblur_sigma=1.6).apply(blurred)
deconv = Enhancement(deblur="deconvolve", deblur_sigma=1.6).apply(blurred)
check("sharpen restores some", detail_of(sharp) > detail_of(blurred) * 1.2,
      f"{detail_of(blurred):.0f} -> {detail_of(sharp):.0f}")
check("deconvolve restores more", detail_of(deconv) > detail_of(sharp),
      f"sharpen {detail_of(sharp):.0f} vs deconvolve {detail_of(deconv):.0f}")
check("deconvolution moves the picture towards the truth, not away",
      np.sqrt(np.mean((deconv.astype(np.float32) - clean) ** 2))
      < np.sqrt(np.mean((blurred.astype(np.float32) - clean) ** 2)),
      "the deconvolved copy is further from the truth than the blurred one")
check("and it cannot make negative light", deconv.min() >= 0)

print("\n== background subtraction flattens a gradient ==")
flat = Enhancement(background=True).apply(IMAGE)


def tilt(a):
    """How much brighter the right-hand edge is than the left."""
    f = a.astype(np.float32)
    return float(f[:, -40:].mean() - f[:, :40].mean())


check("the gradient is largely gone", abs(tilt(flat)) < abs(tilt(IMAGE)) * 0.25,
      f"{tilt(IMAGE):.0f} -> {tilt(flat):.0f}")
check("but the specimen is not flattened away", flat.max() > np.percentile(flat, 99),
      "the blobs went with the background")
check("and dim areas stay dim rather than going black", flat.min() > 0,
      str(flat.min()))

print("\n== gamma is in the lookup table, and lifts the dim end ==")
ramp_plain = Enhancement().ramp(0.0, 1.0)
ramp_gamma = Enhancement(gamma=2.0).ramp(0.0, 1.0)
check("the ends are pinned", abs(ramp_gamma[0]) < 1e-6 and abs(ramp_gamma[-1] - 255) < 0.01,
      f"{ramp_gamma[0]:.2f} .. {ramp_gamma[-1]:.2f}")
mid = len(ramp_plain) // 4
check("and the dim quarter is lifted", ramp_gamma[mid] > ramp_plain[mid] * 1.3,
      f"{ramp_plain[mid]:.0f} -> {ramp_gamma[mid]:.0f}")
check("gamma alone is not a pixel operation", not Enhancement(gamma=2.0).is_spatial())
check("but it is not the identity either", not Enhancement(gamma=2.0).is_identity())

print("\n== the order is fixed, and the settings are a cache key ==")
a = Enhancement(denoise="median", deblur="deconvolve", background=True, gamma=1.4)
b = Enhancement(denoise="median", deblur="deconvolve", background=True, gamma=1.4)
check("equal settings share a key", a.key() == b.key())
check("a different one does not", a.key() != Enhancement(denoise="off").key())
check("the description names every part",
      all(word in a.describe() for word in ("median", "deconvolve", "background", "gamma")),
      a.describe())

print("\n== the scan view and the image viewer agree, pixel for pixel ==")
# The same picture through the mosaic and through the composite must come out
# identical, or a scan adjusted while it ran would change when re-opened.
work = Enhancement(denoise="median", deblur="sharpen", gamma=1.5)
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    path = folder / "r000_c000_ch385.tif"
    tifffile.imwrite(str(path), IMAGE)
    comp = load_layers([path])
    comp.layers[0].black, comp.layers[0].white = 0.0, 0.6
    comp.enhance = work
    from_viewer = comp.render()

    m = Mosaic([(0.0, 0.0)], (W * 1.0, H * 1.0), ["385"], max_px=max(W, H),
               align=False, flatten=False, blend=False,
               colours={"385": comp.layers[0].colour})
    m.add("385", 0.0, 0.0, m.thumbnail(IMAGE))
    m.flush()
    m.views["385"].black, m.views["385"].white = 0.0, 0.6
    m.set_enhancement(work)
    from_scan = m.render()

check("both windows produce the same size",
      from_scan.shape == from_viewer.shape, f"{from_scan.shape} vs {from_viewer.shape}")
check("and the same pixels", np.array_equal(from_scan, from_viewer),
      f"{100 * np.mean(from_scan != from_viewer):.2f}% of pixels differ")

print("\n== processing is display-only: the measurement is untouched ==")
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    path = folder / "r000_c000_ch385.tif"
    tifffile.imwrite(str(path), IMAGE)
    comp = load_layers([path])
    comp.enhance = Enhancement(denoise="median", deblur="deconvolve")
    comp.render()
    check("the layer still holds what was read from disk",
          np.array_equal(comp.layers[0].data, IMAGE))
    check("and the file on disk is unchanged",
          np.array_equal(tifffile.imread(str(path)), IMAGE))

    # Saving, though, is defined as writing what is displayed.
    out = comp.save(folder / "processed.tif", keep_16bit=True)
    saved = tifffile.imread(str(out))
    check("a saved single channel carries the processing",
          not np.array_equal(saved, IMAGE) and saved.dtype == np.uint16)
    import json
    with tifffile.TiffFile(str(out)) as tf:
        meta = json.loads(tf.pages[0].description)["fathomscan"]
    check("and the file says what was done to it",
          "median" in meta.get("processing", ""), str(meta.get("processing")))

print("\n== the control bar drives it, and resets ==")
from fathomscan.widgets import EnhanceBar  # noqa: E402

bar = EnhanceBar()
seen = []
bar.changed.connect(lambda e: seen.append(e))
bar.denoise.setCurrentText("median")
bar.deblur.setCurrentText("deconvolve")
bar.background.setChecked(True)
bar.gamma.setValue(160)
app.processEvents()
check("every control emits", len(seen) == 4, str(len(seen)))
last = seen[-1]
check("and the settings arrive intact",
      last.denoise == "median" and last.deblur == "deconvolve"
      and last.background and abs(last.gamma - 1.6) < 1e-9,
      last.describe())
check("the readout follows the slider", bar.lbl_gamma.text() == "1.60", bar.lbl_gamma.text())
bar.reset()
app.processEvents()
check("reset returns to no processing", seen[-1].is_identity(), seen[-1].describe())

print("\n== a heavy setting still redraws fast enough to use ==")
import time  # noqa: E402

plane = np.clip(rng.random((750, 1200)) * 20000 + 2000, 0, 65535).astype(np.uint16)
for label, work in (("median", Enhancement(denoise="median")),
                    ("deconvolve", Enhancement(deblur="deconvolve")),
                    ("median + deconvolve", Enhancement(denoise="median", deblur="deconvolve"))):
    t0 = time.perf_counter()
    work.apply(plane)
    dt = (time.perf_counter() - t0) * 1000
    print(f"  {label:22s} {dt:6.0f} ms on a {plane.shape[1]} x {plane.shape[0]} plane")
    check(f"{label} is usable interactively", dt < 1500, f"{dt:.0f} ms")

print("\n== zooming in keeps the processing, and the archive never gets it ==")
# The zoomed view fetches the saved frames and draws them over the overview.
# It used to draw them raw, so denoise and deblur silently switched themselves
# off at exactly the magnification where they matter.
import tifffile as _tf  # noqa: E402

from fathomscan.detail import DetailRenderer, plan_from_mosaic  # noqa: E402
from fathomscan.stitch import stitch_jobs  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    paths = []
    for i in range(2):
        path = folder / f"r000_c{i:03d}_ch385.tif"
        _tf.imwrite(str(path), IMAGE)
        paths.append(str(path))

    m = Mosaic([(0.0, 0.0), (W * 0.8, 0.0)], (W * 1.0, H * 1.0), ["385"],
               max_px=200, align=False, flatten=False, blend=True)
    for (x, y), path in zip([(0.0, 0.0), (W * 0.8, 0.0)], paths):
        m.add("385", x, y, m.thumbnail(_tf.imread(path)), source=path)
    m.flush()
    m.views["385"].black, m.views["385"].white = 0.0, 0.7

    def detail_rgb(mosaic):
        plan = plan_from_mosaic(mosaic)
        return DetailRenderer().render(plan, 20.0, 20.0, 90.0, 70.0, 280, 200)

    raw = detail_rgb(m)
    check("the zoomed view draws something", raw is not None and raw.any())

    work = Enhancement(denoise="median", deblur="sharpen", gamma=1.6)
    m.set_enhancement(work)
    processed = detail_rgb(m)
    check("the plan carries the processing",
          plan_from_mosaic(m).enhance.key() == work.key())
    check("and the zoomed pixels change with it",
          not np.array_equal(raw, processed),
          "the detail view ignored the settings")

    # Gamma alone must reach it too - it lives in the lookup table, not in the
    # pixel pass, so it is the one that would quietly go missing.
    m.set_enhancement(Enhancement(gamma=2.5))
    gamma_only = detail_rgb(m)
    check("gamma reaches the zoomed view as well",
          not np.array_equal(raw, gamma_only) and gamma_only.mean() > raw.mean(),
          f"{raw.mean():.1f} -> {gamma_only.mean():.1f}")

    # ...and none of it may reach a file.
    m.set_enhancement(work)
    jobs = stitch_jobs(m)
    check("a stitch job is planned", len(jobs) == 1, str(len(jobs)))
    check("the saved stitch does NOT inherit the display processing",
          jobs[0].plan.enhance.is_identity(), jobs[0].plan.enhance.describe())

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All enhancement checks passed.")
