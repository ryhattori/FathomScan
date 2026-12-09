"""Opening saved images, merging the channels, and saving the result.

The merge has to be the same arithmetic the live mosaic uses, or the picture
someone adjusts after a scan will not match the one they watched during it.
The scale bar has to say the truth at every zoom - a bar that is merely
decorative is worse than no bar.

    python tests/test_compose.py
"""

import json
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

from fathomscan.compose import (  # noqa: E402
    Composite, Layer, channel_of, group_by_field, load_layers, pixel_size_of,
)
from fathomscan.widgets import scale_bar_length  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
rng = np.random.default_rng(7)
H, W = 240, 320
UM_PER_PX = 0.68


def write(folder, name, gain=1.0, scale=True):
    a = np.clip(rng.random((H, W)) * 20_000 * gain + 1_500, 0, 65535).astype(np.uint16)
    kwargs = dict(resolution=(1e4 / UM_PER_PX, 1e4 / UM_PER_PX),
                  resolutionunit="CENTIMETER") if scale else {}
    tifffile.imwrite(str(folder / name), a, **kwargs)
    return folder / name


print("== the channel is read off the filename, however it was written ==")
for name, want in (("r000_c001_ch385.tif", "385"), ("stitched_ch473.tif", "473"),
                   ("overview_ch568.tif", "568"), ("DAPI_405nm.tif", "405"),
                   ("holiday_photo.tif", None)):
    check(f"{name} -> {want}", channel_of(name) == want, str(channel_of(name)))

print("\n== a field's channels are found together ==")
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    for tile in ("r000_c000", "r000_c001"):
        for ch in ("385", "473", "568"):
            write(folder, f"{tile}_ch{ch}.tif")
    groups = group_by_field(sorted(folder.glob("*.tif")))
    check("one group per field", len(groups) == 2, str(list(groups)))
    check("three channels in each", all(len(v) == 3 for v in groups.values()),
          str({k: len(v) for k, v in groups.items()}))

print("\n== opening images merges them, in their own colors ==")
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    paths = [write(folder, f"r000_c000_ch{ch}.tif", gain=g)
             for ch, g in (("385", 1.0), ("473", 0.6), ("568", 0.3))]
    comp = load_layers(paths)
    check("one layer per file", len(comp.layers) == 3, str(len(comp.layers)))
    check("named by channel", [lay.name for lay in comp.layers] == ["385", "473", "568"],
          str([lay.name for lay in comp.layers]))
    check("in the composite colors (385 cyan, 473 green, 568 red)",
          [lay.colour for lay in comp.layers] == [(0, 255, 255), (0, 255, 0), (255, 0, 0)],
          str([lay.colour for lay in comp.layers]))
    check("the pixel size came out of the file",
          comp.um_per_px is not None and abs(comp.um_per_px - UM_PER_PX) < 1e-3,
          str(comp.um_per_px))
    check("levels were set on opening, not left wide open",
          all(0.0 < lay.black < lay.white < 1.0 for lay in comp.layers),
          str([(round(lay.black, 3), round(lay.white, 3)) for lay in comp.layers]))

    rgb = comp.render()
    check("the merge is RGB, the size of the images", rgb.shape == (H, W, 3), str(rgb.shape))
    check("and uses the whole range", rgb.max() > 200, str(rgb.max()))

    # Hiding a channel must remove exactly that color and leave the others.
    before = comp.render().astype(int)
    comp.layers[2].visible = False               # 568 is the red one
    after = comp.render().astype(int)
    check("hiding a channel drops its color", after[..., 0].max() < before[..., 0].max(),
          f"red max {before[..., 0].max()} -> {after[..., 0].max()}")
    check("and leaves the others alone",
          np.array_equal(after[..., 1], before[..., 1]),
          "the green channel changed when red was hidden")
    comp.layers[2].visible = True

    # The levels are the same arithmetic the mosaic uses.
    lay = comp.layers[0]
    lay.black, lay.white = 0.0, 1.0
    wide = comp.render()[..., 1].mean()
    lay.black, lay.white = 0.0, 0.25             # a quarter of the range -> brighter
    narrow = comp.render()[..., 1].mean()
    check("narrowing the window brightens the picture", narrow > wide,
          f"{wide:.1f} -> {narrow:.1f}")
    lay.auto_levels()

    print("\n== saving keeps the pixel size, and one channel keeps its depth ==")
    out = comp.save(folder / "merged.tif")
    saved = tifffile.imread(str(out))
    check("a merge is saved as RGB", saved.shape == (H, W, 3), str(saved.shape))
    check("the pixel size is in the file", pixel_size_of(out) is not None
          and abs(pixel_size_of(out) - UM_PER_PX) < 1e-3, str(pixel_size_of(out)))
    with tifffile.TiffFile(str(out)) as tf:
        meta = json.loads(tf.pages[0].description)["fathomscan"]
    check("and what produced it is recorded", len(meta["layers"]) == 3
          and meta["layers"][0]["name"] == "385", str(meta["layers"])[:80])

    for lay in comp.layers[1:]:
        lay.visible = False
    single = comp.save(folder / "one.tif", keep_16bit=True)
    grey = tifffile.imread(str(single))
    check("one visible channel is saved 16-bit, not flattened to a picture",
          grey.dtype == np.uint16 and grey.shape == (H, W), f"{grey.dtype} {grey.shape}")
    check("and it is the original data, untouched by the display levels",
          np.array_equal(grey, comp.layers[0].data))
    for lay in comp.layers:
        lay.visible = True
    check("with several visible there is no 16-bit answer to give",
          comp.render_grey() is None)

    png = comp.save(folder / "merged.png")
    check("a PNG can be written too", Path(png).exists() and Path(png).stat().st_size > 0)

print("\n== images that are not the same field are refused, with the sizes named ==")
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    a = write(folder, "a_ch385.tif")
    odd = np.zeros((H // 2, W), np.uint16)
    tifffile.imwrite(str(folder / "b_ch473.tif"), odd)
    try:
        load_layers([a, folder / "b_ch473.tif"])
        refused = ""
    except ValueError as exc:
        refused = str(exc)
    check("a mismatched size is rejected", bool(refused), "it was merged anyway")
    check("and the message says both sizes", "320" in refused and "120" in refused, refused)

print("\n== an 8-bit or RGB file can still be opened ==")
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    tifffile.imwrite(str(folder / "eight_ch385.tif"),
                     (rng.random((H, W)) * 255).astype(np.uint8))
    tifffile.imwrite(str(folder / "colour_ch473.tif"),
                     (rng.random((H, W, 3)) * 255).astype(np.uint8))
    comp = load_layers(sorted(folder.glob("*.tif")))
    check("both were loaded", len(comp.layers) == 2, str(len(comp.layers)))
    check("as 16-bit planes of the same size",
          all(lay.data.dtype == np.uint16 and lay.data.shape == (H, W)
              for lay in comp.layers),
          str([(lay.data.dtype, lay.data.shape) for lay in comp.layers]))
    check("no pixel size is invented when the file does not say",
          comp.um_per_px is None, str(comp.um_per_px))

print("\n== the scale bar reads the truth at every zoom ==")
# A bar is only useful if the number on it matches the pixels it spans.
for um_per_screen_px in (0.0002, 0.0034, 0.017, 0.68, 2.5, 8.8, 61.0, 480.0):
    length_um, text, px = scale_bar_length(um_per_screen_px)
    value = float(text.split()[0])
    unit = text.split()[1]
    in_um = value * {"nm": 1e-3, "µm": 1.0, "mm": 1e3}[unit]
    ok_len = abs(in_um - length_um) < 1e-6
    ok_px = abs(px * um_per_screen_px - length_um) < 1e-6
    ok_size = 70 <= px <= 400
    ok_round = abs(value / (10 ** np.floor(np.log10(value))) - round(value / (10 ** np.floor(np.log10(value))))) < 1e-9
    check(f"{um_per_screen_px:>8.4f} um/px -> {text:>8s} across {px:5.0f} px",
          ok_len and ok_px and ok_size and ok_round,
          f"length {length_um} um, {px:.1f} px")
check("an unknown scale draws nothing", scale_bar_length(0.0)[2] == 0.0)
check("and so does a nonsense one", scale_bar_length(float('nan'))[2] == 0.0)

print("\n== the viewer window shows it and can be adjusted ==")
from fathomscan.imagewindow import ImageWindow  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    paths = [write(folder, f"r000_c000_ch{ch}.tif") for ch in ("385", "473", "568")]
    comp = load_layers(paths)
    win = ImageWindow(comp, "test")
    win.resize(900, 700)
    win.show()
    app.processEvents()
    check("the image is on screen", not win.view.pixmap().isNull())
    check("the view knows the pixel size, so the bar is real",
          win.view.um_per_px() is not None
          and abs(win.view.um_per_px() - UM_PER_PX) < 1e-3, str(win.view.um_per_px()))
    check("one control row per channel plus the buttons",
          len(win._rows) == 3, str(len(win._rows)))
    check("the readout names what is shown", "385" in win.lbl.text()
          and "um/px" in win.lbl.text(), win.lbl.text())

    win._set_levels(comp.layers[0], 100, 400)
    app.processEvents()
    check("dragging a slider reaches the layer",
          abs(comp.layers[0].black - 0.1) < 1e-9 and abs(comp.layers[0].white - 0.4) < 1e-9,
          f"{comp.layers[0].black} / {comp.layers[0].white}")
    win._set_visible(comp.layers[1], False)
    app.processEvents()
    check("unticking a channel hides it", not comp.layers[1].visible
          and "473" not in win.lbl.text(), win.lbl.text())
    win._auto_all()
    app.processEvents()
    check("Auto all resets every window",
          all(0.0 <= lay.black < lay.white <= 1.0 for lay in comp.layers))
    win.close()

print("\n== a big image is previewed decimated, and the bar follows ==")
big = Composite(layers=[Layer(name="385",
                             data=np.zeros((7000, 9000), np.uint16),
                             colour=(0, 255, 255))], um_per_px=0.68)
win = ImageWindow(big, "big")
app.processEvents()
check("the preview is not the full 63 megapixels",
      win.view.pixmap().width() <= 3000, str(win.view.pixmap().width()))
check("and the bar is scaled to match what is drawn",
      win.view.um_per_px() is not None and win.view.um_per_px() > UM_PER_PX,
      str(win.view.um_per_px()))
check("the label says it is decimated", "shown at 1/" in win.lbl.text(), win.lbl.text())
win.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All compose and scale-bar checks passed.")
