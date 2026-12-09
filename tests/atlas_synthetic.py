"""A synthetic BrainGlobe atlas and slides of sections cut from it, for the atlas tests.

The atlas (50-um voxels, 8 x 5 x 7 mm): an ellipsoid brain, its dorsal and ventral halves, a core whose size
and depth change from front to back, a wedge whose top edge rises toward the sides and toward the front, and a frontal pole - so
coronal planes differ along the anterior-posterior axis, sagittal planes along the left-right one, and a
sagittal section's front is not its back. Sections are drawn
from the smooth shapes (tissue has no voxel staircases), one brightness per region, on glass.
"""
import json
from pathlib import Path

import numpy as np
import tifffile

RES = 50.0
SHAPE = (160, 100, 140)                        # ap, dv, ml
NAME = "test_mouse_50um"
CENTRE = np.array([4000.0, 2500.0, 3500.0])
SEMI = np.array([3600.0, 2100.0, 3000.0])
VALUES = {100: 1000.0, 200: 2000.0, 300: 3000.0, 400: 1500.0, 500: 2500.0}
GLASS = 100.0
UM_PX = 10.0


def atlas_labels(pts) -> np.ndarray:
    """The synthetic atlas's label at asr points (um)."""
    pts = np.asarray(pts, float)
    inside = np.sum(((pts - CENTRE) / SEMI) ** 2, -1) <= 1.0
    lab = np.where(pts[..., 1] < CENTRE[1], 100, 200)
    wedge = pts[..., 1] >= 3200.0 - 0.35 * np.abs(pts[..., 2] - CENTRE[2]) + 0.1 * (pts[..., 0] - CENTRE[0])
    lab = np.where(wedge, 400, lab)
    r = np.hypot(pts[..., 1] - (1600.0 + 0.35 * pts[..., 0]), pts[..., 2] - CENTRE[2])
    lab = np.where(r <= 300.0 + 0.12 * pts[..., 0], 300, lab)
    lab = np.where(pts[..., 0] < 1100.0, 500, lab)                 # the frontal pole
    return np.where(inside, lab, 0)


def values_of(labels) -> np.ndarray:
    out = np.full(np.shape(labels), GLASS, np.float32)
    for k, v in VALUES.items():
        out[np.asarray(labels) == k] = v
    return out


def make_atlas(root: Path) -> Path:
    folder = Path(root) / f"{NAME}_v1.0"
    folder.mkdir(parents=True)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij"), -1)
    lab = atlas_labels((idx + 0.5) * RES).astype(np.uint16)       # each voxel labeled at its center
    tifffile.imwrite(str(folder / "annotation.tiff"), lab)
    tifffile.imwrite(str(folder / "reference.tiff"), values_of(lab).astype(np.uint16) * (lab > 0))
    structures = [
        {"id": 997, "acronym": "root", "name": "root", "structure_id_path": [997], "rgb_triplet": [255, 255, 255]},
        {"id": 8, "acronym": "grey", "name": "Gray matter", "structure_id_path": [997, 8], "rgb_triplet": [190, 190, 190]},
        {"id": 100, "acronym": "D", "name": "Dorsal", "structure_id_path": [997, 8, 100], "rgb_triplet": [80, 160, 220]},
        {"id": 200, "acronym": "V", "name": "Ventral", "structure_id_path": [997, 8, 200], "rgb_triplet": [220, 120, 80]},
        {"id": 300, "acronym": "C", "name": "Core", "structure_id_path": [997, 8, 200, 300], "rgb_triplet": [120, 220, 90]},
        {"id": 400, "acronym": "W", "name": "Wedge", "structure_id_path": [997, 8, 400], "rgb_triplet": [200, 90, 200]},
        {"id": 500, "acronym": "F", "name": "Frontal pole", "structure_id_path": [997, 8, 500], "rgb_triplet": [240, 200, 60]},
    ]
    (folder / "structures.json").write_text(json.dumps(structures))
    (folder / "metadata.json").write_text(json.dumps({
        "name": NAME, "citation": "synthetic", "atlas_link": "", "species": "Mus musculus", "symmetric": True,
        "resolution": [RES] * 3, "orientation": "asr", "version": "1.0", "shape": list(SHAPE)}))
    return folder


def draw_section(placement, box_hw: tuple, blob=None) -> tuple:
    """A section of h x w pixels (UM_PX each) cut where `placement` says (landmarks included): its image,
    the smooth shapes' labels at each pixel's center, and - with `blob` (center in asr um, radius um,
    brightness) - an 'injection': a ball of extra signal, for one channel (else zeros)."""
    h, w = box_hw
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    half = (w * UM_PX / 2.0, h * UM_PX / 2.0)
    xy = np.stack([(xx + 0.5) * UM_PX - half[0], (yy + 0.5) * UM_PX - half[1]], -1)
    pts = placement.atlas_points(xy, half)
    drawn = atlas_labels(pts)
    extra = np.zeros(drawn.shape, np.float32)
    if blob is not None:
        centre, radius, value = blob
        r = np.linalg.norm(pts - np.asarray(centre, float), axis=-1)
        extra = np.where((r <= radius) & (drawn > 0), value, 0.0).astype(np.float32)
    return values_of(drawn), drawn, extra


def make_slide(folder: Path, placements: list, box_hw: tuple, gap: int = 120, margin: int = 100,
               on_its_side: bool = False, rng=None, blob=None, per_row: int = 0) -> list:
    """A slide of sections drawn from their placements, in one row (or rows of `per_row`); writes
    stitched_ch385.tif and stitched_ch473.tif (half as bright, plus the `blob` injection, if any) into
    `folder` and returns the sections' boxes (in the upright view). On its side: stored turned a quarter,
    as the stage sees sections lying sideways."""
    rng = rng or np.random.default_rng(5)
    h, w = box_hw
    n = len(placements)
    cols = per_row or n
    rows = -(-n // cols)
    view = np.full((rows * h + (rows - 1) * gap + 2 * margin, cols * w + (cols - 1) * gap + 2 * margin), GLASS,
                   np.float32)
    inj = np.zeros(view.shape, np.float32)
    boxes = []
    for i, pl in enumerate(placements):
        r0, c0 = margin + (i // cols) * (h + gap), margin + (i % cols) * (w + gap)
        img, _drawn, extra = draw_section(pl, box_hw, blob)
        view[r0:r0 + h, c0:c0 + w] = img
        inj[r0:r0 + h, c0:c0 + w] = extra
        boxes.append((r0, c0, r0 + h, c0 + w))
    view += rng.normal(0, 15, view.shape).astype(np.float32)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for ch, gain in (("385", 1.0), ("473", 0.5)):
        data = np.clip(view * gain + (inj if ch == "473" else 0.0), 0, 65535)
        if on_its_side:
            data = np.rot90(data, 1)
        tifffile.imwrite(str(folder / f"stitched_ch{ch}.tif"), data.astype(np.uint16),
                         resolution=(1e4 / UM_PX, 1e4 / UM_PX), resolutionunit="CENTIMETER")
    return boxes
