"""A combined atlas: one atlas's labels, and in the planes in front of its first labeled one another's.

On two synthetic BrainGlobe atlases on the same space (50 and 100 um): the first's labels start 1.1 mm into the
box (as the Kim lab's Franklin-Paxinos labels start at the olfactory bulb's middle), the second's at the front.

    python tests/test_atlas_combined.py
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_atlas_combined_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
from fathomscan import atlas as A  # noqa: E402

base_dir = S.make_atlas(TMP / "brainglobe")
ann = tifffile.imread(str(base_dir / "annotation.tiff"))
cut = 22                                                  # planes 0-21 (AP < 1100 um): no labels, as Kim's front
ann[:cut] = 0
tifffile.imwrite(str(base_dir / "annotation.tiff"), ann)

front_name = "test_front_100um"
front_dir = TMP / "brainglobe" / f"{front_name}_v1.0"
front_dir.mkdir(parents=True)
shape = tuple(n // 2 for n in S.SHAPE)
idx = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
lab = S.atlas_labels((idx + 0.5) * 100.0).astype(np.uint32)
lab[(lab == 500) & (idx[..., 1] >= shape[1] // 2)] = 777   # a region the first does not have: its ventral half
tifffile.imwrite(str(front_dir / "annotation.tiff"), lab)
tifffile.imwrite(str(front_dir / "reference.tiff"), (lab > 0).astype(np.uint16))
structs = json.loads((base_dir / "structures.json").read_text())
structs.append({"id": 777, "acronym": "Fv", "name": "Frontal pole, ventral", "structure_id_path": [997, 8, 500, 777],
                "rgb_triplet": [1, 2, 3]})
(front_dir / "structures.json").write_text(json.dumps(structs))
meta = json.loads((base_dir / "metadata.json").read_text())
meta.update({"name": "test_front", "resolution": [100.0] * 3, "shape": list(shape), "citation": "front"})
(front_dir / "metadata.json").write_text(json.dumps(meta))

A.COMBINED_ATLASES["test_combined_50um"] = (S.NAME, front_name)
print("== built from the two ==")
folder = A.download_atlas("test_combined_50um")             # both installed: built, nothing downloaded
check("built into the BrainGlobe folder", folder == A.installed_atlas("test_combined_50um"), str(folder))
c, b = A.Atlas.load("test_combined_50um"), A.Atlas.load(S.NAME)
got = np.asarray(c.annotation)
check("behind the first's front: its labels, unchanged", np.array_equal(got[cut:], np.asarray(b.annotation)[cut:]))
near = [np.minimum(((np.arange(n) + 0.5) * S.RES / 100.0).astype(int), m - 1)
        for n, m in zip((cut,) + S.SHAPE[1:], shape)]
want = lab[np.ix_(*near)]
want[want == 777] = 500
check("in front of it: the second's labels at the nearest voxel (a region the first lacks: its ancestor)",
      np.array_equal(got[:cut], want), f"{np.mean(got[:cut] == want):.3f}")
check("the front has labels at all, the lacking region among them",
      (got[:cut] == 500).sum() > 100 and (lab[:cut // 2] == 777).any(), str((got[:cut] == 500).sum()))
check("the first's reference brain and structures",
      np.array_equal(np.asarray(c.reference), np.asarray(b.reference)) and set(c.structures) == set(b.structures))
check("its metadata say what it was made from", c.metadata["combined_from"]["front_planes"] == front_dir.name
      and abs(c.metadata["combined_from"]["front_planes_um"][1] - cut * S.RES) < 1e-9)

print("== stray cortex (the Kim labels' Cg2 islands in the hypothalamus, 12 Nov 2026) ==")
st = {997: {"acronym": "root", "structure_id_path": [997]},
      315: {"acronym": "Isocortex", "structure_id_path": [997, 315]},
      41: {"acronym": "Cg2", "structure_id_path": [997, 315, 41]},
      42: {"acronym": "M2", "structure_id_path": [997, 315, 42]},
      60: {"acronym": "LH", "structure_id_path": [997, 60]},
      61: {"acronym": "TH", "structure_id_path": [997, 61]}}
for res in (25.0, 10.0):                                   # on the grid itself, and found on a coarser one
    k = int(round(25.0 / res))
    vol = np.zeros((40 * k, 40 * k, 40 * k), np.uint32)
    vol[2 * k:38 * k, 2 * k:38 * k, 2 * k:38 * k] = 60      # the brain: hypothalamus ...
    vol[2 * k:38 * k, 20 * k:38 * k, 2 * k:38 * k] = 61     # ... and thalamus
    vol[2 * k:38 * k, 2 * k:8 * k, 2 * k:38 * k] = 41       # a cortex along its top
    vol[2 * k:38 * k, 2 * k:8 * k, 20 * k:38 * k] = 42
    vol[20 * k:23 * k, 14 * k:17 * k, 10 * k:13 * k] = 41   # a stray island in LH
    vol[2 * k:4 * k, 30 * k:32 * k, 2 * k:4 * k] = 42       # a small piece at the brain's surface: kept
    before = vol.copy()
    done = A.clean_cortex_islands(vol, st, res)
    island = np.zeros(vol.shape, bool)
    island[20 * k:23 * k, 14 * k:17 * k, 10 * k:13 * k] = True
    check(f"{res:g} um: the island takes the label round it", (vol[island] == 60).all(),
          str(np.unique(vol[island])))
    check(f"{res:g} um: nothing else changes", np.array_equal(vol[~island], before[~island]),
          str((vol[~island] != before[~island]).sum()))
    check(f"{res:g} um: said what was done", len(done) == 1 and done[0]["label"] == "Cg2" and
          done[0]["became"] == "LH" and done[0]["voxels"] == island.sum(), str(done))
check("no isocortex in the structures: nothing done", A.clean_cortex_islands(before.copy(), {
    k_: v for k_, v in st.items() if k_ in (997, 60, 61)}, 25.0) == [])

print("")
shutil.rmtree(TMP, ignore_errors=True)
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
