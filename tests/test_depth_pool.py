"""DEPTH's per-section fits in the fit's processes (atlas._DepthPool).

  - DEPTH hands make_entries a fixed share of the sections for each process: they go a section a job instead, the
    largest first, each after DEPTH's own worker start-up - and come back as DEPTH's shares, in its order: the same
    entries as its own map gives
  - any other job goes as DEPTH sent it
  - the fit's processes: 8 of 12 CPU threads where DEPTH shares its masks (place._padded_masks), else 6

DEPTH is stood in for (depth_registration.place: its worker start-up and per-share jobs), the pool by threads.

    python tests/test_depth_pool.py
"""

import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def main():
    import _isolate  # noqa: F401  - scratch settings, never the user's
    import numpy as np

    from fathomscan import atlas as A

    place = types.ModuleType("depth_registration.place")
    calls, inits = [], []

    def _init_worker(settings, threads, folder=None):
        inits.append((settings, threads, folder))

    def _make_entries_w(args):                                  # make_entries: each section on its own
        secs, pieces, scale, debug = args
        calls.append([s["nr"] for s in secs])
        return [{"nr": s["nr"], "_index": s["index"], "fit": float(s["raw6"].sum()) * scale, "pieces": pieces}
                for s in secs]
    place._init_worker, place._make_entries_w = _init_worker, _make_entries_w
    pkg = types.ModuleType("depth_registration")
    pkg.place = place
    sys.modules["depth_registration"], sys.modules["depth_registration.place"] = pkg, place

    print("== make_entries' shares ==")
    rng = np.random.default_rng(1)
    secs = [{"nr": k + 1, "index": k, "raw6": np.ones((int(rng.integers(10, 80)),) * 2, np.float32)}
            for k in range(13)]
    workers = 4
    args = [(secs[j::workers], True, 0.9, False) for j in range(workers)]     # as DEPTH's _entries hands them out
    own = [_make_entries_w(a) for a in args]
    calls.clear()
    with ThreadPoolExecutor(1) as pool:                         # one at a time: the order they are sent in
        got = A._DepthPool(pool, ({"s": 1}, 2, "models")).map(_make_entries_w, iter(args))
    check("the same entries, in DEPTH's shares and order", got == own)
    check("a section a job", len(calls) == len(secs) and all(len(c) == 1 for c in calls), str(calls))
    size = {s["nr"]: s["raw6"].size for s in secs}
    check("the largest first", [size[c[0]] for c in calls] == sorted(size.values(), reverse=True))
    check("each after DEPTH's worker start-up, with the settings it would have had",
          len(inits) == len(secs) and all(i == ({"s": 1}, 2, "models") for i in inits), str(inits[:2]))

    print("\n== how many of the fit's processes ==")
    cpus = os.cpu_count() or 2
    was, A.FIT_PROCESSES = A.FIT_PROCESSES, 0
    A._SHARED_MASKS[:] = [False]
    own = A._fit_processes()
    A._SHARED_MASKS[:] = [True]
    shared = A._fit_processes()
    A._SHARED_MASKS[:], A.FIT_PROCESSES = [], was
    check("each holding DEPTH's masks: half the CPU's threads, at most 6", own == max(1, min(6, cpus // 2)), str(own))
    check("the masks shared: two thirds, at most 8", shared == max(1, min(8, cpus * 2 // 3)), str(shared))

    print("\n== any other job ==")
    seen = []

    def _read_sections_w(a):
        seen.append(a)
        return a * 2
    place._read_sections_w = _read_sections_w
    with ThreadPoolExecutor(2) as pool:
        got = list(A._DepthPool(pool, ({}, 1, None)).map(_read_sections_w, [1, 2, 3]))
    check("as DEPTH sent it", got == [2, 4, 6] and sorted(seen) == [1, 2, 3], f"{got} {seen}")

    if FAILURES:
        print(f"\nFAILED: {len(FAILURES)}")
        for f in FAILURES:
            print("  -", f)
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
