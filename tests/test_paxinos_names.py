"""Region names shown with the familiar Franklin-Paxinos name first (atlas.paxinos_first, Atlas.shown): the Kim lab
atlas's "A24b (Cg1)" shown as "Cg1 (A24b)", its layers' "A24b (Cg1)-5" as "Cg1-5 (A24b)"; other acronyms as they
are, and Atlas.acronym (what files keep) unchanged.

    python tests/test_paxinos_names.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fathomscan import atlas as A  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


for a, want in (("A24b (Cg1)", "Cg1 (A24b)"), ("A24b2 (Cg1)", "Cg1 (A24b2)"), ("A24a (IL)", "IL (A24a)"),
                ("A32 (PrL)", "PrL (A32)"), ("A24b (Cg1)-5", "Cg1-5 (A24b)"), ("A24a (IL)-2/3", "IL-2/3 (A24a)"),
                ("A29-30 (RS)", "RS (A29-30)"), ("M2", "M2"), ("CA1", "CA1"), ("root", "root"), ("", "")):
    check(f"{a!r} shown as {want!r}", A.paxinos_first(a) == want, A.paxinos_first(a))
at = SimpleNamespace(structures={1: {"acronym": "A24b (Cg1)", "name": "Cingulate cortex, area 24b"}})
check("Atlas.shown names it so; Atlas.acronym (files) unchanged",
      A.Atlas.shown(at if hasattr(at, "acronym") else type("X", (), {"structures": at.structures,
                                                                    "acronym": A.Atlas.acronym})(), 1) == "Cg1 (A24b)"
      and A.Atlas.acronym(at, 1) == "A24b (Cg1)")
print()
print("FAILED: " + ", ".join(FAILURES) if FAILURES else "all passed")
sys.exit(1 if FAILURES else 0)
