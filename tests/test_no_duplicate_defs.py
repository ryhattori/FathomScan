"""No module may define the same thing twice.

On 2026-08-24 patching went wrong and gui.py ended up with THREE copies of
the illumination-calibration block. Python keeps the last definition, which
was the oldest and least correct one, so every fix landed in a copy that
never ran: the capture kept its binning bug and the measured profiles were
never written - and nothing in the log said so, because the code being read
was not the code being run.

    python tests/test_no_duplicate_defs.py
"""

import ast
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def duplicates(names):
    return sorted(n for n, k in Counter(names).items() if k > 1)


print("== every module defines each name once ==")
for path in sorted((ROOT / "fathomscan").glob("*.py")):
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    top = duplicates([n.name for n in tree.body
                      if isinstance(n, (ast.FunctionDef, ast.ClassDef))])
    check(f"{path.name}: no repeated top-level definition", not top, str(top))
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        methods = duplicates([m.name for m in node.body
                              if isinstance(m, (ast.FunctionDef,
                                                ast.AsyncFunctionDef))])
        check(f"{path.name}: {node.name} defines each method once",
              not methods, str(methods))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All duplicate-definition checks passed.")
