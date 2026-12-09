"""No test may touch the real instrument's settings or calibration.

On 2026-08-24 tests/test_placement_loop.py built a MainWindow without
importing _isolate and called the closed-loop correction on a synthetic
-4.1 px residual. It wrote to the user's own calibration.json - three runs
compounding fov_scale from 1.002271 to 1.009615 - and nothing failed,
because writing the wrong file is not an error.

    python tests/test_isolation_guard.py
"""

import ast
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
FAILURES = []

for path in sorted(TESTS.glob("test_*.py")):
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    builds = any(isinstance(n, ast.Name) and n.id == "MainWindow"
                 for n in ast.walk(tree))
    if not builds:
        continue
    imports = [n for n in ast.walk(tree)
               if isinstance(n, ast.Import)
               and any(a.name == "_isolate" for a in n.names)]
    if not imports:
        print(f"  FAIL  {path.name} builds a MainWindow without importing _isolate")
        FAILURES.append(path.name)
        continue
    # and it must come BEFORE the window is imported, or the environment is
    # already read by then
    gui_line = min((n.lineno for n in ast.walk(tree)
                    if isinstance(n, ast.ImportFrom)
                    and (n.module or "").endswith("gui")), default=10 ** 6)
    if imports[0].lineno > gui_line:
        print(f"  FAIL  {path.name} imports _isolate after fathomscan.gui")
        FAILURES.append(path.name)
    else:
        print(f"  PASS  {path.name}")

print("")
print("All isolation checks passed." if not FAILURES
      else "FAILED: " + ", ".join(FAILURES))
sys.exit(1 if FAILURES else 0)
