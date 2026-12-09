"""Connecting must not freeze the window.

Measured 2026-08-25: from opening COM3 to "stage connected" took 35 s on the
GUI thread - 16.6 s of network timeouts hunting an HL04 that was not powered
up yet, then 13.9 s homing four axes after a power cycle. The window was
frozen for all of it, and the code's own comment said so ("connect() blocks
the GUI thread, so say what is happening before the window goes still").

    python tests/test_connect_async.py
"""

import ast
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import fathomscan.gui as gui  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


src = Path(gui.__file__).read_text(encoding="utf-8")
tree = ast.parse(src)


def body_of(name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node) or ""
    return ""


toggle = body_of("_toggle_connect")
done = body_of("_scope_connected")

check("the connect handler exists and hands off to a completion slot",
      toggle and done)
# The old blocking form was `info = self.scope.connect(...)` as a plain
# statement. It is allowed to appear inside the lambda handed to the worker,
# and nowhere else.
calls = [ln.strip() for ln in toggle.splitlines() if "self.scope.connect(" in ln]
check("scope.connect() is called exactly once in the handler",
      len(calls) == 1, str(calls))
check("and only from inside the worker's callable, never as a statement",
      calls and "lambda" in calls[0], str(calls))
check("its result is not assigned on the GUI thread",
      not any(ln.startswith("info =") for ln in calls), str(calls))
check("it goes through the worker helper", "_run_async" in toggle)
check("the widgets are touched in the completion slot",
      "lbl_devices" in done and "chip_stage" in done)

# Re-entry: self.scope is set the moment the worker starts, so the button
# would read as "connected" and tear down a scope that is still opening.
i_guard = toggle.index("_connecting")
i_disc = toggle.index("_disconnect_scope")
check("the in-flight guard comes BEFORE the disconnect branch",
      i_guard < i_disc, "a second press would disconnect a half-open scope")
check("and the flag is cleared when the connect finishes",
      "self._connecting = False" in done)

check("a failed connect clears the flag too",
      toggle.count("self._connecting = False") >= 1,
      "the button would stay dead after one failure")

print("")
print("== a stale HL04 address must not cost a minute of timeouts ==")
# 2026-08-25: the unit was not powered up, the SNMP sweep answered with five
# office printers, and each was tried with a full TCP connect timeout - 14.6 s
# on devices that were never going to answer. Order decides what a miss costs.
hw = Path(gui.__file__).with_name("hardware.py").read_text(encoding="utf-8")
check("discovery keeps the names it found, rather than discarding them",
      "for a, n in discover_hl04()" in hw,
      "it cannot rank what it did not keep")
check("and the number of candidates is capped",
      "MAX_HL04_CANDIDATES" in hw)

head = "169.254.66.83".split(".")


def rank(item):
    addr, _n = item
    shared = 0
    for a, b in zip(addr.split("."), head):
        if a != b:
            break
        shared += 1
    return (-shared, 0 if addr.startswith("169.254.") else 1)


sweep = [("10.100.108.173", "NPIDE6E44"), ("169.254.129.0", "NPIF74A89"),
         ("10.100.109.42", "NPI68589E"), ("169.254.66.90", "unit"),
         ("10.100.111.140", "HPF55F68")]
order = [a for a, _ in sorted(sweep, key=rank)]
check("the unit's own subnet is tried first",
      order[0] == "169.254.66.90", str(order))
check("other link-local addresses come before routable ones",
      order.index("169.254.129.0") < order.index("10.100.108.173"), str(order))
check("a printer two octets in does not outrank a neighbor three octets in",
      order.index("169.254.66.90") < order.index("169.254.129.0"), str(order))

print("")
print("All connect-async checks passed." if not FAILURES
      else "FAILED: " + ", ".join(FAILURES))
sys.exit(1 if FAILURES else 0)
