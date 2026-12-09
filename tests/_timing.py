"""Checks that hold only on a machine fast enough (23 Oct 2026).

A few checks time something on the wall clock - a redraw under 5 ms, a frame prepared under 80 ms, a simulated
stage paced by real time. GitHub's runners are slower and shared, so they missed those at random and every push's
run failed for it. On a runner (CI=true, which GitHub sets) a miss is reported, not failed; on the microscope PC,
where the numbers mean something, it fails as before.
"""
import os

ON_CI = os.environ.get("CI", "").lower() == "true"


def timed_check(check, label, cond, detail=""):
    """`check(label, cond, detail)`, except that on a CI runner a miss is only reported."""
    if cond or not ON_CI:
        return check(label, cond, detail)
    print(f"  SLOW  {label}  {detail}  (a timing check: reported, not failed, on a CI runner)")
    return None
