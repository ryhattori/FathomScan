"""Updates: whether a newer version is available, and installing it (no Qt here; the button is updatesdialog.py).

How a copy updates depends on how it was installed:

- "git" (a clone of the repository, used directly or installed with `pip install -e`): its branch's upstream is
  fetched with git, and the update is `git pull --ff-only`. A clone with changes of its own, or with commits the
  remote does not have, is reported and left alone.
- "package" (installed with pip from the repository's address, or by the Windows installer): the newest commit on
  GitHub's main branch is compared with the commit installed (PEP 610's direct_url.json, or the commit the
  installer's build stamped into the package, _build_info.py), and the update is
  `pip install --upgrade "<name>[extras] @ git+https://github.com/<repository>.git"`, with the extras installed now,
  then the same with `--force-reinstall --no-deps` (an upgrade leaves a copy of the same version number alone);
  a copy not installed with git (the Windows installer's) takes GitHub's archive of the new commit instead,
  `pip install --upgrade "<name>[extras] @ https://github.com/<repository>/archive/<commit>.zip"`, which needs no
  git on the PC (pip records that address, so the next check knows the commit).
- anything else is reported only.

The update itself runs once the program has closed, in a window of its own (launch), and starts the
program again. Both programs keep this file to the letter (FathomScan updates DEPTH with itself).
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

#: where GitHub's API is (a test points it at a stand-in server)
API_ENV = "UPDATES_API"
USER_AGENT = "updates-check"
TIMEOUT = 20


@dataclass(frozen=True)
class Program:
    name: str                 # as people call it
    dist: str                 # the name pip knows it by
    repo: str                 # owner/name on GitHub
    module: str               # a module of it, to find where it is installed
    start: str                # python -m <start> runs it
    branch: str = "main"


PROGRAMS = {
    "DEPTH": Program("DEPTH", "depth-registration", "ryhattori/DEPTH", "depth_registration", "depth_gui"),
    "FathomScan": Program("FathomScan", "fathomscan", "ryhattori/FathomScan", "fathomscan", "fathomscan"),
}


@dataclass
class State:
    """What is installed and what is on offer, for one program."""
    program: Program
    source: str = "unknown"                 # "git", "package" or "unknown"
    version: str = ""
    commit: str = ""                        # the installed commit, as far as it is known
    latest: str = ""                        # GitHub's newest commit on the branch (package)
    root: Optional[Path] = None             # the clone (git)
    update: bool = False                    # something newer exists
    can_update: bool = False                # and the Updates button can install it
    news: list = field(default_factory=list)       # what is new: one line per commit, newest first
    behind: int = 0
    note: str = ""                          # why it could not be checked, or cannot be updated here

    @property
    def summary(self) -> str:
        if self.update:
            n = self.behind or len(self.news)
            return f"{self.program.name}: {n} new change{'s' if n != 1 else ''}" if n else f"{self.program.name}: a newer version"
        return f"{self.program.name}: {self.note}" if self.note else f"{self.program.name}: up to date"


def api() -> str:
    return (os.environ.get(API_ENV, "").strip() or "https://api.github.com").rstrip("/")


def where(p: Program) -> Optional[Path]:
    """The folder of the program's package, or None when it is not installed here."""
    try:
        spec = importlib.util.find_spec(p.module)
    except (ImportError, ValueError):
        return None
    return Path(spec.origin).resolve().parent if spec and spec.origin else None


def installed(p: Program) -> bool:
    return where(p) is not None


def version(p: Program) -> str:
    try:
        return importlib.metadata.version(p.dist)
    except importlib.metadata.PackageNotFoundError:
        return ""


def _direct_url(p: Program) -> dict:
    try:
        text = importlib.metadata.distribution(p.dist).read_text("direct_url.json")
        return json.loads(text) if text else {}
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return {}


def from_git(p: Program) -> bool:
    """Whether pip installed the program from the repository's git address."""
    return bool(_direct_url(p).get("vcs_info", {}).get("commit_id"))


def _stamped_commit(p: Program) -> str:
    """The commit the Windows installer's build wrote into the package (_build_info.py), or ''. Read as text: the
    file is the build's, and an update from GitHub's archive leaves none."""
    here = where(p)
    try:
        text = (here / "_build_info.py").read_text(encoding="utf-8") if here else ""
    except OSError:
        return ""
    m = re.search(r"""COMMIT\s*=\s*['"]([0-9a-f]{40})['"]""", text)
    return m.group(1) if m else ""


def installed_commit(p: Program) -> str:
    """The commit installed, or '': the one pip installed from the repository's git address, else the one in the
    address of GitHub's archive pip installed, else the one the installer's build stamped into the package."""
    info = _direct_url(p)
    commit = str(info.get("vcs_info", {}).get("commit_id", ""))
    if commit:
        return commit
    m = re.search(r"github\.com/[^/]+/[^/]+/archive/([0-9a-f]{40})\.zip", str(info.get("url", "")))
    return m.group(1) if m else _stamped_commit(p)


def extras(p: Program, addresses: bool = True) -> list:
    """The extras of the program whose packages are all installed here (so an update keeps them). addresses=False:
    without the extras that name a package by its address (FathomScan's DEPTH, which needs git to install from
    there and is updated as a program of its own)."""
    try:
        dist = importlib.metadata.distribution(p.dist)
    except importlib.metadata.PackageNotFoundError:
        return []
    wanted: dict = {}
    by_address = set()
    for req in dist.requires or []:
        m = re.search(r"""extra\s*==\s*["']([^"']+)["']""", req)
        if not m:
            continue
        if re.match(r"[^;]*\s@\s", req):
            by_address.add(m.group(1))
        name = re.split(r"[\s\[<>=!~;@(]", req.strip(), 1)[0]
        if name.lower().replace("_", "-") != p.dist.lower():        # an extra that only names other extras
            wanted.setdefault(m.group(1), []).append(name)
    have = []
    for extra in dist.metadata.get_all("Provides-Extra") or []:
        names = wanted.get(extra, [])
        try:
            for name in names:
                importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        if names and (addresses or extra not in by_address):
            have.append(extra)
    return sorted(have)


def requirement(p: Program, commit: str = "") -> str:
    """What pip installs to update the program: its git address, or (commit given) GitHub's archive of that commit."""
    ex = extras(p, addresses=not commit)
    name = f"{p.dist}{'[' + ','.join(ex) + ']' if ex else ''}"
    if commit:
        return f"{name} @ https://github.com/{p.repo}/archive/{commit}.zip"
    return f"{name} @ git+https://github.com/{p.repo}.git"


def _quiet() -> dict:
    return {"creationflags": 0x08000000} if os.name == "nt" else {}          # no console window flashing up


def _git(root: Path, *args, timeout: float = TIMEOUT) -> str:
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace", **_quiet())
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else "git failed")
    return r.stdout.strip()


def _get(path: str):
    req = urllib.request.Request(api() + path, headers={"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:              # noqa: S310 - GitHub's API, or a test's stand-in
        return json.loads(r.read().decode("utf-8"))


def _first_line(message: str) -> str:
    return (message or "").strip().splitlines()[0] if (message or "").strip() else ""


def _check_git(s: State, fetch: bool) -> State:
    root = s.root
    try:
        s.commit = _git(root, "rev-parse", "--short", "HEAD")
        try:
            _git(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
        except RuntimeError:
            s.note = "its branch follows no branch on GitHub; update it with git"
            return s
        if fetch:
            _git(root, "fetch", "--quiet", timeout=60)
        s.behind = int(_git(root, "rev-list", "--count", "HEAD..@{u}") or 0)
        ahead = int(_git(root, "rev-list", "--count", "@{u}..HEAD") or 0)
        dirty = bool(_git(root, "status", "--porcelain", "--untracked-files=no"))
        s.update = s.behind > 0
        if s.update:
            s.news = [ln for ln in _git(root, "log", "--format=%s", "-n", "30", "HEAD..@{u}").splitlines() if ln]
        s.can_update = s.update and not ahead and not dirty
        if s.update and not s.can_update:
            s.note = "this clone has changes of its own; update it with git"
    except FileNotFoundError:
        s.note = "git is not installed"
    except (RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
        s.note = f"could not be checked ({str(exc)[:120] or type(exc).__name__})"
    return s


def _check_package(s: State) -> State:
    p = s.program
    try:
        head = _get(f"/repos/{p.repo}/commits/{p.branch}")
        latest = s.latest = str(head.get("sha", ""))
        if not latest:
            s.note = "could not be checked (GitHub gave no answer)"
        elif latest != s.commit:
            s.update = s.can_update = True
            try:
                cmp_ = _get(f"/repos/{p.repo}/compare/{s.commit}...{latest}")
                s.behind = int(cmp_.get("ahead_by", 0))
                s.news = [_first_line(c.get("commit", {}).get("message", "")) for c in reversed(cmp_.get("commits", []))][:30]
            except (urllib.error.URLError, OSError, ValueError):
                s.news = [_first_line(head.get("commit", {}).get("message", ""))]
    except urllib.error.HTTPError as exc:
        s.note = ("could not be checked (the repository did not answer; it may be private)" if exc.code in (401, 403, 404)
                  else f"could not be checked (GitHub answered {exc.code})")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        s.note = f"could not be checked (no connection: {str(getattr(exc, 'reason', exc))[:80]})"
    return s


def check(p: Program, fetch: bool = True) -> State:
    """What is installed and whether something newer exists. Never raises; s.note says what went wrong."""
    s = State(p, version=version(p))
    here = where(p)
    if here is None:
        s.note = "not installed"
        return s
    if (here.parent / ".git").exists():
        s.source, s.root = "git", here.parent
        return _check_git(s, fetch)
    s.commit = installed_commit(p)
    if s.commit:
        s.source = "package"
        return _check_package(s)
    s.note = "installed in a way that cannot be updated from here; install it again to update"
    return s


def check_all(names, fetch: bool = True) -> list:
    return [check(PROGRAMS[n], fetch) for n in names if installed(PROGRAMS[n])]


def python() -> str:
    """The Python that runs this program, as a console program (pythonw.exe has no console to print to)."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.with_name("python.exe")).exists():
        return str(exe.with_name("python.exe"))
    return str(exe)


def steps(states) -> list:
    """The commands that install what the states offer, in order."""
    out = []
    for s in states:
        if not s.can_update:
            continue
        if s.source == "git":
            out.append(["git", "-C", str(s.root), "pull", "--ff-only"])
        elif s.source == "package":
            git_ok = from_git(s.program) and shutil.which("git")
            req = requirement(s.program, "" if git_ok else s.latest)
            out.append([python(), "-m", "pip", "install", "--upgrade", req])
            # and the program itself put in again: pip's upgrade leaves a copy of the same version number as it is,
            # whatever its commit, so commits between versions never arrived (17 Dec 2026)
            out.append([python(), "-m", "pip", "install", "--force-reinstall", "--no-deps", req])
    return out


_HELPER = r'''"""Written by the Updates button: waits for the program to close, updates it, starts it again."""
import os
import subprocess
import sys
import time

PID, NAME, STEPS, RESTART = {pid!r}, {name!r}, {steps!r}, {restart!r}


def wait(pid, seconds):
    if not pid:
        return True
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x00100000, False, int(pid))        # SYNCHRONIZE
        if not handle:
            return True                                                                 # already gone
        done = ctypes.windll.kernel32.WaitForSingleObject(handle, int(seconds * 1000)) == 0
        ctypes.windll.kernel32.CloseHandle(handle)
        return done
    end = time.time() + seconds
    while time.time() < end:
        try:
            os.kill(int(pid), 0)
        except OSError:
            return True
        time.sleep(0.2)
    return False


def main():
    print(f"Updating {{NAME}}. Waiting for it to close...", flush=True)
    if not wait(PID, 600):
        print(f"{{NAME}} is still open, so nothing was changed. Close it and use Updates again.")
        return 1
    for command in STEPS:
        print("\n> " + " ".join(command), flush=True)
        try:
            code = subprocess.call(command)
        except OSError as exc:
            print(exc)
            code = 1
        if code:
            print(f"\nThe update did not finish (the command above failed). {{NAME}} was not restarted.")
            return code
    print(f"\nUpdated. Starting {{NAME}}...", flush=True)
    if RESTART:
        flags = (0x00000008 | 0x00000200) if os.name == "nt" else 0                     # detached, own group
        subprocess.Popen(RESTART, creationflags=flags, close_fds=True)
        time.sleep(2)
    return 0


if __name__ == "__main__":
    code = main()
    if code and sys.stdin and sys.stdin.isatty():
        try:
            input("Press Enter to close this window.")
        except EOFError:
            pass
    sys.exit(code)
'''


def helper_script(commands: list, restart: list, name: str, wait_pid: Optional[int]) -> str:
    return _HELPER.format(pid=wait_pid, name=name, steps=commands, restart=restart)


#: The update's window on Windows (Windows Forms, run by PowerShell): the step, a progress bar and the log on demand.
UPDATER_WINDOW = Path(__file__).resolve().parent / "assets" / "updater" / "update.ps1"


def launch(commands: list, restart: list, name: str, wait_pid: Optional[int] = None) -> subprocess.Popen:
    """Start the update; it waits for wait_pid (this program) to close first. On Windows in a window of its own
    (UPDATER_WINDOW: no console), elsewhere - or without it - in a console window."""
    folder = Path(tempfile.mkdtemp(prefix="update_"))
    if os.name == "nt" and UPDATER_WINDOW.is_file():
        assets = UPDATER_WINDOW.parent.parent
        script = folder / "update.ps1"
        script.write_text(UPDATER_WINDOW.read_text(encoding="utf-8-sig"), encoding="utf-8-sig")   # a BOM: PowerShell 5.1
        for pattern, dst in (("*.ico", "icon.ico"), ("*-256.png", "icon.png")):   # this program's own icon
            found = sorted(assets.glob(pattern))
            if found:
                shutil.copyfile(found[0], folder / dst)
        logs = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / name / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        (folder / "spec.json").write_text(json.dumps({
            "name": name, "wait_pid": wait_pid or 0, "steps": [list(map(str, c)) for c in commands],
            "restart": list(map(str, restart or [])), "log": str(logs / "update.log")}), encoding="utf-8")
        flags = 0x08000000 | 0x00000200                                               # no window, own group
        return subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                                 "-Spec", str(folder / "spec.json")], cwd=str(folder), creationflags=flags,
                                close_fds=True)
    script = folder / "update.py"
    script.write_text(helper_script(commands, restart, name, wait_pid), encoding="utf-8")
    flags = 0x00000010 if os.name == "nt" else 0                                       # a new console
    return subprocess.Popen([python(), str(script)], cwd=str(folder), creationflags=flags, close_fds=True)
