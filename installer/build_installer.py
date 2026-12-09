"""Build the Windows installer of this repository's program: installer/dist/<Name>-Setup-<version>-<commit>.exe.

    python installer/build_installer.py [--allow-dirty] [--depth <DEPTH checkout>]

The same file builds FathomScan's installer and DEPTH's (it reads which from pyproject.toml). FathomScan's carries
DEPTH too, built from a DEPTH checkout beside this one (--depth to name another).

Needs git, uv and Inno Setup 6 (winget install astral-sh.uv; winget install JRSoftware.InnoSetup). Steps:
1. export each repository's committed state (git archive, so nothing untracked rides along) and stamp its package
   with the commit (<package>/_build_info.py: how an installed copy knows its commit, for the Updates button);
2. build the wheels (uv build);
3. pin every package they need (uv pip compile, held to installer/constraints.txt, the versions the program is
   tested with), and check that each installs from a wheel on 64-bit Windows -- no user's PC ever compiles one;
4. stage the wheels, the pinned list, uv.exe and install.json, and compile installer/<name>.iss with Inno Setup.

The installer holds the program itself, so installing needs no access to GitHub; Python and the packages are
downloaded (python-build-standalone via uv, and PyPI) while it installs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:                     # Python 3.10
    import tomli as tomllib

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BUILD = HERE / "build"
STAGE = BUILD / "stage"
DIST = HERE / "dist"
PYTHON = "3.10"                                 # PySpin's wheel is cp310 only; DEPTH is tested on the same

#: per program: its name, the .iss, the packages it installs (pip name, the package stamped with the commit, extras),
#: and the check install_env.ps1 runs at the end of an installation
PROGRAMS = {
    "depth-registration": dict(
        name="DEPTH", iss="depth.iss",
        packages=[("depth-registration", "depth_registration", "gui,formats", REPO)],
        check="import onnxruntime, depth_registration, depth_gui.app, depth_gui.atlaswindow; "
              "print('DEPTH', __import__('importlib.metadata').metadata.version('depth-registration'), "
              "'| onnxruntime', onnxruntime.__version__)"),
    "fathomscan": dict(
        name="FathomScan", iss="fathomscan.iss",
        packages=[("fathomscan", "fathomscan", "", REPO),
                  ("depth-registration", "depth_registration", "gui", None)],     # None: the DEPTH checkout
        check="import fathomscan.gui, depth_gui.atlaswindow, importlib.metadata as m; "
              "print('FathomScan', m.version('fathomscan'), '| DEPTH', m.version('depth-registration'))"),
}


def git(repo: Path, *args, binary: bool = False):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode().strip()


def find_iscc() -> Path:
    for candidate in (shutil.which("iscc"),
                      Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
                      Path(os.environ.get("ProgramFiles(x86)", "")) / "Inno Setup 6" / "ISCC.exe",
                      Path(os.environ.get("ProgramFiles", "")) / "Inno Setup 6" / "ISCC.exe"):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise SystemExit("Inno Setup 6 (ISCC.exe) not found: install it (winget install JRSoftware.InnoSetup)")


def export(repo: Path, stamp_pkg: str, allow_dirty: bool, uv: str) -> tuple[Path, str]:
    """The repository's committed state (with --allow-dirty: its tracked files as they are now), stamped, built
    into a wheel in STAGE. Returns the wheel and the commit."""
    commit = git(repo, "rev-parse", "HEAD")
    tree = "HEAD"
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        if not allow_dirty:
            raise SystemExit(f"{repo} has uncommitted changes: commit them, or pass --allow-dirty")
        tree = git(repo, "stash", "create") or "HEAD"
        commit += "+dirty"
    src = BUILD / "src" / repo.name
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(git(repo, "archive", "--format=tar", tree, binary=True))) as tf:
        tf.extractall(src)
    (src / stamp_pkg / "_build_info.py").write_text(
        f'"""Written by installer/build_installer.py: the commit this copy was built from."""\nCOMMIT = {commit!r}\n',
        encoding="utf-8")
    before = set(STAGE.glob("*.whl"))
    subprocess.run([uv, "build", "--wheel", "--out-dir", str(STAGE), str(src)], check=True)
    wheel, = set(STAGE.glob("*.whl")) - before
    return wheel, commit


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-dirty", action="store_true", help="build from uncommitted changes (marked +dirty)")
    ap.add_argument("--depth", type=Path, default=REPO.parent / "DEPTH", help="the DEPTH checkout (FathomScan)")
    args = ap.parse_args(argv)
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    prog = PROGRAMS[project["name"]]
    version = project["version"]
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("uv not found on PATH (winget install astral-sh.uv)")
    iscc = find_iscc()

    shutil.rmtree(BUILD, ignore_errors=True)
    STAGE.mkdir(parents=True)
    wheels, lines, commit = [], [], ""
    for dist, stamp_pkg, extras, repo in prog["packages"]:
        repo = repo or args.depth.resolve()
        wheel, c = export(repo, stamp_pkg, args.allow_dirty, uv)
        commit = commit or c                                       # the program's own commit names the setup
        wheels.append(wheel)
        lines.append(f"{dist}{'[' + extras + ']' if extras else ''} @ {wheel.as_uri()}")
        print(f"built {wheel.name} ({wheel.stat().st_size / 1e6:.1f} MB) from {repo.name} {c[:7]}")
    # The packages they need, pinned: held to the tested versions, and every one a wheel for Windows' Python.
    (BUILD / "requirements.in").write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run([uv, "pip", "compile", str(BUILD / "requirements.in"), "--quiet", "--no-header",
                    "--no-annotate", "--constraint", str(HERE / "constraints.txt"),
                    "--python-version", PYTHON, "--python-platform", "x86_64-pc-windows-msvc",
                    "--only-binary", ":all:", "-o", str(BUILD / "resolved.txt")], check=True)
    own = {d for d, *_ in prog["packages"]}
    reqs = [ln for ln in (BUILD / "resolved.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#") and ln.split("==")[0].split(" @ ")[0].strip() not in own]
    (STAGE / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")
    (STAGE / "install.json").write_text(json.dumps({"name": prog["name"], "python": PYTHON, "check": prog["check"]},
                                                   indent=1), encoding="utf-8")
    shutil.copy2(uv, STAGE / "uv.exe")
    print(f"staged: {len(wheels)} wheel(s), {len(reqs)} pinned packages (all install from wheels), uv")

    DIST.mkdir(exist_ok=True)
    short = commit[:7] + ("-dirty" if commit.endswith("+dirty") else "")
    subprocess.run([str(iscc), "/Q", f"/DAppVersion={version}", f"/DCommit={short}", f"/DStage={STAGE}",
                    str(HERE / prog["iss"])], check=True, cwd=HERE)
    out = DIST / f"{prog['name']}-Setup-{version}-{short}.exe"
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"built {out} ({out.stat().st_size / 1e6:.1f} MB)\nSHA-256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
