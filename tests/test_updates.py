"""Updates: a clone is compared with its remote by git and updated by a fast-forward pull; a pip install is
compared with GitHub's newest commit (a stand-in server here) and updated by pip; the helper that runs the update
waits for the program, runs the commands and starts the program again; the button says when there is news.

    python tests/test_updates.py
"""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PACKAGE = "depth_gui" if (ROOT / "depth_gui").is_dir() else "fathomscan"
updates = __import__(f"{PACKAGE}.updates", fromlist=["x"])

FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail if not ok else ''}")
    if not ok:
        FAILED.append(name)


def git(folder, *args) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.com")
    return subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True, text=True, env=env).stdout.strip()


tmp = Path(tempfile.mkdtemp(prefix="updates_test_"))
prog = updates.Program("Demo", "demo-dist", "someone/demo", "demo_pkg", "demo_pkg")

print("== a clone (git) ==")
origin, clone = tmp / "origin", tmp / "clone"
origin.mkdir()
git(origin, "init", "-q", "-b", "main")
(origin / "demo_pkg").mkdir()
(origin / "demo_pkg" / "__init__.py").write_text("V = 1\n")
git(origin, "add", "-A")
git(origin, "commit", "-q", "-m", "first")
subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True, capture_output=True)
real_where = updates.where
updates.where = lambda p: clone / "demo_pkg" if p is prog else real_where(p)
s = updates.check(prog)
check("a clone at its remote's head: up to date", s.source == "git" and not s.update and not s.note and s.commit, s.summary)
(origin / "demo_pkg" / "__init__.py").write_text("V = 2\n")
git(origin, "commit", "-q", "-am", "second: a new thing")
(origin / "demo_pkg" / "more.py").write_text("X = 1\n")
git(origin, "add", "-A")
git(origin, "commit", "-q", "-m", "third: another")
s = updates.check(prog)
check("two commits behind: an update, with what is new, newest first",
      s.update and s.can_update and s.behind == 2 and s.news == ["third: another", "second: a new thing"], str(s))
check("its summary counts them", s.summary == "Demo: 2 new changes", s.summary)
cmds = updates.steps([s])
check("the update is a fast-forward pull of that clone", cmds == [["git", "-C", str(clone), "pull", "--ff-only"]], str(cmds))
(clone / "demo_pkg" / "__init__.py").write_text("V = 99\n")
d = updates.check(prog)
check("a clone with changes of its own is reported, not updated",
      d.update and not d.can_update and "changes of its own" in d.note and updates.steps([d]) == [], d.note)
git(clone, "checkout", "-q", "--", ".")

print("\n== the helper that runs the update ==")
mark = tmp / "restarted.txt"
restart = [sys.executable, "-c", f"open(r'{mark}', 'w').write('up')"]
waited = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
script = tmp / "update.py"
script.write_text(updates.helper_script(cmds, restart, "Demo", waited.pid), encoding="utf-8")
r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
check("it waited for the program to close", waited.poll() is not None)
check("ran the pull", r.returncode == 0 and (clone / "demo_pkg" / "more.py").is_file(), r.stdout[-300:] + r.stderr[-300:])
for _ in range(300):                                   # up to 30 s: a slow disk or a busy CI machine
    if mark.is_file():
        break
    threading.Event().wait(0.1)
check("and started the program again", mark.is_file())
check("the clone is now up to date", not updates.check(prog).update)
bad = tmp / "bad.py"
bad.write_text(updates.helper_script([[sys.executable, "-c", "raise SystemExit(3)"]], restart, "Demo", None), encoding="utf-8")
mark.unlink()
r = subprocess.run([sys.executable, str(bad)], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
check("a failed command stops it: no restart, and it says so",
      r.returncode == 3 and not mark.is_file() and "did not finish" in r.stdout, r.stdout[-200:])

print("\n== installed with pip (GitHub's newest commit) ==")
ANSWERS = {}


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        body = ANSWERS.get(self.path)
        self.send_response(200 if body is not None else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body if body is not None else {"message": "Not Found"}).encode())

    def log_message(self, *a):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ[updates.API_ENV] = f"http://127.0.0.1:{server.server_address[1]}"
updates.where = lambda p: tmp / "site-packages" / "demo_pkg" if p is prog else real_where(p)
real_commit = updates.installed_commit
updates.installed_commit = lambda p: "a" * 40 if p is prog else real_commit(p)
real_extras = updates.extras
updates.extras = lambda p, addresses=True: (["atlas", "gui"] if addresses else ["gui"]) if p is prog else real_extras(p, addresses)
real_from_git = updates.from_git
updates.from_git = lambda p: True if p is prog else real_from_git(p)
ANSWERS["/repos/someone/demo/commits/main"] = {"sha": "a" * 40, "commit": {"message": "same"}}
s = updates.check(prog)
check("the installed commit is GitHub's newest: up to date", s.source == "package" and not s.update and not s.note, str(s))
ANSWERS["/repos/someone/demo/commits/main"] = {"sha": "b" * 40, "commit": {"message": "newest\n\nbody"}}
ANSWERS[f"/repos/someone/demo/compare/{'a' * 40}...{'b' * 40}"] = {
    "ahead_by": 2, "commits": [{"commit": {"message": "older"}}, {"commit": {"message": "newest\n\nbody"}}]}
s = updates.check(prog)
check("a newer commit: an update, with what is new", s.update and s.can_update and s.behind == 2
      and s.news == ["newest", "older"], str(s))
cmds = updates.steps([s])
check("the update is pip's upgrade from the repository, with the extras installed now",
      len(cmds) == 2 and cmds[0][1:5] == ["-m", "pip", "install", "--upgrade"]
      and cmds[0][5] == "demo-dist[atlas,gui] @ git+https://github.com/someone/demo.git", str(cmds))
check("then the program put in again, its dependencies left as they are (the same version number is not upgraded)",
      cmds[1][1:6] == ["-m", "pip", "install", "--force-reinstall", "--no-deps"] and cmds[1][6] == cmds[0][5], str(cmds))
updates.from_git = lambda p: False if p is prog else real_from_git(p)
cmds = updates.steps([updates.check(prog)])
check("installed without git (the Windows installer): GitHub's archive of the new commit, no extra named by address",
      len(cmds) == 2 and cmds[0][5] == f"demo-dist[gui] @ https://github.com/someone/demo/archive/{'b' * 40}.zip"
      and cmds[1][6] == cmds[0][5], str(cmds))
updates.from_git = lambda p: True if p is prog else real_from_git(p)
del ANSWERS["/repos/someone/demo/commits/main"]
s = updates.check(prog)
check("a repository that does not answer is said so, and nothing is offered",
      not s.update and "did not answer" in s.note and updates.steps([s]) == [], s.note)
os.environ[updates.API_ENV] = "http://127.0.0.1:9"
s = updates.check(prog)
check("no connection is said so", not s.update and "could not be checked" in s.note, s.note)
updates.installed_commit = lambda p: "" if p is prog else real_commit(p)
s = updates.check(prog)
check("an install that is neither a clone nor from the repository is reported only",
      s.source == "unknown" and not s.can_update and "install it again" in s.note, s.note)
server.shutdown()
updates.installed_commit = real_commit

print("\n== which commit is installed ==")
real_direct = updates._direct_url                                 # noqa: SLF001
site = tmp / "site-packages" / "demo_pkg"
site.mkdir(parents=True)
updates._direct_url = lambda p: {"url": "file:///C:/x/demo_dist-1.0-py3-none-any.whl", "archive_info": {}}  # noqa: SLF001
check("from a wheel, unstamped: unknown", updates.installed_commit(prog) == "")
(site / "_build_info.py").write_text(f'"""x"""\nCOMMIT = {"c" * 40!r}\n', encoding="utf-8")
check("from the installer's wheel: the commit its build stamped", updates.installed_commit(prog) == "c" * 40)
(site / "_build_info.py").write_text(f'COMMIT = {"c" * 40 + "+dirty"!r}\n', encoding="utf-8")
check("a build of uncommitted changes names no commit", updates.installed_commit(prog) == "")
updates._direct_url = lambda p: {"url": f"https://github.com/someone/demo/archive/{'d' * 40}.zip", "archive_info": {}}  # noqa: SLF001
check("updated from GitHub's archive: the commit in its address", updates.installed_commit(prog) == "d" * 40)
updates._direct_url = lambda p: {"url": "https://github.com/someone/demo.git", "vcs_info": {"vcs": "git", "commit_id": "e" * 40}}  # noqa: SLF001
check("from the git address: pip's record", updates.installed_commit(prog) == "e" * 40 and updates.from_git(prog))
updates._direct_url = real_direct                                 # noqa: SLF001
updates.where = real_where

print("\n== this copy ==")
mine = [p for p in updates.PROGRAMS.values() if updates.installed(p)]
check("the programs are known, and this one is found", {"DEPTH", "FathomScan"} == set(updates.PROGRAMS) and mine)
s = updates.check(mine[0], fetch=False)
check("this clone is seen as a clone, with its commit", s.source == "git" and len(s.commit) >= 7, str(s))
check("the Python for the console helper is not pythonw", not updates.python().lower().endswith("pythonw.exe"))

print("\n== the button ==")
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

dialogs = __import__(f"{PACKAGE}.updatesdialog", fromlist=["x"])
app = QApplication.instance() or QApplication([])
store = QSettings(str(tmp / "settings.ini"), QSettings.IniFormat)
checks = []
b = dialogs.UpdatesButton([updates.PROGRAMS["DEPTH" if PACKAGE == "depth_gui" else "FathomScan"].name], lambda: store, lambda: "")
b.check_now = lambda: checks.append(1)
check("it reads Updates", b.text() == "Updates")
b.schedule_check()
check("the first start checks", len(checks) == 1)
up = updates.State(prog, source="git", version="1.0", commit="abc1234", update=True, can_update=True, behind=2,
                   news=["third: another", "second: a new thing"], root=clone)
b._found([up])                                                   # noqa: SLF001
check("with news it reads Update available, in bold, and says what in its tip",
      b.text() == "Update available" and b.property("news") is True and "2 new changes" in b.toolTip())
b.schedule_check()
check("the same day it does not check again", len(checks) == 1)
text = dialogs.describe([up])
check("the window lists what is installed and what is new",
      "Demo" in text and "abc1234" in text and "third: another" in text and "2 new changes" in text, text)
none = updates.State(prog, source="git", version="1.0", commit="abc1234")
b.set_states([none])
check("without news it reads Updates again", b.text() == "Updates" and b.property("news") is False)
check("and the window says up to date", "Up to date" in dialogs.describe([none]))
check("a problem is shown as it is", "Could not be checked" in dialogs.describe(
    [updates.State(prog, source="package", note="could not be checked (no connection: x)")]))
b.set_states([up])
launched = []
real_launch = updates.launch
updates.launch = lambda *a, **k: launched.append(a) or None
b._busy = lambda: "A scan is running."                           # noqa: SLF001
dialogs.QMessageBox.information = staticmethod(lambda *a, **k: 0)
check("while the program is busy nothing is installed", b.install() is False and not launched)
updates.launch = real_launch
check("the restart command runs this program's module", b.restart_command()[1:] == ["-m", PACKAGE])

print()
print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
sys.exit(1 if FAILED else 0)
