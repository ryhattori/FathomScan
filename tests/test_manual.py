"""The manual holds together: its pages are all in the navigation, their links
land, their pictures exist, the built site (fathomscan/site) is the one built
from these pages, and Help > User manual (F1) and the Manual button open it.

    python tests/test_manual.py
"""

import importlib.util
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtCore import QUrl  # noqa: E402
from PySide6.QtGui import QDesktopServices  # noqa: E402
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

opened_urls = []
QDesktopServices.openUrl = staticmethod(lambda url: opened_urls.append(QUrl(url)) or True)
for _n in ("warning", "information", "critical", "question"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Ok))

from fathomscan import manual  # noqa: E402

DOCS = ROOT / "docs"
SITE = ROOT / "fathomscan" / "site"
FAILURES = []
PICTURE = r"!\[[^\]]{10,}\]\(%s\)\{ \.(screenshot|diagram|banner)"


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def gh_slug(heading: str) -> str:
    return re.sub(r"[^\w\- ]", "", re.sub(r"[*`]", "", heading).lower()).replace(" ", "-")


app = QApplication.instance() or QApplication([])

print("== the pages ==")
pages = {p.stem: p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("*.md"))}
config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
nav = re.findall(r"^\s+- [^\n]+: (\w+)\.md\s*$", config, re.M)
check("every page is in the navigation, once", sorted(nav) == sorted(set(pages) - {"MANUAL"}),
      str(sorted(set(nav) ^ (set(pages) - {"MANUAL"}))))
listed = re.findall(r"\]\((\w+)\.md\)", pages["MANUAL"])
check("docs/MANUAL.md lists the same pages, for readers on GitHub",
      sorted(listed) == sorted(set(nav) - {"index"}), str(sorted(set(listed) ^ (set(nav) - {"index"}))))
check("the front page, eighteen topics and the page about building them", len(nav) == 20, str(len(nav)))
heads = {name: {gh_slug(h) for h in re.findall(r"^#+ (.+)$", text, re.M)} for name, text in pages.items()}
bad = []
for name, text in pages.items():
    plain = re.sub(r"`[^`\n]*`", "", text)
    for page, anchor in re.findall(r"(?<!!)\[[^\]]*\]\((\w*)(?:\.md)?(?:#([^)\s]*))?\)", plain):
        target = page or name
        if target not in pages or (anchor and anchor not in heads[target]):
            bad.append(f"{name}: {page}#{anchor}")
check("every link between the pages lands on a page and a heading", not bad, str(bad))
pics = [(name, p) for name, text in pages.items()
        for p in re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", re.sub(r"`[^`\n]*`", "", text))]
check("their pictures exist", len(pics) >= 25 and all((DOCS / p).is_file() for _n, p in pics),
      str([p for _n, p in pics if not (DOCS / p).is_file()]))
unclear = [p for n, p in pics if not re.search(PICTURE % re.escape(p), pages[n])]
check("every picture says what it shows and carries its class", not unclear, str(unclear))
check("no raw HTML pictures are left", not any("<img" in t for t in pages.values()))
readme = (ROOT / "README.md").read_text(encoding="utf-8")
targets = re.findall(r"[(\"](docs/[^)\s#\"]+\.md)", readme)
check("the README points into the manual, at pages that exist",
      "docs/MANUAL.md" in targets and len(set(targets)) >= 10 and all((ROOT / t).is_file() for t in targets),
      str(targets))

print("\n== written for users anywhere ==")
both = "\n".join(pages.values()) + readme
check("nothing about one lab or one microscope",
      not re.search(r"(?i)\bthe lab's\b|\bour lab\b|\blab slides\b|\bthis (rig|microscope|PC)\b|development rig", both))
check("no benchmark figures: no measured scan times or accuracies",
      not re.search(r"(?i)\d ?min \d+ ?s\b|\d[\d.]* s per field|\bmedian error\b|\bover ten scans\b|\btook (two|\d+) minutes\b"
                    r"|\d+ ?% of fields|misses by a median", both))

print("\n== the built site (fathomscan/site) ==")
spec = importlib.util.spec_from_file_location("build_site", ROOT / "tools" / "docs" / "build_site.py")
build_site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_site)
stamp = SITE / ".sources"
check("the site is built", (SITE / "index.html").is_file() and stamp.is_file())
check("from these pages (else: python tools/docs/build_site.py --release)",
      stamp.is_file() and stamp.read_text(encoding="ascii").strip() == build_site.fingerprint())
check("a page of the site for every page of the manual",
      all((SITE / f"{name}.html").is_file() for name in nav), str([n for n in nav if not (SITE / f"{n}.html").is_file()]))
check("each with its pictures beside it",
      all((SITE / p).is_file() for _n, p in pics), str([p for _n, p in pics if not (SITE / p).is_file()]))
html = [(SITE / f"{name}.html").read_text(encoding="utf-8") for name in nav if (SITE / f"{name}.html").is_file()]
check("nothing is fetched from the internet, and search works from disk",
      (SITE / "search" / "search_index.js").is_file()
      and not any(re.search(r"<(script|link|img)[^>]+(src|href)=\"(https?:)?//", h) for h in html))
check("the site is in the package's data", '"site/**/*"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8"))

print("\n== opening it ==")
check("the site found is this copy's", manual.SITE.resolve() == SITE.resolve())
check("the front page, a page, and the front page for a page that is not there",
      manual.page_url().toLocalFile().endswith("site/index.html")
      and manual.page_url("focus").toLocalFile().endswith("site/focus.html")
      and manual.page_url("no_such_page").toLocalFile().endswith("site/index.html"))
opened_urls.clear()
check("show_manual hands the page to the web browser", manual.show_manual(None, "focus")
      and len(opened_urls) == 1 and opened_urls[0].toLocalFile().endswith("site/focus.html"))

print("\n== from the main window ==")
from fathomscan.gui import MainWindow  # noqa: E402

w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
menus = {m.title(): m for m in w.menuBar().findChildren(QMenu)}
entries = [a.text() for a in menus["&Help"].actions()] if "&Help" in menus else []
check("a Help menu with the user manual", "&User manual" in entries, str(list(menus)))
check("on F1", w.act_manual.shortcut().toString() == "F1")
names = {t: [a.text() for a in m.actions() if a.text()] for t, m in menus.items()}
check("File: viewing images, the settings, quit", names.get("&File") == [
    "View the &last scan", "View &images...", "&Save settings...", "&Load settings...", "&Quit"], str(names.get("&File")))
check("DEPTH: atlas registration, a menu of its own", names.get("&DEPTH") == [
    "Register the &last scan (automatic)", "&Register scans or images..."], str(names.get("&DEPTH")))
check("and a Manual button at the right of the menu bar, beside Updates",
      w.btn_manual.parent() is w.menuBar().cornerWidget() and w.btn_updates.parent() is w.menuBar().cornerWidget())
opened_urls.clear()
w.btn_manual.click()
app.processEvents()
check("the button opens the manual's front page in the browser",
      len(opened_urls) == 1 and opened_urls[0].toLocalFile().endswith("site/index.html"), str(opened_urls))
w.act_manual.trigger()
app.processEvents()
check("and so does F1", len(opened_urls) == 2 and opened_urls[1] == opened_urls[0])

print("\n== a copy without the built site ==")
real = manual.SITE
manual.SITE = ROOT / "no_such_folder"
try:
    check("the pages on GitHub",
          manual.page_url("focus").toString() == "https://github.com/ryhattori/FathomScan/blob/main/docs/focus.md"
          and manual.page_url().toString().endswith("/docs/MANUAL.md"))
finally:
    manual.SITE = real

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All manual checks passed.")
