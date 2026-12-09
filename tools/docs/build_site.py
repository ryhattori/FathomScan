"""Build the manual and check the result.

    python tools/docs/build_site.py              # a preview in tools/docs/out/site
    python tools/docs/build_site.py --release    # fathomscan/site, the site Help > User manual opens

The build is strict (a broken link or anchor fails it). Files the site never uses offline -- source maps, the
search language packs for languages other than English -- are removed, and the result is checked: nothing is
loaded from the internet, search works from disk, no Markdown syntax is left unrendered, every picture is used,
and the README's links into the manual resolve. A release build also writes site/.sources, the fingerprint of
the pages it was built from (tests/test_manual.py compares it, so a stale site is noticed).
"""
import argparse
import hashlib
import html
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DOCS = REPO / "docs"
PACKAGE = "fathomscan"
RELEASE_DIR = REPO / PACKAGE / "site"
PREVIEW_DIR = HERE / "out" / "site"
PICTURE_DIRS = ("shots", "figures", "examples")


def _git(*args):
    result = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    return result.stdout.strip()


def fingerprint() -> str:
    """What the site is built from: every page, picture, script and style under docs/, and mkdocs.yml."""
    h = hashlib.sha256()
    files = [REPO / "mkdocs.yml"] + sorted(p for p in DOCS.rglob("*") if p.is_file() and p.suffix != ".svg")
    for p in files:
        h.update(p.relative_to(REPO).as_posix().encode())
        data = p.read_bytes()
        if p.suffix in (".md", ".yml", ".css", ".js"):
            data = data.replace(b"\r\n", b"\n")             # the same on any checkout, whatever its line ends
        h.update(data)
    return h.hexdigest()


def build(site_dir: Path) -> None:
    env = dict(os.environ)
    stamp = _git("log", "-1", "--format=%ct")
    if stamp:
        env["SOURCE_DATE_EPOCH"] = stamp
    command = [sys.executable, "-m", "mkdocs", "build", "--strict", "--clean", "--site-dir", str(site_dir)]
    subprocess.run(command, cwd=REPO, env=env, check=True)


def prune(site_dir: Path) -> None:
    """Drop what an offline, English-only site never loads."""
    for path in site_dir.rglob("*.map"):
        path.unlink()
    lunr = site_dir / "assets" / "javascripts" / "lunr"
    if lunr.exists():
        shutil.rmtree(lunr)
    for name in ("sitemap.xml", "sitemap.xml.gz"):          # dated, and of no use from disk
        if (site_dir / name).exists():
            (site_dir / name).unlink()


_EXTERNAL = [
    re.compile(r"<script[^>]+src=\"(https?:)?//", re.I),
    re.compile(r"<link[^>]+href=\"(https?:)?//[^\"]+\"[^>]*rel=\"stylesheet\"", re.I),
    re.compile(r"<link[^>]+rel=\"stylesheet\"[^>]+href=\"(https?:)?//", re.I),
    re.compile(r"<img[^>]+src=\"(https?:)?//", re.I),
]
_LEFTOVER = ["!!!", "???", "--8<--", "{: ", "{:.", "{#", "{ .", "++ctrl", "++alt", "++shift"]
_CODE = re.compile(r"<(pre|code)\b.*?</\1>", re.S | re.I)
_TAGS = re.compile(r"<[^>]+>")


def check_site(site_dir: Path) -> list:
    problems = []
    if not (site_dir / "search" / "search_index.js").exists():
        problems.append("search/search_index.js missing: search will not work from disk")
    for page in sorted(site_dir.rglob("*.html")):
        text = page.read_text(encoding="utf-8")
        name = page.relative_to(site_dir).as_posix()
        head = text.split("</head>", 1)[0]
        if "iframe-worker-shim.js" not in head:
            problems.append(f"{name}: the iframe-worker shim is not loaded in <head>")
        if "unpkg.com" in text or "fonts.googleapis" in text:
            problems.append(f"{name}: refers to unpkg.com or Google Fonts")
        for pattern in _EXTERNAL:
            if pattern.search(text):
                problems.append(f"{name}: loads a resource from the internet ({pattern.pattern[:30]}...)")
        body = text.split('<article', 1)[-1].split('</article>', 1)[0]
        plain = html.unescape(_TAGS.sub(" ", _CODE.sub(" ", body)))
        for token in _LEFTOVER:
            if token in plain:
                problems.append(f"{name}: unrendered Markdown {token!r}")
    return problems


def check_images() -> list:
    problems = []
    sources = "\n".join(p.read_text(encoding="utf-8") for p in DOCS.glob("*.md"))
    sources += (REPO / "README.md").read_text(encoding="utf-8")
    sources += (REPO / "mkdocs.yml").read_text(encoding="utf-8")
    for folder in PICTURE_DIRS:
        for image in sorted((DOCS / folder).glob("*")):
            if image.suffix.lower() in (".png", ".jpg", ".webp") and f"{folder}/{image.name}" not in sources:
                problems.append(f"{folder}/{image.name}: not used by any page")
    return problems


def check_readme() -> list:
    problems = []
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for target in re.findall(r"\]\((docs/[^)\s]+)\)", readme):
        path, _, anchor = target.partition("#")
        page = REPO / path
        if not page.exists():
            problems.append(f"README links to {target}: no such file")
        elif anchor and page.suffix == ".md":
            heads = re.findall(r"^#+ (.+)$", page.read_text(encoding="utf-8"), re.M)
            slugs = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads}
            if anchor not in slugs:
                problems.append(f"README links to {target}: no such heading")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", action="store_true", help=f"build into {PACKAGE}/site")
    args = parser.parse_args()
    site_dir = RELEASE_DIR if args.release else PREVIEW_DIR
    build(site_dir)
    prune(site_dir)
    if args.release:
        (site_dir / ".sources").write_text(fingerprint() + "\n", encoding="ascii")
    problems = check_site(site_dir) + check_images() + check_readme()
    for problem in problems:
        print("CHECK:", problem)
    size = sum(p.stat().st_size for p in site_dir.rglob("*") if p.is_file())
    print(f"built {site_dir} ({size / 1e6:.1f} MB); {len(problems)} check problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
