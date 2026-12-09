"""The user manual, from inside FathomScan.

Help > User manual (F1), and the Manual button at the right-hand end of the menu
bar, open the manual in the web browser: the website built from docs/ into
fathomscan/site (tools/docs/build_site.py --release), which is part of the
package - so the manual always describes the version in use, and it opens
without a network, search included. A copy without the built site opens the
pages on GitHub instead.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox, QWidget

log = logging.getLogger(__name__)

SITE = Path(__file__).resolve().parent / "site"
# Where the pages live on the web, for a copy without the built site.
ONLINE = "https://github.com/ryhattori/FathomScan/blob/main/docs/"


def page_url(page: str = "") -> QUrl:
    """Where a page of the manual is: page is a file name of docs/ without its
    ending ("focus"), or empty for the front page. The built site when it is
    there, the page on GitHub when not."""
    local = SITE / f"{page or 'index'}.html"
    if local.is_file():
        return QUrl.fromLocalFile(str(local))
    if (SITE / "index.html").is_file():      # a page that is not in this version's manual
        return QUrl.fromLocalFile(str(SITE / "index.html"))
    return QUrl(ONLINE + (f"{page}.md" if page else "MANUAL.md"))


def show_manual(parent: Optional[QWidget] = None, page: str = "") -> bool:
    """Open the manual (at a page) in the web browser. False, with a message,
    when nothing would open it."""
    url = page_url(page)
    if QDesktopServices.openUrl(url):
        return True
    log.warning("the manual did not open: %s", url.toString())
    QMessageBox.warning(parent, "Manual",
                        f"The manual could not be opened in a web browser:\n{url.toString()}")
    return False
