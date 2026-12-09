/* Click a screenshot or diagram to see it full size; click again or press Esc to close. Images that a page wraps in
   a link to themselves open here too instead of leaving the page. No library: the manual works offline. */
(function () {
  function close(overlay) {
    overlay.remove();
    document.removeEventListener("keydown", overlay._onKey);
  }

  function open(src, alt) {
    var overlay = document.createElement("div");
    overlay.className = "docs-zoom";
    var img = document.createElement("img");
    img.src = src;
    img.alt = alt || "";
    img.onload = function () {
      // wider than the window: fit it, and a second click shows the pixels at their own size
      if (img.naturalWidth > window.innerWidth * 0.96) {
        img.classList.add("fit");
      }
    };
    overlay.appendChild(img);
    if (alt) {
      var caption = document.createElement("div");
      caption.className = "docs-zoom-caption";
      caption.textContent = alt;
      overlay.appendChild(caption);
    }
    overlay.addEventListener("click", function (event) {
      if (event.target === img && img.classList.contains("fit")) {
        img.classList.remove("fit");
        overlay.style.cursor = "zoom-out";
        return;
      }
      close(overlay);
    });
    overlay._onKey = function (event) {
      if (event.key === "Escape") {
        close(overlay);
      }
    };
    document.addEventListener("keydown", overlay._onKey);
    document.body.appendChild(overlay);
  }

  document.addEventListener("click", function (event) {
    var img = event.target.closest && event.target.closest("img.screenshot, img.diagram");
    if (!img) {
      return;
    }
    var link = img.closest("a");
    if (link && link.getAttribute("href") && link.href !== img.src) {
      return;                                   // a link elsewhere: follow it
    }
    event.preventDefault();
    open(img.currentSrc || img.src, img.getAttribute("alt"));
  });
})();
