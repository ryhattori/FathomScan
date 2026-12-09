# Building these docs

This manual is Markdown in the repository's `docs` folder, built by MkDocs (Material theme) into a
static website. *Help → User manual* (F1, or the **Manual** button) opens the copy built into `fathomscan/site`, so the manual
matches the installed version and works offline. This page is for maintainers and needs a clone of
the repository.

## Setting up

In the repository's folder (where every command on this page is run):

```bash
pip install -e ".[docs]"
```

The `docs` extra installs MkDocs and Material for MkDocs.

## Previewing

```bash
python tools/docs/build_site.py
```

This builds and checks a preview in `tools/docs/out/site` ([checks](#what-the-build-checks)); open
its `index.html` in a browser. For a live preview while editing, `python -m mkdocs serve` serves the
manual at `http://127.0.0.1:8000/`. Neither writes into the package.

## Building the copy the program opens

```bash
python tools/docs/build_site.py --release
```

This builds into `fathomscan/site`, the folder the program opens. Commit the rebuilt site
with the pages: it is part of the Python package, so installed copies carry the manual.
`tests/test_manual.py` fails when the pages have changed since the site was built.

## What the build checks

`build_site.py` builds strictly: a broken link, missing anchor or missing page stops it. Files an
offline, English-only site never loads (source maps, other languages' search packs) are removed.
Then it checks that:

- nothing loads from the internet (no external script, stylesheet, image or font);
- search works from disk: `search/search_index.js` exists and every page loads the worker shim;
- no Markdown is left unrendered;
- every picture under `docs/shots`, `docs/figures` and `docs/examples` is used;
- links from the repository's `README.md` into the manual reach existing pages.

Each problem prints as a line starting with `CHECK:`, and the script exits with an error if there is
any.

## Adding a page

Write `docs/<name>.md`, add it to `nav` in `mkdocs.yml` and to the list in `docs/MANUAL.md` (the
list readers see on GitHub), and rebuild.

## Pictures

Screenshots are written `![what it shows](shots/name.png){ .screenshot }` and drawn figures
`![what it shows](figures/name.png){ .diagram }`; a click on either shows it full size. How the
pictures are made is in [For developers](developers.md#the-pictures-in-this-manual).
