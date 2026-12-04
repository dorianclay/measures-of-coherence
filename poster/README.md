# Poster: Does Training on Decisions Make an LLM Agent Coherent?

10-703 final-project poster at ICML main-conference size: landscape, 48 in wide x 36 in tall.

## Build

`poster.org` is the source; `poster.tex` is generated from it (and gitignored).

```sh
make               # export poster.org -> poster.tex, then latexmk -> build/poster.pdf
make tex           # export only
make clean
```

`make` runs `emacs -Q --batch -l export.el`, so no personal Emacs config is involved
(tested with the Org 9.6 bundled with Emacs 29). Exporting interactively with
`C-c C-e l b` gives the same LaTeX, since every setting lives in `poster.org` and the
theme. Needs Emacs and TeX Live (lualatex, biber, latexmk); the theme sets Libertinus fonts with fontspec, so pdflatex will not work.

## Rebuild on save

`.dir-locals.el` loads `autobuild.el` for `poster.org`: each save runs `make` in the
background, so `build/poster.pdf` updates on its own (output in `*poster-build*`; a
save during a build queues one more). The first time you open the file, Emacs asks
whether to run the directory's `eval` local variable: answer `!` to trust it. Open
the PDF in a viewer that reloads changed files (Skim, `pdf-tools`, VS Code), and
don't also run `latexmk -pvc`, which would build into the same folder.

## Layout

- `poster.org`: all content and the LaTeX preamble. One frame (`BEAMER_env: fullframe`)
  holds a `columns` heading; its children are four content columns and the gaps between
  them (`BEAMER_col`). Headings under a column are blocks; `BEAMER_env: alertblock` makes
  the red one. Header comments in the file list the Org-to-LaTeX conventions it relies on.
- `beamerthemeicmlposter.sty`: colors, fonts, block and header styling, `\stress{}`, and the
  `promptbox` environment (`#+begin_promptbox`).
- `export.el`, `Makefile`, `latexmkrc`: the build; `autobuild.el`, `.dir-locals.el`: rebuild on save.
- `references.bib`: only the entries the poster cites. Cite with Org's `[cite:@key]`
  (`SPC m @`); on export, any cited entry missing here is copied in from the Zotero
  export (`BIB_SOURCE`, default `~/org/references.bib`), so the folder still builds on
  its own.
- `figures/`: copied from `measures-of-coherence/experiments/003-umbrella-pilot/figures/`.
  When the analysis scripts regenerate them, copy them over again.

`\TODO{...}` prints in red; search for it to find what still needs writing.
The draft text is condensed from the "Coherence Under Reinforcement Learning" chapter of `writing-sample`.
