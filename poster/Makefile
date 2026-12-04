# make        export poster.org -> poster.tex, then build build/poster.pdf
# make tex    export only
# make clean  remove build output and the exported poster.tex
EMACS ?= emacs

all: build/poster.pdf

tex: poster.tex

poster.tex: poster.org export.el
	$(EMACS) -Q --batch -l export.el

build/poster.pdf: poster.tex beamerthemeicmlposter.sty references.bib $(wildcard figures/*)
	latexmk -interaction=nonstopmode -halt-on-error

clean:
	latexmk -C
	rm -f poster.tex

.PHONY: all tex clean
