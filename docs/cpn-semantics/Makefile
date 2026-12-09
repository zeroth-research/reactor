MAIN := cpn-semantics
LATEXMK := latexmk -pdf -bibtex -interaction=nonstopmode -halt-on-error
# Revision to diff the working copy against: make diff REV=main
REV ?= HEAD
DIFF := $(MAIN)-diff

.PHONY: all watch diff clean distclean

all: $(MAIN).pdf

$(MAIN).pdf: $(wildcard *.tex) $(wildcard *.bib)
	$(LATEXMK) $(MAIN).tex

watch:
	$(LATEXMK) -pvc $(MAIN).tex

# Rendered diff (requires latexdiff): changes vs $(REV) marked up in $(DIFF).pdf
diff:
	git show $(REV):./$(MAIN).tex > $(DIFF)-old.tex
	latexdiff $(DIFF)-old.tex $(MAIN).tex > $(DIFF).tex
	$(LATEXMK) $(DIFF).tex

clean:
	latexmk -bibtex -c $(MAIN).tex
	rm -f $(MAIN)-diff*

distclean:
	latexmk -bibtex -C $(MAIN).tex
	rm -f $(MAIN)-diff*
