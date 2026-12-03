# Makefile para la presentación LoRA (beamer + metropolis)
#
# Motor: XeLaTeX via latexmk. Es el unico motor funcional en este entorno:
#   - pdfLaTeX rompe con el emoji y varios Unicode (no soporta UTF-8 real).
#   - LuaLaTeX tiene el caché de luaotfload roto (cae a nullfont).
# latexmk se encarga de las pasadas múltiples y de bibtex automáticamente.

JOB     := presentation
TEX     := $(JOB).tex
PDF     := $(JOB).pdf
LATEXMK := latexmk
ENGINE  := -xelatex

LATEXMK_FLAGS := -interaction=nonstopmode

# Auxiliares de beamer que latexmk -c no siempre elimina
BEAMER_AUX := $(JOB).nav $(JOB).snm $(JOB).vrb

.PHONY: all pdf view watch clean cleanall

all: pdf

pdf:
	$(LATEXMK) -pdf $(ENGINE) $(LATEXMK_FLAGS) $(TEX) \
	  || { rm -f $(JOB).aux $(BEAMER_AUX); $(LATEXMK) -pdf $(ENGINE) $(LATEXMK_FLAGS) $(TEX); }

# Recompila automáticamente al guardar (ctrl-c para salir)
watch:
	$(LATEXMK) -pdf $(ENGINE) $(LATEXMK_FLAGS) -pvc $(TEX)

view: pdf
	xdg-open $(PDF)

# Elimina auxiliares (.aux, .log, .xdv, etc.), conserva el PDF
clean:
	$(LATEXMK) -c $(ENGINE) $(LATEXMK_FLAGS) $(TEX)
	rm -f $(BEAMER_AUX)

# Elimina todo lo generado, incluido el PDF
cleanall:
	$(LATEXMK) -C $(ENGINE) $(LATEXMK_FLAGS) $(TEX)
	rm -f $(BEAMER_AUX) $(PDF)
