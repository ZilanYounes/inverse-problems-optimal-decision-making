PYTHON ?= python
TECTONIC ?= tectonic

.PHONY: all reproduce test verify report

all: verify test report

reproduce:
	$(PYTHON) -m inverse_heat_transfer.pipeline
	$(PYTHON) -m inverse_heat_transfer.decision_pipeline
	$(PYTHON) -m inverse_heat_transfer.quantisation

test:
	$(PYTHON) -m pytest

verify: reproduce
	$(PYTHON) scripts/verify_results.py
	$(PYTHON) scripts/verify_decisions.py
	$(PYTHON) scripts/verify_quantisation.py

report: reproduce
	mkdir -p report/.build
	cd report && $(TECTONIC) --keep-logs --outdir .build research_report.tex
	cp report/.build/research_report.pdf report/research_report.pdf
