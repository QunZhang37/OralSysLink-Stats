.PHONY: lint test fmt paper

lint:
	@echo "Add ruff/flake8 if desired"

test:
	pytest -q

fmt:
	@echo "Format step placeholder"

paper:
	cd docs/paper-latex && pdflatex -interaction=nonstopmode main.tex || true
