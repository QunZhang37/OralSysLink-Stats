# OralSysLink-Stats: Statistical Correlation Between Systemic Health and Oral Conditions

**Short description:** Reproducible research codebase for analyzing links between *oral conditions* (caries, periodontitis) and *systemic health* (e.g., diabetes, CVD, obesity) using modern statistical modeling, causal-inference framing, survival analysis, and explainable ML.

## Key features
- **Clean pipeline**: data synth/ingest → preprocessing → EDA → models → diagnostics → reporting
- **Statistics**: GLM/Logit/Poisson, mixed-effects (panel), mediation, propensity scores, survival
- **ML**: tree ensembles & calibrated risk models with explainability (permutation/SHAP-friendly hooks)
- **Causal flavor**: DAG templates, confounder selection checklists, propensity score weighting (IPTW)
- **Validation**: K-fold CV, bootstrapped CIs, calibration (Brier, reliability), subgroup fairness slices
- **Outputs**: publication-grade figures, tables, and a paper skeleton (LaTeX)

> Data: includes a **synthetic, de-identified cohort** generator that mimics common oral–systemic patterns for experimentation.

---

## Quickstart
```bash
# (Option A) Minimal
pip install -r requirements.txt

# (Option B) Conda
conda env create -f environment.yml && conda activate oralsyslink

# 1) Generate synthetic cohort
python -m oslink.scripts.make_dataset --n 5000 --seed 42 --out data/processed/synth.csv

# 2) Run full analysis (stats + ML + survival + mediation + reports)
python -m oslink.scripts.run_analysis --data data/processed/synth.csv --out outputs/run1

# 3) Build paper (LaTeX)
make paper
```
---

## Repository layout
```
OralSysLink-Stats/
 ├─ oslink/                       # Python package
 │  ├─ data.py                    # Synthetic data generator + loaders
 │  ├─ preprocess.py              # Cleaning, imputation, encoding, splits
 │  ├─ eda.py                     # Descriptive stats, correlation, plots
 │  ├─ models.py                  # GLM/Logit/Mixed, ML classifiers
 │  ├─ survival.py                # Cox PH, Aalen, Kaplan–Meier utilities
 │  ├─ mediation.py               # Simple mediation analysis via statsmodels
 │  ├─ causal.py                  # Propensity score estimation & IPTW
 │  ├─ calibration.py             # Brier, reliability diagram
 │  ├─ viz.py                     # Plot helpers (matplotlib)
 │  ├─ utils.py                   # Seeds, I/O, metrics helpers
 │  └─ __init__.py
 ├─ scripts/
 │  ├─ make_dataset.py
 │  └─ run_analysis.py
 ├─ notebooks/                    # Jupyter demos (placeholders)
 ├─ docs/
 │  ├─ paper-outline.md
 │  └─ paper-latex/main.tex
 ├─ tests/                        # Pytest smoke tests
 ├─ ci/                           # Lint/test config stubs
 ├─ data/README.md                # Data usage notes
 ├─ outputs/ (created at runtime)
 ├─ .gitignore
 ├─ LICENSE
 ├─ CITATION.cff
 ├─ CODE_OF_CONDUCT.md
 ├─ CONTRIBUTING.md
 ├─ SECURITY.md
 ├─ requirements.txt
 ├─ environment.yml
 ├─ pyproject.toml
 ├─ setup.cfg
 ├─ Makefile
 └─ Dockerfile
```

## Ethics & compliance
- Use real PHI only under approved IRB and HIPAA-compliant workflows.
- Synthetic data is illustrative; external datasets require proper licenses and citations.
