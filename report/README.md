# Reproducibility report (LaTeX)

English report for the CFR reproduction, based on `main.tex` and `refs.bib`.

## Compile

Overleaf: upload `main.tex`, `refs.bib` and the `figures/` folder, set
`main.tex` as the main document, then compile with pdfLaTeX (run BibTeX when
prompted, or simply use the standard Overleaf recipe).

Local (if a TeX distribution is installed):

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

The compiled output is 8-9 pages with 4 figures and 4 tables (not compiled in
this environment because no TeX distribution is installed here).

## Contents

- `report.md`: Markdown version, structured after the Papers with Code
  reproducibility report (Reproducibility Summary, Scope of reproducibility,
  Methodology with model/games/settings/evaluation/compute, Results,
  Discussion, Conclusion)
- `main.tex`: full report (older paper-style section order)
- `refs.bib`: 4 references (Zinkevich et al. 2007; Tammelin 2014;
  Lanctot et al. 2009; Hart & Mas-Colell 2000)
- `figures/`: copies of the four PNG plots from `../results/`

If the course requires a specific Overleaf template, paste the body of
`main.tex` into that template and keep the `\usepackage` lines.
