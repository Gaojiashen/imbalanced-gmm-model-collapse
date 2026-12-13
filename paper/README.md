# Revised English manuscript

Current title: Rare-Mode Collapse and Class-Dependent Synthetic Data Utility in Recursive Gaussian Mixtures.

- `manuscript.pdf`: revised submission-ready article (13 pages).
- `manuscript.tex`: authoritative editable LaTeX source.
- `manuscript.md`: corresponding readable Markdown version.
- `figures/revised/`: six report figures in vector PDF and PNG.
- `data/revised/`: derived summaries for the independent early-collapse test and selected augmentation comparisons.
- `build_revised_figures.py`: reproduces report figures from the saved experimental results; no GMM training.

The body is 690 words excluding headings, figures, tables, references and appendices (751 with conservative heading and inline-formula counting). The report uses 12-point type and double-spaced body text, meeting the course limit of 800 words.

To rebuild, from the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -B paper\build_revised_figures.py
Set-Location paper
pdflatex manuscript.tex
pdflatex manuscript.tex
```

The revised figure builder uses the compact experiment summaries and early-validation checkpoints included in the repository. The previous manuscript and reporting scripts are archived outside the current project.
