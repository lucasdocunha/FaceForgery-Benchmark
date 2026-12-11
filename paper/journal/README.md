# Journal extension of the SIBGRAPI 2026 paper

Springer Nature `sn-jnl` manuscript. Sections: `1-intro`, `2-related`, `3-setup` (Datasets and Methodology), `4-results` (five result parts), `5-conclusions`, `6-appendix`, `7-declarations`; bibliography in `bibtex.bib`.

## Generated content

`tables/*.tex`, `tables/numbers.tex` (the `\num...` macros) and `figures/fig_*.pdf` are produced from the per-seed CSV exports in `data/` by:

```bash
pip install pandas numpy matplotlib
python scripts/build_tables.py   # tables/*.tex and numbers.tex (shared data layer: scripts/common.py)
python scripts/make_figures.py   # all figures (needs Pillow; uses figures/samples/*.jpg)
```

Do not edit the generated files by hand. Seeds, exclusion of collapsed runs (validation AUC below 0.55) and the aggregation rules are in `scripts/common.py`. Values with a single seed are printed bare and values with two or more seeds as mean ± std, so rerunning the scripts after new seeds arrive updates every table and `\num...` macro. `make_figures.py` also writes `fig_test_vs_hard`, `fig_progression` and `fig_cross`, which the current text does not include.

## Build

The official class is not committed. Download the Springer Nature LaTeX template, copy `sn-jnl.cls` and the `*.bst` files from its `bst/` folder next to `main.tex`, then:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Open items (marked `\RL{...}` in the text)

- Acknowledgements and Declarations (funding, competing interests, data/code availability, author contributions).
- Exact fine-tuning learning rates: the training config and the internal retrospective disagree.
- Add FF++ example frames to the dataset figure (`fig_datasets`).
- Confirm that all MoE runs used soft routing (explanation of the router in the methodology).
- Re-run the DF-40 evaluation of the robust RGB CLIP model (its file was corrupted by the half-precision overflow) and check the technique-to-paradigm grouping of DF-40.
