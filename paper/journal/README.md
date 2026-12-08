# Journal extension of the SIBGRAPI 2026 paper

Springer Nature `sn-jnl` manuscript. Sections are in `0-*.tex` ... `5-*.tex`, bibliography in `bibtex.bib`.

## Generated content

`tables/*.tex`, `tables/numbers.tex` (the `\num...` macros) and `figures/fig_*.pdf` are produced from the per-seed CSV exports in `data/` by:

```bash
pip install pandas numpy matplotlib
python scripts/build_tables.py   # tables, numbers.tex, fig_test_vs_hard, fig_progression
python scripts/make_figures.py   # all other figures (needs Pillow; uses figures/samples/*.jpg)
```

Do not edit the generated files by hand. Seeds, exclusion of collapsed runs (validation AUC below 0.55) and all aggregation rules are documented at the top of the script.

## Build

The official class is not committed. Download the Springer Nature LaTeX template, copy `sn-jnl.cls` and the `*.bst` files from its `bst/` folder next to `main.tex`, then:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Open items (marked `\RL{...}` in the text)

- Acknowledgements and Declarations (funding, competing interests, data/code availability, author contributions).
- Exact fine-tuning learning rates: the training config and the internal retrospective disagree.
