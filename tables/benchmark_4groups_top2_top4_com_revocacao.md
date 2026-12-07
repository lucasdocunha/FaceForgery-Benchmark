# Comparativo Sistemático de Ensembles (Top-2 ao Top-4 em 4 Categorias) — AUC e Revocação

> **Critério de Seleção:** Limiar calibrado via índice de Youden estritamente na validação do MFFI (congelado para todos os testes).

| Categoria | Comitê | Fusão | Test AUC / Revoc. | Test-Hard AUC / Revoc. | Celeb-DF Víd. AUC / Revoc. | DF-40 P1 AUC / Revoc. | DF-40 P2 Revoc. (650k) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Espacial Robusto | Top-2 | `média geométrica` | 94.7% / **79.5%** | 89.0% / **70.8%** | 67.3% / **94.1%** | 81.2% / **81.0%** | **88.2%** |
| Espacial Robusto | Top-3 | `pesos ótimos (SLSQP)` | 94.2% / **76.3%** | 87.3% / **65.9%** | 65.6% / **68.8%** | 80.6% / **74.7%** | **81.8%** |
| Espacial Robusto | Top-4 | `pesos ótimos (SLSQP)` | 94.2% / **76.3%** | 87.3% / **65.9%** | 65.6% / **68.8%** | 80.6% / **74.7%** | **81.8%** |
| Espacial Convencional | Top-2 | `média geométrica` | 94.9% / **80.2%** | 83.4% / **61.0%** | 65.4% / **76.5%** | 78.7% / **72.3%** | **77.7%** |
| Espacial Convencional | Top-3 | `stacking (reg. log.)` | 94.6% / **78.2%** | 80.9% / **55.8%** | 70.6% / **56.8%** | 77.1% / **66.7%** | **72.3%** |
| Espacial Convencional | Top-4 | `stacking (reg. log.)` | 94.6% / **78.4%** | 80.6% / **57.0%** | 70.8% / **58.2%** | 77.2% / **68.4%** | **74.6%** |
| Híbrido Multidomínio | Top-2 | `stacking (reg. log.)` | 94.6% / **76.8%** | 80.1% / **65.6%** | 73.2% / **81.8%** | 77.4% / **73.4%** | **80.5%** |
| Híbrido Multidomínio | Top-3 | `média geométrica` | 95.1% / **78.8%** | 82.8% / **64.0%** | 73.8% / **97.4%** | 81.8% / **77.4%** | **84.5%** |
| Híbrido Multidomínio | Top-4 | `pesos ótimos (SLSQP)` | 94.8% / **78.2%** | 82.6% / **68.4%** | 74.0% / **91.8%** | 79.7% / **76.9%** | **84.2%** |
| Não-RGB (SRM e Frequência) | Top-2 | `stacking (reg. log.)` | 85.3% / **72.9%** | 68.9% / **67.6%** | 72.4% / **99.7%** | 63.7% / **78.0%** | **85.1%** |
| Não-RGB (SRM e Frequência) | Top-3 | `stacking (reg. log.)` | 85.5% / **70.6%** | 69.9% / **63.9%** | 76.8% / **99.7%** | 64.0% / **76.9%** | **82.2%** |
| Não-RGB (SRM e Frequência) | Top-4 | `stacking (reg. log.)` | 85.5% / **70.7%** | 69.9% / **63.7%** | 77.4% / **99.7%** | 63.7% / **76.8%** | **83.6%** |
