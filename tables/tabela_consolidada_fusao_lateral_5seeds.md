# Tabela Consolidada — Fusão Lateral em Múltiplas Sementes (AUC, Revocação e Overhead de Parâmetros)

> **Total de execuções concluídas incluídas:** **34 runs** em **24 configurações** (Test-Hard **integral 181.947 imagens** em 100% dos runs).  
> **Fonte por semente:** `tables/benchmark_fusao_lateral_por_semente.csv` | **Diagnósticos:** `tables/diagnostico_fusao_lateral.csv`.

| Tier | Modelo | Mecanismo | Auxiliar | N | +Params (% Base) | Clean AUC | Hard 182k AUC | DF-40 AUC | Celeb-DF Víd. | FF++ Víd. | **Média 5 AUC** | **Δ vs Base** | Média 5 Revoc. |
| :-: | :--- | :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| T1 | `lateral_clip_zero_conv_fft_mag` | zero_conv | `fft_mag` | **5** | +1.010M (**+1.18%**) | 91.64 ± 0.31% | 85.48 ± 0.49% | 80.03 ± 2.24% | 70.58 ± 3.43% | 76.62 ± 2.25% | **80.87 ± 1.39%** | **+1.43 pp** | 78.56 ± 1.73% |
| T1 | `lateral_clip_film_fft_highpass` | film | `fft_highpass` | **5** | +1.098M (**+1.28%**) | 91.29 ± 0.29% | 85.34 ± 0.40% | 80.18 ± 1.45% | 68.69 ± 0.62% | 76.22 ± 1.86% | **80.34 ± 0.55%** | **+0.90 pp** | 74.83 ± 3.01% |
| T1 | `lateral_clip_zero_conv_srm_only` | zero_conv | `srm_only` | **3** | +1.011M (**+1.18%**) | 91.27 ± 0.03% | 85.21 ± 0.31% | 78.70 ± 1.12% | 69.18 ± 2.37% | 76.83 ± 1.48% | **80.24 ± 0.88%** | **+0.82 pp** | 77.69 ± 2.18% |
| T1 | `lateral_clip_zero_conv_fourier_all_srm` | zero_conv | `fourier_all_srm` | **1** | +1.013M (**+1.18%**) | 92.04% | 85.38% | 80.02% | 66.27% | 75.21% | **79.79%** | **+0.68 pp** | 75.66% |
| T1 | `lateral_clip_zero_conv_fft_phase` | zero_conv | `fft_phase` | **1** | +1.010M (**+1.18%**) | 91.46% | 84.82% | 80.74% | 67.21% | 74.16% | **79.68%** | **+0.57 pp** | 76.15% |
| T1 | `lateral_clip_zero_conv_fft_highpass` | zero_conv | `fft_highpass` | **1** | +1.010M (**+1.18%**) | 91.80% | 85.03% | 79.06% | 65.45% | 74.01% | **79.07%** | **-0.04 pp** | 77.89% |
| T2 | `lateral_zero_conv_fft_highpass` | zero_conv | `fft_highpass` | **1** | +0.617M (**+0.70%**) | 92.78% | 84.05% | 82.55% | 67.74% | 65.44% | **78.51%** | **+2.43 pp** | 77.71% |
| T2 | `lateral_film_fft_highpass` | film | `fft_highpass` | **1** | +1.054M (**+1.20%**) | 92.69% | 84.69% | 82.37% | 66.60% | 64.35% | **78.14%** | **+2.06 pp** | 76.83% |
| T2 | `lateral_zero_conv_srm_only` | zero_conv | `srm_only` | **1** | +0.618M (**+0.71%**) | 92.25% | 83.91% | 81.41% | 65.98% | 66.93% | **78.10%** | **+2.02 pp** | 77.14% |
| T2 | `lateral_film_fft_phase` | film | `fft_phase` | **1** | +1.054M (**+1.20%**) | 92.63% | 84.82% | 81.83% | 65.95% | 64.20% | **77.89%** | **+1.81 pp** | 76.37% |
| T2 | `lateral_zero_conv_fft_mag` | zero_conv | `fft_mag` | **1** | +0.617M (**+0.70%**) | 92.47% | 84.30% | 80.26% | 66.64% | 65.56% | **77.85%** | **+1.77 pp** | 76.79% |
| T2 | `lateral_film_fourier_all_srm` | film | `fourier_all_srm` | **1** | +1.057M (**+1.21%**) | 92.69% | 84.75% | 81.98% | 66.10% | 63.48% | **77.80%** | **+1.72 pp** | 78.74% |
| T2 | `lateral_zero_conv_fourier_all_srm` | zero_conv | `fourier_all_srm` | **1** | +0.619M (**+0.71%**) | 92.47% | 84.25% | 82.40% | 65.11% | 63.74% | **77.59%** | **+1.52 pp** | 79.23% |
| T2 | `lateral_zero_conv_fft_phase` | zero_conv | `fft_phase` | **1** | +0.617M (**+0.70%**) | 92.01% | 84.36% | 79.38% | 66.92% | 65.25% | **77.58%** | **+1.51 pp** | 77.88% |
| T2 | `lateral_film_fft_mag` | film | `fft_mag` | **1** | +1.054M (**+1.20%**) | 92.26% | 84.51% | 81.67% | 63.93% | 62.72% | **77.02%** | **+0.94 pp** | 78.34% |
| T2 | `lateral_film_srm_only` | film | `srm_only` | **1** | +1.056M (**+1.21%**) | 92.56% | 84.48% | 79.66% | 63.30% | 62.40% | **76.48%** | **+0.40 pp** | 75.90% |
| T3 | `lateral_dino_mb2_hp_srm` | multibranch_zero_conv | `fft_highpass+srm_only` | **1** | +0.830M (**+0.95%**) | 92.72% | 84.61% | 80.30% | 66.60% | 65.36% | **77.92%** | **+1.84 pp** | 76.65% |
| T3 | `lateral_dino_mb4_mag_hp_phase_srm` | multibranch_zero_conv | `fft_mag+fft_highpass+fft_phase+srm_only` | **1** | +1.659M (**+1.90%**) | 91.72% | 83.67% | 78.50% | 65.85% | 66.83% | **77.31%** | **+1.23 pp** | 74.06% |
| T3 | `lateral_dino_mb3_mag_hp_srm` | multibranch_zero_conv | `fft_mag+fft_highpass+srm_only` | **1** | +1.244M (**+1.42%**) | 91.86% | 83.43% | 80.89% | 64.39% | 62.09% | **76.53%** | **+0.45 pp** | 76.34% |
| T4 | `lateral_dino_srm_only_zero_conv_rgb` | zero_conv | `rgb` | **1** | +0.618M (**+0.71%**) | 82.04% | 73.42% | 62.73% | 75.89% | 69.04% | **72.62%** | **+0.11 pp** | 77.53% |
| T4 | `lateral_resnet_srm_only_zero_conv_rgb` | zero_conv | `rgb` | **1** | +0.443M (**+3.96%**) | 82.30% | 73.04% | 66.86% | 68.74% | 67.71% | **71.73%** | **-0.10 pp** | 77.45% |
| T4 | `lateral_dino_fft_highpass_zero_conv_rgb` | zero_conv | `rgb` | **1** | +0.618M (**+0.71%**) | 74.56% | 68.18% | 54.18% | 63.45% | 67.52% | **65.58%** | **+6.45 pp** | 88.34% |
| T4 | `lateral_dino_fft_mag_zero_conv_rgb` | zero_conv | `rgb` | **1** | +0.618M (**+0.71%**) | 73.36% | 68.85% | 50.55% | 66.93% | 67.60% | **65.46%** | **+8.14 pp** | 88.45% |
| T4 | `lateral_dino_fourier_all_srm_zero_conv_rgb` | zero_conv | `rgb` | **1** | +0.618M (**+0.71%**) | 70.14% | 61.03% | 53.82% | 66.11% | 65.07% | **63.24%** | **+1.53 pp** | 92.20% |
