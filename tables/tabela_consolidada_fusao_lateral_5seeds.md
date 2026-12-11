# Tabela Consolidada — Fusão Lateral em Múltiplas Sementes (AUC, Revocação e Overhead de Parâmetros)

> **Total de execuções concluídas incluídas:** **84 runs** em **25 configurações** (Test-Hard **integral 181.947 imagens** em 100% dos runs).  
> **Fonte por semente:** `tables/benchmark_fusao_lateral_por_semente.csv` | **Diagnósticos:** `tables/diagnostico_fusao_lateral.csv`.

| Tier | Modelo | Mecanismo | Auxiliar | N | +Params (% Base) | Clean AUC | Hard 182k AUC | DF-40 AUC | Celeb-DF Víd. | FF++ Víd. | **Média 5 AUC** | **Δ vs Base** | Média 5 Revoc. |
| :-: | :--- | :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| T1 | `lateral_clip_zero_conv_fft_mag` | zero_conv | `fft_mag` | **5** | +1.010M (**+1.18%**) | 91.64 ± 0.31% | 85.48 ± 0.49% | 80.03 ± 2.24% | 70.58 ± 3.43% | 76.62 ± 2.25% | **80.87 ± 1.39%** | **+1.43 pp** | 78.56 ± 1.73% |
| T1 | `lateral_clip_zero_conv_fourier_all_srm` | zero_conv | `fourier_all_srm` | **5** | +1.013M (**+1.18%**) | 91.70 ± 0.57% | 85.06 ± 1.09% | 78.32 ± 1.53% | 71.67 ± 8.25% | 76.09 ± 3.56% | **80.56 ± 2.27%** | **+1.12 pp** | 78.28 ± 3.85% |
| T1 | `lateral_clip_film_fft_highpass` | film | `fft_highpass` | **5** | +1.098M (**+1.28%**) | 91.29 ± 0.29% | 85.34 ± 0.40% | 80.18 ± 1.45% | 68.69 ± 0.62% | 76.22 ± 1.86% | **80.34 ± 0.55%** | **+0.90 pp** | 74.83 ± 3.01% |
| T1 | `lateral_clip_zero_conv_srm_only` | zero_conv | `srm_only` | **5** | +1.011M (**+1.18%**) | 91.44 ± 0.27% | 85.10 ± 0.34% | 78.72 ± 1.20% | 69.57 ± 1.77% | 76.24 ± 1.32% | **80.22 ± 0.64%** | **+0.77 pp** | 78.14 ± 1.94% |
| T1 | `lateral_clip_film_fourier_all_srm` | film | `fourier_all_srm` | **5** | +1.100M (**+1.28%**) | 91.32 ± 0.37% | 85.42 ± 0.58% | 80.42 ± 1.44% | 68.94 ± 2.66% | 74.61 ± 1.53% | **80.15 ± 0.83%** | **+0.70 pp** | 76.86 ± 3.01% |
| T1 | `lateral_clip_zero_conv_fft_highpass` | zero_conv | `fft_highpass` | **5** | +1.010M (**+1.18%**) | 91.63 ± 0.41% | 85.12 ± 0.65% | 77.25 ± 2.03% | 69.86 ± 5.17% | 75.25 ± 3.62% | **79.82 ± 1.86%** | **+0.38 pp** | 77.91 ± 2.27% |
| T1 | `lateral_clip_zero_conv_fft_phase` | zero_conv | `fft_phase` | **5** | +1.010M (**+1.18%**) | 85.34 ± 13.43% | 78.91 ± 13.15% | 70.74 ± 18.81% | 65.42 ± 6.81% | 70.86 ± 7.70% | **74.25 ± 11.86%** | **-5.19 pp** | 81.57 ± 9.73% |
| T2 | `lateral_zero_conv_srm_only` | zero_conv | `srm_only` | **5** | +0.618M (**+0.71%**) | 92.63 ± 0.60% | 84.89 ± 1.04% | 79.27 ± 1.67% | 64.65 ± 2.52% | 65.38 ± 2.97% | **77.37 ± 0.96%** | **+0.64 pp** | 76.05 ± 3.22% |
| T2 | `lateral_zero_conv_fft_phase` | zero_conv | `fft_phase` | **3** | +0.617M (**+0.70%**) | 92.83 ± 1.00% | 85.28 ± 0.92% | 78.95 ± 0.45% | 64.62 ± 2.37% | 64.92 ± 0.75% | **77.31 ± 0.31%** | **+0.47 pp** | 76.05 ± 2.36% |
| T2 | `lateral_film_fft_highpass` | film | `fft_highpass` | **5** | +1.054M (**+1.20%**) | 92.88 ± 0.68% | 84.79 ± 0.97% | 79.91 ± 1.66% | 64.48 ± 2.79% | 63.84 ± 1.63% | **77.18 ± 0.86%** | **+0.45 pp** | 76.69 ± 2.53% |
| T2 | `lateral_film_fft_mag` | film | `fft_mag` | **3** | +1.054M (**+1.20%**) | 93.05 ± 0.87% | 85.30 ± 0.69% | 80.24 ± 1.47% | 62.96 ± 2.02% | 64.16 ± 1.38% | **77.14 ± 0.53%** | **+0.30 pp** | 77.96 ± 2.57% |
| T2 | `lateral_film_fft_phase` | film | `fft_phase` | **5** | +1.054M (**+1.20%**) | 92.75 ± 0.80% | 84.73 ± 1.22% | 79.45 ± 2.12% | 64.83 ± 2.00% | 63.90 ± 1.70% | **77.13 ± 0.82%** | **+0.40 pp** | 76.27 ± 2.18% |
| T2 | `lateral_zero_conv_fourier_all_srm` | zero_conv | `fourier_all_srm` | **4** | +0.619M (**+0.71%**) | 92.83 ± 0.68% | 84.77 ± 1.35% | 80.08 ± 2.24% | 63.89 ± 2.81% | 64.06 ± 1.72% | **77.13 ± 0.82%** | **+0.12 pp** | 74.94 ± 3.57% |
| T2 | `lateral_film_fourier_all_srm` | film | `fourier_all_srm` | **5** | +1.057M (**+1.21%**) | 92.79 ± 0.66% | 85.02 ± 1.33% | 79.66 ± 2.35% | 64.07 ± 2.43% | 63.89 ± 1.11% | **77.08 ± 0.52%** | **+0.35 pp** | 78.03 ± 3.18% |
| T2 | `lateral_zero_conv_fft_mag` | zero_conv | `fft_mag` | **5** | +0.617M (**+0.70%**) | 92.66 ± 0.63% | 84.99 ± 1.34% | 78.88 ± 2.20% | 64.62 ± 1.25% | 63.76 ± 1.64% | **76.98 ± 0.81%** | **+0.25 pp** | 77.65 ± 2.17% |
| T2 | `lateral_zero_conv_fft_highpass` | zero_conv | `fft_highpass` | **5** | +0.617M (**+0.70%**) | 92.75 ± 0.64% | 84.64 ± 1.21% | 79.13 ± 3.43% | 64.60 ± 2.81% | 63.62 ± 1.79% | **76.95 ± 1.03%** | **+0.21 pp** | 77.53 ± 3.10% |
| T2 | `lateral_film_srm_only` | film | `srm_only` | **1** | +1.056M (**+1.21%**) | 92.56% | 84.48% | 79.66% | 63.30% | 62.40% | **76.48%** | **+0.40 pp** | 75.90% |
| T3 | `lateral_dino_mb2_hp_srm` | multibranch_zero_conv | `fft_highpass+srm_only` | **1** | +0.830M (**+0.95%**) | 92.72% | 84.61% | 80.30% | 66.60% | 65.36% | **77.92%** | **+1.84 pp** | 76.65% |
| T3 | `lateral_dino_mb4_mag_hp_phase_srm` | multibranch_zero_conv | `fft_mag+fft_highpass+fft_phase+srm_only` | **1** | +1.659M (**+1.90%**) | 91.72% | 83.67% | 78.50% | 65.85% | 66.83% | **77.31%** | **+1.23 pp** | 74.06% |
| T3 | `lateral_dino_mb3_mag_hp_srm` | multibranch_zero_conv | `fft_mag+fft_highpass+srm_only` | **1** | +1.244M (**+1.42%**) | 91.86% | 83.43% | 80.89% | 64.39% | 62.09% | **76.53%** | **+0.45 pp** | 76.34% |
| T4 | `lateral_dino_srm_only_zero_conv_rgb` | zero_conv | `rgb` | **1** | +0.618M (**+0.71%**) | 82.04% | 73.42% | 62.73% | 75.89% | 69.04% | **72.62%** | **+0.11 pp** | 77.53% |
| T4 | `lateral_resnet_srm_only_zero_conv_rgb` | zero_conv | `rgb` | **1** | +0.443M (**+3.96%**) | 82.30% | 73.04% | 66.86% | 68.74% | 67.71% | **71.73%** | **-0.10 pp** | 77.45% |
| T4 | `lateral_dino_fft_highpass_zero_conv_rgb` | zero_conv | `rgb` | **1** | +0.618M (**+0.71%**) | 74.56% | 68.18% | 54.18% | 63.45% | 67.52% | **65.58%** | **+6.45 pp** | 88.34% |
| T4 | `lateral_dino_fft_mag_zero_conv_rgb` | zero_conv | `rgb` | **1** | +0.618M (**+0.71%**) | 73.36% | 68.85% | 50.55% | 66.93% | 67.60% | **65.46%** | **+8.14 pp** | 88.45% |
| T4 | `lateral_dino_fourier_all_srm_zero_conv_rgb` | zero_conv | `rgb` | **1** | +0.618M (**+0.71%**) | 70.14% | 61.03% | 53.82% | 66.11% | 65.07% | **63.24%** | **+1.53 pp** | 92.20% |
