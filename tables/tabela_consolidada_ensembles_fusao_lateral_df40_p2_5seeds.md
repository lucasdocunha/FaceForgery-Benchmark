# Ensembles com Fusão Lateral no DF-40 Protocolo 2 (650.549 fakes, 24 geradores, 5 seeds)

| Categoria | Comitê / Modelo | Custo | Regra | **Revoc. Micro (650k)** | **Macro 24 Téc.** | Difusão | Síntese GAN | Troca Facial | Edição/T2I | Avatares |
| :--- | :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lateral + SRM Especialista | **Top-3 Híbrido (CLIP ZC-Mag + DINO MB4 + DINO SRM-only)** | 3 backbones | `geom` | **90.01 ± 0.37%** | **80.85 ± 0.40%** | 69.20 ± 1.79% | 76.57 ± 1.25% | 96.95 ± 0.82% | 93.73 ± 4.20% | 68.42 ± 2.65% |
| Cross-Backbone Lateral | **Top-2 Hard-Opt (CLIP Mag + DINO FiLM-Phase)** | 2 backbones (+1.19%) | `arith` | **89.52 ± 1.68%** | **81.35 ± 1.91%** | 68.15 ± 3.31% | 79.84 ± 1.28% | 95.50 ± 1.38% | 95.24 ± 2.55% | 68.96 ± 4.63% |
| Ensemble Base | **BASE Top-2 (CLIP RGB† + DINO RGB†)** | 2 backbones (173.4M) | `geom` | **89.29 ± 2.25%** | **80.39 ± 2.44%** | 69.51 ± 5.20% | 76.95 ± 1.59% | 95.16 ± 1.06% | 92.81 ± 2.56% | 67.05 ± 4.33% |
| Cross-Backbone Lateral | **Top-2 FiLM (CLIP FiLM-HP + DINO FiLM-HP)** | 2 backbones (+1.24%) | `arith` | **89.00 ± 1.76%** | **81.06 ± 1.62%** | 67.48 ± 2.94% | 79.29 ± 2.10% | 94.61 ± 1.63% | 95.97 ± 0.97% | 70.22 ± 2.06% |
| Lateral + SRM Especialista | **Top-5 Híbrido (CLIP Mag+FiLM + DINO MB4+SRM + DINO SRM-only)** | 3 backbones | `geom` | **88.92 ± 1.44%** | **79.82 ± 1.60%** | 67.35 ± 4.19% | 76.57 ± 1.07% | 96.59 ± 1.05% | 92.74 ± 3.08% | 65.42 ± 2.44% |
| Cross-Backbone Lateral | **Top-2 Single-Branch (CLIP Mag + DINO SRM)** | 2 backbones (+0.94%) | `arith` | **88.61 ± 1.66%** | **80.19 ± 2.37%** | 66.68 ± 3.83% | 79.32 ± 1.23% | 94.84 ± 1.41% | 94.09 ± 3.95% | 65.69 ± 5.16% |
| Cross-Backbone Lateral | **Top-8 Lateral (4 CLIP Lat + 4 DINO Lat)** | 2 backbones (+4.91%) | `arith` | **88.41 ± 1.56%** | **80.23 ± 1.82%** | 66.33 ± 3.20% | 78.64 ± 1.40% | 94.55 ± 1.47% | 95.73 ± 1.74% | 66.81 ± 3.68% |
| Cross-Backbone Lateral | **Top-6 Lateral (3 CLIP Lat + 3 DINO Lat)** | 2 backbones (+3.72%) | `arith` | **88.21 ± 1.31%** | **79.95 ± 1.48%** | 66.23 ± 2.62% | 78.49 ± 1.27% | 94.34 ± 1.37% | 95.21 ± 1.99% | 65.87 ± 3.04% |
| Cross-Backbone Lateral | **Top-4 Lateral (CLIP Mag+FiLM + DINO MB4+SRM)** | 2 backbones (+2.53%) | `arith` | **87.82 ± 1.58%** | **79.64 ± 2.02%** | 66.28 ± 3.36% | 78.61 ± 1.25% | 93.78 ± 1.74% | 94.49 ± 2.06% | 64.47 ± 4.95% |
| Cross-Backbone Lateral | **Top-2 Campeões (CLIP ZC-Mag + DINO MB4)** | 2 backbones (+1.54%) | `arith` | **87.69 ± 1.84%** | **79.69 ± 1.96%** | 67.04 ± 3.09% | 78.35 ± 1.24% | 93.58 ± 1.86% | 94.12 ± 2.39% | 64.41 ± 6.12% |
| Individual (Base) | **DINOv3 ConvNeXt-B RGB† (base)** | 1 backbone (87.6M) | `arith` | **85.78 ± 3.04%** | **77.16 ± 2.99%** | 63.88 ± 6.87% | 73.71 ± 2.10% | 93.84 ± 2.60% | 92.67 ± 4.21% | 61.24 ± 5.78% |
| Individual (Base) | **CLIP ViT-B/16 RGB† (base)** | 1 backbone (85.8M) | `arith` | **83.46 ± 2.47%** | **77.65 ± 2.24%** | 70.67 ± 2.67% | 74.68 ± 3.06% | 85.52 ± 1.83% | 88.65 ± 1.08% | 69.27 ± 3.31% |
| Same-Backbone Lateral | **CLIP-Only Lateral Top-3 (Mag+FiLM+SRM)** | 1 backbone (+3.64%) | `arith` | **82.72 ± 2.28%** | **76.58 ± 2.21%** | 67.59 ± 2.24% | 71.94 ± 2.52% | 87.17 ± 2.37% | 91.67 ± 2.70% | 65.33 ± 3.75% |
| Same-Backbone Lateral | **CLIP-Only Lateral Top-4 (4 ramos)** | 1 backbone (+4.82%) | `arith` | **82.58 ± 1.66%** | **76.48 ± 1.47%** | 67.24 ± 1.15% | 71.57 ± 1.66% | 87.13 ± 1.87% | 92.20 ± 2.41% | 65.40 ± 2.49% |
| Individual (Lateral) | **CLIP Zero-Conv + FFT Mag** | 1 backbone (+1.18%) | `arith` | **81.65 ± 2.72%** | **75.38 ± 2.39%** | 65.47 ± 2.17% | 71.19 ± 3.42% | 86.53 ± 2.64% | 90.82 ± 3.70% | 63.81 ± 6.05% |
| Same-Backbone Lateral | **CLIP-Only Lateral Top-2 (ZC-Mag + FiLM-HP)** | 1 backbone (+2.46%) | `logit` | **81.51 ± 2.91%** | **75.55 ± 2.72%** | 65.98 ± 3.02% | 71.29 ± 3.38% | 85.71 ± 3.08% | 91.50 ± 2.31% | 64.50 ± 3.98% |
| Same-Backbone Lateral | **DINO-Only Lateral Top-3 (MB4+SRM+FiLM)** | 1 backbone (+3.80%) | `geom` | **79.32 ± 3.09%** | **70.66 ± 3.25%** | 55.54 ± 4.40% | 70.82 ± 1.89% | 89.12 ± 2.91% | 82.59 ± 8.88% | 53.07 ± 3.83% |
| Individual (Lateral) | **DINOv3 MB4 (4 ramos)** | 1 backbone (+1.89%) | `arith` | **76.51 ± 2.64%** | **68.26 ± 3.12%** | 54.27 ± 5.25% | 69.76 ± 2.44% | 84.42 ± 4.00% | 79.72 ± 7.88% | 49.39 ± 4.31% |
