# Ensembles com Fusão Lateral no DF-40 Protocolo 2 (650.549 fakes, 24 geradores, 5 seeds)

| Categoria | Comitê / Modelo | Custo | Regra | **Revoc. Micro (650k)** | **Macro 24 Téc.** | Difusão | Síntese GAN | Troca Facial | Edição/T2I | Avatares |
| :--- | :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lateral + SRM Especialista | **Top-3 Híbrido (CLIP ZC-Mag + DINO MB4 + DINO SRM-only)** | 3 backbones | `geom` | **89.97 ± 0.41%** | **80.80 ± 0.40%** | 69.13 ± 1.83% | 76.52 ± 1.31% | 96.93 ± 0.86% | 93.72 ± 4.14% | 68.34 ± 2.62% |
| Ensemble Base | **BASE Top-2 (CLIP RGB† + DINO RGB†)** | 2 backbones (173.4M) | `geom` | **89.55 ± 1.97%** | **80.67 ± 2.21%** | 69.91 ± 4.69% | 77.18 ± 1.85% | 95.33 ± 0.95% | 93.03 ± 2.62% | 67.47 ± 3.58% |
| Cross-Backbone Lateral | **Top-2 Hard-Opt (CLIP Mag + DINO FiLM-Phase)** | 2 backbones (+1.19%) | `arith` | **89.54 ± 1.63%** | **81.40 ± 1.98%** | 68.24 ± 3.33% | 79.90 ± 1.50% | 95.50 ± 1.36% | 95.24 ± 2.62% | 69.05 ± 4.69% |
| Cross-Backbone Lateral | **Top-2 FiLM (CLIP FiLM-HP + DINO FiLM-HP)** | 2 backbones (+1.24%) | `arith` | **88.91 ± 1.57%** | **80.92 ± 1.33%** | 67.29 ± 2.35% | 79.15 ± 1.98% | 94.59 ± 1.60% | 95.84 ± 0.95% | 69.83 ± 2.65% |
| Lateral + SRM Especialista | **Top-5 Híbrido (CLIP Mag+FiLM + DINO MB4+SRM + DINO SRM-only)** | 3 backbones | `arith` | **88.90 ± 0.95%** | **81.00 ± 1.02%** | 68.12 ± 2.31% | 78.51 ± 1.25% | 94.80 ± 0.89% | 96.19 ± 1.59% | 68.70 ± 3.42% |
| Cross-Backbone Lateral | **Top-2 Single-Branch (CLIP Mag + DINO SRM)** | 2 backbones (+0.94%) | `arith` | **88.64 ± 1.69%** | **80.27 ± 2.47%** | 66.77 ± 3.94% | 79.43 ± 1.32% | 94.84 ± 1.42% | 94.12 ± 4.03% | 65.86 ± 5.26% |
| Cross-Backbone Lateral | **Top-8 Lateral (4 CLIP Lat + 4 DINO Lat)** | 2 backbones (+4.91%) | `arith` | **88.38 ± 1.58%** | **80.19 ± 1.93%** | 66.28 ± 3.29% | 78.60 ± 1.60% | 94.53 ± 1.50% | 95.72 ± 1.83% | 66.68 ± 3.80% |
| Cross-Backbone Lateral | **Top-6 Lateral (3 CLIP Lat + 3 DINO Lat)** | 2 backbones (+3.72%) | `arith` | **88.14 ± 1.12%** | **79.87 ± 1.25%** | 66.15 ± 2.25% | 78.41 ± 1.24% | 94.31 ± 1.31% | 95.17 ± 1.97% | 65.64 ± 2.76% |
| Cross-Backbone Lateral | **Top-4 Lateral (CLIP Mag+FiLM + DINO MB4+SRM)** | 2 backbones (+2.53%) | `arith` | **87.72 ± 1.44%** | **79.50 ± 1.80%** | 66.07 ± 3.04% | 78.45 ± 1.16% | 93.75 ± 1.72% | 94.43 ± 2.00% | 64.22 ± 4.68% |
| Cross-Backbone Lateral | **Top-2 Campeões (CLIP ZC-Mag + DINO MB4)** | 2 backbones (+1.54%) | `arith` | **87.70 ± 1.74%** | **79.72 ± 1.78%** | 67.10 ± 2.82% | 78.39 ± 1.13% | 93.58 ± 1.83% | 94.15 ± 2.37% | 64.34 ± 5.99% |
| Same-Backbone Lateral | **CLIP-Only Lateral Top-3 (Mag+FiLM+SRM)** | 1 backbone (+3.64%) | `arith` | **82.93 ± 2.22%** | **76.81 ± 2.20%** | 67.85 ± 2.21% | 72.16 ± 2.51% | 87.38 ± 2.29% | 91.78 ± 2.81% | 65.72 ± 3.54% |
| Same-Backbone Lateral | **CLIP-Only Lateral Top-4 (4 ramos)** | 1 backbone (+4.82%) | `geom` | **82.62 ± 2.64%** | **76.41 ± 2.49%** | 67.49 ± 2.76% | 71.44 ± 2.52% | 87.15 ± 2.69% | 91.84 ± 2.78% | 64.85 ± 3.56% |
| Individual (Lateral) | **CLIP Zero-Conv + FFT Mag** | 1 backbone (+1.18%) | `arith` | **81.65 ± 2.79%** | **75.38 ± 2.48%** | 65.47 ± 2.29% | 71.21 ± 3.51% | 86.52 ± 2.70% | 90.80 ± 3.74% | 63.82 ± 6.04% |
| Same-Backbone Lateral | **CLIP-Only Lateral Top-2 (ZC-Mag + FiLM-HP)** | 1 backbone (+2.46%) | `logit` | **81.62 ± 2.72%** | **75.66 ± 2.50%** | 66.14 ± 2.76% | 71.37 ± 3.25% | 85.83 ± 2.82% | 91.55 ± 2.28% | 64.62 ± 3.57% |
| Individual (Base) | **DINOv3 ConvNeXt-B RGB† (base)** | 1 backbone (87.6M) | `arith` | **81.44 ± 3.55%** | **72.72 ± 2.83%** | 58.06 ± 5.80% | 70.19 ± 1.50% | 89.89 ± 3.90% | 89.25 ± 6.52% | 55.65 ± 6.50% |
| Same-Backbone Lateral | **DINO-Only Lateral Top-3 (MB4+SRM+FiLM)** | 1 backbone (+3.80%) | `geom` | **79.86 ± 2.75%** | **71.20 ± 2.93%** | 56.11 ± 4.31% | 71.18 ± 1.88% | 89.65 ± 2.87% | 83.24 ± 8.13% | 53.89 ± 3.86% |
| Individual (Base) | **CLIP ViT-B/16 RGB† (base)** | 1 backbone (85.8M) | `arith` | **79.15 ± 3.38%** | **73.18 ± 3.12%** | 65.16 ± 3.50% | 70.39 ± 3.81% | 80.92 ± 2.98% | 86.66 ± 1.56% | 63.31 ± 4.70% |
| Individual (Lateral) | **DINOv3 MB4 (4 ramos)** | 1 backbone (+1.89%) | `arith` | **76.61 ± 2.33%** | **68.38 ± 2.70%** | 54.34 ± 5.00% | 69.85 ± 2.34% | 84.53 ± 3.76% | 79.96 ± 7.35% | 49.53 ± 4.24% |
