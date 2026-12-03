# Resultados Consolidados — Data Augmentation Robusto no Domínio de Fourier (5 Sementes)

Consolidação dos **40 treinamentos** (`8` configurações × `5` sementes: `42, 123, 2024, 7, 2025`) sob o protocolo **`finetune_robust` com Data Augmentation estocástica aplicada antes da FFT 2D** (`RandomizedRobustAugment`: crop, flip, rotação ±30°, contraste, brilho, nitidez, blur gaussiano, JPEG Q25–90 e ruído gaussiano; [`scripts/train_robust_fourier.py`](../scripts/train_robust_fourier.py)).

Dados em CSV: [`tabela_consolidada_fourier_robust_5seeds.csv`](./tabela_consolidada_fourier_robust_5seeds.csv) · LaTeX: [`results/tables/fourier_robust_5seeds.tex`](../results/tables/fourier_robust_5seeds.tex).

> *Nota de protocolo*: Todas as métricas reportam **ROC-AUC (%) média ± desvio padrão** nas 5 sementes (`Test Limpo`: `181.947` imgs; `Test-Hard`: `5.000` imgs degradadas; `DF-40`: `11.146` imgs; `Celeb-DF v2`: vídeo; `FF++ c23`: vídeo).

## 1. Comparativo Multi-Arquitetura (`RGB + FFT Magnitude`, 4 canais)

| Arquitetura | Modo / Representação | `n` | Test Limpo | Test-Hard | Gap ($\Delta$) | DF-40 | Celeb-DF V. | FF++ V. | **Média 5** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CLIP ViT-B/16** | `concat` (RGB + FFT Mag (4ch)) | 5 | 86.73 ± 0.73 | 81.42 ± 0.70 | 5.31 ± 0.84 | 77.94 ± 1.91 | 58.05 ± 3.14 | 69.22 ± 0.83 | **74.67 ± 0.74** |
| **DINOv3 ConvNeXt-Base** | `concat` (RGB + FFT Mag (4ch)) | 5 | 87.36 ± 1.23 | 76.99 ± 1.39 | 10.37 ± 0.88 | 70.72 ± 2.71 | 70.29 ± 3.44 | 64.23 ± 2.27 | **73.92 ± 1.55** |
| **ResNet-18** | `concat` (RGB + FFT Mag (4ch)) | 5 | 83.00 ± 0.60 | 74.81 ± 0.62 | 8.19 ± 0.57 | 68.72 ± 1.61 | 60.42 ± 1.25 | 64.78 ± 1.08 | **70.35 ± 0.59** |
| **Xception** | `concat` (RGB + FFT Mag (4ch)) | 5 | 73.97 ± 0.87 | 67.87 ± 0.68 | 6.10 ± 0.31 | 68.66 ± 1.32 | 56.67 ± 1.76 | 61.18 ± 0.38 | **65.67 ± 0.50** |

## 2. Ablação Multidomínio de Fourier e SRM com Data Augmentation no `DINOv3`

| Arquitetura | Modo / Representação | `n` | Test Limpo | Test-Hard | Gap ($\Delta$) | DF-40 | Celeb-DF V. | FF++ V. | **Média 5** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DINOv3 ConvNeXt-Base** | `srm_fourier` (RGB + SRM + FFT Mag (7ch)) | 5 | 84.72 ± 0.63 | 74.24 ± 1.37 | 10.48 ± 1.04 | 68.19 ± 2.79 | 71.09 ± 2.75 | 63.46 ± 2.64 | **72.34 ± 1.53** |
| **DINOv3 ConvNeXt-Base** | `srm_fourier_all` (RGB + SRM + Fourier All (9ch)) | 5 | 77.27 ± 0.88 | 68.59 ± 0.54 | 8.69 ± 0.62 | 58.56 ± 3.05 | 65.94 ± 5.65 | 67.56 ± 1.02 | **67.58 ± 1.59** |
| **DINOv3 ConvNeXt-Base** | `srm_only_fourier_all` (SRM + Fourier All (6ch, s/ RGB)) | 5 | 68.49 ± 0.47 | 58.37 ± 0.51 | 10.11 ± 0.40 | 54.45 ± 4.21 | 66.04 ± 2.35 | 64.63 ± 1.11 | **62.40 ± 1.26** |
| **DINOv3 ConvNeXt-Base** | `magnitude` (FFT Mag (1ch)) | 5 | 61.17 ± 10.09 | 53.22 ± 4.06 | 7.95 ± 6.06 | 52.86 ± 4.02 | 52.91 ± 4.78 | 54.07 ± 2.87 | **54.85 ± 4.10** |
