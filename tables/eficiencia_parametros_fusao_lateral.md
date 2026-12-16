# Eficiência de Parâmetros — Fusão Lateral vs. Backbones Congelados

> Medição exata dos **parâmetros realmente adicionados** (`AuxSideEncoder` + blocos `Zero-Conv` / `FiLM`) em relação ao backbone congelado (separados da cabeça linear original de 1k–4k parâmetros).

| Backbone Base (Congelado) | Mecanismo Lateral | Base (M) | **+Params Novos** | **% sobre Base** | Total (M) | Peso Salvo (`best.pth`) | Melhor Config & Ganho (Média 5 Benchmarks) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| DINOv3 ConvNeXt-Base RGB† | Single-branch Zero-Conv (1 ramo) | 87.57M | **+0.617M** (616,864) | **+0.70%** | 88.18M | 2.4 MB | `lateral_zero_conv_srm_only` (5s): **77.37%** (**+0.64 pp**) |
| DINOv3 ConvNeXt-Base RGB† | Single-branch FiLM (1 ramo) | 87.57M | **+1.054M** (1,054,464) | **+1.20%** | 88.62M | 4.0 MB | `lateral_film_fft_highpass` (5s): **77.18%** (**+0.45 pp**) |
| DINOv3 ConvNeXt-Base RGB† | Multi-Branch Zero-Conv MB2 (2 ramos) | 87.57M | **+0.830M** (829,872) | **+0.95%** | 88.40M | 3.2 MB | `lateral_dino_mb2_hp_srm` (5s): **76.16%** (**-0.57 pp**) |
| DINOv3 ConvNeXt-Base RGB† | Multi-Branch Zero-Conv MB3 (3 ramos) | 87.57M | **+1.244M** (1,244,424) | **+1.42%** | 88.81M | 4.8 MB | `lateral_dino_mb3_mag_hp_srm` (5s): **76.76%** (**+0.03 pp**) |
| DINOv3 ConvNeXt-Base RGB† | Multi-Branch Zero-Conv MB4 (4 ramos) | 87.57M | **+1.659M** (1,658,976) | **+1.89%** | 89.23M | 6.4 MB | `lateral_dino_mb4_mag_hp_phase_srm` (5s): **78.13%** (**+1.40 pp**) |
| CLIP ViT-B/16 RGB† | Single-branch Zero-Conv (1 ramo) | 85.80M | **+1.010M** (1,010,208) | **+1.18%** | 86.81M | 3.9 MB | `lateral_clip_zero_conv_fft_mag` (5s): **80.87%** (**+1.43 pp**) |
| CLIP ViT-B/16 RGB† | Single-branch FiLM (1 ramo) | 85.80M | **+1.098M** (1,097,728) | **+1.28%** | 86.90M | 4.2 MB | `lateral_clip_film_fft_highpass` (5s): **80.34%** (**+0.90 pp**) |
| CLIP ViT-B/16 RGB† | Multi-Branch Zero-Conv MB2 (2 ramos) | 85.80M | **+1.422M** (1,422,000) | **+1.66%** | 87.22M | 5.5 MB | `lateral_clip_mb2_mag_srm` (5s): **78.48%** (**-0.96 pp**) |
| CLIP ViT-B/16 RGB† | Multi-Branch Zero-Conv MB3 (3 ramos) | 85.80M | **+2.133M** (2,132,616) | **+2.49%** | 87.93M | 8.2 MB | `lateral_clip_mb3_mag_hp_srm` (5s): **64.60%** (**-14.84 pp**) |
| CLIP ViT-B/16 RGB† | Multi-Branch Zero-Conv MB4 (4 ramos) | 85.80M | **+2.843M** (2,843,232) | **+3.31%** | 88.64M | 10.9 MB | `lateral_clip_mb4_mag_hp_phase_srm` (5s): **63.64%** (**-15.80 pp**) |
| DINOv3 Freq/SRM-only† (Inverso) | Direção Inversa Zero-Conv RGB (1 ramo) | 87.57M | **+0.618M** (617,888) | **+0.71%** | 88.18M | 2.4 MB | `lateral_dino_fft_mag_zero_conv_rgb` (5s): **65.88%** (**+8.42 pp**) |
| ResNet-18 SRM-only† (Inverso) | Direção Inversa Zero-Conv RGB (1 ramo) | 11.18M | **+0.443M** (442,848) | **+3.96%** | 11.62M | 1.7 MB | `lateral_resnet_srm_only_zero_conv_rgb` (5s): **71.15%** (**-0.26 pp**) |
| Referência: Ensemble Top-2 (DINOv3 + CLIP) | 2 Backbones completos em paralelo | 87.57M | **+85.800M** (85,798,658) | **+97.98%** | 173.37M | 660.0 MB | Dobra custo de inferência (~2× FLOPs / 2× memória) |

### Destaques Científicos (Campanha Completa 140/140 — 28 configs × 5 seeds)
- **Campeão absoluto — CLIP Zero-Conv + FFT Magnitude (5/5 seeds, +1,18% params / +1,01M):** Média 5 AUC de **`80,87 ± 1,39%`** (**+1,43 pp** pareado sobre CLIP RGB† `79,45 ± 0,44%`, 5/5 vitórias), seguido por **CLIP FiLM + FFT High-Pass** (**`80,34 ± 0,55%`**, +0,90 pp, 5/5 vitórias, `p = 0,035`) e **CLIP Zero-Conv + SRM** (**`80,22 ± 0,64%`**, +0,77 pp, 5/5 vitórias, `p = 0,037`).
- **DINOv3 ConvNeXt-Base (5/5 seeds em 100% das 13 configs, 0 colapsos):** todas as 10/10 configs single-branch superaram o baseline (`76,73 ± 1,00%`), lideradas por **Zero-Conv + SRM** (**`77,37 ± 0,96%`**, +0,64 pp com apenas **+0,71% params**); já o **Multi-Branch MB4 (4 ramos desacoplados, +1,89% params)** alcançou **`78,13 ± 2,14%` (+1,40 pp)** — melhor média geral no DINOv3.
- **Contraste arquitetural ConvNeXt vs. ViT no Multi-Branch:** enquanto o ConvNeXt (DINOv3) absorveu 4 ramos estáveis com ganho máximo (`78,13%`), empilhar 3–4 ramos no CLIP ViT-B/16 desestabilizou as camadas Transformer (`64,60%` / `63,64%`), confirmando que ViTs congelados favorecem **1 ramo lateral focado**.
- **Assimetria de direção confirmada em 5 seeds (Tier 4, 25/25):** injetar RGB em backbones Freq-only (`+0,71% params`) recupera **+8,42 pp** (`fft_mag+rgb`: `65,88%`) e **+7,42 pp** (`fft_hp+rgb`: `65,89%`), mas permanece >12 pp abaixo de manter o backbone RGB congelado; em backbones `srm_only` o efeito médio é neutro (`-0,26 pp` na ResNet-18, `+0,18 pp` no DINOv3).
- **Fusão Lateral vs. Ensemble Top-2:** enquanto um Ensemble de 2 backbones exige **+97,98% de parâmetros** (~173M) e **2× FLOPs**, a Fusão Lateral atua em **+0,70% a +1,89% de overhead** (~0,6M–1,7M) com checkpoints portáteis de apenas **2,4–6,4 MB**.
