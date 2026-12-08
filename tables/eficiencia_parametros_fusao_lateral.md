# Eficiência de Parâmetros — Fusão Lateral vs. Backbones Congelados

> Medição exata dos **parâmetros realmente adicionados** (`AuxSideEncoder` + blocos `Zero-Conv` / `FiLM`) em relação ao backbone congelado (separados da cabeça linear original de 1k–4k parâmetros).

| Backbone Base (Congelado) | Mecanismo Lateral | Base (M) | **+Params Novos** | **% sobre Base** | Total (M) | Peso Salvo (`best.pth`) | Melhor Config & Ganho (Média 5 Benchmarks) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| DINOv3 ConvNeXt-Base RGB† | Single-branch Zero-Conv (1 ramo) | 87.57M | **+0.617M** (616,864) | **+0.70%** | 88.18M | 2.4 MB | `lateral_zero_conv_fft_highpass` (1s): **78.51%** (**+2.43 pp**) |
| DINOv3 ConvNeXt-Base RGB† | Single-branch FiLM (1 ramo) | 87.57M | **+1.054M** (1,054,464) | **+1.20%** | 88.62M | 4.0 MB | `lateral_film_fft_highpass` (1s): **78.14%** (**+2.06 pp**) |
| DINOv3 ConvNeXt-Base RGB† | Multi-Branch Zero-Conv MB2 (2 ramos) | 87.57M | **+0.830M** (829,872) | **+0.95%** | 88.40M | 3.2 MB | `lateral_dino_mb2_hp_srm` (1s): **77.92%** (**+1.84 pp**) |
| DINOv3 ConvNeXt-Base RGB† | Multi-Branch Zero-Conv MB3 (3 ramos) | 87.57M | **+1.244M** (1,244,424) | **+1.42%** | 88.81M | 4.8 MB | `lateral_dino_mb3_mag_hp_srm` (1s): **76.53%** (**+0.45 pp**) |
| DINOv3 ConvNeXt-Base RGB† | Multi-Branch Zero-Conv MB4 (4 ramos) | 87.57M | **+1.659M** (1,658,976) | **+1.89%** | 89.23M | 6.4 MB | `lateral_dino_mb4_mag_hp_phase_srm` (1s): **77.31%** (**+1.23 pp**) |
| CLIP ViT-B/16 RGB† | Single-branch Zero-Conv (1 ramo) | 85.80M | **+1.010M** (1,010,208) | **+1.18%** | 86.81M | 3.9 MB | `lateral_clip_zero_conv_fft_mag` (5s): **80.87%** (**+1.43 pp**) |
| CLIP ViT-B/16 RGB† | Single-branch FiLM (1 ramo) | 85.80M | **+1.098M** (1,097,728) | **+1.28%** | 86.90M | 4.2 MB | `lateral_clip_film_fft_highpass` (4s): **80.55%** (**+1.06 pp**) |
| CLIP ViT-B/16 RGB† | Multi-Branch Zero-Conv MB2 (2 ramos) | 85.80M | **+1.422M** (1,422,000) | **+1.66%** | 87.22M | — | *Na fila SLURM (5 seeds)* |
| CLIP ViT-B/16 RGB† | Multi-Branch Zero-Conv MB3 (3 ramos) | 85.80M | **+2.133M** (2,132,616) | **+2.49%** | 87.93M | — | *Na fila SLURM (5 seeds)* |
| CLIP ViT-B/16 RGB† | Multi-Branch Zero-Conv MB4 (4 ramos) | 85.80M | **+2.843M** (2,843,232) | **+3.31%** | 88.64M | — | *Na fila SLURM (5 seeds)* |
| DINOv3 Freq/SRM-only† (Inverso) | Direção Inversa Zero-Conv RGB (1 ramo) | 87.57M | **+0.618M** (617,888) | **+0.71%** | 88.18M | 2.4 MB | `lateral_dino_fft_mag_zero_conv_rgb` (1s): **65.46%** (**+8.14 pp**) |
| ResNet-18 SRM-only† (Inverso) | Direção Inversa Zero-Conv RGB (1 ramo) | 11.18M | **+0.443M** (442,848) | **+3.96%** | 11.62M | 1.7 MB | `lateral_resnet_srm_only_zero_conv_rgb` (1s): **71.73%** (**-0.10 pp**) |
| Referência: Ensemble Top-2 (DINOv3 + CLIP) | 2 Backbones completos em paralelo | 87.57M | **+85.800M** (85,798,658) | **+97.98%** | 173.37M | 660.0 MB | Dobra custo de inferência (~2× FLOPs / 2× memória) |

### Destaques Científicos
- **DINOv3 Zero-Conv (+0,70% de parâmetros / +617k sobre 87,57M):** entrega **+2,43 pp na média dos 5 benchmarks** (`78,51%` em `seed 42`, com **+4,87 pp** no DF-40 e **+2,97 pp** no FF++).
- **Zero-Conv vs. FiLM no DINOv3:** o Zero-Conv adiciona **41% menos parâmetros extras** (`+0,70%` vs. `+1,20%`) e obtém maior média geral (`78,51%` vs. `78,14%`), enquanto o FiLM tem leve vantagem sob degradação pesada (`Test-Hard`: `84,82%` vs. `84,36%`).
- **CLIP Zero-Conv + FFT Magnitude em 5 sementes completas (+1,18% de parâmetros / +1,01M sobre 85,80M):** sobe a média dos 5 benchmarks de `79,45 ± 0,44%` (baseline CLIP RGB† 5 seeds) para **`80,87 ± 1,39%` (+1,43 pp pareado)**, com ganhos fortes em **Celeb-DF (+3,79 pp)** e **FF++ (+2,67 pp)**.
- **CLIP FiLM + FFT High-Pass (4/5 sementes concluídas, +1,28% de parâmetros / +1,10M):** atinge **`80,55 ± 0,33%` (+1,06 pp pareado)** com variância muito baixa entre sementes.
- **Fusão Lateral vs. Ensemble Top-2:** enquanto um Ensemble de 2 backbones exige **+97,98% de parâmetros** (~173M) e **2× FLOPs**, a Fusão Lateral atua em **~0,7% a 1,9% de overhead** (~0,6M–1,7M) com checkpoints portáteis de apenas **2,4–6,4 MB**.
