# Catálogo Completo de Experimentos e Resultados — TCC & Pesquisa em Detecção de Deepfakes

> **Última consolidação:** 2026-12-17 | **Branch:** `feat/moe-multidomain-scratch` *(unificada)*  
> **Escopo:** Inventário unificado de **LITERALMENTE TODOS os 635 modelos treinados/concluídos** (incluindo **140/140 da Fusão Lateral**, **18 Ensembles da Fusão Lateral em 5 seeds × 5 benchmarks**, **30/30 SRM-Only nas 6 famílias**, **43 Fourier Robusto em `bfloat16`**, 100 avaliações MFFI→FF++, 319+ avaliações DF-40 P2 com NaNs corrigidos e 4 grupos de Ensembles base) com **ROC-AUC, Revocação calibrada (Recall), Test-Hard integral (181.947 imagens) e eficiência de parâmetros** (veja também [AUDITORIA_E_REVOCACAO_COMPLETA.md](AUDITORIA_E_REVOCACAO_COMPLETA.md) e [DECISOES_ARQUITETURA_E_ROADMAP_PESQUISA.md](DECISOES_ARQUITETURA_E_ROADMAP_PESQUISA.md)).

---

## 1. Mapa Geral das Campanhas

| # | Campanha / Frente de Pesquisa | Escala (Runs) | Benchmarks Avaliados | Arquivos Principais no Git |
| :-: | :--- | :---: | :--- | :--- |
| **1** | **Benchmark Principal MFFI (6 famílias × representações × regimes)** | **316 runs** (65 configs, até 5–6 seeds) | MFFI Val/Test (182k), Test-Hard (182k), Celeb-DF v2, DF-40 P1 (calibrado) & P2 (650k) | `tables/benchmark_mffi_316_modelos_por_semente.csv`, `tables/tabela_consolidada_mffi_65_configs_auc_e_revocacao.*` |
| **2** | **Avaliação Exaustiva no DF-40 Protocolo 2 (24 geradores, 650k fakes)** | **319 arquivos** *(15/17 NaNs FP16 recuperados em `bfloat16` + 13 novos Fourier Robusto)* | DF-40 P2 (revocação por técnica e por paradigma) | `tables/df40_all_fakes_seeds_summary_by_paradigm.csv`, `tables/df40_all_fakes_seeds_summary_by_technique.csv`, `tables/df40_all_fakes_models/` |
| **3** | **Ensembles Sistemáticos (4 grupos base + 18 Ensembles com Fusão Lateral em 5 seeds)** | **Top-2 a Top-8** em 5 seeds × 5 benchmarks *(novo recorde geral: **82,17%**!)* | MFFI Clean/Hard 182k, Celeb-DF Vídeo, DF-40 P1, FF++ Vídeo (**AUC + Revocação + `p`-valor pareado**) | `tables/tabela_consolidada_ensembles_fusao_lateral_5seeds.*`, `tables/benchmark_ensembles_fusao_lateral_por_semente.csv`, `tables/benchmark_4groups_top2_top4_com_revocacao.md` |
| **4** | **Benchmark Bidirecional FaceForensics++ c23 (5 seeds, Test-Hard INTEGRAL 181.947)** | **100 avaliações** MFFI→FF++ (`bfloat16` + revocação) + **90 runs** FF++→Cross (100% integral) | FF++ c23 (4 manipulações), Celeb-DF v2, DF-40 P1, MFFI Clean/Hard 182k | `tables/tabela_consolidada_mffi_on_ffpp_5seeds.*`, `tables/benchmark_mffi_models_on_ffpp_test.*`, `tables/benchmark_ffpp_models_cross_dataset.csv`, `tables/tabela_consolidada_ffpp_cross_dataset_5seeds.*` |
| **5** | **Fourier + SRM Robusto & SRM-Only Completo (5 seeds, `bfloat16`, Test-Hard INTEGRAL 181.947)** | **43 runs Fourier** (`dino/magnitude` recuperado em `bfloat16`) + **30/30 `srm_only`** (6 famílias × 5 seeds ✅) | MFFI Clean (182k), Test-Hard (182k), DF-40 P1, Celeb-DF Vídeo, FF++ Vídeo (**AUC + Revocação**) | `tables/tabela_consolidada_fourier_robust_5seeds.*`, `tables/tabela_consolidada_srm_only_6familias_5seeds.*`, `tables/benchmark_srm_only_6familias_30runs.csv` |
| **6** | **Fusão Lateral sobre Backbones Congelados (Zero-Conv, FiLM, Multi-Branch — 5 Seeds Completo)** | **140/140 runs — 100% CONCLUÍDO ✅** *(28 configs × 5 seeds: T1 35/35, T2 50/50, T3 30/30, T4 25/25)* | MFFI Clean/Hard (integral 182k), DF-40 P1, Celeb-DF Vídeo, FF++ Vídeo (**AUC + Revocação + % Parâmetros + Diagnósticos**) | `tables/benchmark_fusao_lateral_por_semente.csv`, `tables/tabela_consolidada_fusao_lateral_5seeds.*`, `tables/eficiencia_parametros_fusao_lateral.*`, `tables/diagnostico_fusao_lateral.csv` |
| **7** | **MoE Multidomínio do Zero (`scratch_robust`, K=3..6)** | **10 runs reais** (DINO/MobileNet) + **1 piloto** `moe_frequency` | MFFI Clean/Hard, DF-40 P1, Celeb-DF Vídeo, FF++ Vídeo (**AUC + Revocação** + routing weights) | `tables/resultados_fusao_lateral_e_moe_com_revocacao.md`, `tables/diagnostico_moe_routing_weights.csv` |
| **8** | **Treino no DF-40 → Cross-Dataset (`df40_trained`)** | **2 runs** (`dino_srm`, `resnet_srm`, seed 42) | DF-40 Test, Celeb-DF v2, MFFI Clean/Hard | `tables/benchmark_df40_trained_cross_dataset.csv`, `results/experiment_artifacts/df40_trained/` |
| **9** | **Extensões Experimentais (Graphs, Reconstruction, SBI, VLMs)** | **25 runs** (GAT, SupCon, CAE, Recon-Only, SBI, SmolVLM, Qwen2.5-VL-3B) | MFFI Val/Test, Celeb-DF v2, DF-40 P1 (**AUC + Revocação**) | `tables/benchmark_extensoes_experimentais.*`, `results/experiment_artifacts/experimental/` |

---

## 2. Principais Resultados por Campanha (AUC e Revocação)

### 2.1 Benchmark Principal MFFI (316 runs — 65 configurações)
*Fontes:* `tables/benchmark_mffi_316_modelos_por_semente.csv` e `tables/tabela_consolidada_mffi_65_configs_auc_e_revocacao.md`

| Destaque (Família / Modo / Regime) | N | Test Limpo AUC / Revoc. | Test-Hard 182k AUC / Revoc. | Celeb-DF Víd. AUC / Revoc. | DF-40 P1 AUC / Revoc. Cal. |
| :--- | :-: | :---: | :---: | :---: | :---: |
| **DINOv3 RGB+SRM (`finetune_robust`)** | 5 | 92,28% / 73,74% | **85,15%** / 63,37% | 75,54% / **96,24%** | 80,80% / 77,41% |
| **CLIP RGB (`finetune_robust`)** | 6 | 90,74% / 73,70% | 84,55% / 62,93% | 66,97% / 73,48% | **81,43%** / 79,27% |
| **DINOv3 RGB (`finetune_robust`)** | 6 | 92,65% / 77,33% | 84,50% / 62,09% | 65,57% / 79,17% | 77,46% / 78,24% |
| **CLIP RGB+SRM (`finetune_robust`)** | 5 | 89,58% / 70,11% | 83,48% / 60,21% | 65,29% / 71,76% | 80,98% / 74,35% |
| **DINOv3 RGB (`finetune` limpo)** | 6 | **93,39%** / 80,82% | 73,70% / 59,03% | 72,40% / 88,97% | 72,08% / 72,22% |

---

### 2.2 Ensembles Sistemáticos (4 Grupos — AUC e Revocação Calibrada)
*Fonte:* `tables/benchmark_4groups_top2_top4_com_revocacao.md`

| Categoria | Comitê | Fusão | Test AUC / Revoc. | Test-Hard AUC / Revoc. | Celeb-DF Víd. AUC / Revoc. | DF-40 P1 AUC / Revoc. | DF-40 P2 Revoc. (650k) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Espacial Robusto** | Top-2 (DINOv3 RGB + CLIP RGB) | Média geom. | 94,7% / **79,5%** | **89,0%** / **70,8%** | 67,3% / 94,1% | 81,2% / **81,0%** | **88,2%** |
| **Híbrido Multidomínio** | Top-3 (DINO SRM + DINO FFT + CLIP SRM) | Média geom. | **95,1%** / 78,8% | 82,8% / 64,0% | 73,8% / 97,4% | **81,8%** / 77,4% | 84,5% |
| **Não-RGB (SRM + Freq.)** | Top-3 (ResNet SRM-only + DINO SRM-only + DINO Mag) | Stacking | 84,8% / 70,6% | 70,6% / 63,9% | **78,4%** / **99,7%** | 64,0% / 76,9% | 82,2% |

---

### 2.3 Zero-Shot MFFI → FaceForensics++ c23 (100 runs — Corrigido `bfloat16` + Revocação)
*Fonte:* `tables/tabela_consolidada_mffi_on_ffpp_5seeds.md`

| Família / Modo / Regime | N | Vídeo AUC | Frame AUC | Revoc. Vídeo | Revoc. Frame | Especificidade | AUC Deepfakes |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CLIP `srm` (`finetune_robust`)** | 5 | **75,68 ± 1,45%** | **72,20 ± 1,39%** | 81,61 ± 7,47% | 78,64 ± 5,77% | 50,40 ± 6,96% | 84,60 ± 1,61% |
| **CLIP `concat` (`finetune`)** | 5 | 74,37 ± 2,26% | 70,77 ± 1,50% | 49,14 ± 19,99% | 70,55 ± 7,05% | 58,20 ± 9,22% | 81,26 ± 1,88% |
| **CLIP `none` (`finetune_robust`)** *(corrigido de 58,07%)* | 5 | **73,96 ± 1,34%** | 70,75 ± 0,82% | 81,36 ± 6,32% | 81,24 ± 4,07% | 43,34 ± 4,89% | **84,65 ± 0,59%** |
| **DINOv3 `concat` (`finetune`)** | 5 | 71,23 ± 2,09% | 63,02 ± 3,15% | 96,50 ± 5,85% | 91,33 ± 2,37% | 20,79 ± 5,55% | 63,11 ± 3,51% |
| **ViT `none` (`finetune_robust`)** | 5 | 70,13 ± 1,57% | 66,82 ± 1,37% | 89,57 ± 3,53% | 78,60 ± 5,01% | 43,12 ± 8,78% | 76,89 ± 2,10% |
| **DINOv3 `srm` (`finetune_robust`)** | 5 | 68,85 ± 3,69% | 66,77 ± 3,23% | 90,46 ± 3,78% | 83,49 ± 5,42% | 39,52 ± 7,06% | 75,51 ± 5,44% |
| **Xception `srm` (`finetune_robust`)** *(recuperado)* | 5 | 62,75 ± 0,54% | 59,70 ± 0,32% | 99,79 ± 0,23% | 97,65 ± 0,67% | 5,76 ± 1,26% | 65,62 ± 0,68% |
| **Xception `none` (`finetune_robust`)** *(corrigido de 50,02%)* | 5 | 62,15 ± 0,69% | 59,04 ± 0,48% | 99,14 ± 0,32% | 96,22 ± 0,88% | 8,11 ± 1,22% | 65,37 ± 0,91% |

---

### 2.4 Fourier + SRM Robusto (5 seeds — Test-Hard INTEGRAL 181.947 + Revocação)
*Fontes:* `tables/tabela_consolidada_fourier_robust_5seeds.md`, `tables/benchmark_fourier_robust_por_semente.csv`, `results/tables/fourier_robust_5seeds.tex`

| Modelo / Representação | N | Clean AUC / Revoc. | Hard 182k AUC / Revoc. | DF-40 AUC / Revoc. | Celeb-DF V. AUC / Revoc. | FF++ V. AUC / Revoc. | Média 5 AUC / Revoc. |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CLIP `concat` (RGB + FFT Mag, 4ch)** | 5 | 86,73 / 70,06 | **80,82** / 61,37 | **77,94** / 74,08 | 58,00 / 87,53 | **69,25** / 96,43 | **74,55** / 77,89 |
| **DINOv3 `concat` (RGB + FFT Mag, 4ch)** | 5 | **87,36** / 71,76 | 78,31 / 61,08 | 70,72 / 79,61 | 70,28 / 99,47 | 64,24 / 95,89 | 74,18 / 81,56 |
| **DINOv3 `srm_fourier` (7ch)** | 5 | 84,72 / 69,38 | 75,36 / 55,82 | 68,19 / 78,95 | **70,88** / 99,82 | 63,65 / 99,32 | 72,56 / 80,66 |
| **ResNet-18 `concat` (4ch)** | 5 | 83,00 / 63,92 | 75,98 / 58,90 | 68,72 / 65,88 | 60,20 / 92,24 | 64,67 / 94,46 | 70,51 / 75,08 |
| **DINOv3 `srm_fourier_all` (9ch)** | 5 | 77,27 / 70,54 | 70,38 / 67,41 | 58,56 / 80,28 | 66,07 / 99,18 | 67,58 / 95,36 | 67,97 / 82,55 |
| **Xception `concat` (4ch)** | 5 | 73,97 / 77,77 | 68,42 / 75,39 | 68,66 / 85,72 | 56,99 / 98,59 | 61,25 / 99,61 | 65,86 / 87,41 |
| **DINOv3 `srm_only_fourier_all` (6ch s/ RGB)** | 5 | 68,49 / 82,83 | 59,11 / 81,18 | 54,45 / 91,71 | 66,10 / 100,00 | 64,54 / 96,32 | 62,54 / 90,41 |
| **DINOv3 `magnitude` (1ch, `bfloat16` 5/5 ✅)** | 5 | 68,87 / 90,18 | 57,79 / 89,85 | 52,69 / 96,33 | 55,75 / 100,00 | 56,15 / 99,46 | **58,25** / 95,17 |

- **SRM-Only (`finetune_robust`) 100% fechado nas 6 famílias × 5 seeds (30/30 runs):** `tables/tabela_consolidada_srm_only_6familias_5seeds.md` — **ResNet-18** (`71,51 ± 1,07%`) > **MobileNet** (`70,76 ± 2,00%`) > **DINOv3** (`68,92 ± 3,42%`) > **Xception** (`67,15 ± 0,65%`, Celeb-DF `74,81%`) >> **ViT** (`55,28%`) e **CLIP** (`54,62%`).

---

### 2.5 Fusão Lateral — Campanha Completa 140/140 (28 configs × 5 seeds ✅) e Eficiência de Parâmetros
*Fontes:* `tables/benchmark_fusao_lateral_por_semente.csv` (140 linhas), `tables/tabela_consolidada_fusao_lateral_5seeds.md` (28 configs × 5 seeds), `tables/eficiencia_parametros_fusao_lateral.md`, `DECISOES_ARQUITETURA_E_ROADMAP_PESQUISA.md`

#### Tier 1 Completo — CLIP ViT-B/16 RGB† (35/35 vs. Baseline `79,45 ± 0,44%`)
- **`lateral_clip_zero_conv_fft_mag` (5/5 | +1,18% params):** Média 5 AUC **80,87 ± 1,39%** (**+1,43 pp**, 5/5 vitórias; Clean `91,64%`, Hard 182k `85,48%`, DF-40 `80,03%`, Celeb-DF `70,58%`, FF++ `76,62%`).
- **`lateral_clip_zero_conv_fourier_all_srm` (5/5 | +1,18% params):** Média 5 AUC **80,56 ± 2,27%** (**+1,12 pp**, 4/5 vitórias).
- **`lateral_clip_film_fft_highpass` (5/5 | +1,28% params):** Média 5 AUC **80,34 ± 0,55%** (**+0,90 pp**, 5/5 vitórias, `p = 0,035` — menor variância do Tier 1).
- **`lateral_clip_zero_conv_srm_only` (5/5 | +1,18% params):** Média 5 AUC **80,22 ± 0,64%** (**+0,77 pp**, 5/5 vitórias, `p = 0,037`).
- **`lateral_clip_film_fourier_all_srm` (5/5 | +1,28% params):** Média 5 AUC **80,15 ± 0,83%** (**+0,70 pp**).
- **`lateral_clip_zero_conv_fft_highpass` (5/5 | +1,18% params):** Média 5 AUC **79,82 ± 1,86%** (**+0,38 pp**).
- **`lateral_clip_zero_conv_fft_phase` (5/5 | +1,18% params):** `74,25 ± 11,86%` *(1 colapso na `seed 2024`; nas 4 seeds saudáveis fica neutro ≈ `79,5%`)*.

#### Tier 2 Completo — DINOv3 ConvNeXt-Base RGB† (50/50 vs. Baseline `76,73 ± 1,00%`, 0 colapsos!)
- **Todas as 10/10 configs superaram o baseline:** líder single-branch **`lateral_zero_conv_srm_only`** (**77,37 ± 0,96%**, **+0,64 pp**, `+0,71% params`), seguido por `dino_fm_hp` (`77,18 ± 0,86%`), `dino_fm_phase` (`77,13 ± 0,82%`), `dino_fm_all_srm` (`77,08 ± 0,52%`), `dino_zc_phase` (`77,02 ± 0,49%`), `dino_zc_mag` (`76,98 ± 0,81%`), `dino_zc_hp` (`76,95 ± 1,03%`), `dino_zc_all_srm` (`76,94 ± 0,82%`), `dino_fm_srm` (`76,89 ± 0,98%`) e `dino_fm_mag` (`76,75 ± 0,68%`).

#### Tier 3 Completo — Multi-Branch Zero-Conv Desacoplado (30/30)
- **DINOv3 MB4 (`lateral_dino_mb4_mag_hp_phase_srm`, 5/5 | +1,89% params):** **78,13 ± 2,14%** (**+1,40 pp** sobre DINOv3 RGB† — **melhor resultado geral no DINOv3!**, com Celeb-DF `68,78%` e FF++ `66,73%`). `MB3`: `76,76 ± 0,98%`; `MB2`: `76,16 ± 1,37%`.
- **CLIP MB2 / MB3 / MB4 (15/15):** `78,48 ± 8,51%` (`MB2`), `64,60 ± 8,55%` (`MB3`) e `63,64 ± 6,75%` (`MB4`) — demonstra que empilhar múltiplos ramos simultâneos no ViT/CLIP desestabiliza as camadas Transformer, ao contrário do ConvNeXt (DINOv3).

#### Tier 4 Completo — Direção Inversa Freq/SRM + RGB Zero-Conv (25/25)
- **`DINOv3 Freq-only + RGB` (+0,71% params):** ganhos massivos de **+8,42 pp** (`fft_mag+rgb`: `65,88 ± 0,92%`), **+7,42 pp** (`fft_hp+rgb`: `65,89 ± 0,96%`) e **+1,99 pp** (`srm+freq_all+rgb`: `64,53 ± 1,03%`), mas ainda >12 pp abaixo de manter RGB congelado como backbone principal.
- **`SRM-only + RGB`:** neutro em 5 seeds (`ResNet-18`: `71,15 ± 0,87%`, `-0,26 pp`; `DINOv3`: `69,65 ± 2,36%`, `+0,18 pp`), confirmando a **assimetria direcional** da fusão.

#### Eficiência de Parâmetros (% adicionada sobre o backbone congelado — 140/140 em 5 seeds)

| Backbone Base (Congelado) | Mecanismo Lateral | Base (M) | +Params Novos | **% sobre Base** | Peso `best.pth` | Melhor Config & Ganho (Média 5, 5/5 seeds) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **DINOv3 ConvNeXt-B RGB†** | Zero-Conv (1 ramo) | 87,57M | +0,617M (617k) | **+0,70%** | 2,4 MB | `srm_only` (**5s**): **77,37%** (**+0,64 pp**) |
| **DINOv3 ConvNeXt-B RGB†** | FiLM (1 ramo) | 87,57M | +1,054M (1,05M) | **+1,20%** | 4,0 MB | `fft_highpass` (**5s**): **77,18%** (**+0,45 pp**) |
| **DINOv3 ConvNeXt-B RGB†** | Multi-Branch MB2 / MB3 / MB4 | 87,57M | +0,830M / +1,244M / +1,659M | **+0,95% / +1,42% / +1,89%** | 3,2–6,4 MB | `mb4_4ramos` (**5s**): **78,13%** (**+1,40 pp**) |
| **CLIP ViT-B/16 RGB†** | Zero-Conv (1 ramo) | 85,80M | +1,010M (1,01M) | **+1,18%** | 3,9 MB | `fft_mag` (**5s**): **80,87%** (**+1,43 pp**) |
| **CLIP ViT-B/16 RGB†** | FiLM (1 ramo) | 85,80M | +1,098M (1,10M) | **+1,28%** | 4,2 MB | `fft_highpass` (**5s**): **80,34%** (**+0,90 pp**) |
| **CLIP ViT-B/16 RGB†** | Multi-Branch MB2 / MB3 / MB4 | 85,80M | +1,422M / +2,133M / +2,843M | **+1,66% / +2,49% / +3,31%** | 5,5–10,9 MB | `mb2` (**5s**): `78,48%` *(instável no ViT)* |
| **DINOv3 Freq/SRM† (Inverso)** | Zero-Conv RGB (1 ramo) | 87,57M | +0,618M (618k) | **+0,71%** | 2,4 MB | `fft_mag+rgb` (**5s**): **65,88%** (**+8,42 pp**) |
| **ResNet-18 SRM† (Inverso)** | Zero-Conv RGB (1 ramo) | 11,18M | +0,443M (443k) | **+3,96%** | 1,7 MB | `srm+rgb` (**5s**): **71,15%** (-0,26 pp) |
| *Referência: Ensemble Top-2* | *DINOv3 + CLIP completos* | *87,57M* | *+85,80M* | ***+97,98%*** | *~660 MB* | *2× FLOPs / 2× memória em inferência* |

- **Ensembles com Fusão Lateral (5 seeds × 5 benchmarks integrais — `tables/tabela_consolidada_ensembles_fusao_lateral_5seeds.md`):**
  - **Novo recorde geral:** `Top-2 Campeões (CLIP ZC-Mag + DINO MB4, logit)` = **82,17 ± 1,29%** (**+1,08 pp** sobre Ensemble Base `CLIP RGB† + DINO RGB†` = `81,09%`).
  - **Vitória estatisticamente significativa (5/5 seeds):** `Top-4 Lateral` = **82,12 ± 0,94%** (Hard **88,31%**, `+1,03 pp`, `p = 0,0457`) e `Top-8 Lateral` = **81,99 ± 0,86%** (`+0,90 pp`, `p = 0,0117`, Revocação Média 5 = `82,17%`).
  - **1 único backbone batendo 2 backbones:** `CLIP-Only Lateral Top-4` (1 único CLIP + 4 ramos = `+4,82%` params) = **81,25 ± 1,30%** (FF++ **76,99%**), superando o Ensemble Base de 2 backbones (`81,09%`, `+98%` params)!
  - **Híbrido com Especialista SRM (`Top-3 Híbrido`):** Celeb-DF Vídeo atinge **75,09 ± 2,86%** (`+5,87 pp` acima do Ensemble Base).
- **MoE Multidomínio do Zero (10 runs reais):** detalhado em `tables/resultados_fusao_lateral_e_moe_com_revocacao.md` e `tables/diagnostico_moe_routing_weights.csv` (Test-Hard integral 181.947 imagens).

---

### 2.6 Extensões Experimentais (25 runs — AUC e Revocação)
*Fonte:* `tables/benchmark_extensoes_experimentais.md`

- **Graphs GAT (`graph_gat_seed_42`)**: Val AUC 99,45% (Revoc. 96,74%) | Test Limpo **91,81%** (Revoc. **73,36%**).
- **Metric Learning SupCon (`metric_supcon_seed_42`)**: Val AUC 99,52% (Revoc. 96,61%) | Test Limpo **92,09%** (Revoc. **70,57%**).
- **Self-Blended Images (5 seeds)**: Val AUC 80,98 ± 1,23% (com revocação individual registrada).
- **VLMs (SmolVLM 5 seeds + Qwen2.5-VL-3B 2 seeds)**: pilotos em `n=16` e `n=64` com revocação registrada.
- **Reconstruction (CAE 5 seeds + ResNet-18 `recon_only` 5 seeds)**: Val + Celeb-DF + DF-40 com revocação registrada.

---

## 3. Artefatos Leves Arquivados (`results/experiment_artifacts/`)
- `lateral_fusion_diagnostics/` (**140 JSONs** — campanha 5-seeds 100% completa), `moe_routing_weights/` (11 JSONs), `df40_trained/` (2 JSONs + históricos) e `experimental/` (métricas JSON/CSV das 5 frentes experimentais).
- Documentação de decisões e roadmap: [DECISOES_ARQUITETURA_E_ROADMAP_PESQUISA.md](DECISOES_ARQUITETURA_E_ROADMAP_PESQUISA.md) e [AUDITORIA_E_REVOCACAO_COMPLETA.md](AUDITORIA_E_REVOCACAO_COMPLETA.md).
- Scripts de reprodução: `scripts/export_all_experiments_to_git.py`, `scripts/export_lateral_5seeds_and_params.py`, `scripts/consolidate_final_5seeds_tables.py`, `scripts/compute_ensembles_and_local_recall.py`, `scripts/fix_super_ensembles_and_all_methods_recall.py`, `scripts/eval_integral_multipass_gpu.py`.
