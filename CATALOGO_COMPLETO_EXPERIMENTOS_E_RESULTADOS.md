# Catálogo Completo de Experimentos e Resultados — TCC & Pesquisa em Detecção de Deepfakes

> **Última consolidação:** 2026-12-07 | **Branch:** `feat/moe-multidomain-scratch`  
> **Escopo:** Inventário unificado de **todas as campanhas experimentais** com **ROC-AUC e Revocação calibrada (Recall)** após auditoria forense completa (veja [AUDITORIA_E_REVOCACAO_COMPLETA.md](AUDITORIA_E_REVOCACAO_COMPLETA.md)).

---

## 1. Mapa Geral das Campanhas

| # | Campanha / Frente de Pesquisa | Escala (Runs) | Benchmarks Avaliados | Arquivos Principais no Git |
| :-: | :--- | :---: | :--- | :--- |
| **1** | **Benchmark Principal MFFI (6 famílias × representações × regimes)** | **316 runs** (65 configs, até 5–6 seeds) | MFFI Val/Test (182k), Test-Hard (182k), Celeb-DF v2, DF-40 P1 (calibrado) & P2 (650k) | `tables/benchmark_mffi_316_modelos_por_semente.csv`, `tables/tabela_consolidada_mffi_65_configs_auc_e_revocacao.*` |
| **2** | **Avaliação Exaustiva no DF-40 Protocolo 2 (24 geradores, 650k fakes)** | **306 arquivos** *(17 com NaN FP16 filtrados na auditoria)* | DF-40 P2 (revocação por técnica e por paradigma) | `tables/df40_all_fakes_seeds_summary_by_paradigm.csv`, `tables/df40_all_fakes_seeds_summary_by_technique.csv`, `tables/df40_all_fakes_models/` |
| **3** | **Ensembles Sistemáticos (4 grupos × 8 métodos de fusão)** | **Top-2 a Top-5** em 4 categorias + Super-Ensembles corrigidos | MFFI Val/Test/Hard, Celeb-DF Vídeo/Frame, DF-40 P1 & P2 (**AUC + Revocação**) | `tables/benchmark_4groups_top2_top4.*`, `tables/benchmark_4groups_top2_top4_com_revocacao.md`, `tables/tabela_super_ensembles_top2_top5.*` |
| **4** | **Benchmark Bidirecional FaceForensics++ c23 (5 seeds)** | **100 runs** MFFI→FF++ (`bfloat16` corrigido + revocação) + **90 runs** FF++→Cross | FF++ c23 (4 manipulações), Celeb-DF v2, DF-40 P1, MFFI Clean/Hard | `tables/tabela_consolidada_mffi_on_ffpp_5seeds.*`, `tables/benchmark_mffi_models_on_ffpp_test.*`, `tables/tabela_consolidada_ffpp_cross_dataset_5seeds.*` |
| **5** | **Fourier + SRM sob Treinamento Robusto (5 seeds, Test-Hard INTEGRAL 181.947)** | **43 runs** (8 configs × 5 seeds + 3 extras SRM-only) | MFFI Clean (182k), Test-Hard (182k), DF-40 P1, Celeb-DF Vídeo, FF++ Vídeo (**AUC + Revocação**) | `tables/tabela_consolidada_fourier_robust_5seeds.*`, `tables/benchmark_fourier_robust_por_semente.csv`, `results/tables/fourier_robust_5seeds.tex` |
| **6** | **Fusão Lateral sobre Backbones Congelados (Zero-Conv, FiLM, Multi-Branch)** | **24 modelos** (DINOv3, CLIP, ResNet-18) | MFFI Clean/Hard (integral 182k), DF-40 P1, Celeb-DF Vídeo, FF++ Vídeo (**AUC + Revocação** + diagnósticos) | `tables/resultados_fusao_lateral_e_moe.csv`, `tables/resultados_fusao_lateral_e_moe_com_revocacao.md`, `tables/diagnostico_fusao_lateral.csv` |
| **7** | **MoE Multidomínio do Zero (`scratch_robust`, K=3..6)** | **10 runs reais** (DINO/MobileNet) + **1 piloto** `moe_frequency` | MFFI Clean/Hard, DF-40 P1, Celeb-DF Vídeo, FF++ Vídeo (**AUC + Revocação** + routing weights) | `tables/resultados_fusao_lateral_e_moe_com_revocacao.md`, `tables/diagnostico_moe_routing_weights.csv` |
| **8** | **Treino no DF-40 → Cross-Dataset (`df40_trained`)** | **2 runs** (`dino_srm`, `resnet_srm`, seed 42) | DF-40 Test, Celeb-DF v2, MFFI Clean/Hard | `tables/benchmark_df40_trained_cross_dataset.csv`, `results/experiment_artifacts/df40_trained/` |
| **9** | **Extensões Experimentais (Graphs, Reconstruction, SBI, VLMs)** | **25 runs** (GAT, SupCon, CAE, Recon-Only, SBI, SmolVLM, Qwen2.5-VL-3B) | MFFI Val/Test, Celeb-DF v2, DF-40 P1 (**AUC + Revocação**) | `tables/benchmark_extensoes_experimentais.*`, `results/experiment_artifacts/experimental/` |

---

## 2. Principais Resultados por Campanha (AUC e Revocação)

### 2.1 Benchmark Principal MFFI (316 runs — 65 configurações)
*Fontes:* `tables/benchmark_mffi_316_modelos_por_semente.csv` e `tables/tabela_consolidada_mffi_65_configs_auc_e_revocacao.md`

| Destaque (Família / Modo / Regime) | N | Test Limpo AUC / Revoc. | Test-Hard 182k AUC / Revoc. | Celeb-DF Víd. AUC / Revoc. | DF-40 P1 AUC / Revoc. Cal. |
| :--- | :-: | :---: | :---: | :---: | :---: |
| **DINOv3 RGB+SRM (`finetune_robust`)** | 5 | 92,28% / 77,31% | **85,15%** / 65,67% | 75,54% / —* | 80,80% / 76,56% |
| **CLIP RGB (`finetune_robust`)** | 6 | 90,74% / 73,70% | 84,55% / 62,93% | 66,97% / 73,48% | **81,43%** / 79,27% |
| **DINOv3 RGB (`finetune_robust`)** | 6 | 92,65% / 77,33% | 84,50% / 62,09% | 65,57% / 79,17% | 77,46% / 78,24% |
| **CLIP RGB+SRM (`finetune_robust`)** | 5 | 89,58% / 70,11% | 83,48% / 60,21% | 65,29% / 71,76% | 80,98% / 74,35% |
| **DINOv3 RGB (`finetune` limpo)** | 6 | **93,39%** / 80,82% | 73,70% / 59,03% | 72,40% / 88,97% | 72,08% / 72,22% |

*\*Patch de revocação Celeb-DF para os 46 modelos `srm`/`srm_only` do ssd2 em execução no job SLURM `617`/`618`.*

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
| **DINOv3 `magnitude` (1ch)** | 5 | 61,17 / 94,05 | 54,70 / 93,86 | 52,86 / 97,88 | 53,28 / 100,00 | 53,50 / 99,46 | 55,10 / 97,05 |

---

### 2.5 Fusão Lateral (24 modelos) e MoE Multidomínio (10 modelos reais)
*Fontes:* `tables/resultados_fusao_lateral_e_moe.csv`, `tables/resultados_fusao_lateral_e_moe_com_revocacao.md`

- **Campeão absoluto (modelo único nos 5 benchmarks):**
  - **`lateral_clip_zero_conv_fft_mag`**: Média 5 AUC **82,35%** (Test 91,40%, Hard 182k 85,28%, DF-40 83,05%, Celeb-DF Víd. 72,85%, FF++ Víd. 79,19%) com **revocação completa** registrada nos 5 benchmarks.
  - **`lateral_clip_film_fft_highpass`**: Média 5 AUC **80,90%**.
  - **`lateral_clip_zero_conv_srm_only`**: Média 5 AUC **80,79%**.
  - **`lateral_zero_conv_fft_highpass` (DINOv3)**: Média 5 AUC **78,51%** (DF-40 **82,55%**).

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
- `lateral_fusion_diagnostics/` (24 JSONs), `moe_routing_weights/` (11 JSONs), `df40_trained/` (2 JSONs + históricos) e `experimental/` (métricas JSON/CSV das 5 frentes experimentais).
- Scripts de reprodução: `scripts/export_all_experiments_to_git.py`, `scripts/consolidate_final_5seeds_tables.py`, `scripts/compute_ensembles_and_local_recall.py`, `scripts/fix_super_ensembles_and_all_methods_recall.py`, `scripts/eval_integral_multipass_gpu.py`.
