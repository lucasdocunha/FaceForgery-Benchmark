# Catálogo Completo de Experimentos e Resultados — TCC & Pesquisa em Detecção de Deepfakes

> **Última consolidação:** 2026-12-07 | **Branch:** `feat/moe-multidomain-scratch`  
> **Escopo:** Inventário unificado de **todas as campanhas experimentais** conduzidas no projeto (MFFI, DF-40, Celeb-DF v2, FaceForensics++ c23, Fourier Robusto 5-Seeds, Ensembles, Fusão Lateral, MoE Multidomínio e Extensões Experimentais).

---

## 1. Mapa Geral das Campanhas

| # | Campanha / Frente de Pesquisa | Escala (Runs) | Benchmarks Avaliados | Arquivos Principais no Git |
| :-: | :--- | :---: | :--- | :--- |
| **1** | **Benchmark Principal MFFI (6 famílias × representações × regimes)** | **316 runs** (65 configs, até 5–6 seeds) | MFFI Val/Test, Test-Hard (182k), Celeb-DF v2 (Frame/Vídeo), DF-40 P1 & P2 (650k) | `tables/benchmark_mffi_316_modelos_por_semente.csv`, `tables/tabela6_top3_e_dino_srm.*`, `results/tables/familias_representacoes.tex` |
| **2** | **Avaliação Exaustiva no DF-40 Protocolo 2 (24 geradores, 650k fakes)** | **290+ modelos/seeds** | DF-40 P2 (revocação por técnica e por paradigma) | `tables/df40_all_fakes_seeds_summary_by_paradigm.csv`, `tables/df40_all_fakes_seeds_summary_by_technique.csv`, `tables/df40_all_fakes_models/` |
| **3** | **Ensembles Sistemáticos (4 grupos × 8 métodos de fusão)** | **Top-2 a Top-5** em 4 categorias | MFFI Val/Test, Test-Hard, Celeb-DF Vídeo, DF-40 P1 & P2 | `tables/benchmark_4groups_top2_top4.*`, `tables/benchmark_top_ensembles_all_methods.*`, `tables/benchmark_non_rgb_ensembles_all_methods.*`, `tables/tabela_super_ensembles_top2_top5.*` |
| **4** | **Benchmark Bidirecional FaceForensics++ c23 (5 seeds)** | **90 runs** FF++→Cross + **92 runs** MFFI→FF++ | FF++ c23 (4 manipulações), Celeb-DF v2, DF-40 P1, MFFI Clean/Hard | `tables/tabela_consolidada_ffpp_cross_dataset_5seeds.*`, `tables/benchmark_ffpp_models_cross_dataset.csv`, `tables/tabela_consolidada_mffi_on_ffpp_5seeds.*`, `tables/benchmark_mffi_models_on_ffpp_test.*` |
| **5** | **Fourier + SRM sob Treinamento Robusto (5 seeds)** | **43 runs** (8 configs × 5 seeds + 3 extras SRM-only) | MFFI Clean/Hard, DF-40 P1, Celeb-DF Vídeo, FF++ Vídeo | `tables/tabela_consolidada_fourier_robust_5seeds.*`, `tables/benchmark_fourier_robust_por_semente.csv`, `results/tables/fourier_robust_5seeds.tex` |
| **6** | **Fusão Lateral sobre Backbones Congelados (Zero-Conv, FiLM, Multi-Branch)** | **24 modelos** (DINOv3, CLIP, ResNet-18) | MFFI Clean/Hard (integral 182k), DF-40 P1, Celeb-DF Vídeo, FF++ Vídeo + diagnósticos de injeção | `tables/resultados_fusao_lateral_e_moe.*`, `tables/eval_lateral_test_hard_integral_182k.csv`, `tables/diagnostico_fusao_lateral.csv`, `results/experiment_artifacts/lateral_fusion_diagnostics/` |
| **7** | **MoE Multidomínio do Zero (`scratch_robust`, K=3..6)** | **11 runs** (DINO/MobileNet) + **1 piloto** `moe_frequency` | MFFI Clean/Hard, DF-40 P1, Celeb-DF Vídeo, FF++ Vídeo + pesos de roteamento | `tables/resultados_fusao_lateral_e_moe.*`, `tables/diagnostico_moe_routing_weights.csv`, `results/experiment_artifacts/moe_routing_weights/` |
| **8** | **Treino no DF-40 → Cross-Dataset (`df40_trained`)** | **2 runs** (`dino_srm`, `resnet_srm`, seed 42) | DF-40 Test, Celeb-DF v2, MFFI Clean/Hard | `tables/benchmark_df40_trained_cross_dataset.csv`, `results/experiment_artifacts/df40_trained/` |
| **9** | **Extensões Experimentais (Graphs, Reconstruction, SBI, VLMs)** | **25 runs** (GAT, SupCon, CAE, Recon-Only, SBI, SmolVLM, Qwen2.5-VL-3B) | MFFI Val/Test, Celeb-DF v2, DF-40 P1 | `tables/benchmark_extensoes_experimentais.*`, `results/experiment_artifacts/experimental/` |

---

## 2. Principais Resultados por Campanha

### 2.1 Benchmark Principal MFFI (316 runs — 6 famílias, 5–6 seeds)
*Fonte:* `tables/benchmark_mffi_316_modelos_por_semente.csv`

| Destaque (Família / Modo / Regime) | N | Test Limpo AUC | Test-Hard AUC | Celeb-DF Vídeo AUC | DF-40 P1 AUC |
| :--- | :-: | :---: | :---: | :---: | :---: |
| **DINOv3 RGB+SRM (`finetune_robust`)** — *melhor equilíbrio geral* | 5 | 92,28% | **85,15%** | 75,54% | 80,80% |
| **CLIP RGB (`finetune_robust`)** — *melhor DF-40 P1 isolado* | 6 | 90,74% | 84,55% | 66,97% | **81,43%** |
| **DINOv3 RGB (`finetune_robust`)** | 6 | 92,65% | 84,50% | 65,57% | 77,46% |
| **CLIP RGB+SRM (`finetune_robust`)** | 5 | 89,58% | 83,48% | 65,29% | 80,98% |
| **DINOv3 RGB (`finetune` limpo)** — *maior AUC limpo* | 6 | **93,39%** | 73,70% | 72,40% | 72,08% |
| **DINOv3 SRM-only (`finetune_robust`)** — *maior Celeb-DF isolado* | 2 | 79,17% | 70,77% | **76,26%** | 61,38% |

---

### 2.2 Ensembles Sistemáticos (4 Grupos Conceituais)
*Fonte:* `tables/benchmark_4groups_top2_top4.md`

| Categoria | Comitê | Fusão | Test Limpo AUC | Test-Hard AUC | Celeb-DF Vídeo | DF-40 P1 AUC | DF-40 P2 Revoc. (650k) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Espacial Robusto** | Top-2 (DINOv3 RGB + CLIP RGB) | Média geométrica | 94,7% | **89,0%** | 67,3% | 81,2% | **88,2%** |
| **Híbrido Multidomínio** | Top-3 (DINO SRM + DINO FFT + CLIP SRM) | Média geométrica | **95,1%** | 82,8% | 73,8% | **81,8%** | 84,5% |
| **Não-RGB (SRM + Freq.)** | Top-3 (ResNet SRM-only + DINO SRM-only + DINO Mag) | Stacking (LogReg) | 84,8% | 70,6% | **78,4%** | 64,0% | 82,2% |

---

### 2.3 Benchmark Bidirecional FaceForensics++ c23 (5 seeds)
*Fontes:* `tables/tabela_consolidada_ffpp_cross_dataset_5seeds.md` e `tables/tabela_consolidada_mffi_on_ffpp_5seeds.md`

- **Treino no FF++ c23 → Avaliação Cross-Dataset** (90 runs):
  - **ResNet-18 RGB+SRM**: 96,22% ± 0,29% no FF++ Test; 72,36% no Celeb-DF Vídeo; 68,14% no DF-40; 55,66% no MFFI Test-Hard.
  - **CLIP RGB**: 86,10% no FF++ Test; **80,01% ± 9,92%** no Celeb-DF Vídeo; **76,79%** no DF-40; 60,93% no MFFI Test-Hard.
  - **CLIP RGB+SRM**: 85,91% no FF++ Test; 78,48% no Celeb-DF Vídeo; **77,21%** no DF-40.
  - **DINOv3 RGB+SRM**: 86,02% no FF++ Test; 78,52% no Celeb-DF Vídeo; 57,44% no DF-40.
- **Treino no MFFI → Zero-Shot no FF++ c23** (92 runs):
  - **CLIP RGB+SRM (`finetune`)**: **75,65% ± 1,44%** Vídeo AUC (84,58% Deepfakes, 71,38% FaceSwap).
  - **CLIP RGB+FFT (`concat`)**: 74,29% ± 2,18% Vídeo AUC.
  - **DINOv3 RGB+FFT (`concat`)**: 70,98% ± 2,44% Vídeo AUC.

---

### 2.4 Fourier + SRM sob Treinamento Robusto (5 seeds)
*Fontes:* `tables/tabela_consolidada_fourier_robust_5seeds.md` e `tables/benchmark_fourier_robust_por_semente.csv`

| Modelo / Representação | N | Clean AUC | Hard AUC | DF-40 AUC | Celeb-DF Vídeo | FF++ Vídeo | Média 5 Benchmarks |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CLIP `concat` (RGB + FFT Mag, 4ch)** | 5 | 86,73 ± 0,73 | **81,42 ± 0,70** | **77,94 ± 1,91** | 58,05 ± 3,14 | **69,22 ± 0,83** | **74,67 ± 0,74** |
| **DINOv3 `concat` (RGB + FFT Mag, 4ch)** | 5 | **87,36 ± 1,23** | 76,99 ± 1,39 | 70,72 ± 2,71 | 70,29 ± 3,44 | 64,23 ± 2,27 | 73,92 ± 1,55 |
| **DINOv3 `srm_fourier` (RGB+SRM+FFT, 7ch)** | 5 | 84,72 ± 0,63 | 74,24 ± 1,37 | 68,19 ± 2,79 | **71,09 ± 2,75** | 63,46 ± 2,64 | 72,34 ± 1,53 |
| **ResNet-18 `concat` (4ch)** | 5 | 83,00 ± 0,60 | 74,81 ± 0,62 | 68,72 ± 1,61 | 60,42 ± 1,25 | 64,78 ± 1,08 | 70,35 ± 0,59 |
| **DINOv3 `srm_fourier_all` (9ch)** | 5 | 77,27 ± 0,88 | 68,59 ± 0,54 | 58,56 ± 3,05 | 65,94 ± 5,65 | 67,56 ± 1,02 | 67,58 ± 1,59 |
| **Xception `concat` (4ch)** | 5 | 73,97 ± 0,87 | 67,87 ± 0,68 | 68,66 ± 1,32 | 56,67 ± 1,76 | 61,18 ± 0,38 | 65,67 ± 0,50 |
| **DINOv3 `srm_only_fourier_all` (6ch s/ RGB)** | 5 | 68,49 ± 0,47 | 58,37 ± 0,51 | 54,45 ± 4,21 | 66,04 ± 2,35 | 64,63 ± 1,11 | 62,40 ± 1,26 |
| **DINOv3 `magnitude` (FFT Mag 1ch)** | 5 | 61,17 ± 10,09 | 53,22 ± 4,06 | 52,86 ± 4,02 | 52,91 ± 4,78 | 54,07 ± 2,87 | 54,85 ± 4,10 |

---

### 2.5 Fusão Lateral (Zero-Conv, FiLM, Multi-Branch) e MoE Multidomínio
*Fontes:* `tables/resultados_fusao_lateral_e_moe.md`, `tables/diagnostico_fusao_lateral.csv`, `tables/diagnostico_moe_routing_weights.csv`

- **Melhor resultado global em 5 benchmarks (modelo único):**
  - **`lateral_clip_zero_conv_fft_mag`**: Test Limpo **91,40%**, Test-Hard **85,28%**, DF-40 **83,05%**, Celeb-DF Vídeo **72,85%**, FF++ Vídeo **79,19%** → **Média 5 benchmarks: 82,35%** (+3,64 p.p. acima do baseline `CLIP RGB` congelado com 78,71%).
  - **`lateral_clip_film_fft_highpass`**: Média **80,90%** (FF++ 77,66%, DF-40 81,24%).
  - **`lateral_clip_zero_conv_srm_only`**: Média **80,79%** (FF++ 77,57%, Celeb-DF 70,31%).
  - **`lateral_zero_conv_fft_highpass` (DINOv3)**: Média **78,51%** (+2,40 p.p. sobre DINOv3 RGB 76,11%; DF-40 **82,55%**).
- **MoE Multidomínio do zero (`scratch_robust`, K=3..6):** teto de AUC ~13–17 p.p. abaixo dos modelos fundacionais pré-treinados e **colapso de roteamento (*modality laziness*)** documentado em `tables/diagnostico_moe_routing_weights.csv` e `results/experiment_artifacts/moe_routing_weights/`.

---

### 2.6 Treino no DF-40 → Avaliação Cross-Dataset (`df40_trained`)
*Fonte:* `tables/benchmark_df40_trained_cross_dataset.csv`

| Modelo (Treino DF-40, seed 42) | DF-40 Test AUC | Celeb-DF Frame AUC | Celeb-DF Vídeo AUC | MFFI Test Limpo AUC | MFFI Test-Hard AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`dino_srm_seed_42`** | 99,92% | 68,34% | 70,04% | 72,60% | 63,08% |
| **`resnet_srm_seed_42`** | 99,28% | 62,62% | 65,44% | 56,42% | 52,19% |

---

### 2.7 Extensões Experimentais (Graphs, Reconstruction, SBI, VLMs e MoE Preliminar)
*Fonte:* `tables/benchmark_extensoes_experimentais.md`

| Categoria | N | Val AUC | Test Limpo AUC | Celeb-DF Vídeo | DF-40 P1 AUC |
| :--- | :-: | :---: | :---: | :---: | :---: |
| **Graphs — GAT (`graph_gat_seed_42`)** | 1 | 99,45% | 91,81% | — | — |
| **Metric Learning — SupCon (`metric_supcon_seed_42`)** | 1 | 99,52% | **92,09%** | — | — |
| **Self-Blended Images (`sbi`, 5 seeds)** | 5 | 80,98 ± 1,23% | — | — | — |
| **VLM — Qwen2.5-VL-3B LoRA (piloto n=64)** | 2 | 79,83 ± 5,80% | — | — | — |
| **VLM — SmolVLM LoRA (piloto n=16)** | 5 | 71,41 ± 13,94% | — | — | — |
| **Reconstruction — ResNet-18 `recon_only` (5 seeds)** | 5 | 70,64 ± 0,21% | — | 54,10 ± 1,74% | 44,30 ± 1,12% |
| **Reconstruction — CAE Anomaly Error (5 seeds)** | 5 | 51,69 ± 0,03% | — | — | — |
| **MoE Preliminar `moe_frequency` (ssd2, seed 42)** | 1 | 77,53% | 67,78% | — | — |

---

## 3. Artefatos Leves Arquivados no Git (`results/experiment_artifacts/`)

Para manter o repositório leve (sem pesos `.pth`, tensores `.npz` ou predições por imagem `predictions*.csv`), foram versionados os metadados e diagnósticos estruturados (< 1 MB total):
- `results/experiment_artifacts/lateral_fusion_diagnostics/` — 24 JSONs `fusion_diagnostics.json` (razão de injeção por estágio em Clean vs Hard, parâmetros treináveis, melhor época).
- `results/experiment_artifacts/moe_routing_weights/` — 11 JSONs `routing_weights.json` (pesos médios do roteador em todos os 5 benchmarks).
- `results/experiment_artifacts/df40_trained/` — JSONs `cross_dataset_results.json` e curvas `history.csv` dos 2 modelos treinados no DF-40.
- `results/experiment_artifacts/experimental/` — métricas JSON/CSV consolidadas de `graphs`, `reconstruction`, `reconstruction_recon_only`, `sbi`, `vlm` e `vlm_qwen25_3b`.

Script reprodutível de consolidação: `scripts/export_all_experiments_to_git.py`.
