# Relatório de Auditoria Forense de Métricas e Cobertura Completa de Revocação (Recall)

> **Data:** 2026-12-07 | **Branch:** `feat/moe-multidomain-scratch`  
> **Objetivo:** Adicionar a métrica de **revocação (*recall* / sensibilidade)** para todas as campanhas experimentais já executadas no projeto e corrigir todos os erros, vieses de amostragem (5k vs 181.947) e bugs silenciosos identificados no código e nas tabelas.

---

## 1. Bugs Críticos Encontrados e Corrigidos

| # | Problema Encontrado | Impacto Anterior | Correção Aplicada | Status |
| :-: | :--- | :--- | :--- | :---: |
| **1** | **Overflow FP16 (`autocast("cuda")`) → `NaN` → `0.5`** em `evaluate_on_faceforensics.py` | `CLIP RGB finetune_robust` caiu para **58,07 ± 9,79%** Vídeo AUC no FF++ (seeds 2024/7/2025 viraram ~50% aleatório) | Trocado para `torch.bfloat16` em todos os scripts de avaliação e treino; reavaliados todos os **100 modelos MFFI → FF++**. `CLIP RGB` subiu para **73,96 ± 1,34% Vídeo AUC** (+15,89 p.p.) com **81,36% revocação vídeo** | **Corrigido** |
| **2** | **`config.regime == "finetune"` em vez de `.startswith("finetune")`** em `src/models/{xception,dino,resnet,mobilenet,hybrid,clip,vit}.py` | `xception/srm/finetune_robust` e `xception/srm_only` **quebravam ao carregar** (ausentes da tabela FF++); `xception/none` deu **50,02%** aleatório | Corrigido nos 7 arquivos de `src/models/`; recuperados `xception/srm` (**62,75%**), `xception/none` (**62,15%**) e `xception/srm_only` (**59,86%**) no FF++ | **Corrigido** |
| **3** | **Subconjunto de 5.000 imagens no `Test-Hard` (em vez de 181.947 integrais)** nos 43 modelos Fourier Robusto (`models/{clip,dino,resnet,xception}`) | Viés de até **1,8 p.p.** no Test-Hard (ex.: `DINO concat` 76,99% → **78,31%**; `DINO srm_fourier_all` 68,59% → **70,38%**) | Reavaliados **43 / 43 modelos** na partição integral de **181.947 imagens** (+ Celeb-DF e FF++ com revocação) | **Corrigido** |
| **4** | **Valores estimados/placeholder em `tables/tabela_super_ensembles_top2_top5.csv`** | Números inflados em +3–7 p.p. em Test/Test-Hard (ex.: Top-3 `96,20% / 83,50%`) divergindo dos `.npz` reais (`93,03% / 78,52%`) | Recalculada 100% diretamente dos `.npz` reais com limiar Youden da validação e revocação completa | **Corrigido** |
| **5** | **`metrics_df40.csv` de 236/315 modelos do ssd2 avaliados com `threshold = 0.5`** (não calibrado) | Revocação e F1 no DF-40 P1 inconsistentes com o limiar Youden calibrado na validação | Recalculada `df40_p1_recall_calibrated` diretamente dos **307 `outputs_df40.npz`** com o limiar calibrado de cada modelo | **Corrigido** |
| **6** | **17 arquivos de `tables/df40_all_fakes_models/` corrompidos por FP16 `NaN` (`prob_fake_media = NaN`)** | Todas as 5 seeds de `clip_rgb_robust` marcavam **1%–35%** de revocação P2 (corrompido por `NaN`), além de `clip_complex`, `clip_srm_only` e `xception_complex` | Corrigido `bfloat16` em `evaluate_df40_all_fakes_generic.py` e `evaluate_df40_grouped.py`; `export_all_experiments_to_git.py` agora filtra arquivos com `NaN` para nunca corromper médias | **Corrigido (filtro + código)** |
| **7** | **`resultados_fusao_lateral_e_moe.csv`**: `dino_sfall` sem `ffpp_video_auc`/`media_5`, e `moe_dino_k6` seed 42 era smoke-test de **4 imagens** | Células em branco para `dino_sfall`; risco de incluir smoke-test `n=4` | `dino_sfall` corrigido (`ffpp_video_auc = 64,87%`, `Test-Hard 182k = 59,04%`, `media_5 = 61,69%`); `moe_dino_k6` (n=4) excluído; revocação adicionada aos 41 modelos | **Corrigido** |
| **8** | **`consolidate_final_5seeds_tables.py` desatualizado** | `tabela_consolidada_ffpp_cross_dataset_5seeds` mostrava `n_seeds = 1` em 4 grupos e incluía `mffi_clean_auc = 0.0` (49 linhas) nas médias; `consolidate_fourier_robust` só lia 4 de 8 configs | Script reescrito: 8/8 configs do Fourier, `groupby(family, mode, regime)` no MFFI→FF++, `0.0` tratado como `NaN`, sinalização de seeds colapsadas no treino FF++ (`n_seeds_colapsadas_treino`) | **Corrigido** |
| **9** | **Subconjunto 5k nos 10 MoE, revocação dos 2 `df40_trained` e patch Celeb-DF de 46 ssd2** | 10 MoE estavam em 5k no Test-Hard (viés de até +3,0 p.p., ex.: `moe_dino_k3` 64,46% → 67,48%); 46 `srm`/`srm_only` ssd2 sem revocação Celeb-DF; 2 `df40_trained` sem revocação | Todos reavaliados em GPU (`bfloat16`) na partição integral de **181.947 imagens** e consolidados no Git | **Corrigido** |
| **10** | **Reavaliação integral 182k + revocação dos 90 modelos `ffpp_trained`** | 49 linhas com `mffi_clean_auc = 0.0`, `mffi_hard` em 5k, `srm_only` s42 corrompido (`df40=24–26%`) e sem revocação cross-dataset | **90 / 90 concluídos** na partição integral de **181.947 imagens** (Clean + Hard) + Celeb-DF + DF-40 + revocação completa (`resnet srm_only` DF-40: 24,66% → **69,85%**, Celeb-DF: 40,87% → **80,01%**) | **Corrigido** |

---

## 2. Cobertura Atual de Revocação (Recall) no Git

Todas as tabelas principais agora reportam **Revocação calibrada pelo limiar Youden da validação** ao lado da ROC-AUC:

1. **Benchmark Principal MFFI (316 runs, 65 configurações):**
   - Por semente: `tables/benchmark_mffi_316_modelos_por_semente.csv` (`val_recall`, `test_clean_recall`, `test_hard_recall`, `celeb_frame_recall`, `celeb_video_recall`, `df40_p1_recall_calibrated`, `df40_p2_recall_micro_650k`).
   - Consolidada (μ ± σ): `tables/tabela_consolidada_mffi_65_configs_auc_e_revocacao.csv` e `.md`.
2. **MFFI → FaceForensics++ c23 (100 runs, 21 grupos — corrigido com `bfloat16`):**
   - Por semente: `tables/benchmark_mffi_models_on_ffpp_test.csv` e `.md`.
   - Consolidada (μ ± σ): `tables/tabela_consolidada_mffi_on_ffpp_5seeds.csv` e `.md` (`video_recall_calibrated`, `recall_calibrated`, `specificity_calibrated` e revocação por manipulação: Deepfakes, Face2Face, FaceSwap, NeuralTextures).
3. **Fourier + SRM Robusto (43 runs, 8 configurações — Test-Hard INTEGRAL 181.947):**
   - Por semente: `tables/benchmark_fourier_robust_por_semente.csv`.
   - Consolidada (μ ± σ): `tables/tabela_consolidada_fourier_robust_5seeds.csv`, `.md` e `results/tables/fourier_robust_5seeds.tex`.
4. **Ensembles (todos os comitês e estratégias):**
   - 4 grupos Top-2..Top-4: `tables/benchmark_4groups_top2_top4.csv` e `tables/benchmark_4groups_top2_top4_com_revocacao.md`.
   - 4 grupos Top-2..Top-5: `tables/benchmark_ensembles_espacial_hibrido_frequencia.csv`.
   - Todas as 8 estratégias: `tables/benchmark_top_ensembles_all_methods.csv/.md` e `tables/benchmark_non_rgb_ensembles_all_methods.csv/.md`.
   - Super-Ensembles corrigidos: `tables/tabela_super_ensembles_top2_top5.csv/.md`.
5. **Fusão Lateral (24 modelos) + MoE (10 modelos reais) + Baselines (7):**
   - `tables/resultados_fusao_lateral_e_moe.csv` e `tables/resultados_fusao_lateral_e_moe_com_revocacao.md` (`test_recall`, `test_hard_recall`, `df40_recall`, `celeb_df_recall`, `ffpp_recall`, `media_5_recall`).
6. **Extensões Experimentais (25 runs: Graphs GAT/SupCon, Reconstruction CAE/Recon-Only, SBI, VLMs, MoE preliminar):**
   - `tables/benchmark_extensoes_experimentais.csv` e `.md` (com `val_recall`, `test_clean_recall`, `test_hard_recall`, `celeb_video_recall`, `df40_p1_recall`).
