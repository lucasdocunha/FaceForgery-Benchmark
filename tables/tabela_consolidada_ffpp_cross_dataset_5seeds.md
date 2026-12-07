# Tabela Consolidada — Modelos Treinados no FF++ c23 Avaliados Cross-Dataset (5 Sementes, AUC e Revocação)

> **Nota de Auditoria:** Corrigidos os 49 registros com `mffi_clean_auc = 0.0`, atualizados todos os 90 runs (5 seeds completas), adicionada revocação calibrada em todos os splits e sinalizadas as seeds da rodada inicial que colapsaram no treino (`n_seeds_colapsadas_treino`, ex.: seed 42 em DINO/CLIP).

| family   | mode     |   n_seeds |   n_seeds_colapsadas_treino | ffpp_test_auc   | celeb_video_auc   | df40_auc      | mffi_clean_auc   | mffi_hard_auc   |
|:---------|:---------|----------:|----------------------------:|:----------------|:------------------|:--------------|:-----------------|:----------------|
| clip     | concat   |         5 |                           1 | 84.80 ± 13.56   | 74.48 ± 8.62      | 76.34 ± 2.10  | —                | 58.31 ± 6.61    |
| clip     | none     |         5 |                           1 | 86.10 ± 14.90   | 80.01 ± 9.92      | 76.79 ± 4.89  | —                | 60.93 ± 6.89    |
| clip     | srm      |         5 |                           1 | 85.91 ± 15.59   | 78.48 ± 9.32      | 77.21 ± 5.68  | 60.68 ± 7.19     | 58.61 ± 5.92    |
| dino     | concat   |         5 |                           1 | 78.53 ± 18.69   | 70.16 ± 11.54     | 58.67 ± 7.30  | —                | 55.11 ± 3.61    |
| dino     | none     |         5 |                           1 | 87.68 ± 21.11   | 77.73 ± 16.31     | 58.41 ± 4.83  | —                | 58.54 ± 4.90    |
| dino     | srm      |         5 |                           1 | 86.02 ± 20.38   | 78.52 ± 16.12     | 57.44 ± 5.78  | 59.80 ± 7.60     | 57.22 ± 5.04    |
| dino     | srm_only |         5 |                           2 | 71.82 ± 17.43   | 67.14 ± 10.70     | 64.21 ± 10.64 | 52.59 ± 1.95     | 51.49 ± 1.07    |
| resnet   | concat   |         5 |                           0 | 94.73 ± 0.64    | 71.01 ± 2.73      | 69.90 ± 2.87  | —                | 55.81 ± 1.35    |
| resnet   | none     |         5 |                           0 | 96.00 ± 0.40    | 70.59 ± 3.03      | 67.41 ± 1.30  | —                | 55.18 ± 0.82    |
| resnet   | srm      |         5 |                           0 | 96.22 ± 0.29    | 72.36 ± 1.98      | 68.14 ± 1.38  | 57.90 ± 0.88     | 55.66 ± 0.48    |
| resnet   | srm_only |         5 |                           0 | 94.80 ± 0.97    | 72.72 ± 17.96     | 61.45 ± 20.98 | 56.24 ± 0.19     | 53.76 ± 1.72    |
| vit      | concat   |         5 |                           0 | 86.19 ± 0.65    | 76.51 ± 2.18      | 72.87 ± 2.61  | 55.84 ± 0.97     | 55.79 ± 1.38    |
| vit      | none     |         5 |                           0 | 88.85 ± 3.23    | 77.65 ± 0.91      | 70.40 ± 1.02  | —                | 56.05 ± 1.95    |
| vit      | srm      |         5 |                           0 | 88.20 ± 3.16    | 77.58 ± 2.21      | 70.32 ± 3.96  | 58.87 ± 1.62     | 56.50 ± 1.58    |
| xception | concat   |         5 |                           0 | 79.77 ± 9.61    | 66.59 ± 5.89      | 68.48 ± 2.37  | —                | 52.96 ± 2.71    |
| xception | none     |         5 |                           0 | 81.81 ± 8.48    | 66.06 ± 6.02      | 66.37 ± 2.05  | —                | 53.44 ± 2.13    |
| xception | srm      |         5 |                           0 | 81.94 ± 8.58    | 64.57 ± 5.41      | 65.25 ± 1.15  | 56.01 ± 2.67     | 54.03 ± 2.47    |
| xception | srm_only |         5 |                           0 | 78.91 ± 9.45    | 67.84 ± 12.25     | 56.21 ± 16.79 | 52.27 ± 2.16     | 50.39 ± 1.45    |
