# Benchmark — Extensões Experimentais (Graphs, Reconstruction, SBI, VLMs e MoE Preliminar)

Resultados consolidados a partir de `/media/ssd2/lucas.ocunha/models-tcc/experimental/` e `/media/ssd2/lucas.ocunha/models-tcc/moe_frequency/`.

| Categoria | Experimento | Seed | Val AUC | Test Limpo AUC | Test-Hard AUC | Celeb-DF Vídeo AUC | DF-40 P1 AUC | Observações |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Graphs / Metric Learning | `graph_gat` | 42 | 99.45% | 91.81% | — | — | — | MFFI test integral (181.947 imagens); DINO feature graph/SupCon |
| Graphs / Metric Learning | `metric_supcon` | 42 | 99.52% | 92.09% | — | — | — | MFFI test integral (181.947 imagens); DINO feature graph/SupCon |
| Reconstruction (CAE Anomaly) | `cae_reconstruction_error` | 123 | 51.71% | — | — | — | — | Autoencoder convolucional treinado apenas em reais (erro de reconstrução) |
| Reconstruction (CAE Anomaly) | `cae_reconstruction_error` | 2024 | 51.69% | — | — | — | — | Autoencoder convolucional treinado apenas em reais (erro de reconstrução) |
| Reconstruction (CAE Anomaly) | `cae_reconstruction_error` | 2025 | 51.70% | — | — | — | — | Autoencoder convolucional treinado apenas em reais (erro de reconstrução) |
| Reconstruction (CAE Anomaly) | `cae_reconstruction_error` | 42 | 51.70% | — | — | — | — | Autoencoder convolucional treinado apenas em reais (erro de reconstrução) |
| Reconstruction (CAE Anomaly) | `cae_reconstruction_error` | 7 | 51.63% | — | — | — | — | Autoencoder convolucional treinado apenas em reais (erro de reconstrução) |
| Reconstruction (ResNet-18 Recon-Only) | `resnet18_recon_only` | 123 | 70.61% | — | — | 52.05% | 43.81% | Classificador ResNet-18 sobre imagem reconstruída pelo CAE |
| Reconstruction (ResNet-18 Recon-Only) | `resnet18_recon_only` | 2024 | 70.81% | — | — | 56.07% | 43.48% | Classificador ResNet-18 sobre imagem reconstruída pelo CAE |
| Reconstruction (ResNet-18 Recon-Only) | `resnet18_recon_only` | 2025 | 70.85% | — | — | 53.71% | 43.27% | Classificador ResNet-18 sobre imagem reconstruída pelo CAE |
| Reconstruction (ResNet-18 Recon-Only) | `resnet18_recon_only` | 42 | 70.34% | — | — | 52.95% | 45.06% | Classificador ResNet-18 sobre imagem reconstruída pelo CAE |
| Reconstruction (ResNet-18 Recon-Only) | `resnet18_recon_only` | 7 | 70.57% | — | — | 55.71% | 45.88% | Classificador ResNet-18 sobre imagem reconstruída pelo CAE |
| Self-Blended Images (SBI) | `sbi_synthetic_fakes` | 123 | 81.53% | — | — | — | — | Treino com pseudo-fakes SBI sobre rostos reais do MFFI |
| Self-Blended Images (SBI) | `sbi_synthetic_fakes` | 2024 | 80.13% | — | — | — | — | Treino com pseudo-fakes SBI sobre rostos reais do MFFI |
| Self-Blended Images (SBI) | `sbi_synthetic_fakes` | 2025 | 80.61% | — | — | — | — | Treino com pseudo-fakes SBI sobre rostos reais do MFFI |
| Self-Blended Images (SBI) | `sbi_synthetic_fakes` | 42 | 82.85% | — | — | — | — | Treino com pseudo-fakes SBI sobre rostos reais do MFFI |
| Self-Blended Images (SBI) | `sbi_synthetic_fakes` | 7 | 79.79% | — | — | — | — | Treino com pseudo-fakes SBI sobre rostos reais do MFFI |
| VLM (SmolVLM LoRA) | `vlm_smol_seed_123` | 123 | 67.97% | — | — | — | — | Piloto limitado (n=16 frames val) |
| VLM (SmolVLM LoRA) | `vlm_smol_seed_2024` | 2024 | 78.91% | — | — | — | — | Piloto limitado (n=16 frames val) |
| VLM (SmolVLM LoRA) | `vlm_smol_seed_2025` | 2025 | 53.91% | — | — | — | — | Piloto limitado (n=16 frames val) |
| VLM (SmolVLM LoRA) | `vlm_smol_seed_42` | 42 | 65.62% | — | — | — | — | Piloto limitado (n=16 frames val) |
| VLM (SmolVLM LoRA) | `vlm_smol_seed_7` | 7 | 90.62% | — | — | — | — | Piloto limitado (n=16 frames val) |
| VLM (Qwen2.5-VL-3B LoRA) | `qwen3b_lora_seed_123` | 123 | 83.94% | — | — | — | — | Piloto limitado (n=64 frames val) |
| VLM (Qwen2.5-VL-3B LoRA) | `qwen3b_lora_seed_42` | 42 | 75.73% | — | — | — | — | Piloto limitado (n=64 frames val) |
| MoE Preliminar (ssd2) | `moe_frequency_concat_frequency_scratch_robust` | 42 | 77.53% | 67.78% | 57.18% | — | — | Protótipo inicial MoE Frequência do zero (anterior à campanha K=3..6) |

## Resumo Agregado (Média ± Desvio Padrão)

| Categoria | N Seeds | Val AUC | Celeb-DF Vídeo AUC | DF-40 P1 AUC |
| :--- | :---: | :---: | :---: | :---: |
| Graphs / Metric Learning | 2 | 99.49% ± 0.05% | — | — |
| Reconstruction (CAE Anomaly) | 5 | 51.69% ± 0.03% | — | — |
| Reconstruction (ResNet-18 Recon-Only) | 5 | 70.64% ± 0.21% | 54.10% ± 1.74% | 44.30% ± 1.12% |
| Self-Blended Images (SBI) | 5 | 80.98% ± 1.23% | — | — |
| VLM (SmolVLM LoRA) | 5 | 71.41% ± 13.94% | — | — |
| VLM (Qwen2.5-VL-3B LoRA) | 2 | 79.83% ± 5.80% | — | — |
