# Benchmark — Extensões Experimentais (AUC e Revocação)

| Categoria | Experimento | Seed | Val AUC / Revoc. | Test Limpo AUC / Revoc. | Test-Hard AUC / Revoc. | Celeb-DF Víd. AUC / Revoc. | DF-40 P1 AUC / Revoc. |
| :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: |
| Graphs / Metric Learning | `graph_gat` | 42 | 99.45% / 96.74% | 91.81% / 73.36% | — / — | — / — | — / — |
| Graphs / Metric Learning | `metric_supcon` | 42 | 99.52% / 96.61% | 92.09% / 70.57% | — / — | — / — | — / — |
| Reconstruction (CAE Anomaly) | `cae_reconstruction_error` | 123 | 51.71% / 37.18% | — / — | — / — | — / — | — / — |
| Reconstruction (CAE Anomaly) | `cae_reconstruction_error` | 2024 | 51.69% / 43.57% | — / — | — / — | — / — | — / — |
| Reconstruction (CAE Anomaly) | `cae_reconstruction_error` | 2025 | 51.70% / 38.37% | — / — | — / — | — / — | — / — |
| Reconstruction (CAE Anomaly) | `cae_reconstruction_error` | 42 | 51.70% / 42.33% | — / — | — / — | — / — | — / — |
| Reconstruction (CAE Anomaly) | `cae_reconstruction_error` | 7 | 51.63% / 41.53% | — / — | — / — | — / — | — / — |
| Reconstruction (ResNet-18 Recon-Only) | `resnet18_recon_only` | 123 | 70.61% / 63.77% | — / — | — / — | 52.05% / 96.47% | 43.81% / 60.94% |
| Reconstruction (ResNet-18 Recon-Only) | `resnet18_recon_only` | 2024 | 70.81% / 63.95% | — / — | — / — | 56.07% / 99.41% | 43.48% / 64.73% |
| Reconstruction (ResNet-18 Recon-Only) | `resnet18_recon_only` | 2025 | 70.85% / 63.97% | — / — | — / — | 53.71% / 98.53% | 43.27% / 59.30% |
| Reconstruction (ResNet-18 Recon-Only) | `resnet18_recon_only` | 42 | 70.34% / 63.69% | — / — | — / — | 52.95% / 97.94% | 45.06% / 65.50% |
| Reconstruction (ResNet-18 Recon-Only) | `resnet18_recon_only` | 7 | 70.57% / 62.74% | — / — | — / — | 55.71% / 98.53% | 45.88% / 62.76% |
| Self-Blended Images (SBI) | `sbi_synthetic_fakes` | 123 | 81.53% / 64.97% | — / — | — / — | — / — | — / — |
| Self-Blended Images (SBI) | `sbi_synthetic_fakes` | 2024 | 80.13% / 62.93% | — / — | — / — | — / — | — / — |
| Self-Blended Images (SBI) | `sbi_synthetic_fakes` | 2025 | 80.61% / 65.08% | — / — | — / — | — / — | — / — |
| Self-Blended Images (SBI) | `sbi_synthetic_fakes` | 42 | 82.85% / 67.88% | — / — | — / — | — / — | — / — |
| Self-Blended Images (SBI) | `sbi_synthetic_fakes` | 7 | 79.79% / 60.85% | — / — | — / — | — / — | — / — |
| VLM (SmolVLM LoRA) | `vlm_smol_seed_123` | 123 | 67.97% / 87.50% | — / — | — / — | — / — | — / — |
| VLM (SmolVLM LoRA) | `vlm_smol_seed_2024` | 2024 | 78.91% / 87.50% | — / — | — / — | — / — | — / — |
| VLM (SmolVLM LoRA) | `vlm_smol_seed_2025` | 2025 | 53.91% / 62.50% | — / — | — / — | — / — | — / — |
| VLM (SmolVLM LoRA) | `vlm_smol_seed_42` | 42 | 65.62% / 100.00% | — / — | — / — | — / — | — / — |
| VLM (SmolVLM LoRA) | `vlm_smol_seed_7` | 7 | 90.62% / 100.00% | — / — | — / — | — / — | — / — |
| VLM (Qwen2.5-VL-3B LoRA) | `qwen3b_lora_seed_123` | 123 | 83.94% / 90.62% | — / — | — / — | — / — | — / — |
| VLM (Qwen2.5-VL-3B LoRA) | `qwen3b_lora_seed_42` | 42 | 75.73% / 65.62% | — / — | — / — | — / — | — / — |
| MoE Preliminar (ssd2) | `moe_frequency_concat_frequency_scratch_robust` | 42 | 77.53% / 59.62% | 67.78% / 48.15% | 57.18% / 43.48% | — / — | — / — |
