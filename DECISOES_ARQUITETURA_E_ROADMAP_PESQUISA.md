# Decisões Arquiteturais, Metodológicas e Roadmap de Pesquisa (5 Sementes)

> **Última atualização:** 2026-12-10 | **Branch:** `feat/moe-multidomain-scratch`  
> **Documentos relacionados:** [CATALOGO_COMPLETO_EXPERIMENTOS_E_RESULTADOS.md](CATALOGO_COMPLETO_EXPERIMENTOS_E_RESULTADOS.md) · [AUDITORIA_E_REVOCACAO_COMPLETA.md](AUDITORIA_E_REVOCACAO_COMPLETA.md) · [tables/eficiencia_parametros_fusao_lateral.md](tables/eficiencia_parametros_fusao_lateral.md) · [tables/tabela_consolidada_fusao_lateral_5seeds.md](tables/tabela_consolidada_fusao_lateral_5seeds.md)

Este documento registra todas as **explicações técnicas, decisões arquiteturais, correções forenses e prioridades de execução** tomadas para levar o benchmark do TCC/pesquisa ao nível de reprodutibilidade científica para publicação.

---

## 1. Arquitetura da Fusão Lateral (`Zero-Conv`, `FiLM` e `Multi-Branch`)

Implementação: [`src/models/lateral_fusion.py`](src/models/lateral_fusion.py) e [`src/models/multibranch_lateral.py`](src/models/multibranch_lateral.py).

### 1.1 Princípio central: Preservação exata do backbone congelado na Epoch 0
- O backbone principal (`DINOv3 ConvNeXt-Base`, `CLIP ViT-B/16` ou `ResNet-18`, carregado do checkpoint `finetune_robust` da mesma semente) permanece **100% congelado** em modo `eval()`.
- Apenas o **ramo auxiliar lateral** (~0,7% a 1,9% dos parâmetros) + cabeça linear (1k–4k parâmetros) são treinados por **8 épocas** (`batch_size=64`, `aux_lr=5e-4`, `head_lr=1e-4`, `aux_dropout=0.10` no single-branch e `0.15` no multi-branch).
- Na **Epoch 0**, antes de qualquer atualização de gradiente, a rede com fusão lateral é **matematicamente idêntica** ao baseline congelado (verificado automaticamente em log como `Epoch 00 (Controle RGB†)`).

### 1.2 O codificador auxiliar (`AuxSideEncoder`) — não é uma mini-ViT por camada
Uma dúvida frequente esclarecida na arquitetura:
- **Não** existe uma mini-ViT nem 4 CNNs separadas por camada.
- Usamos **uma única mini-CNN piramidal compartilhada** (`AuxSideEncoder`) de **4 estágios** que processa o mapa forense (`SRM`, `FFT Magnitude`, `FFT High-Pass`, `FFT Phase`, `Fourier-All+SRM` ou `RGB`) e produz 4 mapas hierárquicos:
  - **Estágio 0:** `Conv2d(in_ch → c0, k=4, s=4)` + `GroupNorm` + `GELU` + `DWConvResBlock(c0)` → resolução **`56×56`**
  - **Estágio 1:** `Conv2d(c0 → c1, k=2, s=2)` + `GroupNorm` + `GELU` + `DWConvResBlock(c1)` → resolução **`28×28`**
  - **Estágio 2:** `Conv2d(c1 → c2, k=2, s=2)` + `GroupNorm` + `GELU` + `DWConvResBlock(c2)` → resolução **`14×14`**
  - **Estágio 3:** `Conv2d(c2 → c3, k=2, s=2)` + `GroupNorm` + `GELU` + `DWConvResBlock(c3)` → resolução **`7×7`**
- Larguras (`stage_dims`):
  - **Single-branch (`Zero-Conv` / `FiLM`):** `(32, 64, 128, 256)` canais.
  - **Multi-Branch Desacoplado (`MB2 / MB3 / MB4`):** `(24, 48, 96, 192)` canais por ramo independente.

### 1.3 `Zero-Conv` vs. `FiLM` — tipo exato e pontos de injeção
`Zero-Conv` e `FiLM` são **mecanismos mutuamente exclusivos** (escolhidos via `--fusion_mode zero_conv|film`), ambos aplicados nos **4 estágios/camadas** do backbone:

| Mecanismo | Formulação Exata | Onde é injetado (4 pontos) | Inicialização (Epoch 0) |
| :--- | :--- | :--- | :--- |
| **`ZeroConvInjector`** *(DINOv3 / ResNet)* | `h' = h + Conv1x1(s_side)` (injeção **aditiva espacial 2D** ponto-a-ponto) | Estágios `[0, 1, 2, 3]` (`56×56, 28×28, 14×14, 7×7`) | `W = 0, b = 0` ⇒ `Δ = 0` |
| **`ZeroConvViTInjector`** *(CLIP ViT-B/16)* | `patch_Δ = Conv1x1(resize_14x14(s_side))` + `cls_Δ = Linear(GAP(s_side))`; `h' = h + [cls_Δ; patch_Δ]` | Blocos Transformer **`(2, 5, 8, 11)`** no single-branch e **`(2, 5, 8, 10)`** no Multi-Branch* | `W = 0, b = 0` em `patch_proj` e `cls_proj` ⇒ `Δ = 0` |
| **`FiLMModulator` / `FiLMViTModulator`** | **Channel-wise Global Affine FiLM residual limitado por `tanh`:**<br>`(raw_γ, β) = MLP(GAP(s_side))` (`side_dim → side_dim → GELU → 2·main_dim`)<br>`Δγ = 0.5 · tanh(raw_γ)`<br>`h' = (1 + Δγ) · h + β` | Mesmos **4 estágios** (DINOv3/ResNet) ou blocos **`(2, 5, 8, 11)`** (CLIP) | Última `Linear` da MLP com `W = 0, b = 0` ⇒ `Δγ = 0, β = 0` ⇒ `h' ≡ h` |

> **Nota arquitetural importante sobre CLIP `TAP_LAYERS`:** no single-branch (`LateralFusionCLIP`), o tap final está na camada `11` (última camada); como apenas o token `[CLS]` segue para o classificador após a camada 11, os patches espaciais injetados na camada 11 não recebem gradiente (por isso `stage_3` aparece com razão `r ≈ 0` nos diagnósticos). No `MultiBranchLateralCLIP`, os taps foram ajustados para **`(2, 5, 8, 10)`**, garantindo que até o estágio 3 passe pela autoatenção da camada 11 antes do pooling do `[CLS]`.

### 1.4 Por que Multi-Branch Desacoplado e Direção Inversa?
- **Multi-Branch Zero-Conv Desacoplado (`MB2 / MB3 / MB4`):** empilhar modalidades de coordenadas incompatíveis — SRM no domínio espacial `(x, y)` e FFT no domínio de frequências `(u, v)` — na entrada de uma única CNN gera interferência destrutiva. No Multi-Branch, cada domínio tem seu próprio `AuxSideEncoder` + `Zero-Conv` independente: `h'_i = h_i + Σ_b ZeroConv^(b)_i(s^(b)_i)` com `branch_dropout = 0.15`.
- **Direção Inversa (`SRM/Freq` congelado + `RGB` via Zero-Conv):** testa se o ganho vem da fusão simétrica ou se existe **assimetria de direção** (confirmada experimentalmente: manter **RGB congelado** e injetar pistas forenses supera com folga o inverso).

---

## 2. Eficiência de Parâmetros e Custo de Armazenamento

Fonte completa gerada automaticamente por [`scripts/export_lateral_5seeds_and_params.py`](scripts/export_lateral_5seeds_and_params.py): [`tables/eficiencia_parametros_fusao_lateral.md`](tables/eficiencia_parametros_fusao_lateral.md).

| Backbone Base (Congelado) | Mecanismo Lateral | Base (M) | **+Params Novos** | **% sobre Base** | Peso Salvo (`best.pth`) | Melhor Resultado Observado (Média 5 Benchmarks) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **DINOv3 ConvNeXt-B RGB†** | Zero-Conv (1 ramo) | 87,57M | +0,617M (617k) | **+0,70%** | 2,4 MB | `fft_highpass` (s42): **78,51%** (**+2,43 pp**) |
| **DINOv3 ConvNeXt-B RGB†** | FiLM (1 ramo) | 87,57M | +1,054M (1,05M) | **+1,20%** | 4,0 MB | `fft_highpass` (s42): **78,14%** (**+2,06 pp**) |
| **DINOv3 ConvNeXt-B RGB†** | Multi-Branch MB2 / MB3 / MB4 | 87,57M | +0,830M / +1,244M / +1,659M | **+0,95% / +1,42% / +1,89%** | 3,2–6,4 MB | `mb2_hp_srm` (s42): **77,92%** (**+1,84 pp**) |
| **CLIP ViT-B/16 RGB†** | Zero-Conv (1 ramo) | 85,80M | +1,010M (1,01M) | **+1,18%** | 3,9 MB | `fft_mag` (**5/5 seeds**): **80,87 ± 1,39%** (**+1,43 pp**) |
| **CLIP ViT-B/16 RGB†** | FiLM (1 ramo) | 85,80M | +1,098M (1,10M) | **+1,28%** | 4,2 MB | `fft_highpass` (**5/5 seeds**): **80,34 ± 0,55%** (**+0,90 pp**) |
| **CLIP ViT-B/16 RGB†** | Multi-Branch MB2 / MB3 / MB4 | 85,80M | +1,422M / +2,133M / +2,843M | **+1,66% / +2,49% / +3,31%** | — | *Na fila SLURM (5 seeds)* |
| **DINOv3 Freq/SRM† (Inverso)** | Zero-Conv RGB (1 ramo) | 87,57M | +0,618M (618k) | **+0,71%** | 2,4 MB | `fft_mag+rgb` (s42): **65,46%** (**+8,14 pp**) |
| **ResNet-18 SRM† (Inverso)** | Zero-Conv RGB (1 ramo) | 11,18M | +0,443M (443k) | **+3,96%** | 1,7 MB | `srm+rgb` (s42): **71,73%** (-0,10 pp) |
| *Referência: Ensemble Top-2* | *DINOv3 + CLIP completos* | *87,57M* | *+85,80M* | ***+97,98%*** | *~660 MB* | *2× FLOPs / 2× memória em inferência* |

- **Decisão de armazenamento:** como `best.pth` salva apenas o `trainable_state_dict` (1,7–6,4 MB/seed), toda a campanha de 140 runs de Fusão Lateral consome **< 0,7 GB** em disco. Monitoramento do disco raiz (`/` com 27 GB livres, 97% ocupado, vs. `/media/ssd2` com 297 GB livres): caso sejam feitos retreinos de modelos completos no futuro, `models/ffpp_trained/` (38 GB) e `models/dino/` (19 GB) podem ser migrados para `/media/ssd2` com symlink.

---

## 3. Decisões Metodológicas e Correções Forenses Aplicadas

1. **Zero subconjuntos de 5.000 imagens no Test-Hard:** todos os resultados em `Test-Hard` foram reavaliados na partição **integral de 181.947 imagens** (`test_d`) em 100% das campanhas (MFFI 316, Fourier Robusto 43, FF++ Cross-Dataset 90, Fusão Lateral 34/34, MoE 10, `df40_trained` 2). Corrigido também o fallback hardcoded `else 5000` em `scripts/train_lateral_fusion.py` e `scripts/train_multibranch_lateral.py`.
2. **Migração definitiva de FP16 para `torch.bfloat16`:** `autocast("cuda")` em FP16 causava overflow (`NaN → 0.5`) em CLIP/ViT (rebaixando CLIP em FF++ de `73,96%` para `58,07%` e corrompendo 17 arquivos do DF-40 P2). Corrigido nos scripts de treino e avaliação.
3. **Correção do bug `config.regime == "finetune"` em todos os 7 arquivos `src/models/*.py`:** alterado para `.startswith("finetune")` / `.startswith("scratch")`, recuperando `xception/none` (`50,02% → 62,15%`) e `xception/srm` (`62,75%`).
4. **Revocação Calibrada (Recall) obrigatória em todas as tabelas:** limiar de Youden da validação aplicado consistentemente em todos os benchmarks (incluindo recálculo de 307 arquivos `outputs_df40.npz` onde o CSV original tinha threshold `0.5`).
5. **Paridade estatística na campanha 5-seeds de Fusão Lateral:** mesmas 5 sementes (`42, 123, 2024, 7, 2025`), mesmos hiperparâmetros da semente 42, e pareamento exato entre cada modelo lateral e seu backbone congelado da **mesma semente**.
6. **Resolução dual-root de checkpoints base:** `resolve_default_checkpoint` ajustado para buscar automaticamente em `/media/ssd2/lucas.ocunha/models-tcc/` e `models/` (local), garantindo 0 checkpoints faltantes para todos os 140 pares `(config, seed)`.

---

## 4. Decisão de Priorização e Roadmap para 5 Sementes

**Diretriz definida em 2026-12-08:** *fechar primeiro 100% de tudo que é treinado no MFFI; só depois atacar as pendências fora do MFFI (`ffpp_trained` e `df40_trained`).*

### 4.1 Campanha 5-Seeds no MFFI (em ordem de execução nas 2× RTX 3090)

| Bloco | Escopo | Status Atual (2026-12-10 14:09) | Restante | Tempo Real Estimado (2 GPUs) |
| :--- | :--- | :--- | :---: | :---: |
| **Bloco 1 — Tier 1** | Fusão Lateral: CLIP RGB† (7 configs: 5 ZC + 2 FiLM) | **35/35 — 100% CONCLUÍDO ✅** | 0 jobs | **Concluído** |
| **Bloco 1 — Tier 2** | Fusão Lateral: DINOv3 RGB† (10 configs: 5 ZC + 5 FiLM) | **21/50** (`dino_zc_hp` **5/5**, `dino_fm_hp` **4/5**, `dino_zc_srm` **3/5**, `dino_fm_phase` **3/5**) | 29 jobs *(rodando)* | **~1,5 dia** |
| **Bloco 1 — Tier 3** | Fusão Lateral: Multi-Branch MB2/MB3/MB4 (3 CLIP + 3 DINO) | 3/30 | 27 jobs *(na fila)* | **~2,2 dias** |
| **Bloco 1 — Tier 4** | Fusão Lateral: Direção Inversa (5 configs Freq/SRM + RGB) | 5/25 | 20 jobs *(na fila)* | **~1,2 dia** |
| **Bloco 2 (MFFI)** | **Só avaliações (0 treinos):** avaliar `dino/srm_only s2024` e `resnet/srm_only s7` (já possuem `best.pth` no `ssd2`) + FF++ das 3 seeds locais + reavaliar os **17 arquivos com `NaN` (FP16)** do DF-40 P2 (incl. 5× `clip_rgb_robust` e 5× `xception_complex`) | Pendente | 0 treinos (só inferência) | **~2 horas** |
| **Bloco 3 (MFFI)** | **Fechar 100% MFFI Principal + Fourier Robusto em 5/5:** `clip/srm_only` (2), `vit/srm_only` (2), `xception/srm_only` (2), `mobilenet/srm_only` (1), `dino/magnitude` em `bfloat16` (`s42, s123` = 2) *(+ opcional `resnet/phase/scratch s2025`)* | Pendente | 9 treinos *(+1 opc.)* | **~16 horas** (~0,7 dia) |
| **Total MFFI Core** | **Blocos 1 + 2 + 3 completos em 5 seeds** | — | **115 jobs + inferências** | **~7,5 a 8 dias** |

- **Itens opcionais MFFI (decisão em aberto):**
  - *Simetria total de CLIP FiLM:* `clip_fm_mag`, `clip_fm_srm`, `clip_fm_phase` (+15 runs ≈ +1 dia).
  - *Bloco 4 — Frentes exploratórias MFFI:* MoE Multidomínio do Zero (`moe_mobilenet_k3..k6` +12, `moe_dino_k3..k6` +17 ≈ +2 dias); Extensões `< 5` seeds (`Graphs GAT` +4, `SupCon` +4, `Qwen2.5-VL-3B` +3, `DTCWT` +8 ≈ +1 dia).

### 4.2 Pendências fora do MFFI (2ª etapa, após MFFI Core)
1. **FF++ → Cross-Dataset (`bfloat16`):** retreinar os **8 runs colapsados em FP16** (`dino/{none,srm,concat,srm_only}` `s42`, `dino/srm_only s2025`, `clip/{none,srm,concat}` `s42`) → ~3–4 horas nas 2 GPUs.
2. **DF-40 Trained (`df40_trained`):** opcionalmente expandir `dino_srm` e `resnet_srm` de 1/5 para 5/5 (+8 runs) → ~4 horas nas 2 GPUs.

### 4.3 Checklist de Reprodutibilidade para Publicação (etapa final de empacotamento)
- [ ] Consolidar tabelas finais 5-seeds com testes pareados (Wilcoxon / t-test pareado + IC 95%) após conclusão dos Blocos 1–3.
- [ ] Eliminar paths absolutos hardcoded (`/media/ssd2/...`, `/home/lucas.ocunha/...`) via variáveis de ambiente (`TCC_DATA_ROOT`, `TCC_DATASET_ROOT`, `TCC_MODELS_ROOT`) e versionar manifests relativos dos datasets.
- [ ] Adicionar `LICENSE`, `CITATION.cff` e tabela de hashes SHA-256 dos manifests.
- [ ] Sincronizar [`paper/TCC_versao_final.tex`](paper/TCC_versao_final.tex) com os números finais auditados (AUC + Revocação + Test-Hard 182k + Fusão Lateral 5 seeds + Eficiência de Parâmetros).
- [ ] Publicar pesos treináveis (especialmente os checkpoints portáteis de 2–6 MB da Fusão Lateral e os campeões MFFI) no Hugging Face Hub e realizar merge de `feat/moe-multidomain-scratch` em `main`.
