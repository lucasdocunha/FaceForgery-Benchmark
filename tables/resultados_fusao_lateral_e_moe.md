# Detalhamento Técnico e Resultados Experimentais: Fusão Multidomínio (MoE, Zero-Conv, FiLM e Multi-Branch)

Este documento consolida todos os **34 experimentos** realizados na etapa de investigação de fusão multidomínio (domínio espacial RGB + domínios espectrais de Fourier + resíduos SRM) sobre o protocolo robusto do TCC:
- **10 experimentos de Mixture of Experts (MoE) do zero** (evidência experimental negativa + diagnóstico de *routing collapse*).
- **24 experimentos de Fusão Lateral sobre backbones congelados (`seed 42`)**:
  - **10** sobre `DINOv3 ConvNeXt-Base RGB†` (`5 Zero-Conv` + `5 FiLM`)
  - **6** sobre `CLIP ViT-B/16 RGB†` (`5 Zero-Conv` + `1 FiLM`)
  - **5** na **Direção Inversa** (`ResNet-18 SRM-only†`, `DINOv3 SRM-only†`, `DINOv3 Magnitude`, `DINOv3 High-Pass`, `DINOv3 SRM+FreqAll†` congelados + `RGB` via `Zero-Conv`)
  - **3** de **Multi-Branch Zero-Conv Desacoplado** (`2`, `3` e `4` ramos paralelos independentes sobre `DINOv3 RGB†`)

Dados tabulares completos em [`resultados_fusao_lateral_e_moe.csv`](./resultados_fusao_lateral_e_moe.csv) e tabela LaTeX em [`results/tables/fusao_lateral_e_moe.tex`](../results/tables/fusao_lateral_e_moe.tex).

---

## 1. Arquitetura e Fundamento Matemático

### 1.1 Por que o MoE treinado do zero e o Early Fusion falharam
1. **Early Fusion (`RGB+Freq`, `RGB+SRM`)**: alterar o número de canais da primeira camada de um backbone pré-treinado corrompe os filtros de baixo nível aprendidos em larga escala.
2. **MoE Multidomínio do zero (`scratch_robust`)**: treinar especialistas separados sem o pré-treino de fundação (`DINOv3`/`CLIP`) derruba o teto de AUC em ~13–17 p.p., além de sofrer **colapso de roteamento (*modality laziness*)**: nos arquivos `routing_weights.json`, 92%–99% do peso do `MobileNet MoE-6` colapsou em `RGB+SRM` (`mag`, `phase`, `edge` < 0.8%) e 70%–89% do `DINO MoE-4` colapsou em `RGB`, sem adaptação entre `Test Limpo` e `Test-Hard`.

### 1.2 Injeção Lateral com *Zero-Convolution* (`Zero-Conv`, estilo ControlNet)
Mantém o backbone `RGB†` pré-treinado **100% congelado** (`requires_grad=False`, `eval()` permanente) e acopla um codificador auxiliar leve (`AuxSideEncoder`, ~0.62M–1.01M parâmetros treináveis, `< 1.2%` do modelo) que extrai mapas em 4 escalas espaciais (`56×56`, `28×28`, `14×14`, `7×7`). A ponte residual em cada estágio é uma convolução `1×1` inicializada **estritamente em zero** ($W^0=0, b^0=0$):

$$h'_i = h_i + \mathcal{Z}_i(s_i), \qquad \mathcal{Z}_i(s_i) = W_i * s_i + b_i$$

- **Identidade exata na Epoch 0**: $\mathcal{Z}_i(s_i) \equiv 0 \implies h'_i \equiv h_i$, validada empiricamente (`Val AUC Ep0 = 99.2609%` vs `99.2610%` do `DINOv3 RGB†` e `98.5196%` exato no `CLIP RGB†`).
- **Não há morte de gradiente**: no passo 1, $\frac{\partial \mathcal{L}}{\partial W_i} = \frac{\partial \mathcal{L}}{\partial y} s_i^\top \neq 0$ (pois o `AuxSideEncoder` usa inicialização normal); a partir do passo 2, $W_i^{(1)} \neq 0$ e o gradiente flui livremente por toda a rede auxiliar apenas na direção que corrige os erros residuais do backbone congelado.
- **No `CLIP ViT-B/16`**: injeção em 4 camadas intermediárias (`[2, 5, 8, 11]` no ramo único; `[2, 5, 8, 10]` no Multi-Branch) sobre os 196 tokens espaciais (`14×14`) + projeção linear zerada no token `CLS`.
- **Extração vetorial em GPU** (`src/forensics/gpu_aux_transforms.py`): `torch.fft.fft2` + `SRMConv2d` executam em batch diretamente na GPU sobre o tensor aumentado, acelerando o treino em ~4× com equivalência numérica validada via testes unitários (`tests/test_lateral_fusion.py`).

### 1.3 Modulação Condicional *FiLM* (*Feature-wise Linear Modulation*)
Em vez de somar um mapa espacial novo, o ramo auxiliar gera vetores por canal $(\Delta\gamma_i, \beta_i)$ com a última camada linear inicializada em zero:

$$h'_i = \bigl(1 + 0{,}5 \cdot \tanh(\Delta\gamma_i)\bigr) \odot h_i + \beta_i$$

A inicialização em zero preserva a identidade exata na Epoch 0, enquanto o limitador `0.5 * tanh` restringe o ganho multiplicativo a $[0{,}5, 1{,}5]$ para estabilidade fora de distribuição (`Test-Hard` e `DF-40`).

### 1.4 Multi-Branch Zero-Conv Desacoplado
Separa modalidades de coordenadas incompatíveis (`SRM` espacial $(x,y)$ vs `FFT` espectral $(u,v)$) em ramos paralelos com codificadores próprios e *branch dropout* independente (`p=0.15`):

$$h'_i = h_i + \sum_{b \in B} \mathcal{Z}^{(b)}_i\bigl(s^{(b)}_i\bigr)$$

```mermaid
flowchart LR
    IMG["Imagem RGB (224x224)"] --> EXT["GPUForensicExtractor (torch.fft + SRM)"]
    EXT --> BASE["Entrada Base (RGB† ou Freq/SRM)"]
    EXT --> AUX["Entrada(s) Auxiliar(es)"]
    BASE --> BB["Backbone Congelado (CLIP ViT-B/16 · DINOv3 · ResNet-18)"]
    AUX --> SIDE["AuxSideEncoder (0.6M–1.6M params treináveis)"]
    SIDE -. "Zero-Conv / FiLM (init = identidade)" .-> BB
    BB --> CLS["Cabeça Classificadora (LR=1e-4)"]
```

---

## 2. Principais Descobertas Científicas

1. **100% de vitória em robustez no Test-Hard integral (`24/24` modelos)**: avaliados sobre todas as **`181.947` imagens** degradadas de `Test-Hard`, **todos os 24 modelos de fusão lateral superaram seus respectivos baselines** (`+0.22` a `+0.79 p.p.` no `CLIP`, `+0.66` a **`+2.05 p.p.`** no `DINOv3`, e `+0.82` a **`+15.28 p.p.`** na direção inversa).
2. **Recorde absoluto do projeto (`CLIP Zero-Conv + FFT Magnitude`, Job `585`)**: com apenas **`1.01M` parâmetros treináveis** (1 época) sobre `CLIP ViT-B/16 RGB†` congelado, superou o baseline em **todos os 5 benchmarks simultaneamente** — atingindo **Média 5 = `82.35%`** (**`+3.64 p.p.`** sobre `CLIP RGB†` e **`+6.24 p.p.`** sobre `DINOv3 RGB†`), com saltos massivos em generalização de vídeo (**`+7.24 p.p.` no Celeb-DF v2 → `72.85%`** e **`+8.10 p.p.` no FF++ c23 → `79.19%`**), além de **`85.28%` no Test-Hard integral** e **`83.05%` no DF-40**. O maior `Test-Hard` absoluto foi de **`CLIP Zero-Conv + Fourier All + SRM`** (**`85.38%`**, `+0.79 p.p.`).
3. **Consistência total no `DINOv3 RGB†`**: **10 de 10 modelos** (`5 Zero-Conv` + `5 FiLM`) superaram o baseline `DINOv3 RGB†` em `Test Limpo`, `Test-Hard` integral e `DF-40` (ganhos de `+1.70` a **`+4.86 p.p.` no DF-40**). O `FiLM` foi sistematicamente superior em robustez (`Test-Hard` integral: **`84.48%–84.82%`**, até **`+2.05 p.p.`**, superando inclusive o baseline `CLIP RGB†` de `84.59%`), enquanto o `Zero-Conv` liderou em `DF-40` (`82.55%` no `High-Pass`) e vídeo cross-dataset (`67.74%` Celeb-DF no `High-Pass`; `66.93%` FF++ no `SRM`, `+4.46 p.p.`).
4. **Assimetria da direção da fusão comprovada**: nos 5 testes da **direção inversa** (backbone `SRM-only` ou `Freq-only` congelado recebendo `RGB` via `Zero-Conv`), a injeção de `RGB` resgata fortemente a robustez de modelos frequenciais (ex.: `DINOv3 Magnitude + RGB` salta **`+15.28 p.p.`** no `Test-Hard` integral e `+16.54 p.p.` no `Celeb-DF`; `ResNet-18 SRM-only† + RGB` ganha `+0.82 p.p.` no `Test-Hard` integral), mas o teto final (`63.24%–72.62%` Média 5) permanece **10 a 19 p.p. abaixo** da direção direta (`RGB†` congelado + frequência auxiliar). O backbone principal precisa fornecer o espaço semântico robusto pré-treinado.
5. **Menos é mais (1 ramo enxuto > 3–4 ramos paralelos)**: no `DINOv3 Multi-Branch`, separar 2 ramos (`MB2: HP + SRM`) elevou o `Test-Hard` integral dos Zero-Conv para **`84.61%`** (`+1.85 p.p.`), mas escalar para 3–4 ramos (`MB3`, `MB4`) aumentou a redundância (`fft_mag` dominou com `r≈1.8`) e reduziu a generalização no `DF-40` frente ao ramo único enxuto (`FFT High-Pass` `82.55%`).

---

## 3. Resultados Completos — Fusão Lateral (`seed 42`)

> *Nota de protocolo*: **Todos os 5 benchmarks** dos 24 modelos de fusão lateral são avaliados sobre os **splits integrais** idênticos aos baselines: `Test Limpo` (`181.947` imgs), `Test-Hard` (`test_d`, **`181.947` imgs** com predições salvas em `predictions_test_d.csv`), `DF-40` (`11.146` imgs), `Celeb-DF v2` (vídeo) e `FaceForensics++ c23` (vídeo). Apenas o baseline auxiliar `DINOv3 SRM+FreqAll†` e os experimentos MoE do zero usam o subconjunto de `5.000` imagens em `Test-Hard`.

### 3.1 CLIP ViT-B/16 RGB† Congelado — Zero-Conv e FiLM

| Job | Modelo | Params | Ep | Test Limpo | Test-Hard (`182k`) | Gap ($\Delta$) | DF-40 | Celeb-DF V. | FF++ V. | **Média 5** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Base* | *CLIP ViT-B/16 RGB† (sem fusão)* | *—* | *—* | *90.66%* | *84.59%* | *6.07%* | *81.60%* | *65.61%* | *71.08%* | *78.71%* |
| `585` | **CLIP Zero-Conv + FFT Magnitude** | 1.01M | 1 | 91.40% (+0.74) | 85.28% (+0.69) | 6.12% (+0.05) | 83.05% (+1.45) | 72.85% (+7.24) | 79.19% (+8.10) | **82.35%** |
| `594` | **CLIP FiLM + FFT High-Pass** | 1.10M | 3 | 91.32% (+0.66) | 84.81% (+0.22) | 6.51% (+0.44) | 81.24% (-0.36) | 69.45% (+3.84) | 77.66% (+6.58) | **80.90%** |
| `587` | **CLIP Zero-Conv + SRM Only** | 1.01M | 3 | 91.28% (+0.62) | 84.89% (+0.30) | 6.39% (+0.32) | 79.90% (-1.70) | 70.31% (+4.70) | 77.57% (+6.48) | **80.79%** |
| `583` | **CLIP Zero-Conv + Fourier All + SRM** | 1.01M | 8 | 92.04% (+1.38) | 85.38% (+0.79) | 6.66% (+0.59) | 80.02% (-1.58) | 66.27% (+0.66) | 75.21% (+4.13) | **79.79%** |
| `586` | **CLIP Zero-Conv + FFT Phase** | 1.01M | 8 | 91.46% (+0.80) | 84.82% (+0.23) | 6.63% (+0.56) | 80.74% (-0.86) | 67.21% (+1.60) | 74.16% (+3.07) | **79.68%** |
| `584` | **CLIP Zero-Conv + FFT High-Pass** | 1.01M | 7 | 91.80% (+1.14) | 85.03% (+0.44) | 6.77% (+0.70) | 79.06% (-2.54) | 65.45% (-0.16) | 74.01% (+2.93) | **79.07%** |

### 3.2 DINOv3 ConvNeXt-Base RGB† Congelado — Zero-Conv (5 variações)

| Job | Modelo | Params | Ep | Test Limpo | Test-Hard (`182k`) | Gap ($\Delta$) | DF-40 | Celeb-DF V. | FF++ V. | **Média 5** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Base* | *DINOv3 RGB† (sem fusão)* | *—* | *—* | *91.74%* | *82.77%* | *8.98%* | *77.68%* | *65.87%* | *62.47%* | *76.11%* |
| `536` | **DINOv3 Zero-Conv + FFT High-Pass** | 0.62M | 4 | 92.78% (+1.03) | 84.05% (+1.28) | 8.73% (-0.25) | 82.55% (+4.86) | 67.74% (+1.88) | 65.44% (+2.97) | **78.51%** |
| `537` | **DINOv3 Zero-Conv + SRM Only** | 0.62M | 1 | 92.25% (+0.51) | 83.91% (+1.14) | 8.35% (-0.63) | 81.41% (+3.73) | 65.98% (+0.12) | 66.93% (+4.46) | **78.10%** |
| `534` | **DINOv3 Zero-Conv + FFT Magnitude** | 0.62M | 1 | 92.47% (+0.73) | 84.30% (+1.53) | 8.17% (-0.81) | 80.26% (+2.58) | 66.64% (+0.77) | 65.56% (+3.08) | **77.85%** |
| `533` | **DINOv3 Zero-Conv + Fourier All + SRM** | 0.62M | 7 | 92.47% (+0.73) | 84.25% (+1.49) | 8.22% (-0.76) | 82.40% (+4.71) | 65.11% (-0.76) | 63.74% (+1.27) | **77.59%** |
| `535` | **DINOv3 Zero-Conv + FFT Phase** | 0.62M | 1 | 92.01% (+0.27) | 84.36% (+1.59) | 7.65% (-1.33) | 79.38% (+1.70) | 66.92% (+1.05) | 65.25% (+2.77) | **77.58%** |

### 3.3 DINOv3 ConvNeXt-Base RGB† Congelado — FiLM (5 variações)

| Job | Modelo | Params | Ep | Test Limpo | Test-Hard (`182k`) | Gap ($\Delta$) | DF-40 | Celeb-DF V. | FF++ V. | **Média 5** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Base* | *DINOv3 RGB† (sem fusão)* | *—* | *—* | *91.74%* | *82.77%* | *8.98%* | *77.68%* | *65.87%* | *62.47%* | *76.11%* |
| `541` | **DINOv3 FiLM + FFT High-Pass** | 1.06M | 4 | 92.69% (+0.95) | 84.69% (+1.92) | 8.01% (-0.97) | 82.37% (+4.68) | 66.60% (+0.74) | 64.35% (+1.87) | **78.14%** |
| `540` | **DINOv3 FiLM + FFT Phase** | 1.06M | 4 | 92.63% (+0.89) | 84.82% (+2.05) | 7.81% (-1.17) | 81.83% (+4.15) | 65.95% (+0.08) | 64.20% (+1.73) | **77.89%** |
| `538` | **DINOv3 FiLM + Fourier All + SRM** | 1.06M | 2 | 92.69% (+0.95) | 84.75% (+1.98) | 7.94% (-1.04) | 81.98% (+4.30) | 66.10% (+0.23) | 63.48% (+1.00) | **77.80%** |
| `539` | **DINOv3 FiLM + FFT Magnitude** | 1.06M | 3 | 92.26% (+0.51) | 84.51% (+1.74) | 7.75% (-1.23) | 81.67% (+3.99) | 63.93% (-1.93) | 62.72% (+0.25) | **77.02%** |
| `542` | **DINOv3 FiLM + SRM Only** | 1.06M | 2 | 92.56% (+0.82) | 84.48% (+1.71) | 8.09% (-0.89) | 79.66% (+1.98) | 63.30% (-2.57) | 62.40% (-0.07) | **76.48%** |

### 3.4 DINOv3 ConvNeXt-Base RGB† Congelado — Multi-Branch Zero-Conv Desacoplado

| Job | Modelo | Params | Ep | Test Limpo | Test-Hard (`182k`) | Gap ($\Delta$) | DF-40 | Celeb-DF V. | FF++ V. | **Média 5** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Base* | *DINOv3 RGB† (sem fusão)* | *—* | *—* | *91.74%* | *82.77%* | *8.98%* | *77.68%* | *65.87%* | *62.47%* | *76.11%* |
| `596` | **DINOv3 MB2: High-Pass + SRM** | 0.83M | 5 | 92.72% (+0.98) | 84.61% (+1.85) | 8.11% (-0.87) | 80.30% (+2.62) | 66.60% (+0.74) | 65.36% (+2.89) | **77.92%** |
| `600` | **DINOv3 MB4: 4 ramos separados** | 1.66M | 3 | 91.72% (-0.02) | 83.67% (+0.90) | 8.05% (-0.93) | 78.50% (+0.82) | 65.85% (-0.02) | 66.83% (+4.36) | **77.31%** |
| `598` | **DINOv3 MB3: Mag + High-Pass + SRM** | 1.25M | 5 | 91.86% (+0.12) | 83.43% (+0.66) | 8.43% (-0.55) | 80.89% (+3.21) | 64.39% (-1.47) | 62.09% (-0.39) | **76.53%** |

### 3.5 Direção Inversa — Melhores Backbones `SRM-only` e `Freq-only` Congelados + `RGB` via Zero-Conv

| Job | Modelo (Backbone Congelado + `RGB` Zero-Conv) | Params | Ep | Test Limpo | Test-Hard (`182k`) | Gap ($\Delta$) | DF-40 | Celeb-DF V. | FF++ V. | **Média 5** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `589` | **DINOv3 SRM-only† + RGB (Zero-Conv)** | 0.62M | 8 | 82.04% (+1.92) | 73.42% (+1.78) | 8.62% (+0.14) | 62.73% (-0.35) | 75.89% (-2.42) | 69.04% (+0.28) | **72.62%** |
| `588` | **ResNet-18 SRM-only† + RGB (Zero-Conv)** | 0.44M | 5 | 82.30% (+0.98) | 73.04% (+0.82) | 9.26% (+0.16) | 66.86% (+2.62) | 68.74% (-4.08) | 67.71% (-0.89) | **71.73%** |
| `591` | **DINOv3 High-Pass + RGB (Zero-Conv)** | 0.62M | 7 | 74.56% (-0.36) | 68.18% (+14.70) | 6.37% (-15.06) | 54.18% (+2.45) | 63.45% (+7.37) | 67.52% (+8.33) | **65.58%** |
| `590` | **DINOv3 Magnitude + RGB (Zero-Conv)** | 0.62M | 8 | 73.36% (-2.89) | 68.85% (+15.28) | 4.51% (-18.16) | 50.55% (+1.99) | 66.93% (+16.54) | 67.60% (+9.45) | **65.46%** |
| `592` | **DINOv3 SRM+FreqAll† + RGB (Zero-Conv)** | 0.62M | 2 | 70.14% (+1.95) | 61.03% (+2.71) | 9.11% (-0.75) | 53.82% (+3.14) | 66.11% (+0.43) | 65.07% | **63.24%** |

---

## 4. Diagnóstico Interno de Injeção e Modulação por Estágio

Os logs `fusion_diagnostics.json` medem a amplitude relativa real do sinal auxiliar em cada profundidade (`stage_0` a `stage_3`) sobre `Test Limpo` e `Test-Hard`:

| Modelo | Estágio 0 | Estágio 1 | Estágio 2 | Estágio 3 | Observação |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CLIP Zero-Conv + FFT Mag (585)** | `r=0.542` | `r=0.224` | `r=0.076` | `r=0.000` | Injeção forte nas camadas rasas (`layer 2/5`), decaindo na camada 8 |
| **DINOv3 Zero-Conv + High-Pass (536)** | `r=0.219` | `r=0.388` | `r=0.575` | `r=0.210` | Injeção equilibrada em todas as 4 escalas (`r = 0.21–0.58`) |
| **DINOv3 FiLM + All+SRM (538)** | `|dg|=0.036, |b|=0.013` | `|dg|=0.052, |b|=0.018` | `|dg|=0.391, |b|=0.588` | `|dg|=0.044, |b|=0.026` | Modulação concentrada no `stage_2` (`14×14`, `|dg|=0.39`) |
| **CLIP FiLM + High-Pass (594)** | `|dg|=0.036, |b|=0.026` | `|dg|=0.036, |b|=0.021` | `|dg|=0.028, |b|=0.020` | `|dg|=0.018, |b|=0.046` | Modulação suave e uniforme em todos os 4 blocos do ViT |

**Nos modelos Multi-Branch do `DINOv3` (`test_clean`)**:
- **MB2 (`HP + SRM`)**: `fft_highpass`: médio `r=0.736` · `srm_only`: médio `r=0.787`
- **MB3 (`Mag + HP + SRM`)**: `fft_mag`: médio `r=1.890` · `fft_highpass`: médio `r=0.273` · `srm_only`: médio `r=0.653`
- **MB4 (`Mag + HP + Phase + SRM`)**: `fft_mag`: médio `r=1.790` · `fft_highpass`: médio `r=0.213` · `fft_phase`: médio `r=0.695` · `srm_only`: médio `r=0.686`

---

## 5. Experimento Negativo de Referência — Mixture of Experts (MoE) do Zero

Foram concluídos **10 treinamentos reais** de MoE multidomínio (`MobileNet MoE-3..6` nas seeds `42, 123` e `DINO MoE-3..4` na seed `123`; excluído o smoke test antigo `moe_dino_k6/seed_42` com `N=4`). Todos ficaram **10–18 p.p. abaixo** dos backbones `RGB†` congelados:

| Modelo MoE (`scratch_robust`) | `n` | Val AUC | Test Limpo | Test-Hard | Gap ($\Delta$) | DF-40 | Celeb-DF V. | FF++ V. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `moe_dino_k3` | 1 | 78.17 *(n=1)* | 72.30 *(n=1)* | 64.46 *(n=1)* | 7.85 *(n=1)* | 58.49 *(n=1)* | 55.08 *(n=1)* | 61.82 *(n=1)* |
| `moe_dino_k4` | 1 | 82.83 *(n=1)* | 75.81 *(n=1)* | 66.99 *(n=1)* | 8.82 *(n=1)* | 60.36 *(n=1)* | 58.76 *(n=1)* | 63.73 *(n=1)* |
| `moe_mobilenet_k3` | 2 | 92.00 ± 0.11 | 78.87 ± 1.41 | 67.00 ± 1.88 | 11.87 ± 0.48 | 56.74 ± 0.37 | 70.49 ± 1.72 | 69.34 ± 1.78 |
| `moe_mobilenet_k4` | 2 | 91.38 ± 1.26 | 79.60 ± 1.60 | 66.93 ± 1.88 | 12.67 ± 0.28 | 61.96 ± 2.56 | 65.87 ± 5.16 | 70.95 ± 1.80 |
| `moe_mobilenet_k5` | 2 | 92.46 ± 1.03 | 79.85 ± 2.13 | 67.63 ± 2.63 | 12.22 ± 0.51 | 66.25 ± 5.81 | 63.02 ± 5.65 | 71.18 ± 1.17 |
| `moe_mobilenet_k6` | 2 | 92.08 ± 1.72 | 79.89 ± 0.31 | 67.27 ± 0.87 | 12.63 ± 1.18 | 68.60 ± 0.68 | 70.16 ± 0.82 | 71.13 ± 2.50 |

### Evidência de *Routing Collapse* (pesos médios no `routing_weights.json`)
- **`moe_mobilenet_k6` (`seed 42`)**: `SRM 59.3%` + `RGB 33.1%` = **92.4%** (`mag 0.45%`, `phase 0.68%`, `edge 0.07%`); em `Test-Hard`: `SRM 57.7%` + `RGB 33.8%` (sem adaptação à degradação).
- **`moe_mobilenet_k6` (`seed 123`)**: `SRM 58.0%` + `RGB 41.2%` = **99.2%** (`mag 0.01%`, `phase 0.05%`, `edge 0.03%`).
- **`moe_dino_k4` (`seed 123`)**: `RGB 72.8%` (`Test Limpo`) / `69.8%` (`Test-Hard`) / `88.9%` (`FF++`), com ramos espectrais abaixo de `10%`.

---

## 6. Reprodutibilidade e Código
- **Extrator GPU (FFT + SRM)**: [`src/forensics/gpu_aux_transforms.py`](../src/forensics/gpu_aux_transforms.py)
- **Fusão Lateral (`Zero-Conv` & `FiLM` para DINOv3, CLIP e ResNet)**: [`src/models/lateral_fusion.py`](../src/models/lateral_fusion.py)
- **Multi-Branch Zero-Conv Desacoplado**: [`src/models/multibranch_lateral.py`](../src/models/multibranch_lateral.py)
- **Scripts de Treino, Avaliação Integral & Slurm**: [`scripts/train_lateral_fusion.py`](../scripts/train_lateral_fusion.py), [`scripts/train_multibranch_lateral.py`](../scripts/train_multibranch_lateral.py), [`scripts/eval_lateral_test_hard_full.py`](../scripts/eval_lateral_test_hard_full.py), [`scripts/slurm_eval_lateral_test_hard.sh`](../scripts/slurm_eval_lateral_test_hard.sh), [`scripts/launch_lateral_campaign.py`](../scripts/launch_lateral_campaign.py), [`scripts/launch_lateral_ablation_campaign.py`](../scripts/launch_lateral_ablation_campaign.py), [`scripts/launch_multibranch_campaign.py`](../scripts/launch_multibranch_campaign.py)
- **Testes Unitários (`21/21` passando)**: [`tests/test_lateral_fusion.py`](../tests/test_lateral_fusion.py) e [`tests/test_multibranch_lateral.py`](../tests/test_multibranch_lateral.py)
