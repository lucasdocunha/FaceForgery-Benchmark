# Retrospectiva Exaustiva de Abordagens e Plano de Implementação para Comparabilidade com a Literatura

Este documento consolida:
1. **Retrospectiva Completa de Tudo o que Foi Feito**: Todas as arquiteturas, representações espaciais, espectrais e de ruído, regimes de treino, bases de dados, protocolos, ensembles, explicabilidade (XAI), ramos experimentais e resultados empíricos obtidos até o momento.
2. **Diagnóstico Científico de Comparabilidade**: Mapeamento do protocolo canônico internacional (FaceForensics++ c23 $\rightarrow$ Celeb-DF v2) e comparação com os principais detectores publicados na literatura.
3. **Plano de Implementação para os Novos Datasets**: Estratégia de integração do FaceForensics++ c23 recém-baixado e expansão da matriz experimental para tornar o benchmark 100% diretamente comparável com o estado da arte.

---

## PARTE 1: Retrospectiva Exaustiva de Tudo o que Foi Realizado

### 1. Visão Geral da Trajetória do Projeto

O projeto evoluiu em três etapas principais:
- **Etapa 1 (Artigo SIBGRAPI 2026)**: *“Benchmarking Spatial, Spectral, and Self-Supervised Cues for Face Forgery Detection under Realistic Degradation”*. Foco em avaliar 6 famílias de modelos em 7 modos de Fourier em 2 regimes (treino do zero vs. fine-tuning com projeção de canais) na base MFFI limpa vs. degradada (*Test-Hard*).
- **Etapa 2 (Expansão do TCC / Pesquisa Avançada)**: Introdução do regime de treinamento robusto com aumento de dados estocástico agressivo (`finetune_robust`), incorporação de resíduos esteganográficos de ruído sensor (SRM com 3 filtros fixos em variantes `RGB+SRM` e `SRM-only`), expansão de sementes (5 sementes estatísticas: 42, 123, 2024, 7, 2025), avaliação *cross-dataset* zero-shot no Celeb-DF v2 (518 vídeos, 15 quadros/vídeo, agregação em nível de vídeo), avaliação em larga escala no DF-40 (650k imagens em 24 geradores sob dois protocolos) e comitês sistemáticos (*ensembles*) divididos em 4 famílias conceituais avaliados com 8 funções de fusão.
- **Etapa 3 (Exploração Experimental Adicional - Branch `research/experimental-extensions`)**: Modelos de Mistura de Peritos (*Mixture of Experts - MoE* espacial e espectral com gating dinâmico), geração e cache de imagens auto-misturadas (*Self-Blended Images - SBI*), modelos de linguagem e visão multimodal (*VLM*) e redes de reconstrução autoencoder para aprendizado de representações de borda.

```mermaid
flowchart TD
    subgraph Fase1["Fase 1: Estudo SIBGRAPI 2026"]
        MFFI_L["MFFI Treino & Val"] --> M1["6 Famílias x 7 Modos Fourier"]
        M1 --> R1["Scratch vs Fine-tuning Convencional"]
        R1 --> E1["Avaliação MFFI Test vs Test-Hard (Test-D)"]
        E1 --> XAI1["XAI: Grad-CAM & Attention Rollout"]
    end

    subgraph Fase2["Fase 2: Expansão do TCC"]
        MFFI_L --> R2["Treinamento Robusto (7 Degradações Online)"]
        R2 --> SRM["Resíduos de Ruído SRM (RGB+SRM & SRM-only)"]
        SRM --> ENS["Ensembles (Top-2 a Top-5, 8 Fusões, 4 Categorias)"]
        ENS --> EV_EXT["Avaliação Cruzada Externa (Zero-Shot)"]
        EV_EXT --> CDF["Celeb-DF v2 (518 vídeos, 7.770 faces)"]
        EV_EXT --> DF40["DF-40 (P1: 11k balanceado / P2: 650k exaustivo)"]
    end

    subgraph Fase3["Fase 3: Pesquisa Experimental"]
        EXP1["Mixture of Experts (MoE Gating)"]
        EXP2["Self-Blended Images (SBI)"]
        EXP3["Multimodal VLM"]
    end

    subgraph Fase4["Fase 4: Nova Etapa (Comparabilidade com a Literatura)"]
        FF["FaceForensics++ c23 (5.000 vídeos baixados)"]
        FF --> CANON_BENCH["Benchmark Canônico: Treino FF++ -> Teste Celeb-DF v2 & DF-40"]
        CANON_BENCH --> DUAL_COMP["Comparação Pareada: Treino FF++ vs Treino MFFI"]
    end

    Fase1 --> Fase2
    Fase2 --> Fase4
```

---

### 2. Famílias de Redes Neurais Investigadas

Foram implementadas, calibradas e avaliadas **6 arquiteturas canônicas**, representativas dos grandes paradigmas de Visão Computacional:

| Família | Arquitetura Concreta | Paradigma Arquitetural | Parâmetros Totais | Parâmetros Treináveis (FT $n=2$) | GFLOPs ($224^2$) | Throughput (FPS na RTX 3090) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **ResNet-18** | ResNet-18 (Torchvision / timm) | CNN residual clássica (blocos residuais) | 11,2 M | 10,5 M (93,9%) | 3,63 | ~4.438 FPS |
| **MobileNetV3** | MobileNetV3-Large | Convoluções separáveis no espaço/canal + SE | 4,2 M | 2,2 M (52,0%) | 0,43 | ~5.480 FPS |
| **Xception** | Xception (timm modificado) | Convoluções separáveis extremas (baseline canônico de deepfakes) | 20,8 M | 3,2 M (15,2%) | 9,10 | ~1.206 FPS |
| **ViT** | ViT-B/16 (ImageNet-21k) | Vision Transformer puro (Self-Attention sem convoluções) | 86,4 M | 14,2 M (16,4%) | 35,13 | ~415 FPS |
| **CLIP** | CLIP ViT-B/16 (OpenAI) | ViT multimodal pré-treinado contrastivamente em 400M pares texto-imagem | 86,4 M | 14,2 M (16,4%) | 35,13 | ~415 FPS |
| **DINOv3** | ConvNeXt-Base (DINOv3 LVD-1689M) | Convoluções modernas 7x7 com destilação auto-supervisionada em 1,68B imagens | 87,6 M | 85,4 M (97,5%) | 30,71 | ~421 FPS |

---

### 3. Representações de Entrada (Espacial, Frequência e Ruído SRM)

Foram concebidas e implementadas **10 representações de entrada**, cobrindo o domínio espacial, espectral (Fourier 2D) e resíduos esteganográficos de ruído de sensor:

#### 3.1. Domínio Espacial Padrão
1. **`none` (RGB Puro)**: 3 canais de cor padronizados, normalizados com as médias e desvios do ImageNet.

#### 3.2. Decomposição Espectral de Fourier 2D (FFT)
Transformada Discreta de Fourier 2D aplicada em cada canal espacial ou na luminância:
2. **`magnitude` (Log-Magnitude)**: $\log(|F(u, v)| + 1)$, normalizado para $[0, 1]$ (1 canal). Focado na distribuição de energia nas frequências.
3. **`phase` (Fase)**: $\text{angle}(F(u, v))$ remapeado para $[0, 1]$ (1 canal). Preserva informação estrutural e alinhamento geométrico.
4. **`complex` (Espectro Complexo)**: Componentes real e imaginária concatenadas $[Re, Im]$ (2 canais).
5. **`concat` (Híbrido RGB + Magnitude)**: Espacial RGB concatenado com o mapa de Log-Magnitude (4 canais).
6. **`frequency_3` (Espectro Passa-Alta)**: Magnitude de Fourier filtrada por máscara radial circular que atenua baixas frequências (3 canais).
7. **`concat_frequency` (Multidomínio Completo)**: Junção de RGB (3ch) + Magnitude (1ch) + Fase (1ch) + Passa-Alta (1ch), totalizando 6 canais.

#### 3.3. Resíduos de Ruído Esteganográfico SRM (Steganographic Rich Models)
Extraídos sobre a luminância $Y$ utilizando três filtros passa-alta fixos de $5 \times 5$:
- **Filtro 1**: Derivada horizontal de 1ª ordem ($D_h$).
- **Filtro 2**: Laplaciano de 2ª ordem ($D_2$).
- **Filtro 3**: Filtro quadrado de 3ª ordem (KV filter).
- Cada resíduo é truncado em $[-3, 3]$ e normalizado por 3.
8. **`RGB+SRM` (Híbrido Espacial + Ruído SRM)**: 3 canais RGB + 3 canais de resíduos SRM (6 canais).
9. **`SRM-only` (Ruído de Sensor Puro)**: Apenas os 3 canais de resíduos SRM (3 canais).

#### 3.4. Mecanismo de Projeção da 1ª Camada (Adaptação de Canais)
Para permitir que backbones pré-treinados em 3 canais aceitem entradas de 1, 2, 4 ou 6 canais sem destruir os pesos convolucionais aprendidos:
$$W_{\text{adapt}} = W_{\text{orig}} \cdot \left(\frac{3}{C_{\text{in}}}\right)$$
replicando ou truncando as fatias de canais conforme necessário (`src/models/_channel_adapt.py`).

---

### 4. Regimes de Treinamento

1. **`scratch` (Do Zero)**:
   - Inicialização aleatória completa de pesos.
   - Otimizador AdamW, taxa de aprendizado $1 \times 10^{-4}$, scheduler `CosineAnnealingLR`, 20 épocas, parada antecipada com paciência de 5 épocas.
2. **`finetune` (Ajuste Fino Convencional)**:
   - Pesos pré-treinados oficiais.
   - Descongelamento dos dois últimos estágios do backbone e cabeçote classificador.
   - Taxas de aprendizado diferenciadas (backbone $2 \times 10^{-5}$, cabeça $2 \times 10^{-4}$).
   - Aumentos leves: corte aleatório, redimensionamento para $224 \times 224$, espelhamento horizontal e ajuste suave de cor (`ColorJitter`).
3. **`finetune_robust` (Treinamento Robusto c/DA)**:
   - Pipeline de aumentos estocásticos pesados aplicados *on-the-fly* a cada imagem de treino para simular o efeito do *Test-Hard*:
     - **Rotação aleatória**: $\pm 30^\circ$ ($p = 0{,}5$)
     - **Contraste**: Fator $0{,}4 - 1{,}8$ ($p = 0{,}5$)
     - **Brilho**: Fator $0{,}5 - 1{,}8$ ($p = 0{,}5$)
     - **Nitidez**: Fator $0{,}2 - 2{,}0$ ($p = 0{,}3$)
     - **Desfoque Gaussiano**: Raio $\sigma \in [0{,}5, 2{,}0]$ ($p = 0{,}3$)
     - **Compressão JPEG**: Qualidade $Q \in [25, 90]$ ($p = 0{,}5$)
     - **Ruído Gaussiano aditivo**: $\sigma \in [0{,}01, 0{,}08]$ ($p = 0{,}5$)
   - Sementes estatísticas avaliadas: 42, 123, 2024, 7 e 2025.

---

### 5. Datasets Utilizados e Avaliados

| Base de Dados | Papel no Projeto | Amostras Totais | Divisão de Dados | Particularidades e Protocolo |
| :--- | :--- | :--- | :--- | :--- |
| **MFFI** *(Multi-Forgery Face Image)* | Base primária de treino e validação | ~853.739 imagens | Treino: 524.429<br>Validação: 147.363<br>Test Limpo: 181.947<br>Test-Hard (Test-D): 181.947 | Mais de 50 geradores. Validação usada para calibrar o limiar de decisão $\tau$ e os pesos dos ensembles. Test-Hard possui compressão pesada, ruído e blur. |
| **Celeb-DF v2** | Avaliação *Cross-Dataset* Zero-Shot | 518 vídeos (7.770 faces recortadas) | 178 vídeos reais (2.670 faces)<br>340 vídeos falsos (5.100 faces) | Protocolo oficial de teste: 15 quadros uniformemente espaçados por vídeo, faces detectadas com Haar Cascade (OpenCV). Agregação por média de probabilidade dos quadros. Métrica: ROC-AUC por vídeo. |
| **DF-40** *(DeepFake-40)* | Avaliação *Cross-Dataset* de Generalização | 40 geradores em 6 categorias | **Protocolo 1**: 6.147 falsas + 4.999 reais (balanceado)<br>**Protocolo 2**: 650.549 falsas (24 técnicas) | Protocolo 1 (não-oficial): permite calcular ROC-AUC. Protocolo 2 (oficial DeepfakeBench): avalia Revocação (%) de fakes usando o limiar calibrado no MFFI. Auditoria revelou 156 quadros reais em `cdf/frames` e arquivo corrompido em `starganv2/real/547.jpg`. |
| **FaceForensics++ c23** | Recém-baixado (5.000 vídeos mp4 em `/media/ssd2/datasets/FaceForensics`) | 1.000 vídeos originais + 4.000 manipulados | 1.000 YouTube originais<br>1.000 Deepfakes<br>1.000 Face2Face<br>1.000 FaceSwap<br>1.000 NeuralTextures | Padrão canônico internacional (compressão HQ H.264 constante c23). Divisão oficial: 720 vídeos treino, 140 validação, 140 teste. |

---

### 6. Estratégias de Comitê (Ensembles) e Explicabilidade (XAI)

#### 6.1. Métodos de Fusão Tardia Avaliados (8 métodos)
- **Médias Simples**: Aritmética, Geométrica, Harmônica.
- **Regras de Decisão**: Máximo (`max`), Voto Majoritário (`voting`).
- **Ponderação por Desempenho**: Média ponderada pela ROC-AUC de validação.
- **Otimização Convexa**: Pesos ótimos via minimização de entropia cruzada (*Cross-Entropy Loss*) na validação com restrição simplex ($\sum w_i = 1, w_i \ge 0$).
- **Metaclassificador (*Stacking*)**: Regressão Logística treinada sobre as probabilidades da validação.

#### 6.2. Categorias Conceituais de Ensembles
- **Espaciais**: Somente modelos RGB robustos (Top-2 a Top-5). Destaque: Top-2 CLIP + DINOv3 (média geométrica) alcançou **0,878 de ROC-AUC** no Test-Hard!
- **Híbridos**: Modelos RGB robustos combinados com variantes RGB+SRM e RGB+Fourier.
- **Frequência / Resíduo Puro**: Modelos SRM-only e Fourier magnitude puro, sem canais RGB. Destaque: Top-3 SRM liderou no Celeb-DF v2 com **0,764 de ROC-AUC por vídeo**.
- **Super-ensembles Cross-Paradigma**: Fusão global entre os melhores de cada domínio.

#### 6.3. Métodos de Explicabilidade Visual (XAI)
- **Grad-CAM**: Conectado à última camada convolucional de CNNs (ResNet-18, MobileNetV3, Xception) e de ConvNeXt (DINOv3).
- **Attention Rollout**: Rastreamento da matriz de autoatenção residual ao longo das 12 camadas de encoders nos Vision Transformers (ViT-B/16 e CLIP).
- **Descoberta Chave**: Modelos auto-supervisionados e transformers focam nos contornos faciais, olhos e junções sintéticas; CNNs convencionais treinadas do zero tendem a sobreajustar a frequências de ruído no fundo (*background*).

---

### 7. Síntese dos Resultados Empíricos Obtidos (Tabelas do TCC)

#### 7.1. Comparação de Regimes no MFFI (Efeito do Treinamento Robusto)
$$\Delta = \text{Test} - \text{Test-Hard} \quad (\text{menor é melhor})$$

| Família | Estudo Anterior (RGB) | | | Finetuning Convencional | | | Finetuning Robusto (c/DA) | | |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | Test | Test-Hard | $\Delta$ | Test | Test-Hard | $\Delta$ | Test | Test-Hard | $\Delta$ |
| **Xception** | **0,884** | 0,609 | 0,275 | 0,773 | 0,630 | 0,143 | 0,755 | 0,685 | 0,070 |
| **ResNet-18** | 0,846 | 0,635 | 0,211 | 0,885 | 0,665 | 0,220 | 0,849 | 0,769 | 0,080 |
| **MobileNetV3** | 0,839 | 0,594 | 0,245 | 0,847 | 0,670 | 0,177 | 0,831 | 0,749 | 0,082 |
| **ViT** | 0,624 | 0,608 | **0,016** | 0,814 | 0,693 | **0,121** | 0,823 | 0,764 | **0,059** |
| **CLIP** | 0,750 | 0,619 | 0,131 | 0,920 | **0,749** | 0,171 | 0,908 | **0,845** | 0,063 |
| **DINOv3** | 0,809 | **0,726** | 0,083 | **0,936** | 0,715 | 0,221 | **0,927** | 0,844 | 0,083 |

#### 7.2. Desempenho Global por Família e Representação
*(Médias de 5 sementes, ROC-AUC em MFFI, DF-40 P1 e Celeb-DF v2; Revocação em % no DF-40 P2)*

- **Melhor Modelo no Geral**: DINOv3 (`RGB+SRM` c/DA) $\rightarrow$ MFFI Test **0,923**, Test-Hard **0,852**, DF-40 P1 **0,808**, DF-40 P2 Revocação **86,6%**, Celeb-DF v2 Vídeo **0,755**.
- **Melhor Modelo em Revocação no DF-40 (650k imagens)**: DINOv3 (`RGB+Freq`) $\rightarrow$ Revocação de **93,4%** (liderando em geradores de Difusão e Face Swap).
- **Melhor Modelo Individual no Celeb-DF v2**: DINOv3 (`SRM-only` c/DA) $\rightarrow$ ROC-AUC de **0,763**.
- **Melhor Ensemble no Test-Hard**: Top-2 Espacial (CLIP + DINOv3) $\rightarrow$ ROC-AUC de **0,878**.
- **Melhor Ensemble no Celeb-DF v2**: Top-3 Sem RGB Puro (DINOv3 SRM + CLIP SRM + ResNet-18 Fourier) $\rightarrow$ ROC-AUC de **0,764**.

---

## PARTE 2: Diagnóstico da Comparabilidade com a Literatura

### 1. Por que o trabalho anterior não era 100% diretamente comparável?

No artigo e no texto do TCC até aqui, **todos os modelos foram treinados exclusivamente na base MFFI**.
Embora o MFFI seja uma base moderna e massiva (50+ geradores, 524k imagens de treino):
1. **O FaceForensics++ c23 é o padrão universal de facto**: 90% dos artigos da literatura (CVPR, ICCV, ECCV, TPAMI) usam o protocolo estabelecido por Rossler et al. (ICCV 2019):
   $$\text{Treino em FF++ c23 (720 vídeos)} \longrightarrow \begin{cases} \text{Teste In-Dataset em FF++ c23 (140 vídeos)} \\ \text{Teste Cross-Dataset Zero-Shot no Celeb-DF v2 (518 vídeos)} \end{cases}$$
2. **Comparação "Maçãs com Laranjas"**:
   - Quando nosso modelo treinado no MFFI é testado no Celeb-DF v2 e obtém AUC $0{,}755 - 0{,}764$, a literatura reporta modelos treinados no FF++ c23 obtendo $0{,}65 - 0{,}90$. Não é possível isolar o que decorre do método/representação (ex: DINOv3, SRM, Fourier) e o que decorre do viés/domínio da base de treino (MFFI vs. FF++).
   - Quando métodos da literatura treinados no FF++ foram avaliados no MFFI (como reportado no artigo do MFFI e sintetizado na Tabela 7 do TCC), eles colapsaram para $0{,}55 - 0{,}77$, justamente por nunca terem visto degradação ou diversidade de geradores durante o treino.
3. **A oportunidade atual**:
   Como o FaceForensics++ c23 foi **completamente baixado** (5.000 vídeos em `/media/ssd2/datasets/FaceForensics`), agora podemos fechar esse elo metodológico e produzir o benchmark definitivo.

### 2. Quadro de Referência da Literatura (Treino em FF++ c23)

| Método | Venue / Ano | Backbone / Pistas | FF++ c23 In-Dataset (AUC / ACC) | Celeb-DF v2 Cross-Dataset (AUC Vídeo) |
| :--- | :---: | :--- | :---: | :---: |
| **Xception (Baseline)** | ICCV 2019 | Depthwise Separable CNN | 99,3% / 95,7% | 65,3% - 65,5% |
| **Face X-Ray** | CVPR 2020 | Detecção de limites de mistura (*blending boundaries*) | 98,5% / 93,2% | 74,8% - 79,5% |
| **SPSL** | ACM MM 2021 | Fase e Magnitude de Fourier | 96,9% / 91,5% | 76,9% |
| **SRM** | CVPR 2021 | Extração de ruído multiescala com filtros de esteganografia | 98,8% / 95,1% | 79,4% |
| **RFM** | CVPR 2021 | Mineração de representações faciais sensíveis a artefatos | 98,8% / 95,7% | 69,8% |
| **Multi-Attentional** | CVPR 2021 | Múltiplas cabeças de atenção espacial e textura | 99,8% / 97,6% | 67,4% |
| **RECCE** | CVPR 2022 | Reconstrução baseada em erro de grafo | 99,3% / 95,0% | 68,7% |
| **SBI (Self-Blended)** | CVPR 2022 | Síntese de pseudofalsificações auto-misturadas | 99,6% / 96,1% | **89,5% - 90,6%** |
| **ReCLIP-SFD** | 2026 | CLIP adaptado com atenção de frequência | 99,1% / 95,2% | 78,4% |
| **UCF-Net** | 2026 | Treino multifonte unificado | 99,4% / 96,5% | 82,1% |

---

## PARTE 3: Plano de Implementação (Novo Benchmark Comparável)

### User Review Required
> [!IMPORTANT]
> **Definição do Roster de Modelos a Treinar no FF++ c23**: Treinar os 126 modelos originais no FF++ demandaria computação desnecessária. A literatura canônica foca na comparação direta de representações chave. Propõe-se um **roster representativo de 8 modelos centrais** (cobrindo os 3 paradigmas arquiteturais: CNN clássica, ViT multimodal e Self-Supervised ConvNeXt, associados às 4 melhores representações: RGB, RGB+SRM, SRM-only e RGB+Fourier).
>
> **Definição da Amostragem de Quadros do FF++**: Para compatibilidade canônica com o padrão da literatura (Rossler et al. / DeepfakeBench), propõe-se extrair **30 quadros uniformemente espaçados por vídeo** (totalizando 21.600 quadros de treino, 4.200 de validação e 4.200 de teste por método), gerando um dataset ágil, balanceado e estatisticamente robusto.

### Open Questions
1. Deseja manter a amostragem de 30 quadros/vídeo do FF++ ou utilizar 50 quadros/vídeo? (30 quadros é o padrão do DeepfakeBench; 270 quadros era o padrão original completo de Rossler et al. que gera >1 milhão de imagens e alto custo de I/O).
2. Na avaliação cruzada, deseja que os modelos treinados no FF++ sejam testados também no DF-40 (Protocolo 1 e 2) e no MFFI Test-Hard, fechando uma matriz simétrica bidirecional? *(Recomendado: Sim, isso viabiliza uma discussão de alto impacto científico inédita: MFFI $\rightarrow$ FF++ vs. FF++ $\rightarrow$ MFFI)*.

---

### Proposed Changes

#### Componente 1: Preprocessamento do FaceForensics++ c23 (`data/ffpp`)

##### [NEW] `scripts/prepare_faceforensics_benchmark.py`
Script para:
1. Obter e sincronizar as partições oficiais (`train.json`, `val.json`, `test.json`) da TUM.
2. Ler os 5.000 vídeos baixados em `/media/ssd2/datasets/FaceForensics`.
3. Extrair os quadros uniformemente espaçados (30 quadros por vídeo).
4. Detectar e recortar a região facial com padding de 30% em $224 \times 224$ pixels (utilizando RetinaFace / OpenCV).
5. Gerar os manifestos canônicos `data/ffpp/train.csv`, `val.csv` e `test.csv` compatíveis com `src/data/data.py`.

```mermaid
flowchart LR
    V["5.000 Vídeos FF++ c23"] --> S["Amostragem Uniforme (30 frames/vid)"]
    S --> D["Detecção Facial & Recorte 224x224"]
    D --> SPLIT["Divisão Oficial TUM (720 / 140 / 140)"]
    SPLIT --> CSV["Manifestos: train.csv, val.csv, test.csv"]
```

---

#### Componente 2: Configurações e Pipeline de Treinamento (`configs/` & `src/pipelines/`)

##### [NEW] `configs/ffpp_base.yaml`
Configuração central de treino para o FaceForensics++:
- Batch size: 32 (ou 64 em dual RTX 3090)
- Épocas: 15 com early stopping (paciência 4)
- Learning rates diferenciados (conforme estabelecido na fase 2)
- Regimes avaliados:
  - Convencional (ajuste fino padrão)
  - Robusto (com as 7 transformações online do TCC)

##### [NEW] `scripts/run_ffpp_benchmark_matrix.py`
Script de orquestração para treinar e avaliar a matriz representativa de modelos no FF++:
- **Modelos**:
  1. `Xception` - `none` (RGB canônico da literatura)
  2. `Xception` - `srm_only` (Ruído puro de sensor)
  3. `Xception` - `srm` (RGB+SRM)
  4. `ResNet-18` - `none` (Baseline convolucional)
  5. `ResNet-18` - `concat` (RGB + Fourier)
  6. `CLIP` - `none` (ViT multimodal)
  7. `DINOv3` - `none` (Self-supervised RGB)
  8. `DINOv3` - `srm` (Melhor modelo geral)

---

#### Componente 3: Avaliação In-Dataset e Cross-Dataset

##### [NEW] `scripts/evaluate_ffpp_and_cross_dataset.py`
Executa a avaliação unificada:
1. **FF++ In-Dataset**:
   - Avaliação por método: Deepfakes, Face2Face, FaceSwap, NeuralTextures e Total.
   - Cálculo de ROC-AUC em nível de frame e nível de vídeo.
   - Cálculo de Acurácia (ACC) e EER (*Equal Error Rate*).
2. **Celeb-DF v2 Cross-Dataset**:
   - Avaliação zero-shot nos 518 vídeos com a agregação idêntica à do TCC.
3. **DF-40 & MFFI Cross-Dataset**:
   - Avaliação zero-shot no DF-40 (P1 e P2) e no MFFI Test-Hard.

---

#### Componente 4: Tabela Comparativa de Artigo / TCC

##### [NEW] `scripts/generate_literature_comparison_tables.py`
Gera tabelas publicáveis em LaTeX e Markdown comparando lado a lado:
- Os detectores clássicos da literatura (Xception, Face X-Ray, SPSL, SRM, RFM, Multi-Attentional, RECCE, SBI).
- Os nossos modelos treinados no FF++ c23.
- Os nossos modelos treinados no MFFI.

Estrutura da Tabela Gerada:

| Método / Representação | Treino | FF++ Test (AUC / ACC) | Celeb-DF v2 (AUC Vídeo) | MFFI Test-Hard (AUC) | DF-40 P1 (AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Literatura Oficial:* | | | | | |
| Xception (Rossler et al.) | FF++ c23 | 99,3% / 95,7% | 65,5% | ~51,2% | -- |
| SPSL (Luo et al.) | FF++ c23 | 96,9% / 91,5% | 76,9% | ~54,3% | -- |
| SRM (Chen et al.) | FF++ c23 | 98,8% / 95,1% | 79,4% | ~58,0% | -- |
| SBI (Shiohara & Matsuo) | FF++ c23 | 99,6% / 96,1% | 89,5% | -- | -- |
| *Nossos Modelos (Treino no FF++ c23):* | | | | | |
| Xception (RGB) | FF++ c23 | *calculado* | *calculado* | *calculado* | *calculado* |
| Xception (SRM-only) | FF++ c23 | *calculado* | *calculado* | *calculado* | *calculado* |
| DINOv3 (RGB) | FF++ c23 | *calculado* | *calculado* | *calculado* | *calculado* |
| DINOv3 (RGB+SRM) | FF++ c23 | *calculado* | *calculado* | *calculado* | *calculado* |
| *Nossos Modelos (Treino no MFFI):* | | | | | |
| Xception (RGB c/DA) | MFFI | *calculado* | 59,0% | 68,5% | 67,3% |
| DINOv3 (RGB+SRM c/DA) | MFFI | *calculado* | 75,5% | 85,2% | 80,8% |
| Top-2 Espacial (CLIP+DINO) | MFFI | *calculado* | 71,8% | **87,8%** | 82,5% |
| Top-3 Sem RGB Puro (SRM) | MFFI | *calculado* | **76,4%** | 85,0% | **83,9%** |

---

## Verification Plan

### Testes Automatizados
1. **Validação dos Splits Oficiais**:
   ```bash
   python -c "import json; assert len(json.load(open('data/ffpp/train.json'))) == 720"
   ```
2. **Teste de Extração e Detecção Facial**:
   ```bash
   python -m pytest tests/test_data_loader.py -q
   ```
3. **Teste de Treinamento Smoke (1 época em 32 imagens de FF++)**:
   ```bash
   uv run python train.py --config configs/ffpp_base.yaml --data-limit 32 --epochs 1
   ```

### Verificação Manual
1. Inspeção visual de recortes faciais e alinhamento do FF++ c23 em `figures/ffpp_samples/`.
2. Verificação de integridade dos arquivos CSV gerados (`wc -l data/ffpp/*.csv`).
3. Comparação direta dos valores obtidos de AUC e ACC com os papers de referência.
