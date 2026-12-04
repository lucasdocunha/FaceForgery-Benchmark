# GUIA DEFINITIVO PARA A BANCA DE TCC: DOMÍNIO TOTAL E RESPOSTAS BLINDADAS

**Título Oficial do TCC:**  
*Além do Conjunto Limpo: Resíduos de Ruído, Treinamento Robusto e Generalização entre Bases na Detecção de Faces Manipuladas*

**Autores:** Lucas Cunha, Lucas Gasperin, Lucas Sotomaior, Beatriz Caldas, Eduardo Pianovski, Prof. Júlio Nievola  
**Instituição:** Pontifícia Universidade Católica do Paraná (PUCPR) — Curitiba, Brasil  

---

## SUMÁRIO DE NAVEGAÇÃO RÁPIDA
1. [A Tese Central e o "Elevator Pitch" (Defesa em 2 Minutos)](#1-a-tese-central-e-o-elevator-pitch)
2. [As 4 Questões de Pesquisa (QP1 a QP4) e Respostas Diretas](#2-as-4-questões-de-pesquisa)
3. [Ficha Técnica Completa: Modelos, Representações e Regimes](#3-ficha-técnica-completa)
4. [Bases de Dados, Partições e Protocolos](#4-bases-de-dados-partições-e-protocolos)
5. [Estratégias de Ensembles e Explicabilidade (XAI)](#5-estratégias-de-ensembles-e-explicabilidade)
6. [Tabela Mestra de Resultados: Os Números que Você Deve Decorar](#6-tabela-mestra-de-resultados)
7. [As 20 Perguntas Mais Prováveis da Banca e Como Responder](#7-as-20-perguntas-da-banca)
8. [Erros Comuns em Bancas e Dicas Estratégicas de Postura](#8-dicas-estratégicas-para-a-apresentação)

---

## 1. A TESE CENTRAL E O "ELEVATOR PITCH"

### O que você está defendendo perante a banca? (Fale com firmeza em até 2 minutos):
> *"A literatura tradicional de detecção de deepfakes sofre de uma **'ilusão de generalização'**: modelos reportam acurácias superiores a 95% em bases limpas de estúdio, mas sofrem colapso catastrófico quando confrontados com o 'mundo real' — caracterizado por compressão agressiva de redes sociais, ruído e novos algoritmos gerativos.*
>
> *Neste trabalho, demonstramos que:*
> 1. *O ajuste fino convencional isolado não resolve a fragilidade: ele apenas sobreajusta o modelo a pistas de alta frequência do conjunto limpo.*
> 2. *Apenas a união de **backbones autossupervisionados (DINOv3)** com um **regime de treinamento robusto com 7 degradações estocásticas** é capaz de derrubar o gap de generalização ($\Delta$) de até 27% para modestos 5% a 8%.*
> 3. *Pistas de **resíduos de ruído esteganográfico (SRM)** oferecem um complemento muito mais estável que decomposições de **Fourier 2D**, pois a transformada de Fourier se desmancha sob compressão JPEG e blur, enquanto os resíduos SRM preservam as quebras estatísticas do sensor.*
> 4. *Comitês compactos (**Top-2 CLIP + DINOv3**) com fusão geométrica superam todos os modelos individuais sob degradação severa ($0{,}878$ de ROC-AUC), e ensembles sem RGB puro alcançam $0{,}764$ no desafiador Celeb-DF v2.*
> 5. *Por fim, provamos que métricas médias globais mascaram pontos cegos perigosos: detectores que atingem mais de 85% de revocação global podem colapsar para menos de 25% diante de geradores de difusão fortemente regularizados (DDIM) ou avatares comerciais (HeyGen)."*

---

## 2. AS 4 QUESTÕES DE PESQUISA (QP)

A banca vai avaliar se você respondeu objetivamente às perguntas científicas delimitadas na Introdução:

### QP1: O *finetuning* e o treino com degradações reduzem a diferença entre o desempenho limpo e o degradado?
- **Resposta**: **O *finetuning* convencional melhora apenas o conjunto limpo, mas NÃO o degradado** (o gap $\Delta$ fica entre $0{,}12$ e $0{,}22$). Ele especializa o backbone em pistas frágeis do conjunto limpo. **Apenas o treinamento robusto (c/DA) resolve o problema**: ele reduz o gap $\Delta$ para $0{,}059$--$0{,}083$ em todas as seis famílias, elevando a ROC-AUC no *Test-Hard* de $0{,}60$--$0{,}72$ para $0{,}845$ (CLIP) e $0{,}844$ (DINOv3).

### QP2: Resíduos SRM são um sinal complementar mais útil que as representações de Fourier?
- **Resposta**: **Sim.** A magnitude de Fourier pura colapsa sob degradação ($0{,}51$--$0{,}55$ de AUC) e, somada ao RGB, tem comportamento inconsistente entre famílias. Já os **resíduos SRM concatenados ao RGB melhoram a generalização no DF-40 em 5 das 6 famílias** (ganhos de $+0{,}033$ no DINOv3) e elevam o DINOv3 no Celeb-DF v2 de $0{,}656$ para $0{,}755$. Além disso, sozinhos (*SRM-only*), preservam o sinal de ruído de sensor e alcançam $0{,}763$ no Celeb-DF v2.

### QP3: Quais combinações de modelos produzem ensembles eficientes, e combinar mais modelos sempre ajuda?
- **Resposta**: **Não, combinar mais modelos não ajuda sempre.** O ganho máximo concentra-se na fusão de **dois a três modelos de pré-treinamentos conceitualmente ortogonais** (ex.: CLIP, treinado com contraste imagem-texto, e DINOv3, treinado por destilação autossupervisionada de patches). Modelos menores ou mais fracos adicionam ruído à probabilidade conjunta. Além disso, o melhor comitê depende do alvo:
  - Para robustez a ruído/compressão: **Top-2 Espacial CLIP + DINOv3** (AUC $0{,}878$).
  - Para generalização a trocas faciais sutis (Celeb-DF v2): **Top-3 Sem RGB Puro** ($0{,}764$).
  - Para diversidade contra geradores novos em conjunto limpo: **Top-3 Híbrido com Fourier** ($0{,}865$ no DF-40 P1).

### QP4: O que é aprendido no MFFI transfere para outras bases e manipulações?
- **Resposta**: **Transfere apenas parcialmente.** Detectores individuais atingem até $0{,}814$ de AUC no Protocolo 1 do DF-40 e $0{,}865$ com comitê. No Protocolo 2 oficial (650k imagens), atingem até $93{,}4\%$ de revocação global. Porém, **há pontos cegos estruturais severos**: geradores de difusão com regularização agressiva (DDIM cai para $21\%$), StarGAN v2 ($16\%$) e avatares comerciais (HeyGen com $30\%$). Além disso, no Celeb-DF v2 a AUC não passa de $0{,}764$, e o limiar de decisão $\tau$ calibrado no MFFI **não transfere**, exigindo calibração adaptativa.

---

## 3. FICHA TÉCNICA COMPLETA

### 3.1. As 6 Famílias de Redes Neurais Avaliadas
| Arquitetura | Família | Particularidade Arquitetural | Parâmetros | Por que foi escolhida? |
| :--- | :--- | :--- | :---: | :--- |
| **ResNet-18** | CNN Residual | Blocos residuais com conexões de salto (skip connections) | 11,2 M | Baseline convolucional canônico; rápida, leve e estável. |
| **MobileNetV3** | CNN Mobile | Convoluções separáveis no espaço/canal + Squeeze-and-Excitation | 4,2 M | Testar viabilidade em dispositivos de borda / inferência ultra-rápida (~5.400 FPS). |
| **Xception** | CNN Especializada | Convoluções profundas separáveis (*depthwise separable*) | 20,8 M | **O padrão histórico da literatura de deepfakes** (modelo canônico do FaceForensics++). |
| **ViT-B/16** | Vision Transformer | Autoatenção global pura em patches de 16x16 (ImageNet-21k) | 86,4 M | Ausência de viés indutivo convolucional; modela dependências de longo alcance. |
| **CLIP ViT-B/16** | ViT Multimodal | Pré-treinado contrastivamente com 400M de pares texto-imagem | 86,4 M | Representações visuais ricas em semântica alinhada a descrições textuais. |
| **DINOv3** | ConvNeXt-B SSL | Convoluções 7x7 modernas com destilação autossupervisionada (1,68B img) | 87,6 M | **Melhor backbone do trabalho**: une viés convolucional à escala massiva sem supervisão de rótulo. |

### 3.2. As 10 Representações de Entrada
1. **`none` (RGB Puro)**: 3 canais de cor $[R, G, B]$ normalizados pelo ImageNet.
2. **`magnitude` (Fourier Magnitude)**: $\log(|F(u, v)| + 1)$ normalizado para $[0, 1]$ (1 canal). Mede a densidade de energia espectral.
3. **`phase` (Fourier Fase)**: Ângulo $\text{angle}(F(u, v))$ mapeado para $[0, 1]$ (1 canal). Carrega informação de borda e alinhamento geométrico.
4. **`complex` (Fourier Complexo)**: Partes real e imaginária $[Re, Im]$ concatenadas (2 canais).
5. **`concat` (RGB + Magnitude)**: Concatenação do RGB espacial com a Log-Magnitude de Fourier (4 canais).
6. **`frequency_3` (Passa-Alta Fourier)**: Magnitude de Fourier filtrada por máscara radial circular que zera o centro (baixas frequências) (3 canais).
7. **`concat_frequency` (Multidomínio)**: RGB (3) + Mag (1) + Fase (1) + Passa-Alta (1) = 6 canais.
8. **`RGB+SRM`**: 3 canais RGB concatenados a 3 canais de resíduos SRM (6 canais).
9. **`SRM-only`**: Apenas os 3 canais de resíduos SRM (3 canais).

### 3.3. A Física dos Filtros SRM (Steganographic Rich Models)
- Aplicados sobre a luminância $Y = 0{,}299R + 0{,}587G + 0{,}114B$.
- Utilizam 3 núcleos passa-alta fixos de $5 \times 5$ projetados na esteganálise para detectar modificações em nível de bit:
  1. **$D_h$ (1ª Ordem)**: Derivada horizontal para transições direcionais.
  2. **$D_2$ (2ª Ordem)**: Operador Laplaciano para descontinuidades de curvatura.
  3. **$D_3$ (3ª Ordem)**: Filtro quadrado KV (*Ker-Vogel*) para variações espaciais complexas.
- **Truncamento e Normalização**: Cada valor filtrado é truncado no intervalo $[-3, 3]$ e dividido por 3.
- **Por que funciona?** Uma câmera digital imprime um ruído de sensor específico na foto (PRNU). Ao trocar ou sintetizar uma face, a interpolação bilinear ou bicúbica **suaviza e destrói** esse ruído microscópico. Os filtros SRM eliminam a imagem visível e revelam a ausência ou quebra dessa textura de ruído.

### 3.4. Adaptação de Pesos da Primeira Camada ($3 / C_{\text{in}}$)
- Quando o número de canais de entrada $C_{\text{in}} \ne 3$ (ex: 4 canais em RGB+Mag ou 6 canais em RGB+SRM):
  $$W_{\text{novo}} = W_{\text{orig}} \cdot \left(\frac{3}{C_{\text{in}}}\right)$$
- Os pesos originais de 3 canais são replicados ou redimensionados de modo que a **esperança da magnitude da ativação na primeira camada permaneça constante**, preservando o comportamento numérico do backbone pré-treinado no ImageNet.

### 3.5. Os 3 Regimes de Treinamento
1. **`scratch`**: Inicialização aleatória completa; AdamW ($10^{-4}$); CosineAnnealing; 20 épocas; paciência 5.
2. **`finetune` (Convencional)**: Pesos pré-treinados; descongelamento apenas dos 2 últimos blocos do backbone + cabeçote linear; taxas diferenciais ($2 \times 10^{-5}$ no backbone e $2 \times 10^{-4}$ no cabeçote); aumentos leves (crop, flip, color jitter).
3. **`finetune_robust` (Robusto c/DA)**: Mesmo esquema de fine-tuning, mas com injeção estocástica online de 7 corrupções pesadas:
   - Rotação ($\pm 30^\circ$, prob 0,5)
   - Contraste ($0{,}4 - 1{,}8$, prob 0,5)
   - Brilho ($0{,}5 - 1{,}8$, prob 0,5)
   - Nitidez ($0{,}2 - 2{,}0$, prob 0,3)
   - Desfoque Gaussiano ($\sigma = 0{,}5 - 2{,}0$, prob 0,3)
   - Compressão JPEG ($Q = 25 - 90$, prob 0,5)
   - Ruído Gaussiano aditivo ($\sigma = 0{,}01 - 0{,}08$, prob 0,5)

---

## 4. BASES DE DADOS, PARTIÇÕES E PROTOCOLOS

### 4.1. MFFI (Multi-Forgery Face Image)
- **Base única de treinamento de todos os modelos.**
- **Treino**: 524.429 imagens (balanceadas, multiétnicas, >50 geradores).
- **Validação**: 147.363 imagens (usada estritamente para parada antecipada, calibração do limiar $\tau$ e otimização de pesos dos ensembles).
- **Test Limpo**: 181.947 imagens sem degradações adicionais.
- **Test-Hard (Test-D)**: 181.947 imagens corrompidas por compressão severa de redes sociais, blur e ruído.
- **O Gap de Degradação**: $\Delta = \text{ROC-AUC}_{\text{Test}} - \text{ROC-AUC}_{\text{Test-Hard}}$. Menor $\Delta$ indica maior robustez.

### 4.2. Celeb-DF v2 (Avaliação Cruzada Zero-Shot)
- Vídeos de celebridades no YouTube submetidos a troca facial com poucos artefatos visuais.
- **Protocolo Oficial de Teste**: 518 vídeos (178 reais e 340 falsos).
- **Amostragem**: 15 quadros uniformemente espaçados por vídeo.
- **Detecção Facial**: Maior face recortada com detector Haar Cascade do OpenCV (total de 7.770 recortes faciais).
- **Agregação por Vídeo**: A probabilidade atribuída ao vídeo é a média aritmética das probabilidades de seus 15 quadros:
  $$P(\text{Vídeo}) = \frac{1}{15} \sum_{i=1}^{15} P(\text{Quadro}_i)$$
- **Métrica**: ROC-AUC por vídeo (independente de limiar).

### 4.3. DF-40 (DeepFake-40 / DeepfakeBench)
Reúne 40 técnicas gerativas contemporâneas divididas em 6 paradigmas: Difusão, GANs, Troca Facial, Edição/T2I, Misto e Avatares Comerciais.
- **Protocolo 1 (Não-oficial, Balanceado)**:
  - 6.147 imagens falsas (até 250 por técnica) + 4.999 imagens reais amostradas de 6 fontes (WhichFaceIsReal, CollabDiff, MidJourney, StarGAN v2, StyleCLIP e HeyGen).
  - Permite calcular **ROC-AUC** comparável ao MFFI.
- **Protocolo 2 (Oficial DeepfakeBench, Exaustivo)**:
  - Avaliação em **todas as 650.549 imagens falsas** das 24 técnicas completas.
  - Como o split oficial não tem imagens reais, calcula-se a **Revocação (%)** utilizando o limiar $\tau$ fixado na validação do MFFI.

### 4.4. A Auditoria do DF-40 (Descoberta Importante do Trabalho!)
- Ao investigar as anomalias do Protocolo 1, nossa auditoria identificou que:
  1. A pasta `cdf/frames` (rotulada no script importado como falsificação de reencenação) continha, na verdade, **156 imagens reais de celebridades (Celeb-real) rotuladas erroneamente como falsas (target = 1)**.
  2. O arquivo `starganv2/real/547.jpg` tinha tamanho 0 bytes (corrompido), gerando o déficit de 4.999 em vez de 5.000 imagens reais.
- **Impacto para a Banca**: Demonstrar que você auditou os dados em nível de byte e de hash SHA256 prova maturidade metodológica e rigor de engenharia científica.

---

## 5. ESTRATÉGIAS DE ENSEMBLES E EXPLICABILIDADE (XAI)

### 5.1. As 8 Estratégias de Fusão Tardia
1. **Média Aritmética**: $\bar{p} = \frac{1}{M} \sum p_m$
2. **Média Geométrica**: $\bar{p} = \left(\prod p_m\right)^{1/M}$ *(favorece consenso estrito; penaliza discordâncias severas)*
3. **Média Harmônica**: $\bar{p} = M / \sum p_m^{-1}$
4. **Máximo**: $\bar{p} = \max(p_1, \dots, p_M)$
5. **Voto Majoritário**: $\bar{p} = \mathbb{I}\left(\sum \mathbb{I}(p_m \ge 0{,}5) > M/2\right)$
6. **Média Ponderada por AUC**: Pesos $w_m \propto \text{AUC}_{\text{val}}(m)$
7. **Pesos Ótimos**: Otimização convexa via scipy SLSQP minimizando a entropia cruzada (*log-loss*) na validação sob restrições $w_m \ge 0$ e $\sum w_m = 1$.
8. **Stacking**: Metaclassificador de Regressão Logística treinado sobre as predições de probabilidade da validação.

### 5.2. As 4 Categorias de Comitês
- **Grupo 1 (Espacial)**: Modelos RGB robustos. Destaque: **Top-2 CLIP + DINOv3 (geométrica)** $\rightarrow$ **0,878 de AUC no Test-Hard**.
- **Grupo 2 (Híbrido)**: Modelos RGB robustos + RGB+Fourier. Destaque: Top-3 Stacking $\rightarrow$ **0,865 no DF-40 P1**.
- **Grupo 3 (Sem RGB Puro / Ruído e Frequência)**: SRM-only e RGB+SRM. Destaque: Top-3 Pesos Ótimos $\rightarrow$ **0,764 no Celeb-DF v2**.
- **Grupo 4 (Super-ensembles)**: Fusão global de 2 a 5 arquiteturas.

### 5.3. Explicabilidade (XAI)
- **Grad-CAM**: Aplicado na última camada convolucional de CNNs e ConvNeXt. Mede o gradiente da classe "falso" em relação aos mapas de ativação espacial.
- **Attention Rollout**: Aplicado em ViT e CLIP. Multiplica recursivamente as matrizes de atenção das 12 camadas adicionando a matriz identidade para contabilizar as conexões residuais:
  $$A_{\text{rollout}} = \prod_{l=1}^{L} (0{,}5 \cdot A^{(l)} + 0{,}5 \cdot I)$$
- **Achado Visual**: ViTs e DINOv3 concentram atenção estritamente nas regiões anatômicas e nas junções faciais; CNNs treinadas do zero sem robustez ativam intensamente o fundo (ruído de alta frequência do cenário).

---

## 6. TABELA MESTRA DE RESULTADOS

### 6.1. Efeito do Treinamento Robusto no MFFI (Test vs. Test-Hard)
| Família | Estudo Anterior (RGB) | | | Finetuning Convencional | | | Finetuning Robusto (c/DA) | | |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | Test | Test-Hard | $\Delta$ | Test | Test-Hard | $\Delta$ | Test | Test-Hard | $\Delta$ |
| **Xception** | **0,884** | 0,609 | 0,275 | 0,773 | 0,630 | 0,143 | 0,755 | 0,685 | 0,070 |
| **ResNet-18** | 0,846 | 0,635 | 0,211 | 0,885 | 0,665 | 0,220 | 0,849 | 0,769 | 0,080 |
| **MobileNetV3** | 0,839 | 0,594 | 0,245 | 0,847 | 0,670 | 0,177 | 0,831 | 0,749 | 0,082 |
| **ViT** | 0,624 | 0,608 | **0,016** | 0,814 | 0,693 | **0,121** | 0,823 | 0,764 | **0,059** |
| **CLIP** | 0,750 | 0,619 | 0,131 | 0,920 | **0,749** | 0,171 | 0,908 | **0,845** | 0,063 |
| **DINOv3** | 0,809 | **0,726** | 0,083 | **0,936** | 0,715 | 0,221 | **0,927** | 0,844 | 0,083 |

### 6.2. Comparação dos Melhores Modelos nas Bases Externas
| Configuração / Modelo | MFFI Test (Limpo) | MFFI Test-Hard | DF-40 P1 (AUC) | DF-40 P2 (Revocação %) | Celeb-DF v2 (Vídeo AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DINOv3 RGB+SRM (Melhor Geral)** | 0,923 | **0,852** | 0,808 | 86,6% | 0,755 |
| **DINOv3 RGB+Freq (Top Revocação)** | 0,860 | 0,682 | 0,705 | **93,4%** | 0,366 |
| **Xception SRM-only (Resiliente)** | 0,720 | 0,636 | 0,645 | 92,6% | 0,745 |
| **DINOv3 SRM-only (Melhor Celeb)** | 0,792 | 0,708 | 0,614 | 79,0% | **0,763** |
| **Top-2 Espacial (CLIP + DINO)** | 0,940 | **0,878** | 0,825 | -- | 0,718 |
| **Top-3 Sem RGB (DINO+CLIP SRM)** | 0,938 | 0,850 | 0,839 | -- | **0,764** |

---

## 7. AS 20 PERGUNTAS MAIS PROVÁVEIS DA BANCA (E COMO RESPONDER)

### BLOCO A: Metodologia e Rigor Estatístico

#### 1. "Por que você utilizou a ROC-AUC como métrica primária em vez de Acurácia?"
> **Resposta:**
> *"A acurácia depende de um limiar de decisão fixo (habitualmente $\tau = 0{,}5$). Em tarefas de detecção no mundo real e entre bases de dados distintas (*cross-dataset*), a calibração de probabilidade muda devido ao deslocamento de distribuição (*domain shift*). A ROC-AUC avalia a capacidade intrínseca do modelo de ranquear faces falsas acima de faces reais, independentemente de qualquer limiar arbitrário. Usamos revocação apenas no Protocolo 2 do DF-40 porque este split não possui imagens reais para o cálculo da curva ROC."*

#### 2. "Houve vazamento de dados (data leakage) entre as bases ou entre treino e teste?"
> **Resposta:**
> *"Não. Todos os modelos foram estritamente treinados na partição oficial de treino do MFFI. As bases DF-40 e Celeb-DF v2 foram utilizadas exclusivamente na fase de avaliação externa (zero-shot), sem nenhum retreinamento, ajuste de pesos ou ajuste de hiperparâmetros. Além disso, o limiar de decisão e os pesos dos comitês foram congelados usando unicamente a validação do MFFI."*

#### 3. "Como foi feita a agregação por vídeo no Celeb-DF v2? Por que não usar o valor máximo?"
> **Resposta:**
> *"No Celeb-DF v2, extraímos 15 quadros uniformemente espaçados por vídeo e calculamos a média aritmética das probabilidades previstas. Testamos agregação por máximo, mas ela é altamente vulnerável a falsos positivos isolados causados por artefatos de compressão em um único frame. A média estabiliza a inferência temporal e é a métrica padrão reportada na literatura internacional (Li et al., CVPR 2020)."*

#### 4. "Por que você treinou com 5 sementes estatísticas e não apenas uma?"
> **Resposta:**
> *"Modelos de deep learning sofrem estocasticidade no sorteio de batches, inicialização de cabeçotes e nas transformações online do treino robusto. Usamos 5 sementes (42, 123, 2024, 7 e 2025) e reportamos média $\pm$ desvio-padrão para garantir significância estatística, provando que os ganhos observados não foram anomalias estatísticas de uma inicialização favorável."*

---

### BLOCO B: Processamento de Sinais, Fourier e SRM

#### 5. "Por que a transformada de Fourier teve um desempenho tão ruim sob degradação?"
> **Resposta:**
> *"A transformada de Fourier decompõe a imagem em frequências globais. Artefatos de falsificação deixam pistas periódicas nas frequências mais altas do espectro. No entanto, degradações do mundo real — como compressão JPEG agressiva (que zera os coeficientes de alta frequência da DCT) e desfoque Gaussiano (que atua como filtro passa-baixa) — destroem prioritariamente as altas frequências. Sem essas pistas, o classificador espectral colapsa para predições próximas do acaso ($0{,}51$--$0{,}55$ de AUC)."*

#### 6. "Qual a diferença conceitual e física entre os resíduos SRM e a magnitude de Fourier?"
> **Resposta:**
> *"Fourier é uma representação global de frequências: ela mapeia a periodicidade da imagem inteira no domínio de Fourier. Os filtros SRM são operadores passa-alta espaciais locais de $5 \times 5$ projetados na esteganálise forense. Eles suprimem o conteúdo visual semântico (como contornos de olhos e boca) e isolam os resíduos locais de ruído de sensor (PRNU). Enquanto a compressão elimina a grade global de Fourier, a quebra estatística do ruído local nas fronteiras de interpolação facial ainda pode ser capturada pelos resíduos SRM."*

#### 7. "Como você alimentou 6 canais (RGB+SRM) em uma rede pré-treinada para 3 canais sem destruir os pesos?"
> **Resposta:**
> *"Desenvolvemos um mecanismo de projeção linear na primeira camada convolucional (`src/models/_channel_adapt.py`). Replicamos os pesos originais do ImageNet nos novos canais e reescalamos todos os filtros por um fator de $3 / C_{\text{in}}$ (onde $C_{\text{in}} = 6$). Dessa forma, a norma esperada da ativação inicial permanece idêntica à do pré-treino original, permitindo transfer learning estável desde a época 1."*

---

### BLOCO C: Arquiteturas e Deep Learning

#### 8. "Por que o Xception teve uma queda tão acentuada de desempenho no finetuning (de 0,884 para 0,773)?"
> **Resposta:**
> *"O Xception é composto por convoluções separáveis em profundidade com capacidade representativa focada em correlações entre canais. No estudo anterior, o Xception treinado do zero especializou seus pesos inteiramente nas texturas da base MFFI. No finetuning, os pesos pré-treinados do ImageNet possuem filtros generalistas que competem com a convergência rápida dos blocos descongelados, tornando-o menos adaptável do que arquiteturas com blocos residuais nativos (ResNet) ou autoatenção (ViT/CLIP)."*

#### 9. "Por que o DINOv3 e o CLIP superaram tão amplamente as CNNs convencionais?"
> **Resposta:**
> *"A superioridade decorre do paradigma de pré-treinamento e da ausência de supervisão restrita a classes. O CLIP foi pré-treinado contrastivamente em 400 milhões de imagens com texto, aprendendo semântica visual global. O DINOv3 (ConvNeXt-B) foi pré-treinado por destilação autossupervisionada em 1,68 bilhão de imagens, aprendendo a codificar patches visuais sem depender de rótulos de objetos. Esse aprendizado de representação profunda é muito mais resiliente a perturbações e deslocamento de domínio do que redes treinadas apenas para classificar 1.000 classes do ImageNet."*

#### 10. "Por que o ViT teve o menor gap de degradação ($\Delta = 0{,}059$) no treinamento robusto?"
> **Resposta:**
> *"Vision Transformers não possuem o viés indutivo convolucional de invariância translacional estrita ou filtros locais fixos. Eles processam a imagem através de autoatenção entre patches em escala global. Quando submetidos a ruído ou blur local, a autoatenção consegue direcionar o peso para os patches que sofreram menor perturbação, conferindo uma estabilidade inerente sob degradação."*

---

### BLOCO D: Generalização Entre Bases e DF-40

#### 11. "Por que o modelo com maior revocação no DF-40 (DINOv3 RGB+Freq, 93,4%) foi tão mal no Celeb-DF v2 (0,366)?"
> **Resposta:**
> *"Esse contraste é uma das descobertas mais importantes do trabalho: ele demonstra que diferentes famílias de falsificações deixam assinaturas físicas opostas. O DF-40 é dominado por modelos de difusão e GANs em resolução fixa, que deixam fortes artefatos espectrais de amostragem na frequência. Já o Celeb-DF v2 é composto por vídeos comprimidos do YouTube com trocas faciais de altíssima qualidade visual, onde o artefato está no alinhamento local da face e na suavização temporal. O modelo focado em frequências sobreajusta à assinatura de difusão e erra completamente as trocas faciais comprimidas."*

#### 12. "Por que você avaliou o DF-40 sob dois protocolos diferentes?"
> **Resposta:**
> *"Porque o split oficial do DF-40 contém apenas imagens falsas. Se usássemos apenas o split oficial, seríamos obrigados a avaliar unicamente Revocação sob um limiar arbitrário, sem conseguir calcular a ROC-AUC. Criamos o Protocolo 1 (balanceado com 5.000 imagens reais de fontes correlatas) para permitir o cálculo da ROC-AUC e comparar com o MFFI, e mantivemos o Protocolo 2 oficial (com todas as 650.549 imagens falsas) para garantir conformidade estrita com o benchmark DeepfakeBench."*

#### 13. "O que explica o colapso de detecção no DDIM (21%) e no StarGAN v2 (16%) no DF-40?"
> **Resposta:**
> *"O algoritmo DDIM utiliza processos de difusão determinísticos fortemente regularizados que eliminam as flutuações de alta frequência típicas de difusores padrão como o SD 2.1. O StarGAN v2 realiza tradução imagem-a-imagem guiada por estilo com funções de perda perceptual que forçam a distribuição de saída a mimetizar perfeitamente imagens reais. Sob o limiar calibrado no MFFI, a probabilidade prevista para essas técnicas fica ligeiramente abaixo de $\tau$, causando o colapso da revocação. Isso prova que o limiar não transfere entre geradores."*

---

### BLOCO E: Comitês (Ensembles)

#### 14. "Por que a média geométrica superou a média aritmética no Top-2 Espacial (CLIP + DINOv3)?"
> **Resposta:**
> *"A média geométrica age como uma operação lógica 'AND' suave: para que a probabilidade final seja alta, ambos os modelos precisam concordar com confiança. Se um modelo prevê probabilidade baixa (ex.: 0,10) e o outro prevê alta (ex.: 0,90), a média aritmética resultaria em 0,50 (indecisão), enquanto a geométrica resulta em $\sqrt{0{,}1 \times 0{,}9} = 0{,}30$, rejeitando falsos positivos gerados por ruído isolado em um dos modelos."*

#### 15. "Por que métodos complexos como Stacking não superaram a média geométrica simples no Test-Hard?"
> **Resposta:**
> *"O Stacking treina uma regressão logística sobre as probabilidades do conjunto de validação limpo do MFFI. Como a validação limpa já estava saturada (AUC $> 0{,}99$), o meta-classificador ajustou pesos rígidos que favoreceram o modelo de maior AUC limpa. Sob degradação severa (*Test-Hard*), essa calibração limpa quebrou, sofrendo sobreajuste. A média geométrica, por ser não-paramétrica, manteve-se invariante ao domínio."*

---

### BLOCO F: Limitações, Produção e Futuro

#### 16. "Por que nenhum modelo conseguiu superar 0,764 de AUC no Celeb-DF v2?"
> **Resposta:**
> *"O Celeb-DF v2 possui uma discrepância de domínio estrutural em relação ao MFFI: ele é composto por vídeos do YouTube com iluminação variável, compressão H.264 temporal e trocas faciais manuais com blending sutil. Além disso, todos os nossos modelos foram treinados exclusivamente no MFFI. A literatura mostra que mesmo modelos treinados no FaceForensics++ c23 raramente passam de 0,75--0,80 no Celeb-DF v2 sem módulos dedicados de síntese de fronteiras como o SBI."*

#### 17. "Esse detector poderia ser colocado em produção para barrar deepfakes em redes sociais hoje?"
> **Resposta:**
> *"Com ressalvas. O modelo DINOv3 RGB+SRM ou o Top-2 Espacial possuem throughput excelente (>400 FPS) e alta resiliência a compressão JPEG e ruído. No entanto, para produção real, seriam necessários dois ajustes: (1) um mecanismo de calibração adaptativa de limiar que considere a taxa de compressão da mídia recebida, e (2) um pré-processamento temporal que analise a consistência entre quadros consecutivos de vídeo, e não apenas quadros estáticos isolados."*

#### 18. "O que você faria de diferente se tivesse mais tempo ou mais poder computacional?"
> **Resposta:**
> *"Eu implementaria o treinamento conjunto do FaceForensics++ c23 (que acabamos de baixar e estruturar) em paralelo com o MFFI, gerando uma matriz pareada completa. Também implementaria um pipeline de perda perceptual contrastiva nas camadas intermediárias para forçar o backbone a desacoplar características de identidade facial das características de artefatos de manipulação."*

#### 19. "Qual é a principal mensagem para a literatura que o seu trabalho deixa?"
> **Resposta:**
> *"A mensagem principal é que **avaliar detectores apenas em conjuntos limpos é cientificamente enganoso**. Modelos que parecem perfeitos em benchmarks fechados colapsam no mundo real. Propomos que qualquer pesquisa futura na área adote obrigatoriamente três práticas: (1) reportar sempre uma partição degradada, (2) reportar a métrica desagregada por técnica gerativa e (3) tratar o limiar de decisão como dependente do domínio de implantação."*

#### 20. "Como a extração do FaceForensics++ c23 que você iniciou complementa as conclusões deste trabalho?"
> **Resposta:**
> *"O FaceForensics++ c23 é a língua franca da literatura. Todos os trabalhos clássicos (Xception, SPSL, SRM, SBI) treinam nele. A inclusão dessa base permitirá fechar a última lacuna de comparabilidade, demonstrando se os nossos modelos com DINOv3 e SRM superam os métodos do estado da arte quando colocados exatamente nas mesmas condições de treinamento canônico."*

---

## 8. DICAS ESTRATÉGICAS PARA A APRESENTAÇÃO

1. **Domine o Vocabulário Técnico:**
   - Não diga *"eu acho que o modelo errou"*; diga: *"o modelo sofreu um colapso de sensibilidade devido ao deslocamento de distribuição induzido pela regularização do gerador"*.
   - Não diga *"o gráfico de frequência ficou ruim"*; diga: *"a transformada de Fourier sofreu atenuação nos coeficientes espectrais de alta frequência provocada pelo filtro passa-baixa implícito da compressão"*.
2. **Defenda suas Escolhas Metodológicas:**
   - Se perguntarem por que não usou acurácia no Celeb-DF, responda com segurança: *"A AUC é a métrica padrão da literatura para avaliação cross-dataset porque independe de calibração de limiar"*.
3. **Seja Honesto sobre as Limitações:**
   - Bancas adoram quando o aluno aponta as próprias limitações antes que o avaliador pergunte. Assumir que o Celeb-DF é o alvo mais difícil e que o limiar do MFFI não transfere mostra maturidade acadêmica incomparável.
4. **Tenha em Mãos o Roteiro das Tabelas:**
   - Quando questionado sobre números, aponte diretamente: *"Como demonstrado na Tabela 2 do artigo, o gap $\Delta$ caiu de 0,275 no Xception para 0,070 graças ao treinamento robusto"*.
