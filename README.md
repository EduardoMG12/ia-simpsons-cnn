# Classificação de Personagens dos Simpsons com Redes Neurais Convolucionais

<p align="center">
  <img src="logo.png" alt="IFPR" width="400"/>
</p>

<p align="center">
  <strong>Instituto Federal do Paraná — Campus Palmas</strong><br>
  Curso de Sistemas de Informação
</p>

---

## Informações Acadêmicas

- **Disciplina:** Inteligência Artificial
- **Professor:** Aldo Marcelo Paim
- **Aluno:** Charles Eduardo Mello Guimarães
- **Período:** 7º Período

---

## Sobre o Projeto

Este projeto foi desenvolvido como trabalho prático da disciplina de **Inteligência Artificial**, com o objetivo de aplicar conceitos de **Deep Learning** e **Redes Neurais Convolucionais (CNNs)** para classificação de imagens.

O modelo foi treinado para **diferenciar automaticamente** dois personagens icônicos da série Os Simpsons:

- **Homer Simpson**
- **Bart Simpson**

---

## O que foi implementado

### Arquitetura do Modelo

- **Rede Neural Convolucional (CNN)** com 3 blocos convolucionais
- Camadas de **Batch Normalization** para estabilizar o treinamento
- **Max Pooling** para redução dimensional progressiva
- Camadas **Dense** com **Dropout** para evitar overfitting

### Técnicas de Data Augmentation

- **Random Flip** horizontal (espelhamento aleatório)
- **Random Rotation** de até 10% (rotação aleatória)
- **Random Zoom** de até 10% (zoom aleatório)

### Otimizações de Treinamento

- **Early Stopping** com paciência de 10 épocas (para o modelo quando para de melhorar)
- **ReduceLROnPlateau** que reduz a taxa de aprendizado quando o treino estagna
- **ModelCheckpoint** que salva automaticamente a melhor versão do modelo
- **Stratified Split** para manter proporção equilibrada entre classes

### Métricas e Visualizações

- **Gráfico de Accuracy e Loss** (treino vs validação)
- **Matriz de Confusão** para análise detalhada dos erros
- **Relatório de Classificação** com precision, recall e f1-score

---

## Estrutura do Projeto

```
work_machine_learing/
├── train_model.py          # Script principal de treinamento
├── logo.png                # Logo do IFPR
├── README.md               # Documentação do projeto
├── simpsons/               # Pasta com as imagens de treino
│   ├── homer/              # Imagens do Homer
│   └── bart/               # Imagens do Bart
├── modelo_simpsons.keras   # Modelo treinado (gerado após execução)
├── melhor_modelo.keras     # Melhor checkpoint (gerado durante treino)
├── grafico_desempenho.png  # Gráficos de accuracy e loss
└── matriz_confusao.png     # Matriz de confusão
```

---

## Requisitos

Este projeto utiliza **PDM** para gerenciamento de dependências. As principais bibliotecas são:

- `tensorflow-cpu` — Deep Learning
- `opencv-python-headless` — Processamento de imagens
- `numpy` — Computação numérica
- `matplotlib` + `seaborn` — Visualização de dados
- `scikit-learn` — Métricas e split de dados

---

## Como Executar

### Pré-requisitos

Certifique-se de ter o [PDM](https://pdm-project.org/) instalado:

```bash
pip install pdm
```

### 1. Instalar dependências

```bash
pdm install
```

Isso criará um ambiente virtual e instalará todas as dependências automaticamente.

### 2. Organize as imagens

Crie a estrutura de pastas na raiz do projeto:

```
./simpsons/
├── homer/
│   ├── imagem1.jpg
│   ├── imagem2.jpg
│   ── ...
└── bart/
    ├── imagem1.jpg
    ├── imagem2.jpg
    └── ...
```

### 3. Execute o treinamento

```bash
pdm run python train_model.py
```

### 4. Resultados gerados

Após o treinamento, os seguintes arquivos serão criados:

- `modelo_simpsons.keras` — Modelo final treinado
- `melhor_modelo.keras` — Melhor checkpoint durante o treino
- `grafico_desempenho.png` — Curvas de accuracy e loss
- `matriz_confusao.png` — Matriz de confusão visual

---

## Resultados Obtidos

| Métrica | Valor |
|---------|-------|
| **Acurácia (teste)** | **95.74%** |
| Loss (teste) | 0.1255 |
| Precision (Homer) | 0.97 |
| Recall (Homer) | 0.93 |
| F1-Score (Homer) | 0.95 |
| Precision (Bart) | 0.95 |
| Recall (Bart) | 0.98 |
| F1-Score (Bart) | 0.96 |
| Total de imagens | 701 (300 Homer + 401 Bart) |
| Época de melhor modelo | 37/40 |

### Análise das Curvas de Aprendizado

A análise dos gráficos de *Accuracy* e *Loss* (Figura 1) revela o comportamento dinâmico do treinamento:

- **Fase Inicial (Épocas 0-10):** Observa-se uma rápida queda no *Loss* de treino e subida na *Accuracy*, enquanto a validação apresenta instabilidade inicial. Isso ocorre porque as camadas de *Data Augmentation* introduzem ruído proposital, forçando o modelo a não decorar os dados de imediato.
- **Fase de Oscilação (Épocas 10-25):** A curva de validação (laranja) apresenta um comportamento "dente de serra", com picos e quedas acentuadas. Essa oscilação confirma a eficácia da augmentação, pois o modelo é exposto a variações geométricas diferentes a cada *batch*, impedindo a convergência prematura.
- **Convergência Tardia (Épocas 25-40):** A partir da época 25, a validação estabiliza e acompanha a subida do treino, atingindo patamares superiores a 90% de acurácia. O *Early Stopping* foi acionado próximo ao final, preservando os pesos da época 37, onde a generalização foi máxima.

A proximidade entre as curvas de treino e validação nas épocas finais indica que o modelo conseguiu generalizar bem, evitando o *overfitting* severo observado em testes preliminares sem augmentação.

---

## Detalhes Técnicos

| Parâmetro | Valor |
|-----------|-------|
| Tamanho da imagem | 64x64 pixels |
| Batch size | 32 |
| Épocas máximas | 40 (com early stopping) |
| Split treino/teste | 80/20 |
| Otimizador | Adam |
| Função de perda | Binary Crossentropy |
| Total de parâmetros | 621.026 (~2.37 MB) |

---

## Referências

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
- TensorFlow Documentation: https://www.tensorflow.org/
- Scikit-learn Documentation: https://scikit-learn.org/

---

<p align="center">
  <em>Desenvolvido por Charles Eduardo Mello Guimarães — IFPR — 2026</em>
</p>
