
<div align="center">

# 🧠 Laboratório 03 — Redes Neurais Convolucionais

### Universidade do Estado de Minas Gerais — UEMG
### Engenharia da Computação | Sistemas Inteligentes III

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=black)

![Version](https://img.shields.io/badge/Versão-2.0.0-blue)
![Accuracy](https://img.shields.io/badge/Acurácia-98.14%25-brightgreen)
![Status](https://img.shields.io/badge/Status-Concluído-success)
![Academic](https://img.shields.io/badge/Projeto-Acadêmico-purple)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dev-Cleyton/UEMG-SI3-Laboratorio-03-CNN/blob/main/notebooks/Laboratorio_3_SI3_V2_Colab.ipynb)

</div>

---

## 📌 Sobre o projeto

Este repositório apresenta o desenvolvimento do Laboratório 03
da disciplina de Sistemas Inteligentes III, do curso de Engenharia
da Computação da Universidade do Estado de Minas Gerais (UEMG).

O trabalho explora os fundamentos das Redes Neurais Convolucionais
(CNNs), desde a implementação matemática das operações de extração
de características até o treinamento e a avaliação de um modelo
de classificação de dígitos manuscritos.

O desenvolvimento e a validação experimental foram realizados
no ambiente Google Colaboratory.

## 🎓 Identificação acadêmica

| Informação | Descrição |
|---|---|
| Instituição | Universidade do Estado de Minas Gerais — UEMG |
| Unidade | Divinópolis |
| Curso | Engenharia da Computação |
| Disciplina | Sistemas Inteligentes III |
| Professor | Itallo Guilherme Machado |
| Ano | 2026 |
| Atividade | Laboratório 03 |

### Autores

- Cleyton Junior Dos Santos
- Felipe Mauro da Silva

## 🎯 Objetivos

- Compreender os fundamentos matemáticos das CNNs.
- Implementar manualmente convolução, ReLU e Max Pooling.
- Desenvolver uma CNN utilizando TensorFlow e Keras.
- Classificar dígitos manuscritos do conjunto MNIST.
- Aplicar separação estratificada dos dados.
- Avaliar a capacidade de generalização do modelo.
- Validar matematicamente os resultados experimentais.

## 🔬 Atividade 1 — Convolução e Pooling

Implementação manual das operações fundamentais de uma CNN,
utilizando Python e NumPy, sem TensorFlow ou Keras nesta etapa.

### Fluxo de processamento

```mermaid
flowchart LR
    A["Entrada 5x5"] --> B["Convolução 2x2"]
    B --> C["Mapa 4x4"]
    C --> D["ReLU 4x4"]
    D --> E["Max Pooling 2x2"]
    E --> F["Saída 2x2"]
```

### Matriz de entrada

```text
10  10  80  90  90
10  20  80  90  80
20  10  70  90  90
10  10  80  80  90
20  10  90  90  80
```

### Kernel

```text
-1   1
-1   1
```

### Resultado da convolução

```text
 10  130   20  -10
  0  120   30  -10
-10  130   20   10
-10  150    0    0
```

### Resultado após ReLU

```text
10  130  20   0
 0  120  30   0
 0  130  20  10
 0  150   0   0
```

### Resultado do Max Pooling

```text
130   30
150   20
```

As operações foram verificadas automaticamente por meio de
implementações matemáticas independentes.

| Indicador | Resultado |
|---|---:|
| Elementos da matriz original | 25 |
| Elementos após convolução | 16 |
| Elementos após pooling | 4 |
| Redução dimensional total | 84% |

## 🤖 Atividade 2 — Classificação de dígitos

Desenvolvimento de uma Rede Neural Convolucional para reconhecer
dígitos manuscritos de 0 a 9 utilizando o conjunto de dados MNIST.

### Distribuição dos dados

```mermaid
flowchart TD
    A["MNIST: 70.000 imagens"] --> B["Desenvolvimento: 60.000"]
    A --> C["Teste independente: 10.000"]
    B --> D["Treinamento: 48.000 - 80%"]
    B --> E["Validação: 12.000 - 20%"]
    D --> F["Treinamento da CNN"]
    E --> F
    F --> G["Avaliação final"]
    C --> G
```

| Conjunto | Imagens | Finalidade |
|---|---:|---|
| Treinamento | 48.000 | Ajuste dos pesos |
| Validação | 12.000 | Avaliação durante o treinamento |
| Teste | 10.000 | Avaliação independente |
| **Total** | **70.000** | |

A divisão 80/20 foi aplicada ao conjunto original de
60.000 imagens de desenvolvimento, preservando o conjunto
oficial de teste do MNIST.

### Arquitetura da CNN

```mermaid
flowchart TD
    A["Input: 28x28x1"] --> B["Conv2D: 32 filtros 3x3 + ReLU"]
    B --> C["MaxPooling2D: 2x2"]
    C --> D["Flatten: 5.408 elementos"]
    D --> E["Dense: 10 neurônios"]
    E --> F["Softmax: classes 0 a 9"]
```

| Camada | Dimensão de saída | Parâmetros |
|---|---|---:|
| Input | 28 × 28 × 1 | 0 |
| Conv2D | 26 × 26 × 32 | 320 |
| MaxPooling2D | 13 × 13 × 32 | 0 |
| Flatten | 5.408 | 0 |
| Dense | 10 | 54.090 |
| **Total** | | **54.410** |

### Hiperparâmetros

| Parâmetro | Configuração |
|---|---|
| Épocas | 5 |
| Batch size | 32 |
| Otimizador | Adam |
| Função de perda | Sparse Categorical Crossentropy |
| Ativação intermediária | ReLU |
| Ativação de saída | Softmax |
| Normalização | Float32 — intervalo [0, 1] |
| Semente aleatória | 42 |
| Divisão estratificada | 80/20 |

## 📊 Resultados experimentais

<div align="center">

| Indicador | Resultado |
|---|---:|
| Acurácia de treinamento | 98,74% |
| Acurácia de validação | 97,98% |
| **Acurácia de teste** | **98,14%** |
| Taxa de erro | 1,86% |
| Classificações corretas | 9.814 |
| Classificações incorretas | 186 |
| Loss de teste | 0,060357 |
| Parâmetros treináveis | 54.410 |

</div>

### Evolução do treinamento

| Época | Acurácia treino | Acurácia validação | Loss treino | Loss validação |
|---:|---:|---:|---:|---:|
| 1 | 93,240% | 96,675% | 0,239347 | 0,115098 |
| 2 | 97,460% | 97,533% | 0,087496 | 0,083880 |
| 3 | 98,115% | 97,950% | 0,065349 | 0,074942 |
| 4 | 98,485% | 97,992% | 0,053674 | 0,071913 |
| 5 | 98,735% | 97,983% | 0,045205 | 0,071109 |

### Desempenho por dígito

| Dígito | Taxa de reconhecimento (Recall) |
|---:|---:|
| 0 | 99,18% |
| 1 | 99,82% |
| 2 | 97,58% |
| 3 | 98,12% |
| 4 | 99,80% |
| 5 | 99,10% |
| 6 | 96,87% |
| 7 | 97,18% |
| 8 | 97,95% |
| 9 | 95,74% |


### Visualização dos resultados experimentais

#### Evolução da acurácia

<p align="center">
  <img src="resultados/acuracia.png" width="850" alt="Evolução da acurácia">
</p>

A evolução da acurácia demonstra o aprendizado progressivo da CNN,
atingindo 98,74% no treinamento e 97,98% na validação.

#### Evolução da função de perda (Loss)

<p align="center">
  <img src="resultados/perda.png" width="850" alt="Evolução da função de perda">
</p>

A redução da função de perda ao longo das cinco épocas evidencia
a evolução do processo de aprendizagem da rede neural.

#### Matriz de confusão

<p align="center">
  <img src="resultados/matriz.png" width="650" alt="Matriz de confusão MNIST">
</p>

O modelo classificou corretamente 9.814 das 10.000 imagens
do conjunto de teste independente, alcançando uma acurácia
de 98,14% e uma taxa de erro de 1,86%.

### Dados experimentais

Os resultados numéricos estão disponíveis para consulta,
auditoria e reprodução das análises.

| Arquivo | Descrição |
|---|---|
| [Histórico de treinamento](resultados/historico_treinamento.csv) | Acurácia e perda por época |
| [Distribuição das classes](resultados/distribuicao_classes.csv) | Separação estratificada dos dados |
| [Matriz de confusão](resultados/matriz_confusao.csv) | Resultados por classe |
| [Métricas experimentais](resultados/metricas.json) | Indicadores finais do modelo |


### Análise dos resultados

- Redução progressiva da função de perda.
- Acurácia de teste superior a 98%.
- Diferença entre treino e validação de 0,75 ponto percentual.
- Ausência de evidências de sobreajuste significativo nas cinco épocas.
- Consistência entre a matriz de confusão e a acurácia de teste.
- Todas as classes apresentaram reconhecimento superior a 95%.

## ✅ Validação experimental

O notebook incorpora verificações automáticas para conferir:

- Dimensões das matrizes.
- Operações de convolução, ReLU e pooling.
- Separação dos conjuntos de treinamento e validação.
- Ausência de sobreposição de índices.
- Normalização das imagens.
- Quantidade de parâmetros treináveis.
- Probabilidades produzidas pela Softmax.
- Consistência da matriz de confusão.
- Correspondência entre acurácia, acertos e erros.

Resultado registrado na execução:

```text
=== RESULTADOS FINAIS ===

Treino: 98.74%
Validação: 97.98%
Teste: 98.14%
Loss de teste: 0.060357
Acertos: 9814/10000
Erros: 186/10000 (1.86%)

[OK] Verificações de consistência dos resultados aprovadas.
```

## 🛠️ Tecnologias utilizadas

| Tecnologia | Aplicação |
|---|---|
| Python | Linguagem de desenvolvimento |
| NumPy | Operações matemáticas e matriciais |
| TensorFlow | Treinamento e avaliação da CNN |
| Keras | Construção da arquitetura neural |
| Scikit-learn | Separação estratificada dos dados |
| Matplotlib | Visualização dos resultados |
| Google Colab | Ambiente de desenvolvimento experimental |
| Git e GitHub | Controle de versão e documentação |
| LaTeX | Elaboração do relatório acadêmico |

## 📂 Estrutura atual do repositório

```text

UEMG-SI3-Laboratorio-03-CNN/
│
├── notebooks/
│   └── Laboratorio_3_SI3_V2_Colab.ipynb
│
├── resultados/
│   ├── acuracia.png
│   ├── perda.png
│   ├── matriz.png
│   ├── historico_treinamento.csv
│   ├── distribuicao_classes.csv
│   ├── matriz_confusao.csv
│   └── metricas.json
│
├── src/
│   └── Laboratorio_3_SI3_V2.py
│
├── Relatorio_Laboratorio_3_SI3.pdf
├── Relatorio_Laboratorio_3_SI3_Overleaf.zip
├── .gitignore
└── README.md

```

## 🚀 Como executar

### Google Colab

1. Clique no botão abaixo.
2. Abra o notebook.
3. Selecione Ambiente de execução.
4. Clique em Executar tudo.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dev-Cleyton/UEMG-SI3-Laboratorio-03-CNN/blob/main/notebooks/Laboratorio_3_SI3_V2_Colab.ipynb)


## 📑 Documentação acadêmica

O relatório técnico apresenta a fundamentação teórica,
metodologia, desenvolvimento, resultados experimentais,
análise de desempenho e conclusão das atividades realizadas.

| Documento | Acesso |
|---|---|
| Relatório acadêmico completo (PDF) | [Visualizar relatório](Relatorio_Laboratorio_3_SI3.pdf) |
| Projeto LaTeX editável | [Baixar projeto Overleaf](Relatorio_Laboratorio_3_SI3_Overleaf.zip) |
| Notebook experimental | [Visualizar notebook](notebooks/Laboratorio_3_SI3_V2_Colab.ipynb) |
| Código-fonte Python | [Visualizar código](src/Laboratorio_3_SI3_V2.py) |

O relatório foi desenvolvido em LaTeX e os experimentos
foram executados no Google Colab, garantindo documentação
e rastreabilidade dos resultados obtidos.


### Clonar o repositório

```bash
git clone https://github.com/Dev-Cleyton/UEMG-SI3-Laboratorio-03-CNN.git

cd UEMG-SI3-Laboratorio-03-CNN
```

### Dependências

```bash
pip install numpy tensorflow matplotlib scikit-learn jupyter
```

Os resultados podem apresentar pequenas diferenças dependendo
da versão das bibliotecas e do ambiente computacional.

## 📝 Conclusão

O desenvolvimento deste laboratório possibilitou compreender
os fundamentos matemáticos e computacionais das Redes Neurais
Convolucionais.

A implementação manual das operações de convolução, ReLU e
Max Pooling permitiu visualizar o processo de extração de
características e redução dimensional.

A CNN desenvolvida apresentou acurácia de 98,14% no conjunto
de teste independente, demonstrando capacidade satisfatória
de reconhecimento e generalização dos dígitos manuscritos.

Os resultados experimentais atenderam aos objetivos técnicos
estabelecidos no trabalho acadêmico.

## 📚 Referências

- Material didático da disciplina de Sistemas Inteligentes III — UEMG.
- [TensorFlow](https://www.tensorflow.org/)
- [Keras](https://keras.io/)
- [MNIST Dataset](https://keras.io/api/datasets/mnist/)
- [NumPy](https://numpy.org/)
- [Scikit-learn](https://scikit-learn.org/)

## 📄 Finalidade acadêmica

Projeto desenvolvido para fins educacionais como parte das
atividades do curso de Engenharia da Computação da UEMG.

---

<div align="center">

**Universidade do Estado de Minas Gerais — UEMG**

Engenharia da Computação | Sistemas Inteligentes III | 2026

Desenvolvido por Cleyton Junior Dos Santos e Felipe Mauro da Silva.

</div>
