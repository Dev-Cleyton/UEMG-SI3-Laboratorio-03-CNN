# # Laboratório 3 – Redes Neurais Convolucionais (CNN)
# 
# **Disciplina:** Sistemas Inteligentes 3
# **Curso:** Engenharia da Computação
# **Alunos:** Cleyton Junior Dos Santos / Felipe Mauro da Silva
# **Professor:** Itallo Guilherme Machado
# 
# Este notebook está dividido em duas partes:
# 
# 1. **Atividade 1** – Convolução, ReLU e Max Pooling implementados "na mão" com NumPy (sem TensorFlow/Keras).
# 2. **Atividade 2** – Classificação de dígitos manuscritos do MNIST com uma CNN em TensorFlow/Keras, seguindo o material auxiliar.
# 
# > Para executar: `Ambiente de execução → Executar tudo`. (Opcional: `Ambiente de execução → Alterar o tipo de ambiente de execução → GPU` deixa o treino mais rápido, mas na CPU também roda.)

# ---
# ## Atividade 1 – Convolução e Pooling (implementação manual)

import numpy as np

# Só para os prints das matrizes ficarem mais organizados
np.set_printoptions(linewidth=120)

# ### 1. Matriz de entrada 5×5
# Representa uma "imagem" em tons de cinza bem pequena. Escolhi valores que formam uma região
# mais escura à esquerda e mais clara à direita, para que exista uma **borda vertical** no meio
# (fica mais fácil de ver o efeito do kernel).

imagem = np.array([
    [10, 10, 80, 90, 90],
    [10, 20, 80, 90, 80],
    [20, 10, 70, 90, 90],
    [10, 10, 80, 80, 90],
    [20, 10, 90, 90, 80]
])

print("Matriz original (5x5):")
print(imagem)
print("Formato:", imagem.shape)

# ### 2. Máscara (kernel) 2×2
# Kernel com valores positivos e negativos. A coluna da esquerda é `-1` e a da direita é `+1`,
# então ele calcula basicamente **(pixels da direita) − (pixels da esquerda)**. Ou seja, é um
# detector de **bordas verticais** (transição escuro → claro da esquerda para a direita).

kernel = np.array([
    [-1, 1],
    [-1, 1]
])

print("Kernel (2x2):")
print(kernel)

# ### 3. Convolução manual (stride = 1, sem padding)
# Tamanho da saída: `(N - K) / S + 1 = (5 - 2) / 1 + 1 = 4` → matriz **4×4**.
# 
# Obs.: em CNNs o que se chama de "convolução" na prática é a **correlação cruzada**
# (o kernel não é rotacionado em 180°), que é exatamente o que o TensorFlow/Keras faz no `Conv2D`.

def convolucao2d(entrada, kernel, stride=1):
    altura_e, largura_e = entrada.shape
    altura_k, largura_k = kernel.shape

    # Dimensão da saída (sem padding)
    altura_s = (altura_e - altura_k) // stride + 1
    largura_s = (largura_e - largura_k) // stride + 1
    saida = np.zeros((altura_s, largura_s), dtype=np.result_type(entrada.dtype, kernel.dtype, np.int64))

    # Desliza o kernel pela imagem
    for i in range(altura_s):
        for j in range(largura_s):
            lin = i * stride
            col = j * stride
            regiao = entrada[lin:lin + altura_k, col:col + largura_k]   # janela 2x2 atual
            saida[i, j] = np.sum(regiao * kernel)                       # multiplica elemento a elemento e soma
    return saida


conv = convolucao2d(imagem, kernel, stride=1)

# Mostrando o passo a passo da primeira posição para conferir
regiao0 = imagem[0:2, 0:2]
print("Exemplo - posição (0,0):")
print("Região:\n", regiao0)
print("Região * kernel:\n", regiao0 * kernel)
print("Soma =", np.sum(regiao0 * kernel))
print()
print("Resultado da convolução (4x4):")
print(conv)

# ### 4. ReLU
# `relu = np.maximum(matriz, 0)` → valores negativos viram 0, os positivos continuam iguais.

relu = np.maximum(conv, 0)

print("Resultado após ReLU (4x4):")
print(relu)

# ### 5. Max Pooling 2×2 com stride 2
# A matriz 4×4 é dividida em blocos 2×2 sem sobreposição e de cada bloco fica só o maior valor
# → saída **2×2**.

def max_pooling(entrada, tamanho=2, stride=2):
    altura_e, largura_e = entrada.shape
    altura_s = (altura_e - tamanho) // stride + 1
    largura_s = (largura_e - tamanho) // stride + 1
    saida = np.zeros((altura_s, largura_s), dtype=entrada.dtype)

    for i in range(altura_s):
        for j in range(largura_s):
            lin = i * stride
            col = j * stride
            bloco = entrada[lin:lin + tamanho, col:col + tamanho]
            saida[i, j] = np.max(bloco)
    return saida


pool = max_pooling(relu, tamanho=2, stride=2)

print("Resultado do Max Pooling (2x2):")
print(pool)

# Conferência independente: correlação por janelas e pooling por blocos.
conv_ref = np.sum(np.lib.stride_tricks.sliding_window_view(imagem, (2, 2)) * kernel, axis=(-2, -1))
assert np.array_equal(conv, conv_ref)
assert np.array_equal(relu, np.maximum(conv_ref, 0))
assert np.array_equal(pool, relu.reshape(2, 2, 2, 2).max(axis=(1, 3)))
assert (imagem.shape, conv.shape, relu.shape, pool.shape) == ((5,5), (4,4), (4,4), (2,2))
print("[OK] Conferência matemática da Atividade 1 aprovada.")

# ### 6. Resumo de todas as etapas

etapas = [
    ("Matriz original", imagem),
    ("Resultado da convolução", conv),
    ("Resultado após ReLU", relu),
    ("Resultado do pooling", pool),
]

for nome, matriz in etapas:
    print(f"{nome} - {matriz.shape[0]}x{matriz.shape[1]}")
    print(matriz)
    print("-" * 35)

# (Extra) Visualização das etapas como "imagens"
import matplotlib.pyplot as plt

fig, eixos = plt.subplots(1, 4, figsize=(14, 3.5))
for ax, (nome, matriz) in zip(eixos, etapas):
    ax.imshow(matriz, cmap="gray")
    ax.set_title(f"{nome}\n{matriz.shape[0]}x{matriz.shape[1]}", fontsize=10)
    for (i, j), valor in np.ndenumerate(matriz):
        ax.text(j, i, str(valor), ha="center", va="center", color="red", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.show()

# =====================================================================================
# COMENTÁRIOS – papel de cada etapa numa CNN
# =====================================================================================
#
# CONVOLUÇÃO:
#   - O kernel percorre a imagem e, em cada posição, faz a soma dos produtos elemento a
#     elemento. O resultado (mapa de características / feature map) fica com valor alto onde
#     o trecho da imagem "parece" com o padrão do kernel.
#   - Aqui o kernel [[-1, 1], [-1, 1]] detecta bordas verticais: a coluna 1 da saída
#     (transição 10/20 -> 70/80) ficou com valores grandes (~130), enquanto regiões
#     homogêneas deram valores perto de zero ou negativos.
#   - Também reduz um pouco a dimensão: 5x5 -> 4x4, já que sem padding a saída tem
#     (N - K)/S + 1 posições por dimensão.
#   - Numa CNN de verdade os valores do kernel não são escolhidos à mão: eles são os pesos
#     aprendidos no treinamento, e cada filtro aprende um padrão diferente (bordas, curvas...).
#
# ReLU:
#   - Zera os valores negativos e mantém os positivos -> fica só a "ativação" onde o padrão
#     foi encontrado (no exemplo, as transições claro -> escuro, que davam negativo, somem).
#   - Não muda a dimensão (4x4 -> 4x4), mas introduz NÃO LINEARIDADE. Sem ela, várias camadas
#     de convolução empilhadas equivaleriam a uma única operação linear, e a rede não
#     conseguiria aprender padrões complexos.
#
# MAX POOLING (2x2, stride 2):
#   - Pega só o maior valor de cada bloco 2x2, reduzindo a dimensão pela metade em cada
#     direção (4x4 -> 2x2, ou seja, 75% menos valores).
#   - Mantém a característica mais forte de cada região e descarta o resto, o que diminui
#     custo computacional e número de parâmetros das camadas seguintes, ajuda contra
#     overfitting e deixa a rede mais tolerante a pequenos deslocamentos da imagem.
#
# RESUMINDO: 5x5 (25 valores) -> conv 4x4 -> ReLU 4x4 -> pool 2x2 (4 valores).
#   A convolução + ReLU EXTRAEM as características e o pooling RESUME/COMPACTA essa
#   informação. Numa CNN esse bloco se repete várias vezes e no final as características
#   vão para camadas densas que fazem a classificação.
# =====================================================================================

# ---
# ## Atividade 2 – Classificação de Dígitos (MNIST) com CNN
# Seguindo o material auxiliar: carregamento → normalização → arquitetura → compilação →
# treinamento → avaliação → previsão.

# ### 1. Importações e carregamento dos dados

import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt
import numpy as np

# Semente fixa para melhorar a reprodutibilidade.
tf.keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()
from sklearn.model_selection import train_test_split

print("Versão do TensorFlow:", tf.__version__)

(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()

print("Treino:", train_images.shape, train_labels.shape)
print("Teste :", test_images.shape, test_labels.shape)
print("Valor mínimo/máximo dos pixels:", train_images.min(), train_images.max())

# Visualizando algumas imagens do conjunto de treino
plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(train_images[i], cmap="gray")
    plt.title(f"Rótulo: {train_labels[i]}")
    plt.axis("off")
plt.suptitle("Exemplos do MNIST")
plt.tight_layout()
plt.show()

# ### 2. Pré-processamento (reshape + normalização)
# - `reshape` → adiciona o canal (formato `(28, 28, 1)`), que é o que a `Conv2D` espera.
# - `/ 255.0` → pixels passam de 0–255 para 0.0–1.0, o que ajuda a convergência.

# Divisão estratificada das 60.000 imagens originais: 80% treino, 20% validação.
# O conjunto oficial de teste (10.000 imagens) permanece independente.
V = 0.20
indices = np.arange(len(train_labels))
idx_train, idx_val = train_test_split(
    indices, test_size=V, random_state=42, stratify=train_labels
)
assert np.intersect1d(idx_train, idx_val).size == 0
assert len(idx_train) + len(idx_val) == len(indices)
val_images, val_labels = train_images[idx_val], train_labels[idx_val]
train_images, train_labels = train_images[idx_train], train_labels[idx_train]

# Adiciona o canal e normaliza em float32 para economizar memória.
def normalizar(imagens):
    return imagens.reshape(-1, 28, 28, 1).astype(np.float32) / 255.0

train_images = normalizar(train_images)
val_images = normalizar(val_images)
test_images = normalizar(test_images)

assert len(train_images) == len(train_labels) == 48000
assert len(val_images) == len(val_labels) == 12000
assert len(test_images) == len(test_labels) == 10000
for imagens in (train_images, val_images, test_images):
    assert imagens.shape[1:] == (28, 28, 1)
    assert imagens.min() >= 0 and imagens.max() <= 1

print("=== DIVISÃO DOS DADOS ===")
print(f"Treinamento: {len(train_images)} (80% das 60.000)")
print(f"Validação: {len(val_images)} (20% das 60.000)")
print(f"Teste independente: {len(test_images)}")
print("Formato treino/validação/teste:", train_images.shape, val_images.shape, test_images.shape)
print("Dígito | Treino | Validação | Teste")
for d in range(10):
    print(f"{d:6d} | {np.sum(train_labels == d):6d} | {np.sum(val_labels == d):9d} | {np.sum(test_labels == d):5d}")

# ### 3. Construção da CNN
# Usei a estrutura do material auxiliar com os seguintes valores:
# 
# | Parâmetro | Valor | Motivo |
# |---|---|---|
# | F (filtros) | 32 | quantidade comum para a 1ª camada; aprende 32 padrões diferentes |
# | K (kernel) | 3 | filtro 3×3, padrão em CNNs |
# | input_shape (H, W, C) | (28, 28, 1) | imagem 28×28 em tons de cinza |
# | P (pooling) | 2 | reduz 26×26 → 13×13 |
# | N (neurônios de saída) | 10 | uma classe para cada dígito (0 a 9) |
# 
# Formatos: entrada 28×28×1 → Conv2D 26×26×32 → MaxPooling 13×13×32 → Flatten 5408 → Dense 10.

F = 32          # número de filtros
K = 3           # tamanho do kernel (3x3)
H, W, C = 28, 28, 1
P = 2           # tamanho do pooling (2x2)
N = 10          # número de classes

model = models.Sequential([
    layers.Input(shape=(H, W, C)),                    # equivale ao input_shape=(H, W, C) do material
    layers.Conv2D(F, (K, K), activation='relu'),
    layers.MaxPooling2D((P, P)),
    layers.Flatten(),
    layers.Dense(N, activation='softmax')
])

model.summary()
assert model.count_params() == 54410

# ### 4. Compilação
# - `adam`: otimizador adaptativo.
# - `sparse_categorical_crossentropy`: perda para multiclasse com rótulos inteiros (0, 1, ..., 9).
# - `accuracy`: proporção de acertos.

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# ### 5. Treinamento
# Cinco épocas, mantendo o modelo didático original.
# A validação já foi separada; não utilizar validation_split novamente.
E = 5
history = model.fit(
    train_images, train_labels, epochs=E, batch_size=32,
    validation_data=(val_images, val_labels), verbose=1
)

print("Época | Loss treino | Acc treino | Loss val. | Acc val.")
for i in range(E):
    h = history.history
    print(f"{i+1:5d} | {h['loss'][i]:11.6f} | {h['accuracy'][i]:10.6f} | {h['val_loss'][i]:9.6f} | {h['val_accuracy'][i]:8.6f}")

# Curvas de acurácia e perda (treino x validação)
epocas = range(1, E + 1)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(epocas, history.history['accuracy'], 'o-', label='Treino')
plt.plot(epocas, history.history['val_accuracy'], 's-', label='Validação')
plt.title('Acurácia por época')
plt.xlabel('Época'); plt.ylabel('Acurácia')
plt.legend(); plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epocas, history.history['loss'], 'o-', label='Treino')
plt.plot(epocas, history.history['val_loss'], 's-', label='Validação')
plt.title('Perda (loss) por época')
plt.xlabel('Época'); plt.ylabel('Loss')
plt.legend(); plt.grid(True)

plt.tight_layout()
plt.show()

# ### 6. Avaliação no conjunto de teste
# Imagens que o modelo nunca viu → mostra se ele generaliza ou só decorou o treino.

test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"Perda no conjunto de teste: {test_loss:.4f}")
print(f"Acurácia no conjunto de teste: {test_acc:.4f}")

# ### 7. Previsão
# O `predict` retorna, para cada imagem, um vetor com 10 probabilidades (saída da softmax).
# A classe prevista é a de maior probabilidade (`argmax`).

predicoes = model.predict(test_images)
classes_previstas = np.argmax(predicoes, axis=1)
assert predicoes.shape == (len(test_labels), N)
assert np.all(np.isfinite(predicoes))
assert np.allclose(predicoes.sum(axis=1), 1.0, atol=1e-5)

# Detalhando a primeira imagem de teste
print("Probabilidades da 1ª imagem de teste:")
for digito, prob in enumerate(predicoes[0]):
    print(f"  {digito}: {prob:.4f}")
print("Soma das probabilidades:", round(float(np.sum(predicoes[0])), 4))
print(f"Previsto: {classes_previstas[0]} | Real: {test_labels[0]}")

# Mostrando 15 previsões (verde = acertou, vermelho = errou)
plt.figure(figsize=(12, 6))
for i in range(15):
    plt.subplot(3, 5, i + 1)
    plt.imshow(test_images[i].reshape(28, 28), cmap='gray')
    cor = 'green' if classes_previstas[i] == test_labels[i] else 'red'
    confianca = 100 * np.max(predicoes[i])
    plt.title(f"Prev: {classes_previstas[i]} ({confianca:.1f}%)\nReal: {test_labels[i]}", color=cor, fontsize=9)
    plt.axis('off')
plt.suptitle("Previsões no conjunto de teste")
plt.tight_layout()
plt.show()

# Analisando alguns erros do modelo
erros = np.where(classes_previstas != test_labels)[0]
print(f"Total de erros: {len(erros)} de {len(test_labels)} imagens "
      f"({100 * len(erros) / len(test_labels):.2f}%)")

if len(erros) == 0:
    print("Nenhum erro encontrado no teste.")
plt.figure(figsize=(12, 3))
for k, idx in enumerate(erros[:6]):
    plt.subplot(1, 6, k + 1)
    plt.imshow(test_images[idx].reshape(28, 28), cmap='gray')
    plt.title(f"Prev: {classes_previstas[idx]}\nReal: {test_labels[idx]}", color='red', fontsize=9)
    plt.axis('off')
plt.suptitle("Exemplos de erros")
plt.tight_layout()
plt.show()

# Matriz de confusão (feita com NumPy, sem precisar de outra biblioteca)
matriz_conf = np.zeros((10, 10), dtype=int)
for real, prev in zip(test_labels, classes_previstas):
    matriz_conf[real, prev] += 1

plt.figure(figsize=(7, 6))
plt.imshow(matriz_conf, cmap='Blues')
plt.colorbar()
plt.xticks(range(10)); plt.yticks(range(10))
plt.xlabel('Classe prevista'); plt.ylabel('Classe real')
plt.title('Matriz de confusão - MNIST (teste)')
for i in range(10):
    for j in range(10):
        plt.text(j, i, matriz_conf[i, j], ha='center', va='center',
                 color='white' if matriz_conf[i, j] > matriz_conf.max() / 2 else 'black', fontsize=8)
plt.tight_layout()
plt.show()

print("Taxa de acerto por dígito (recall):")
for d in range(10):
    print(f"  {d}: {matriz_conf[d, d] / matriz_conf[d].sum():.4f}")

# ### 8. Conferência dos resultados e conclusão baseada na execução
acertos = int(np.trace(matriz_conf))
total_teste = len(test_labels)
assert matriz_conf.sum() == total_teste
assert np.array_equal(matriz_conf.sum(axis=1), np.bincount(test_labels, minlength=N))
assert acertos == int(np.sum(classes_previstas == test_labels))
assert total_teste - acertos == len(erros)
assert np.isclose(acertos / total_teste, test_acc, atol=1e-6, rtol=0)

print("=== RESULTADOS FINAIS ===")
print(f"Treino: {history.history['accuracy'][-1]*100:.2f}%")
print(f"Validação: {history.history['val_accuracy'][-1]*100:.2f}%")
print(f"Teste: {test_acc*100:.2f}%")
print(f"Loss de teste: {test_loss:.6f}")
print(f"Acertos: {acertos}/{total_teste}")
print(f"Erros: {len(erros)}/{total_teste} ({len(erros)/total_teste*100:.2f}%)")
diferenca = (history.history['accuracy'][-1] - history.history['val_accuracy'][-1])*100
print(f"Diferença treino - validação: {diferenca:+.2f} pontos percentuais")
print("Menor loss de validação na época:", int(np.argmin(history.history['val_loss'])) + 1)
print("Confusões mais frequentes (real -> previsto):")
confusoes = sorted([(int(matriz_conf[i,j]), i, j) for i in range(N)
                   for j in range(N) if i != j and matriz_conf[i,j] > 0], reverse=True)
for quantidade, real, previsto in confusoes[:5]:
    print(f"{real} -> {previsto}: {quantidade} erros")
print("[OK] Verificações de consistência dos resultados aprovadas.")
# A conclusão sobre generalização e possível overfitting deve considerar
# as curvas de loss e acurácia de treino/validação e os valores reais acima.
# Não se presume uma acurácia de 98% antes da execução.
