import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomZoom
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import seaborn as sns

CAMINHO_BASE = "./simpsons"
CATEGORIAS = ['homer', 'bart']
TAMANHO_IMG = 64
EPOCHS = 40
BATCH_SIZE = 32
RANDOM_STATE = 42


def carregar_imagens(caminho_base, categorias, tamanho_img):
    """Carrega e preprocessa as imagens das categorias especificadas."""
    X = []
    y = []

    print("Carregando e processando imagens...")
    for idx, categoria in enumerate(categorias):
        pasta = os.path.join(caminho_base, categoria)
        if not os.path.exists(pasta):
            print(f"Aviso: Pasta '{pasta}' não encontrada. Pulando...")
            continue

        arquivos = os.listdir(pasta)
        print(f"  Categoria '{categoria}': {len(arquivos)} imagens encontradas")

        for arquivo in arquivos:
            caminho_img = os.path.join(pasta, arquivo)
            try:
                img = cv2.imread(caminho_img)
                if img is None:
                    continue

                img = cv2.resize(img, (tamanho_img, tamanho_img))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                X.append(img)
                y.append(idx)
            except Exception as e:
                print(f"  Erro ao processar {arquivo}: {e}")

    if len(X) == 0:
        raise ValueError("Nenhuma imagem foi carregada. Verifique os caminhos.")

    X = np.array(X, dtype=np.float32) / 255.0
    y = np.array(y)

    print(f"Total: {len(X)} imagens carregadas")
    return X, y


def criar_modelo(input_shape, num_classes):
    """Cria a arquitetura do modelo CNN."""
    if num_classes == 2:
        output_units = 1
        output_activation = 'sigmoid'
    else:
        output_units = num_classes
        output_activation = 'softmax'

    modelo = Sequential([
        RandomFlip("horizontal", input_shape=input_shape),
        RandomRotation(0.1),
        RandomZoom(0.1),

        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        Flatten(),

        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),

        Dense(32, activation='relu'),
        BatchNormalization(),
        Dropout(0.4),

        Dense(output_units, activation=output_activation)
    ])

    return modelo


def treinar_modelo(modelo, X_train, y_train, X_test, y_test, num_classes):
    """Treina o modelo com callbacks otimizados."""
    loss_fn = 'binary_crossentropy' if num_classes == 2 else 'categorical_crossentropy'

    modelo.compile(
        optimizer='adam',
        loss=loss_fn,
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            'melhor_modelo.keras',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    print("\nIniciando treinamento...")
    history = modelo.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )

    return history


def plot_resultados(history):
    """Plota gráficos de accuracy e loss."""
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Treino', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validação', linewidth=2)
    plt.title('Acurácia do Modelo', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Treino', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validação', linewidth=2)
    plt.title('Perda (Loss) do Modelo', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('grafico_desempenho.png', dpi=150, bbox_inches='tight')
    print("Gráfico salvo como 'grafico_desempenho.png'")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, categorias):
    """Plota a matriz de confusão."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=categorias, yticklabels=categorias)
    plt.title('Matriz de Confusão', fontsize=14, fontweight='bold')
    plt.xlabel('Previsto')
    plt.ylabel('Real')
    plt.tight_layout()
    plt.savefig('matriz_confusao.png', dpi=150, bbox_inches='tight')
    print("Matriz de confusão salva como 'matriz_confusao.png'")
    plt.close()


def main():
    """Função principal."""
    num_classes = len(CATEGORIAS)

    X, y = carregar_imagens(CAMINHO_BASE, CATEGORIAS, TAMANHO_IMG)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    print(f"\nDados de treino: {len(X_train)} imagens")
    print(f"Dados de teste: {len(X_test)} imagens")

    input_shape = (TAMANHO_IMG, TAMANHO_IMG, 3)
    modelo = criar_modelo(input_shape, num_classes)
    modelo.summary()

    if num_classes > 2:
        y_train_cat = to_categorical(y_train, num_classes)
        y_test_cat = to_categorical(y_test, num_classes)
        history = treinar_modelo(modelo, X_train, y_train_cat, X_test, y_test_cat, num_classes)
        y_pred_probs = modelo.predict(X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_eval = y_test_cat
    else:
        history = treinar_modelo(modelo, X_train, y_train, X_test, y_test, num_classes)
        y_pred_probs = modelo.predict(X_test)
        y_pred = (y_pred_probs.flatten() > 0.5).astype(int)
        y_eval = y_test

    loss, acc = modelo.evaluate(X_test, y_eval)
    print(f"\n{'='*40}")
    print(f"RESULTADO FINAL")
    print(f"{'='*40}")
    print(f"Acurácia no conjunto de teste: {acc * 100:.2f}%")
    print(f"Loss no conjunto de teste: {loss:.4f}")

    print(f"\nRelatório de Classificação:")
    print(classification_report(y_test, y_pred, target_names=CATEGORIAS))

    plot_resultados(history)
    plot_confusion_matrix(y_test, y_pred, CATEGORIAS)

    modelo.save('modelo_simpsons.keras')
    print("\nModelo salvo como 'modelo_simpsons.keras'")
    print("Treinamento concluído!")


if __name__ == "__main__":
    main()
