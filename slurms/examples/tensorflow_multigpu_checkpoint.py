#!/usr/bin/env python3
"""Exemplo completo de TensorFlow / Keras (1 GPU, CPU ou Multi-GPU MirroredStrategy) no SLURM.

Demonstra:
  1. Silenciamento de logs C++ do TensorFlow (`TF_CPP_MIN_LOG_LEVEL=2`) para manter `.err` limpo.
  2. `set_memory_growth(True)` para não reservar 100% da VRAM desnecessariamente.
  3. Multi-GPU automático via `tf.distribute.MirroredStrategy()` (usa todas as GPUs alocadas
     pelo SLURM em `CUDA_VISIBLE_DEVICES`; lembre-se que no TF o `batch_size` é GLOBAL!).
  4. Auto-resume nativo do Keras para preempção/pausa no SLURM via `BackupAndRestore(backup_dir=...)`:
     salva modelo + otimizador + época automaticamente e retoma do ponto exato se o job reiniciar!
  5. `ModelCheckpoint` para manter o melhor modelo (`best.keras`), `CSVLogger` para histórico e
     callback customizado que escuta `SIGUSR1` / `SIGTERM` do SLURM (`model.stop_training = True`).
  6. Separação limpa de logs: INFO -> `.out`, WARNING/ERROR -> `.err`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Deve ser definido ANTES de `import tensorflow` para não poluir o arquivo `.err`!
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from logging_utils import GracefulSlurmStopper, setup_slurm_logging  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Exemplo TensorFlow/Keras Multi-GPU + BackupAndRestore no SLURM.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size GLOBAL (dividido entre GPUs no TF)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/ex_tensorflow")
    args = parser.parse_args()

    logger = setup_slurm_logging("tf_slurm")
    stopper = GracefulSlurmStopper(logger=logger)

    try:
        import tensorflow as tf
    except ImportError:
        logger.error("TensorFlow não está instalado neste ambiente Python (`pip install tensorflow`).")
        sys.exit(1)

    tf.keras.utils.set_random_seed(args.seed)

    # Ativa crescimento dinâmico de VRAM em todas as GPUs visíveis ao SLURM
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:
            logger.warning("Não foi possível ativar memory_growth na GPU %s: %s", gpu, exc)

    # Estratégia automática: MirroredStrategy para >=2 GPUs, padrão para 1 GPU ou CPU
    if len(gpus) >= 2:
        strategy = tf.distribute.MirroredStrategy()
        logger.info("Multi-GPU ativo: MirroredStrategy com %d GPUs!", strategy.num_replicas_in_sync)
    else:
        strategy = tf.distribute.get_strategy()
        logger.info("Executando em dispositivo único (%d GPU(s) visível(is)).", len(gpus))

    ckpt_dir = Path(args.ckpt_dir)
    backup_dir = ckpt_dir / "slurm_backup"
    best_model_path = ckpt_dir / "best.keras"
    csv_log_path = ckpt_dir / "history.csv"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Dataset sintético (substitua pelo seu tf.data.Dataset real)
    rng = np.random.default_rng(args.seed)
    w = rng.normal(size=(32, 1)).astype(np.float32)
    X_tr = rng.normal(size=(4096, 32)).astype(np.float32)
    y_tr = ((X_tr @ w).squeeze(-1) + 0.5 * rng.normal(size=4096) > 0).astype(np.float32)
    X_va = rng.normal(size=(1024, 32)).astype(np.float32)
    y_va = ((X_va @ w).squeeze(-1) + 0.5 * rng.normal(size=1024) > 0).astype(np.float32)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
        .shuffle(4096, seed=args.seed)
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_va, y_va))
        .batch(args.batch_size * 2)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Construção e compilação SEMPRE dentro de `strategy.scope()`!
    with strategy.scope():
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(32,)),
            tf.keras.layers.Dense(128, activation="gelu"),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dropout(0.1),
            tf.keras.layers.Dense(128, activation="gelu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=args.lr),
            loss="binary_crossentropy",
            metrics=[tf.keras.metrics.AUC(name="auc"), "accuracy"],
        )

    class SlurmLoggingAndSignalCallback(tf.keras.callbacks.Callback):
        """Loga 1 linha limpa por época no `.out` e para limpo se o SLURM enviar SIGUSR1/SIGTERM."""

        def on_epoch_end(self, epoch: int, logs=None):
            logs = logs or {}
            logger.info(
                "Epoch %02d/%02d | loss=%.4f | val_loss=%.4f | val_auc=%.2f%% | val_acc=%.2f%%",
                epoch + 1, args.epochs,
                logs.get("loss", 0.0), logs.get("val_loss", 0.0),
                logs.get("val_auc", 0.0) * 100.0, logs.get("val_accuracy", 0.0) * 100.0,
            )
            if stopper.should_stop:
                logger.warning(
                    "Parando treino Keras após época %d devido ao sinal %s (backup preservado em %s).",
                    epoch + 1, stopper.received_signal, backup_dir,
                )
                self.model.stop_training = True

    callbacks = [
        # 1) BackupAndRestore: mecanismo OFICIAL do Keras para pausa/requeue no SLURM!
        #    Se o job cair ou parar no meio, ao rodar de novo ele retoma automaticamente da última época.
        #    Ao completar todas as épocas, apaga o backup automaticamente (delete_checkpoint=True).
        tf.keras.callbacks.BackupAndRestore(backup_dir=str(backup_dir), delete_checkpoint=True),
        # 2) Salva o melhor modelo para inferência final
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
        ),
        # 3) Histórico persistente em CSV (append=True preserva épocas anteriores após resume!)
        tf.keras.callbacks.CSVLogger(str(csv_log_path), append=True),
        # 4) Logs limpos no `.out` + parada segura no SIGUSR1
        SlurmLoggingAndSignalCallback(),
    ]

    logger.info("Iniciando fit() | epochs=%d | global_batch=%d | backup_dir=%s", args.epochs, args.batch_size, backup_dir)
    # verbose=0 evita barras de progresso poluindo o .out/.err (nosso callback loga limpo no .out!)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=0)

    if not stopper.should_stop:
        logger.info("Treino TensorFlow concluído! Melhor modelo salvo em: %s", best_model_path)


if __name__ == "__main__":
    main()
