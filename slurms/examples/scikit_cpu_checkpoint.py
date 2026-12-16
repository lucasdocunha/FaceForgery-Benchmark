#!/usr/bin/env python3
"""Exemplo completo de scikit-learn em CPU multicore no SLURM com Checkpointing & Auto-Resume.

Demonstra os 2 padrões mais comuns em scikit-learn para jobs longos no SLURM:
  1. Treino iterativo (`SGDClassifier` + `partial_fit`): salva estado atômico via `joblib.dump`
     a cada época e retoma automaticamente se o SLURM pausar/interromper o job.
  2. Validação cruzada (`StratifiedKFold` com `RandomForestClassifier` multicore): usa
     `n_jobs = SLURM_CPUS_PER_TASK` (NUNCA `n_jobs=-1`!) e salva o resultado de cada fold
     em disco atomicamente — se cair no fold 3/5, ao reiniciar pula os folds 0..2!
  3. Separação limpa de logs: INFO -> `.out`, WARNING/ERROR -> `.err`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from logging_utils import GracefulSlurmStopper, atomic_save, setup_slurm_logging  # noqa: E402


def run_iterative_sgd_with_resume(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    ckpt_dir: Path,
    stopper: GracefulSlurmStopper,
    logger,
) -> bool:
    """Padrão 1: Modelo iterativo (partial_fit) com checkpoint por época + auto-resume."""
    state_path = ckpt_dir / "sgd_last.joblib"
    best_path = ckpt_dir / "sgd_best.joblib"
    classes = np.array([0, 1])

    if state_path.exists():
        logger.info("[SGD] Checkpoint encontrado em %s — retomando!", state_path)
        payload = joblib.load(state_path)
        clf = payload["model"]
        scaler = payload["scaler"]
        start_epoch = int(payload["epoch"]) + 1
        best_auc = float(payload["best_auc"])
        X_tr_s = scaler.transform(X_train)
        X_va_s = scaler.transform(X_val)
    else:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train)
        X_va_s = scaler.transform(X_val)
        clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, random_state=42)
        start_epoch = 0
        best_auc = 0.0

    if start_epoch >= epochs:
        logger.info("[SGD] Já concluído (%d/%d épocas, melhor AUC=%.2f%%).", start_epoch, epochs, best_auc * 100)
        return True

    rng = np.random.default_rng(42)
    batch_size = 512

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        perm = rng.permutation(len(X_tr_s))
        for start in range(0, len(X_tr_s), batch_size):
            idx = perm[start : start + batch_size]
            clf.partial_fit(X_tr_s[idx], y_train[idx], classes=classes)

        probs = clf.predict_proba(X_va_s)[:, 1]
        auc = float(roc_auc_score(y_val, probs))
        is_best = auc > best_auc
        if is_best:
            best_auc = auc
            atomic_save(best_path, lambda tmp: joblib.dump({"model": clf, "scaler": scaler, "auc": auc}, tmp))

        # Gravação atômica do estado da época
        atomic_save(
            state_path,
            lambda tmp: joblib.dump({"model": clf, "scaler": scaler, "epoch": epoch, "best_auc": best_auc}, tmp),
        )
        logger.info(
            "[SGD] Epoch %02d/%02d (%.2fs) | Val AUC: %.2f%%%s",
            epoch + 1, epochs, time.time() - t0, auc * 100, " [*BEST*]" if is_best else "",
        )

        if stopper.should_stop:
            logger.warning("[SGD] Parando limpo após época %d por sinal %s.", epoch + 1, stopper.received_signal)
            return False

    return True


def run_kfold_rf_with_resume(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int,
    n_jobs: int,
    ckpt_dir: Path,
    stopper: GracefulSlurmStopper,
    logger,
) -> None:
    """Padrão 2: Cross-validation multicore salvando cada fold concluído em disco."""
    folds_dir = ckpt_dir / "rf_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_aucs = []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        metrics_file = folds_dir / f"fold_{fold_idx}_metrics.json"
        model_file = folds_dir / f"fold_{fold_idx}_model.joblib"

        if metrics_file.exists() and model_file.exists():
            saved = json.loads(metrics_file.read_text())
            fold_aucs.append(float(saved["val_auc"]))
            logger.info("[RF CV] Fold %d/%d já concluído (pulado) | Val AUC=%.2f%%", fold_idx + 1, n_splits, saved["val_auc"] * 100)
            continue

        t0 = time.time()
        rf = RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            n_jobs=n_jobs,   # SEMPRE respeita SLURM_CPUS_PER_TASK!
            random_state=42 + fold_idx,
        )
        rf.fit(X[tr_idx], y[tr_idx])
        probs = rf.predict_proba(X[va_idx])[:, 1]
        auc = float(roc_auc_score(y[va_idx], probs))
        fold_aucs.append(auc)

        # Grava modelo e métricas do fold atomicamente
        atomic_save(model_file, lambda tmp: joblib.dump(rf, tmp))
        atomic_save(metrics_file, lambda tmp: tmp.write_text(json.dumps({"fold": fold_idx, "val_auc": auc}, indent=2)))
        logger.info("[RF CV] Fold %d/%d concluído em %.2fs (n_jobs=%d) | Val AUC=%.2f%%", fold_idx + 1, n_splits, time.time() - t0, n_jobs, auc * 100)

        if stopper.should_stop:
            logger.warning("[RF CV] Parando limpo após fold %d/%d por sinal %s.", fold_idx + 1, n_splits, stopper.received_signal)
            return

    logger.info("[RF CV] Concluído! Média %d-fold AUC: %.2f ± %.2f%%", n_splits, np.mean(fold_aucs) * 100, np.std(fold_aucs, ddof=1) * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exemplo scikit-learn CPU multicore + checkpoint no SLURM.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/ex_sklearn")
    args = parser.parse_args()

    logger = setup_slurm_logging("sklearn_slurm")
    stopper = GracefulSlurmStopper(logger=logger)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Iniciando job CPU scikit-learn | n_jobs=%d | epochs=%d | folds=%d", args.n_jobs, args.epochs, args.n_splits)

    X, y = make_classification(n_samples=6000, n_features=30, n_informative=12, random_state=42)
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    ok = run_iterative_sgd_with_resume(X_tr, y_tr, X_va, y_va, args.epochs, ckpt_dir, stopper, logger)
    if ok:
        run_kfold_rf_with_resume(X, y, args.n_splits, args.n_jobs, ckpt_dir, stopper, logger)


if __name__ == "__main__":
    main()
