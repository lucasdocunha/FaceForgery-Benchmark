#!/usr/bin/env python3
"""Avaliação integral (181.947 imagens) dos modelos de Fusão Lateral no Test-Hard (test_d).

Carrega múltiplos modelos por passada no DataLoader (compartilhando decodificação JPEG),
gera `predictions_test_d.csv`, atualiza `metrics_test_d.csv` e `fusion_diagnostics.json`,
e valida paridade numérica nas 5.000 primeiras imagens contra o resultado 5k anterior.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import ImageFile
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", "/media/ssd2/lucas.ocunha/datasets/phase1")
os.environ.setdefault("TCC_MODELS_ROOT", str(ROOT_DIR / "models"))

from scripts.train_lateral_fusion import (
    RawRGBDataset,
    compute_metrics,
    load_trainable_checkpoint,
)
from src.data.paths import data_root, models_root
from src.models.lateral_fusion import build_lateral_fusion_model
from src.models.multibranch_lateral import build_multibranch_lateral

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eval_lateral_test_hard_full")

DEFAULT_CONSOLIDATED_CSV = ROOT_DIR / "tables" / "resultados_fusao_lateral_e_moe.csv"
DEFAULT_TEST_D_DIR = Path("/media/ssd2/lucas.ocunha/datasets/phase1/test_d")


@dataclass
class ModelSpec:
    modelo_id: str
    seed: int
    regime: str
    ckpt_path: Path
    results_dir: Path
    family: str
    base_mode: str
    fusion_mode: str
    aux_mode: Optional[str]
    branches: Optional[List[str]]
    base_checkpoint: Path
    freeze_head: bool
    val_threshold: float
    prev_5k_auc: Optional[float]


def discover_lateral_models(
    consolidated_csv: Path,
    selected_models: Optional[List[str]] = None,
) -> List[ModelSpec]:
    df = pd.read_csv(consolidated_csv)
    lat_df = df[df["modelo_id"].astype(str).str.startswith("lateral_")].copy()
    if selected_models:
        wanted = set(selected_models)
        lat_df = lat_df[lat_df["modelo_id"].isin(wanted)]

    specs: List[ModelSpec] = []
    for _, row in lat_df.iterrows():
        mid = str(row["modelo_id"])
        seed = int(row["seed"])
        regime = "finetune_robust"
        seed_dir = models_root() / mid / regime / f"seed_{seed}"
        ckpt_path = seed_dir / "weights" / "best.pth"
        results_dir = seed_dir / "results"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint não encontrado: {ckpt_path}")

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        fusion_mode = str(payload["fusion_mode"])
        family = str(payload.get("family", "dino"))
        base_mode = str(payload.get("base_mode", "rgb"))
        aux_mode = payload.get("aux_mode")
        branches = payload.get("branches")
        base_ckpt = Path(payload["base_checkpoint"])
        freeze_head = bool(payload.get("freeze_head", False))
        val_th = float(payload["val_threshold"])

        prev_5k_auc: Optional[float] = None
        old_metrics_path = results_dir / "metrics_test_d.csv"
        if old_metrics_path.exists():
            old_df = pd.read_csv(old_metrics_path)
            if len(old_df) > 0:
                r0 = old_df.iloc[0]
                n_old = int(r0["tp"] + r0["fp"] + r0["fn"] + r0["tn"])
                if n_old == 5000:
                    prev_5k_auc = float(r0["auc"])

        specs.append(
            ModelSpec(
                modelo_id=mid,
                seed=seed,
                regime=regime,
                ckpt_path=ckpt_path,
                results_dir=results_dir,
                family=family,
                base_mode=base_mode,
                fusion_mode=fusion_mode,
                aux_mode=str(aux_mode) if aux_mode is not None else None,
                branches=[str(b) for b in branches] if branches is not None else None,
                base_checkpoint=base_ckpt,
                freeze_head=freeze_head,
                val_threshold=val_th,
                prev_5k_auc=prev_5k_auc,
            )
        )
    return specs


def instantiate_and_load(spec: ModelSpec, device: torch.device) -> torch.nn.Module:
    if spec.fusion_mode == "multibranch_zero_conv":
        assert spec.branches is not None
        model = build_multibranch_lateral(
            family=spec.family,  # type: ignore[arg-type]
            branch_modes=spec.branches,  # type: ignore[arg-type]
            checkpoint_path=spec.base_checkpoint,
            freeze_head=spec.freeze_head,
            branch_dropout=0.15,
        )
    else:
        assert spec.aux_mode is not None
        model = build_lateral_fusion_model(
            family=spec.family,  # type: ignore[arg-type]
            base_mode=spec.base_mode,  # type: ignore[arg-type]
            aux_mode=spec.aux_mode,  # type: ignore[arg-type]
            fusion_mode=spec.fusion_mode,  # type: ignore[arg-type]
            checkpoint_path=spec.base_checkpoint,
            freeze_head=spec.freeze_head,
            aux_dropout=0.1,
        )
    model = model.to(device)
    load_trainable_checkpoint(model, spec.ckpt_path, device)
    model.eval()
    model.reset_diagnostics()
    return model


def evaluate_group(
    specs: List[ModelSpec],
    loader: DataLoader,
    device: torch.device,
    total_samples: int,
) -> List[Dict]:
    logger.info(f"Carregando grupo de {len(specs)} modelos em {device}...")
    models: List[Tuple[ModelSpec, torch.nn.Module]] = []
    for spec in specs:
        m = instantiate_and_load(spec, device)
        models.append((spec, m))
        logger.info(f"  ✓ Carregado: {spec.modelo_id} ({spec.family} / {spec.fusion_mode})")

    gc.collect()
    if device.type == "cuda":
        alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
        logger.info(f"VRAM alocada após carregar {len(models)} modelos: {alloc_gb:.2f} GB")

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    ids_arr = np.empty(total_samples, dtype=np.int64)
    y_true_arr = np.empty(total_samples, dtype=np.int64)
    probs_by_model = {
        spec.modelo_id: np.empty(total_samples, dtype=np.float32) for spec, _ in models
    }

    t0 = time.time()
    offset = 0
    num_batches = len(loader)
    log_every = max(1, num_batches // 10)

    with torch.no_grad():
        for step, (x, y, idx) in enumerate(loader, 1):
            bsz = x.shape[0]
            x = x.to(device, non_blocking=True)
            ids_arr[offset : offset + bsz] = idx.numpy()
            y_true_arr[offset : offset + bsz] = y.numpy()

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                for spec, m in models:
                    logits = m(x)
                    probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
                    probs_by_model[spec.modelo_id][offset : offset + bsz] = probs

            offset += bsz
            if step % log_every == 0 or step == num_batches:
                elapsed = time.time() - t0
                rate = offset / max(elapsed, 1e-6)
                eta = (total_samples - offset) / max(rate, 1e-6)
                logger.info(
                    f"  Progresso: {offset}/{total_samples} ({100.0 * offset / total_samples:5.1f}%) | "
                    f"{rate:.1f} img/s ({len(models)} modelos) | ETA: {eta / 60.0:.1f} min"
                )

    assert offset == total_samples, f"Esperado {total_samples} amostras, processado {offset}"
    total_sec = time.time() - t0
    logger.info(f"Grupo de {len(models)} modelos concluído em {total_sec / 60.0:.2f} min.")

    summary_rows: List[Dict] = []
    for spec, m in models:
        probs = probs_by_model[spec.modelo_id].astype(np.float64)
        metrics = compute_metrics(y_true_arr, probs, threshold=spec.val_threshold)
        diag = m.get_fusion_diagnostics()

        # Checagem de paridade nas 5.000 primeiras imagens
        first_5k_auc = float(roc_auc_score(y_true_arr[:5000], probs[:5000]))
        diff_5k = (
            abs(first_5k_auc - spec.prev_5k_auc) if spec.prev_5k_auc is not None else float("nan")
        )

        # 1. Salvar predictions_test_d.csv (mesmo formato dos baselines)
        y_pred = (probs >= spec.val_threshold).astype(np.int64)
        pred_df = pd.DataFrame(
            {
                "id": ids_arr,
                "y_true": y_true_arr,
                "y_pred": y_pred,
                "prob_pos": probs,
            }
        )
        spec.results_dir.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(spec.results_dir / "predictions_test_d.csv", index=False)

        # 2. Atualizar metrics_test_d.csv (preservando schema exato)
        if spec.fusion_mode == "multibranch_zero_conv":
            assert spec.branches is not None
            row_out = {
                "model": spec.modelo_id,
                "family": spec.family,
                "branches": "+".join(spec.branches),
                "seed": spec.seed,
                "split": "test_d",
                **metrics,
            }
        else:
            row_out = {
                "model": spec.modelo_id,
                "fusion_mode": spec.fusion_mode,
                "aux_mode": spec.aux_mode,
                "regime": spec.regime,
                "seed": spec.seed,
                "split": "test_d",
                **metrics,
            }
        pd.DataFrame([row_out]).to_csv(spec.results_dir / "metrics_test_d.csv", index=False)

        # 3. Atualizar fusion_diagnostics.json["test_hard"]
        diag_path = spec.results_dir / "fusion_diagnostics.json"
        if diag_path.exists():
            diag_report = json.loads(diag_path.read_text())
        else:
            diag_report = {}
        diag_report["test_hard"] = diag
        diag_path.write_text(json.dumps(diag_report, indent=2))

        logger.info(
            f"  ✅ {spec.modelo_id:42s} | Full AUC: {metrics['auc']*100:.2f}% "
            f"| 5k check: {first_5k_auc*100:.2f}% vs prev "
            f"{(spec.prev_5k_auc*100 if spec.prev_5k_auc is not None else float('nan')):.2f}% "
            f"(Δ={diff_5k*100:.4f} pp) | N={metrics['tp']+metrics['fp']+metrics['fn']+metrics['tn']}"
        )

        summary_rows.append(
            {
                "modelo_id": spec.modelo_id,
                "family": spec.family,
                "fusion_mode": spec.fusion_mode,
                "seed": spec.seed,
                "n_samples": int(metrics["tp"] + metrics["fp"] + metrics["fn"] + metrics["tn"]),
                "prev_5k_auc": spec.prev_5k_auc,
                "check_5k_auc": first_5k_auc,
                "diff_5k_auc": diff_5k,
                "full_test_d_auc": metrics["auc"],
                "full_test_d_acc": metrics["acc"],
                "full_test_d_f1": metrics["f1"],
                "full_test_d_precision": metrics["precision"],
                "full_test_d_recall": metrics["recall"],
                "full_test_d_specificity": metrics["specificity"],
                "threshold": spec.val_threshold,
            }
        )

    del models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Avalia todos os modelos de fusão lateral no Test-Hard inteiro (181.947 imagens)."
    )
    parser.add_argument("--consolidated-csv", type=Path, default=DEFAULT_CONSOLIDATED_CSV)
    parser.add_argument("--test-d-dir", type=Path, default=DEFAULT_TEST_D_DIR)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=10)
    parser.add_argument("--data-limit", type=int, default=None)
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args()

    all_specs = discover_lateral_models(args.consolidated_csv, args.models)
    if args.num_shards > 1:
        # Interleaved sharding equilibra famílias CLIP/DINO/ResNet entre GPUs
        specs = [s for i, s in enumerate(all_specs) if i % args.num_shards == args.shard_index]
    else:
        specs = all_specs

    if not specs:
        logger.warning("Nenhum modelo selecionado para este shard.")
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(
        f"Shard {args.shard_index}/{args.num_shards}: {len(specs)} modelos | "
        f"Device: {device} | Batch: {args.batch_size} | GroupSize: {args.group_size}"
    )

    test_csv = data_root() / "raw" / "test.csv"
    ds = RawRGBDataset(test_csv, args.test_d_dir, is_train=False, data_limit=args.data_limit)
    total_samples = len(ds)
    logger.info(f"Dataset Test-Hard carregado: {total_samples} imagens ({args.test_d_dir})")

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0 and len(specs) > args.group_size),
    )

    all_rows: List[Dict] = []
    for start in range(0, len(specs), args.group_size):
        group = specs[start : start + args.group_size]
        rows = evaluate_group(group, loader, device, total_samples)
        all_rows.extend(rows)

    summary_out = args.summary_out or (
        ROOT_DIR / "logs" / "lateral" / f"eval_test_hard_full_shard_{args.shard_index}.csv"
    )
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(summary_out, index=False)
    logger.info(f"Resumo salvo em: {summary_out}")


if __name__ == "__main__":
    main()
