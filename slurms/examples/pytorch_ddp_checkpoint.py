#!/usr/bin/env python3
"""Exemplo completo de PyTorch (1 GPU, CPU ou Multi-GPU DDP via torchrun) para SLURM.

Demonstra:
  1. Suporte transparente a 1 GPU / CPU (`python ...`) e Multi-GPU DDP (`torchrun --nproc_per_node=2 ...`).
  2. Precisão mista segura (`torch.bfloat16` em GPUs Ampere/RTX 3090+, fallback FP16 com GradScaler).
  3. Checkpoint COMPLETO e ATÔMICO (`last.ckpt`): modelo, otimizador, scheduler, scaler,
     melhor métrica e estados RNG (Python, NumPy, Torch CPU/CUDA) — gravado só pelo rank 0.
  4. Auto-resume automático: se o job for pausado/preemptado/requeue pelo SLURM, basta rodar
     novamente que ele retoma exatamente da época seguinte!
  5. Captura de SIGUSR1 / SIGTERM sincronizada entre todos os ranks via `dist.all_reduce`.
  6. Separação limpa de logs: INFO -> `.out`, WARNING/ERROR -> `.err`.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from logging_utils import GracefulSlurmStopper, atomic_save, setup_slurm_logging  # noqa: E402


def setup_distributed() -> Tuple[int, int, int, torch.device]:
    """Detecta automaticamente se foi lançado via `torchrun` (DDP) ou `python` normal."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        return rank, local_rank, world_size, device

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_stop_flag(local_stop: bool, world_size: int, device: torch.device) -> bool:
    """Garante que TODOS os ranks DDP parem juntos se qualquer rank receber SIGUSR1/SIGTERM."""
    if world_size == 1:
        return local_stop
    flag = torch.tensor([1 if local_stop else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item() > 0)


class DemoNet(nn.Module):
    """Rede simples sintética para demonstrar o ciclo completo de treino + checkpoint."""

    def __init__(self, in_dim: int = 32, hidden_dim: int = 128, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_synthetic_datasets(seed: int, n_train: int = 4096, n_val: int = 1024, dim: int = 32):
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(dim, 1, generator=gen)
    x_tr = torch.randn(n_train, dim, generator=gen)
    y_tr = ((x_tr @ w).squeeze(-1) + 0.5 * torch.randn(n_train, generator=gen) > 0).long()
    x_va = torch.randn(n_val, dim, generator=gen)
    y_va = ((x_va @ w).squeeze(-1) + 0.5 * torch.randn(n_val, generator=gen) > 0).long()
    return TensorDataset(x_tr, y_tr), TensorDataset(x_va, y_va)


def save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    best_val_acc: float,
) -> None:
    """Salva estado completo (atomicamente!) para permitir resume perfeito após pausa no SLURM."""
    raw_model = model.module if isinstance(model, DDP) else model
    state = {
        "epoch": epoch,
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_acc": best_val_acc,
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    atomic_save(path, lambda tmp: torch.save(state, tmp))


def main() -> None:
    parser = argparse.ArgumentParser(description="Exemplo PyTorch SLURM (1 GPU / Multi-GPU DDP + Checkpoint).")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size POR GPU em DDP")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/ex_pytorch")
    args = parser.parse_args()

    rank, local_rank, world_size, device = setup_distributed()
    is_main = (rank == 0)

    logger = setup_slurm_logging("pytorch_slurm", rank=rank, log_only_rank0=True)
    stopper = GracefulSlurmStopper(logger=logger)

    seed_everything(args.seed + rank)
    ckpt_dir = Path(args.ckpt_dir)
    last_ckpt = ckpt_dir / "last.ckpt"
    best_ckpt = ckpt_dir / "best.ckpt"

    logger.info(
        "Iniciando treino PyTorch | world_size=%d | device=%s | epochs=%d | batch_size/GPU=%d | ckpt_dir=%s",
        world_size, device, args.epochs, args.batch_size, ckpt_dir,
    )

    train_ds, val_ds = make_synthetic_datasets(args.seed)
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model: nn.Module = DemoNet().to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    use_cuda = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))

    # --- Auto-Resume automático se `last.ckpt` existir ---
    start_epoch = 0
    best_val_acc = 0.0
    if last_ckpt.exists():
        logger.info("Checkpoint encontrado em %s — retomando treinamento!", last_ckpt)
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        raw_model = model.module if isinstance(model, DDP) else model
        raw_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        best_val_acc = float(ckpt["best_val_acc"])
        start_epoch = int(ckpt["epoch"]) + 1

        # Restaura RNG apenas se compatível com o hardware atual
        if ckpt.get("rng_python") is not None:
            random.setstate(ckpt["rng_python"])
        if ckpt.get("rng_numpy") is not None:
            np.random.set_state(ckpt["rng_numpy"])
        if ckpt.get("rng_torch") is not None:
            torch.set_rng_state(ckpt["rng_torch"].cpu())
        logger.info("Retomando da época %d/%d (melhor Val Acc até aqui: %.2f%%)", start_epoch + 1, args.epochs, best_val_acc * 100)

    if start_epoch >= args.epochs:
        logger.info("Treino já concluído anteriormente (%d/%d épocas). Nada a fazer.", start_epoch, args.epochs)
        cleanup_distributed(world_size)
        return

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        if train_sampler is not None:
            # OBRIGATÓRIO em DDP: garante shuffle diferente a cada época!
            train_sampler.set_epoch(epoch)

        model.train()
        loss_sum = 0.0
        n_batches = 0

        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.detach().item())
            n_batches += 1

            # Checagem de sinal SLURM no meio da época (permite parar rápido antes do timeout!)
            if sync_stop_flag(stopper.should_stop, world_size, device):
                if is_main:
                    save_checkpoint(last_ckpt, epoch - 1, model, optimizer, scheduler, scaler, best_val_acc)
                    logger.warning("Checkpoint de emergência salvo em %s (sinal %s). Encerrando.", last_ckpt, stopper.received_signal)
                cleanup_distributed(world_size)
                return

        scheduler.step()

        # --- Validação agregada entre todas as GPUs ---
        model.eval()
        correct = torch.tensor(0.0, device=device)
        total = torch.tensor(0.0, device=device)
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                preds = model(x).argmax(dim=-1)
                correct += (preds == y).sum()
                total += y.numel()

        if world_size > 1:
            dist.all_reduce(correct, op=dist.ReduceOp.SUM)
            dist.all_reduce(total, op=dist.ReduceOp.SUM)

        val_acc = float((correct / total.clamp_min(1.0)).item())
        avg_loss = loss_sum / max(n_batches, 1)

        # --- Somente rank 0 salva checkpoints e escreve logs ---
        if is_main:
            is_best = val_acc > best_val_acc
            if is_best:
                best_val_acc = val_acc
                raw_model = model.module if isinstance(model, DDP) else model
                atomic_save(best_ckpt, lambda tmp: torch.save(raw_model.state_dict(), tmp))
            save_checkpoint(last_ckpt, epoch, model, optimizer, scheduler, scaler, best_val_acc)
            logger.info(
                "Epoch %02d/%02d (%.2fs) | Train Loss: %.4f | Val Acc: %.2f%% | LR: %.2e%s",
                epoch + 1, args.epochs, time.time() - t0, avg_loss, val_acc * 100,
                scheduler.get_last_lr()[0], " [*BEST*]" if is_best else "",
            )

        if world_size > 1:
            dist.barrier()

    logger.info("Treino concluído! Melhor Val Acc: %.2f%% | Pesos em: %s", best_val_acc * 100, best_ckpt)
    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
