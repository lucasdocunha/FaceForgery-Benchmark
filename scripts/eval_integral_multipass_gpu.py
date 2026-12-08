#!/usr/bin/env python3
"""Avaliação MULTI-MODELO EM PASSADA ÚNICA (12x mais rápida) na GPU (bfloat16 + SRM/FFT na GPU).

Decodifica as 181.947 imagens do Test-Hard / MFFI Clean apenas 1 vez por grupo de até 8 modelos
simultaneamente na VRAM (RTX 3090 24 GB), eliminando o gargalo de I/O de disco e garantindo
100% de avaliação INTEGRAL (181.947 imagens) + revocação completa em ~40 minutos nas 2 GPUs.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", str(ROOT_DIR / "data"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from scripts.eval_recall_and_bugfixes_gpu import (
    CELEB_CSV,
    CELEB_DIR,
    DF40_CSV,
    FFPP_CSV,
    FFPP_DIR,
    MFFI_CLEAN_DIR,
    MFFI_CSV,
    MFFI_HARD_DIR,
    SSD2_ROOT,
    RawRGBDataset,
    cls_metrics,
    transform_batch_gpu,
    transform_moe_batch_gpu,
)
from src.models.moe_multidomain import build_moe_multidomain
from src.models.registry import MODEL_REGISTRY
from src.pipelines.checkpoints import load_model_from_run, run_from_checkpoint
from src.pipelines.config import TrainingConfig


def make_loader(csv_path: Path, img_dir: Path, batch_size: int, num_workers: int) -> DataLoader:
    ds = RawRGBDataset(csv_path, img_dir, image_size=224)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )


@torch.inference_mode()
def infer_multi_models_single_pass(
    models_specs: list[dict[str, Any]],
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Executa N modelos em 1 única leitura do DataLoader, compartilhando cache de transformações por modo."""
    n_models = len(models_specs)
    all_y: list[np.ndarray] = []
    all_p: list[list[np.ndarray]] = [[] for _ in range(n_models)]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    for bx, by in loader:
        bx = bx.to(device, non_blocking=True)
        all_y.append(by.numpy())
        inp_cache: dict[tuple, torch.Tensor] = {}

        for i, spec in enumerate(models_specs):
            ckey = spec["transform_key"]
            if ckey not in inp_cache:
                if ckey[0] == "moe":
                    inp_cache[ckey] = transform_moe_batch_gpu(bx, ckey[1])
                else:
                    inp_cache[ckey] = transform_batch_gpu(bx, ckey[1], fft_on_normalized=ckey[2])
            inp = inp_cache[ckey]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = spec["model"](inp)
                if isinstance(logits, tuple):
                    logits = logits[0]
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            if np.isnan(probs).any():
                print(f"   ⚠️ AVISO: {int(np.isnan(probs).sum())} NaNs em {spec['tag']}")
            all_p[i].append(np.nan_to_num(probs, nan=0.5))

    y_arr = np.concatenate(all_y).astype(np.int64)
    p_arrs = [np.concatenate(plist).astype(np.float64) for plist in all_p]
    return y_arr, p_arrs


def video_metrics_celeb(y_c: np.ndarray, p_c: np.ndarray, threshold: float, df_celeb: pd.DataFrame) -> tuple[dict, dict]:
    mf = cls_metrics(y_c, p_c, threshold)
    tmp = df_celeb[["video_id", "target"]].copy()
    tmp["prob"] = p_c
    v = tmp.groupby("video_id").agg({"target": "first", "prob": "mean"})
    mv = cls_metrics(v["target"].to_numpy().astype(int), v["prob"].to_numpy(), threshold)
    return mf, mv


def video_metrics_ffpp(y_f: np.ndarray, p_f: np.ndarray, threshold: float, df_ffpp: pd.DataFrame) -> tuple[dict, dict]:
    mf = cls_metrics(y_f, p_f, threshold)
    lcol = "label" if "label" in df_ffpp.columns else "target"
    tmp = df_ffpp[["video_id", "method", lcol]].copy()
    tmp["prob"] = p_f
    v = tmp.groupby(["video_id", "method"]).agg({lcol: "first", "prob": "mean"})
    mv = cls_metrics(v[lcol].to_numpy().astype(int), v["prob"].to_numpy(), threshold)
    return mf, mv


def chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def run_task1_fourier(shard: int, total_shards: int, device: torch.device, loaders: dict, df_celeb: pd.DataFrame, df_ffpp: pd.DataFrame, group_size: int) -> None:
    print(f"\n=== TASK 1 (MULTI-PASS): FOURIER ROBUSTO (43 RUNS) — TEST-HARD INTEGRAL 182k + CELEB + FF++ [shard {shard}/{total_shards}] ===")
    ckpts: list[Path] = []
    for fam in ["clip", "dino", "resnet", "xception"]:
        ckpts.extend(sorted((ROOT_DIR / "models" / fam).glob("*/finetune_robust/seed_*/weights/best.pth")))
    my_ckpts = [c for i, c in enumerate(ckpts) if i % total_shards == shard]

    out_csv = ROOT_DIR / f"tables/eval_fourier_robust_celeb_ffpp_shard_{shard}.csv"
    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str, int]] = set()
    if out_csv.exists() and out_csv.stat().st_size > 0:
        prev = pd.read_csv(out_csv)
        if "test_hard_n" in prev.columns:
            prev = prev[prev["test_hard_n"] == 181947]
            rows = prev.to_dict("records")
            done_keys = {(str(r["family"]), str(r["mode"]), int(r["seed"])) for r in rows}

    pending = []
    for ckpt in my_ckpts:
        run = run_from_checkpoint(ckpt)
        if (run.model_family, run.fourier_mode, int(run.seed)) not in done_keys:
            pending.append((ckpt, run))

    print(f"  Já concluídos (182k): {len(done_keys)} | Pendentes neste shard: {len(pending)}")
    for g_idx, batch in enumerate(chunked(pending, group_size), 1):
        t0 = time.time()
        specs = []
        for ckpt, run in batch:
            m = load_model_from_run(run, device)
            specs.append({
                "model": m,
                "run": run,
                "threshold": float(run.threshold),
                "tag": f"{run.model_family}/{run.fourier_mode}/s{run.seed}",
                "transform_key": ("std", run.fourier_mode, False),
            })
        print(f"  [Grupo {g_idx} | {len(specs)} modelos em 1 passada]: {[s['tag'] for s in specs]}")
        y_td, ps_td = infer_multi_models_single_pass(specs, loaders["mffi_hard"], device)
        y_c, ps_c = infer_multi_models_single_pass(specs, loaders["celeb"], device)
        y_f, ps_f = infer_multi_models_single_pass(specs, loaders["ffpp"], device)

        for i, s in enumerate(specs):
            run = s["run"]
            thr = s["threshold"]
            m_td = cls_metrics(y_td, ps_td[i], thr)
            mc_f, mc_v = video_metrics_celeb(y_c, ps_c[i], thr, df_celeb)
            mf_f, mf_v = video_metrics_ffpp(y_f, ps_f[i], thr, df_ffpp)

            res_dir = run.run_dir / "results"
            pd.DataFrame([{
                "model_family": run.model_family, "fourier_mode": run.fourier_mode,
                "regime": run.regime, "seed": run.seed, "split": "test_d", "threshold": thr,
                "loss": 0.0, "acc": m_td["acc"], "precision": m_td["precision"],
                "recall": m_td["recall"], "f1": m_td["f1"], "auc": m_td["auc"],
                "specificity": m_td["specificity"], "tp": m_td["tp"], "fp": m_td["fp"],
                "fn": m_td["fn"], "tn": m_td["tn"],
            }]).to_csv(res_dir / "metrics_test_d.csv", index=False)

            pd.DataFrame([{
                "frame_auc": mc_f["auc"], "frame_acc": mc_f["acc"], "frame_recall": mc_f["recall"],
                "frame_specificity": mc_f["specificity"], "frame_precision": mc_f["precision"], "frame_f1": mc_f["f1"],
                "video_auc": mc_v["auc"], "video_acc": mc_v["acc"], "video_recall": mc_v["recall"],
                "video_specificity": mc_v["specificity"], "video_f1": mc_v["f1"], "threshold": thr,
            }]).to_csv(res_dir / "metrics_celeb_df.csv", index=False)

            pd.DataFrame([{
                "frame_auc": mf_f["auc"], "frame_acc": mf_f["acc"], "frame_recall": mf_f["recall"],
                "frame_specificity": mf_f["specificity"], "frame_precision": mf_f["precision"], "frame_f1": mf_f["f1"],
                "video_auc": mf_v["auc"], "video_acc": mf_v["acc"], "video_recall": mf_v["recall"],
                "video_specificity": mf_v["specificity"], "video_f1": mf_v["f1"], "threshold": thr,
            }]).to_csv(res_dir / "metrics_ffpp.csv", index=False)

            rows.append({
                "family": run.model_family, "mode": run.fourier_mode, "regime": run.regime, "seed": run.seed,
                "threshold": thr,
                "test_hard_n": m_td["n_samples"], "test_hard_auc": m_td["auc"], "test_hard_recall": m_td["recall"],
                "test_hard_specificity": m_td["specificity"], "test_hard_f1": m_td["f1"],
                "celeb_frame_auc": mc_f["auc"], "celeb_frame_recall": mc_f["recall"],
                "celeb_video_auc": mc_v["auc"], "celeb_video_recall": mc_v["recall"],
                "celeb_video_specificity": mc_v["specificity"], "celeb_video_f1": mc_v["f1"],
                "ffpp_frame_auc": mf_f["auc"], "ffpp_frame_recall": mf_f["recall"],
                "ffpp_video_auc": mf_v["auc"], "ffpp_video_recall": mf_v["recall"],
                "ffpp_video_specificity": mf_v["specificity"], "ffpp_video_f1": mf_v["f1"],
            })
            print(f"    ✓ {s['tag']:28s} | Hard182k={m_td['auc']*100:.2f}%(R:{m_td['recall']*100:.1f}%) CelebV={mc_v['auc']*100:.2f}%(R:{mc_v['recall']*100:.1f}%) FF++V={mf_v['auc']*100:.2f}%(R:{mf_v['recall']*100:.1f}%)")

        pd.DataFrame(rows).to_csv(out_csv, index=False)
        for s in specs:
            del s["model"]
        specs.clear()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  ⏱ Grupo {g_idx} concluído em {time.time() - t0:.1f}s")


def run_task2_moe(shard: int, total_shards: int, device: torch.device, loaders: dict) -> None:
    print(f"\n=== TASK 2 (MULTI-PASS): MOE MULTIDOMÍNIO (10 RUNS REAIS) — TEST-HARD INTEGRAL 182k [shard {shard}/{total_shards}] ===")
    ckpts = []
    for ckpt in sorted((ROOT_DIR / "models").glob("moe_*/scratch_robust/seed_*/weights/best.pth")):
        mt_p = ckpt.parent.parent / "results" / "metrics_test.csv"
        if not mt_p.exists():
            continue
        mt = pd.read_csv(mt_p).iloc[0]
        if int(mt["tp"] + mt["fp"] + mt["fn"] + mt["tn"]) < 1000:
            continue
        ckpts.append(ckpt)

    my_ckpts = [c for i, c in enumerate(ckpts) if i % total_shards == shard]
    if not my_ckpts:
        return
    out_csv = ROOT_DIR / f"tables/eval_moe_test_hard_full_shard_{shard}.csv"
    if out_csv.exists() and len(pd.read_csv(out_csv)) >= len(my_ckpts):
        print(f"  Já concluído ({len(my_ckpts)} MoE 182k) em {out_csv}, pulando.")
        return
    t0 = time.time()
    specs = []
    for ckpt in my_ckpts:
        res_dir = ckpt.parent.parent / "results"
        mt = pd.read_csv(res_dir / "metrics_test.csv").iloc[0]
        family, k, seed = str(mt["family"]), int(mt["num_experts"]), int(mt["seed"])
        model = build_moe_multidomain(
            family=family, num_experts=k, routing_mode="soft", top_k=2,
            model_size="tiny" if family == "dino" else "small",
            mobilenet_variant="small", pretrained=False, dropout=0.2,
        )
        sd = torch.load(ckpt, map_location=device, weights_only=True)
        if "router.norm.weight" not in sd:
            model.router.norm = nn.Identity()
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()
        specs.append({
            "model": model, "res_dir": res_dir, "model_id": str(mt["model"]),
            "family": family, "k": k, "seed": seed, "threshold": float(mt["threshold"]),
            "tag": f"{mt['model']}/s{seed}", "transform_key": ("moe", k, False),
        })

    print(f"  Avaliando {len(specs)} modelos MoE em 1 única passada de 181.947 imagens...")
    y_td, ps_td = infer_multi_models_single_pass(specs, loaders["mffi_hard"], device)
    rows = []
    for i, s in enumerate(specs):
        m_td = cls_metrics(y_td, ps_td[i], s["threshold"])
        pd.DataFrame([{
            "model": s["model_id"], "family": s["family"], "num_experts": s["k"], "regime": "scratch_robust",
            "seed": s["seed"], "split": "test_d", "auc": m_td["auc"], "acc": m_td["acc"],
            "precision": m_td["precision"], "recall": m_td["recall"], "f1": m_td["f1"],
            "specificity": m_td["specificity"], "threshold": s["threshold"],
            "tp": m_td["tp"], "fp": m_td["fp"], "fn": m_td["fn"], "tn": m_td["tn"],
        }]).to_csv(s["res_dir"] / "metrics_test_d.csv", index=False)
        rows.append({
            "modelo_id": s["model_id"], "family": s["family"], "num_experts": s["k"], "seed": s["seed"],
            "n_samples": m_td["n_samples"], "test_hard_auc": m_td["auc"],
            "test_hard_acc": m_td["acc"], "test_hard_recall": m_td["recall"],
            "test_hard_specificity": m_td["specificity"], "test_hard_f1": m_td["f1"],
        })
        print(f"    ✓ {s['tag']:24s} | Hard182k={m_td['auc']*100:.2f}% R={m_td['recall']*100:.1f}%")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    for s in specs:
        del s["model"]
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  ⏱ MoE shard {shard} concluído em {time.time() - t0:.1f}s")


def run_task3_df40_trained(device: torch.device, loaders: dict, df_celeb: pd.DataFrame) -> None:
    print("\n=== TASK 3 (MULTI-PASS): DF-40 TRAINED (2 RUNS) — INTEGRAL 182k + RECALL ===")
    out_csv = ROOT_DIR / "tables/eval_df40_trained_recall.csv"
    if out_csv.exists() and len(pd.read_csv(out_csv)) >= 2:
        print(f"  Já concluído (2 df40_trained 182k) em {out_csv}, pulando.")
        return
    t0 = time.time()
    specs = []
    for exp_dir in sorted((ROOT_DIR / "models/df40_trained").iterdir()):
        if not exp_dir.is_dir():
            continue
        meta_path, ckpt = exp_dir / "cross_dataset_results.json", exp_dir / "weights/best.pth"
        if not meta_path.exists() or not ckpt.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        family, mode, thr = meta["model_family"], meta["fourier_mode"], float(meta["threshold"])
        cfg = TrainingConfig(model_family=family, fourier_mode=mode, regime="finetune", seed=42, in_channels_override=6 if mode == "srm" else 3)
        model = MODEL_REGISTRY[family].build(cfg)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.to(device).eval()
        specs.append({
            "model": model, "exp_name": exp_dir.name, "family": family, "mode": mode, "threshold": thr,
            "tag": exp_dir.name, "transform_key": ("std", mode, True),
        })
    if not specs:
        return
    y_d, ps_d = infer_multi_models_single_pass(specs, loaders["df40"], device)
    y_c, ps_c = infer_multi_models_single_pass(specs, loaders["celeb"], device)
    y_mc, ps_mc = infer_multi_models_single_pass(specs, loaders["mffi_clean"], device)
    y_mh, ps_mh = infer_multi_models_single_pass(specs, loaders["mffi_hard"], device)

    rows = []
    for i, s in enumerate(specs):
        thr = s["threshold"]
        md = cls_metrics(y_d, ps_d[i], thr)
        mc_f, mc_v = video_metrics_celeb(y_c, ps_c[i], thr, df_celeb)
        mmc = cls_metrics(y_mc, ps_mc[i], thr)
        mmh = cls_metrics(y_mh, ps_mh[i], thr)
        rows.append({
            "experiment": s["exp_name"], "model_family": s["family"], "fourier_mode": s["mode"], "threshold": thr,
            "df40_test_auc": md["auc"], "df40_test_acc": md["acc"], "df40_test_recall": md["recall"], "df40_test_specificity": md["specificity"], "df40_test_f1": md["f1"],
            "celeb_frame_auc": mc_f["auc"], "celeb_frame_recall": mc_f["recall"],
            "celeb_video_auc": mc_v["auc"], "celeb_video_acc": mc_v["acc"], "celeb_video_recall": mc_v["recall"], "celeb_video_specificity": mc_v["specificity"],
            "mffi_clean_auc": mmc["auc"], "mffi_clean_acc": mmc["acc"], "mffi_clean_recall": mmc["recall"], "mffi_clean_specificity": mmc["specificity"],
            "mffi_hard_auc": mmh["auc"], "mffi_hard_acc": mmh["acc"], "mffi_hard_recall": mmh["recall"], "mffi_hard_specificity": mmh["specificity"],
        })
        print(f"    ✓ {s['tag']}: DF40 R={md['recall']*100:.1f}% | CelebV R={mc_v['recall']*100:.1f}% | MFFI-C182k R={mmc['recall']*100:.1f}% | MFFI-H182k R={mmh['recall']*100:.1f}%")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    for s in specs:
        del s["model"]
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  ⏱ DF-40 trained concluído em {time.time() - t0:.1f}s")


def run_task4_ssd2_celeb(shard: int, total_shards: int, device: torch.device, loaders: dict, df_celeb: pd.DataFrame, group_size: int) -> None:
    print(f"\n=== TASK 4 (MULTI-PASS): SSD2 46 MODELS CELEB-DF RECALL PATCH [shard {shard}/{total_shards}] ===")
    targets: list[Path] = []
    for fam in ["clip", "dino", "mobilenet", "resnet", "vit", "xception"]:
        for p in sorted((SSD2_ROOT / fam).rglob("metrics_celeb_df.csv")):
            if "recall" not in pd.read_csv(p, nrows=0).columns:
                ckpt = p.parent.parent / "weights/best.pth"
                if ckpt.exists():
                    targets.append(ckpt)
    my_targets = [c for i, c in enumerate(targets) if i % total_shards == shard]
    out_csv = ROOT_DIR / f"tables/eval_ssd2_celeb_recall_patch_shard_{shard}.csv"
    if out_csv.exists() and len(pd.read_csv(out_csv)) >= len(my_targets):
        print(f"  Já concluído ({len(my_targets)} ssd2 Celeb-DF) em {out_csv}, pulando.")
        return
    rows: list[dict[str, Any]] = []

    for g_idx, batch in enumerate(chunked(my_targets, group_size), 1):
        t0 = time.time()
        specs = []
        for ckpt in batch:
            run = run_from_checkpoint(ckpt)
            m = load_model_from_run(run, device)
            specs.append({
                "model": m, "run": run, "threshold": float(run.threshold),
                "tag": f"{run.model_family}/{run.fourier_mode}/s{run.seed}",
                "transform_key": ("std", run.fourier_mode, True),
            })
        y_c, ps_c = infer_multi_models_single_pass(specs, loaders["celeb"], device)
        for i, s in enumerate(specs):
            run = s["run"]
            mc_f, mc_v = video_metrics_celeb(y_c, ps_c[i], s["threshold"], df_celeb)
            rows.append({
                "family": run.model_family, "mode": run.fourier_mode, "regime": run.regime, "seed": run.seed, "threshold": s["threshold"],
                "celeb_frame_auc": mc_f["auc"], "celeb_frame_acc": mc_f["acc"], "celeb_frame_recall": mc_f["recall"],
                "celeb_frame_specificity": mc_f["specificity"], "celeb_frame_precision": mc_f["precision"], "celeb_frame_f1": mc_f["f1"],
                "celeb_video_auc": mc_v["auc"], "celeb_video_acc": mc_v["acc"], "celeb_video_recall": mc_v["recall"],
                "celeb_video_specificity": mc_v["specificity"], "celeb_video_precision": mc_v["precision"], "celeb_video_f1": mc_v["f1"],
            })
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        for s in specs:
            del s["model"]
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  ⏱ SSD2 Celeb grupo {g_idx} ({len(specs)} modelos) em {time.time() - t0:.1f}s")


def run_task5_ffpp_cross(shard: int, total_shards: int, device: torch.device, loaders: dict, df_celeb: pd.DataFrame, group_size: int) -> None:
    print(f"\n=== TASK 5 (MULTI-PASS): FF++ TRAINED (90 RUNS) — INTEGRAL 182k MFFI CLEAN & HARD + CELEB + DF40 [shard {shard}/{total_shards}] ===")
    ckpts = sorted((ROOT_DIR / "models/ffpp_trained").glob("*/*/seed_*/weights/best.pth"))
    my_ckpts = [c for i, c in enumerate(ckpts) if i % total_shards == shard]
    out_csv = ROOT_DIR / f"tables/eval_ffpp_cross_full_shard_{shard}.csv"
    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str, int]] = set()
    if out_csv.exists() and out_csv.stat().st_size > 0:
        prev = pd.read_csv(out_csv)
        if "mffi_hard_n" in prev.columns:
            prev = prev[prev["mffi_hard_n"] == 181947]
            rows = prev.to_dict("records")
            done_keys = {(str(r["family"]), str(r["mode"]), int(r["seed"])) for r in rows}

    pending = []
    for ckpt in my_ckpts:
        rel = ckpt.relative_to(ROOT_DIR / "models/ffpp_trained").parts
        fam, mode, seed = rel[0], rel[1], int(rel[2].replace("seed_", ""))
        if (fam, mode, seed) not in done_keys:
            pending.append((ckpt, fam, mode, seed))

    print(f"  Já concluídos (182k): {len(done_keys)} | Pendentes neste shard: {len(pending)}")
    for g_idx, batch in enumerate(chunked(pending, group_size), 1):
        t0 = time.time()
        specs = []
        for ckpt, fam, mode, seed in batch:
            run_dir = ckpt.parent.parent
            m_val = pd.read_csv(run_dir / "results/metrics_val.csv").iloc[0] if (run_dir / "results/metrics_val.csv").exists() else {}
            m_test = pd.read_csv(run_dir / "results/metrics_test.csv").iloc[0] if (run_dir / "results/metrics_test.csv").exists() else {}
            thr = float(m_test.get("threshold", m_val.get("threshold", 0.5)))
            in_ch = 6 if mode == "srm" else (4 if mode == "concat" else 3)
            cfg = TrainingConfig(model_family=fam, fourier_mode=mode, regime="finetune", seed=seed, in_channels_override=in_ch)
            model = MODEL_REGISTRY[fam].build(cfg)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            model.to(device).eval()
            specs.append({
                "model": model, "family": fam, "mode": mode, "seed": seed, "threshold": thr,
                "m_val": m_val, "m_test": m_test, "tag": f"{fam}/{mode}/s{seed}",
                "transform_key": ("std", mode, True),
            })

        print(f"  [Grupo {g_idx} | {len(specs)} modelos em 1 passada]: {[s['tag'] for s in specs]}")
        y_c, ps_c = infer_multi_models_single_pass(specs, loaders["celeb"], device)
        y_d, ps_d = infer_multi_models_single_pass(specs, loaders["df40"], device)
        y_mc, ps_mc = infer_multi_models_single_pass(specs, loaders["mffi_clean"], device)
        y_mh, ps_mh = infer_multi_models_single_pass(specs, loaders["mffi_hard"], device)

        for i, s in enumerate(specs):
            thr = s["threshold"]
            mc_f, mc_v = video_metrics_celeb(y_c, ps_c[i], thr, df_celeb)
            md = cls_metrics(y_d, ps_d[i], thr)
            mmc = cls_metrics(y_mc, ps_mc[i], thr)
            mmh = cls_metrics(y_mh, ps_mh[i], thr)
            m_val, m_test = s["m_val"], s["m_test"]
            rows.append({
                "family": s["family"], "mode": s["mode"], "seed": s["seed"], "threshold": thr,
                "val_auc_ffpp": float(m_val.get("auc", np.nan)),
                "test_auc_ffpp": float(m_test.get("auc", np.nan)),
                "test_acc_ffpp": float(m_test.get("acc", np.nan)),
                "test_recall_ffpp": float(m_test.get("recall", np.nan)),
                "test_specificity_ffpp": float(m_test.get("specificity", np.nan)),
                "test_f1_ffpp": float(m_test.get("f1", np.nan)),
                "celeb_frame_auc": mc_f["auc"], "celeb_frame_recall": mc_f["recall"],
                "celeb_video_auc": mc_v["auc"], "celeb_video_acc": mc_v["acc"],
                "celeb_video_recall": mc_v["recall"], "celeb_video_specificity": mc_v["specificity"], "celeb_video_f1": mc_v["f1"],
                "df40_auc": md["auc"], "df40_acc": md["acc"], "df40_recall": md["recall"],
                "df40_specificity": md["specificity"], "df40_f1": md["f1"],
                "mffi_clean_n": mmc["n_samples"], "mffi_clean_auc": mmc["auc"], "mffi_clean_acc": mmc["acc"],
                "mffi_clean_recall": mmc["recall"], "mffi_clean_specificity": mmc["specificity"], "mffi_clean_f1": mmc["f1"],
                "mffi_hard_n": mmh["n_samples"], "mffi_hard_auc": mmh["auc"], "mffi_hard_acc": mmh["acc"],
                "mffi_hard_recall": mmh["recall"], "mffi_hard_specificity": mmh["specificity"], "mffi_hard_f1": mmh["f1"],
            })
            print(
                f"    ✓ {s['tag']:22s} | FF++={float(m_test.get('auc',0))*100:.1f}% "
                f"CelebV={mc_v['auc']*100:.1f}%(R:{mc_v['recall']*100:.1f}%) "
                f"DF40={md['auc']*100:.1f}%(R:{md['recall']*100:.1f}%) "
                f"MFFI-C182k={mmc['auc']*100:.1f}%(R:{mmc['recall']*100:.1f}%) "
                f"MFFI-H182k={mmh['auc']*100:.1f}%(R:{mmh['recall']*100:.1f}%)"
            )
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        for s in specs:
            del s["model"]
        specs.clear()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  ⏱ FF++ grupo {g_idx} ({len(batch)} modelos) concluído em {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--total-shards", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--group-size", type=int, default=8)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 MULTI-PASS GPU SWEEP (181.947 INTEGRAL) Shard {args.shard}/{args.total_shards} | bs={args.batch_size} | group={args.group_size} | workers={args.num_workers}")

    df_celeb = pd.read_csv(CELEB_CSV)
    df_ffpp = pd.read_csv(FFPP_CSV)
    loaders = {
        "celeb": make_loader(CELEB_CSV, CELEB_DIR, args.batch_size, args.num_workers),
        "df40": make_loader(DF40_CSV, Path(""), args.batch_size, args.num_workers),
        "ffpp": make_loader(FFPP_CSV, FFPP_DIR, args.batch_size, args.num_workers),
        "mffi_clean": make_loader(MFFI_CSV, MFFI_CLEAN_DIR, args.batch_size, args.num_workers),
        "mffi_hard": make_loader(MFFI_CSV, MFFI_HARD_DIR, args.batch_size, args.num_workers),
    }

    run_task1_fourier(args.shard, args.total_shards, device, loaders, df_celeb, df_ffpp, args.group_size)
    run_task2_moe(args.shard, args.total_shards, device, loaders)
    if args.shard == 0:
        run_task3_df40_trained(device, loaders, df_celeb)
    run_task4_ssd2_celeb(args.shard, args.total_shards, device, loaders, df_celeb, args.group_size)
    run_task5_ffpp_cross(args.shard, args.total_shards, device, loaders, df_celeb, args.group_size)
    print(f"\n🎉 MULTI-PASS GPU SWEEP SHARD {args.shard}/{args.total_shards} 100% CONCLUÍDO!")


if __name__ == "__main__":
    main()
