#!/usr/bin/env python3
"""Itens 3 e 5:
- Item 3: Atualiza DINOv3 magnitude (seeds 42 e 123, já retreinadas em bfloat16) em
  tables/benchmark_fourier_robust_por_semente.csv com val_auc, threshold exato,
  test_clean/hard/df40/celeb/ffpp completos (incluindo recall e especificidade no novo limiar).
- Item 5: Preenche test_hard_specificity, celeb_video_specificity, ffpp_video_specificity,
  celeb_rec e ffpp_rec (e ffpp_auc onde ausente) para todas as 30 runs em
  tables/benchmark_srm_only_6familias_30runs.csv.
"""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", "/media/ssd2/lucas.ocunha/datasets/phase1")
os.environ.setdefault("TCC_MODELS_ROOT", str(ROOT_DIR / "models"))
os.environ.setdefault("HF_HOME", "/media/ssd2/lucas.ocunha/.cache/huggingface")

from scripts.train_robust_fourier import RobustFourierDataset  # noqa: E402
from src.data.paths import data_root, models_root  # noqa: E402
from src.models.registry import get_model_spec  # noqa: E402
from src.pipelines.config import load_config  # noqa: E402

SSD2_MODELS = Path("/media/ssd2/lucas.ocunha/models-tcc")
CELEB_CSV = data_root() / "celeb_df" / "test.csv"
CELEB_DIR = Path("/media/ssd2/lucas.ocunha/datasets/celeb_df_crops")
FFPP_CSV = data_root() / "ffpp" / "test.csv"
FFPP_DIR = Path("/media/ssd2/datasets/FaceForensics_crops")


def rec_spec(y_true: np.ndarray, probs: np.ndarray, thr: float) -> Tuple[float, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = (np.asarray(probs, dtype=np.float64) >= thr).astype(np.int64)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return rec, spec


def resolve_run_dir(family: str, mode: str, regime: str, seed: int) -> Tuple[Path, Path]:
    """Retorna (ckpt_path, results_dir) preferindo local se tiver best.pth, senão ssd2."""
    loc = models_root() / family / mode / regime / f"seed_{seed}"
    s2 = SSD2_MODELS / family / mode / regime / f"seed_{seed}"
    ckpt = loc / "weights" / "best.pth"
    if not ckpt.exists():
        ckpt = s2 / "weights" / "best.pth"
    res = loc / "results" if (loc / "results" / "metrics_test_d.csv").exists() else s2 / "results"
    return ckpt, res


def load_model_ckpt(family: str, mode: str, regime: str, seed: int, ckpt: Path, device: torch.device):
    cfg = load_config(
        ROOT_DIR / "configs" / f"{family}.yaml",
        {"model_family": family, "fourier_mode": mode, "regime": regime, "seed": seed},
    )
    spec = get_model_spec(family)
    m = spec.build(cfg).to(device).eval()
    raw = torch.load(ckpt, map_location=device, weights_only=False)
    sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    m.load_state_dict(sd, strict=True)
    return m, int(cfg.image_size)


@torch.no_grad()
def eval_models_on_split(
    models_map: Dict[str, torch.nn.Module],
    csv_path: Path,
    img_dir: Path,
    fourier_mode: str,
    image_size: int,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 6,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    ds = RobustFourierDataset(csv_path, img_dir, fourier_mode=fourier_mode, image_size=image_size, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    n = len(ds)
    y_arr = np.empty(n, dtype=np.int64)
    probs: Dict[str, np.ndarray] = {k: np.empty(n, dtype=np.float32) for k in models_map}
    off = 0
    for x, y, _ in loader:
        bsz = x.shape[0]
        y_arr[off : off + bsz] = y.numpy()
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            for k, m in models_map.items():
                probs[k][off : off + bsz] = torch.softmax(m(x).float(), dim=-1)[:, 1].cpu().numpy()
        off += bsz
    return y_arr[:off], {k: v[:off] for k, v in probs.items()}


def video_metrics(meta_df: pd.DataFrame, p: np.ndarray, group_cols: List[str], label_col: str, thr: float) -> Dict[str, float]:
    tmp = meta_df[group_cols + [label_col]].copy()
    tmp["prob"] = p
    agg = tmp.groupby(group_cols).agg({label_col: "first", "prob": "mean"}).reset_index()
    vy = agg[label_col].to_numpy().astype(int)
    vp = agg["prob"].to_numpy()
    v_auc = float(roc_auc_score(vy, vp))
    v_rec, v_spec = rec_spec(vy, vp, thr)
    f_y = meta_df[label_col].to_numpy().astype(int)
    f_auc = float(roc_auc_score(f_y, p))
    f_rec, f_spec = rec_spec(f_y, p, thr)
    return {
        "frame_auc": f_auc,
        "frame_recall": f_rec,
        "frame_specificity": f_spec,
        "video_auc": v_auc,
        "video_recall": v_rec,
        "video_specificity": v_spec,
        "threshold": thr,
    }


def run_item3(device: torch.device) -> None:
    print("=" * 80, flush=True)
    print("ITEM 3: DINOv3 magnitude seeds 42 & 123 (Celeb-DF + FF++ + atualizar CSV)", flush=True)
    print("=" * 80, flush=True)
    celeb_meta = pd.read_csv(CELEB_CSV)
    ffpp_meta = pd.read_csv(FFPP_CSV)

    models_map = {}
    thrs = {}
    res_dirs = {}
    for s in [42, 123]:
        rdir = models_root() / f"dino/magnitude/finetune_robust/seed_{s}/results"
        ckpt = models_root() / f"dino/magnitude/finetune_robust/seed_{s}/weights/best.pth"
        mv = pd.read_csv(rdir / "metrics_val.csv").iloc[0]
        thrs[s] = float(mv["threshold"])
        res_dirs[s] = rdir
        m, img_sz = load_model_ckpt("dino", "magnitude", "finetune_robust", s, ckpt, device)
        models_map[f"s{s}"] = m

    _, p_cel = eval_models_on_split(models_map, CELEB_CSV, CELEB_DIR, "magnitude", 224, device)
    _, p_ffp = eval_models_on_split(models_map, FFPP_CSV, FFPP_DIR, "magnitude", 224, device)

    del models_map
    gc.collect()
    torch.cuda.empty_cache()

    csv_path = ROOT_DIR / "tables/benchmark_fourier_robust_por_semente.csv"
    df = pd.read_csv(csv_path)

    for s in [42, 123]:
        rdir = res_dirs[s]
        thr = thrs[s]
        cm = video_metrics(celeb_meta, p_cel[f"s{s}"], ["video_id"], "target", thr)
        fm = video_metrics(ffpp_meta, p_ffp[f"s{s}"], ["video_id", "method"], "label", thr)
        pd.DataFrame([cm]).to_csv(rdir / "metrics_celeb_df.csv", index=False)
        pd.DataFrame([fm]).to_csv(rdir / "metrics_ffpp.csv", index=False)

        mv = pd.read_csv(rdir / "metrics_val.csv").iloc[0]
        mt = pd.read_csv(rdir / "metrics_test.csv").iloc[0]
        md = pd.read_csv(rdir / "metrics_test_d.csv").iloc[0]
        m40 = pd.read_csv(rdir / "metrics_df40.csv").iloc[0]

        mask = (df["family"] == "dino") & (df["mode"] == "magnitude") & (df["seed"] == s)
        assert mask.sum() == 1, f"Esperado 1 linha para dino/magnitude s{s}, achou {mask.sum()}"
        idx = df.index[mask][0]

        updates = {
            "threshold": thr,
            "val_auc": float(mv["auc"]),
            "val_acc": float(mv["acc"]),
            "val_recall": float(mv["recall"]),
            "test_clean_auc": float(mt["auc"]),
            "test_clean_acc": float(mt["acc"]),
            "test_clean_recall": float(mt["recall"]),
            "test_clean_specificity": float(mt["specificity"]),
            "test_clean_f1": float(mt["f1"]),
            "test_hard_auc": float(md["auc"]),
            "test_hard_acc": float(md["acc"]),
            "test_hard_recall": float(md["recall"]),
            "test_hard_specificity": float(md["specificity"]),
            "test_hard_f1": float(md["f1"]),
            "df40_p1_auc": float(m40["auc"]),
            "df40_p1_acc": float(m40["acc"]),
            "df40_p1_recall": float(m40["recall"]),
            "df40_p1_specificity": float(m40["specificity"]),
            "df40_p1_f1": float(m40["f1"]),
            "celeb_frame_auc": cm["frame_auc"],
            "celeb_frame_recall": cm["frame_recall"],
            "celeb_video_auc": cm["video_auc"],
            "celeb_video_recall": cm["video_recall"],
            "ffpp_frame_auc": fm["frame_auc"],
            "ffpp_frame_recall": fm["frame_recall"],
            "ffpp_video_auc": fm["video_auc"],
            "ffpp_video_recall": fm["video_recall"],
        }
        for col, val in updates.items():
            if col in df.columns:
                df.at[idx, col] = val
        print(
            f"  ✓ dino/magnitude s{s}: thr={thr:.6f} val_auc={mv['auc']:.4f} "
            f"clean_spec={mt['specificity']:.4f} hard_spec={md['specificity']:.4f} "
            f"celeb_vauc={cm['video_auc']:.4f} (rec={cm['video_recall']:.4f}, spec={cm['video_specificity']:.4f}) "
            f"ffpp_vauc={fm['video_auc']:.4f} (rec={fm['video_recall']:.4f}, spec={fm['video_specificity']:.4f})",
            flush=True,
        )

    df.to_csv(csv_path, index=False)
    print(f"✅ Atualizado {csv_path}", flush=True)


def run_item5(device: torch.device) -> None:
    print("\n" + "=" * 80, flush=True)
    print("ITEM 5: SRM-only 30 runs (test_hard_specificity + celeb/ffpp video rec & spec)", flush=True)
    print("=" * 80, flush=True)

    celeb_meta = pd.read_csv(CELEB_CSV)
    ffpp_meta = pd.read_csv(FFPP_CSV)
    csv_path = ROOT_DIR / "tables/benchmark_srm_only_6familias_30runs.csv"
    df = pd.read_csv(csv_path)

    for col in ("test_hard_specificity", "celeb_video_specificity", "ffpp_video_specificity"):
        if col not in df.columns:
            df[col] = np.nan

    # Agrupa por image_size (224 vs 299) para 1 passagem única por tamanho
    by_size: Dict[int, List[Tuple[int, str, int, Path, Path, float]]] = {}
    for idx, r in df.iterrows():
        fam, s = str(r["family"]), int(r["seed"])
        ckpt, rdir = resolve_run_dir(fam, "srm_only", "finetune_robust", s)
        md = pd.read_csv(rdir / "metrics_test_d.csv").iloc[0]
        df.at[idx, "test_hard_specificity"] = round(float(md["specificity"]) * 100.0, 2)

        # Threshold exato da validação
        mv_path = rdir / "metrics_val.csv"
        if not mv_path.exists():
            mv_path = SSD2_MODELS / f"{fam}/srm_only/finetune_robust/seed_{s}/results/metrics_val.csv"
        thr = float(pd.read_csv(mv_path).iloc[0]["threshold"])

        cfg = load_config(ROOT_DIR / "configs" / f"{fam}.yaml", {"model_family": fam, "fourier_mode": "srm_only"})
        by_size.setdefault(int(cfg.image_size), []).append((idx, fam, s, ckpt, rdir, thr))

    for img_sz, entries in sorted(by_size.items()):
        print(f"  Carregando {len(entries)} modelos SRM-only (img_size={img_sz})...", flush=True)
        models_map = {}
        for idx, fam, s, ckpt, _, _ in entries:
            m, _ = load_model_ckpt(fam, "srm_only", "finetune_robust", s, ckpt, device)
            models_map[f"{fam}_{s}"] = m

        _, p_cel = eval_models_on_split(models_map, CELEB_CSV, CELEB_DIR, "srm_only", img_sz, device, batch_size=192)
        _, p_ffp = eval_models_on_split(models_map, FFPP_CSV, FFPP_DIR, "srm_only", img_sz, device, batch_size=192)

        for idx, fam, s, _, rdir, thr in entries:
            k = f"{fam}_{s}"
            cm = video_metrics(celeb_meta, p_cel[k], ["video_id"], "target", thr)
            fm = video_metrics(ffpp_meta, p_ffp[k], ["video_id", "method"], "label", thr)

            df.at[idx, "celeb_rec"] = round(cm["video_recall"] * 100.0, 2)
            df.at[idx, "celeb_video_specificity"] = round(cm["video_specificity"] * 100.0, 2)
            if pd.isna(df.at[idx, "ffpp_auc"]):
                df.at[idx, "ffpp_auc"] = round(fm["video_auc"] * 100.0, 2)
            df.at[idx, "ffpp_rec"] = round(fm["video_recall"] * 100.0, 2)
            df.at[idx, "ffpp_video_specificity"] = round(fm["video_specificity"] * 100.0, 2)

            # Recalcula media_5_auc caso ffpp_auc estivesse NaN
            aucs = [df.at[idx, c] for c in ("clean_auc", "hard_auc", "df40_auc", "celeb_auc", "ffpp_auc")]
            df.at[idx, "media_5_auc"] = round(float(np.mean(aucs)), 2)

            # Salva também nos resultados locais (sem tocar em /media/ssd2 read-only)
            loc_res = models_root() / f"{fam}/srm_only/finetune_robust/seed_{s}/results"
            if loc_res.exists():
                pd.DataFrame([cm]).to_csv(loc_res / "metrics_celeb_df.csv", index=False)
                pd.DataFrame([fm]).to_csv(loc_res / "metrics_ffpp.csv", index=False)

            print(
                f"    ✓ {fam:9s} s{s:4d}: hard_spec={df.at[idx, 'test_hard_specificity']:5.2f}% | "
                f"celeb rec={df.at[idx, 'celeb_rec']:6.2f}% spec={df.at[idx, 'celeb_video_specificity']:5.2f}% | "
                f"ffpp auc={df.at[idx, 'ffpp_auc']:5.2f}% rec={df.at[idx, 'ffpp_rec']:6.2f}% spec={df.at[idx, 'ffpp_video_specificity']:5.2f}%",
                flush=True,
            )

        del models_map
        gc.collect()
        torch.cuda.empty_cache()

    # Ordem limpa das colunas
    col_order = [
        "family", "seed", "source",
        "clean_auc", "clean_rec",
        "hard_auc", "hard_rec", "test_hard_specificity",
        "df40_auc", "df40_rec",
        "celeb_auc", "celeb_rec", "celeb_video_specificity",
        "ffpp_auc", "ffpp_rec", "ffpp_video_specificity",
        "media_5_auc",
    ]
    df = df[col_order]
    df.to_csv(csv_path, index=False)
    print(f"✅ Atualizado {csv_path} ({len(df)} linhas, zero NaNs={int(df.isna().sum().sum())==0})", flush=True)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    run_item3(device)
    run_item5(device)
    print(f"\n🏁 Itens 3 e 5 concluídos em {(time.time() - t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
