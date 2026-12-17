#!/usr/bin/env python3
"""Avalia Ensembles sistemáticos de modelos de Fusão Lateral em TODAS as 5 sementes canônicas
(42, 123, 2024, 7, 2025) e em TODOS os 5 benchmarks (Clean 182k, Hard 182k integral, DF-40 P1,
Celeb-DF v2 Vídeo, FF++ c23 Vídeo) + Validação (limiar de Youden para Revocação Calibrada).

Usa passagem única por split na GPU (carrega os 10 modelos da semente simultaneamente em ~4 GB VRAM,
lê as imagens do disco 1 única vez por split em bfloat16).

Testa:
  - Controles individuais (BASE CLIP RGB†, BASE DINO RGB†, CLIP ZC-Mag, DINO MB4, etc.)
  - BASE Top-2 Ensemble (CLIP RGB† + DINO RGB† SEM fusão lateral)
  - Same-Backbone Lateral Ensembles (1 único backbone CLIP ou DINO + múltiplos ramos laterais!)
  - Cross-Backbone Lateral Ensembles (Top-2, Top-4, Top-6, Top-8)
  - Regras de fusão: Média Aritmética, Média Geométrica e Média de Logits.

Saídas:
  - tables/benchmark_ensembles_fusao_lateral_por_semente.csv
  - tables/tabela_consolidada_ensembles_fusao_lateral_5seeds.csv / .md
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import recall_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", "/media/ssd2/lucas.ocunha/datasets/phase1")
os.environ.setdefault("TCC_MODELS_ROOT", str(ROOT_DIR / "models"))
os.environ.setdefault("HF_HOME", "/media/ssd2/lucas.ocunha/.cache/huggingface")

from scripts.train_lateral_fusion import RawRGBDataset, load_trainable_checkpoint  # noqa: E402
from src.data.paths import data_root, models_root, phase1_split_root  # noqa: E402
from src.forensics.srm import extract_srm_residuals  # noqa: E402
from src.models.lateral_fusion import build_lateral_fusion_model  # noqa: E402
from src.models.multibranch_lateral import build_multibranch_lateral  # noqa: E402
from src.models.registry import get_model_spec  # noqa: E402
from src.pipelines.config import load_config  # noqa: E402

SEEDS = [42, 123, 2024, 7, 2025]
SSD2_MODELS = Path("/media/ssd2/lucas.ocunha/models-tcc")

LATERAL_MODELS: List[Tuple[str, str]] = [
    ("clip_zc_mag",     "lateral_clip_zero_conv_fft_mag"),
    ("clip_fm_hp",      "lateral_clip_film_fft_highpass"),
    ("clip_zc_srm",     "lateral_clip_zero_conv_srm_only"),
    ("clip_zc_all_srm", "lateral_clip_zero_conv_fourier_all_srm"),
    ("dino_mb4",        "lateral_dino_mb4_mag_hp_phase_srm"),
    ("dino_zc_srm",     "lateral_zero_conv_srm_only"),
    ("dino_fm_hp",      "lateral_film_fft_highpass"),
    ("dino_fm_phase",   "lateral_film_fft_phase"),
]

# (ensemble_id, categoria, descricao, overhead_info, member_keys)
ENSEMBLES: List[Tuple[str, str, str, str, List[str]]] = [
    ("ind_base_clip",      "Individual (Base)",      "CLIP ViT-B/16 RGB† (base)",                   "1 backbone (85.8M)",       ["base_clip_rgb"]),
    ("ind_base_dino",      "Individual (Base)",      "DINOv3 ConvNeXt-B RGB† (base)",               "1 backbone (87.6M)",       ["base_dino_rgb"]),
    ("ind_clip_zc_mag",    "Individual (Lateral)",   "CLIP Zero-Conv + FFT Mag",                    "1 backbone (+1.18%)",      ["clip_zc_mag"]),
    ("ind_dino_mb4",       "Individual (Lateral)",   "DINOv3 MB4 (4 ramos)",                        "1 backbone (+1.89%)",      ["dino_mb4"]),
    ("ens_base_top2",      "Ensemble Base",          "BASE Top-2 (CLIP RGB† + DINO RGB†)",          "2 backbones (173.4M)",     ["base_clip_rgb", "base_dino_rgb"]),
    ("ens_clip_same_2",    "Same-Backbone Lateral",  "CLIP-Only Lateral Top-2 (ZC-Mag + FiLM-HP)",  "1 backbone (+2.46%)",      ["clip_zc_mag", "clip_fm_hp"]),
    ("ens_clip_same_3",    "Same-Backbone Lateral",  "CLIP-Only Lateral Top-3 (Mag+FiLM+SRM)",      "1 backbone (+3.64%)",      ["clip_zc_mag", "clip_fm_hp", "clip_zc_srm"]),
    ("ens_clip_same_4",    "Same-Backbone Lateral",  "CLIP-Only Lateral Top-4 (4 ramos)",           "1 backbone (+4.82%)",      ["clip_zc_mag", "clip_fm_hp", "clip_zc_srm", "clip_zc_all_srm"]),
    ("ens_dino_same_3",    "Same-Backbone Lateral",  "DINO-Only Lateral Top-3 (MB4+SRM+FiLM)",      "1 backbone (+3.80%)",      ["dino_mb4", "dino_zc_srm", "dino_fm_hp"]),
    ("ens_cross_top2_mb4", "Cross-Backbone Lateral", "Top-2 Campeões (CLIP ZC-Mag + DINO MB4)",     "2 backbones (+1.54%)",     ["clip_zc_mag", "dino_mb4"]),
    ("ens_cross_top2_srm", "Cross-Backbone Lateral", "Top-2 Single-Branch (CLIP Mag + DINO SRM)",   "2 backbones (+0.94%)",     ["clip_zc_mag", "dino_zc_srm"]),
    ("ens_cross_top2_flm", "Cross-Backbone Lateral", "Top-2 FiLM (CLIP FiLM-HP + DINO FiLM-HP)",    "2 backbones (+1.24%)",     ["clip_fm_hp", "dino_fm_hp"]),
    ("ens_cross_top2_ph",  "Cross-Backbone Lateral", "Top-2 Hard-Opt (CLIP Mag + DINO FiLM-Phase)", "2 backbones (+1.19%)",     ["clip_zc_mag", "dino_fm_phase"]),
    ("ens_cross_top4",     "Cross-Backbone Lateral", "Top-4 Lateral (CLIP Mag+FiLM + DINO MB4+SRM)","2 backbones (+2.53%)",     ["clip_zc_mag", "clip_fm_hp", "dino_mb4", "dino_zc_srm"]),
    ("ens_cross_top6",     "Cross-Backbone Lateral", "Top-6 Lateral (3 CLIP Lat + 3 DINO Lat)",     "2 backbones (+3.72%)",     ["clip_zc_mag", "clip_fm_hp", "clip_zc_srm", "dino_mb4", "dino_zc_srm", "dino_fm_hp"]),
    ("ens_cross_top8",     "Cross-Backbone Lateral", "Top-8 Lateral (4 CLIP Lat + 4 DINO Lat)",     "2 backbones (+4.91%)",     ["clip_zc_mag", "clip_fm_hp", "clip_zc_srm", "clip_zc_all_srm", "dino_mb4", "dino_zc_srm", "dino_fm_hp", "dino_fm_phase"]),
    ("ens_hybrid_top3_srm","Lateral + SRM Especialista", "Top-3 Híbrido (CLIP ZC-Mag + DINO MB4 + DINO SRM-only)", "3 backbones", ["clip_zc_mag", "dino_mb4", "base_dino_srm"]),
    ("ens_hybrid_top5_srm","Lateral + SRM Especialista", "Top-5 Híbrido (CLIP Mag+FiLM + DINO MB4+SRM + DINO SRM-only)", "3 backbones", ["clip_zc_mag", "clip_fm_hp", "dino_mb4", "dino_zc_srm", "base_dino_srm"]),
]


def load_base_model(family: str, mode: str, seed: int, device: torch.device) -> torch.nn.Module:
    ckpt = SSD2_MODELS / family / mode / "finetune_robust" / f"seed_{seed}" / "weights" / "best.pth"
    if not ckpt.exists():
        ckpt = models_root() / family / mode / "finetune_robust" / f"seed_{seed}" / "weights" / "best.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint base não encontrado: {family}/{mode}/finetune_robust/seed_{seed}")
    cfg = load_config(ROOT_DIR / "configs" / f"{family}.yaml", {"model_family": family, "fourier_mode": mode, "regime": "finetune_robust", "seed": seed})
    spec = get_model_spec(family)
    m = spec.build(cfg).to(device).eval()
    raw = torch.load(ckpt, map_location=device, weights_only=False)
    sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    m.load_state_dict(sd, strict=True)
    return m


def load_lateral_model(exp_name: str, seed: int, device: torch.device) -> torch.nn.Module:
    ckpt = models_root() / exp_name / "finetune_robust" / f"seed_{seed}" / "weights" / "best.pth"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    fmode = str(payload["fusion_mode"])
    fam = str(payload.get("family", "dino"))
    bmode = str(payload.get("base_mode", "rgb"))
    bckpt = Path(payload["base_checkpoint"])
    fhead = bool(payload.get("freeze_head", False))
    if fmode == "multibranch_zero_conv":
        m = build_multibranch_lateral(family=fam, branch_modes=[str(b) for b in payload["branches"]], checkpoint_path=bckpt, freeze_head=fhead, branch_dropout=0.15)  # type: ignore[arg-type]
    else:
        m = build_lateral_fusion_model(family=fam, base_mode=bmode, aux_mode=str(payload["aux_mode"]), fusion_mode=fmode, checkpoint_path=bckpt, freeze_head=fhead, aux_dropout=0.1)  # type: ignore[arg-type]
    m = m.to(device)
    load_trainable_checkpoint(m, ckpt, device)
    m.eval()
    return m


@torch.no_grad()
def run_split_multipass(
    base_rgb_models: Dict[str, torch.nn.Module],
    base_srm_models: Dict[str, torch.nn.Module],
    lat_models: Dict[str, torch.nn.Module],
    loader: DataLoader,
    total_n: int,
    device: torch.device,
    split_name: str,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    y_arr = np.empty(total_n, dtype=np.int64)
    all_keys = list(base_rgb_models) + list(base_srm_models) + list(lat_models)
    probs: Dict[str, np.ndarray] = {k: np.empty(total_n, dtype=np.float32) for k in all_keys}

    t0 = time.time()
    off = 0
    for x, y, _ in loader:
        bsz = x.shape[0]
        y_arr[off : off + bsz] = y.numpy()
        x = x.to(device, non_blocking=True)
        x_norm = (x - mean) / std
        x_srm = extract_srm_residuals(x_norm) if base_srm_models else None
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            for k, m in base_rgb_models.items():
                probs[k][off : off + bsz] = torch.softmax(m(x_norm).float(), dim=-1)[:, 1].cpu().numpy()
            for k, m in base_srm_models.items():
                probs[k][off : off + bsz] = torch.softmax(m(x_srm).float(), dim=-1)[:, 1].cpu().numpy()
            for k, m in lat_models.items():
                probs[k][off : off + bsz] = torch.softmax(m(x).float(), dim=-1)[:, 1].cpu().numpy()
        off += bsz
    dt = time.time() - t0
    print(f"    ✓ {split_name:10s}: {off:,} imgs em {dt:.1f}s ({off / max(dt, 1e-6):.0f} img/s)", flush=True)
    return y_arr[:off], {k: v[:off] for k, v in probs.items()}


def fuse(probs_dict: Dict[str, np.ndarray], keys: List[str], rule: str) -> np.ndarray:
    arrs = [np.clip(probs_dict[k].astype(np.float64), 1e-6, 1.0 - 1e-6) for k in keys]
    if len(arrs) == 1:
        return arrs[0]
    if rule == "arith":
        return np.mean(arrs, axis=0)
    if rule == "geom":
        return np.exp(np.mean(np.log(arrs), axis=0))
    if rule == "logit":
        logits = [np.log(a / (1.0 - a)) for a in arrs]
        m = np.mean(logits, axis=0)
        return 1.0 / (1.0 + np.exp(-np.clip(m, -40.0, 40.0)))
    raise ValueError(rule)


def best_youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    ths = np.linspace(0.01, 0.99, 99)
    pos = (y == 1)
    neg = (y == 0)
    best_th, best_j = 0.5, -2.0
    for th in ths:
        pred = p >= th
        tpr = float((pred & pos).sum() / max(pos.sum(), 1))
        tnr = float((~pred & neg).sum() / max(neg.sum(), 1))
        j = tpr + tnr - 1.0
        if j > best_j:
            best_j = j
            best_th = float(th)
    return best_th


def video_auc_and_recall(meta_df: pd.DataFrame, p: np.ndarray, group_cols: List[str], label_col: str, th: float) -> Tuple[float, float]:
    tmp = meta_df[group_cols + [label_col]].copy()
    tmp["prob"] = p
    agg = tmp.groupby(group_cols).agg({label_col: "first", "prob": "mean"}).reset_index()
    yt = agg[label_col].to_numpy().astype(int)
    yp = agg["prob"].to_numpy()
    auc = float(roc_auc_score(yt, yp)) * 100.0
    rec = float(recall_score(yt, (yp >= th).astype(int), zero_division=0)) * 100.0
    return auc, rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    raw_dir = data_root() / "raw"
    celeb_csv = data_root() / "celeb_df" / "test.csv"
    ffpp_csv = data_root() / "ffpp" / "test.csv"
    df_celeb_meta = pd.read_csv(celeb_csv)
    df_ffpp_meta = pd.read_csv(ffpp_csv)

    splits = [
        ("val",      RawRGBDataset(raw_dir / "val.csv",  phase1_split_root("val"),  is_train=False)),
        ("clean",    RawRGBDataset(raw_dir / "test.csv", phase1_split_root("test"), is_train=False)),
        ("hard",     RawRGBDataset(raw_dir / "test.csv", Path("/media/ssd2/lucas.ocunha/datasets/phase1/test_d"), is_train=False)),
        ("df40",     RawRGBDataset(data_root() / "df40" / "test.csv", Path(""), is_train=False)),
        ("celeb_df", RawRGBDataset(celeb_csv, Path("/media/ssd2/lucas.ocunha/datasets/celeb_df_crops"), is_train=False)),
        ("ffpp",     RawRGBDataset(ffpp_csv,  Path("/media/ssd2/datasets/FaceForensics_crops"), is_train=False)),
    ]
    loaders = [
        (name, DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True), len(ds))
        for name, ds in splits
    ]

    all_rows: List[dict] = []
    t_all = time.time()

    for seed in args.seeds:
        print("=" * 88, flush=True)
        print(f"🚀 ENSEMBLES FUSÃO LATERAL — SEED {seed} (11 modelos em 1 passada/split)", flush=True)
        print("=" * 88, flush=True)

        base_rgb_models = {
            "base_clip_rgb": load_base_model("clip", "none", seed, device),
            "base_dino_rgb": load_base_model("dino", "none", seed, device),
        }
        base_srm_models = {
            "base_dino_srm": load_base_model("dino", "srm_only", seed, device),
        }
        lat_models = {tag: load_lateral_model(ename, seed, device) for tag, ename in LATERAL_MODELS}

        if device.type == "cuda":
            print(f"  VRAM alocada (11 modelos): {torch.cuda.memory_allocated(device)/1024**3:.2f} GB", flush=True)

        split_y: Dict[str, np.ndarray] = {}
        split_p: Dict[str, Dict[str, np.ndarray]] = {}
        for sname, loader, n_tot in loaders:
            y_s, p_s = run_split_multipass(base_rgb_models, base_srm_models, lat_models, loader, n_tot, device, sname)
            split_y[sname] = y_s
            split_p[sname] = p_s

        # Libera modelos da GPU antes da próxima semente
        del base_rgb_models, base_srm_models, lat_models
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Avalia todos os ensembles x regras de fusão
        for ens_id, cat, desc, cost_info, members in ENSEMBLES:
            rules = ["arith"] if len(members) == 1 else ["arith", "geom", "logit"]
            for rule in rules:
                p_val = fuse(split_p["val"], members, rule)
                th = best_youden_threshold(split_y["val"], p_val)

                p_cl = fuse(split_p["clean"], members, rule)
                p_hd = fuse(split_p["hard"], members, rule)
                p_d4 = fuse(split_p["df40"], members, rule)
                p_cb = fuse(split_p["celeb_df"], members, rule)
                p_ff = fuse(split_p["ffpp"], members, rule)

                cl_auc = float(roc_auc_score(split_y["clean"], p_cl)) * 100.0
                cl_rec = float(recall_score(split_y["clean"], (p_cl >= th).astype(int), zero_division=0)) * 100.0
                hd_auc = float(roc_auc_score(split_y["hard"], p_hd)) * 100.0
                hd_rec = float(recall_score(split_y["hard"], (p_hd >= th).astype(int), zero_division=0)) * 100.0
                d4_auc = float(roc_auc_score(split_y["df40"], p_d4)) * 100.0
                d4_rec = float(recall_score(split_y["df40"], (p_d4 >= th).astype(int), zero_division=0)) * 100.0
                cb_auc, cb_rec = video_auc_and_recall(df_celeb_meta, p_cb, ["video_id"], "target", th)
                ff_auc, ff_rec = video_auc_and_recall(df_ffpp_meta, p_ff, ["video_id", "method"], "label", th)

                m5_auc = float(np.mean([cl_auc, hd_auc, d4_auc, cb_auc, ff_auc]))
                m5_rec = float(np.mean([cl_rec, hd_rec, d4_rec, cb_rec, ff_rec]))

                all_rows.append({
                    "ensemble_id": ens_id,
                    "categoria": cat,
                    "descricao": desc,
                    "custo": cost_info,
                    "regra": rule,
                    "seed": seed,
                    "val_threshold": round(th, 4),
                    "clean_auc": round(cl_auc, 2), "clean_recall": round(cl_rec, 2),
                    "hard_auc": round(hd_auc, 2),  "hard_recall": round(hd_rec, 2),
                    "df40_auc": round(d4_auc, 2),  "df40_recall": round(d4_rec, 2),
                    "celeb_auc": round(cb_auc, 2), "celeb_recall": round(cb_rec, 2),
                    "ffpp_auc": round(ff_auc, 2),  "ffpp_recall": round(ff_rec, 2),
                    "media_5_auc": round(m5_auc, 2),
                    "media_5_recall": round(m5_rec, 2),
                })

    df_seed = pd.DataFrame(all_rows)
    out_seed = ROOT_DIR / "tables" / "benchmark_ensembles_fusao_lateral_por_semente.csv"
    df_seed.to_csv(out_seed, index=False)

    # Referências pareadas por semente (BASE Top-2 Logit e Melhor Individual CLIP ZC-Mag)
    ref_base = df_seed[(df_seed["ensemble_id"] == "ens_base_top2") & (df_seed["regra"] == "logit")].set_index("seed")["media_5_auc"]
    ref_ind = df_seed[(df_seed["ensemble_id"] == "ind_clip_zc_mag") & (df_seed["regra"] == "arith")].set_index("seed")["media_5_auc"]

    cons_rows = []
    for (ens_id, rule), grp in df_seed.groupby(["ensemble_id", "regra"], sort=False):
        r0 = grp.iloc[0]
        g = grp.set_index("seed")
        common_b = sorted(set(g.index) & set(ref_base.index))
        d_base = g.loc[common_b, "media_5_auc"] - ref_base.loc[common_b]
        p_base = float(stats.ttest_rel(g.loc[common_b, "media_5_auc"], ref_base.loc[common_b]).pvalue) if len(common_b) >= 2 and d_base.std(ddof=1) > 0 else float("nan")
        wins_b = int((d_base > 0).sum())

        common_i = sorted(set(g.index) & set(ref_ind.index))
        d_ind = g.loc[common_i, "media_5_auc"] - ref_ind.loc[common_i]

        rec = {
            "ensemble_id": ens_id,
            "categoria": r0["categoria"],
            "descricao": r0["descricao"],
            "custo": r0["custo"],
            "regra": rule,
            "n_seeds": len(grp),
        }
        for c in ["clean_auc", "hard_auc", "df40_auc", "celeb_auc", "ffpp_auc", "media_5_auc", "media_5_recall"]:
            rec[f"{c}_mean"] = round(float(grp[c].mean()), 2)
            rec[f"{c}_std"] = round(float(grp[c].std(ddof=1)) if len(grp) > 1 else 0.0, 2)
        rec["delta_vs_base_ens_pp"] = round(float(d_base.mean()), 2)
        rec["wins_vs_base_ens"] = f"{wins_b}/{len(common_b)}"
        rec["p_vs_base_ens"] = round(p_base, 4) if not np.isnan(p_base) else float("nan")
        rec["delta_vs_best_ind_pp"] = round(float(d_ind.mean()), 2)
        cons_rows.append(rec)

    df_cons = pd.DataFrame(cons_rows).sort_values("media_5_auc_mean", ascending=False).reset_index(drop=True)
    out_cons_csv = ROOT_DIR / "tables" / "tabela_consolidada_ensembles_fusao_lateral_5seeds.csv"
    df_cons.to_csv(out_cons_csv, index=False)

    # Markdown (melhor regra de fusão por ensemble_id, ordenado por Média 5 AUC)
    best_per_ens = df_cons.sort_values("media_5_auc_mean", ascending=False).drop_duplicates("ensemble_id", keep="first")
    md = [
        "# Ensembles com Modelos de Fusão Lateral — 5 Sementes × 5 Benchmarks (Test-Hard Integral 181.947)",
        "",
        "> **Protocolo:** 5 sementes canônicas (`42, 123, 2024, 7, 2025`), avaliação integral nos 5 benchmarks (Clean 182k, Hard 182k, DF-40 P1, Celeb-DF Vídeo, FF++ Vídeo), limiar de Youden calibrado na validação, comparação pareada contra o **Ensemble Base sem fusão lateral (`CLIP RGB† + DINO RGB†`)**.",
        "> **Tabela completa (todas as regras `arith`/`geom`/`logit`):** `tables/tabela_consolidada_ensembles_fusao_lateral_5seeds.csv` | **Por semente:** `tables/benchmark_ensembles_fusao_lateral_por_semente.csv`.",
        "",
        "| Categoria | Comitê / Modelo | Custo | Regra | Clean AUC | Hard 182k AUC | DF-40 AUC | Celeb-DF Víd. | FF++ Víd. | **Média 5 AUC** | **Δ vs Base Ens.** (`p`) | Revoc. Média 5 |",
        "| :--- | :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in best_per_ens.iterrows():
        def fm(col):
            return f"{r[col+'_mean']:.2f} ± {r[col+'_std']:.2f}%"
        p_txt = f"p={r['p_vs_base_ens']:.4f}" if not pd.isna(r["p_vs_base_ens"]) else "—"
        md.append(
            f"| {r['categoria']} | **{r['descricao']}** | {r['custo']} | `{r['regra']}` "
            f"| {fm('clean_auc')} | {fm('hard_auc')} | {fm('df40_auc')} | {fm('celeb_auc')} | {fm('ffpp_auc')} "
            f"| **{fm('media_5_auc')}** | **{r['delta_vs_base_ens_pp']:+.2f} pp** ({r['wins_vs_base_ens']}, {p_txt}) | {fm('media_5_recall')} |"
        )

    out_cons_md = ROOT_DIR / "tables" / "tabela_consolidada_ensembles_fusao_lateral_5seeds.md"
    out_cons_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"\n✅ CONCLUÍDO em {(time.time() - t_all)/60:.1f} min!")
    print(f"   • {out_seed}")
    print(f"   • {out_cons_csv}")
    print(f"   • {out_cons_md}")


if __name__ == "__main__":
    main()
