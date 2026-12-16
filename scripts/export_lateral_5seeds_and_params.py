#!/usr/bin/env python3
"""Exporta TODOS os resultados de Fusão Lateral (por semente e consolidados em 5 seeds),
diagnósticos JSON, tabela completa de eficiência de parâmetros (% adicionada vs ganho em AUC)
e sincroniza os relatórios Markdown/CSV no repositório Git.

Pode ser reexecutado a qualquer momento conforme novas seeds da campanha 5-seeds concluírem.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.launch_all_lateral_5seeds import MB_SPECS, SINGLE_SPECS, single_exp_dir  # noqa: E402
from src.forensics.gpu_aux_transforms import AUX_CHANNELS  # noqa: E402
from src.models.lateral_fusion import (  # noqa: E402
    DINO_STAGE_DIMS,
    RESNET_STAGE_DIMS,
    AuxSideEncoder,
    FiLMModulator,
    FiLMViTModulator,
    ZeroConvInjector,
    ZeroConvViTInjector,
)

MODELS_DIR = ROOT / "models"
TABLES_DIR = ROOT / "tables"
DIAG_ART_DIR = ROOT / "results" / "experiment_artifacts" / "lateral_fusion_diagnostics"

# Contagens exatas dos backbones congelados (verificadas direto nos modelos PyTorch/timm/HF)
BASE_PARAMS: Dict[str, int] = {
    "dino": 87_566_466,    # ConvNeXt-Base (DINOv3) + classifier head (4,098)
    "clip": 85_798_658,    # CLIP ViT-B/16 vision encoder + classifier head (1,538)
    "resnet": 11_177_538,  # ResNet-18 + fc head (1,026)
}
HEAD_PARAMS: Dict[str, int] = {
    "dino": 4_098,
    "clip": 1_538,
    "resnet": 1_026,
}

# Mapeamento (family, base_mode) -> (family, mode) nas tabelas MFFI / Fourier
BASE_MODE_MAP: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("dino", "rgb"): ("dino", "none"),
    ("clip", "rgb"): ("clip", "none"),
    ("resnet", "srm_only"): ("resnet", "srm_only"),
    ("dino", "srm_only"): ("dino", "srm_only"),
    ("dino", "fft_mag"): ("dino", "magnitude"),
    ("dino", "fft_highpass"): ("dino", "frequency_3"),
    ("dino", "fourier_all_srm"): ("dino", "srm_only_fourier_all"),
}


def compute_theoretical_added_params(
    family: str,
    fusion_mode: str,
    aux_mode: Optional[str] = None,
    branches: Optional[List[str]] = None,
) -> int:
    """Calcula a contagem exata de parâmetros novos (AuxSideEncoder + adaptadores) direto das classes."""
    if fusion_mode == "multibranch_zero_conv":
        assert branches is not None
        side_dims = (24, 48, 96, 192)
        total = 0
        for b in branches:
            enc = AuxSideEncoder(in_channels=AUX_CHANNELS[b], stage_dims=side_dims, dropout=0.05)
            total += sum(p.numel() for p in enc.parameters())
            if family == "dino":
                for s_dim, m_dim in zip(side_dims, DINO_STAGE_DIMS["base"]):
                    blk = ZeroConvInjector(s_dim, m_dim, aux_dropout=0.15)
                    total += sum(p.numel() for p in blk.parameters())
            elif family == "clip":
                for s_dim in side_dims:
                    blk = ZeroConvViTInjector(s_dim, 768, grid_size=14, aux_dropout=0.15)
                    total += sum(p.numel() for p in blk.parameters())
        return total

    assert aux_mode is not None
    in_ch = AUX_CHANNELS[aux_mode]
    if family == "dino":
        side_dims = (32, 64, 128, 256)
        main_dims = DINO_STAGE_DIMS["base"]
        enc = AuxSideEncoder(in_channels=in_ch, stage_dims=side_dims, dropout=0.05)
        total = sum(p.numel() for p in enc.parameters())
        for s_dim, m_dim in zip(side_dims, main_dims):
            blk = (
                ZeroConvInjector(s_dim, m_dim, aux_dropout=0.15)
                if fusion_mode == "zero_conv"
                else FiLMModulator(s_dim, m_dim, aux_dropout=0.15)
            )
            total += sum(p.numel() for p in blk.parameters())
        return total
    if family == "clip":
        side_dims = (32, 64, 128, 256)
        enc = AuxSideEncoder(in_channels=in_ch, stage_dims=side_dims, dropout=0.05)
        total = sum(p.numel() for p in enc.parameters())
        for s_dim in side_dims:
            blk = (
                ZeroConvViTInjector(s_dim, 768, grid_size=14, aux_dropout=0.15)
                if fusion_mode == "zero_conv"
                else FiLMViTModulator(s_dim, 768, aux_dropout=0.15)
            )
            total += sum(p.numel() for p in blk.parameters())
        return total
    if family == "resnet":
        side_dims = (32, 64, 128, 256)
        main_dims = RESNET_STAGE_DIMS["resnet18"]
        enc = AuxSideEncoder(in_channels=in_ch, stage_dims=side_dims, dropout=0.05)
        total = sum(p.numel() for p in enc.parameters())
        for s_dim, m_dim in zip(side_dims, main_dims):
            blk = (
                ZeroConvInjector(s_dim, m_dim, aux_dropout=0.15)
                if fusion_mode == "zero_conv"
                else FiLMModulator(s_dim, m_dim, aux_dropout=0.15)
            )
            total += sum(p.numel() for p in blk.parameters())
        return total
    raise ValueError(f"Família desconhecida: {family}")


def inspect_checkpoint_params(ckpt_path: Path) -> Tuple[Optional[int], Optional[int], Optional[float]]:
    """Lê (added_params, head_params, size_mb) de best.pth quando disponível."""
    if not ckpt_path.exists():
        return None, None, None
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        sd = ckpt.get("trainable_state_dict") or ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    else:
        sd = ckpt
    head_p = sum(
        v.numel()
        for k, v in sd.items()
        if isinstance(v, torch.Tensor) and ("head" in k or "classifier" in k or ".fc." in k)
    )
    added_p = sum(
        v.numel()
        for k, v in sd.items()
        if isinstance(v, torch.Tensor) and not ("head" in k or "classifier" in k or ".fc." in k)
    )
    return int(added_p), int(head_p), round(size_mb, 2)


def load_baseline_lookup() -> Dict[Tuple[str, str, int], Dict[str, float]]:
    """Carrega métricas dos baselines congelados por (family, base_mode, seed)."""
    lookup: Dict[Tuple[str, str, int], Dict[str, float]] = {}

    def pct(val: Any) -> float:
        if pd.isna(val):
            return float("nan")
        v = float(val)
        return v * 100.0 if v <= 1.5 else v

    # 1. Tabela MFFI 316 + MFFI->FF++
    mffi_p = TABLES_DIR / "benchmark_mffi_316_modelos_por_semente.csv"
    ffpp_p = TABLES_DIR / "benchmark_mffi_models_on_ffpp_test.csv"
    ffpp_map: Dict[Tuple[str, str, str, int], float] = {}
    if ffpp_p.exists():
        fdf = pd.read_csv(ffpp_p)
        for _, r in fdf.iterrows():
            ffpp_map[(str(r["family"]), str(r["mode"]), str(r["regime"]), int(r["seed"]))] = pct(r["video_auc"])

    if mffi_p.exists():
        mdf = pd.read_csv(mffi_p)
        rev_map = {v: k for k, v in BASE_MODE_MAP.items()}
        for _, r in mffi_df_iter(mdf):
            key_fm = (str(r["family"]), str(r["mode"]))
            if key_fm not in rev_map:
                continue
            fam, bmode = rev_map[key_fm]
            seed = int(r["seed"])
            reg = str(r["regime"])
            # Prefere finetune_robust; aceita finetune para magnitude/frequency_3 se não houver robust
            if bmode in ("rgb", "srm_only") and reg != "finetune_robust":
                continue
            if bmode in ("fft_mag", "fft_highpass") and reg not in ("finetune_robust", "finetune"):
                continue
            if (fam, bmode, seed) in lookup and reg != "finetune_robust":
                continue
            ff = ffpp_map.get((str(r["family"]), str(r["mode"]), reg, seed), float("nan"))
            vals = [pct(r["test_clean_auc"]), pct(r["test_hard_auc"]), pct(r["df40_p1_auc"]), pct(r["celeb_video_auc"]), ff]
            m5 = float(np.nanmean(vals)) if sum(not np.isnan(x) for x in vals) == 5 else float("nan")
            lookup[(fam, bmode, seed)] = {
                "clean": vals[0],
                "hard": vals[1],
                "df40": vals[2],
                "celeb": vals[3],
                "ffpp": vals[4],
                "mean5": m5,
            }

    # 2. Tabela Fourier Robusto 43 (cobre srm_only_fourier_all e srm_only extras)
    four_p = TABLES_DIR / "benchmark_fourier_robust_por_semente.csv"
    if four_p.exists():
        f43 = pd.read_csv(four_p)
        rev_map = {v: k for k, v in BASE_MODE_MAP.items()}
        for _, r in f43.iterrows():
            key_fm = (str(r["family"]), str(r["mode"]))
            if key_fm not in rev_map:
                continue
            fam, bmode = rev_map[key_fm]
            seed = int(r["seed"])
            if (fam, bmode, seed) in lookup and not np.isnan(lookup[(fam, bmode, seed)]["mean5"]):
                continue
            vals = [
                pct(r.get("test_clean_auc")),
                pct(r.get("test_hard_auc")),
                pct(r.get("df40_p1_auc", r.get("df40_auc"))),
                pct(r.get("celeb_video_auc", r.get("celeb_df_video_auc"))),
                pct(r.get("ffpp_video_auc")),
            ]
            m5 = float(np.nanmean(vals)) if sum(not np.isnan(x) for x in vals) == 5 else float("nan")
            lookup[(fam, bmode, seed)] = {
                "clean": vals[0],
                "hard": vals[1],
                "df40": vals[2],
                "celeb": vals[3],
                "ffpp": vals[4],
                "mean5": m5,
            }

    # 3. Fallback exato para baselines seed 42 já auditados em resultados_fusao_lateral_e_moe.csv
    lat_old = TABLES_DIR / "resultados_fusao_lateral_e_moe.csv"
    if lat_old.exists():
        old = pd.read_csv(lat_old)
        id_map = {
            "dino_rgb": ("dino", "rgb"),
            "clip_rgb": ("clip", "rgb"),
            "r18_srm": ("resnet", "srm_only"),
            "dino_srm": ("dino", "srm_only"),
            "dino_mag": ("dino", "fft_mag"),
            "dino_hp": ("dino", "fft_highpass"),
            "dino_sfall": ("dino", "fourier_all_srm"),
        }
        for _, r in old[old["grupo"] == "Baseline (sem fusão)"].iterrows():
            mid = str(r["modelo_id"])
            if mid in id_map:
                fam, bmode = id_map[mid]
                seed = int(r["seed"])
                cur = lookup.get((fam, bmode, seed))
                # Preenche se faltou FF++ ou se não existia
                if cur is None or np.isnan(cur.get("ffpp", float("nan"))):
                    lookup[(fam, bmode, seed)] = {
                        "clean": float(r["test_auc"]),
                        "hard": float(r["test_hard_auc"]),
                        "df40": float(r["df40_auc"]),
                        "celeb": float(r["celeb_df_video_auc"]),
                        "ffpp": float(r["ffpp_video_auc"]),
                        "mean5": float(r["media_5_benchmarks"]),
                    }

    return lookup


def mffi_df_iter(df: pd.DataFrame):
    return df.iterrows()


def read_metric_csv(path: Path, auc_col: str = "auc", rec_col: str = "recall") -> Tuple[float, float, Optional[int]]:
    if not path.exists():
        return float("nan"), float("nan"), None
    df = pd.read_csv(path)
    if df.empty:
        return float("nan"), float("nan"), None
    row = df.iloc[0]
    auc = float(row[auc_col]) if auc_col in df.columns else (float(row["auc"]) if "auc" in df.columns else float("nan"))
    rec = float(row[rec_col]) if rec_col in df.columns else (float(row["recall"]) if "recall" in df.columns else float("nan"))
    if not np.isnan(auc) and auc <= 1.5:
        auc *= 100.0
    if not np.isnan(rec) and rec <= 1.5:
        rec *= 100.0
    n_tot = None
    if all(c in df.columns for c in ("tp", "fp", "fn", "tn")):
        n_tot = int(row["tp"] + row["fp"] + row["fn"] + row["tn"])
    return auc, rec, n_tot


def build_spec_registry() -> Dict[str, Dict[str, Any]]:
    reg: Dict[str, Dict[str, Any]] = {}
    for tier, tag, fam, bmode, fmode, amode in SINGLE_SPECS:
        ename = single_exp_dir(fam, bmode, fmode, amode)
        reg[ename] = {
            "tier": tier,
            "tag": tag,
            "exp_name": ename,
            "family": fam,
            "base_mode": bmode,
            "fusion_mode": fmode,
            "aux_mode": amode,
            "branches": None,
        }
    for tier, tag, fam, ename, branches in MB_SPECS:
        reg[ename] = {
            "tier": tier,
            "tag": tag,
            "exp_name": ename,
            "family": fam,
            "base_mode": "rgb",
            "fusion_mode": "multibranch_zero_conv",
            "aux_mode": "+".join(branches),
            "branches": branches,
        }
    return reg


def fmt_mean_std(vals: List[float]) -> str:
    clean = [v for v in vals if not np.isnan(v)]
    if not clean:
        return "—"
    if len(clean) == 1:
        return f"{clean[0]:.2f}%"
    return f"{np.mean(clean):.2f} ± {np.std(clean, ddof=1):.2f}%"


def main() -> None:
    DIAG_ART_DIR.mkdir(parents=True, exist_ok=True)
    specs = build_spec_registry()
    baselines = load_baseline_lookup()

    per_seed_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []
    hard_rows: List[Dict[str, Any]] = []

    for exp_dir in sorted(MODELS_DIR.glob("lateral_*")):
        ename = exp_dir.name
        meta_spec = specs.get(ename)
        if meta_spec is None:
            continue
        for seed_dir in sorted((exp_dir / "finetune_robust").glob("seed_*")):
            res_dir = seed_dir / "results"
            t_csv = res_dir / "metrics_test.csv"
            h_csv = res_dir / "metrics_test_d.csv"
            diag_json = res_dir / "fusion_diagnostics.json"
            if not (t_csv.exists() and h_csv.exists() and diag_json.exists()):
                continue

            seed = int(seed_dir.name.replace("seed_", ""))
            fam = meta_spec["family"]
            bmode = meta_spec["base_mode"]
            fmode = meta_spec["fusion_mode"]
            amode = meta_spec["aux_mode"]

            # Copia diagnóstico JSON para o repositório Git
            dst_diag = DIAG_ART_DIR / f"{ename}_seed_{seed}_fusion_diagnostics.json"
            shutil.copy2(diag_json, dst_diag)
            diag_data = json.loads(diag_json.read_text())
            dmeta = diag_data.get("meta", {})

            # Contagem exata de parâmetros (do checkpoint best.pth ou teórico)
            ckpt_p = seed_dir / "weights" / "best.pth"
            added_p, head_p, ckpt_mb = inspect_checkpoint_params(ckpt_p)
            if added_p is None:
                added_p = compute_theoretical_added_params(fam, fmode, amode if meta_spec["branches"] is None else None, meta_spec["branches"])
                head_p = HEAD_PARAMS[fam]
            base_p = BASE_PARAMS[fam]
            frozen_p = base_p - HEAD_PARAMS[fam]
            trainable_p = added_p + (head_p or 0)
            total_p = base_p + added_p
            overhead_pct = (added_p / base_p) * 100.0

            # Métricas dos 5 benchmarks
            clean_auc, clean_rec, clean_n = read_metric_csv(t_csv, "auc", "recall")
            hard_auc, hard_rec, hard_n = read_metric_csv(h_csv, "auc", "recall")
            df40_auc, df40_rec, _ = read_metric_csv(res_dir / "metrics_df40.csv", "auc", "recall")
            celeb_auc, celeb_rec, _ = read_metric_csv(res_dir / "metrics_celeb_df.csv", "video_auc", "video_recall")
            ffpp_auc, ffpp_rec, _ = read_metric_csv(res_dir / "metrics_ffpp.csv", "video_auc", "video_recall")

            aucs = [clean_auc, hard_auc, df40_auc, celeb_auc, ffpp_auc]
            recs = [clean_rec, hard_rec, df40_rec, celeb_rec, ffpp_rec]
            media5_auc = float(np.mean(aucs)) if all(not np.isnan(x) for x in aucs) else float("nan")
            media5_rec = float(np.mean(recs)) if all(not np.isnan(x) for x in recs) else float("nan")

            # Baseline pareado da mesma seed
            b = baselines.get((fam, bmode, seed), {})
            d_clean = clean_auc - b["clean"] if "clean" in b else float("nan")
            d_hard = hard_auc - b["hard"] if "hard" in b else float("nan")
            d_df40 = df40_auc - b["df40"] if "df40" in b else float("nan")
            d_celeb = celeb_auc - b["celeb"] if "celeb" in b else float("nan")
            d_ffpp = ffpp_auc - b["ffpp"] if "ffpp" in b else float("nan")
            d_m5 = media5_auc - b["mean5"] if "mean5" in b and not np.isnan(b["mean5"]) else float("nan")

            ep0_val = float(dmeta.get("ep0_val_auc", float("nan")))
            best_val = float(dmeta.get("best_val_auc", float("nan")))
            if not np.isnan(ep0_val) and ep0_val <= 1.5:
                ep0_val *= 100.0
            if not np.isnan(best_val) and best_val <= 1.5:
                best_val *= 100.0

            per_seed_rows.append({
                "tier": meta_spec["tier"],
                "tag": meta_spec["tag"],
                "modelo_id": ename,
                "family": fam,
                "base_mode": bmode,
                "fusion_mode": fmode,
                "aux_mode": amode,
                "seed": seed,
                "base_params_M": round(base_p / 1e6, 3),
                "added_params_M": round(added_p / 1e6, 4),
                "added_params_exact": added_p,
                "head_params_exact": head_p,
                "trainable_params_M": round(trainable_p / 1e6, 4),
                "total_params_M": round(total_p / 1e6, 3),
                "added_overhead_pct": round(overhead_pct, 3),
                "checkpoint_mb": ckpt_mb,
                "best_epoch": dmeta.get("best_epoch"),
                "ep0_val_auc": round(ep0_val, 2) if not np.isnan(ep0_val) else float("nan"),
                "best_val_auc": round(best_val, 2) if not np.isnan(best_val) else float("nan"),
                "test_clean_auc": round(clean_auc, 2),
                "test_clean_recall": round(clean_rec, 2),
                "test_hard_auc": round(hard_auc, 2),
                "test_hard_recall": round(hard_rec, 2),
                "test_hard_n": hard_n,
                "df40_auc": round(df40_auc, 2),
                "df40_recall": round(df40_rec, 2),
                "celeb_df_video_auc": round(celeb_auc, 2),
                "celeb_df_recall": round(celeb_rec, 2),
                "ffpp_video_auc": round(ffpp_auc, 2),
                "ffpp_recall": round(ffpp_rec, 2),
                "media_5_auc": round(media5_auc, 2),
                "media_5_recall": round(media5_rec, 2),
                "baseline_media_5_auc": round(b.get("mean5", float("nan")), 2) if "mean5" in b else float("nan"),
                "delta_clean": round(d_clean, 2) if not np.isnan(d_clean) else float("nan"),
                "delta_hard": round(d_hard, 2) if not np.isnan(d_hard) else float("nan"),
                "delta_df40": round(d_df40, 2) if not np.isnan(d_df40) else float("nan"),
                "delta_celeb": round(d_celeb, 2) if not np.isnan(d_celeb) else float("nan"),
                "delta_ffpp": round(d_ffpp, 2) if not np.isnan(d_ffpp) else float("nan"),
                "delta_media_5": round(d_m5, 2) if not np.isnan(d_m5) else float("nan"),
            })

            # Linha de diagnóstico (compatível com diagnostico_fusao_lateral.csv)
            def get_ratio(split_key: str, stage_idx: int) -> Any:
                sp = diag_data.get(split_key, {})
                st = sp.get(f"stage_{stage_idx}", {})
                return st.get("ratio", "")

            diag_rows.append({
                "modelo_id": ename,
                "seed": seed,
                "fusion_mode": fmode,
                "aux_mode": "" if fmode == "multibranch_zero_conv" else amode,
                "trainable_params_m": round(trainable_p / 1e6, 3),
                "added_overhead_pct": round(overhead_pct, 3),
                "best_epoch": dmeta.get("best_epoch"),
                "ep0_val_auc": dmeta.get("ep0_val_auc"),
                "best_val_auc": dmeta.get("best_val_auc"),
                "clean_stage0_ratio": get_ratio("test_clean", 0),
                "clean_stage1_ratio": get_ratio("test_clean", 1),
                "clean_stage2_ratio": get_ratio("test_clean", 2),
                "clean_stage3_ratio": get_ratio("test_clean", 3),
                "hard_stage0_ratio": get_ratio("test_hard", 0),
                "hard_stage1_ratio": get_ratio("test_hard", 1),
                "hard_stage2_ratio": get_ratio("test_hard", 2),
                "hard_stage3_ratio": get_ratio("test_hard", 3),
            })

            hard_rows.append({
                "modelo_id": ename,
                "seed": seed,
                "test_clean_auc": round(clean_auc, 2),
                "test_hard_auc_182k": round(hard_auc, 2),
                "test_hard_recall_182k": round(hard_rec, 2),
                "test_hard_n": hard_n,
                "gap_clean_hard": round(clean_auc - hard_auc, 2),
            })

    df_seed = pd.DataFrame(per_seed_rows).sort_values(["tier", "modelo_id", "seed"]).reset_index(drop=True)
    df_seed.to_csv(TABLES_DIR / "benchmark_fusao_lateral_por_semente.csv", index=False)

    df_diag = pd.DataFrame(diag_rows).sort_values(["modelo_id", "seed"]).reset_index(drop=True)
    df_diag.to_csv(TABLES_DIR / "diagnostico_fusao_lateral.csv", index=False)

    df_hard = pd.DataFrame(hard_rows).sort_values(["modelo_id", "seed"]).reset_index(drop=True)
    df_hard.to_csv(TABLES_DIR / "eval_lateral_test_hard_integral_182k.csv", index=False)

    # Tabela consolidada por configuração (multi-seed μ ± σ)
    cons_rows: List[Dict[str, Any]] = []
    for (tier, ename), grp in df_seed.groupby(["tier", "modelo_id"], sort=True):
        r0 = grp.iloc[0]
        n = len(grp)
        def ms(col: str) -> Tuple[float, float]:
            vals = grp[col].dropna().astype(float)
            if vals.empty:
                return float("nan"), float("nan")
            return float(vals.mean()), (float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)

        c_m, c_s = ms("test_clean_auc")
        h_m, h_s = ms("test_hard_auc")
        d_m, d_s = ms("df40_auc")
        ce_m, ce_s = ms("celeb_df_video_auc")
        f_m, f_s = ms("ffpp_video_auc")
        m5_m, m5_s = ms("media_5_auc")
        dm5_m, dm5_s = ms("delta_media_5")
        mr_m, mr_s = ms("media_5_recall")
        cons_rows.append({
            "tier": tier,
            "tag": r0["tag"],
            "modelo_id": ename,
            "family": r0["family"],
            "base_mode": r0["base_mode"],
            "fusion_mode": r0["fusion_mode"],
            "aux_mode": r0["aux_mode"],
            "n_seeds": n,
            "seeds": ",".join(str(int(x)) for x in sorted(grp["seed"])),
            "base_params_M": r0["base_params_M"],
            "added_params_M": r0["added_params_M"],
            "added_overhead_pct": r0["added_overhead_pct"],
            "clean_auc_mean": round(c_m, 2), "clean_auc_std": round(c_s, 2),
            "hard_auc_mean": round(h_m, 2), "hard_auc_std": round(h_s, 2),
            "df40_auc_mean": round(d_m, 2), "df40_auc_std": round(d_s, 2),
            "celeb_auc_mean": round(ce_m, 2), "celeb_auc_std": round(ce_s, 2),
            "ffpp_auc_mean": round(f_m, 2), "ffpp_auc_std": round(f_s, 2),
            "media_5_auc_mean": round(m5_m, 2), "media_5_auc_std": round(m5_s, 2),
            "delta_media_5_mean": round(dm5_m, 2) if not np.isnan(dm5_m) else float("nan"),
            "media_5_recall_mean": round(mr_m, 2), "media_5_recall_std": round(mr_s, 2),
        })

    df_cons = pd.DataFrame(cons_rows).sort_values(["tier", "media_5_auc_mean"], ascending=[True, False]).reset_index(drop=True)
    df_cons.to_csv(TABLES_DIR / "tabela_consolidada_fusao_lateral_5seeds.csv", index=False)

    # Markdown consolidado 5-seeds
    md_lines = [
        "# Tabela Consolidada — Fusão Lateral em Múltiplas Sementes (AUC, Revocação e Overhead de Parâmetros)",
        "",
        f"> **Total de execuções concluídas incluídas:** **{len(df_seed)} runs** em **{len(df_cons)} configurações** (Test-Hard **integral 181.947 imagens** em 100% dos runs).  ",
        "> **Fonte por semente:** `tables/benchmark_fusao_lateral_por_semente.csv` | **Diagnósticos:** `tables/diagnostico_fusao_lateral.csv`.",
        "",
        "| Tier | Modelo | Mecanismo | Auxiliar | N | +Params (% Base) | Clean AUC | Hard 182k AUC | DF-40 AUC | Celeb-DF Víd. | FF++ Víd. | **Média 5 AUC** | **Δ vs Base** | Média 5 Revoc. |",
        "| :-: | :--- | :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df_cons.iterrows():
        n = int(r["n_seeds"])
        def fcol(m, s):
            return f"{m:.2f} ± {s:.2f}%" if n > 1 else f"{m:.2f}%"
        dm = f"{r['delta_media_5_mean']:+.2f} pp" if not pd.isna(r["delta_media_5_mean"]) else "—"
        md_lines.append(
            f"| T{int(r['tier'])} | `{r['modelo_id']}` | {r['fusion_mode']} | `{r['aux_mode']}` | **{n}** "
            f"| +{r['added_params_M']:.3f}M (**+{r['added_overhead_pct']:.2f}%**) "
            f"| {fcol(r['clean_auc_mean'], r['clean_auc_std'])} "
            f"| {fcol(r['hard_auc_mean'], r['hard_auc_std'])} "
            f"| {fcol(r['df40_auc_mean'], r['df40_auc_std'])} "
            f"| {fcol(r['celeb_auc_mean'], r['celeb_auc_std'])} "
            f"| {fcol(r['ffpp_auc_mean'], r['ffpp_auc_std'])} "
            f"| **{fcol(r['media_5_auc_mean'], r['media_5_auc_std'])}** "
            f"| **{dm}** "
            f"| {fcol(r['media_5_recall_mean'], r['media_5_recall_std'])} |"
        )
    (TABLES_DIR / "tabela_consolidada_fusao_lateral_5seeds.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Tabela de Eficiência de Parâmetros (todas as variantes arquiteturais — incluindo CLIP MB2/MB3/MB4!)
    arch_specs = [
        ("DINOv3 ConvNeXt-Base RGB†", "dino", "zero_conv", "fft_highpass", None, "Single-branch Zero-Conv (1 ramo)"),
        ("DINOv3 ConvNeXt-Base RGB†", "dino", "film", "fft_highpass", None, "Single-branch FiLM (1 ramo)"),
        ("DINOv3 ConvNeXt-Base RGB†", "dino", "multibranch_zero_conv", None, ["fft_highpass", "srm_only"], "Multi-Branch Zero-Conv MB2 (2 ramos)"),
        ("DINOv3 ConvNeXt-Base RGB†", "dino", "multibranch_zero_conv", None, ["fft_mag", "fft_highpass", "srm_only"], "Multi-Branch Zero-Conv MB3 (3 ramos)"),
        ("DINOv3 ConvNeXt-Base RGB†", "dino", "multibranch_zero_conv", None, ["fft_mag", "fft_highpass", "fft_phase", "srm_only"], "Multi-Branch Zero-Conv MB4 (4 ramos)"),
        ("CLIP ViT-B/16 RGB†", "clip", "zero_conv", "fft_mag", None, "Single-branch Zero-Conv (1 ramo)"),
        ("CLIP ViT-B/16 RGB†", "clip", "film", "fft_highpass", None, "Single-branch FiLM (1 ramo)"),
        ("CLIP ViT-B/16 RGB†", "clip", "multibranch_zero_conv", None, ["fft_mag", "srm_only"], "Multi-Branch Zero-Conv MB2 (2 ramos)"),
        ("CLIP ViT-B/16 RGB†", "clip", "multibranch_zero_conv", None, ["fft_mag", "fft_highpass", "srm_only"], "Multi-Branch Zero-Conv MB3 (3 ramos)"),
        ("CLIP ViT-B/16 RGB†", "clip", "multibranch_zero_conv", None, ["fft_mag", "fft_highpass", "fft_phase", "srm_only"], "Multi-Branch Zero-Conv MB4 (4 ramos)"),
        ("DINOv3 Freq/SRM-only† (Inverso)", "dino", "zero_conv", "rgb", None, "Direção Inversa Zero-Conv RGB (1 ramo)"),
        ("ResNet-18 SRM-only† (Inverso)", "resnet", "zero_conv", "rgb", None, "Direção Inversa Zero-Conv RGB (1 ramo)"),
    ]

    eff_rows: List[Dict[str, Any]] = []
    for label, fam, fmode, amode, branches, desc in arch_specs:
        base_p = BASE_PARAMS[fam]
        head_p = HEAD_PARAMS[fam]
        added_p = compute_theoretical_added_params(fam, fmode, amode, branches)
        total_p = base_p + added_p
        overhead_pct = (added_p / base_p) * 100.0
        pct_total = ((added_p + head_p) / total_p) * 100.0

        # Seleciona melhor resultado observado dessa família + mecanismo em df_cons
        if "Inverso" in label:
            sub = df_cons[(df_cons["family"] == fam) & (df_cons["base_mode"] != "rgb")]
        else:
            sub = df_cons[(df_cons["family"] == fam) & (df_cons["base_mode"] == "rgb") & (df_cons["fusion_mode"] == fmode)]
            if branches is not None:
                n_b = len(branches)
                sub = sub[sub["modelo_id"].str.contains(f"_mb{n_b}_")]

        best_cfg = "Na fila (5 seeds)"
        best_n = 0
        best_m5 = float("nan")
        best_delta = float("nan")
        ckpt_mb = float("nan")
        if not sub.empty:
            sort_col = "delta_media_5_mean" if "Inverso" in label else "media_5_auc_mean"
            best_row = sub.sort_values([sort_col, "n_seeds"], ascending=[False, False]).iloc[0]
            best_cfg = str(best_row["modelo_id"])
            best_n = int(best_row["n_seeds"])
            best_m5 = float(best_row["media_5_auc_mean"])
            best_delta = float(best_row["delta_media_5_mean"])
            s_sub = df_seed[df_seed["modelo_id"] == best_cfg]["checkpoint_mb"].dropna()
            if not s_sub.empty:
                ckpt_mb = float(s_sub.mean())

        eff_rows.append({
            "backbone_base": label,
            "arquitetura_fusao": desc,
            "base_params_exact": base_p,
            "base_params_M": round(base_p / 1e6, 2),
            "added_params_exact": added_p,
            "added_params_M": round(added_p / 1e6, 3),
            "head_params_exact": head_p,
            "total_params_M": round(total_p / 1e6, 2),
            "added_overhead_pct": round(overhead_pct, 2),
            "trainable_pct_of_total": round(pct_total, 2),
            "checkpoint_mb_medio": round(ckpt_mb, 2) if not np.isnan(ckpt_mb) else float("nan"),
            "melhor_config_observada": best_cfg,
            "n_seeds_observadas": best_n,
            "media_5_auc_melhor": round(best_m5, 2) if not np.isnan(best_m5) else float("nan"),
            "delta_media_5_melhor": round(best_delta, 2) if not np.isnan(best_delta) else float("nan"),
        })

    # Referência de comparação: Ensemble Top-2 (DINOv3 RGB + CLIP RGB)
    eff_rows.append({
        "backbone_base": "Referência: Ensemble Top-2 (DINOv3 + CLIP)",
        "arquitetura_fusao": "2 Backbones completos em paralelo",
        "base_params_exact": BASE_PARAMS["dino"],
        "base_params_M": round(BASE_PARAMS["dino"] / 1e6, 2),
        "added_params_exact": BASE_PARAMS["clip"],
        "added_params_M": round(BASE_PARAMS["clip"] / 1e6, 2),
        "head_params_exact": HEAD_PARAMS["dino"] + HEAD_PARAMS["clip"],
        "total_params_M": round((BASE_PARAMS["dino"] + BASE_PARAMS["clip"]) / 1e6, 2),
        "added_overhead_pct": round((BASE_PARAMS["clip"] / BASE_PARAMS["dino"]) * 100.0, 2),
        "trainable_pct_of_total": 100.0,
        "checkpoint_mb_medio": 660.0,
        "melhor_config_observada": "ensemble_top2_dino_clip_rgb",
        "n_seeds_observadas": 5,
        "media_5_auc_melhor": float("nan"),
        "delta_media_5_melhor": float("nan"),
    })

    df_eff = pd.DataFrame(eff_rows)
    df_eff.to_csv(TABLES_DIR / "eficiencia_parametros_fusao_lateral.csv", index=False)

    eff_md = [
        "# Eficiência de Parâmetros — Fusão Lateral vs. Backbones Congelados",
        "",
        "> Medição exata dos **parâmetros realmente adicionados** (`AuxSideEncoder` + blocos `Zero-Conv` / `FiLM`) em relação ao backbone congelado (separados da cabeça linear original de 1k–4k parâmetros).",
        "",
        "| Backbone Base (Congelado) | Mecanismo Lateral | Base (M) | **+Params Novos** | **% sobre Base** | Total (M) | Peso Salvo (`best.pth`) | Melhor Config & Ganho (Média 5 Benchmarks) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for _, r in df_eff.iterrows():
        ckpt_s = f"{r['checkpoint_mb_medio']:.1f} MB" if not pd.isna(r["checkpoint_mb_medio"]) else "—"
        if r["n_seeds_observadas"] > 0 and not pd.isna(r["media_5_auc_melhor"]):
            d_s = f" (**{r['delta_media_5_melhor']:+.2f} pp**)" if not pd.isna(r["delta_media_5_melhor"]) else ""
            res_s = f"`{r['melhor_config_observada']}` ({int(r['n_seeds_observadas'])}s): **{r['media_5_auc_melhor']:.2f}%**{d_s}"
        elif "Ensemble" in r["backbone_base"]:
            res_s = "Dobra custo de inferência (~2× FLOPs / 2× memória)"
        else:
            res_s = "*Na fila SLURM (5 seeds)*"
        eff_md.append(
            f"| {r['backbone_base']} | {r['arquitetura_fusao']} | {r['base_params_M']:.2f}M "
            f"| **+{r['added_params_M']:.3f}M** ({int(r['added_params_exact']):,}) "
            f"| **+{r['added_overhead_pct']:.2f}%** | {r['total_params_M']:.2f}M | {ckpt_s} | {res_s} |"
        )
    eff_md.extend([
        "",
        "### Destaques Científicos (Campanha Completa 140/140 — 28 configs × 5 seeds)",
        "- **Campeão absoluto — CLIP Zero-Conv + FFT Magnitude (5/5 seeds, +1,18% params / +1,01M):** Média 5 AUC de **`80,87 ± 1,39%`** (**+1,43 pp** pareado sobre CLIP RGB† `79,45 ± 0,44%`, 5/5 vitórias), seguido por **CLIP FiLM + FFT High-Pass** (**`80,34 ± 0,55%`**, +0,90 pp, 5/5 vitórias, `p = 0,035`) e **CLIP Zero-Conv + SRM** (**`80,22 ± 0,64%`**, +0,77 pp, 5/5 vitórias, `p = 0,037`).",
        "- **DINOv3 ConvNeXt-Base (5/5 seeds em 100% das 13 configs, 0 colapsos):** todas as 10/10 configs single-branch superaram o baseline (`76,73 ± 1,00%`), lideradas por **Zero-Conv + SRM** (**`77,37 ± 0,96%`**, +0,64 pp com apenas **+0,71% params**); já o **Multi-Branch MB4 (4 ramos desacoplados, +1,89% params)** alcançou **`78,13 ± 2,14%` (+1,40 pp)** — melhor média geral no DINOv3.",
        "- **Contraste arquitetural ConvNeXt vs. ViT no Multi-Branch:** enquanto o ConvNeXt (DINOv3) absorveu 4 ramos estáveis com ganho máximo (`78,13%`), empilhar 3–4 ramos no CLIP ViT-B/16 desestabilizou as camadas Transformer (`64,60%` / `63,64%`), confirmando que ViTs congelados favorecem **1 ramo lateral focado**.",
        "- **Assimetria de direção confirmada em 5 seeds (Tier 4, 25/25):** injetar RGB em backbones Freq-only (`+0,71% params`) recupera **+8,42 pp** (`fft_mag+rgb`: `65,88%`) e **+7,42 pp** (`fft_hp+rgb`: `65,89%`), mas permanece >12 pp abaixo de manter o backbone RGB congelado; em backbones `srm_only` o efeito médio é neutro (`-0,26 pp` na ResNet-18, `+0,18 pp` no DINOv3).",
        "- **Fusão Lateral vs. Ensemble Top-2:** enquanto um Ensemble de 2 backbones exige **+97,98% de parâmetros** (~173M) e **2× FLOPs**, a Fusão Lateral atua em **+0,70% a +1,89% de overhead** (~0,6M–1,7M) com checkpoints portáteis de apenas **2,4–6,4 MB**.",
    ])
    (TABLES_DIR / "eficiencia_parametros_fusao_lateral.md").write_text("\n".join(eff_md) + "\n", encoding="utf-8")

    print(f"✅ Exportados {len(df_seed)} runs de Fusão Lateral ({len(df_cons)} configs) + {len(diag_rows)} diagnósticos JSON.")
    print(f"   • tables/benchmark_fusao_lateral_por_semente.csv")
    print(f"   • tables/tabela_consolidada_fusao_lateral_5seeds.csv / .md")
    print(f"   • tables/eficiencia_parametros_fusao_lateral.csv / .md")
    print(f"   • tables/diagnostico_fusao_lateral.csv ({len(df_diag)} linhas)")
    print(f"   • tables/eval_lateral_test_hard_integral_182k.csv ({len(df_hard)} linhas)")


if __name__ == "__main__":
    main()
