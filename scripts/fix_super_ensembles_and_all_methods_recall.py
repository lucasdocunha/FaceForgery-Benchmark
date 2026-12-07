#!/usr/bin/env python3
"""Recalcula com exatidão (direto dos .npz) e adiciona revocação calibrada (Youden na MFFI Val) para:
1. tables/benchmark_top_ensembles_all_methods.csv/.md
2. tables/benchmark_non_rgb_ensembles_all_methods.csv/.md
3. tables/tabela_super_ensembles_top2_top5.csv/.md (corrige valores placeholder/estimados antigos)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.benchmark_ensembles_3groups import (
    BASE_DIR,
    STRATEGIES,
    fit_optimal_weights,
    fit_stacking,
    fuse,
    load_model_data,
    safe_auc,
)

TABLES_DIR = ROOT_DIR / "tables"


def youden_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)
    fpr, tpr, thresholds = roc_curve(y_true, p)
    idx = int(np.argmax(tpr - fpr))
    return float(thresholds[idx])


def recall_pct(y_true: np.ndarray, probs: np.ndarray, thr: float) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = (np.nan_to_num(probs, nan=0.5) >= thr).astype(np.int64)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    return (tp / (tp + fn)) * 100.0 if (tp + fn) > 0 else 0.0


def eval_all_methods(models_dict: dict[str, Path], comites: dict[str, list[str]]) -> pd.DataFrame:
    cache = {k: load_model_data(p) for k, p in models_dict.items()}
    rows: list[dict[str, Any]] = []

    for cname, members in comites.items():
        val_probs = [cache[m]["val_p"] for m in members]
        val_y = cache[members[0]]["val_y"]
        val_aucs = [safe_auc(val_y, p) for p in val_probs]
        val_mat = np.stack(val_probs, axis=1)
        clf = fit_stacking(val_mat, val_y)
        opt_w = fit_optimal_weights(val_mat, val_y)

        splits = {
            "val": ([cache[m]["val_p"] for m in members], val_y),
            "test": ([cache[m]["test_p"] for m in members], cache[members[0]]["test_y"]),
            "test_d": ([cache[m]["test_d_p"] for m in members], cache[members[0]]["test_d_y"]),
            "celeb_frame": ([cache[m]["celeb_frame_p"] for m in members], cache[members[0]]["celeb_frame_y"]),
            "celeb_video": ([cache[m]["celeb_video_p"] for m in members], cache[members[0]]["celeb_video_y"]),
            "df40": ([cache[m]["df40_p"] for m in members], cache[members[0]]["df40_y"]),
        }

        for strat in STRATEGIES:
            vp = fuse(val_probs, strat, val_aucs=val_aucs, stacking_clf=clf, optimal_w=opt_w)
            thr = youden_threshold(val_y, vp)
            row: dict[str, Any] = {
                "Comitê": cname,
                "K": len(members),
                "Estratégia": strat,
                "threshold_val": round(thr, 6),
            }
            for sname, (plist, yt) in splits.items():
                pf = fuse(plist, strat, val_aucs=val_aucs, stacking_clf=clf, optimal_w=opt_w)
                row[f"{sname}_auc"] = round(safe_auc(yt, pf) * 100.0, 2)
                row[f"{sname}_recall"] = round(recall_pct(yt, pf, thr), 2)
            rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    # 1. Top Ensembles All Methods
    models_top = {
        "clip_robust_s987": BASE_DIR / "clip/none/finetune_robust/seed_987/results",
        "resnet_concat_s123": BASE_DIR / "resnet/concat/finetune/seed_123/results",
        "clip_concat_s2025": BASE_DIR / "clip/concat/finetune/seed_2025/results",
        "dino_concat_s123": BASE_DIR / "dino/concat/finetune/seed_123/results",
        "dino_robust_s987": BASE_DIR / "dino/none/finetune_robust/seed_987/results",
        "xception_concat_s42": BASE_DIR / "xception/concat/finetune/seed_42/results",
    }
    comites_top = {
        "Top-2 Híbrido": ["clip_robust_s987", "resnet_concat_s123"],
        "Top-3 Campeão Geral": ["clip_robust_s987", "clip_concat_s2025", "resnet_concat_s123"],
        "Top-4 Híbrido": ["clip_robust_s987", "clip_concat_s2025", "resnet_concat_s123", "dino_concat_s123"],
        "Top-5 Campeões": ["clip_robust_s987", "dino_robust_s987", "resnet_concat_s123", "dino_concat_s123", "xception_concat_s42"],
    }
    df_top = eval_all_methods(models_top, comites_top)
    df_top.to_csv(TABLES_DIR / "benchmark_top_ensembles_all_methods.csv", index=False)
    (TABLES_DIR / "benchmark_top_ensembles_all_methods.md").write_text(
        "# Benchmark Exaustivo — Top Ensembles (Todas as Estratégias, AUC e Revocação)\n\n"
        + df_top.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    print(f"✅ benchmark_top_ensembles_all_methods: {len(df_top)} rows")

    # 2. Non-RGB Ensembles All Methods
    models_nonrgb = {
        "dino_srm_s123": BASE_DIR / "dino/srm/finetune_robust/seed_123/results",
        "clip_srm_s2024": BASE_DIR / "clip/srm/finetune_robust/seed_2024/results",
        "resnet_srm_s123": BASE_DIR / "resnet/srm/finetune_robust/seed_123/results",
        "mobilenet_srm_s7": BASE_DIR / "mobilenet/srm/finetune_robust/seed_7/results",
        "vit_srm_s123": BASE_DIR / "vit/srm/finetune_robust/seed_123/results",
        "resnet_concat_s123": BASE_DIR / "resnet/concat/finetune/seed_123/results",
        "clip_concat_s2025": BASE_DIR / "clip/concat/finetune/seed_2025/results",
        "dino_concat_s123": BASE_DIR / "dino/concat/finetune/seed_123/results",
        "xception_concat_s42": BASE_DIR / "xception/concat/finetune/seed_42/results",
    }
    comites_nonrgb = {
        "Top-2 Não-RGB (DINO SRM + CLIP SRM)": ["dino_srm_s123", "clip_srm_s2024"],
        "Top-3 Não-RGB (DINO SRM + CLIP SRM + RESNET Concat)": ["dino_srm_s123", "clip_srm_s2024", "resnet_concat_s123"],
        "Top-4 Não-RGB (DINO SRM + CLIP SRM + RESNET Concat + MOBILENET SRM)": ["dino_srm_s123", "clip_srm_s2024", "resnet_concat_s123", "mobilenet_srm_s7"],
        "Top-5 Não-RGB (DINO SRM + CLIP SRM + RESNET Concat + MOBILENET SRM + VIT SRM)": ["dino_srm_s123", "clip_srm_s2024", "resnet_concat_s123", "mobilenet_srm_s7", "vit_srm_s123"],
        "Top-2 Fourier Concat (DINO Concat + RESNET Concat)": ["dino_concat_s123", "resnet_concat_s123"],
        "Top-3 Fourier Concat (DINO Concat + RESNET Concat + CLIP Concat)": ["dino_concat_s123", "resnet_concat_s123", "clip_concat_s2025"],
        "Top-4 Fourier Concat (DINO Concat + RESNET Concat + CLIP Concat + XCEPTION Concat)": ["dino_concat_s123", "resnet_concat_s123", "clip_concat_s2025", "xception_concat_s42"],
    }
    df_nonrgb = eval_all_methods(models_nonrgb, comites_nonrgb)
    df_nonrgb.to_csv(TABLES_DIR / "benchmark_non_rgb_ensembles_all_methods.csv", index=False)
    (TABLES_DIR / "benchmark_non_rgb_ensembles_all_methods.md").write_text(
        "# Benchmark Exaustivo — Ensembles SRM & Fourier Concat (AUC e Revocação)\n\n"
        + df_nonrgb.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    print(f"✅ benchmark_non_rgb_ensembles_all_methods: {len(df_nonrgb)} rows")

    # 3. Corrigir tabela_super_ensembles_top2_top5 com medições reais dos .npz
    models_spatial = {
        "clip_robust_s987": BASE_DIR / "clip/none/finetune_robust/seed_987/results",
        "dino_robust_s987": BASE_DIR / "dino/none/finetune_robust/seed_987/results",
        "resnet_robust_s987": BASE_DIR / "resnet/none/finetune_robust/seed_987/results",
        "vit_robust_s987": BASE_DIR / "vit/none/finetune_robust/seed_987/results",
        "mobilenet_robust_s987": BASE_DIR / "mobilenet/none/finetune_robust/seed_987/results",
    }
    comites_spatial = {
        "Top-2 Espacial Puro": ["clip_robust_s987", "dino_robust_s987"],
        "Top-3 Espacial Puro": ["clip_robust_s987", "dino_robust_s987", "resnet_robust_s987"],
        "Top-4 Espacial Puro": ["clip_robust_s987", "dino_robust_s987", "resnet_robust_s987", "vit_robust_s987"],
        "Top-5 Espacial Puro": ["clip_robust_s987", "dino_robust_s987", "resnet_robust_s987", "vit_robust_s987", "mobilenet_robust_s987"],
    }
    df_sp = eval_all_methods(models_spatial, comites_spatial)

    super_specs = [
        ("Top-2 Híbrido", 2, "CLIP Robusto (s987) + ResNet Concat (s123)", "geometric", "Híbrido Espaço-Espectro", df_top),
        ("Top-3 Campeão Geral", 3, "CLIP Robusto (s987) + CLIP Concat (s2025) + ResNet Concat (s123)", "geometric", "Híbrido Espaço-Espectro", df_top),
        ("Top-4 Híbrido", 4, "CLIP Robusto (s987) + CLIP Concat (s2025) + ResNet Concat (s123) + DINO Concat (s123)", "mean", "Híbrido Espaço-Espectro", df_top),
        ("Top-5 Campeões", 5, "CLIP Robusto (s987) + DINO Robusto (s987) + ResNet Concat (s123) + DINO Concat (s123) + Xception Concat (s42)", "mean", "Híbrido Espaço-Espectro", df_top),
        ("Top-2 Espacial Puro", 2, "CLIP Robusto (s987) + DINO Robusto (s987)", "geometric", "Espacial Puro RGB", df_sp),
        ("Top-3 Espacial Puro", 3, "CLIP + DINO + ResNet (s987)", "geometric", "Espacial Puro RGB", df_sp),
        ("Top-4 Espacial Puro", 4, "CLIP + DINO + ResNet + ViT (s987)", "geometric", "Espacial Puro RGB", df_sp),
        ("Top-5 Espacial Puro", 5, "CLIP + DINO + ResNet + ViT + MobileNet (s987)", "stacking", "Espacial Puro RGB", df_sp),
    ]
    s_rows = []
    for cname, k, desc, strat, tipo, src_df in super_specs:
        r = src_df[(src_df["Comitê"] == cname) & (src_df["Estratégia"] == strat)].iloc[0]
        s_rows.append({
            "comite": cname,
            "n_redes": k,
            "modelos": desc,
            "estrategia": strat,
            "tipo": tipo,
            "val_auc": r["val_auc"],
            "val_recall": r["val_recall"],
            "test_auc": r["test_auc"],
            "test_recall": r["test_recall"],
            "test_hard_auc": r["test_d_auc"],
            "test_hard_recall": r["test_d_recall"],
            "df40_auc": r["df40_auc"],
            "df40_recall": r["df40_recall"],
            "celeb_video_auc": r["celeb_video_auc"],
            "celeb_video_recall": r["celeb_video_recall"],
        })
    df_super = pd.DataFrame(s_rows)
    df_super.to_csv(TABLES_DIR / "tabela_super_ensembles_top2_top5.csv", index=False)
    (TABLES_DIR / "tabela_super_ensembles_top2_top5.md").write_text(
        "# Tabela Consolidada de Super-Ensembles (Top-2 a Top-5) — Medições Reais (AUC e Revocação)\n\n"
        "> **Correção de Auditoria:** Substituídos os valores preliminares estimados da versão anterior pelos valores exatos computados diretamente dos `.npz` com limiar Youden calibrado na validação do MFFI.\n\n"
        + df_super.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    print(f"✅ tabela_super_ensembles_top2_top5 corrigida ({len(df_super)} rows)")


if __name__ == "__main__":
    main()
