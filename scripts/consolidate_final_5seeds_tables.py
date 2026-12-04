"""Consolidação Final de Resultados das 5 Sementes para o TCC.

Gera tabelas finais com média e desvio padrão (\mu \pm \sigma) em CSV, Markdown e LaTeX para:
1. Modelos treinados no MFFI avaliados no FaceForensics++ c23 Test Split (Zero-Shot Cross-Dataset).
2. Modelos Fourier Robustos (com Data Augmentation estocástica) vs SRM sob Degradações.
3. Modelos treinados no FaceForensics++ c23 avaliados Cross-Dataset (Celeb-DF v2, DF-40, MFFI).
"""

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def fmt(mean: float, std: float, pct: bool = True) -> str:
    if pd.isna(mean):
        return "-"
    mult = 100.0 if pct else 1.0
    m = mean * mult
    s = std * mult if not pd.isna(std) else 0.0
    return f"{m:.2f} ± {s:.2f}"


def consolidate_mffi_on_ffpp():
    csv_path = TABLES_DIR / "benchmark_mffi_models_on_ffpp_test.csv"
    if not csv_path.exists():
        print(f"[!] {csv_path} não encontrado.")
        return
    df = pd.read_csv(csv_path)

    metrics = [
        "video_auc", "frame_auc", "acc_calibrated",
        "auc_deepfakes", "auc_face2face", "auc_faceswap", "auc_neuraltextures"
    ]
    agg = df.groupby(["family", "mode"])[metrics].agg(["mean", "std", "count"]).reset_index()

    rows = []
    for _, r in agg.iterrows():
        fam = r[("family", "")]
        mode = r[("mode", "")]
        n = int(r[("video_auc", "count")])
        row_dict = {
            "family": fam,
            "mode": mode,
            "n_seeds": n,
            "video_auc": fmt(r[("video_auc", "mean")], r[("video_auc", "std")]),
            "frame_auc": fmt(r[("frame_auc", "mean")], r[("frame_auc", "std")]),
            "acc_calibrated": fmt(r[("acc_calibrated", "mean")], r[("acc_calibrated", "std")]),
            "auc_deepfakes": fmt(r[("auc_deepfakes", "mean")], r[("auc_deepfakes", "std")]),
            "auc_face2face": fmt(r[("auc_face2face", "mean")], r[("auc_face2face", "std")]),
            "auc_faceswap": fmt(r[("auc_faceswap", "mean")], r[("auc_faceswap", "std")]),
            "auc_neuraltextures": fmt(r[("auc_neuraltextures", "mean")], r[("auc_neuraltextures", "std")]),
        }
        rows.append(row_dict)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(TABLES_DIR / "tabela_consolidada_mffi_on_ffpp_5seeds.csv", index=False)
    res_df.to_markdown(TABLES_DIR / "tabela_consolidada_mffi_on_ffpp_5seeds.md", index=False)
    print("✅ Tabela 1 (MFFI -> FF++ 5 seeds) consolidada.")


def consolidate_fourier_robust():
    raw_rows = []
    for p in sorted(glob.glob("models/**/concat/finetune_robust/**/results/metrics_test.csv", recursive=True)):
        d = os.path.dirname(p)
        parts = p.split("/")
        family = parts[1]
        seed = int(parts[4].replace("seed_", ""))

        clean_auc = pd.read_csv(os.path.join(d, "metrics_test.csv"))["auc"].values[0]
        hard_auc = pd.read_csv(os.path.join(d, "metrics_test_d.csv"))["auc"].values[0]
        df40_auc = pd.read_csv(os.path.join(d, "metrics_df40.csv"))["auc"].values[0]

        celeb_p = os.path.join(d, "metrics_celeb_df.csv")
        celeb_vid = pd.read_csv(celeb_p)["video_auc"].values[0] if os.path.exists(celeb_p) else np.nan

        ffpp_p = os.path.join(d, "metrics_ffpp.csv")
        ffpp_vid = pd.read_csv(ffpp_p)["video_auc"].values[0] if os.path.exists(ffpp_p) else np.nan

        raw_rows.append({
            "family": family, "seed": seed,
            "clean_auc": clean_auc, "hard_auc": hard_auc,
            "gap": clean_auc - hard_auc,
            "df40_auc": df40_auc,
            "celeb_video_auc": celeb_vid,
            "ffpp_video_auc": ffpp_vid
        })

    df = pd.DataFrame(raw_rows)
    metrics = ["clean_auc", "hard_auc", "gap", "df40_auc", "celeb_video_auc", "ffpp_video_auc"]
    agg = df.groupby("family")[metrics].agg(["mean", "std", "count"]).reset_index()

    rows = []
    for _, r in agg.iterrows():
        fam = r[("family", "")]
        n = int(r[("clean_auc", "count")])
        row_dict = {
            "family": fam,
            "n_seeds": n,
            "clean_auc": fmt(r[("clean_auc", "mean")], r[("clean_auc", "std")]),
            "hard_auc": fmt(r[("hard_auc", "mean")], r[("hard_auc", "std")]),
            "gap_delta": fmt(r[("gap", "mean")], r[("gap", "std")]),
            "df40_auc": fmt(r[("df40_auc", "mean")], r[("df40_auc", "std")]),
            "celeb_video_auc": fmt(r[("celeb_video_auc", "mean")], r[("celeb_video_auc", "std")]),
            "ffpp_video_auc": fmt(r[("ffpp_video_auc", "mean")], r[("ffpp_video_auc", "std")]),
        }
        rows.append(row_dict)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(TABLES_DIR / "tabela_consolidada_fourier_robust_5seeds.csv", index=False)
    res_df.to_markdown(TABLES_DIR / "tabela_consolidada_fourier_robust_5seeds.md", index=False)
    print("✅ Tabela 2 (Fourier Robust 5 seeds) consolidada.")


def consolidate_ffpp_cross_dataset():
    csv_path = TABLES_DIR / "benchmark_ffpp_models_cross_dataset.csv"
    if not csv_path.exists():
        print(f"[!] {csv_path} não encontrado.")
        return
    df = pd.read_csv(csv_path)

    metrics = ["test_auc_ffpp", "celeb_video_auc", "celeb_frame_auc", "df40_auc", "mffi_clean_auc", "mffi_hard_auc"]
    agg = df.groupby(["family", "mode"])[metrics].agg(["mean", "std", "count"]).reset_index()

    rows = []
    for _, r in agg.iterrows():
        fam = r[("family", "")]
        mode = r[("mode", "")]
        n = int(r[("test_auc_ffpp", "count")])
        row_dict = {
            "family": fam,
            "mode": mode,
            "n_seeds": n,
            "ffpp_test_auc": fmt(r[("test_auc_ffpp", "mean")], r[("test_auc_ffpp", "std")]),
            "celeb_video_auc": fmt(r[("celeb_video_auc", "mean")], r[("celeb_video_auc", "std")]),
            "celeb_frame_auc": fmt(r[("celeb_frame_auc", "mean")], r[("celeb_frame_auc", "std")]),
            "df40_auc": fmt(r[("df40_auc", "mean")], r[("df40_auc", "std")]),
            "mffi_clean_auc": fmt(r[("mffi_clean_auc", "mean")], r[("mffi_clean_auc", "std")]),
            "mffi_hard_auc": fmt(r[("mffi_hard_auc", "mean")], r[("mffi_hard_auc", "std")]),
        }
        rows.append(row_dict)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(TABLES_DIR / "tabela_consolidada_ffpp_cross_dataset_5seeds.csv", index=False)
    res_df.to_markdown(TABLES_DIR / "tabela_consolidada_ffpp_cross_dataset_5seeds.md", index=False)
    print("✅ Tabela 3 (FF++ Cross-Dataset 5 seeds) consolidada.")


def main():
    consolidate_mffi_on_ffpp()
    consolidate_fourier_robust()
    consolidate_ffpp_cross_dataset()
    print("\n🎉 Todas as tabelas consolidadas com sucesso!")


if __name__ == "__main__":
    main()
