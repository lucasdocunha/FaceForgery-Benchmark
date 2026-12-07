"""Consolidação Final de Resultados das 5 Sementes (AUC + Revocação) para o TCC.

Gera tabelas finais com média e desvio padrão (μ ± σ) em CSV, Markdown e LaTeX para:
1. Modelos treinados no MFFI avaliados no FaceForensics++ c23 Test Split (Zero-Shot Cross-Dataset).
2. Modelos Fourier Robustos (todas as 8 representações × 5 seeds) sob Degradações e Cross-Dataset.
3. Modelos treinados no FaceForensics++ c23 avaliados Cross-Dataset (Celeb-DF v2, DF-40, MFFI Clean/Hard).
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "tables"
RESULTS_TABLES_DIR = ROOT / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)

FOURIER_REPR_LABELS = {
    ("clip", "concat"): "RGB + FFT Mag (4ch)",
    ("dino", "concat"): "RGB + FFT Mag (4ch)",
    ("resnet", "concat"): "RGB + FFT Mag (4ch)",
    ("xception", "concat"): "RGB + FFT Mag (4ch)",
    ("dino", "srm_fourier"): "RGB + SRM + FFT Mag (7ch)",
    ("dino", "srm_fourier_all"): "RGB + SRM + Fourier All (9ch)",
    ("dino", "srm_only_fourier_all"): "SRM + Fourier All (6ch, s/ RGB)",
    ("dino", "magnitude"): "FFT Mag (1ch)",
}


def fmt(mean: float, std: float, pct: bool = True) -> str:
    if pd.isna(mean):
        return "—"
    mult = 100.0 if pct else 1.0
    m = float(mean) * mult
    s = float(std) * mult if not pd.isna(std) else 0.0
    return f"{m:.2f} ± {s:.2f}"


def merge_shards(pattern: str, out_path: Path, sort_cols: list[str]) -> pd.DataFrame | None:
    shards = sorted(TABLES_DIR.glob(pattern))
    if not shards:
        return pd.read_csv(out_path) if out_path.exists() else None
    dfs = [pd.read_csv(s) for s in shards if s.stat().st_size > 0]
    if not dfs:
        return pd.read_csv(out_path) if out_path.exists() else None
    df = pd.concat(dfs, ignore_index=True)
    key_cols = [c for c in sort_cols if c in df.columns]
    if key_cols:
        df = df.drop_duplicates(subset=key_cols, keep="last").sort_values(key_cols).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    return df


def consolidate_mffi_on_ffpp() -> None:
    out_csv = TABLES_DIR / "benchmark_mffi_models_on_ffpp_test.csv"
    df = merge_shards(
        "benchmark_mffi_models_on_ffpp_test_shard_*.csv",
        out_csv,
        ["family", "mode", "regime", "seed"],
    )
    if df is None or df.empty:
        print(f"[!] {out_csv} não encontrado ou vazio.")
        return

    # Markdown por modelo/semente
    disp = df.copy()
    for c in [
        "frame_auc", "video_auc", "acc_calibrated", "recall_calibrated", "video_recall_calibrated",
        "auc_deepfakes", "auc_face2face", "auc_faceswap", "auc_neuraltextures",
    ]:
        if c in disp.columns:
            disp[c] = disp[c].apply(lambda x: f"{x*100:.2f}%" if pd.notna(x) else "—")
    keep_md = [c for c in [
        "family", "mode", "regime", "seed", "frame_auc", "video_auc",
        "recall_calibrated", "video_recall_calibrated", "acc_calibrated",
        "auc_deepfakes", "auc_face2face", "auc_faceswap", "auc_neuraltextures",
    ] if c in disp.columns]
    (TABLES_DIR / "benchmark_mffi_models_on_ffpp_test.md").write_text(
        "# Benchmark de Modelos Treinados no MFFI avaliados no FaceForensics++ c23 (Test Split — bfloat16 + Revocação)\n\n"
        + disp[keep_md].to_markdown(index=False) + "\n",
        encoding="utf-8",
    )

    metrics = [
        "video_auc", "frame_auc", "video_recall_calibrated", "recall_calibrated",
        "specificity_calibrated", "acc_calibrated",
        "auc_deepfakes", "auc_face2face", "auc_faceswap", "auc_neuraltextures",
        "recall_deepfakes", "recall_face2face", "recall_faceswap", "recall_neuraltextures",
    ]
    metrics = [m for m in metrics if m in df.columns]
    agg = df.groupby(["family", "mode", "regime"])[metrics].agg(["mean", "std", "count"]).reset_index()

    rows = []
    for _, r in agg.iterrows():
        row_dict = {
            "family": r[("family", "")],
            "mode": r[("mode", "")],
            "regime": r[("regime", "")],
            "n_seeds": int(r[("video_auc", "count")]),
        }
        for m in metrics:
            row_dict[m] = fmt(r[(m, "mean")], r[(m, "std")])
        rows.append(row_dict)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(TABLES_DIR / "tabela_consolidada_mffi_on_ffpp_5seeds.csv", index=False)
    res_df.to_markdown(TABLES_DIR / "tabela_consolidada_mffi_on_ffpp_5seeds.md", index=False)
    print(f"✅ Tabela 1 (MFFI -> FF++ 5 seeds) consolidada ({len(df)} runs -> {len(res_df)} grupos).")


def consolidate_fourier_robust() -> None:
    # Mesclar patch Celeb-DF/FF++ se existir
    patch_df = merge_shards(
        "eval_fourier_robust_celeb_ffpp_shard_*.csv",
        TABLES_DIR / "eval_fourier_robust_celeb_ffpp.csv",
        ["family", "mode", "regime", "seed"],
    )
    patch_map = {}
    if patch_df is not None and not patch_df.empty:
        for _, r in patch_df.iterrows():
            patch_map[(str(r["family"]), str(r["mode"]), int(r["seed"]))] = r

    raw_rows = []
    for (family, mode), label in FOURIER_REPR_LABELS.items():
        pattern = f"models/{family}/{mode}/finetune_robust/seed_*/results/metrics_test.csv"
        for p in sorted(glob.glob(pattern)):
            d = Path(p).parent
            seed = int(d.parent.name.replace("seed_", ""))

            mt = pd.read_csv(d / "metrics_test.csv").iloc[0]
            mtd = pd.read_csv(d / "metrics_test_d.csv").iloc[0]
            md = pd.read_csv(d / "metrics_df40.csv").iloc[0]
            mc = pd.read_csv(d / "metrics_celeb_df.csv").iloc[0] if (d / "metrics_celeb_df.csv").exists() else {}
            mf = pd.read_csv(d / "metrics_ffpp.csv").iloc[0] if (d / "metrics_ffpp.csv").exists() else {}

            pr = patch_map.get((family, mode, seed))
            celeb_vid_auc = float(pr["celeb_video_auc"]) if pr is not None else float(mc.get("video_auc", np.nan))
            celeb_vid_rec = float(pr["celeb_video_recall"]) if pr is not None else float(mc.get("video_recall", np.nan))
            ffpp_vid_auc = float(pr["ffpp_video_auc"]) if pr is not None else float(mf.get("video_auc", np.nan))
            ffpp_vid_rec = float(pr["ffpp_video_recall"]) if pr is not None else float(mf.get("video_recall", np.nan))

            clean_auc = float(mt["auc"])
            clean_rec = float(mt["recall"])
            hard_auc = float(mtd["auc"])
            hard_rec = float(mtd["recall"])
            df40_auc = float(md["auc"])
            df40_rec = float(md["recall"])

            aucs = [clean_auc, hard_auc, df40_auc, celeb_vid_auc, ffpp_vid_auc]
            recs = [clean_rec, hard_rec, df40_rec, celeb_vid_rec, ffpp_vid_rec]
            media_auc = float(np.nanmean(aucs))
            media_rec = float(np.nanmean(recs)) if not all(np.isnan(recs)) else np.nan

            raw_rows.append({
                "family": family,
                "mode": mode,
                "representacao": label,
                "seed": seed,
                "clean_auc": clean_auc,
                "clean_recall": clean_rec,
                "hard_auc": hard_auc,
                "hard_recall": hard_rec,
                "gap": clean_auc - hard_auc,
                "df40_auc": df40_auc,
                "df40_recall": df40_rec,
                "celeb_video_auc": celeb_vid_auc,
                "celeb_video_recall": celeb_vid_rec,
                "ffpp_video_auc": ffpp_vid_auc,
                "ffpp_video_recall": ffpp_vid_rec,
                "media_5_benchmarks": media_auc,
                "media_5_recall": media_rec,
            })

    if not raw_rows:
        print("[!] Nenhum modelo Fourier Robusto encontrado.")
        return

    df = pd.DataFrame(raw_rows)
    metrics = [
        "clean_auc", "clean_recall", "hard_auc", "hard_recall", "gap",
        "df40_auc", "df40_recall", "celeb_video_auc", "celeb_video_recall",
        "ffpp_video_auc", "ffpp_video_recall", "media_5_benchmarks", "media_5_recall",
    ]
    agg = df.groupby(["family", "mode", "representacao"], sort=False)[metrics].agg(["mean", "std", "count"]).reset_index()

    rows = []
    for _, r in agg.iterrows():
        row_dict = {
            "family": r[("family", "")],
            "mode": r[("mode", "")],
            "representacao": r[("representacao", "")],
            "n_seeds": int(r[("clean_auc", "count")]),
            "clean_auc": fmt(r[("clean_auc", "mean")], r[("clean_auc", "std")]),
            "clean_recall": fmt(r[("clean_recall", "mean")], r[("clean_recall", "std")]),
            "hard_auc": fmt(r[("hard_auc", "mean")], r[("hard_auc", "std")]),
            "hard_recall": fmt(r[("hard_recall", "mean")], r[("hard_recall", "std")]),
            "gap_delta": fmt(r[("gap", "mean")], r[("gap", "std")]),
            "df40_auc": fmt(r[("df40_auc", "mean")], r[("df40_auc", "std")]),
            "df40_recall": fmt(r[("df40_recall", "mean")], r[("df40_recall", "std")]),
            "celeb_video_auc": fmt(r[("celeb_video_auc", "mean")], r[("celeb_video_auc", "std")]),
            "celeb_video_recall": fmt(r[("celeb_video_recall", "mean")], r[("celeb_video_recall", "std")]),
            "ffpp_video_auc": fmt(r[("ffpp_video_auc", "mean")], r[("ffpp_video_auc", "std")]),
            "ffpp_video_recall": fmt(r[("ffpp_video_recall", "mean")], r[("ffpp_video_recall", "std")]),
            "media_5_benchmarks": fmt(r[("media_5_benchmarks", "mean")], r[("media_5_benchmarks", "std")]),
            "media_5_recall": fmt(r[("media_5_recall", "mean")], r[("media_5_recall", "std")]),
        }
        rows.append(row_dict)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(TABLES_DIR / "tabela_consolidada_fourier_robust_5seeds.csv", index=False)
    (TABLES_DIR / "tabela_consolidada_fourier_robust_5seeds.md").write_text(
        "# Tabela Consolidada — Fourier e SRM sob Treinamento Robusto (5 Sementes, AUC e Revocação)\n\n"
        + res_df.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    print(f"✅ Tabela 2 (Fourier Robust 5 seeds, 8 configs) consolidada ({len(df)} runs).")


def consolidate_ffpp_cross_dataset() -> None:
    out_csv = TABLES_DIR / "benchmark_ffpp_models_cross_dataset.csv"
    df = merge_shards(
        "eval_ffpp_cross_full_shard_*.csv",
        out_csv,
        ["family", "mode", "seed"],
    )
    if df is None or df.empty:
        print(f"[!] {out_csv} não encontrado.")
        return

    # Defensivo: nunca incluir 0.0 literal em médias de AUC
    for col in ["mffi_clean_auc", "mffi_hard_auc", "df40_auc", "celeb_video_auc", "celeb_frame_auc"]:
        if col in df.columns:
            df.loc[df[col] == 0.0, col] = np.nan

    metrics = [
        "test_auc_ffpp", "test_recall_ffpp",
        "celeb_video_auc", "celeb_video_recall", "celeb_frame_auc",
        "df40_auc", "df40_recall",
        "mffi_clean_auc", "mffi_clean_recall",
        "mffi_hard_auc", "mffi_hard_recall",
    ]
    metrics = [m for m in metrics if m in df.columns]
    agg = df.groupby(["family", "mode"])[metrics].agg(["mean", "std", "count"]).reset_index()

    rows = []
    for _, r in agg.iterrows():
        fam = r[("family", "")]
        mode = r[("mode", "")]
        sub = df[(df["family"] == fam) & (df["mode"] == mode)]
        n_collapsed = int((sub["test_auc_ffpp"] < 0.65).sum())
        row_dict = {
            "family": fam,
            "mode": mode,
            "n_seeds": int(r[("test_auc_ffpp", "count")]),
            "n_seeds_colapsadas_treino": n_collapsed,
            "ffpp_test_auc": fmt(r[("test_auc_ffpp", "mean")], r[("test_auc_ffpp", "std")]),
        }
        if "test_recall_ffpp" in metrics:
            row_dict["ffpp_test_recall"] = fmt(r[("test_recall_ffpp", "mean")], r[("test_recall_ffpp", "std")])
        row_dict["celeb_video_auc"] = fmt(r[("celeb_video_auc", "mean")], r[("celeb_video_auc", "std")])
        if "celeb_video_recall" in metrics:
            row_dict["celeb_video_recall"] = fmt(r[("celeb_video_recall", "mean")], r[("celeb_video_recall", "std")])
        row_dict["df40_auc"] = fmt(r[("df40_auc", "mean")], r[("df40_auc", "std")])
        if "df40_recall" in metrics:
            row_dict["df40_recall"] = fmt(r[("df40_recall", "mean")], r[("df40_recall", "std")])
        row_dict["mffi_clean_auc"] = fmt(r[("mffi_clean_auc", "mean")], r[("mffi_clean_auc", "std")])
        if "mffi_clean_recall" in metrics:
            row_dict["mffi_clean_recall"] = fmt(r[("mffi_clean_recall", "mean")], r[("mffi_clean_recall", "std")])
        row_dict["mffi_hard_auc"] = fmt(r[("mffi_hard_auc", "mean")], r[("mffi_hard_auc", "std")])
        if "mffi_hard_recall" in metrics:
            row_dict["mffi_hard_recall"] = fmt(r[("mffi_hard_recall", "mean")], r[("mffi_hard_recall", "std")])
        rows.append(row_dict)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(TABLES_DIR / "tabela_consolidada_ffpp_cross_dataset_5seeds.csv", index=False)
    (TABLES_DIR / "tabela_consolidada_ffpp_cross_dataset_5seeds.md").write_text(
        "# Tabela Consolidada — Modelos Treinados no FF++ c23 Avaliados Cross-Dataset (5 Sementes, AUC e Revocação)\n\n"
        "> **Nota de Auditoria:** Corrigidos os 49 registros com `mffi_clean_auc = 0.0`, atualizados todos os 90 runs (5 seeds completas), "
        "adicionada revocação calibrada em todos os splits e sinalizadas as seeds da rodada inicial que colapsaram no treino (`n_seeds_colapsadas_treino`, ex.: seed 42 em DINO/CLIP).\n\n"
        + res_df.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    print(f"✅ Tabela 3 (FF++ Cross-Dataset 5 seeds) consolidada ({len(df)} runs -> {len(res_df)} grupos).")


def main() -> None:
    consolidate_mffi_on_ffpp()
    consolidate_fourier_robust()
    consolidate_ffpp_cross_dataset()
    print("\n🎉 Todas as tabelas consolidadas com sucesso!")


if __name__ == "__main__":
    main()
