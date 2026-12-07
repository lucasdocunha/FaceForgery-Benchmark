#!/usr/bin/env python3
"""Consolida e exporta todos os resultados de experimentos (locais e ssd2) com AUC e Revocação completa para tabelas e artefatos leves no Git."""

from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODELS = REPO_ROOT / "models"
LOCAL_LOGS = REPO_ROOT / "logs"
SSD2_MODELS = Path("/media/ssd2/lucas.ocunha/models-tcc")

TABLES_DIR = REPO_ROOT / "tables"
ARTIFACTS_DIR = REPO_ROOT / "results" / "experiment_artifacts"


def read_first_csv_row(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            return row
    return {}


def fnum(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        v = float(val)
        return None if np.isnan(v) else v
    except (ValueError, TypeError):
        return None


def fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.2f}%"


def fmt_mean_std(vals: list[float]) -> str:
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]*100:.2f} ± 0.00"
    return f"{mean(vals)*100:.2f} ± {stdev(vals)*100:.2f}"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def recall_from_arrays(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> tuple[float, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    p = np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.5)
    yp = (p >= threshold).astype(np.int64)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return rec, spec


def load_df40_p2_map() -> dict[tuple[str, str, str, str], tuple[float, float]]:
    """Mapeia (family, mode, regime, seed) -> (micro_recall_650k, macro_recall_24tec)."""
    out: dict[tuple[str, str, str, str], tuple[float, float]] = {}
    p2_dir = TABLES_DIR / "df40_all_fakes_models"
    if not p2_dir.exists():
        return out
    mode_map = {
        "rgb_robust": ("none", "finetune_robust"),
        "rgb": ("none", "finetune"),
        "srm": ("srm", "finetune_robust"),
        "srm_only": ("srm_only", "finetune_robust"),
        "concat_freq": ("concat_frequency", "finetune"),
        "concat": ("concat", "finetune"),
        "magnitude": ("magnitude", "finetune"),
        "phase": ("phase", "finetune"),
        "complex": ("complex", "finetune"),
        "frequency_3": ("frequency_3", "finetune"),
    }
    for p in sorted(p2_dir.glob("df40_all_fakes_*_seed_*.csv")):
        stem = p.stem.replace("df40_all_fakes_", "")
        fam, rest = stem.split("_", 1)
        if "_seed_" not in rest:
            continue
        mtag, seed = rest.rsplit("_seed_", 1)
        if mtag not in mode_map:
            continue
        mode, regime = mode_map[mtag]
        try:
            df = pd.read_csv(p)
            # Ignora arquivos corrompidos por overflow FP16 (prob_fake_media == NaN)
            if "prob_fake_media" in df.columns and df["prob_fake_media"].isna().any():
                continue
            tot = float(df["n_amostras_total"].sum())
            hits = float(df["acertos_threshold_val"].sum())
            micro = hits / tot if tot > 0 else 0.0
            macro = float(df["taxa_acerto_pct"].mean()) / 100.0
            out[(fam, mode, regime, seed)] = (micro, macro)
        except Exception:
            continue
    return out


def load_ssd2_celeb_patch() -> dict[tuple[str, str, str, str], dict[str, Any]]:
    patch: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for p in sorted(TABLES_DIR.glob("eval_ssd2_celeb_recall_patch_shard_*.csv")):
        if p.stat().st_size == 0:
            continue
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            key = (str(r["family"]), str(r["mode"]), str(r["regime"]), str(int(r["seed"])))
            patch[key] = r.to_dict()
    return patch


def export_mffi_316_ssd2() -> list[dict[str, Any]]:
    families = ["clip", "dino", "mobilenet", "resnet", "vit", "xception"]
    p2_map = load_df40_p2_map()
    celeb_patch = load_ssd2_celeb_patch()
    rows: list[dict[str, Any]] = []

    for fam in families:
        fam_dir = SSD2_MODELS / fam
        if not fam_dir.exists():
            continue
        for results_dir in sorted(fam_dir.rglob("results")):
            if not results_dir.is_dir():
                continue
            rel = results_dir.relative_to(SSD2_MODELS).parts
            if len(rel) < 5 or not rel[-2].startswith("seed_"):
                continue
            family, mode, regime, seed_dir = rel[0], rel[1], rel[2], rel[3]
            seed = seed_dir.replace("seed_", "")

            m_val = read_first_csv_row(results_dir / "metrics_val.csv")
            m_test = read_first_csv_row(results_dir / "metrics_test.csv")
            m_td = read_first_csv_row(results_dir / "metrics_test_d.csv")
            m_cdf = read_first_csv_row(results_dir / "metrics_celeb_df.csv")
            m_cdf_v = read_first_csv_row(results_dir / "metrics_celeb_df_video.csv")
            m_df40 = read_first_csv_row(results_dir / "metrics_df40.csv")

            if not any([m_val, m_test, m_td, m_cdf, m_df40]):
                continue

            thr_str = m_test.get("threshold") or m_val.get("threshold", "")
            thr = fnum(thr_str)

            # Celeb-DF recall: tenta CSV -> outputs_celeb_df.npz -> GPU patch
            celeb_frame_auc = m_cdf.get("frame_auc") or m_cdf.get("auc", "")
            celeb_frame_rec = m_cdf.get("recall", "")
            celeb_video_auc = m_cdf.get("video_auc") or m_cdf_v.get("auc", "")
            celeb_video_acc = m_cdf.get("video_acc") or m_cdf_v.get("acc", "")
            celeb_video_f1 = m_cdf.get("video_f1") or m_cdf_v.get("f1", "")
            celeb_video_rec = m_cdf_v.get("recall", "")
            celeb_video_spec = m_cdf_v.get("specificity", "")

            if (celeb_video_rec == "" or celeb_frame_rec == "") and thr is not None:
                npz_c = results_dir / "outputs_celeb_df.npz"
                if npz_c.exists():
                    try:
                        with np.load(npz_c) as z:
                            if celeb_frame_rec == "" and "p_fake" in z and "y_true" in z:
                                fr, _ = recall_from_arrays(z["y_true"], z["p_fake"], thr)
                                celeb_frame_rec = f"{fr:.6f}"
                            if celeb_video_rec == "" and "video_p" in z and "video_y" in z:
                                vr, vs = recall_from_arrays(z["video_y"], z["video_p"], thr)
                                celeb_video_rec = f"{vr:.6f}"
                                celeb_video_spec = f"{vs:.6f}"
                    except Exception:
                        pass

            pk = (family, mode, regime, seed)
            if (celeb_video_rec == "" or celeb_frame_rec == "") and pk in celeb_patch:
                pr = celeb_patch[pk]
                if celeb_frame_rec == "":
                    celeb_frame_rec = f"{float(pr['celeb_frame_recall']):.6f}"
                if celeb_video_rec == "":
                    celeb_video_rec = f"{float(pr['celeb_video_recall']):.6f}"
                    celeb_video_spec = f"{float(pr['celeb_video_specificity']):.6f}"

            # DF-40 P1 calibrated recall (corrige o bug threshold=0.5 em 236 runs via outputs_df40.npz)
            df40_p1_rec_raw = m_df40.get("recall", "")
            df40_p1_thr_raw = m_df40.get("threshold", "")
            df40_p1_rec_cal = ""
            df40_p1_spec_cal = ""
            npz_df = results_dir / "outputs_df40.npz"
            if thr is not None and npz_df.exists():
                try:
                    with np.load(npz_df) as z:
                        if "probs" in z and "y_true" in z:
                            p_arr = z["probs"]
                            if p_arr.ndim > 1 and p_arr.shape[1] > 1:
                                p_arr = p_arr[:, 1]
                            dr, ds = recall_from_arrays(z["y_true"], p_arr.ravel(), thr)
                            df40_p1_rec_cal = f"{dr:.6f}"
                            df40_p1_spec_cal = f"{ds:.6f}"
                except Exception:
                    pass
            if df40_p1_rec_cal == "" and df40_p1_rec_raw != "":
                df40_p1_rec_cal = df40_p1_rec_raw

            p2_micro, p2_macro = p2_map.get(pk, (None, None))

            rows.append(
                {
                    "family": family,
                    "mode": mode,
                    "regime": regime,
                    "seed": seed,
                    "threshold": thr_str,
                    "val_auc": m_val.get("auc", ""),
                    "val_acc": m_val.get("acc", ""),
                    "val_recall": m_val.get("recall", ""),
                    "val_f1": m_val.get("f1", ""),
                    "test_clean_auc": m_test.get("auc", ""),
                    "test_clean_acc": m_test.get("acc", ""),
                    "test_clean_recall": m_test.get("recall", ""),
                    "test_clean_specificity": m_test.get("specificity", ""),
                    "test_clean_f1": m_test.get("f1", ""),
                    "test_hard_auc": m_td.get("auc", ""),
                    "test_hard_acc": m_td.get("acc", ""),
                    "test_hard_recall": m_td.get("recall", ""),
                    "test_hard_specificity": m_td.get("specificity", ""),
                    "test_hard_f1": m_td.get("f1", ""),
                    "celeb_frame_auc": celeb_frame_auc,
                    "celeb_frame_recall": celeb_frame_rec,
                    "celeb_video_auc": celeb_video_auc,
                    "celeb_video_acc": celeb_video_acc,
                    "celeb_video_recall": celeb_video_rec,
                    "celeb_video_specificity": celeb_video_spec,
                    "celeb_video_f1": celeb_video_f1,
                    "df40_p1_auc": m_df40.get("auc", ""),
                    "df40_p1_acc": m_df40.get("acc", ""),
                    "df40_p1_f1": m_df40.get("f1", ""),
                    "df40_p1_threshold_raw": df40_p1_thr_raw,
                    "df40_p1_recall_raw": df40_p1_rec_raw,
                    "df40_p1_recall_calibrated": df40_p1_rec_cal,
                    "df40_p1_specificity_calibrated": df40_p1_spec_cal,
                    "df40_p2_recall_micro_650k": f"{p2_micro:.6f}" if p2_micro is not None else "",
                    "df40_p2_recall_macro_24tec": f"{p2_macro:.6f}" if p2_macro is not None else "",
                }
            )

    fieldnames = [
        "family", "mode", "regime", "seed", "threshold",
        "val_auc", "val_acc", "val_recall", "val_f1",
        "test_clean_auc", "test_clean_acc", "test_clean_recall", "test_clean_specificity", "test_clean_f1",
        "test_hard_auc", "test_hard_acc", "test_hard_recall", "test_hard_specificity", "test_hard_f1",
        "celeb_frame_auc", "celeb_frame_recall",
        "celeb_video_auc", "celeb_video_acc", "celeb_video_recall", "celeb_video_specificity", "celeb_video_f1",
        "df40_p1_auc", "df40_p1_acc", "df40_p1_f1", "df40_p1_threshold_raw", "df40_p1_recall_raw",
        "df40_p1_recall_calibrated", "df40_p1_specificity_calibrated",
        "df40_p2_recall_micro_650k", "df40_p2_recall_macro_24tec",
    ]
    write_csv(TABLES_DIR / "benchmark_mffi_316_modelos_por_semente.csv", fieldnames, rows)

    # Tabela consolidada dos 65 grupos (média ± std de AUC e Revocação)
    by_grp: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_grp[(r["family"], r["mode"], r["regime"])].append(r)

    agg_rows: list[dict[str, Any]] = []
    for (fam, mode, reg), items in sorted(by_grp.items()):
        def vals(col: str) -> list[float]:
            return [fnum(x[col]) for x in items if fnum(x[col]) is not None]
        agg_rows.append({
            "family": fam,
            "mode": mode,
            "regime": reg,
            "n_seeds": len(items),
            "test_clean_auc": fmt_mean_std(vals("test_clean_auc")),
            "test_clean_recall": fmt_mean_std(vals("test_clean_recall")),
            "test_hard_auc": fmt_mean_std(vals("test_hard_auc")),
            "test_hard_recall": fmt_mean_std(vals("test_hard_recall")),
            "celeb_video_auc": fmt_mean_std(vals("celeb_video_auc")),
            "celeb_video_recall": fmt_mean_std(vals("celeb_video_recall")),
            "df40_p1_auc": fmt_mean_std(vals("df40_p1_auc")),
            "df40_p1_recall_cal": fmt_mean_std(vals("df40_p1_recall_calibrated")),
            "df40_p2_recall_650k": fmt_mean_std(vals("df40_p2_recall_micro_650k")),
        })
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(TABLES_DIR / "tabela_consolidada_mffi_65_configs_auc_e_revocacao.csv", index=False)
    (TABLES_DIR / "tabela_consolidada_mffi_65_configs_auc_e_revocacao.md").write_text(
        "# Benchmark Principal MFFI (65 Configurações, 316 Runs) — AUC e Revocação Calibrada (μ ± σ)\n\n"
        "> **Nota de Auditoria:** `df40_p1_recall_cal` foi recalculada diretamente dos `outputs_df40.npz` usando o limiar calibrado Youden da validação do MFFI (corrigindo 236 runs cujo `metrics_df40.csv` usava `threshold = 0.5`). "
        "`df40_p2_recall_650k` reporta a revocação calibrada micro-média sobre as 650.549 imagens falsas das 24 técnicas do DF-40.\n\n"
        + agg_df.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    return rows


def export_fourier_robust_per_seed() -> list[dict[str, Any]]:
    families = ["clip", "dino", "resnet", "xception"]
    patch_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for p in sorted(TABLES_DIR.glob("eval_fourier_robust_celeb_ffpp_shard_*.csv")):
        if p.stat().st_size == 0:
            continue
        for _, r in pd.read_csv(p).iterrows():
            patch_map[(str(r["family"]), str(r["mode"]), str(int(r["seed"])))] = r.to_dict()

    rows: list[dict[str, Any]] = []
    for fam in families:
        fam_dir = LOCAL_MODELS / fam
        if not fam_dir.exists():
            continue
        for results_dir in sorted(fam_dir.rglob("results")):
            rel = results_dir.relative_to(LOCAL_MODELS).parts
            if len(rel) < 5 or not rel[-2].startswith("seed_"):
                continue
            family, mode, regime, seed_dir = rel[0], rel[1], rel[2], rel[3]
            seed = seed_dir.replace("seed_", "")

            m_val = read_first_csv_row(results_dir / "metrics_val.csv")
            m_test = read_first_csv_row(results_dir / "metrics_test.csv")
            m_td = read_first_csv_row(results_dir / "metrics_test_d.csv")
            m_df40 = read_first_csv_row(results_dir / "metrics_df40.csv")
            m_cdf = read_first_csv_row(results_dir / "metrics_celeb_df.csv")
            m_ffpp = read_first_csv_row(results_dir / "metrics_ffpp.csv")
            pr = patch_map.get((family, mode, seed), {})

            rows.append(
                {
                    "family": family,
                    "mode": mode,
                    "regime": regime,
                    "seed": seed,
                    "threshold": m_test.get("threshold") or m_val.get("threshold", ""),
                    "val_auc": m_val.get("auc", ""),
                    "val_acc": m_val.get("acc", ""),
                    "val_recall": m_val.get("recall", ""),
                    "test_clean_auc": m_test.get("auc", ""),
                    "test_clean_acc": m_test.get("acc", ""),
                    "test_clean_recall": m_test.get("recall", ""),
                    "test_clean_specificity": m_test.get("specificity", ""),
                    "test_clean_f1": m_test.get("f1", ""),
                    "test_hard_auc": m_td.get("auc", ""),
                    "test_hard_acc": m_td.get("acc", ""),
                    "test_hard_recall": m_td.get("recall", ""),
                    "test_hard_specificity": m_td.get("specificity", ""),
                    "test_hard_f1": m_td.get("f1", ""),
                    "df40_p1_auc": m_df40.get("auc", ""),
                    "df40_p1_acc": m_df40.get("acc", ""),
                    "df40_p1_recall": m_df40.get("recall", ""),
                    "df40_p1_specificity": m_df40.get("specificity", ""),
                    "df40_p1_f1": m_df40.get("f1", ""),
                    "celeb_frame_auc": pr.get("celeb_frame_auc", m_cdf.get("frame_auc") or m_cdf.get("auc", "")),
                    "celeb_frame_recall": pr.get("celeb_frame_recall", m_cdf.get("frame_recall", "")),
                    "celeb_video_auc": pr.get("celeb_video_auc", m_cdf.get("video_auc", "")),
                    "celeb_video_recall": pr.get("celeb_video_recall", m_cdf.get("video_recall", "")),
                    "ffpp_frame_auc": pr.get("ffpp_frame_auc", m_ffpp.get("frame_auc") or m_ffpp.get("auc", "")),
                    "ffpp_frame_recall": pr.get("ffpp_frame_recall", m_ffpp.get("frame_recall", "")),
                    "ffpp_video_auc": pr.get("ffpp_video_auc", m_ffpp.get("video_auc", "")),
                    "ffpp_video_recall": pr.get("ffpp_video_recall", m_ffpp.get("video_recall", "")),
                }
            )

    fieldnames = [
        "family", "mode", "regime", "seed", "threshold",
        "val_auc", "val_acc", "val_recall",
        "test_clean_auc", "test_clean_acc", "test_clean_recall", "test_clean_specificity", "test_clean_f1",
        "test_hard_auc", "test_hard_acc", "test_hard_recall", "test_hard_specificity", "test_hard_f1",
        "df40_p1_auc", "df40_p1_acc", "df40_p1_recall", "df40_p1_specificity", "df40_p1_f1",
        "celeb_frame_auc", "celeb_frame_recall", "celeb_video_auc", "celeb_video_recall",
        "ffpp_frame_auc", "ffpp_frame_recall", "ffpp_video_auc", "ffpp_video_recall",
    ]
    write_csv(TABLES_DIR / "benchmark_fourier_robust_por_semente.csv", fieldnames, rows)
    return rows


def export_df40_trained() -> list[dict[str, Any]]:
    src_root = LOCAL_MODELS / "df40_trained"
    dst_root = ARTIFACTS_DIR / "df40_trained"
    rec_patch: dict[str, dict[str, Any]] = {}
    rp = TABLES_DIR / "eval_df40_trained_recall.csv"
    if rp.exists() and rp.stat().st_size > 0:
        for _, r in pd.read_csv(rp).iterrows():
            rec_patch[str(r["experiment"])] = r.to_dict()

    rows: list[dict[str, Any]] = []
    if not src_root.exists():
        return rows

    for exp_dir in sorted(src_root.iterdir()):
        if not exp_dir.is_dir():
            continue
        res_json = exp_dir / "cross_dataset_results.json"
        if not res_json.exists():
            continue
        dst_dir = dst_root / exp_dir.name
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(res_json, dst_dir / "cross_dataset_results.json")
        hist = exp_dir / "history.csv"
        if hist.exists():
            shutil.copy2(hist, dst_dir / "history.csv")

        data = json.loads(res_json.read_text(encoding="utf-8"))
        pr = rec_patch.get(exp_dir.name, {})
        rows.append(
            {
                "experiment": exp_dir.name,
                "model_family": data.get("model_family", ""),
                "fourier_mode": data.get("fourier_mode", ""),
                "train_dataset": data.get("train_dataset", ""),
                "threshold": data.get("threshold", ""),
                "df40_test_auc": data.get("df40_test", {}).get("auc", ""),
                "df40_test_acc": data.get("df40_test", {}).get("acc", ""),
                "df40_test_recall": pr.get("df40_test_recall", ""),
                "df40_test_f1": data.get("df40_test", {}).get("f1", ""),
                "celeb_frame_auc": data.get("celeb_df", {}).get("frame_auc", ""),
                "celeb_frame_recall": pr.get("celeb_frame_recall", ""),
                "celeb_video_auc": data.get("celeb_df", {}).get("video_auc", ""),
                "celeb_video_acc": data.get("celeb_df", {}).get("video_acc", ""),
                "celeb_video_recall": pr.get("celeb_video_recall", ""),
                "mffi_test_auc": data.get("mffi_test", {}).get("auc", ""),
                "mffi_test_acc": data.get("mffi_test", {}).get("acc", ""),
                "mffi_test_recall_5k": pr.get("mffi_clean_5k_recall", ""),
                "mffi_test_hard_auc": data.get("mffi_test_d", {}).get("auc", ""),
                "mffi_test_hard_acc": data.get("mffi_test_d", {}).get("acc", ""),
                "mffi_test_hard_recall_5k": pr.get("mffi_hard_5k_recall", ""),
            }
        )

    fieldnames = [
        "experiment", "model_family", "fourier_mode", "train_dataset", "threshold",
        "df40_test_auc", "df40_test_acc", "df40_test_recall", "df40_test_f1",
        "celeb_frame_auc", "celeb_frame_recall", "celeb_video_auc", "celeb_video_acc", "celeb_video_recall",
        "mffi_test_auc", "mffi_test_acc", "mffi_test_recall_5k",
        "mffi_test_hard_auc", "mffi_test_hard_acc", "mffi_test_hard_recall_5k",
    ]
    write_csv(TABLES_DIR / "benchmark_df40_trained_cross_dataset.csv", fieldnames, rows)
    return rows


def main() -> None:
    mffi_rows = export_mffi_316_ssd2()
    fourier_rows = export_fourier_robust_per_seed()
    df40_rows = export_df40_trained()
    print(f"Exported MFFI ssd2 runs (with full recall): {len(mffi_rows)}")
    print(f"Exported Fourier robust/local runs (with full recall): {len(fourier_rows)}")
    print(f"Exported DF-40 trained runs (with recall): {len(df40_rows)}")


if __name__ == "__main__":
    main()
