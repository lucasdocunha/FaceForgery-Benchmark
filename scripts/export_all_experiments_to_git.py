#!/usr/bin/env python3
"""Consolida e exporta todos os resultados de experimentos (locais e ssd2) para tabelas e artefatos leves no Git."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from statistics import mean, stdev
from typing import Any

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
        return float(val)
    except (ValueError, TypeError):
        return None


def fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.2f}%"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def export_mffi_320_ssd2() -> list[dict[str, Any]]:
    families = ["clip", "dino", "mobilenet", "resnet", "vit", "xception"]
    rows: list[dict[str, Any]] = []
    for fam in families:
        fam_dir = SSD2_MODELS / fam
        if not fam_dir.exists():
            continue
        for results_dir in sorted(fam_dir.rglob("results")):
            if not results_dir.is_dir():
                continue
            rel = results_dir.relative_to(SSD2_MODELS).parts
            # expected: family / mode / regime / seed_X / results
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

            celeb_frame_auc = m_cdf.get("frame_auc") or m_cdf.get("auc", "")
            celeb_video_auc = m_cdf.get("video_auc") or m_cdf_v.get("auc", "")
            celeb_video_acc = m_cdf.get("video_acc") or m_cdf_v.get("acc", "")
            celeb_video_f1 = m_cdf.get("video_f1") or m_cdf_v.get("f1", "")

            rows.append(
                {
                    "family": family,
                    "mode": mode,
                    "regime": regime,
                    "seed": seed,
                    "threshold": m_test.get("threshold") or m_val.get("threshold", ""),
                    "val_auc": m_val.get("auc", ""),
                    "val_acc": m_val.get("acc", ""),
                    "val_f1": m_val.get("f1", ""),
                    "test_clean_auc": m_test.get("auc", ""),
                    "test_clean_acc": m_test.get("acc", ""),
                    "test_clean_f1": m_test.get("f1", ""),
                    "test_hard_auc": m_td.get("auc", ""),
                    "test_hard_acc": m_td.get("acc", ""),
                    "test_hard_f1": m_td.get("f1", ""),
                    "celeb_frame_auc": celeb_frame_auc,
                    "celeb_video_auc": celeb_video_auc,
                    "celeb_video_acc": celeb_video_acc,
                    "celeb_video_f1": celeb_video_f1,
                    "df40_p1_auc": m_df40.get("auc", ""),
                    "df40_p1_acc": m_df40.get("acc", ""),
                    "df40_p1_f1": m_df40.get("f1", ""),
                }
            )

    fieldnames = [
        "family",
        "mode",
        "regime",
        "seed",
        "threshold",
        "val_auc",
        "val_acc",
        "val_f1",
        "test_clean_auc",
        "test_clean_acc",
        "test_clean_f1",
        "test_hard_auc",
        "test_hard_acc",
        "test_hard_f1",
        "celeb_frame_auc",
        "celeb_video_auc",
        "celeb_video_acc",
        "celeb_video_f1",
        "df40_p1_auc",
        "df40_p1_acc",
        "df40_p1_f1",
    ]
    write_csv(TABLES_DIR / "benchmark_mffi_316_modelos_por_semente.csv", fieldnames, rows)
    return rows


def export_fourier_robust_per_seed() -> list[dict[str, Any]]:
    families = ["clip", "dino", "resnet", "xception"]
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

            rows.append(
                {
                    "family": family,
                    "mode": mode,
                    "regime": regime,
                    "seed": seed,
                    "threshold": m_test.get("threshold") or m_val.get("threshold", ""),
                    "val_auc": m_val.get("auc", ""),
                    "val_acc": m_val.get("acc", ""),
                    "test_clean_auc": m_test.get("auc", ""),
                    "test_clean_acc": m_test.get("acc", ""),
                    "test_clean_f1": m_test.get("f1", ""),
                    "test_hard_auc": m_td.get("auc", ""),
                    "test_hard_acc": m_td.get("acc", ""),
                    "test_hard_f1": m_td.get("f1", ""),
                    "df40_p1_auc": m_df40.get("auc", ""),
                    "df40_p1_acc": m_df40.get("acc", ""),
                    "df40_p1_f1": m_df40.get("f1", ""),
                    "celeb_frame_auc": m_cdf.get("frame_auc") or m_cdf.get("auc", ""),
                    "celeb_video_auc": m_cdf.get("video_auc", ""),
                    "ffpp_frame_auc": m_ffpp.get("frame_auc") or m_ffpp.get("auc", ""),
                    "ffpp_video_auc": m_ffpp.get("video_auc", ""),
                }
            )

    fieldnames = [
        "family",
        "mode",
        "regime",
        "seed",
        "threshold",
        "val_auc",
        "val_acc",
        "test_clean_auc",
        "test_clean_acc",
        "test_clean_f1",
        "test_hard_auc",
        "test_hard_acc",
        "test_hard_f1",
        "df40_p1_auc",
        "df40_p1_acc",
        "df40_p1_f1",
        "celeb_frame_auc",
        "celeb_video_auc",
        "ffpp_frame_auc",
        "ffpp_video_auc",
    ]
    write_csv(TABLES_DIR / "benchmark_fourier_robust_por_semente.csv", fieldnames, rows)
    return rows


def export_df40_trained() -> list[dict[str, Any]]:
    src_root = LOCAL_MODELS / "df40_trained"
    dst_root = ARTIFACTS_DIR / "df40_trained"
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
        rows.append(
            {
                "experiment": exp_dir.name,
                "model_family": data.get("model_family", ""),
                "fourier_mode": data.get("fourier_mode", ""),
                "train_dataset": data.get("train_dataset", ""),
                "threshold": data.get("threshold", ""),
                "df40_test_auc": data.get("df40_test", {}).get("auc", ""),
                "df40_test_acc": data.get("df40_test", {}).get("acc", ""),
                "df40_test_f1": data.get("df40_test", {}).get("f1", ""),
                "celeb_frame_auc": data.get("celeb_df", {}).get("frame_auc", ""),
                "celeb_video_auc": data.get("celeb_df", {}).get("video_auc", ""),
                "celeb_video_acc": data.get("celeb_df", {}).get("video_acc", ""),
                "mffi_test_auc": data.get("mffi_test", {}).get("auc", ""),
                "mffi_test_acc": data.get("mffi_test", {}).get("acc", ""),
                "mffi_test_hard_auc": data.get("mffi_test_d", {}).get("auc", ""),
                "mffi_test_hard_acc": data.get("mffi_test_d", {}).get("acc", ""),
            }
        )

    fieldnames = [
        "experiment",
        "model_family",
        "fourier_mode",
        "train_dataset",
        "threshold",
        "df40_test_auc",
        "df40_test_acc",
        "df40_test_f1",
        "celeb_frame_auc",
        "celeb_video_auc",
        "celeb_video_acc",
        "mffi_test_auc",
        "mffi_test_acc",
        "mffi_test_hard_auc",
        "mffi_test_hard_acc",
    ]
    write_csv(TABLES_DIR / "benchmark_df40_trained_cross_dataset.csv", fieldnames, rows)
    return rows


def export_lateral_diagnostics() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dst_dir = ARTIFACTS_DIR / "lateral_fusion_diagnostics"
    dst_dir.mkdir(parents=True, exist_ok=True)
    diag_rows: list[dict[str, Any]] = []

    for diag_path in sorted(LOCAL_MODELS.glob("lateral_*/**/fusion_diagnostics.json")):
        rel = diag_path.relative_to(LOCAL_MODELS).parts
        model_id = rel[0]
        seed = next((p.replace("seed_", "") for p in rel if p.startswith("seed_")), "42")
        shutil.copy2(diag_path, dst_dir / f"{model_id}_seed_{seed}_fusion_diagnostics.json")

        d = json.loads(diag_path.read_text(encoding="utf-8"))
        meta = d.get("meta", {})
        clean = d.get("test_clean", {})
        hard = d.get("test_hard", {})

        def stage_ratio(block: dict[str, Any], idx: int) -> Any:
            st = block.get(f"stage_{idx}", {})
            if isinstance(st, dict):
                return st.get("rel_injection_ratio", st.get("gamma_l2", ""))
            return ""

        diag_rows.append(
            {
                "modelo_id": model_id,
                "seed": seed,
                "fusion_mode": meta.get("fusion_mode", ""),
                "aux_mode": meta.get("aux_mode", ""),
                "trainable_params_m": meta.get("trainable_params_m", ""),
                "best_epoch": meta.get("best_epoch", ""),
                "ep0_val_auc": meta.get("ep0_val_auc", ""),
                "best_val_auc": meta.get("best_val_auc", ""),
                "clean_stage0_ratio": stage_ratio(clean, 0),
                "clean_stage1_ratio": stage_ratio(clean, 1),
                "clean_stage2_ratio": stage_ratio(clean, 2),
                "clean_stage3_ratio": stage_ratio(clean, 3),
                "hard_stage0_ratio": stage_ratio(hard, 0),
                "hard_stage1_ratio": stage_ratio(hard, 1),
                "hard_stage2_ratio": stage_ratio(hard, 2),
                "hard_stage3_ratio": stage_ratio(hard, 3),
            }
        )

    write_csv(
        TABLES_DIR / "diagnostico_fusao_lateral.csv",
        [
            "modelo_id",
            "seed",
            "fusion_mode",
            "aux_mode",
            "trainable_params_m",
            "best_epoch",
            "ep0_val_auc",
            "best_val_auc",
            "clean_stage0_ratio",
            "clean_stage1_ratio",
            "clean_stage2_ratio",
            "clean_stage3_ratio",
            "hard_stage0_ratio",
            "hard_stage1_ratio",
            "hard_stage2_ratio",
            "hard_stage3_ratio",
        ],
        diag_rows,
    )

    # Also merge Test-Hard full 182k shard CSVs from logs/lateral/
    shard_rows: list[dict[str, Any]] = []
    shard_fieldnames: list[str] = []
    for shard in sorted((LOCAL_LOGS / "lateral").glob("eval_test_hard_full_shard_*.csv")):
        with shard.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not shard_fieldnames and reader.fieldnames:
                shard_fieldnames = list(reader.fieldnames)
            for row in reader:
                shard_rows.append(row)
    if shard_rows and shard_fieldnames:
        shard_rows.sort(key=lambda r: float(r.get("full_test_d_auc") or 0.0), reverse=True)
        write_csv(TABLES_DIR / "eval_lateral_test_hard_integral_182k.csv", shard_fieldnames, shard_rows)

    return diag_rows, shard_rows


def export_moe_routing_weights() -> list[dict[str, Any]]:
    dst_dir = ARTIFACTS_DIR / "moe_routing_weights"
    dst_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for rw_path in sorted(LOCAL_MODELS.glob("moe_*/**/routing_weights.json")):
        rel = rw_path.relative_to(LOCAL_MODELS).parts
        model_id = rel[0]
        seed = next((p.replace("seed_", "") for p in rel if p.startswith("seed_")), "")
        shutil.copy2(rw_path, dst_dir / f"{model_id}_seed_{seed}_routing_weights.json")

        d = json.loads(rw_path.read_text(encoding="utf-8"))
        for split, weights in d.items():
            if not isinstance(weights, dict):
                continue
            row: dict[str, Any] = {
                "modelo_id": model_id,
                "seed": seed,
                "split": split,
            }
            for k in ["rgb", "mag", "phase", "srm", "rgb_srm", "edge", "highpass"]:
                if k in weights:
                    row[k] = weights[k]
            row["weights_json"] = json.dumps(weights, sort_keys=True)
            rows.append(row)

    write_csv(
        TABLES_DIR / "diagnostico_moe_routing_weights.csv",
        ["modelo_id", "seed", "split", "rgb", "mag", "phase", "srm", "rgb_srm", "edge", "highpass", "weights_json"],
        rows,
    )
    return rows


def export_experimental_extensions() -> list[dict[str, Any]]:
    exp_root = SSD2_MODELS / "experimental"
    dst_root = ARTIFACTS_DIR / "experimental"
    dst_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # 1. Graphs (GAT + SupCon)
    for name, subdir in [
        ("graph_gat", exp_root / "graphs" / "graph_gat_seed_42"),
        ("metric_supcon", exp_root / "graphs" / "metric_supcon_seed_42"),
    ]:
        if not subdir.exists():
            continue
        dst = dst_root / "graphs" / subdir.name
        dst.mkdir(parents=True, exist_ok=True)
        for fn in ["metrics.json", "test_metrics.json", "baseline_metrics.json", "calibration.json", "graph_diagnostics.json", "embedding_diagnostics.json"]:
            p = subdir / fn
            if p.exists():
                shutil.copy2(p, dst / fn)
        val_raw = json.loads((subdir / "metrics.json").read_text(encoding="utf-8")) if (subdir / "metrics.json").exists() else {}
        val_m = val_raw.get("frame", val_raw.get("primary", val_raw))
        test_m = json.loads((subdir / "test_metrics.json").read_text(encoding="utf-8")) if (subdir / "test_metrics.json").exists() else {}
        rows.append(
            {
                "categoria": "Graphs / Metric Learning",
                "experimento": name,
                "seed": "42",
                "val_n": val_m.get("n", ""),
                "val_auc": val_m.get("auc", ""),
                "val_acc": val_m.get("accuracy", ""),
                "val_f1": val_m.get("f1", ""),
                "test_clean_n": test_m.get("n", ""),
                "test_clean_auc": test_m.get("auc", ""),
                "test_clean_acc": test_m.get("accuracy", ""),
                "test_clean_f1": test_m.get("f1", ""),
                "test_hard_auc": "",
                "celeb_frame_auc": "",
                "celeb_video_auc": "",
                "df40_p1_auc": "",
                "observacoes": "MFFI test integral (181.947 imagens); DINO feature graph/SupCon",
            }
        )

    # 2. Reconstruction CAE (5 seeds)
    cae_dir = exp_root / "reconstruction"
    if cae_dir.exists():
        for seed_dir in sorted(cae_dir.glob("cae_seed_*")):
            seed = seed_dir.name.replace("cae_seed_", "")
            vm_path = seed_dir / "validation_metrics.json"
            if not vm_path.exists():
                continue
            dst = dst_root / "reconstruction" / seed_dir.name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(vm_path, dst / "validation_metrics.json")
            vm = json.loads(vm_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "categoria": "Reconstruction (CAE Anomaly)",
                    "experimento": "cae_reconstruction_error",
                    "seed": seed,
                    "val_n": vm.get("n", ""),
                    "val_auc": vm.get("auc", ""),
                    "val_acc": vm.get("accuracy", ""),
                    "val_f1": vm.get("f1", ""),
                    "test_clean_n": "",
                    "test_clean_auc": "",
                    "test_clean_acc": "",
                    "test_clean_f1": "",
                    "test_hard_auc": "",
                    "celeb_frame_auc": "",
                    "celeb_video_auc": "",
                    "df40_p1_auc": "",
                    "observacoes": "Autoencoder convolucional treinado apenas em reais (erro de reconstrução)",
                }
            )

    # 3. Reconstruction Recon-Only ResNet-18 (5 seeds + cross-dataset)
    ro_dir = exp_root / "reconstruction_recon_only"
    if ro_dir.exists():
        summary_csv = ro_dir / "cross_dataset_summary.csv"
        if summary_csv.exists():
            dst = dst_root / "reconstruction_recon_only"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(summary_csv, dst / "cross_dataset_summary.csv")
        for seed_dir in sorted(ro_dir.glob("recon_only_seed_*")):
            seed = seed_dir.name.replace("recon_only_seed_", "")
            vm_path = seed_dir / "validation_metrics.json"
            if not vm_path.exists():
                continue
            dst = dst_root / "reconstruction_recon_only" / seed_dir.name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(vm_path, dst / "validation_metrics.json")
            vm = json.loads(vm_path.read_text(encoding="utf-8"))
            m_cdf = read_first_csv_row(seed_dir / "results" / "metrics_celeb_df.csv")
            m_cdf_v = read_first_csv_row(seed_dir / "results" / "metrics_celeb_df_video.csv")
            m_df40 = read_first_csv_row(seed_dir / "results" / "metrics_df40.csv")
            rows.append(
                {
                    "categoria": "Reconstruction (ResNet-18 Recon-Only)",
                    "experimento": "resnet18_recon_only",
                    "seed": seed,
                    "val_n": vm.get("n", ""),
                    "val_auc": vm.get("auc", ""),
                    "val_acc": vm.get("accuracy", ""),
                    "val_f1": vm.get("f1", ""),
                    "test_clean_n": "",
                    "test_clean_auc": "",
                    "test_clean_acc": "",
                    "test_clean_f1": "",
                    "test_hard_auc": "",
                    "celeb_frame_auc": m_cdf.get("frame_auc") or m_cdf.get("auc", ""),
                    "celeb_video_auc": m_cdf.get("video_auc") or m_cdf_v.get("auc", ""),
                    "df40_p1_auc": m_df40.get("auc", ""),
                    "observacoes": "Classificador ResNet-18 sobre imagem reconstruída pelo CAE",
                }
            )

    # 4. SBI (Self-Blended Images, 5 seeds)
    sbi_dir = exp_root / "sbi"
    if sbi_dir.exists():
        for seed_dir in sorted(sbi_dir.glob("sbi_sbi_seed_*")):
            seed = seed_dir.name.replace("sbi_sbi_seed_", "")
            vm_path = seed_dir / "validation_metrics.json"
            if not vm_path.exists():
                continue
            dst = dst_root / "sbi" / seed_dir.name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(vm_path, dst / "validation_metrics.json")
            vm = json.loads(vm_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "categoria": "Self-Blended Images (SBI)",
                    "experimento": "sbi_synthetic_fakes",
                    "seed": seed,
                    "val_n": vm.get("n", ""),
                    "val_auc": vm.get("auc", ""),
                    "val_acc": vm.get("accuracy", ""),
                    "val_f1": vm.get("f1", ""),
                    "test_clean_n": "",
                    "test_clean_auc": "",
                    "test_clean_acc": "",
                    "test_clean_f1": "",
                    "test_hard_auc": "",
                    "celeb_frame_auc": "",
                    "celeb_video_auc": "",
                    "df40_p1_auc": "",
                    "observacoes": "Treino com pseudo-fakes SBI sobre rostos reais do MFFI",
                }
            )

    # 5. VLMs (SmolVLM + Qwen2.5-VL-3B LoRA)
    for cat_name, base_dir, pattern, prefix, note in [
        ("VLM (SmolVLM LoRA)", exp_root / "vlm", "vlm_smol_seed_*", "vlm_smol_seed_", "Piloto limitado (n=16 frames val)"),
        ("VLM (Qwen2.5-VL-3B LoRA)", exp_root / "vlm_qwen25_3b", "qwen3b_lora_seed_*", "qwen3b_lora_seed_", "Piloto limitado (n=64 frames val)"),
    ]:
        if not base_dir.exists():
            continue
        for seed_dir in sorted(base_dir.glob(pattern)):
            seed = seed_dir.name.replace(prefix, "")
            m_path = seed_dir / "metrics.json"
            if not m_path.exists():
                continue
            dst = dst_root / base_dir.name / seed_dir.name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(m_path, dst / "metrics.json")
            m = json.loads(m_path.read_text(encoding="utf-8"))
            fr = m.get("frame", m)
            rows.append(
                {
                    "categoria": cat_name,
                    "experimento": seed_dir.name,
                    "seed": seed,
                    "val_n": fr.get("n", ""),
                    "val_auc": fr.get("auc", ""),
                    "val_acc": fr.get("accuracy", ""),
                    "val_f1": fr.get("f1", ""),
                    "test_clean_n": "",
                    "test_clean_auc": "",
                    "test_clean_acc": "",
                    "test_clean_f1": "",
                    "test_hard_auc": "",
                    "celeb_frame_auc": "",
                    "celeb_video_auc": "",
                    "df40_p1_auc": "",
                    "observacoes": note,
                }
            )

    # 6. Early MoE Frequency on SSD2
    moe_freq_dir = SSD2_MODELS / "moe_frequency" / "concat_frequency" / "scratch_robust" / "seed_42" / "results"
    if moe_freq_dir.exists():
        m_val = read_first_csv_row(moe_freq_dir / "metrics_val.csv")
        m_test = read_first_csv_row(moe_freq_dir / "metrics_test.csv")
        m_td = read_first_csv_row(moe_freq_dir / "metrics_test_d.csv")
        rows.append(
            {
                "categoria": "MoE Preliminar (ssd2)",
                "experimento": "moe_frequency_concat_frequency_scratch_robust",
                "seed": "42",
                "val_n": "",
                "val_auc": m_val.get("auc", ""),
                "val_acc": m_val.get("acc", ""),
                "val_f1": m_val.get("f1", ""),
                "test_clean_n": "181947",
                "test_clean_auc": m_test.get("auc", ""),
                "test_clean_acc": m_test.get("acc", ""),
                "test_clean_f1": m_test.get("f1", ""),
                "test_hard_auc": m_td.get("auc", ""),
                "celeb_frame_auc": "",
                "celeb_video_auc": "",
                "df40_p1_auc": "",
                "observacoes": "Protótipo inicial MoE Frequência do zero (anterior à campanha K=3..6)",
            }
        )

    fieldnames = [
        "categoria",
        "experimento",
        "seed",
        "val_n",
        "val_auc",
        "val_acc",
        "val_f1",
        "test_clean_n",
        "test_clean_auc",
        "test_clean_acc",
        "test_clean_f1",
        "test_hard_auc",
        "celeb_frame_auc",
        "celeb_video_auc",
        "df40_p1_auc",
        "observacoes",
    ]
    write_csv(TABLES_DIR / "benchmark_extensoes_experimentais.csv", fieldnames, rows)

    # Markdown summary of experimental extensions
    md_lines = [
        "# Benchmark — Extensões Experimentais (Graphs, Reconstruction, SBI, VLMs e MoE Preliminar)",
        "",
        "Resultados consolidados a partir de `/media/ssd2/lucas.ocunha/models-tcc/experimental/` e `/media/ssd2/lucas.ocunha/models-tcc/moe_frequency/`.",
        "",
        "| Categoria | Experimento | Seed | Val AUC | Test Limpo AUC | Test-Hard AUC | Celeb-DF Vídeo AUC | DF-40 P1 AUC | Observações |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['categoria']} | `{r['experimento']}` | {r['seed']} | {fmt_pct(fnum(r['val_auc']))} | "
            f"{fmt_pct(fnum(r['test_clean_auc']))} | {fmt_pct(fnum(r['test_hard_auc']))} | "
            f"{fmt_pct(fnum(r['celeb_video_auc']))} | {fmt_pct(fnum(r['df40_p1_auc']))} | {r['observacoes']} |"
        )

    # Aggregate 5-seed means for groups with multiple seeds
    md_lines.extend(["", "## Resumo Agregado (Média ± Desvio Padrão)", ""])
    md_lines.append("| Categoria | N Seeds | Val AUC | Celeb-DF Vídeo AUC | DF-40 P1 AUC |")
    md_lines.append("| :--- | :---: | :---: | :---: | :---: |")
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(r["categoria"], []).append(r)
    for cat, items in by_cat.items():
        if len(items) < 2:
            continue
        def agg(key: str) -> str:
            vals = [fnum(x[key]) for x in items if fnum(x[key]) is not None]
            if not vals:
                return "—"
            if len(vals) == 1:
                return f"{vals[0]*100:.2f}%"
            return f"{mean(vals)*100:.2f}% ± {stdev(vals)*100:.2f}%"
        md_lines.append(f"| {cat} | {len(items)} | {agg('val_auc')} | {agg('celeb_video_auc')} | {agg('df40_p1_auc')} |")

    (TABLES_DIR / "benchmark_extensoes_experimentais.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    mffi_rows = export_mffi_320_ssd2()
    fourier_rows = export_fourier_robust_per_seed()
    df40_rows = export_df40_trained()
    lat_diag_rows, lat_shard_rows = export_lateral_diagnostics()
    moe_rw_rows = export_moe_routing_weights()
    exp_rows = export_experimental_extensions()

    print(f"Exported MFFI ssd2 runs: {len(mffi_rows)}")
    print(f"Exported Fourier robust/local runs: {len(fourier_rows)}")
    print(f"Exported DF-40 trained runs: {len(df40_rows)}")
    print(f"Exported Lateral diagnostics: {len(lat_diag_rows)} | Test-Hard 182k shards: {len(lat_shard_rows)}")
    print(f"Exported MoE routing weights rows: {len(moe_rw_rows)}")
    print(f"Exported Experimental extension runs: {len(exp_rows)}")


if __name__ == "__main__":
    main()
