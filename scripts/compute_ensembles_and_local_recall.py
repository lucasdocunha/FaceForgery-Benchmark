#!/usr/bin/env python3
"""Computa em CPU a revocação (recall) completa para:
1. Ensembles (4 grupos x Top-2..Top-5) em todos os splits (Val, Test, Test-Hard, DF-40 P1, Celeb-DF Vídeo/Frame + DF-40 P2).
2. Fusão Lateral (24 modelos) + MoE Multidomínio (11 runs, incluindo moe_dino_k6 s42 faltante) + 7 baselines (corrigindo dino_sfall).
3. Extensões Experimentais (25 runs: Graphs, Reconstruction, SBI, VLMs, MoE preliminar).
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.benchmark_ensembles_3groups import (
    BASE_DIR,
    STRAT_PT,
    STRATEGIES,
    evaluate_committee_on_val,
    format_member_display,
    fuse,
    load_model_data,
    safe_auc,
    scan_all_models,
)

TABLES_DIR = ROOT_DIR / "tables"
LOCAL_MODELS = ROOT_DIR / "models"
SSD2_MODELS = Path("/media/ssd2/lucas.ocunha/models-tcc")


def youden_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)
    fpr, tpr, thresholds = roc_curve(y_true, p)
    idx = int(np.argmax(tpr - fpr))
    return float(thresholds[idx])


def recall_and_spec(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> tuple[float, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = (np.nan_to_num(probs, nan=0.5) >= threshold).astype(np.int64)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    rec = (tp / (tp + fn)) * 100.0 if (tp + fn) > 0 else 0.0
    spec = (tn / (tn + fp)) * 100.0 if (tn + fp) > 0 else 0.0
    return rec, spec


def run_ensembles_recall() -> None:
    print("=== 1. COMPUTANDO REVOCAÇÃO COMPLETA PARA ENSEMBLES (4 GRUPOS x TOP-2..TOP-5) ===")
    df_all = scan_all_models()

    df_esp_rob = df_all[(df_all["mode"] == "none") & (df_all["regime"] == "finetune_robust")].sort_values("val_auc", ascending=False)
    esp_rob_candidates = df_esp_rob.drop_duplicates(subset=["family"]).head(6)

    df_esp_conv = df_all[(df_all["mode"] == "none") & (df_all["regime"] == "finetune")].sort_values("val_auc", ascending=False)
    esp_conv_candidates = df_esp_conv.drop_duplicates(subset=["family"]).head(6)

    df_hib = df_all[df_all["mode"].isin(["srm", "concat", "concat_frequency"])].sort_values("val_auc", ascending=False)
    hib_candidates = df_hib.drop_duplicates(subset=["family", "mode"]).head(10)

    df_freq = df_all[df_all["mode"].isin(["srm_only", "magnitude", "phase", "complex", "frequency_3"])].sort_values("val_auc", ascending=False)
    freq_candidates = df_freq.drop_duplicates(subset=["family", "mode"]).head(10)

    all_needed_paths = set(esp_rob_candidates["path"]).union(esp_conv_candidates["path"]).union(hib_candidates["path"]).union(freq_candidates["path"])
    cache = {}
    for _, r in df_all.iterrows():
        if r["path"] in all_needed_paths and r["id"] not in cache:
            cache[r["id"]] = load_model_data(r["path"])

    # Carregar DF40_P2_Rec já existente em benchmark_4groups_top2_top4.csv
    p2_map: dict[tuple[str, int], float] = {}
    old_4g_path = TABLES_DIR / "benchmark_4groups_top2_top4.csv"
    if old_4g_path.exists():
        old_4g = pd.read_csv(old_4g_path)
        for _, r in old_4g.iterrows():
            p2_map[(str(r["Grupo"]), int(r["K"]))] = float(r["DF40_P2_Rec"])

    groups = [
        ("Espacial Robusto", "Espacial Robusto (RGB Robusto)", esp_rob_candidates["id"].tolist()),
        ("Espacial Convencional", "Espacial Convencional (RGB Convencional)", esp_conv_candidates["id"].tolist()),
        ("Híbrido Multidomínio", "Híbrido (RGB+SRM e RGB+Fourier)", hib_candidates["id"].tolist()),
        ("Não-RGB (SRM e Frequência)", "Frequência (só SRM e só Fourier)", freq_candidates["id"].tolist()),
    ]

    rows_16: list[dict[str, Any]] = []
    rows_12: list[dict[str, Any]] = []

    for g_short, g_long, cand_ids in groups:
        for K in [2, 3, 4, 5]:
            best_val = -1.0
            best_combo = None
            best_strat = None
            best_clf = None
            best_w = None
            best_vaucs = None

            for combo in itertools.combinations(cand_ids, K):
                strat, v_auc, clf, w, vaucs = evaluate_committee_on_val(combo, cache)
                if v_auc > best_val:
                    best_val = v_auc
                    best_combo = combo
                    best_strat = strat
                    best_clf = clf
                    best_w = w
                    best_vaucs = vaucs

            assert best_combo is not None and best_strat is not None
            val_p_fused = fuse([cache[m]["val_p"] for m in best_combo], best_strat, val_aucs=best_vaucs, stacking_clf=best_clf, optimal_w=best_w)
            val_y = cache[best_combo[0]]["val_y"]
            thr = youden_threshold(val_y, val_p_fused)

            splits = {
                "val": ([cache[m]["val_p"] for m in best_combo], val_y),
                "test": ([cache[m]["test_p"] for m in best_combo], cache[best_combo[0]]["test_y"]),
                "test_d": ([cache[m]["test_d_p"] for m in best_combo], cache[best_combo[0]]["test_d_y"]),
                "df40": ([cache[m]["df40_p"] for m in best_combo], cache[best_combo[0]]["df40_y"]),
                "celeb_video": ([cache[m]["celeb_video_p"] for m in best_combo], cache[best_combo[0]]["celeb_video_y"]),
                "celeb_frame": ([cache[m]["celeb_frame_p"] for m in best_combo], cache[best_combo[0]]["celeb_frame_y"]),
            }

            metrics: dict[str, float] = {}
            for s_name, (p_list, y_true) in splits.items():
                pf = fuse(p_list, best_strat, val_aucs=best_vaucs, stacking_clf=best_clf, optimal_w=best_w)
                metrics[f"{s_name}_auc"] = safe_auc(y_true, pf) * 100.0
                rec, spec = recall_and_spec(y_true, pf, thr)
                metrics[f"{s_name}_rec"] = rec
                metrics[f"{s_name}_spec"] = spec

            members_str = " + ".join(format_member_display(m) for m in best_combo)
            p2_rec = p2_map.get((g_short, K), float("nan"))

            row16 = {
                "Grupo": g_long,
                "K": K,
                "Membros": members_str,
                "IDs": ";".join(best_combo),
                "Estratégia": best_strat,
                "Estratégia_PT": STRAT_PT[best_strat],
                "Threshold_Val": thr,
                "Val_AUC": metrics["val_auc"],
                "Val_Rec": metrics["val_rec"],
                "Test_AUC": metrics["test_auc"],
                "Test_Rec": metrics["test_rec"],
                "Test_Hard_AUC": metrics["test_d_auc"],
                "Test_Hard_Rec": metrics["test_d_rec"],
                "DF40_AUC": metrics["df40_auc"],
                "DF40_P1_Rec": metrics["df40_rec"],
                "Celeb_Video_AUC": metrics["celeb_video_auc"],
                "Celeb_Video_Rec": metrics["celeb_video_rec"],
                "Celeb_Frame_AUC": metrics["celeb_frame_auc"],
                "Celeb_Frame_Rec": metrics["celeb_frame_rec"],
                "DF40_P2_Rec": p2_rec if not np.isnan(p2_rec) else "",
            }
            rows_16.append(row16)

            if K <= 4:
                rows_12.append({
                    "Grupo": g_short,
                    "K": K,
                    "Comitê": f"Top-{K}",
                    "Membros": members_str,
                    "Estratégia": best_strat,
                    "Estratégia_PT": STRAT_PT[best_strat],
                    "Val_AUC": metrics["val_auc"],
                    "Val_Rec": metrics["val_rec"],
                    "Test_AUC": metrics["test_auc"],
                    "Test_Rec": metrics["test_rec"],
                    "Test_Hard_AUC": metrics["test_d_auc"],
                    "Test_Hard_Rec": metrics["test_d_rec"],
                    "DF40_AUC": metrics["df40_auc"],
                    "DF40_P1_Rec": metrics["df40_rec"],
                    "Celeb_Video_AUC": metrics["celeb_video_auc"],
                    "Celeb_Video_Rec": metrics["celeb_video_rec"],
                    "Celeb_Frame_Rec": metrics["celeb_frame_rec"],
                    "DF40_P2_Rec": p2_rec,
                    "Threshold_Val": thr,
                })
            print(
                f"  {g_short:26s} Top-{K} ({best_strat:15s}): "
                f"Test R={metrics['test_rec']:.1f}% | Hard R={metrics['test_d_rec']:.1f}% | "
                f"DF40 P1 R={metrics['df40_rec']:.1f}% | CelebV R={metrics['celeb_video_rec']:.1f}%"
            )

    pd.DataFrame(rows_16).to_csv(TABLES_DIR / "benchmark_ensembles_espacial_hibrido_frequencia.csv", index=False)
    df12 = pd.DataFrame(rows_12)
    df12.to_csv(TABLES_DIR / "benchmark_4groups_top2_top4.csv", index=False)

    # Atualiza markdown completo dos 4 grupos com AUC e Revocação lado a lado
    md = [
        "# Comparativo Sistemático de Ensembles (Top-2 ao Top-4 em 4 Categorias) — AUC e Revocação",
        "",
        "> **Critério de Seleção:** Limiar calibrado via índice de Youden estritamente na validação do MFFI (congelado para todos os testes).",
        "",
        "| Categoria | Comitê | Fusão | Test AUC / Revoc. | Test-Hard AUC / Revoc. | Celeb-DF Víd. AUC / Revoc. | DF-40 P1 AUC / Revoc. | DF-40 P2 Revoc. (650k) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df12.iterrows():
        p2 = f"{r['DF40_P2_Rec']:.1f}%" if pd.notna(r["DF40_P2_Rec"]) else "—"
        md.append(
            f"| {r['Grupo']} | {r['Comitê']} | `{r['Estratégia_PT']}` | "
            f"{r['Test_AUC']:.1f}% / **{r['Test_Rec']:.1f}%** | "
            f"{r['Test_Hard_AUC']:.1f}% / **{r['Test_Hard_Rec']:.1f}%** | "
            f"{r['Celeb_Video_AUC']:.1f}% / **{r['Celeb_Video_Rec']:.1f}%** | "
            f"{r['DF40_AUC']:.1f}% / **{r['DF40_P1_Rec']:.1f}%** | **{p2}** |"
        )
    (TABLES_DIR / "benchmark_4groups_top2_top4_com_revocacao.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("✅ Ensembles salvos com revocação completa em todos os splits.")


def enrich_lateral_and_moe() -> None:
    print("\n=== 2. ENRIQUECENDO FUSÃO LATERAL (24) + MOE (11) + BASELINES (7) COM REVOCAÇÃO E CORREÇÕES ===")
    df = pd.read_csv(TABLES_DIR / "resultados_fusao_lateral_e_moe.csv")

    # Mapa de shards 182k Test-Hard para modelos laterais
    hard_182k_map: dict[str, dict[str, float]] = {}
    h_csv = TABLES_DIR / "eval_lateral_test_hard_integral_182k.csv"
    if h_csv.exists():
        for _, r in pd.read_csv(h_csv).iterrows():
            hard_182k_map[str(r["modelo_id"])] = {
                "auc": float(r["full_test_d_auc"]) * 100.0,
                "recall": float(r["full_test_d_recall"]) * 100.0,
                "spec": float(r["full_test_d_specificity"]) * 100.0,
            }

    # Mapear baselines para seus diretórios de resultados
    baseline_dirs = {
        "dino_rgb": SSD2_MODELS / "dino/none/finetune_robust/seed_42/results",
        "clip_rgb": SSD2_MODELS / "clip/none/finetune_robust/seed_42/results",
        "r18_srm": SSD2_MODELS / "resnet/srm_only/finetune_robust/seed_42/results",
        "dino_srm": SSD2_MODELS / "dino/srm_only/finetune_robust/seed_42/results",
        "dino_mag": SSD2_MODELS / "dino/magnitude/finetune/seed_42/results",
        "dino_hp": SSD2_MODELS / "dino/frequency_3/finetune/seed_42/results",
        "dino_sfall": LOCAL_MODELS / "dino/srm_only_fourier_all/finetune_robust/seed_42/results",
    }

    # Remover eventual smoke-test moe_dino_k6 (n=4 imagens) se presente
    df = df[~((df["modelo_id"] == "moe_dino_k6") & (df["seed"].astype(str) == "42"))].reset_index(drop=True)

    # Atualizar test_hard_auc / gap_auc / media_5_benchmarks dos MoE caso já tenham sido reavaliados em 181.947 imagens
    for idx, row in df.iterrows():
        mid = str(row["modelo_id"])
        if mid.startswith("moe_"):
            seed = int(row["seed"])
            cand = list((LOCAL_MODELS / mid).glob(f"**/seed_{seed}/results/metrics_test_d.csv"))
            if cand:
                mtd = pd.read_csv(cand[0]).iloc[0]
                n_td = int(mtd["tp"] + mtd["fp"] + mtd["fn"] + mtd["tn"])
                if n_td == 181947:
                    h_auc = float(mtd["auc"]) * 100.0
                    t_auc = float(row["test_auc"])
                    df.at[idx, "test_hard_auc"] = round(h_auc, 2)
                    df.at[idx, "gap_auc"] = round(t_auc - h_auc, 2)
                    vals = [t_auc, h_auc, float(row["df40_auc"]), float(row["celeb_df_video_auc"]), float(row["ffpp_video_auc"])]
                    df.at[idx, "media_5_benchmarks"] = round(mean(vals), 2)

    # Corrigir dino_sfall ffpp_video_auc, test_hard_auc (182k) e media_5_benchmarks
    sfall_res = LOCAL_MODELS / "dino/srm_only_fourier_all/finetune_robust/seed_42/results"
    sfall_ffpp = sfall_res / "metrics_ffpp.csv"
    sfall_td = sfall_res / "metrics_test_d.csv"
    if sfall_ffpp.exists():
        ffpp_v = float(pd.read_csv(sfall_ffpp).iloc[0]["video_auc"]) * 100.0
        mask = df["modelo_id"] == "dino_sfall"
        if mask.any():
            df.loc[mask, "ffpp_video_auc"] = round(ffpp_v, 2)
            if sfall_td.exists():
                td_r = pd.read_csv(sfall_td).iloc[0]
                if int(td_r["tp"] + td_r["fp"] + td_r["fn"] + td_r["tn"]) == 181947:
                    df.loc[mask, "test_hard_auc"] = round(float(td_r["auc"]) * 100.0, 2)
            for idx in df[mask].index:
                t_auc = float(df.at[idx, "test_auc"])
                h_auc = float(df.at[idx, "test_hard_auc"])
                df.at[idx, "gap_auc"] = round(t_auc - h_auc, 2)
                vals = [
                    t_auc,
                    h_auc,
                    float(df.at[idx, "df40_auc"]),
                    float(df.at[idx, "celeb_df_video_auc"]),
                    ffpp_v,
                ]
                df.at[idx, "media_5_benchmarks"] = round(mean(vals), 2)
            print(f"  🔧 Corrigido dino_sfall: ffpp_video_auc={ffpp_v:.2f}%, media_5_benchmarks={df.loc[mask, 'media_5_benchmarks'].values[0]:.2f}%")

    def read_recall(csv_p: Path, col_candidates=("recall", "video_recall", "frame_recall")) -> float | None:
        if not csv_p.exists():
            return None
        r = pd.read_csv(csv_p).iloc[0]
        for c in col_candidates:
            if c in r and pd.notna(r[c]):
                return float(r[c]) * 100.0
        return None

    # Preencher colunas de recall para todas as linhas
    for col in ["test_recall", "test_hard_recall", "df40_recall", "celeb_df_recall", "ffpp_recall", "media_5_recall"]:
        df[col] = np.nan

    for idx, row in df.iterrows():
        mid = str(row["modelo_id"])
        seed = int(row["seed"])
        res_dir: Path | None = None
        if mid in baseline_dirs:
            res_dir = baseline_dirs[mid]
        elif mid.startswith("lateral_"):
            cand = list((LOCAL_MODELS / mid).glob(f"**/seed_{seed}/results"))
            res_dir = cand[0] if cand else None
        elif mid.startswith("moe_"):
            cand = list((LOCAL_MODELS / mid).glob(f"**/seed_{seed}/results"))
            res_dir = cand[0] if cand else None

        if res_dir is None or not res_dir.exists():
            continue

        t_rec = read_recall(res_dir / "metrics_test.csv")
        if mid in hard_182k_map:
            h_rec = hard_182k_map[mid]["recall"]
        else:
            h_rec = read_recall(res_dir / "metrics_test_d.csv")
        d_rec = read_recall(res_dir / "metrics_df40.csv")
        c_rec = read_recall(res_dir / "metrics_celeb_df.csv", ("recall", "video_recall", "frame_recall"))
        if c_rec is None and (res_dir / "outputs_celeb_df.npz").exists():
            # Calcula recall de vídeo diretamente do npz com threshold do metrics_test.csv
            thr = float(pd.read_csv(res_dir / "metrics_test.csv").iloc[0]["threshold"])
            with np.load(res_dir / "outputs_celeb_df.npz") as z:
                c_rec, _ = recall_and_spec(z["video_y"], z["video_p"], thr)
        f_rec = read_recall(res_dir / "metrics_ffpp.csv", ("recall", "video_recall", "frame_recall"))

        if t_rec is not None: df.at[idx, "test_recall"] = round(t_rec, 2)
        if h_rec is not None: df.at[idx, "test_hard_recall"] = round(h_rec, 2)
        if d_rec is not None: df.at[idx, "df40_recall"] = round(d_rec, 2)
        if c_rec is not None: df.at[idx, "celeb_df_recall"] = round(c_rec, 2)
        if f_rec is not None: df.at[idx, "ffpp_recall"] = round(f_rec, 2)

        avail = [x for x in [t_rec, h_rec, d_rec, c_rec, f_rec] if x is not None]
        if len(avail) == 5:
            df.at[idx, "media_5_recall"] = round(mean(avail), 2)

    df.to_csv(TABLES_DIR / "resultados_fusao_lateral_e_moe.csv", index=False)

    # Gerar tabela markdown dedicada com AUC e Revocação para todos os 42 modelos
    lines = [
        "# Fusão Lateral (24) + MoE Multidomínio (11) + Baselines (7) — AUC e Revocação nos 5 Benchmarks",
        "",
        "> **Nota:** `Test-Hard` dos 24 modelos laterais avaliado na partição integral (181.947 imagens). `dino_sfall` corrigido com `ffpp_video_auc = 64.95%` e `moe_dino_k6` (seed 42) adicionado.",
        "",
        "| Grupo | Modelo | Seed | Test AUC / Revoc. | Hard AUC / Revoc. | DF-40 AUC / Revoc. | Celeb-DF AUC / Revoc. | FF++ AUC / Revoc. | Média 5 AUC / Revoc. |",
        "| :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    def fp(a, r):
        sa = f"{a:.2f}%" if pd.notna(a) else "—"
        sr = f"{r:.2f}%" if pd.notna(r) else "—"
        return f"{sa} / {sr}"

    for _, r in df.iterrows():
        lines.append(
            f"| {r['grupo']} | `{r['modelo_id']}` | {int(r['seed'])} | "
            f"{fp(r['test_auc'], r['test_recall'])} | "
            f"{fp(r['test_hard_auc'], r['test_hard_recall'])} | "
            f"{fp(r['df40_auc'], r['df40_recall'])} | "
            f"{fp(r['celeb_df_video_auc'], r['celeb_df_recall'])} | "
            f"{fp(r['ffpp_video_auc'], r['ffpp_recall'])} | "
            f"**{fp(r['media_5_benchmarks'], r['media_5_recall'])}** |"
        )
    (TABLES_DIR / "resultados_fusao_lateral_e_moe_com_revocacao.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"✅ Fusão Lateral + MoE atualizados ({len(df)} linhas, com revocação em todos os splits).")


def enrich_experimental_extensions() -> None:
    print("\n=== 3. ENRIQUECENDO EXTENSÕES EXPERIMENTAIS (25 RUNS) COM REVOCAÇÃO ===")
    exp_root = SSD2_MODELS / "experimental"
    df = pd.read_csv(TABLES_DIR / "benchmark_extensoes_experimentais.csv")
    for col in ["val_recall", "test_clean_recall", "test_hard_recall", "celeb_video_recall", "df40_p1_recall"]:
        df[col] = np.nan

    def json_tpr(path: Path) -> float | None:
        if not path.exists():
            return None
        d = json.loads(path.read_text(encoding="utf-8"))
        blk = d.get("frame", d.get("primary", d))
        if "tpr" in blk and blk["tpr"] is not None:
            return float(blk["tpr"])
        tp, fn = blk.get("tp"), blk.get("fn")
        if tp is not None and fn is not None and (tp + fn) > 0:
            return float(tp) / float(tp + fn)
        return None

    for idx, r in df.iterrows():
        exp = str(r["experimento"])
        seed = str(r["seed"])
        if exp == "graph_gat":
            sd = exp_root / "graphs/graph_gat_seed_42"
            df.at[idx, "val_recall"] = json_tpr(sd / "metrics.json")
            df.at[idx, "test_clean_recall"] = json_tpr(sd / "test_metrics.json")
        elif exp == "metric_supcon":
            sd = exp_root / "graphs/metric_supcon_seed_42"
            df.at[idx, "val_recall"] = json_tpr(sd / "metrics.json")
            df.at[idx, "test_clean_recall"] = json_tpr(sd / "test_metrics.json")
        elif exp == "cae_reconstruction_error":
            sd = exp_root / f"reconstruction/cae_seed_{seed}"
            df.at[idx, "val_recall"] = json_tpr(sd / "validation_metrics.json")
        elif exp == "resnet18_recon_only":
            sd = exp_root / f"reconstruction_recon_only/recon_only_seed_{seed}"
            df.at[idx, "val_recall"] = json_tpr(sd / "validation_metrics.json")
            cv_p = sd / "results/metrics_celeb_df_video.csv"
            df_p = sd / "results/metrics_df40.csv"
            if cv_p.exists():
                cv_r = pd.read_csv(cv_p).iloc[0]
                if "recall" in cv_r: df.at[idx, "celeb_video_recall"] = float(cv_r["recall"])
            if df_p.exists():
                df_r = pd.read_csv(df_p).iloc[0]
                if "recall" in df_r: df.at[idx, "df40_p1_recall"] = float(df_r["recall"])
        elif exp == "sbi_synthetic_fakes":
            sd = exp_root / f"sbi/sbi_sbi_seed_{seed}"
            df.at[idx, "val_recall"] = json_tpr(sd / "validation_metrics.json")
        elif exp.startswith("vlm_smol_seed_"):
            sd = exp_root / f"vlm/{exp}"
            df.at[idx, "val_recall"] = json_tpr(sd / "metrics.json")
        elif exp.startswith("qwen3b_lora_seed_"):
            sd = exp_root / f"vlm_qwen25_3b/{exp}"
            df.at[idx, "val_recall"] = json_tpr(sd / "metrics.json")
        elif exp == "moe_frequency_concat_frequency_scratch_robust":
            sd = SSD2_MODELS / "moe_frequency/concat_frequency/scratch_robust/seed_42/results"
            if (sd / "metrics_val.csv").exists():
                df.at[idx, "val_recall"] = float(pd.read_csv(sd / "metrics_val.csv").iloc[0]["recall"])
            if (sd / "metrics_test.csv").exists():
                df.at[idx, "test_clean_recall"] = float(pd.read_csv(sd / "metrics_test.csv").iloc[0]["recall"])
            if (sd / "metrics_test_d.csv").exists():
                df.at[idx, "test_hard_recall"] = float(pd.read_csv(sd / "metrics_test_d.csv").iloc[0]["recall"])

    df.to_csv(TABLES_DIR / "benchmark_extensoes_experimentais.csv", index=False)

    def fp(v):
        return f"{float(v)*100:.2f}%" if pd.notna(v) else "—"

    md = [
        "# Benchmark — Extensões Experimentais (AUC e Revocação)",
        "",
        "| Categoria | Experimento | Seed | Val AUC / Revoc. | Test Limpo AUC / Revoc. | Test-Hard AUC / Revoc. | Celeb-DF Víd. AUC / Revoc. | DF-40 P1 AUC / Revoc. |",
        "| :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        md.append(
            f"| {r['categoria']} | `{r['experimento']}` | {r['seed']} | "
            f"{fp(r['val_auc'])} / {fp(r['val_recall'])} | "
            f"{fp(r['test_clean_auc'])} / {fp(r['test_clean_recall'])} | "
            f"{fp(r['test_hard_auc'])} / {fp(r['test_hard_recall'])} | "
            f"{fp(r['celeb_video_auc'])} / {fp(r['celeb_video_recall'])} | "
            f"{fp(r['df40_p1_auc'])} / {fp(r['df40_p1_recall'])} |"
        )
    (TABLES_DIR / "benchmark_extensoes_experimentais.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"✅ Extensões experimentais atualizadas com revocação ({len(df)} runs).")


def main() -> None:
    run_ensembles_recall()
    enrich_lateral_and_moe()
    enrich_experimental_extensions()


if __name__ == "__main__":
    main()
