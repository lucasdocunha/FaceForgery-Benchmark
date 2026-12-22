#!/usr/bin/env python3
"""Avaliação unificada DF-40 P2 (650.549 fakes, 24 geradores) em passagem única GPU por seed:
- Item 1: Ensembles de Fusão Lateral + controles individuais (limiares exatos sem arredondar:
          limiar exato do metrics_val.csv para CLIP/DINO RGB† individuais, igual ao CSV de 316
          modelos; Youden exato na validação do MFFI para laterais individuais e scores combinados).
- Item 6: Todos os 28 modelos laterais × 5 seeds -> tables/df40_all_fakes_models/df40_all_fakes_<nome>_seed_<s>.csv
- Item 8: As 10 runs SRM-only faltantes (seeds 7 e 2025) -> tables/df40_all_fakes_models/df40_all_fakes_<fam>_srm_only_seed_<s>.csv

Suporta execução paralela nas 2 GPUs dividindo --seeds (ex.: GPU 0 = 42 123 2024; GPU 1 = 7 2025)
seguida de --merge-only para consolidar as tabelas finais do Item 1 e validar as checagens de aceite.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", "/media/ssd2/lucas.ocunha/datasets/phase1")
os.environ.setdefault("TCC_MODELS_ROOT", str(ROOT_DIR / "models"))
os.environ.setdefault("HF_HOME", "/media/ssd2/lucas.ocunha/.cache/huggingface")

from scripts.eval_lateral_ensembles_5seeds import (  # noqa: E402
    ENSEMBLES,
    LATERAL_MODELS as ENSEMBLE_LATERAL_MODELS,
    SEEDS,
    fuse,
    load_base_model,
)
from scripts.eval_lateral_ensembles_df40_p2 import TECHNIQUES  # noqa: E402
from scripts.train_lateral_fusion import RawRGBDataset, load_trainable_checkpoint  # noqa: E402
from src.data.paths import data_root, models_root, phase1_split_root  # noqa: E402
from src.forensics.srm import extract_srm_residuals  # noqa: E402
from src.models.lateral_fusion import build_lateral_fusion_model  # noqa: E402
from src.models.multibranch_lateral import build_multibranch_lateral  # noqa: E402
from src.models.registry import get_model_spec  # noqa: E402
from src.pipelines.config import load_config  # noqa: E402

SSD2_MODELS = Path("/media/ssd2/lucas.ocunha/models-tcc")
OUT_P2_DIR = ROOT_DIR / "tables" / "df40_all_fakes_models"
TMP_DIR = ROOT_DIR / "tables" / "_tmp_p2_shards"

# Item 8: exatamente as 10 runs SRM-only faltantes (arquivos sem seed eram cópias da seed 42)
SRM_MISSING_BY_SEED: Dict[int, List[str]] = {
    7: ["clip", "vit", "dino", "xception"],
    2025: ["clip", "vit", "mobilenet", "dino", "resnet", "xception"],
}

ENSEMBLE_TAG_TO_EXP = {tag: ename for tag, ename in ENSEMBLE_LATERAL_MODELS}
EXP_TO_ENSEMBLE_TAG = {ename: tag for tag, ename in ENSEMBLE_LATERAL_MODELS}


def fast_exact_youden(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    """Limiar de Youden exato (sem grade, sem arredondamento) em O(N log N)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    p = np.clip(p, 0.0, 1.0)
    order = np.argsort(-p, kind="mergesort")
    p_s = p[order]
    y_s = y[order]
    distinct = np.where(np.diff(p_s))[0]
    thr_idxs = np.r_[distinct, len(p_s) - 1]
    tps = np.cumsum(y_s)[thr_idxs]
    fps = 1 + thr_idxs - tps
    pos = float(y.sum())
    neg = float(len(y) - pos)
    tpr = tps / max(pos, 1.0)
    tnr = (neg - fps) / max(neg, 1.0)
    j = tpr + tnr - 1.0
    bi = int(np.argmax(j))
    return float(p_s[thr_idxs[bi]]), float(j[bi])


def load_lateral_safe(exp_name: str, seed: int, device: torch.device) -> Tuple[torch.nn.Module, str, str]:
    """Carrega qualquer um dos 28 modelos laterais (incluindo checkpoints legados com family/base_mode=None)."""
    ckpt = models_root() / exp_name / "finetune_robust" / f"seed_{seed}" / "weights" / "best.pth"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    fmode = str(payload["fusion_mode"])
    fam = str(payload.get("family") or "dino")
    bmode = str(payload.get("base_mode") or "rgb")
    bckpt = Path(payload["base_checkpoint"])
    fhead = bool(payload.get("freeze_head", False))
    if fmode == "multibranch_zero_conv":
        m = build_multibranch_lateral(
            family=fam,
            branch_modes=[str(b) for b in payload["branches"]],
            checkpoint_path=bckpt,
            freeze_head=fhead,
            branch_dropout=0.15,
        )  # type: ignore[arg-type]
    else:
        m = build_lateral_fusion_model(
            family=fam,
            base_mode=bmode,
            aux_mode=str(payload["aux_mode"]),
            fusion_mode=fmode,
            checkpoint_path=bckpt,
            freeze_head=fhead,
            aux_dropout=0.1,
        )  # type: ignore[arg-type]
    m = m.to(device)
    load_trainable_checkpoint(m, ckpt, device)
    m.eval()
    return m, fam, fmode


def read_base_val_threshold(family: str, mode: str, seed: int) -> float:
    for base in (models_root(), SSD2_MODELS):
        p = base / family / mode / "finetune_robust" / f"seed_{seed}" / "results" / "metrics_val.csv"
        if p.exists():
            return float(pd.read_csv(p).iloc[0]["threshold"])
    raise FileNotFoundError(f"metrics_val.csv não encontrado para {family}/{mode}/finetune_robust/seed_{seed}")


class RawPathDataset(Dataset):
    def __init__(self, paths: List[str], image_size: int = 224):
        self.paths = paths
        self.image_size = image_size
        self.tf = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        try:
            with Image.open(self.paths[idx]) as img:
                return self.tf(img.convert("RGB"))
        except Exception:
            return torch.zeros(3, self.image_size, self.image_size, dtype=torch.float32)


def run_seed(seed: int, device: torch.device, batch_size: int, num_workers: int) -> None:
    t_seed = time.time()
    all_laterals = sorted(p.name for p in models_root().glob("lateral_*") if p.is_dir())
    assert len(all_laterals) == 28, f"Esperado 28 diretórios lateral_*, achou {len(all_laterals)}"

    print("=" * 90, flush=True)
    print(f"🚀 SEED {seed} | 28 laterais + 3 bases + ensembles (+ SRM-only se seed 7/2025)", flush=True)
    print("=" * 90, flush=True)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    # 1. Carregar modelos da semente
    base_rgb = {
        "base_clip_rgb": load_base_model("clip", "none", seed, device),
        "base_dino_rgb": load_base_model("dino", "none", seed, device),
    }
    base_srm = {
        "base_dino_srm": load_base_model("dino", "srm_only", seed, device),
    }
    lat_models: Dict[str, torch.nn.Module] = {}
    lat_meta: Dict[str, Tuple[str, str]] = {}
    for ename in all_laterals:
        m, fam, fmode = load_lateral_safe(ename, seed, device)
        lat_models[ename] = m
        lat_meta[ename] = (fam, fmode)

    # Modelos SRM-only faltantes (todos 224x224, incluindo Xception conforme configs/xception.yaml)
    srm224_models: Dict[str, torch.nn.Module] = {}
    srm224_thrs: Dict[str, float] = {}
    for fam in SRM_MISSING_BY_SEED.get(seed, []):
        if fam == "dino":
            # Já carregado em base_srm["base_dino_srm"]!
            srm224_thrs[fam] = read_base_val_threshold("dino", "srm_only", seed)
        else:
            srm224_models[fam] = load_base_model(fam, "srm_only", seed, device)
            srm224_thrs[fam] = read_base_val_threshold(fam, "srm_only", seed)

    if device.type == "cuda":
        print(f"  VRAM alocada ({len(lat_models)+3+len(srm224_models)} modelos): {torch.cuda.memory_allocated(device)/1024**3:.2f} GB", flush=True)

    # 2. Validação MFFI (1 passagem única) -> Youden exato p/ todos os 28 laterais + ensembles
    val_ds = RawRGBDataset(data_root() / "raw" / "val.csv", phase1_split_root("val"), is_train=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    n_val = len(val_ds)

    val_y = np.empty(n_val, dtype=np.int64)
    val_p: Dict[str, np.ndarray] = {
        **{k: np.empty(n_val, dtype=np.float32) for k in base_rgb},
        **{k: np.empty(n_val, dtype=np.float32) for k in base_srm},
        **{k: np.empty(n_val, dtype=np.float32) for k in lat_models},
    }

    t_val = time.time()
    off = 0
    with torch.inference_mode():
        for x, y, _ in val_loader:
            bsz = x.shape[0]
            val_y[off : off + bsz] = y.numpy()
            x = x.to(device, non_blocking=True)
            x_norm = (x - mean) / std
            x_srm = extract_srm_residuals(x_norm)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                for k, m in base_rgb.items():
                    val_p[k][off : off + bsz] = torch.softmax(m(x_norm).float(), dim=-1)[:, 1].cpu().numpy()
                for k, m in base_srm.items():
                    val_p[k][off : off + bsz] = torch.softmax(m(x_srm).float(), dim=-1)[:, 1].cpu().numpy()
                for k, m in lat_models.items():
                    val_p[k][off : off + bsz] = torch.softmax(m(x).float(), dim=-1)[:, 1].cpu().numpy()
            off += bsz
    val_y = val_y[:off]
    val_p = {k: v[:off] for k, v in val_p.items()}
    print(f"  ✓ MFFI val ({off:,} imgs) em {(time.time() - t_val)/60:.1f} min", flush=True)

    # Limiares exatos (sem arredondamento) para cada um dos 28 laterais + grava metrics_val.csv
    lat_thrs: Dict[str, float] = {}
    lat_thr_rows: List[dict] = []
    for ename in all_laterals:
        p = val_p[ename]
        th, youden_j = fast_exact_youden(val_y, p)
        lat_thrs[ename] = th
        yp = (p >= th).astype(int)
        auc = float(roc_auc_score(val_y, p))
        acc = float(accuracy_score(val_y, yp))
        rec = float(recall_score(val_y, yp, zero_division=0))
        spec = float(((val_y == 0) & (yp == 0)).sum() / max((val_y == 0).sum(), 1))
        f1 = float(f1_score(val_y, yp, zero_division=0))
        res_dir = models_root() / ename / "finetune_robust" / f"seed_{seed}" / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        row_v = {
            "model": ename,
            "family": lat_meta[ename][0],
            "fusion_mode": lat_meta[ename][1],
            "regime": "finetune_robust",
            "seed": seed,
            "split": "val",
            "threshold": th,
            "youden_j": youden_j,
            "auc": auc,
            "acc": acc,
            "recall": rec,
            "specificity": spec,
            "f1": f1,
        }
        pd.DataFrame([row_v]).to_csv(res_dir / "metrics_val.csv", index=False)
        lat_thr_rows.append(row_v)

    # Mapa de probabilidades de val com os nomes de tag usados em ENSEMBLES
    ens_val_p: Dict[str, np.ndarray] = {
        "base_clip_rgb": val_p["base_clip_rgb"],
        "base_dino_rgb": val_p["base_dino_rgb"],
        "base_dino_srm": val_p["base_dino_srm"],
    }
    for tag, ename in ENSEMBLE_LATERAL_MODELS:
        ens_val_p[tag] = val_p[ename]

    # Limiares exatos para Item 1 (individuais base = limiar exato do CSV 316/metrics_val.csv;
    # laterais individuais e ensembles = Youden exato na validação MFFI, sem arredondar)
    base_clip_thr = read_base_val_threshold("clip", "none", seed)
    base_dino_thr = read_base_val_threshold("dino", "none", seed)

    ens_rules: List[Tuple[str, str, str, str, List[str], str, float]] = []
    for ens_id, cat, desc, cost, members in ENSEMBLES:
        rules = ["arith"] if len(members) == 1 else ["arith", "geom", "logit"]
        for rule in rules:
            if ens_id == "ind_base_clip":
                th = base_clip_thr
            elif ens_id == "ind_base_dino":
                th = base_dino_thr
            elif len(members) == 1 and members[0] in ENSEMBLE_TAG_TO_EXP:
                th = lat_thrs[ENSEMBLE_TAG_TO_EXP[members[0]]]
            else:
                p_comb = fuse(ens_val_p, members, rule)
                th, _ = fast_exact_youden(val_y, p_comb)
            ens_rules.append((ens_id, cat, desc, cost, members, rule, th))

    print(
        f"  Limiares exatos s{seed}: CLIP_RGB={base_clip_thr:.10f} | DINO_RGB={base_dino_thr:.10f} | "
        f"CLIP_ZCMag={lat_thrs['lateral_clip_zero_conv_fft_mag']:.10f} | DINO_MB4={lat_thrs['lateral_dino_mb4_mag_hp_phase_srm']:.10f}",
        flush=True,
    )

    del val_y, val_p, ens_val_p
    gc.collect()

    # 3. DF-40 P2 (650.549 imgs, 24 geradores) em 1 passagem única 224x224
    cache_path = Path("/media/ssd2/lucas.ocunha/datasets/df40_extracted/paths_cache.json")
    paths_cache = json.loads(cache_path.read_text())

    ens_hits: Dict[Tuple[str, str], Dict[str, int]] = {(e[0], e[5]): {} for e in ens_rules}
    counts_tot: Dict[str, int] = {}

    lat_rows: Dict[str, List[dict]] = {ename: [] for ename in all_laterals}
    srm_rows: Dict[str, List[dict]] = {fam: [] for fam in srm224_thrs}

    t_p2 = time.time()
    for tech, paradigm in TECHNIQUES:
        imgs = paths_cache.get(tech, [])
        if not imgs:
            continue
        n_imgs = len(imgs)
        counts_tot[tech] = n_imgs
        ds = RawPathDataset(imgs, image_size=224)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

        t0 = time.time()
        e_hit = {(e[0], e[5]): 0 for e in ens_rules}
        l_hit = {ename: 0 for ename in all_laterals}
        l_hit05 = {ename: 0 for ename in all_laterals}
        l_sum = {ename: 0.0 for ename in all_laterals}

        s_hit = {fam: 0 for fam in srm224_thrs}
        s_hit05 = {fam: 0 for fam in srm224_thrs}
        s_sum = {fam: 0.0 for fam in srm224_thrs}

        with torch.inference_mode():
            for x in loader:
                x = x.to(device, non_blocking=True)
                x_norm = (x - mean) / std
                x_srm = extract_srm_residuals(x_norm)

                batch_ens_p: Dict[str, np.ndarray] = {}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    for k, m in base_rgb.items():
                        batch_ens_p[k] = torch.softmax(m(x_norm).float(), dim=-1)[:, 1].cpu().numpy()
                    for k, m in base_srm.items():
                        batch_ens_p[k] = torch.softmax(m(x_srm).float(), dim=-1)[:, 1].cpu().numpy()

                    for ename, m in lat_models.items():
                        p = torch.softmax(m(x).float(), dim=-1)[:, 1].cpu().numpy()
                        l_hit[ename] += int((p >= lat_thrs[ename]).sum())
                        l_hit05[ename] += int((p >= 0.50).sum())
                        l_sum[ename] += float(p.sum())
                        tag = EXP_TO_ENSEMBLE_TAG.get(ename)
                        if tag is not None:
                            batch_ens_p[tag] = p

                    for fam, m in srm224_models.items():
                        p = torch.softmax(m(x_srm).float(), dim=-1)[:, 1].cpu().numpy()
                        s_hit[fam] += int((p >= srm224_thrs[fam]).sum())
                        s_hit05[fam] += int((p >= 0.50).sum())
                        s_sum[fam] += float(p.sum())

                if "dino" in srm224_thrs:
                    p_ds = batch_ens_p["base_dino_srm"]
                    s_hit["dino"] += int((p_ds >= srm224_thrs["dino"]).sum())
                    s_hit05["dino"] += int((p_ds >= 0.50).sum())
                    s_sum["dino"] += float(p_ds.sum())

                for ens_id, _, _, _, members, rule, th in ens_rules:
                    p_ens = fuse(batch_ens_p, members, rule)
                    e_hit[(ens_id, rule)] += int((p_ens >= th).sum())

        dt = round(time.time() - t0, 1)
        for k_er, h in e_hit.items():
            ens_hits[k_er][tech] = h

        for ename in all_laterals:
            fam, fmode = lat_meta[ename]
            lat_rows[ename].append({
                "model_name": f"{ename}_seed_{seed}",
                "family": fam,
                "mode": fmode,
                "paradigma": paradigm,
                "tecnica": tech,
                "n_amostras_total": n_imgs,
                "acertos_threshold_val": l_hit[ename],
                "taxa_acerto_pct": round(100.0 * l_hit[ename] / n_imgs, 2),
                "taxa_acerto_05_pct": round(100.0 * l_hit05[ename] / n_imgs, 2),
                "prob_fake_media": round(l_sum[ename] / n_imgs, 4),
                "tempo_s": dt,
            })

        for fam in srm224_thrs:
            srm_rows[fam].append({
                "model_name": f"{fam}_srm_only_seed_{seed}",
                "family": fam,
                "mode": "srm_only",
                "paradigma": paradigm,
                "tecnica": tech,
                "n_amostras_total": n_imgs,
                "acertos_threshold_val": s_hit[fam],
                "taxa_acerto_pct": round(100.0 * s_hit[fam] / n_imgs, 2),
                "taxa_acerto_05_pct": round(100.0 * s_hit05[fam] / n_imgs, 2),
                "prob_fake_media": round(s_sum[fam] / n_imgs, 4),
                "tempo_s": dt,
            })

        print(f"    ✓ [s{seed}] {tech:18s} ({n_imgs:6,d} imgs) em {dt:5.1f}s", flush=True)

    # Salvar CSVs por técnica dos 28 laterais e SRM-only 224
    OUT_P2_DIR.mkdir(parents=True, exist_ok=True)
    for ename, rows_l in lat_rows.items():
        pd.DataFrame(rows_l).to_csv(OUT_P2_DIR / f"df40_all_fakes_{ename}_seed_{seed}.csv", index=False)
    for fam, rows_s in srm_rows.items():
        pd.DataFrame(rows_s).to_csv(OUT_P2_DIR / f"df40_all_fakes_{fam}_srm_only_seed_{seed}.csv", index=False)

    # Salvar shard de ensembles + thresholds laterais desta seed
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    total_650k = sum(counts_tot.values())
    ens_out_rows: List[dict] = []
    for ens_id, cat, desc, cost, members, rule, th in ens_rules:
        hmap = ens_hits[(ens_id, rule)]
        micro = 100.0 * sum(hmap.values()) / max(total_650k, 1)
        macro = float(np.mean([100.0 * hmap[t] / counts_tot[t] for t, _ in TECHNIQUES if t in counts_tot]))
        par_map: Dict[str, List[float]] = {}
        for t, par in TECHNIQUES:
            if t in counts_tot:
                par_map.setdefault(par, []).append(100.0 * hmap[t] / counts_tot[t])
        ens_out_rows.append({
            "ensemble_id": ens_id,
            "categoria": cat,
            "descricao": desc,
            "custo": cost,
            "regra": rule,
            "seed": seed,
            "val_threshold": th,  # valor exato sem arredondamento!
            "df40_p2_micro_650k": round(micro, 2),
            "df40_p2_macro_24tec": round(macro, 2),
            "difusao_macro": round(float(np.mean(par_map.get("Difusão", [0.0]))), 2),
            "gan_macro": round(float(np.mean(par_map.get("Síntese GAN", [0.0]))), 2),
            "troca_facial_macro": round(float(np.mean(par_map.get("Troca Facial", [0.0]))), 2),
            "edicao_t2i_macro": round(float(np.mean(par_map.get("Edição / T2I", [0.0]))), 2),
            "avatares_macro": round(float(np.mean(par_map.get("Avatares & Reencenação", [0.0]))), 2),
        })
    pd.DataFrame(ens_out_rows).to_csv(TMP_DIR / f"ensembles_p2_seed_{seed}.csv", index=False)
    pd.DataFrame(lat_thr_rows).to_csv(TMP_DIR / f"lateral_val_thrs_seed_{seed}.csv", index=False)

    # Libera modelos antes da próxima seed
    del base_rgb, base_srm, lat_models, srm224_models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"✅ Seed {seed} completa em {(time.time() - t_seed)/60:.1f} min!", flush=True)


def merge_shards() -> None:
    print("=" * 90, flush=True)
    print("🔗 Consolidando shards das 5 seeds (Item 1 + lateral_val_youden_thresholds.csv)", flush=True)
    print("=" * 90, flush=True)
    ens_dfs = [pd.read_csv(TMP_DIR / f"ensembles_p2_seed_{s}.csv") for s in SEEDS]
    df_seed = pd.concat(ens_dfs, ignore_index=True)
    out_seed = ROOT_DIR / "tables" / "benchmark_ensembles_fusao_lateral_df40_p2_por_semente.csv"
    df_seed.to_csv(out_seed, index=False)

    lat_dfs = [pd.read_csv(TMP_DIR / f"lateral_val_thrs_seed_{s}.csv") for s in SEEDS]
    pd.concat(lat_dfs, ignore_index=True).to_csv(ROOT_DIR / "tables" / "lateral_val_youden_thresholds.csv", index=False)

    metrics = [
        "df40_p2_micro_650k", "df40_p2_macro_24tec",
        "difusao_macro", "gan_macro", "troca_facial_macro", "edicao_t2i_macro", "avatares_macro",
    ]
    cons_rows = []
    for (ens_id, rule), grp in df_seed.groupby(["ensemble_id", "regra"], sort=False):
        r0 = grp.iloc[0]
        rec = {
            "ensemble_id": ens_id, "categoria": r0["categoria"], "descricao": r0["descricao"],
            "custo": r0["custo"], "regra": rule, "n_seeds": len(grp),
        }
        for c in metrics:
            rec[f"{c}_mean"] = round(float(grp[c].mean()), 2)
            rec[f"{c}_std"] = round(float(grp[c].std(ddof=1)) if len(grp) > 1 else 0.0, 2)
        cons_rows.append(rec)

    df_cons = pd.DataFrame(cons_rows).sort_values("df40_p2_micro_650k_mean", ascending=False).reset_index(drop=True)
    out_csv = ROOT_DIR / "tables" / "tabela_consolidada_ensembles_fusao_lateral_df40_p2_5seeds.csv"
    df_cons.to_csv(out_csv, index=False)

    best_per = df_cons.drop_duplicates("ensemble_id", keep="first")
    md = [
        "# Ensembles com Fusão Lateral no DF-40 Protocolo 2 (650.549 fakes, 24 geradores, 5 seeds)",
        "",
        "| Categoria | Comitê / Modelo | Custo | Regra | **Revoc. Micro (650k)** | **Macro 24 Téc.** | Difusão | Síntese GAN | Troca Facial | Edição/T2I | Avatares |",
        "| :--- | :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in best_per.iterrows():
        def fm(c):
            return f"{r[c+'_mean']:.2f} ± {r[c+'_std']:.2f}%"
        md.append(
            f"| {r['categoria']} | **{r['descricao']}** | {r['custo']} | `{r['regra']}` "
            f"| **{fm('df40_p2_micro_650k')}** | **{fm('df40_p2_macro_24tec')}** "
            f"| {fm('difusao_macro')} | {fm('gan_macro')} | {fm('troca_facial_macro')} | {fm('edicao_t2i_macro')} | {fm('avatares_macro')} |"
        )
    out_md = ROOT_DIR / "tables" / "tabela_consolidada_ensembles_fusao_lateral_df40_p2_5seeds.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    # Conferência explícita do Item 1: CLIP RGB† e DINOv3 RGB† vs df40_all_fakes_*_rgb_robust_seed_*.csv
    print("\n=== CONFERÊNCIA ITEM 1 (CLIP RGB† e DINOv3 RGB† vs arquivos individuais) ===", flush=True)
    for ens_id, fam in [("ind_base_clip", "clip"), ("ind_base_dino", "dino")]:
        for s in SEEDS:
            sub = df_seed[(df_seed["ensemble_id"] == ens_id) & (df_seed["seed"] == s)].iloc[0]
            ref = pd.read_csv(OUT_P2_DIR / f"df40_all_fakes_{fam}_rgb_robust_seed_{s}.csv")
            ref_micro = round(100.0 * ref["acertos_threshold_val"].sum() / ref["n_amostras_total"].sum(), 2)
            diff = abs(float(sub["df40_p2_micro_650k"]) - ref_micro)
            status = "OK" if diff <= 0.05 else "MISMATCH"
            print(f"  [{status}] {ens_id:14s} s{s:4d}: ens={sub['df40_p2_micro_650k']:.2f}% vs ref={ref_micro:.2f}% (thr={sub['val_threshold']:.8f})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    if args.merge_only:
        merge_shards()
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for seed in args.seeds:
        run_seed(seed, device, args.batch_size, args.num_workers)


if __name__ == "__main__":
    main()
