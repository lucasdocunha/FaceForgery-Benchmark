#!/usr/bin/env python3
"""Avalia TODOS os Ensembles de Fusão Lateral (e individuais de referência) nas 5 sementes
canônicas no DF-40 Protocolo 2 (650.549 imagens fakes, 24 geradores, 5 paradigmas) em passagem
única GPU (bfloat16), usando os limiares de Youden calibrados na Validação salvos por
scripts/eval_lateral_ensembles_5seeds.py.

Saídas:
  - tables/benchmark_ensembles_fusao_lateral_df40_p2_por_semente.csv
  - tables/tabela_consolidada_ensembles_fusao_lateral_df40_p2_5seeds.csv / .md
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
    LATERAL_MODELS,
    SEEDS,
    fuse,
    load_base_model,
    load_lateral_model,
)
from src.forensics.srm import extract_srm_residuals  # noqa: E402

TECHNIQUES: List[Tuple[str, str]] = [
    ("DiT", "Difusão"), ("SiT", "Difusão"), ("ddim", "Difusão"),
    ("sd2.1", "Difusão"), ("pixart", "Difusão"), ("RDDM", "Difusão"), ("CollabDiff", "Difusão"),
    ("StyleGAN2", "Síntese GAN"), ("StyleGAN3", "Síntese GAN"), ("StyleGANXL", "Síntese GAN"),
    ("VQGAN", "Síntese GAN"), ("stargan", "Síntese GAN"), ("starganv2", "Síntese GAN"),
    ("deepfacelab", "Troca Facial"), ("faceswap", "Troca Facial"), ("mobileswap", "Troca Facial"),
    ("blendface", "Troca Facial"), ("uniface", "Troca Facial"),
    ("MidJourney", "Edição / T2I"), ("whichfaceisreal", "Edição / T2I"), ("styleclip", "Edição / T2I"), ("e4e", "Edição / T2I"),
    ("heygen", "Avatares & Reencenação"), ("cdf_reenactment", "Avatares & Reencenação"),
]


class RawPathDataset(Dataset):
    def __init__(self, paths: List[str], image_size: int = 224):
        self.paths = paths
        self.tf = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        try:
            with Image.open(self.paths[idx]) as img:
                return self.tf(img.convert("RGB"))
        except Exception:
            return torch.zeros(3, 224, 224, dtype=torch.float32)


def load_thresholds() -> Dict[Tuple[str, str, int], float]:
    p = ROOT_DIR / "tables" / "benchmark_ensembles_fusao_lateral_por_semente.csv"
    df = pd.read_csv(p)
    return {
        (str(r["ensemble_id"]), str(r["regra"]), int(r["seed"])): float(r["val_threshold"])
        for _, r in df.iterrows()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cache_path = Path("/media/ssd2/lucas.ocunha/datasets/df40_extracted/paths_cache.json")
    paths_cache = json.loads(cache_path.read_text())
    thresholds = load_thresholds()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    all_rows: List[dict] = []
    t_all = time.time()

    for seed in args.seeds:
        print("=" * 88, flush=True)
        print(f"🚀 DF-40 P2 (650k fakes, 24 geradores) — ENSEMBLES FUSÃO LATERAL — SEED {seed}", flush=True)
        print("=" * 88, flush=True)

        base_rgb = {
            "base_clip_rgb": load_base_model("clip", "none", seed, device),
            "base_dino_rgb": load_base_model("dino", "none", seed, device),
        }
        base_srm = {
            "base_dino_srm": load_base_model("dino", "srm_only", seed, device),
        }
        lat_models = {tag: load_lateral_model(ename, seed, device) for tag, ename in LATERAL_MODELS}

        # Acumuladores por (ens_id, rule, tech)
        ens_rules: List[Tuple[str, str, str, str, List[str], str, float]] = []
        for ens_id, cat, desc, cost, members in ENSEMBLES:
            rules = ["arith"] if len(members) == 1 else ["arith", "geom", "logit"]
            for rule in rules:
                th = thresholds.get((ens_id, rule, seed), 0.5)
                ens_rules.append((ens_id, cat, desc, cost, members, rule, th))

        counts_hit: Dict[Tuple[str, str], Dict[str, int]] = {(e[0], e[5]): {} for e in ens_rules}
        counts_tot: Dict[str, int] = {}

        t_seed = time.time()
        for tech, paradigm in TECHNIQUES:
            imgs = paths_cache.get(tech, [])
            if not imgs:
                continue
            counts_tot[tech] = len(imgs)
            ds = RawPathDataset(imgs, image_size=224)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

            # Acumula hits por lote sem guardar 650k arrays em RAM
            tech_hits = {(e[0], e[5]): 0 for e in ens_rules}
            with torch.inference_mode():
                for x in loader:
                    x = x.to(device, non_blocking=True)
                    x_norm = (x - mean) / std
                    x_srm = extract_srm_residuals(x_norm)
                    batch_p: Dict[str, np.ndarray] = {}
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                        for k, m in base_rgb.items():
                            batch_p[k] = torch.softmax(m(x_norm).float(), dim=-1)[:, 1].cpu().numpy()
                        for k, m in base_srm.items():
                            batch_p[k] = torch.softmax(m(x_srm).float(), dim=-1)[:, 1].cpu().numpy()
                        for k, m in lat_models.items():
                            batch_p[k] = torch.softmax(m(x).float(), dim=-1)[:, 1].cpu().numpy()
                    for ens_id, _, _, _, members, rule, th in ens_rules:
                        p_ens = fuse(batch_p, members, rule)
                        tech_hits[(ens_id, rule)] += int((p_ens >= th).sum())

            for k_er, h in tech_hits.items():
                counts_hit[k_er][tech] = h
            print(f"    ✓ {tech:18s} ({paradigm:22s}): {len(imgs):7,d} imgs", flush=True)

        del base_rgb, base_srm, lat_models
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Agrega micro, macro e por paradigma para esta seed
        total_650k = sum(counts_tot.values())
        for ens_id, cat, desc, cost, members, rule, th in ens_rules:
            hits_map = counts_hit[(ens_id, rule)]
            micro = 100.0 * sum(hits_map.values()) / max(total_650k, 1)
            tech_recs = [100.0 * hits_map[t] / counts_tot[t] for t, _ in TECHNIQUES if t in counts_tot]
            macro = float(np.mean(tech_recs))

            par_map: Dict[str, List[float]] = {}
            for t, par in TECHNIQUES:
                if t in counts_tot:
                    par_map.setdefault(par, []).append(100.0 * hits_map[t] / counts_tot[t])

            all_rows.append({
                "ensemble_id": ens_id,
                "categoria": cat,
                "descricao": desc,
                "custo": cost,
                "regra": rule,
                "seed": seed,
                "val_threshold": round(th, 4),
                "df40_p2_micro_650k": round(micro, 2),
                "df40_p2_macro_24tec": round(macro, 2),
                "difusao_macro": round(float(np.mean(par_map.get("Difusão", [0.0]))), 2),
                "gan_macro": round(float(np.mean(par_map.get("Síntese GAN", [0.0]))), 2),
                "troca_facial_macro": round(float(np.mean(par_map.get("Troca Facial", [0.0]))), 2),
                "edicao_t2i_macro": round(float(np.mean(par_map.get("Edição / T2I", [0.0]))), 2),
                "avatares_macro": round(float(np.mean(par_map.get("Avatares & Reencenação", [0.0]))), 2),
            })

        print(f"  Seed {seed} concluída em {(time.time() - t_seed)/60:.1f} min.", flush=True)

    df_seed = pd.DataFrame(all_rows)
    out_seed = ROOT_DIR / "tables" / "benchmark_ensembles_fusao_lateral_df40_p2_por_semente.csv"
    df_seed.to_csv(out_seed, index=False)

    cons_rows = []
    metrics = ["df40_p2_micro_650k", "df40_p2_macro_24tec", "difusao_macro", "gan_macro", "troca_facial_macro", "edicao_t2i_macro", "avatares_macro"]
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

    print(f"\n✅ DF-40 P2 Ensembles concluído em {(time.time() - t_all)/60:.1f} min!")
    print(f"   • {out_seed}\n   • {out_csv}\n   • {out_md}")


if __name__ == "__main__":
    main()
