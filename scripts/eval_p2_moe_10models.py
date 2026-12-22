#!/usr/bin/env python3
"""Item 7: Avaliação DF-40 P2 (650.549 fakes, 24 geradores) dos 10 modelos MoE em passagem única GPU:
- moe_mobilenet_k3..k6 (seeds 42 e 123) -> 8 runs
- moe_dino_k3, moe_dino_k4 (seed 123)   -> 2 runs

1) Calibra o limiar exato de Youden (sem arredondar) na validação do MFFI (147.363 imagens) e
   salva results/metrics_val.csv em cada run + tables/moe_val_youden_thresholds.csv.
2) Avalia todos os 10 modelos em 1 única passagem pelo DF-40 P2 usando MultiDomainMoEClean(num_experts=6)
   com slicing de canais por k (k=3: 7ch, k=4: 8ch, k=5: 9ch, k=6: 10ch).
3) Grava tables/df40_all_fakes_models/df40_all_fakes_<moe_name>_seed_<s>.csv.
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

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", "/media/ssd2/lucas.ocunha/datasets/phase1")
os.environ.setdefault("TCC_MODELS_ROOT", str(ROOT_DIR / "models"))
os.environ.setdefault("HF_HOME", "/media/ssd2/lucas.ocunha/.cache/huggingface")

from scripts.eval_lateral_ensembles_df40_p2 import TECHNIQUES  # noqa: E402
from scripts.eval_p2_laterals_ensembles_srm import fast_exact_youden  # noqa: E402
from scripts.train_moe_multidomain import RobustMoEDataset  # noqa: E402
from src.data.paths import data_root, models_root, phase1_split_root  # noqa: E402
from src.forensics.moe_transforms import MultiDomainMoEClean, get_total_channels  # noqa: E402
from src.models.moe_multidomain import build_moe_multidomain  # noqa: E402

OUT_P2_DIR = ROOT_DIR / "tables" / "df40_all_fakes_models"

MOE_TARGETS: List[Tuple[str, int, int]] = [
    ("mobilenet", 3, 42), ("mobilenet", 3, 123),
    ("mobilenet", 4, 42), ("mobilenet", 4, 123),
    ("mobilenet", 5, 42), ("mobilenet", 5, 123),
    ("mobilenet", 6, 42), ("mobilenet", 6, 123),
    ("dino", 3, 123),
    ("dino", 4, 123),
]


class MoEDF40PathDataset(Dataset):
    def __init__(self, paths: List[str], image_size: int = 224):
        self.paths = paths
        self.tf = MultiDomainMoEClean(image_size=image_size, num_experts=6)
        self.ch = get_total_channels(6)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        try:
            with Image.open(self.paths[idx]) as img:
                return self.tf(img.convert("RGB"))
        except Exception:
            return torch.zeros(self.ch, self.image_size, self.image_size, dtype=torch.float32)


def load_moe_model(family: str, k: int, seed: int, device: torch.device) -> torch.nn.Module:
    name = f"moe_{family}_k{k}"
    ckpt = models_root() / name / "scratch_robust" / f"seed_{seed}" / "weights" / "best.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint MoE não encontrado: {ckpt}")
    m = build_moe_multidomain(
        family=family,
        num_experts=k,
        routing_mode="soft",
        top_k=2,
        model_size="tiny" if family == "dino" else "small",
        mobilenet_variant="small",
        pretrained=False,
        dropout=0.2,
    ).to(device)
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    # Checkpoints treinados antes do commit b6f17325 (ex.: moe_mobilenet_k*) não tinham LayerNorm no router
    if "router.norm.weight" not in sd:
        m.router.norm = torch.nn.Identity()
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    t_all = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    print("=" * 88, flush=True)
    print(f"🚀 ITEM 7: 10 MoEs (val Youden exato + DF-40 P2 650k) em {device}", flush=True)
    print("=" * 88, flush=True)

    models_map: Dict[str, Tuple[torch.nn.Module, str, int, int, int]] = {}
    for fam, k, s in MOE_TARGETS:
        key = f"moe_{fam}_k{k}_seed_{s}"
        models_map[key] = (load_moe_model(fam, k, s, device), fam, k, s, get_total_channels(k))

    if device.type == "cuda":
        print(f"  VRAM alocada (10 MoEs): {torch.cuda.memory_allocated(device)/1024**3:.2f} GB", flush=True)

    # 1. Calibração Youden exata na validação do MFFI (1 passagem única com 6 canais completos)
    val_ds = RobustMoEDataset(data_root() / "raw" / "val.csv", phase1_split_root("val"), num_experts=6, image_size=224, is_train=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    n_val = len(val_ds)
    val_y = np.empty(n_val, dtype=np.int64)
    val_p = {k: np.empty(n_val, dtype=np.float32) for k in models_map}

    t_val = time.time()
    off = 0
    with torch.inference_mode():
        for x, y, _ in val_loader:
            bsz = x.shape[0]
            val_y[off : off + bsz] = y.numpy()
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                for key, (m, _, _, _, ch) in models_map.items():
                    out = m(x[:, :ch])
                    logits = out[0] if isinstance(out, tuple) else out
                    val_p[key][off : off + bsz] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            off += bsz
    val_y = val_y[:off]
    print(f"  ✓ MFFI val ({off:,} imgs) em {(time.time() - t_val)/60:.1f} min", flush=True)

    thrs: Dict[str, float] = {}
    thr_rows: List[dict] = []
    for key, (_, fam, k, s, _) in models_map.items():
        p = val_p[key][:off]
        th, yj = fast_exact_youden(val_y, p)
        thrs[key] = th
        yp = (p >= th).astype(int)
        row_v = {
            "model": f"moe_{fam}_k{k}",
            "family": fam,
            "num_experts": k,
            "regime": "scratch_robust",
            "seed": s,
            "split": "val",
            "threshold": th,
            "youden_j": yj,
            "auc": float(roc_auc_score(val_y, p)),
            "acc": float(accuracy_score(val_y, yp)),
            "recall": float(recall_score(val_y, yp, zero_division=0)),
            "specificity": float(((val_y == 0) & (yp == 0)).sum() / max((val_y == 0).sum(), 1)),
            "f1": float(f1_score(val_y, yp, zero_division=0)),
        }
        res_dir = models_root() / f"moe_{fam}_k{k}" / "scratch_robust" / f"seed_{s}" / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row_v]).to_csv(res_dir / "metrics_val.csv", index=False)
        thr_rows.append(row_v)
        print(f"    • {key:28s}: thr={th:.8f} | val_auc={row_v['auc']*100:.2f}% | J={yj:.4f}", flush=True)

    pd.DataFrame(thr_rows).to_csv(ROOT_DIR / "tables" / "moe_val_youden_thresholds.csv", index=False)
    del val_y, val_p
    gc.collect()

    # 2. DF-40 P2 (650.549 imgs, 24 geradores) em 1 passagem única
    paths_cache = json.loads(Path("/media/ssd2/lucas.ocunha/datasets/df40_extracted/paths_cache.json").read_text())
    out_rows: Dict[str, List[dict]] = {key: [] for key in models_map}

    for tech, paradigm in TECHNIQUES:
        imgs = paths_cache.get(tech, [])
        if not imgs:
            continue
        n_imgs = len(imgs)
        ds = MoEDF40PathDataset(imgs, image_size=224)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        t0 = time.time()
        hits = {k: 0 for k in models_map}
        hits05 = {k: 0 for k in models_map}
        sums = {k: 0.0 for k in models_map}

        with torch.inference_mode():
            for x in loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    for key, (m, _, _, _, ch) in models_map.items():
                        out = m(x[:, :ch])
                        logits = out[0] if isinstance(out, tuple) else out
                        p = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
                        hits[key] += int((p >= thrs[key]).sum())
                        hits05[key] += int((p >= 0.50).sum())
                        sums[key] += float(p.sum())

        dt = round(time.time() - t0, 1)
        for key, (_, fam, k, s, _) in models_map.items():
            out_rows[key].append({
                "model_name": key,
                "family": fam,
                "mode": f"moe_k{k}",
                "paradigma": paradigm,
                "tecnica": tech,
                "n_amostras_total": n_imgs,
                "acertos_threshold_val": hits[key],
                "taxa_acerto_pct": round(100.0 * hits[key] / n_imgs, 2),
                "taxa_acerto_05_pct": round(100.0 * hits05[key] / n_imgs, 2),
                "prob_fake_media": round(sums[key] / n_imgs, 4),
                "tempo_s": dt,
            })
        print(f"    ✓ [MoE] {tech:18s} ({n_imgs:6,d} imgs) em {dt:5.1f}s", flush=True)

    OUT_P2_DIR.mkdir(parents=True, exist_ok=True)
    for key, rows in out_rows.items():
        df_r = pd.DataFrame(rows)
        df_r.to_csv(OUT_P2_DIR / f"df40_all_fakes_{key}.csv", index=False)
        mi = 100.0 * df_r["acertos_threshold_val"].sum() / df_r["n_amostras_total"].sum()
        ma = float(df_r["taxa_acerto_pct"].mean())
        print(f"  ✅ {key:28s}: micro={mi:.2f}% | macro={ma:.2f}%", flush=True)

    print(f"\n🏁 Item 7 (10 MoEs) concluído em {(time.time() - t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
