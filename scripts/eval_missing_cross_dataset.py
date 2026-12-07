"""Avaliação Cross-Dataset de modelos restantes treinados no FF++ (modo 'srm', 6 canais).

Avalia em Celeb-DF v2, DF-40, MFFI Clean e MFFI Hard.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", str(ROOT_DIR / "data"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.forensics.srm import extract_srm_residuals
from src.models.registry import MODEL_REGISTRY
from src.pipelines.config import TrainingConfig


class FFPPCleanTransform:
    def __init__(self, image_size: int = 224):
        self.image_size = image_size
        self.resize = transforms.Resize((image_size, image_size))
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = self.resize(img.convert("RGB"))
        return self.normalize(self.to_tensor(img))


class FFPPDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        crops_dir: Path,
        fourier_mode: str = "none",
        image_size: int = 224,
        data_limit: int | None = None,
    ):
        self.crops_dir = crops_dir
        self.fourier_mode = fourier_mode
        self.image_size = image_size
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        if data_limit is not None and data_limit > 0:
            df = df.head(data_limit)

        self.img_paths = df.iloc[:, 0].astype(str).tolist()
        self.labels = df.iloc[:, 1].astype(int).tolist()
        self.transform = FFPPCleanTransform(image_size)

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        img_rel = self.img_paths[idx]
        label = self.labels[idx]

        img_path = Path(img_rel)
        if not img_path.is_absolute():
            img_path = self.crops_dir / img_rel

        try:
            with Image.open(img_path) as im:
                rgb_tensor = self.transform(im)
        except Exception:
            rgb_tensor = torch.zeros(3, self.image_size, self.image_size)

        if self.fourier_mode == "none":
            return rgb_tensor, label, idx

        if self.fourier_mode == "srm":
            with torch.no_grad():
                res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
            return torch.cat([rgb_tensor, res], dim=0), label, idx

        if self.fourier_mode == "srm_only":
            with torch.no_grad():
                res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
            return res, label, idx

        if self.fourier_mode in ("concat", "magnitude", "srm_fourier", "srm_fourier_all"):
            gray = 0.299 * rgb_tensor[0] + 0.587 * rgb_tensor[1] + 0.114 * rgb_tensor[2]
            spectrum = np.fft.fftshift(np.fft.fft2(gray.numpy()))
            mag_raw = np.log1p(np.abs(spectrum))
            span = float(mag_raw.max() - mag_raw.min())
            norm = np.zeros_like(mag_raw) if span < 1e-8 else (mag_raw - mag_raw.min()) / span
            mag = transforms.Normalize([0.5], [0.5])(torch.from_numpy(norm.astype(np.float32)).unsqueeze(0))

            if self.fourier_mode == "concat":
                return torch.cat([rgb_tensor, mag], dim=0), label, idx
            if self.fourier_mode == "magnitude":
                return mag, label, idx
            if self.fourier_mode == "srm_fourier":
                with torch.no_grad():
                    res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
                return torch.cat([rgb_tensor, res, mag], dim=0), label, idx
            if self.fourier_mode == "srm_fourier_all":
                with torch.no_grad():
                    res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
                phase_raw = (np.angle(spectrum) + np.pi) / (2 * np.pi)
                phase = transforms.Normalize([0.5], [0.5])(torch.from_numpy(phase_raw.astype(np.float32)).unsqueeze(0))
                h, w = spectrum.shape
                y, x = np.ogrid[:h, :w]
                mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
                hp_raw = np.log1p(np.abs(spectrum) * mask)
                span_hp = float(hp_raw.max() - hp_raw.min())
                norm_hp = np.zeros_like(hp_raw) if span_hp < 1e-8 else (hp_raw - hp_raw.min()) / span_hp
                highpass = transforms.Normalize([0.5], [0.5])(torch.from_numpy(norm_hp.astype(np.float32)).unsqueeze(0))
                return torch.cat([rgb_tensor, res, mag, phase, highpass], dim=0), label, idx
            if self.fourier_mode == "srm_only_fourier":
                with torch.no_grad():
                    res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
                return torch.cat([res, mag], dim=0), label, idx
            if self.fourier_mode == "srm_only_fourier_all":
                with torch.no_grad():
                    res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
                phase_raw = (np.angle(spectrum) + np.pi) / (2 * np.pi)
                phase = transforms.Normalize([0.5], [0.5])(torch.from_numpy(phase_raw.astype(np.float32)).unsqueeze(0))
                h, w = spectrum.shape
                y, x = np.ogrid[:h, :w]
                mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
                hp_raw = np.log1p(np.abs(spectrum) * mask)
                span_hp = float(hp_raw.max() - hp_raw.min())
                norm_hp = np.zeros_like(hp_raw) if span_hp < 1e-8 else (hp_raw - hp_raw.min()) / span_hp
                highpass = transforms.Normalize([0.5], [0.5])(torch.from_numpy(norm_hp.astype(np.float32)).unsqueeze(0))
                return torch.cat([res, mag, phase, highpass], dim=0), label, idx

        return rgb_tensor, label, idx


def evaluate_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[float]]:
    all_y: list[int] = []
    all_p: list[float] = []
    with torch.no_grad():
        for bx, by, _ in loader:
            bx = bx.to(device, non_blocking=True)
            amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(bx)
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            probs = np.nan_to_num(probs, nan=0.5)
            all_y.extend(by.numpy().tolist())
            all_p.extend(probs.tolist())
    return all_y, all_p


def run_cross_eval(
    family: str,
    mode: str,
    seed: int,
    ckpt_path: Path,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 4,
) -> dict:
    spec = MODEL_REGISTRY[family]
    in_ch = 6 if mode == "srm" else (4 if mode == "concat" else 3)
    cfg = TrainingConfig(
        model_family=family,
        fourier_mode=mode,
        regime="finetune",
        seed=seed,
        in_channels_override=in_ch,
    )
    model = spec.build(cfg)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.to(device).eval()

    run_dir = ckpt_path.parent.parent
    val_csv = run_dir / "results" / "metrics_val.csv"
    test_csv = run_dir / "results" / "metrics_test.csv"
    val_auc = float(pd.read_csv(val_csv)["auc"].values[0]) if val_csv.exists() else 0.0
    test_auc = float(pd.read_csv(test_csv)["auc"].values[0]) if test_csv.exists() else 0.0

    # 1. Celeb-DF v2
    celeb_csv = Path("data/celeb_df/test.csv")
    celeb_dir = Path("/media/ssd2/lucas.ocunha/datasets/celeb_df_crops")
    celeb_ds = FFPPDataset(celeb_csv, celeb_dir, fourier_mode=mode, image_size=cfg.image_size)
    celeb_loader = DataLoader(celeb_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    y_c, p_c = evaluate_dataset(model, celeb_loader, device)
    df_cm = pd.read_csv(celeb_csv)
    df_cm["prob"] = p_c
    v_df = df_cm.groupby("video_id").agg({"target": "first", "prob": "mean"}).reset_index()
    celeb_frame_auc = float(roc_auc_score(y_c, p_c))
    celeb_video_auc = float(roc_auc_score(v_df["target"].to_numpy().astype(int), v_df["prob"].to_numpy()))

    # 2. DF-40
    df40_csv = Path("data/df40/test.csv")
    df40_ds = FFPPDataset(df40_csv, Path(""), fourier_mode=mode, image_size=cfg.image_size)
    df40_loader = DataLoader(df40_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    y_d, p_d = evaluate_dataset(model, df40_loader, device)
    df40_auc = float(roc_auc_score(y_d, p_d))

    # 3. MFFI Clean Test (amostra de 5000 imagens representativas)
    mffi_csv = Path("data/raw/test.csv")
    mffi_clean_dir = Path("/media/ssd2/lucas.ocunha/datasets/phase1/testset")
    mffi_ds = FFPPDataset(mffi_csv, mffi_clean_dir, fourier_mode=mode, image_size=cfg.image_size, data_limit=5000)
    mffi_loader = DataLoader(mffi_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    y_m, p_m = evaluate_dataset(model, mffi_loader, device)
    mffi_clean_auc = float(roc_auc_score(y_m, p_m))

    # 4. MFFI Test-Hard (amostra de 5000 imagens)
    mffi_hard_dir = Path("/media/ssd2/lucas.ocunha/datasets/phase1/test_d")
    mffi_h_ds = FFPPDataset(mffi_csv, mffi_hard_dir, fourier_mode=mode, image_size=cfg.image_size, data_limit=5000)
    mffi_h_loader = DataLoader(mffi_h_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    y_h, p_h = evaluate_dataset(model, mffi_h_loader, device)
    mffi_hard_auc = float(roc_auc_score(y_h, p_h))

    return {
        "family": family,
        "mode": mode,
        "seed": seed,
        "val_auc_ffpp": val_auc,
        "test_auc_ffpp": test_auc,
        "celeb_frame_auc": celeb_frame_auc,
        "celeb_video_auc": celeb_video_auc,
        "df40_auc": df40_auc,
        "mffi_clean_auc": mffi_clean_auc,
        "mffi_hard_auc": mffi_hard_auc,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0, help="Índice do shard (0 ou 1)")
    parser.add_argument("--total-shards", type=int, default=1, help="Total de shards")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Iniciando avaliação Shard {args.shard}/{args.total_shards} no device {device}...")

    # Identificar modelos FF++ pendentes
    bench_csv = Path("tables/benchmark_ffpp_models_cross_dataset.csv")
    existing_df = pd.read_csv(bench_csv) if bench_csv.exists() else pd.DataFrame()
    existing_set = set(zip(existing_df["family"], existing_df["mode"], existing_df["seed"])) if not existing_df.empty else set()

    all_ckpts = sorted(Path("models/ffpp_trained").glob("*/*/seed_*/weights/best.pth"))
    pending = []
    for ckpt in all_ckpts:
        parts = ckpt.parts
        family = parts[2]
        mode = parts[3]
        seed = int(parts[4].replace("seed_", ""))
        if (family, mode, seed) not in existing_set:
            pending.append((family, mode, seed, ckpt))

    print(f"Total de modelos pendentes no FF++: {len(pending)}")
    my_tasks = [t for i, t in enumerate(pending) if i % args.total_shards == args.shard]
    print(f"Tarefas atribuídas a este shard: {len(my_tasks)}")

    shard_csv = Path(f"tables/benchmark_ffpp_models_cross_dataset_shard_{args.shard}.csv")
    shard_rows = []

    for idx, (family, mode, seed, ckpt) in enumerate(my_tasks, 1):
        print(f"\n[{idx}/{len(my_tasks)}] Avaliando {family.upper()} | {mode.upper()} | Seed {seed}...")
        t0 = time.time()
        try:
            res = run_cross_eval(family, mode, seed, ckpt, device, args.batch_size, args.num_workers)
            dt = time.time() - t0
            print(f"   [✓] Celeb-DF Vídeo AUC: {res['celeb_video_auc']*100:.2f}% | DF-40 AUC: {res['df40_auc']*100:.2f}% ({dt:.1f}s)")
            shard_rows.append(res)
            pd.DataFrame(shard_rows).to_csv(shard_csv, index=False)
            
            # Também sincroniza no CSV principal
            try:
                df_cur = pd.read_csv(bench_csv) if bench_csv.exists() else pd.DataFrame()
                match = df_cur[(df_cur["family"] == family) & (df_cur["mode"] == mode) & (df_cur["seed"] == seed)]
                if match.empty:
                    df_cur = pd.concat([df_cur, pd.DataFrame([res])], ignore_index=True)
                    df_cur.to_csv(bench_csv, index=False)
            except Exception as se:
                print(f"   (Aviso sincronização banco principal: {se})")
        except Exception as e:
            print(f"   ❌ Erro ao avaliar {family}/{mode}/seed_{seed}: {e}")

    print(f"\n🎉 Shard {args.shard} concluído com sucesso!")


if __name__ == "__main__":
    main()
