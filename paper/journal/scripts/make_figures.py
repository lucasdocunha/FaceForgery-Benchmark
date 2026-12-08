"""All figures of the journal extension (English labels).  Reads the same CSV exports as build_tables.py (through
``common.py``) and the sample faces in figures/samples.  Writes PDF files to figures/.

  python scripts/build_tables.py && python scripts/make_figures.py
"""
from __future__ import annotations

import io
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image, ImageEnhance, ImageFilter  # noqa: E402

from common import *  # noqa: E402,F401,F403

SMP = FIG / "samples"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif",
                     "axes.titlesize": 8.5, "axes.titleweight": "bold"})
# Okabe-Ito palette (colour-blind safe)
BLUE, ORANGE, GREEN, RED, PURPLE, SKY, YELLOW, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#7f7f7f"
ft, rb = d[d.regime == "finetune"], d[d.regime == "finetune_robust"]


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def load(name: str, size: int = 224) -> Image.Image:
    return Image.open(SMP / name).convert("RGB").resize((size, size), Image.LANCZOS)


def clean_axes(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def box(ax, x, y, w, h, text, fc, ec="#333333", fs=7.5, bold=False, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None)


def arrow(ax, p, q, color="#333333", ls="-", lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw, ls=ls))


# ==================================================================================================
# E1. Study overview (pipeline)
# ==================================================================================================
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.set_xlim(0, 17.6), ax.set_ylim(0, 6), ax.axis("off")
F = 6.6
box(ax, 0.1, 2.3, 2.7, 1.4, "MFFI train\n524,429 images\n(val: 147,363)", "#eeeeee", bold=True, fs=F)
box(ax, 3.5, 3.5, 3.7, 1.9, "Training regimes\nscratch / frozen (recap)\nfine-tuning\nrobust augmentation", "#cfe3f3", ec=BLUE, fs=F)
box(ax, 3.5, 0.6, 3.7, 1.9, "Input cues\nRGB, Fourier\nSRM residuals", "#d6efe6", ec=GREEN, fs=F)
box(ax, 7.9, 3.5, 3.4, 1.9, "6 model families\nXception, ResNet-18,\nMobileNetV3, ViT,\nCLIP, DINOv3", "#cfe3f3", ec=BLUE, fs=F)
box(ax, 7.9, 0.6, 3.4, 1.9, "Added layers\nZero-Conv / FiLM,\nmulti-domain MoE", "#f6d3c4", ec=RED, fs=F)
box(ax, 12.0, 2.2, 2.5, 1.6, "Ensembles\n8 fusion rules,\nvalidation-only\nselection", "#fbe3c2", ec=ORANGE, fs=F)
box(ax, 15.1, 0.6, 2.4, 4.8, "Evaluation\n\nMFFI Test\nTest-Hard\nCeleb-DF v2\nFF++ c23\nDF-40 recall", "#ffffff", bold=True, fs=6.2)
arrow(ax, (2.8, 3.0), (3.5, 4.2)), arrow(ax, (2.8, 3.0), (3.5, 1.6))
arrow(ax, (7.2, 4.45), (7.9, 4.45)), arrow(ax, (7.2, 1.55), (7.9, 1.55))
arrow(ax, (11.3, 4.45), (12.0, 3.5)), arrow(ax, (11.3, 1.55), (12.0, 2.5))
arrow(ax, (14.5, 3.0), (15.1, 3.0))
arrow(ax, (11.3, 5.0), (15.1, 5.0), ls="--", lw=0.8), ax.text(13.2, 5.15, "single models", fontsize=6.3, ha="center")
arrow(ax, (11.3, 1.0), (15.1, 1.0), ls="--", lw=0.8)
save(fig, "fig_overview.pdf")

# ==================================================================================================
# E2. Datasets: a few examples of each
# ==================================================================================================
rows_ds = [("MFFI", "train + main test", [("mffi_real", 1), ("mffi_real", 3), ("mffi_fake", 1), ("mffi_fake", 3), ("mffi_hard_fake", 1)]),
           ("Celeb-DF v2", "cross-dataset", [("celebdf_real", 1), ("celebdf_real", 3), ("celebdf_fake", 1), ("celebdf_fake", 3), None]),
           ("DF-40", "cross-dataset", [("df40_real", 1), ("df40_real", 3), ("df40_fake", 1), ("df40_fake", 3), None])]
heads = ["Real", "Real", "Fake", "Fake", "Same fake,\nTest-Hard"]
fig, axes = plt.subplots(3, 5, figsize=(6.4, 3.9))
for i, (nm, sub, items) in enumerate(rows_ds):
    for j, it in enumerate(items):
        ax = axes[i, j]
        if it is None:
            ax.axis("off")
            continue
        ax.imshow(load(f"{it[0]}_{it[1]}.jpg"))
        clean_axes(ax)
        if i == 0:
            ax.set_title(heads[j], fontsize=7.5, pad=3)
    axes[i, 0].set_ylabel(f"{nm}\n({sub})", fontsize=7.5, fontweight="bold", labelpad=4)
    axes[i, 0].yaxis.label.set_visible(True)
fig.subplots_adjust(wspace=0.04, hspace=0.05)
save(fig, "fig_datasets.pdf")

# ==================================================================================================
# E3/E4. Fourier representations and SRM residuals
# ==================================================================================================
SRM_K = np.stack([
    np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 2.0,
    np.array([[0, 0, 0, 0, 0], [0, 0, -1, 0, 0], [0, -1, 4, -1, 0], [0, 0, -1, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 4.0,
    np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12.0])
SRM_INT = [(np.round(k * s).astype(int), s) for k, s in zip(SRM_K, (2.0, 4.0, 12.0))]


def conv2(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    p = np.pad(img, 2, mode="constant")
    out = np.zeros_like(img)
    for dy in range(5):
        for dx in range(5):
            out += k[dy, dx] * p[dy:dy + img.shape[0], dx:dx + img.shape[1]]
    return out


def luminance(im: Image.Image) -> np.ndarray:
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def fourier_maps(im: Image.Image):
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    y = luminance(im)
    f = np.fft.fftshift(np.fft.fft2(y))
    mag = np.log1p(np.abs(f))
    mag = (mag - mag.min()) / (mag.max() - mag.min())
    phase = (np.angle(f) + np.pi) / (2 * np.pi)
    h, w = y.shape
    yy, xx = np.mgrid[:h, :w]
    hp = np.where(np.hypot(yy - h / 2, xx - w / 2) > 0.15 * h, mag, 0.0)  # illustrative: low-frequency disk removed
    return rgb, mag, phase, hp


fig, axes = plt.subplots(2, 4, figsize=(5.6, 2.9))
heads = ["RGB", "Log-magnitude", "Phase", "High-pass spectrum\n(illustrative)"]
for i, name in enumerate(("mffi_real_3.jpg", "mffi_fake_3.jpg")):
    for j, (arr, cm) in enumerate(zip(fourier_maps(load(name)), (None, "magma", "twilight", "magma"))):
        ax = axes[i, j]
        ax.imshow(arr, cmap=cm, vmin=0 if cm else None, vmax=1 if cm else None)
        clean_axes(ax)
        if i == 0:
            ax.set_title(heads[j], fontsize=7.5, pad=3)
    axes[i, 0].set_ylabel(("Real", "Fake")[i], fontsize=8, fontweight="bold")
fig.subplots_adjust(wspace=0.03, hspace=0.03)
save(fig, "fig_representations.pdf")


def jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def noise(img, s, seed=0):
    a = np.asarray(img, np.float32) / 255.0
    a = np.clip(a + np.random.default_rng(seed).normal(0, s, a.shape), 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8))


# SRM detail: the three kernels, and the residuals of a real face, a fake face and the same fake after JPEG
real_im, fake_im = load("mffi_real_3.jpg"), load("mffi_fake_3.jpg")
fake_jpg = jpeg(fake_im, 30)
samples = [("Real", real_im), ("Fake", fake_im), ("Fake after JPEG (q=30)", fake_jpg)]
resid = {n: [np.clip(conv2(luminance(im), k), -3, 3) / 3 for k in SRM_K] for n, im in samples}
vmax = [float(np.percentile(np.abs(resid["Fake"][c]), 99.0)) for c in range(3)]
fig = plt.figure(figsize=(6.4, 6.2))
gs = fig.add_gridspec(4, 4, height_ratios=[1.0, 1.0, 1.0, 1.0], hspace=0.28, wspace=0.08)
kn = ["$K_1$: 2nd-order horizontal\ndifference ($\\times\\frac{1}{2}$)", "$K_2$: cross Laplacian\n($\\times\\frac{1}{4}$)", "$K_3$: 3rd-order square\nedge ($\\times\\frac{1}{12}$)"]
for c, (ki, sc) in enumerate(SRM_INT):
    ax = fig.add_subplot(gs[0, c + 1])
    ax.imshow(ki, cmap="RdBu_r", vmin=-max(abs(ki.min()), ki.max()), vmax=max(abs(ki.min()), ki.max()))
    for (yy, xx), v in np.ndenumerate(ki):
        ax.text(xx, yy, str(v), ha="center", va="center", fontsize=6.5, color="black" if abs(v) < 6 else "white")
    clean_axes(ax)
    ax.set_title(kn[c], fontsize=6.6, pad=2)
axk = fig.add_subplot(gs[0, 0])
axk.axis("off")
axk.text(0.0, 0.5, "Three fixed 5$\\times$5\nhigh-pass filters\napplied to luminance;\nresidual clipped to\n$[-3,3]$ and divided by 3.\nRGB+SRM: 6 channels,\nSRM-only: 3 channels.", fontsize=6.6, va="center")
for r, (nm, im) in enumerate(samples):
    ax = fig.add_subplot(gs[r + 1, 0])
    ax.imshow(im)
    clean_axes(ax)
    ax.set_ylabel(nm, fontsize=6.8, fontweight="bold")
    for c in range(3):
        ax = fig.add_subplot(gs[r + 1, c + 1])
        ax.imshow(np.abs(resid[nm][c]), cmap="magma", vmin=0, vmax=vmax[c])
        clean_axes(ax)
        ax.text(0.03, 0.04, f"mean $|r|$ = {np.abs(resid[nm][c]).mean():.3f}", transform=ax.transAxes, fontsize=5.8, color="white")
save(fig, "fig_srm.pdf")

# ==================================================================================================
# E5. Robust augmentation policy
# ==================================================================================================
base_im = load("mffi_real_3.jpg", 224)


def policy(img, rng):
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-30, 30), resample=Image.BILINEAR)
    if rng.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.4, 1.8))
    if rng.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.5, 1.8))
    if rng.random() < 0.3:
        img = ImageEnhance.Sharpness(img).enhance(rng.uniform(0.2, 2.0))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.0)))
    if rng.random() < 0.5:
        img = jpeg(img, rng.randint(25, 90))
    if rng.random() < 0.5:
        img = noise(img, rng.uniform(0.01, 0.08), rng.randint(0, 99))
    return img


ops = [("Original", base_im), ("Rotation\n\u00b130\u00b0 (25\u00b0)", base_im.rotate(25, resample=Image.BILINEAR)),
       ("Contrast\n0.4..1.8 ($\\times0.4$)", ImageEnhance.Contrast(base_im).enhance(0.4)),
       ("Brightness\n0.5..1.8 ($\\times1.8$)", ImageEnhance.Brightness(base_im).enhance(1.8)),
       ("Sharpness\n0.2..2.0 ($\\times0.2$)", ImageEnhance.Sharpness(base_im).enhance(0.2)),
       ("Gaussian blur\n$\\sigma$ 0.5..2 ($\\sigma$=2)", base_im.filter(ImageFilter.GaussianBlur(2))),
       ("JPEG\nq 25..90 (q=25)", jpeg(base_im, 25)), ("Gaussian noise\n$\\sigma$ 0.01..0.08 (0.08)", noise(base_im, 0.08))]
rng = random.Random(3)
draws = [policy(base_im, rng) for _ in range(4)]
fig, axes = plt.subplots(2, 6, figsize=(7.0, 2.7))
for ax, (t, im) in zip(axes.ravel(), ops + [(f"Full policy\n(random draw {i + 1})", im) for i, im in enumerate(draws)]):
    ax.imshow(im)
    ax.set_title(t, fontsize=6.5, pad=2)
    clean_axes(ax)
fig.subplots_adjust(wspace=0.04, hspace=0.35)
save(fig, "fig_augmentations.pdf")

# ==================================================================================================
# E6. Lateral fusion: architecture and the two operators
# ==================================================================================================
fig, ax = plt.subplots(figsize=(7.0, 3.1))
ax.set_xlim(0, 14), ax.set_ylim(-1.2, 6.4), ax.axis("off")
ax.text(0.1, 6.0, "Frozen robust RGB detector (trained, not updated)", fontsize=8, fontweight="bold", color=BLUE)
box(ax, 0.1, 4.55, 1.5, 0.9, "RGB\nimage", "#ffffff")
xs = [2.3, 4.7, 7.1, 9.5]
for i, x in enumerate(xs):
    box(ax, x, 4.55, 1.7, 0.9, f"Backbone\nstage {i + 1}", "#cfe3f3", ec=BLUE)
box(ax, 11.9, 4.55, 1.6, 0.9, "Head\n(trainable)", "#fbe3c2", ec=ORANGE)
arrow(ax, (1.6, 5.0), (2.3, 5.0))
for i in range(3):
    arrow(ax, (xs[i] + 1.7, 5.0), (xs[i + 1], 5.0))
arrow(ax, (xs[3] + 1.7, 5.0), (11.9, 5.0))
ax.text(13.65, 5.0, "real /\nfake", fontsize=7, va="center")
box(ax, 0.1, 0.85, 1.5, 1.0, "Side map $a(x)$\n(Mag, HP, SRM,\nPhase...)", "#ffffff", fs=6.3)
for i, x in enumerate(xs):
    box(ax, x, 0.85, 1.7, 1.0, f"Side stage {i + 1}\n({[32, 64, 128, 256][i]} channels)", "#f6d3c4", ec=RED, fs=7)
arrow(ax, (1.6, 1.35), (2.3, 1.35))
for i in range(3):
    arrow(ax, (xs[i] + 1.7, 1.35), (xs[i + 1], 1.35))
ax.text(0.1, 0.35, "Trainable side encoder (about 1% of the backbone parameters)", fontsize=8, fontweight="bold", color=RED)
for i, x in enumerate(xs):
    cx = x + 0.85
    ax.add_patch(plt.Circle((cx, 3.2), 0.3, fc="#ffffff", ec="#333333", lw=1.0, zorder=3))
    ax.text(cx, 3.2, "+", ha="center", va="center", fontsize=11, zorder=4)
    arrow(ax, (cx, 1.85), (cx, 2.9), color=RED)
    arrow(ax, (cx, 3.5), (cx, 4.55), color=RED)
ax.text(11.9, 3.2, "injection\nat each stage", fontsize=7, color=RED, va="center")
save(fig, "fig_lateral_arch.pdf")

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for ax in axes:
    ax.set_xlim(0, 10), ax.set_ylim(0, 6), ax.axis("off")
ax = axes[0]
ax.set_title("Zero-Conv", loc="left")
box(ax, 0.1, 4.3, 2.6, 1.0, "$h$: frozen\nstage output", "#cfe3f3", ec=BLUE, fs=6.8)
box(ax, 0.1, 0.4, 2.6, 1.1, "$s$: side-encoder\nstage output", "#f6d3c4", ec=RED, fs=6.8)
box(ax, 3.5, 0.4, 3.0, 1.1, "1$\\times$1 conv $W$\n$W{=}0,\\ b{=}0$ at start", "#fff2cc", ec=ORANGE, fs=6.5)
ax.add_patch(plt.Circle((7.8, 4.8), 0.45, fc="#ffffff", ec="#333333", zorder=3)), ax.text(7.8, 4.8, "+", ha="center", va="center", fontsize=12, zorder=4)
arrow(ax, (2.7, 4.8), (7.35, 4.8)), arrow(ax, (2.7, 0.95), (3.5, 0.95)), arrow(ax, (6.5, 0.95), (7.8, 0.95), lw=0.0), ax.plot([6.5, 7.8], [0.95, 0.95], color="#333333", lw=1.0)
arrow(ax, (7.8, 0.95), (7.8, 4.35)), arrow(ax, (8.25, 4.8), (9.8, 4.8))
ax.text(4.6, 2.9, "$h' = h + W\\,s$\nstarts as $h' = h$", fontsize=8, ha="center", va="center")
ax = axes[1]
ax.set_title("FiLM", loc="left")
box(ax, 0.1, 4.3, 1.4, 1.0, "$h$", "#cfe3f3", ec=BLUE, fs=7)
box(ax, 0.1, 0.4, 1.0, 1.0, "$s$", "#f6d3c4", ec=RED, fs=7)
box(ax, 1.6, 0.4, 1.3, 1.0, "global\npool", "#eeeeee", fs=6.3)
box(ax, 3.4, 0.4, 2.0, 1.0, "MLP (last layer\ninit. to 0)", "#fff2cc", ec=ORANGE, fs=6.0)
box(ax, 6.2, 1.25, 2.2, 0.8, "$\\Delta\\gamma=0.5\\tanh(\\cdot)$", "#ffffff", fs=6.0)
box(ax, 6.2, 0.1, 2.2, 0.8, "$\\beta$", "#ffffff", fs=7)
ax.add_patch(plt.Circle((5.0, 4.8), 0.5, fc="#ffffff", ec="#333333", zorder=3)), ax.text(5.0, 4.8, "$\\odot,+$", ha="center", va="center", fontsize=7, zorder=4)
arrow(ax, (1.5, 4.8), (4.5, 4.8)), arrow(ax, (1.1, 0.9), (1.6, 0.9)), arrow(ax, (2.9, 0.9), (3.4, 0.9)), arrow(ax, (5.4, 0.9), (6.2, 1.6)), arrow(ax, (5.4, 0.9), (6.2, 0.5))
arrow(ax, (7.3, 2.05), (5.35, 4.4), ls="--", lw=0.8)
arrow(ax, (5.5, 4.8), (9.8, 4.8))
ax.text(2.9, 3.1, "$h' = (1+\\Delta\\gamma)\\odot h + \\beta$\nstarts as $h' = h$", fontsize=8, ha="center", va="center")
fig.tight_layout()
save(fig, "fig_fusion_ops.pdf")

# ==================================================================================================
# E7. Multi-domain MoE architecture
# ==================================================================================================
fig, ax = plt.subplots(figsize=(7.0, 3.3))
ax.set_xlim(0, 17), ax.set_ylim(-1.6, 8), ax.axis("off")
box(ax, 0.1, 2.9, 2.5, 2.2, "Input stack\n(channels\nsliced per\nexpert)", "#eeeeee", bold=True, fs=6.5)
EXP = [("RGB (3 ch)", BLUE), ("Magnitude (1)", ORANGE), ("SRM (3)", GREEN), ("High-pass (1)", PURPLE), ("Phase (1)", SKY), ("Edge (1)", RED)]
for i, (nm, c) in enumerate(EXP):
    y = 6.6 - i * 1.25
    box(ax, 3.4, y, 3.2, 1.0, f"Expert {i + 1}: {nm}\nbackbone + head", "#ffffff", ec=c, fs=6.2, lw=1.4)
    arrow(ax, (2.6, 4.0), (3.4, y + 0.5), lw=0.6)
    arrow(ax, (6.6, y + 0.5), (7.6, 4.0), lw=0.6)
ax.text(5.0, 7.85, "experts added in this order as $K$ grows (3 to 6)", fontsize=6.3, ha="center", color="#555555")
box(ax, 7.6, 3.0, 3.0, 2.0, "Router\nLayerNorm, MLP,\nsoftmax over $K$", "#fff2cc", ec=ORANGE, fs=6.4, bold=False)
box(ax, 11.6, 3.0, 2.4, 2.0, "$\\sum_k g_k\\,z_k$\n(weighted logits)", "#cfe3f3", ec=BLUE, fs=7.2)
box(ax, 14.9, 3.4, 2.0, 1.2, "real /\nfake", "#ffffff", fs=7)
arrow(ax, (10.6, 4.0), (11.6, 4.0)), arrow(ax, (14.0, 4.0), (14.9, 4.0))
ax.text(9.1, 5.4, "features $f_k$ (concatenated)", fontsize=6.3, ha="center")
ax.text(9.1, 2.5, "weights $g_k$", fontsize=6.3, ha="center")
arrow(ax, (9.1, 3.0), (12.8, 3.0), color=ORANGE, ls="--", lw=0.8)
ax.text(8.5, -0.3, "Loss $= \\mathrm{CE}(\\sum_k g_k z_k)\\ +\\ 0.2\\,\\overline{\\mathrm{CE}(z_k)}\\; +\\; 0.01\\,K\\sum_k p_k m_k$", fontsize=7.2, ha="center")
ax.text(8.5, -1.1, "$p_k$: mean weight of expert $k$ in the batch;  $m_k$: share of samples with $g_k>0$ (balancing term)", fontsize=6.4, ha="center", color="#444444")
save(fig, "fig_moe_arch.pdf")

# ==================================================================================================
# E8. Ensemble selection pipeline
# ==================================================================================================
fig, ax = plt.subplots(figsize=(7.0, 2.5))
ax.set_xlim(0, 17.4), ax.set_ylim(0, 4.6), ax.axis("off")
steps = [("Candidate\ncheckpoints per\nfamily: spatial robust,\nspatial conventional,\nhybrid, non-RGB", "#cfe3f3", BLUE),
         ("All subsets\nof size\n$K=2,3,4$", "#d6efe6", GREEN),
         ("8 fusion rules:\nmean, geometric,\nharmonic, max, vote,\nAUC-weighted,\nconvex weights,\nstacking", "#fbe3c2", ORANGE),
         ("Keep the committee\nwith the best MFFI\nvalidation AUC\n(no test data used)", "#f6d3c4", RED),
         ("Freeze members,\nrule and threshold\n(Youden index\non validation)", "#eeeeee", "#333333"),
         ("Evaluate on\nTest, Test-Hard,\nCeleb-DF, DF-40", "#ffffff", "#333333")]
w, gap = 2.55, 0.35
for i, (t, fc, ec) in enumerate(steps):
    x = 0.1 + i * (w + gap)
    box(ax, x, 1.1, w, 2.8, t, fc, ec=ec, fs=6.0)
    if i:
        arrow(ax, (x - gap + 0.03, 2.5), (x - 0.03, 2.5))
ax.text(8.7, 0.4, "Selection uses validation data only; repeated for every committee family and size", fontsize=6.8, ha="center")
save(fig, "fig_ens_pipeline.pdf")

# ==================================================================================================
# P1. Clean versus degraded AUC for the three regimes
# ==================================================================================================
colors = {"conf": "#8c8c8c", "ft": "#2a6f97", "rb": "#c1121f"}
labels = {"conf": "Conference (scratch / frozen)", "ft": "Fine-tuned", "rb": "Fine-tuned + robust aug."}
mk = {"xception": "o", "resnet": "s", "mobilenet": "^", "vit": "D", "clip": "P", "dino": "*"}
fig, ax = plt.subplots(figsize=(4.4, 4.2))
ax.plot([0.58, 1], [0.58, 1], ls="--", lw=0.7, color="#bbbbbb", zorder=0)
for key, name in FAM:
    f_, r_ = stats(key, "none", "finetune", True), stats(key, "none", "finetune_robust", True)
    pts = {"conf": (CONF[key][0], CONF[key][2]), "ft": (f_["test"][0], f_["hard"][0]), "rb": (r_["test"][0], r_["hard"][0])}
    for reg, (x, y) in pts.items():
        ax.scatter(x, y, marker=mk[key], s=62 if key == "dino" else 34, color=colors[reg], edgecolor="white", linewidth=0.4, zorder=3)
    ax.plot([pts[k][0] for k in colors], [pts[k][1] for k in colors], lw=0.5, color="#dddddd", zorder=1)
ax.set_xlabel("Test (clean) ROC-AUC"), ax.set_ylabel("Test-Hard (degraded) ROC-AUC")
ax.set_xlim(0.58, 0.96), ax.set_ylim(0.58, 0.90)
l1 = ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=colors[k], label=labels[k]) for k in colors], loc="upper left", frameon=False, fontsize=7)
ax.add_artist(l1)
ax.legend(handles=[plt.Line2D([], [], marker=mk[k], ls="", color="#555555", label=n) for k, n in FAM], loc="upper center", bbox_to_anchor=(0.5, -0.17),
          frameon=False, fontsize=7, ncol=3)
fig.tight_layout()
save(fig, "fig_test_vs_hard.pdf")

# ==================================================================================================
# P2. Gain of robust augmentation per family + per-seed spread
# ==================================================================================================
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1, 1.5]})
gains, errs = [], []
for f, _ in FAM:
    a = ft[(ft.family == f) & (ft["mode"] == "none") & (~ft.collapsed)].test_hard_auc
    b = rb[(rb.family == f) & (rb["mode"] == "none") & (~rb.collapsed)].test_hard_auc
    gains.append(b.mean() - a.mean())
    errs.append(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
order = np.argsort(gains)
ax = axes[0]
ax.barh([FAM[i][1] for i in order], [gains[i] for i in order], xerr=[2 * errs[i] for i in order], color=BLUE, ecolor="#333333", error_kw={"lw": 0.8, "capsize": 2})
for y, i in enumerate(order):
    ax.text(gains[i] + 2 * errs[i] + 0.004, y, f"+{gains[i]:.3f}", va="center", fontsize=7)
ax.set_xlabel("Test-Hard AUC gain of robust augmentation\n(mean difference, bars: $\\pm$2 s.e.)")
ax.set_xlim(0, 0.16)
ax = axes[1]
w = 0.32
for k, (f, n) in enumerate(FAM):
    for off, df_, col in ((-w / 2 - 0.02, ft, GREY), (w / 2 + 0.02, rb, RED)):
        v = df_[(df_.family == f) & (df_["mode"] == "none") & (~df_.collapsed)].test_hard_auc.values
        ax.scatter(k + off + np.random.default_rng(k).uniform(-0.08, 0.08, len(v)), v, s=9, color=col, alpha=0.85, zorder=3)
        ax.hlines(v.mean(), k + off - 0.16, k + off + 0.16, color="black", lw=1.2, zorder=4)
ax.set_xticks(range(len(FAM))), ax.set_xticklabels([n for _, n in FAM], rotation=25, ha="right")
ax.set_ylabel("Test-Hard AUC (one dot per seed)")
ax.scatter([], [], color=GREY, s=9, label="Fine-tuned"), ax.scatter([], [], color=RED, s=9, label="Fine-tuned + robust aug.")
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
save(fig, "fig_robust_gain.pdf")

# ==================================================================================================
# P3. The Test -> Test-Hard gap of each technique
# ==================================================================================================
g = pd.read_csv(TAB / "_gap_rows.csv")
blk_col = {"Conference": GREY, "Single models": BLUE, "Added layers": GREEN, "Ensembles": ORANGE}
fig, ax = plt.subplots(figsize=(7.0, 3.5))
n = len(g)
for i, r in g.iterrows():
    y = n - 1 - i
    c = blk_col[r.block]
    ax.plot([r.hard, r.test], [y, y], color=c, lw=2.2, alpha=0.55, zorder=1)
    ax.scatter(r.test, y, color=c, s=26, zorder=3)
    ax.scatter(r.hard, y, color=c, s=26, marker="s", zorder=3)
    ax.text(0.985, y, f"gap {r.gap:.3f}", va="center", ha="left", fontsize=6.6, color="#333333")
ax.set_yticks(range(n)), ax.set_yticklabels(list(g.label)[::-1], fontsize=6.6)
ax.set_xlim(0.58, 1.07), ax.set_xlabel("ROC-AUC  (circle: Test, square: Test-Hard)")
for k, c in blk_col.items():
    ax.scatter([], [], color=c, label=k, s=22)
ax.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=4)
save(fig, "fig_gap.pdf")

# ==================================================================================================
# P4. Progression from the published baselines
# ==================================================================================================
zc_ = lat_row("clip_zc_mag")
cfg = d[d.regime.isin(["finetune", "finetune_robust"])].groupby(["family", "mode", "regime"])
e_t, e_h = en.loc[en.Test_AUC.idxmax()], en.loc[en.Test_Hard_AUC.idxmax()]
stages = ["Best published\n(MFFI-trained)", "Conference\n(this group)", "Fine-tuned\nbest single\n(per column)", "Lateral fusion\n(CLIP+Zero-Conv)", "Ensemble\n(best per column)"]
test_v = [0.877, 0.884, float(cfg.test_clean_auc.mean().max()), zc_["test"][0], e_t.Test_AUC / 100]
hard_v = [0.720, 0.726, float(cfg.test_hard_auc.mean().max()), zc_["hard"][0], e_h.Test_Hard_AUC / 100]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
x = np.arange(len(stages))
b1 = ax.bar(x - 0.19, test_v, 0.38, color="#2a6f97", label="Test (clean)")
b2 = ax.bar(x + 0.19, hard_v, 0.38, color="#c1121f", label="Test-Hard (degraded)")
for bars in (b1, b2):
    for rct in bars:
        ax.text(rct.get_x() + rct.get_width() / 2, rct.get_height() + 0.006, f"{rct.get_height():.3f}", ha="center", fontsize=6.5)
ax.set_xticks(x), ax.set_xticklabels(stages, fontsize=7)
ax.set_ylim(0.6, 1.0), ax.set_ylabel("ROC-AUC")
ax.legend(frameon=False, loc="upper left", fontsize=7, ncol=2)
fig.tight_layout()
save(fig, "fig_progression.pdf")

# ==================================================================================================
# P5. Cross-dataset AUC (MFFI-trained): Celeb-DF and FF++
# ==================================================================================================
items = []
for fam, mode in [("dino", "none"), ("dino", "srm"), ("dino", "srm_only"), ("clip", "none"), ("clip", "srm"), ("vit", "none"), ("resnet", "none"),
                  ("resnet", "srm_only"), ("mobilenet", "none"), ("xception", "none")]:
    st = stats(fam, mode, "finetune_robust")
    items.append((f"{FAMS[fam]}\n{MODE_NAME[mode]}", st["celeb"], st["ffpp"], BLUE))
zc2, dz2 = lat_row("clip_zc_mag"), lat_row("dino_zc_hp")
mo6 = moe_stat("mobilenet", 6)
items += [("CLIP\n+Zero-Conv", zc2["celeb"], zc2["ffpp"], GREEN), ("DINOv3\n+Zero-Conv", dz2["celeb"], dz2["ffpp"], GREEN),
          ("MoE\nMobileNetV3", mo6["celeb"], mo6["ffpp"], GREEN)]
for gname, lab in (("Espacial Robusto", "Ens. spatial\nTop-2"), ("Híbrido Multidomínio", "Ens. hybrid\nTop-3"), ("Não-RGB (SRM e Frequência)", "Ens. non-RGB\nTop-3")):
    r = ens_best(gname)
    items.append((lab, (r.Celeb_Video_AUC / 100, NAN, 1), (NAN, NAN, 0), ORANGE))
fig, ax = plt.subplots(figsize=(7.0, 2.9))
for i, (lab, c, f, col) in enumerate(items):
    ax.bar(i - 0.2, c[0], 0.38, yerr=None if np.isnan(c[1]) else c[1], color=col, error_kw={"lw": 0.7, "capsize": 1.5}, label=None)
    if not np.isnan(f[0]):
        ax.bar(i + 0.2, f[0], 0.38, yerr=None if np.isnan(f[1]) else f[1], color=col, alpha=0.45, hatch="//", edgecolor="white",
               error_kw={"lw": 0.7, "capsize": 1.5})
ax.axhline(0.5, color="#bbbbbb", lw=0.6, ls="--")
ax.set_xticks(range(len(items))), ax.set_xticklabels([i[0].replace("\n", " ") for i in items], fontsize=6.0, rotation=40, ha="right")
ax.set_ylim(0.45, 0.93), ax.set_ylabel("Video-level AUC")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY, label="Celeb-DF v2 (solid)"),
                   plt.Rectangle((0, 0), 1, 1, color=GREY, alpha=0.45, hatch="//", label="FF++ c23 (hatched)"),
                   plt.Rectangle((0, 0), 1, 1, color=BLUE, label="single models"), plt.Rectangle((0, 0), 1, 1, color=GREEN, label="added layers"),
                   plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="ensembles (Celeb-DF only)")], frameon=False, fontsize=6.3, ncol=3, loc="upper left")
save(fig, "fig_cross.pdf")

# per-manipulation AUC on FF++
fig, ax = plt.subplots(figsize=(7.0, 2.4))
man = [("auc_deepfakes", "Deepfakes"), ("auc_face2face", "Face2Face"), ("auc_faceswap", "FaceSwap"), ("auc_neuraltextures", "NeuralTextures")]
sel = [("dino", "none"), ("dino", "srm"), ("clip", "none"), ("clip", "srm"), ("vit", "none"), ("resnet", "none"), ("xception", "none")]
for j, ((fam, mode), col) in enumerate(zip(sel, [BLUE, SKY, ORANGE, YELLOW, GREEN, PURPLE, GREY])):
    r = ffpp_c[(ffpp_c.family == fam) & (ffpp_c["mode"] == mode) & (ffpp_c.regime == "finetune_robust")].iloc[0]
    ax.bar(np.arange(4) + (j - 3) * 0.12, [parse_ms(r[c])[0] for c, _ in man], width=0.115, yerr=[parse_ms(r[c])[1] for c, _ in man], color=col,
           error_kw={"lw": 0.6, "capsize": 1}, label=f"{FAMS[fam]} {MODE_NAME[mode]}")
ax.set_xticks(range(4)), ax.set_xticklabels([n for _, n in man])
ax.axhline(0.5, color="#bbbbbb", lw=0.6, ls="--")
ax.set_ylim(0.4, 0.95), ax.set_ylabel("Video-level AUC")
ax.legend(frameon=False, fontsize=6.3, ncol=4, loc="upper right")
save(fig, "fig_ffpp_manip.pdf")

# ==================================================================================================
# P6. DF-40 recall per technique (all-fakes protocol)
# ==================================================================================================
models = [("dino_rgb_robust", "DINOv3\nRGB"), ("dino_srm", "DINOv3\nRGB+SRM"), ("dino_srm_only", "DINOv3\nSRM-only"), ("vit_rgb_robust", "ViT\nRGB"),
          ("resnet_rgb_robust", "ResNet-18\nRGB"), ("mobilenet_rgb_robust", "MobileNetV3\nRGB"), ("xception_rgb_robust", "Xception\nRGB"),
          ("clip_srm", "CLIP\nRGB+SRM")]
tabs = {m: tech_recall(m).set_index("technique") for m, _ in models}
ref = tabs[models[0][0]].reset_index()
order_par = ["Face swap", "Avatar / reenactment", "Editing / T2I", "GAN synthesis", "Diffusion"]
ref["po"] = ref.paradigm.map({p: i for i, p in enumerate(order_par)})
ref = ref.sort_values(["po", "technique"], key=lambda s: s.str.lower() if s.dtype == object else s)
M = np.array([[tabs[m].loc[t, "recall"] for m, _ in models] for t in ref.technique])
fig, ax = plt.subplots(figsize=(6.4, 6.0))
im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(models))), ax.set_xticklabels([n for _, n in models], fontsize=6.2)
ax.xaxis.tick_top()
ax.set_yticks(range(len(ref))), ax.set_yticklabels([f"{t}" for t in ref.technique], fontsize=6.2)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.4, color="white" if M[i, j] < 0.55 else "black")
bounds = np.cumsum([0] + [int((ref.paradigm == p).sum()) for p in order_par])
for b_ in bounds[1:-1]:
    ax.axhline(b_ - 0.5, color="white", lw=1.5)
for p, b0, b1 in zip(order_par, bounds[:-1], bounds[1:]):
    ax.text(len(models) - 0.42, (b0 + b1 - 1) / 2, {"Avatar / reenactment": "Avatar", "Editing / T2I": "Editing"}.get(p, p), rotation=-90, va="center", ha="left", fontsize=6.4, fontweight="bold")
for sp in ax.spines.values():
    sp.set_visible(False)
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.09, label="Recall at the validation threshold")
save(fig, "fig_df40_tech.pdf")

# ==================================================================================================
# P7. Recall drift of the best committees
# ==================================================================================================
rcols = [("Val_Rec", "Validation"), ("Test_Rec", "MFFI Test"), ("Test_Hard_Rec", "Test-Hard"), ("Celeb_Video_Rec", "Celeb-DF"), ("DF40_P2_Rec", "DF-40\n(fakes only)")]
best = {"Spatial robust Top-2": en[(en.Grupo == "Espacial Robusto") & (en.K == 2)].iloc[0],
        "Hybrid Top-3": en[(en.Grupo == "Híbrido Multidomínio") & (en.K == 3)].iloc[0],
        "Non-RGB Top-3": en[(en.Grupo.str.startswith("Não")) & (en.K == 3)].iloc[0]}
fig, ax = plt.subplots(figsize=(7.0, 2.5))
for j, ((nm, r), c) in enumerate(zip(best.items(), (BLUE, GREEN, PURPLE))):
    b = ax.bar(np.arange(len(rcols)) + (j - 1) * 0.27, [r[k] / 100 for k, _ in rcols], width=0.26, color=c, label=nm)
    for rct in b:
        ax.text(rct.get_x() + rct.get_width() / 2, rct.get_height() + 0.01, f"{rct.get_height():.2f}", ha="center", fontsize=6)
ax.set_xticks(range(len(rcols))), ax.set_xticklabels([n for _, n in rcols], fontsize=7)
ax.set_ylim(0, 1.3), ax.set_ylabel("Recall of the fake class")
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
save(fig, "fig_recall_drift.pdf")

# ==================================================================================================
# P8. What each added layer changes: delta against the reference model, per benchmark
# ==================================================================================================
BENCH = [("test", "Test"), ("hard", "Test-Hard"), ("celeb", "Celeb-DF"), ("ffpp", "FF++"), ("df40_micro", "DF-40\nrecall")]


def delta_row(tr: dict, ba: dict) -> list[float]:
    return [tr[k][0] - ba[k][0] if (k in tr and k in ba) else NAN for k, _ in BENCH]


def fr_stat(fam: str, mode: str) -> dict:
    s = fr[(fr.family == fam) & (fr["mode"] == mode)]
    return {"test": mstd(s.test_clean_auc), "hard": mstd(s.test_hard_auc), "celeb": mstd(s.celeb_video_auc), "ffpp": mstd(s.ffpp_video_auc),
            "df40_micro": (NAN, NAN, 0)}


def r_(fam, mode="none"):
    return stats(fam, mode, "finetune_robust")


spat, hyb = ens_stat(ens_best("Espacial Robusto")), ens_stat(ens_best("Híbrido Multidomínio"))
rowsD = [
    ("Robust augmentation, DINOv3 (vs fine-tuned)", delta_row(r_("dino"), stats("dino", "none", "finetune"))),
    ("Robust augmentation, CLIP (vs fine-tuned)", delta_row(r_("clip"), stats("clip", "none", "finetune"))),
    ("Robust augmentation, ResNet-18 (vs fine-tuned)", delta_row(r_("resnet"), stats("resnet", "none", "finetune"))),
    ("+SRM channels, DINOv3", delta_row(r_("dino", "srm"), r_("dino"))),
    ("+SRM channels, CLIP", delta_row(r_("clip", "srm"), r_("clip"))),
    ("+SRM channels, ViT-B/16", delta_row(r_("vit", "srm"), r_("vit"))),
    ("+SRM channels, Xception", delta_row(r_("xception", "srm"), r_("xception"))),
    ("SRM-only, DINOv3", delta_row(r_("dino", "srm_only"), r_("dino"))),
    ("SRM-only, ResNet-18", delta_row(r_("resnet", "srm_only"), r_("resnet"))),
    ("Early Fourier concat. (RGB+Mag), DINOv3", delta_row(fr_stat("dino", "concat"), r_("dino"))),
    ("Early Fourier concat. (RGB+Mag), CLIP", delta_row(fr_stat("clip", "concat"), r_("clip"))),
    ("Zero-Conv(Mag) on CLIP", delta_row(zc2, r_("clip"))),
    ("Zero-Conv(HP) on DINOv3", delta_row(dz2, r_("dino"))),
    ("MoE, $K{=}6$, MobileNetV3", delta_row(mo6, r_("mobilenet"))),
    ("Ensemble: spatial robust Top-2 (vs DINOv3)", delta_row(spat, r_("dino"))),
    ("Ensemble: hybrid Top-3 (vs DINOv3)", delta_row(hyb, r_("dino"))),
]
MD = np.array([r[1] for r in rowsD])
fig, ax = plt.subplots(figsize=(6.4, 4.4))
cm = plt.get_cmap("RdBu").copy()
cm.set_bad("#e6e6e6")
im = ax.imshow(np.ma.masked_invalid(MD), cmap=cm, vmin=-0.2, vmax=0.2, aspect="auto")
ax.set_xticks(range(len(BENCH))), ax.set_xticklabels([n for _, n in BENCH], fontsize=7)
ax.xaxis.tick_top()
ax.set_yticks(range(len(rowsD))), ax.set_yticklabels([r[0] for r in rowsD], fontsize=6.6)
for i in range(MD.shape[0]):
    for j in range(MD.shape[1]):
        ax.text(j, i, "n/a" if np.isnan(MD[i, j]) else f"{MD[i, j]:+.2f}", ha="center", va="center", fontsize=6.3, color="#777777" if np.isnan(MD[i, j]) else "black")
for b_ in (2.5, 6.5, 8.5, 10.5, 12.5, 13.5):
    ax.axhline(b_, color="white", lw=2)
for sp in ax.spines.values():
    sp.set_visible(False)
fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03, label="$\\Delta$ AUC (recall for DF-40) against the reference")
save(fig, "fig_delta_heat.pdf")

# ==================================================================================================
# P9. Router weights of the multi-domain MoE
# ==================================================================================================
EXPC = {"rgb": BLUE, "mag": ORANGE, "srm": GREEN, "highpass": PURPLE, "phase": SKY, "edge": RED}
EXPN = {"rgb": "RGB", "mag": "Magnitude", "srm": "SRM", "highpass": "High-pass", "phase": "Phase", "edge": "Edge"}
rt = routing[routing.split == "test_clean"].copy()
rt["fam"] = rt.modelo_id.str.extract(r"moe_(\w+?)_k")[0]
rt["k"] = rt.modelo_id.str.extract(r"_k(\d)")[0].astype(int)
rt = rt.sort_values(["fam", "k", "seed"], ascending=[False, True, True]).reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), gridspec_kw={"width_ratios": [1.7, 1]})
ax = axes[0]
for i, r in rt.iterrows():
    left = 0.0
    for e in ["rgb", "srm", "mag", "highpass", "phase", "edge"]:
        v = r[e]
        if np.isnan(v):
            continue
        ax.barh(i, v, left=left, color=EXPC[e], edgecolor="white", lw=0.4)
        if v > 0.07:
            ax.text(left + v / 2, i, f"{v:.2f}", ha="center", va="center", fontsize=5.6, color="white")
        left += v
ax.set_yticks(range(len(rt)))
ax.set_yticklabels([f"{'DINOv3' if r.fam == 'dino' else 'MobileNetV3'} K={r.k}, seed {r.seed}" for _, r in rt.iterrows()], fontsize=6.3)
ax.invert_yaxis()
ax.set_xlim(0, 1), ax.set_xlabel("Mean router weight on the clean test set")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=EXPC[e], label=EXPN[e]) for e in ["rgb", "srm", "mag", "highpass", "phase", "edge"]],
          frameon=False, fontsize=6.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
ax.set_title("Which expert the router trusts")
ax = axes[1]
sp_ = routing.groupby(["modelo_id", "seed"])[[c for c in EXPC if c in routing]].agg(lambda s: s.max() - s.min()).max(axis=1).reset_index(name="spread")
sp_["fam"] = sp_.modelo_id.str.extract(r"moe_(\w+?)_k")[0]
sp_["k"] = sp_.modelo_id.str.extract(r"_k(\d)")[0].astype(int)
for fam, c, nm in (("mobilenet", ORANGE, "MobileNetV3"), ("dino", BLUE, "DINOv3")):
    s = sp_[sp_.fam == fam]
    ax.scatter(s.k + np.where(s.seed == 42, -0.06, 0.06), s.spread, color=c, s=24, label=nm)
ax.set_xticks([3, 4, 5, 6]), ax.set_xlabel("Number of experts $K$")
ax.set_ylabel("Largest change of any expert's mean weight\nacross the five evaluation sets")
ax.set_ylim(0, 0.35)
ax.legend(frameon=False, fontsize=6.5)
ax.set_title("Shift across evaluation sets")
fig.tight_layout()
save(fig, "fig_router.pdf")

# ==================================================================================================
# Appendix figures
# ==================================================================================================
MODES_FT = ["none", "magnitude", "phase", "concat", "frequency_3", "concat_frequency"]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
for ax, metric, title in ((axes[0], "test_clean_auc", "Test (clean) AUC"), (axes[1], "test_hard_auc", "Test-Hard AUC")):
    M = np.array([[ft[(ft.family == f) & (ft["mode"] == m) & (~ft.collapsed)][metric].mean() for f, _ in FAM] for m in MODES_FT])
    im = ax.imshow(M, cmap="viridis", vmin=0.45, vmax=0.95, aspect="auto")
    ax.set_xticks(range(len(FAM))), ax.set_xticklabels([n for _, n in FAM], rotation=35, ha="right", fontsize=7)
    ax.set_yticks(range(len(MODES_FT))), ax.set_yticklabels([MODE_NAME[m] for m in MODES_FT], fontsize=7)
    ax.set_title(title)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.2, color="white" if M[i, j] < 0.72 else "black")
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="ROC-AUC")
save(fig, "fig_heat_repr.pdf")

# lateral fusion: change of the cross-dataset mean against the 5-seed backbone baseline
Bm = {f: baseline_robust(f) for f in ("clip", "dino")}
rows_l = []
for _, r in lat[lat.tier.isin([1, 2, 3])].iterrows():
    lr = lat_row(r.tag)
    cr = np.mean([lr["celeb"][0], lr["ffpp"][0]])
    rows_l.append((r, cr - cross_avg(Bm[r.family]), lr["hard"][0] - Bm[r.family]["hard"][0], lr["params_pct"]))
rows_l.sort(key=lambda t: t[1])
FUSN = {"zero_conv": "Zero-Conv", "film": "FiLM", "multibranch_zero_conv": "Multi-Branch"}
AUXN = {"fft_mag": "Mag", "fft_highpass": "HP", "fft_phase": "Phase", "srm_only": "SRM", "fourier_all_srm": "Fourier+SRM", "fft_highpass+srm_only": "HP+SRM",
        "fft_mag+fft_highpass+srm_only": "Mag+HP+SRM", "fft_mag+fft_highpass+fft_phase+srm_only": "Mag+HP+Phase+SRM"}
mkf = {"zero_conv": "o", "film": "s", "multibranch_zero_conv": "D"}
colr = {"clip": BLUE, "dino": ORANGE}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
for y, (r, dc, dh, pp) in enumerate(rows_l):
    ax.scatter(dc, y, marker=mkf[r.fusion_mode], color=colr[r.family], s=26, facecolors=colr[r.family] if r.n_seeds >= 4 else "none", linewidths=1.0)
ax.set_yticks(range(len(rows_l)))
ax.set_yticklabels([f"{'CLIP' if r.family == 'clip' else 'DINOv3'} {FUSN[r.fusion_mode]} {AUXN[r.aux_mode]}" for r, *_ in rows_l], fontsize=6.3)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("$\\Delta$ cross-dataset mean AUC vs. the backbone alone\n(filled: $\\geq4$ seeds; open: fewer)")
ax.set_title("Change in Celeb-DF / FF++ mean AUC")
ax = axes[1]
for r, dc, dh, pp in rows_l:
    ax.scatter(dh, dc, marker=mkf[r.fusion_mode], color=colr[r.family], s=26, facecolors=colr[r.family] if r.n_seeds >= 4 else "none", linewidths=1.0)
ax.axhline(0, color="black", lw=0.8), ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("$\\Delta$ Test-Hard AUC"), ax.set_ylabel("$\\Delta$ cross-dataset mean AUC")
ax.set_title("Degraded set versus transfer")
for k, v in (("Zero-Conv", "o"), ("FiLM", "s"), ("Multi-Branch", "D")):
    ax.scatter([], [], marker=v, color="#555555", s=18, label=k)
ax.scatter([], [], marker="o", color=BLUE, s=18, label="CLIP"), ax.scatter([], [], marker="o", color=ORANGE, s=18, label="DINOv3")
ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
fig.tight_layout()
save(fig, "fig_lateral_delta.pdf")

# ensembles: committee size
GROUPP = {"Espacial Robusto": ("Spatial robust", BLUE), "Espacial Convencional": ("Spatial conventional", GREY),
          "Híbrido Multidomínio": ("Hybrid", GREEN), "Não-RGB (SRM e Frequência)": ("Non-RGB", PURPLE)}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
for ax, col, title in ((axes[0], "Test_AUC", "Test (clean)"), (axes[1], "Test_Hard_AUC", "Test-Hard"), (axes[2], "Celeb_Video_AUC", "Celeb-DF (video)")):
    for gname, (nm, c) in GROUPP.items():
        s = en[en.Grupo == gname].sort_values("K")
        ax.plot(s.K, s[col] / 100, marker="o", ms=4, color=c, label=nm, lw=1.2)
    ax.set_xticks([2, 3, 4]), ax.set_xlabel("Committee size $K$"), ax.set_title(title)
axes[0].set_ylabel("ROC-AUC")
axes[0].legend(frameon=False, fontsize=6.3, loc="center right")
fig.tight_layout()
save(fig, "fig_ensemble_k.pdf")

print("figures written:", sorted(p.name for p in FIG.glob("*.pdf")))
