"""Additional figures for the journal extension (all English labels, no explainability content).

Reads the same CSV exports as build_tables.py (canonical seeds, collapsed runs handled the same way) and
the sample faces in figures/samples. Writes PDF files to figures/.

  python scripts/make_figures.py
"""
from __future__ import annotations

import io
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image, ImageEnhance, ImageFilter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG, SMP = ROOT / "data", ROOT / "figures", ROOT / "figures" / "samples"
S5 = [42, 123, 2024, 7, 2025]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif",
                     "axes.titlesize": 8.5, "axes.titleweight": "bold"})

# Okabe-Ito palette (colour-blind safe)
BLUE, ORANGE, GREEN, RED, PURPLE, SKY, YELLOW, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#7f7f7f"
FAM = [("xception", "Xception"), ("resnet", "ResNet-18"), ("mobilenet", "MobileNetV3"),
       ("vit", "ViT-B/16"), ("clip", "CLIP"), ("dino", "DINOv3")]
FAMN = dict(FAM)
MODE_NAME = {"none": "RGB", "magnitude": "Log-Mag.", "phase": "Phase", "complex": "Complex",
             "concat": "RGB+Mag", "frequency_3": "High-Pass", "concat_frequency": "RGB+Freq",
             "srm": "RGB+SRM", "srm_only": "SRM-only"}


def first(s: str) -> float:
    return float(str(s).split("±")[0])


def both(s: str) -> tuple[float, float]:
    a, b = str(s).split("±")
    return float(a), float(b)


d = pd.read_csv(DATA / "benchmark_mffi_316_modelos_por_semente.csv")
d = d[d.seed.isin(S5)].copy()
d["collapsed"] = d.val_auc < 0.55
ft, rb = d[d.regime == "finetune"], d[d.regime == "finetune_robust"]


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def load(name: str, size: int = 224) -> Image.Image:
    return Image.open(SMP / name).convert("RGB").resize((size, size), Image.LANCZOS)


# ==================================================================================================
# 1. Dataset examples (clean vs. Test-Hard pairs, external datasets)
# ==================================================================================================
cols = [("mffi_real", "MFFI Test\nreal"), ("mffi_fake", "MFFI Test\nfake"), ("mffi_hard_fake", "Same fake in\nTest-Hard"),
        ("celebdf_real", "Celeb-DF v2\nreal"), ("celebdf_fake", "Celeb-DF v2\nfake"), ("df40_real", "DF-40\nreal"),
        ("df40_fake", "DF-40\nfake")]
fig, axes = plt.subplots(3, len(cols), figsize=(7.0, 3.5))
for j, (k, title) in enumerate(cols):
    for i, idx in enumerate((1, 3, 4)):
        ax = axes[i, j]
        ax.imshow(load(f"{k}_{idx}.jpg"))
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if i == 0:
            ax.set_title(title, fontsize=7.5, pad=3)
fig.subplots_adjust(wspace=0.04, hspace=0.04)
save(fig, "fig_datasets.pdf")

# ==================================================================================================
# 2. Input representations on one real and one fake face
# ==================================================================================================
SRM_K = np.stack([
    np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 2.0,
    np.array([[0, 0, 0, 0, 0], [0, 0, -1, 0, 0], [0, -1, 4, -1, 0], [0, 0, -1, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 4.0,
    np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12.0])


def conv2(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    p = np.pad(img, 2, mode="constant")
    out = np.zeros_like(img)
    for dy in range(5):
        for dx in range(5):
            out += k[dy, dx] * p[dy:dy + img.shape[0], dx:dx + img.shape[1]]
    return out


def reps(im: Image.Image):
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    f = np.fft.fftshift(np.fft.fft2(y))
    mag = np.log1p(np.abs(f))
    mag = (mag - mag.min()) / (mag.max() - mag.min())
    phase = (np.angle(f) + np.pi) / (2 * np.pi)
    h, w = y.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2)
    hp = np.where(r > 0.15 * h, mag, 0.0)  # illustrative: low-frequency disk removed
    res = [np.clip(conv2(y, k), -3, 3) / 3 for k in SRM_K]
    gain = 0.5 / (3 * max(np.std(res), 1e-6))  # amplify for display only
    res_c = np.clip(np.stack([x * gain + 0.5 for x in res], -1), 0, 1)
    return rgb, mag, phase, hp, res_c


fig, axes = plt.subplots(2, 5, figsize=(7.0, 3.0))
heads = ["RGB", "Log-magnitude", "Phase", "High-pass spectrum\n(illustrative)", "SRM residuals\n(amplified)"]
for i, name in enumerate(("mffi_real_3.jpg", "mffi_fake_3.jpg")):
    r_ = reps(load(name))
    for j, (arr, cm) in enumerate(zip(r_, (None, "magma", "twilight", "magma", None))):
        ax = axes[i, j]
        ax.imshow(arr, cmap=cm, vmin=0 if cm else None, vmax=1 if cm else None)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if i == 0:
            ax.set_title(heads[j], fontsize=7.5, pad=3)
    axes[i, 0].set_ylabel(("Real", "Fake")[i], fontsize=8, fontweight="bold")
fig.subplots_adjust(wspace=0.03, hspace=0.03)
save(fig, "fig_representations.pdf")

# ==================================================================================================
# 3. Robust augmentation policy (each operation at an illustrative strength) and a full random draw
# ==================================================================================================
base = load("mffi_real_3.jpg", 224)


def jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def noise(img, s, seed=0):
    a = np.asarray(img, np.float32) / 255.0
    a = np.clip(a + np.random.default_rng(seed).normal(0, s, a.shape), 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8))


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


ops = [("Original", base), ("Rotation\n\u00b130\u00b0 (25\u00b0)", base.rotate(25, resample=Image.BILINEAR)),
       ("Contrast\n0.4..1.8 ($\\times0.4$)", ImageEnhance.Contrast(base).enhance(0.4)),
       ("Brightness\n0.5..1.8 ($\\times1.8$)", ImageEnhance.Brightness(base).enhance(1.8)),
       ("Sharpness\n0.2..2.0 ($\\times0.2$)", ImageEnhance.Sharpness(base).enhance(0.2)),
       ("Gaussian blur\n$\\sigma$ 0.5..2 ($\\sigma$=2)", base.filter(ImageFilter.GaussianBlur(2))),
       ("JPEG\nq 25..90 (q=25)", jpeg(base, 25)), ("Gaussian noise\n$\\sigma$ 0.01..0.08 (0.08)", noise(base, 0.08))]
rng = random.Random(3)
draws = [policy(base, rng) for _ in range(4)]
fig, axes = plt.subplots(2, 6, figsize=(7.0, 2.7))
allim = [(t, im) for t, im in ops] + [(f"Full policy\n(random draw {i + 1})", im) for i, im in enumerate(draws)]
for ax, (t, im) in zip(axes.ravel(), allim):
    ax.imshow(im)
    ax.set_title(t, fontsize=6.5, pad=2)
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.subplots_adjust(wspace=0.04, hspace=0.35)
save(fig, "fig_augmentations.pdf")

# ==================================================================================================
# 4. Lateral-fusion architecture (schematic)
# ==================================================================================================
fig, ax = plt.subplots(figsize=(7.0, 3.1))
ax.set_xlim(0, 14)
ax.set_ylim(0, 6.2)
ax.axis("off")


def box(x, y, w, h, text, fc, ec="#333333", fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None)


def arrow(p, q, color="#333333", ls="-", lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw, ls=ls))


# frozen backbone (top row)
ax.set_ylim(-1.2, 6.4)
ax.text(0.1, 6.0, "Frozen robust RGB detector (trained, not updated)", fontsize=8, fontweight="bold", color=BLUE)
box(0.1, 4.55, 1.5, 0.9, "RGB\nimage", "#ffffff")
xs = [2.3, 4.7, 7.1, 9.5]
for i, x in enumerate(xs):
    box(x, 4.55, 1.7, 0.9, f"Backbone\nstage {i + 1}", "#cfe3f3", ec=BLUE)
box(11.9, 4.55, 1.6, 0.9, "Head\n(trainable)", "#fbe3c2", ec=ORANGE)
arrow((1.6, 5.0), (2.3, 5.0))
for i in range(3):
    arrow((xs[i] + 1.7, 5.0), (xs[i + 1], 5.0))
arrow((xs[3] + 1.7, 5.0), (11.9, 5.0))
ax.text(13.65, 5.0, "real /\nfake", fontsize=7, va="center")
# side encoder (bottom row)
box(0.1, 0.85, 1.5, 1.0, "Side map $a(x)$\n(Mag, HP, SRM,\nPhase...)", "#ffffff", fs=6.3)
for i, x in enumerate(xs):
    box(x, 0.85, 1.7, 1.0, f"Side stage {i + 1}\n({[32, 64, 128, 256][i]} channels)", "#f6d3c4", ec=RED, fs=7)
arrow((1.6, 1.35), (2.3, 1.35))
for i in range(3):
    arrow((xs[i] + 1.7, 1.35), (xs[i + 1], 1.35))
ax.text(0.1, 0.35, "Trainable side encoder (about 1% of the backbone parameters)", fontsize=8, fontweight="bold", color=RED)
for i, x in enumerate(xs):
    cx = x + 0.85
    ax.add_patch(plt.Circle((cx, 3.2), 0.3, fc="#ffffff", ec="#333333", lw=1.0, zorder=3))
    ax.text(cx, 3.2, "+", ha="center", va="center", fontsize=11, zorder=4)
    arrow((cx, 1.85), (cx, 2.9), color=RED)
    arrow((cx, 3.5), (cx, 4.55), color=RED)
ax.text(11.9, 3.2, "injection\nat each stage", fontsize=7, color=RED, va="center")
ax.text(7.0, -0.55, r"Zero-Conv:  $h' = h + W\,s$,  $W$ = 1$\times$1 convolution initialised to 0          "
        r"FiLM:  $h' = (1+0.5\tanh\gamma)\,h + \beta$,  initialised as the identity", ha="center", fontsize=7)
save(fig, "fig_lateral_arch.pdf")

# ==================================================================================================
# 5. Study overview (data -> regimes -> models -> ensembles -> evaluation)
# ==================================================================================================
fig, ax = plt.subplots(figsize=(7.0, 3.1))
ax.set_xlim(0, 17.6)
ax.set_ylim(0, 6)
ax.axis("off")
F = 6.6
box(0.1, 2.3, 2.7, 1.4, "MFFI train\n524,429 images\n(val: 147,363)", "#eeeeee", bold=True, fs=F)
box(3.5, 3.5, 3.7, 1.9, "Regimes\nscratch / frozen (recap)\nfine-tuning\nrobust fine-tuning", "#cfe3f3", ec=BLUE, fs=F)
box(3.5, 0.6, 3.7, 1.9, "Representations\nRGB, Fourier variants\nSRM residuals (new)", "#d6efe6", ec=GREEN, fs=F)
box(7.9, 3.5, 3.4, 1.9, "6 model families\nXception, ResNet-18,\nMobileNetV3, ViT,\nCLIP, DINOv3", "#cfe3f3", ec=BLUE, fs=F)
box(7.9, 0.6, 3.4, 1.9, "New models\nZero-Conv / FiLM,\nmulti-branch,\nmulti-domain MoE", "#f6d3c4", ec=RED, fs=F)
box(12.0, 2.2, 2.5, 1.6, "Ensembles\n8 fusion rules,\nvalidation-only\nselection", "#fbe3c2", ec=ORANGE, fs=F)
box(15.1, 0.6, 2.4, 4.8, "Evaluation\n\nMFFI Test\nMFFI Test-Hard\nDF-40 (P1, P2)\nCeleb-DF v2\nFF++ c23\n\n5 seeds", "#ffffff", bold=True, fs=F)
arrow((2.8, 3.0), (3.5, 4.2))
arrow((2.8, 3.0), (3.5, 1.6))
arrow((7.2, 4.45), (7.9, 4.45))
arrow((7.2, 1.55), (7.9, 1.55))
arrow((11.3, 4.45), (12.0, 3.5))
arrow((11.3, 1.55), (12.0, 2.5))
arrow((14.5, 3.0), (15.1, 3.0))
arrow((11.3, 5.0), (15.1, 5.0), ls="--", lw=0.8)
ax.text(13.2, 5.15, "single models", fontsize=6.3, ha="center")
arrow((11.3, 1.0), (15.1, 1.0), ls="--", lw=0.8)
save(fig, "fig_overview.pdf")

# ==================================================================================================
# 6. Representation heat maps (conventional fine-tuning)
# ==================================================================================================
MODES_FT = ["none", "magnitude", "phase", "complex", "concat", "frequency_3", "concat_frequency"]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
for ax, metric, title, lo in ((axes[0], "test_clean_auc", "Test (clean) AUC", 0.45), (axes[1], "test_hard_auc", "Test-Hard AUC", 0.45)):
    M = np.array([[ft[(ft.family == f) & (ft["mode"] == m)][metric].mean() for f, _ in FAM] for m in MODES_FT])
    im = ax.imshow(M, cmap="viridis", vmin=lo, vmax=0.95, aspect="auto")
    ax.set_xticks(range(len(FAM)))
    ax.set_xticklabels([n for _, n in FAM], rotation=35, ha="right", fontsize=7)
    ax.set_yticks(range(len(MODES_FT)))
    ax.set_yticklabels([MODE_NAME[m] for m in MODES_FT], fontsize=7)
    ax.set_title(title)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.2, color="white" if M[i, j] < 0.72 else "black")
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="ROC-AUC")
save(fig, "fig_heat_repr.pdf")

# ==================================================================================================
# 7. Robust-augmentation gain per family + per-seed spread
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
ax.barh([FAM[i][1] for i in order], [gains[i] for i in order], xerr=[2 * errs[i] for i in order], color=BLUE, ecolor="#333333",
        error_kw={"lw": 0.8, "capsize": 2})
for y, i in enumerate(order):
    ax.text(gains[i] + 2 * errs[i] + 0.004, y, f"+{gains[i]:.3f}", va="center", fontsize=7)
ax.set_xlabel("Test-Hard AUC gain of robust augmentation\n(5-seed mean difference, bars: $\\pm$2 s.e.)")
ax.set_xlim(0, 0.16)
ax = axes[1]
w = 0.32
for k, (f, n) in enumerate(FAM):
    for off, df_, col in ((-w / 2 - 0.02, ft, GREY), (w / 2 + 0.02, rb, RED)):
        v = df_[(df_.family == f) & (df_["mode"] == "none") & (~df_.collapsed)].test_hard_auc.values
        ax.scatter(k + off + np.random.default_rng(k).uniform(-0.08, 0.08, len(v)), v, s=9, color=col, alpha=0.85, zorder=3)
        ax.hlines(v.mean(), k + off - 0.16, k + off + 0.16, color="black", lw=1.2, zorder=4)
ax.set_xticks(range(len(FAM)))
ax.set_xticklabels([n for _, n in FAM], rotation=25, ha="right")
ax.set_ylabel("Test-Hard AUC (one dot per seed)")
ax.scatter([], [], color=GREY, s=9, label="Fine-tuned")
ax.scatter([], [], color=RED, s=9, label="Fine-tuned + robust aug.")
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
save(fig, "fig_robust_gain.pdf")

# ==================================================================================================
# 8. SRM trade-off: Test-Hard versus Celeb-DF for RGB, RGB+SRM, SRM-only (robust training)
# ==================================================================================================
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
cols3 = {"none": GREY, "srm": GREEN, "srm_only": PURPLE}
for ax, metric, title in ((axes[0], "test_hard_auc", "Test-Hard AUC"), (axes[1], "celeb_video_auc", "Celeb-DF video AUC (transfer)")):
    for j, m in enumerate(("none", "srm", "srm_only")):
        mu, sd, xs_ = [], [], []
        for k, (f, _) in enumerate(FAM):
            s = rb[(rb.family == f) & (rb["mode"] == m)][metric]
            if len(s):
                mu.append(s.mean())
                sd.append(s.std(ddof=1) if len(s) > 1 else 0)
                xs_.append(k + (j - 1) * 0.27)
        ax.bar(xs_, mu, width=0.26, yerr=sd, color=cols3[m], error_kw={"lw": 0.7, "capsize": 1.5}, label=MODE_NAME[m])
    ax.set_xticks(range(len(FAM)))
    ax.set_xticklabels([n for _, n in FAM], rotation=25, ha="right")
    ax.set_ylim(0.4, 0.95 if metric == "test_hard_auc" else 0.9)
    ax.axhline(0.5, color="#bbbbbb", lw=0.6, ls="--")
    ax.set_title(title)
axes[0].legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
fig.tight_layout()
save(fig, "fig_srm_tradeoff.pdf")

# ==================================================================================================
# 9. Lateral fusion: change in Avg-5 against the 5-seed baseline, and cost
# ==================================================================================================
lat = pd.read_csv(DATA / "tabela_consolidada_fusao_lateral_5seeds.csv")
ffpp_c = pd.read_csv(DATA / "tabela_consolidada_mffi_on_ffpp_5seeds.csv")


def baseline5(fam):
    s_ = rb[(rb.family == fam) & (rb["mode"] == "none")]
    f_ = ffpp_c[(ffpp_c.family == fam) & (ffpp_c["mode"] == "none") & (ffpp_c.regime == "finetune_robust")]
    vals = [s_.test_clean_auc.mean() * 100, s_.test_hard_auc.mean() * 100, s_.df40_p1_auc.mean() * 100,
            s_.celeb_video_auc.mean() * 100, first(f_.video_auc.iloc[0])]
    return float(np.mean(vals))


B5 = {"clip": baseline5("clip"), "dino": baseline5("dino")}
FUS = {"zero_conv": "Zero-Conv", "film": "FiLM", "multibranch_zero_conv": "Multi-Branch"}
AUX = {"fft_mag": "Mag", "fft_highpass": "HP", "fft_phase": "Phase", "srm_only": "SRM", "fourier_all_srm": "Fourier+SRM",
       "fft_highpass+srm_only": "HP+SRM", "fft_mag+fft_highpass+srm_only": "Mag+HP+SRM",
       "fft_mag+fft_highpass+fft_phase+srm_only": "Mag+HP+Phase+SRM"}
fwd = lat[lat.tier.isin([1, 2, 3])].copy()
fwd["delta"] = fwd.apply(lambda r: (r.media_5_auc_mean - B5[r.family]) / 100, axis=1)
fwd = fwd.sort_values("delta")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9), gridspec_kw={"width_ratios": [1.55, 1]})
ax = axes[0]
mk = {"zero_conv": "o", "film": "s", "multibranch_zero_conv": "D"}
colr = {"clip": BLUE, "dino": ORANGE}
for y, (_, r) in enumerate(fwd.iterrows()):
    err = r.media_5_auc_std / 100 if r.n_seeds > 1 else 0
    ax.errorbar(r.delta, y, xerr=err, fmt=mk[r.fusion_mode], color=colr[r.family], ms=4.5, lw=0.9, capsize=2,
                mfc=colr[r.family] if r.n_seeds >= 4 else "white")
ax.set_yticks(range(len(fwd)))
ax.set_yticklabels([f"{'CLIP' if r.family == 'clip' else 'DINOv3'} {FUS[r.fusion_mode]} {AUX[r.aux_mode]} (n={int(r.n_seeds)})"
                    for _, r in fwd.iterrows()], fontsize=6.3)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("$\\Delta$ Avg-5 AUC vs. 5-seed backbone mean\n(filled: $\\geq4$ seeds; bars: seed std)")
ax.set_title("Change in average AUC")
ax = axes[1]
for _, r in fwd.iterrows():
    ax.scatter(r.added_overhead_pct, r.delta, marker=mk[r.fusion_mode], color=colr[r.family], s=22,
               facecolors=colr[r.family] if r.n_seeds >= 4 else "none", linewidths=1.0)
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("Added parameters (% of backbone)")
ax.set_ylabel("$\\Delta$ Avg-5 AUC")
ax.set_title("Cost versus change")
for k, v in (("Zero-Conv", "o"), ("FiLM", "s"), ("Multi-Branch", "D")):
    ax.scatter([], [], marker=v, color="#555555", s=18, label=k)
ax.scatter([], [], marker="o", color=BLUE, s=18, label="CLIP")
ax.scatter([], [], marker="o", color=ORANGE, s=18, label="DINOv3")
ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
fig.tight_layout()
save(fig, "fig_lateral_delta.pdf")

# ==================================================================================================
# 10. Cross-dataset: MFFI-trained transfer, and the two transfer directions
# ==================================================================================================
CROSS = [("dino", "none"), ("dino", "srm"), ("clip", "none"), ("clip", "srm"), ("vit", "none"), ("resnet", "none"),
         ("mobilenet", "none"), ("xception", "none"), ("xception", "srm")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
lab, vals = [], []
for fam, mode in CROSS:
    s = rb[(rb.family == fam) & (rb["mode"] == mode)]
    f_ = ffpp_c[(ffpp_c.family == fam) & (ffpp_c["mode"] == mode) & (ffpp_c.regime == "finetune_robust")]
    vals.append([s.celeb_video_auc.mean(), s.df40_p1_auc.mean(), first(f_.video_auc.iloc[0]) / 100])
    lab.append(f"{FAMN[fam]}\n{MODE_NAME[mode]}")
V = np.array(vals)
for j, (nm, col) in enumerate((("Celeb-DF (video)", BLUE), ("DF-40 P1", GREEN), ("FF++ c23 (video)", ORANGE))):
    ax.bar(np.arange(len(CROSS)) + (j - 1) * 0.27, V[:, j], width=0.26, color=col, label=nm)
ax.axhline(0.5, color="#bbbbbb", lw=0.6, ls="--")
ax.set_xticks(range(len(CROSS)))
ax.set_xticklabels(lab, fontsize=6, rotation=40, ha="right")
ax.set_ylim(0.45, 0.93)
ax.set_ylabel("AUC (MFFI-trained, robust fine-tuning)")
ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper right")
ax.set_title("Transfer of MFFI-trained models")
ax = axes[1]
rv = pd.read_csv(DATA / "tabela_consolidada_ffpp_cross_dataset_5seeds.csv")
fams = ["resnet", "xception", "vit", "clip", "dino"]
rows = []
for fam in fams:
    a = ffpp_c[(ffpp_c.family == fam) & (ffpp_c["mode"] == "none") & (ffpp_c.regime == "finetune_robust")]
    b = rv[(rv.family == fam) & (rv["mode"] == "none")]
    rows.append((FAMN[fam], first(a.video_auc.iloc[0]) / 100, first(b.mffi_clean_auc.iloc[0]) / 100, first(b.ffpp_test_auc.iloc[0]) / 100))
for y, (n, a, b, c) in enumerate(rows):
    ax.plot([b, a], [y, y], color="#cccccc", lw=2, zorder=1)
    ax.scatter(a, y, color=BLUE, s=28, zorder=3, label="MFFI $\\rightarrow$ FF++" if y == 0 else None)
    ax.scatter(b, y, color=RED, s=28, zorder=3, label="FF++ $\\rightarrow$ MFFI Test" if y == 0 else None)
    ax.scatter(c, y, color=GREY, s=22, marker="D", zorder=3, label="FF++ in-domain" if y == 0 else None)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(0.5, 1.0)
ax.set_xlabel("AUC")
ax.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
ax.set_title("Transfer is asymmetric (RGB)")
fig.tight_layout()
save(fig, "fig_cross.pdf")

# per-manipulation AUC for MFFI-trained models evaluated on FF++
fig, ax = plt.subplots(figsize=(7.0, 2.4))
man = [("auc_deepfakes", "Deepfakes"), ("auc_face2face", "Face2Face"), ("auc_faceswap", "FaceSwap"), ("auc_neuraltextures", "NeuralTextures")]
sel = [("dino", "none"), ("dino", "srm"), ("clip", "none"), ("clip", "srm"), ("vit", "none"), ("resnet", "none"), ("xception", "none")]
cc = [BLUE, SKY, ORANGE, YELLOW, GREEN, PURPLE, GREY]
for j, ((fam, mode), col) in enumerate(zip(sel, cc)):
    r = ffpp_c[(ffpp_c.family == fam) & (ffpp_c["mode"] == mode) & (ffpp_c.regime == "finetune_robust")].iloc[0]
    v = [both(r[c])[0] / 100 for c, _ in man]
    e = [both(r[c])[1] / 100 for c, _ in man]
    ax.bar(np.arange(4) + (j - 3) * 0.12, v, width=0.115, yerr=e, color=col, error_kw={"lw": 0.6, "capsize": 1},
           label=f"{FAMN[fam]} {MODE_NAME[mode]}")
ax.set_xticks(range(4))
ax.set_xticklabels([n for _, n in man])
ax.axhline(0.5, color="#bbbbbb", lw=0.6, ls="--")
ax.set_ylim(0.4, 0.95)
ax.set_ylabel("Video-level AUC")
ax.legend(frameon=False, fontsize=6.3, ncol=4, loc="upper right")
save(fig, "fig_ffpp_manip.pdf")

# ==================================================================================================
# 11. Ensembles: committee size, and the recall drift of the best committees
# ==================================================================================================
en = pd.read_csv(DATA / "benchmark_4groups_top2_top4.csv")
GROUP = {"Espacial Robusto": ("Spatial robust", BLUE), "Espacial Convencional": ("Spatial conventional", GREY),
         "Híbrido Multidomínio": ("Hybrid", GREEN), "Não-RGB (SRM e Frequência)": ("Non-RGB", PURPLE)}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
for ax, col, title in ((axes[0], "Test_AUC", "Test (clean)"), (axes[1], "Test_Hard_AUC", "Test-Hard"), (axes[2], "Celeb_Video_AUC", "Celeb-DF (video)")):
    for g, (nm, c) in GROUP.items():
        s = en[en.Grupo == g].sort_values("K")
        ax.plot(s.K, s[col] / 100, marker="o", ms=4, color=c, label=nm, lw=1.2)
    ax.set_xticks([2, 3, 4])
    ax.set_xlabel("Committee size $K$")
    ax.set_title(title)
axes[0].set_ylabel("ROC-AUC")
axes[0].legend(frameon=False, fontsize=6.3, loc="center right")
fig.tight_layout()
save(fig, "fig_ensemble_k.pdf")

rcols = [("Val_Rec", "Validation"), ("Test_Rec", "MFFI Test"), ("Test_Hard_Rec", "Test-Hard"), ("DF40_P1_Rec", "DF-40 P1"),
         ("Celeb_Video_Rec", "Celeb-DF"), ("DF40_P2_Rec", "DF-40 P2\n(fakes only)")]
best = {"Spatial robust Top-2": en[(en.Grupo == "Espacial Robusto") & (en.K == 2)].iloc[0],
        "Hybrid Top-3": en[(en.Grupo == "Híbrido Multidomínio") & (en.K == 3)].iloc[0]}
fig, ax = plt.subplots(figsize=(7.0, 2.5))
for j, ((nm, r), c) in enumerate(zip(best.items(), (BLUE, GREEN))):
    v = [r[k] / 100 for k, _ in rcols]
    b = ax.bar(np.arange(len(rcols)) + (j - 0.5) * 0.36, v, width=0.34, color=c, label=nm)
    for rct in b:
        ax.text(rct.get_x() + rct.get_width() / 2, rct.get_height() + 0.01, f"{rct.get_height():.2f}", ha="center", fontsize=6.3)
ax.set_xticks(range(len(rcols)))
ax.set_xticklabels([n for _, n in rcols], fontsize=7)
ax.set_ylim(0, 1.3)
ax.set_ylabel("Recall of the fake class")
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
save(fig, "fig_recall_drift.pdf")

# ==================================================================================================
# 12. Multi-domain MoE: number of experts
# ==================================================================================================
bs = pd.read_csv(DATA / "resultados_fusao_lateral_e_moe.csv")
moe = bs[bs.grupo.str.startswith("MoE")].copy()
moe["fam"] = moe.modelo_id.str.extract(r"moe_(\w+?)_k")[0]
moe["k"] = moe.modelo_id.str.extract(r"_k(\d)")[0].astype(int)
fig, ax = plt.subplots(figsize=(4.2, 2.6))
for fam, c, nm in (("mobilenet", ORANGE, "MobileNetV3 MoE (2 seeds)"), ("dino", BLUE, "DINOv3 MoE (1 seed)")):
    s = moe[moe.fam == fam].groupby("k").media_5_benchmarks.agg(["mean", "std"]) / 100
    ax.errorbar(s.index, s["mean"], yerr=s["std"].fillna(0), marker="o", ms=4, color=c, label=nm, capsize=2, lw=1.2)
ref = {"RGB-only fine-tuned CLIP (robust)": B5["clip"] / 100, "RGB-only fine-tuned DINOv3 (robust)": B5["dino"] / 100}
for (nm, v), ls in zip(ref.items(), ("--", ":")):
    ax.axhline(v, color="#333333", ls=ls, lw=0.9)
    ax.text(6.05, v + 0.004, nm, fontsize=6, va="bottom", ha="right")
ax.set_xlabel("Number of experts $K$")
ax.set_ylabel("Avg-5 AUC")
ax.set_ylim(0.6, 0.83)
ax.set_xticks([3, 4, 5, 6])
ax.legend(frameon=False, fontsize=6.5, loc="lower right")
save(fig, "fig_moe_k.pdf")
print("figures written:", sorted(p.name for p in FIG.glob("*.pdf")))
