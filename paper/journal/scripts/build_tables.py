#!/usr/bin/env python3
"""Build every table, figure and headline number of the journal extension from ``paper/journal/data``.

Nothing in the manuscript tables is typed by hand: each ``tables/*.tex`` file is produced here from the
CSV exports of the experiment branches (``feat/moe-multidomain-scratch`` catalogue, 2026-12-08).

Protocol notes (also stated in the paper):
  * canonical seeds are {42, 123, 2024, 7, 2025}; extra seed-987 runs are ignored in the per-configuration
    statistics (they only appear as ensemble members, as recorded in the ensemble export);
  * ``mean ± std`` uses the sample standard deviation (ddof=1) over the available seeds;
  * Test-Hard is always the full 181,947-image partition (the audit removed the earlier 5k subsets).

Usage:  python scripts/build_tables.py            (from paper/journal)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA, TAB, FIG = ROOT / "data", ROOT / "tables", ROOT / "figures"
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
S5 = [42, 123, 2024, 7, 2025]

FAM = [("xception", "Xception"), ("resnet", "ResNet-18"), ("mobilenet", "MobileNetV3"),
       ("vit", "ViT-B/16"), ("clip", "CLIP ViT-B/16"), ("dino", "DINOv3")]
FAMN = dict(FAM)
MODE_NAME = {"none": "RGB", "magnitude": "Log-Magnitude", "phase": "Phase", "complex": "Complex Spectrum",
             "concat": "RGB+Mag", "frequency_3": "High-Pass Spectrum", "concat_frequency": "RGB+Freq",
             "srm": "RGB+SRM", "srm_only": "SRM-only"}

# Conference version (SIBGRAPI 2026, three seeds, Table III of the paper): RGB input, Test / Test-Hard ROC-AUC.
CONF = {"xception": (0.884, 0.0091, 0.609, 0.0196), "resnet": (0.846, 0.0201, 0.635, 0.0001),
        "mobilenet": (0.839, 0.0313, 0.594, 0.0001), "vit": (0.624, 0.0412, 0.608, 0.0273),
        "clip": (0.750, 0.0043, 0.619, 0.0006), "dino": (0.809, 0.0046, 0.726, 0.0000)}

NUM: dict[str, str] = {}  # headline numbers exported as LaTeX macros


def pm(m: float, s: float | None, bold: bool = False, nd: int = 3) -> str:
    txt = f"{m:.{nd}f}"
    if bold:
        txt = rf"\textbf{{{txt}}}"
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return txt
    return rf"{txt}{{\scriptsize$\pm${s:.{nd}f}}}"


def write(name: str, body: str) -> None:
    (TAB / name).write_text(body + "\n", encoding="utf-8")


def wrap(tabular: str, width: str = r"\linewidth") -> str:
    return rf"\resizebox{{{width}}}{{!}}{{%" + "\n" + tabular + "}"


def agg(df: pd.DataFrame, col: str) -> tuple[float, float]:
    v = df[col].dropna()
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")


# --------------------------------------------------------------------------------------------------
# 1. Fine-tuning study (316-run export)
# --------------------------------------------------------------------------------------------------
d = pd.read_csv(DATA / "benchmark_mffi_316_modelos_por_semente.csv")
d = d[d.seed.isin(S5)].copy()
d["collapsed"] = d.val_auc < 0.55  # training collapsed to a constant predictor

# ---- Table: regimes (RGB) --------------------------------------------------------------------
rows, best = [], {}
for key, _ in FAM:
    r = {"conf": CONF[key]}
    for reg in ("finetune", "finetune_robust"):
        x = d[(d.family == key) & (d["mode"] == "none") & (d.regime == reg) & (~d.collapsed)]
        r[reg] = (*agg(x, "test_clean_auc"), *agg(x, "test_hard_auc"), len(x))
    rows.append((key, r))
cols = {"c_t": [r["conf"][0] for _, r in rows], "c_h": [r["conf"][2] for _, r in rows],
        "f_t": [r["finetune"][0] for _, r in rows], "f_h": [r["finetune"][2] for _, r in rows],
        "r_t": [r["finetune_robust"][0] for _, r in rows], "r_h": [r["finetune_robust"][2] for _, r in rows]}
bmax = {k: max(v) for k, v in cols.items()}
lines = [r"\begin{tabular}{l cc cc cc cc}", r"\toprule",
         r"& \multicolumn{2}{c}{Conference (scratch / frozen)} & \multicolumn{2}{c}{Fine-tuned} & "
         r"\multicolumn{2}{c}{Fine-tuned + robust aug.} & \multicolumn{2}{c}{Gap $\Delta$ (Test$-$Hard)}\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Model & Test & Test-Hard & Test & Test-Hard & Test & Test-Hard & Fine-tuned & Robust\\", r"\midrule"]
for (key, r), i in zip(rows, range(len(rows))):
    c, f, g = r["conf"], r["finetune"], r["finetune_robust"]
    lines.append(" & ".join([
        FAMN[key],
        pm(c[0], c[1], c[0] == bmax["c_t"]), pm(c[2], c[3], c[2] == bmax["c_h"]),
        pm(f[0], f[1], f[0] == bmax["f_t"]), pm(f[2], f[3], f[2] == bmax["f_h"]),
        pm(g[0], g[1], g[0] == bmax["r_t"]), pm(g[2], g[3], g[2] == bmax["r_h"]),
        f"{f[0] - f[2]:.3f}", f"{g[0] - g[2]:.3f}"]) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_regimes.tex", wrap("\n".join(lines)))
REG = {k: r for k, r in rows}
NUM["robustDinoHard"] = f"{REG['dino']['finetune_robust'][2]:.3f}"
NUM["robustClipHard"] = f"{REG['clip']['finetune_robust'][2]:.3f}"
NUM["ftDinoTest"] = f"{REG['dino']['finetune'][0]:.3f}"
NUM["ftDinoHard"] = f"{REG['dino']['finetune'][2]:.3f}"
NUM["ftClipHard"] = f"{REG['clip']['finetune'][2]:.3f}"
NUM["robustDinoTest"] = f"{REG['dino']['finetune_robust'][0]:.3f}"
NUM["robustXceptionHard"] = f"{REG['xception']['finetune_robust'][2]:.3f}"
NUM["robustGapMin"] = f"{min(r['finetune_robust'][0] - r['finetune_robust'][2] for _, r in rows):.3f}"
NUM["robustGapMax"] = f"{max(r['finetune_robust'][0] - r['finetune_robust'][2] for _, r in rows):.3f}"

# ---- Tables: representations under conventional fine-tuning ---------------------------------------
MODES_FT = ["none", "magnitude", "phase", "complex", "concat", "frequency_3", "concat_frequency"]


def repr_table(metric: str, fname: str) -> None:
    x = d[d.regime == "finetune"]
    cell, collapsed = {}, {}
    for fam, _ in FAM:
        for m in MODES_FT:
            s = x[(x.family == fam) & (x["mode"] == m)]
            cell[(fam, m)] = agg(s, metric)
            collapsed[(fam, m)] = bool(s.collapsed.all())
    lines = [r"\begin{tabular}{l" + "c" * len(FAM) + "}", r"\toprule",
             "Representation & " + " & ".join(n for _, n in FAM) + r"\\", r"\midrule"]
    best = {fam: max(cell[(fam, m)][0] for m in MODES_FT) for fam, _ in FAM}
    for m in MODES_FT:
        cs = []
        for fam, _ in FAM:
            mu, sd = cell[(fam, m)]
            t = pm(mu, sd, mu == best[fam])
            if collapsed[(fam, m)]:
                t += r"$^{\dagger}$"
            cs.append(t)
        lines.append(MODE_NAME[m] + " & " + " & ".join(cs) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(fname, wrap("\n".join(lines)))


repr_table("test_hard_auc", "tab_repr_hard.tex")
repr_table("test_clean_auc", "tab_repr_clean.tex")
ft = d[d.regime == "finetune"]
NUM["nCollapsedRuns"] = str(int(ft.collapsed.sum()))
NUM["nFtRuns"] = str(len(ft))
hy = {fam: {m: ft[(ft.family == fam) & (ft["mode"] == m)].test_hard_auc.mean() for m in MODES_FT} for fam, _ in FAM}
NUM["ftClipConcatHard"] = f"{hy['clip']['concat']:.3f}"
NUM["ftClipRgbHard"] = f"{hy['clip']['none']:.3f}"

# ---- Table: SRM under robust training ----------------------------------------------------------------
rb = d[d.regime == "finetune_robust"]
lines = [r"\begin{tabular}{ll c cccc}", r"\toprule", r"Model & Input & $n$ & Test & Test-Hard & DF-40 (P1) & Celeb-DF (video)\\",
         r"\midrule"]
SRM_ROWS = {}
for fam, name in FAM:
    first = True
    for m in ("none", "srm", "srm_only"):
        s = rb[(rb.family == fam) & (rb["mode"] == m)]
        if s.empty:
            continue
        vals = [agg(s, c) for c in ("test_clean_auc", "test_hard_auc", "df40_p1_auc", "celeb_video_auc")]
        SRM_ROWS[(fam, m)] = vals
        lines.append(" & ".join([name if first else "", MODE_NAME[m], str(len(s))] + [pm(*v) for v in vals]) + r"\\")
        first = False
    lines.append(r"\addlinespace[1pt]")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_srm.tex", wrap("\n".join(lines)))
NUM["srmDinoHard"] = f"{SRM_ROWS[('dino', 'srm')][1][0]:.3f}"
NUM["srmDinoTest"] = f"{SRM_ROWS[('dino', 'srm')][0][0]:.3f}"
NUM["srmDinoCeleb"] = f"{SRM_ROWS[('dino', 'srm')][3][0]:.3f}"
NUM["srmDinoDF"] = f"{SRM_ROWS[('dino', 'srm')][2][0]:.3f}"
NUM["srmClipHard"] = f"{SRM_ROWS[('clip', 'srm')][1][0]:.3f}"

# --------------------------------------------------------------------------------------------------
# 2. Fourier + SRM under robust training (43-run export)
# --------------------------------------------------------------------------------------------------
fr = pd.read_csv(DATA / "benchmark_fourier_robust_por_semente.csv")
fr = fr[fr.seed.isin(S5)].copy()
fr["avg5"] = fr[["test_clean_auc", "test_hard_auc", "df40_p1_auc", "celeb_video_auc", "ffpp_video_auc"]].mean(axis=1)
FR_NAMES = {("clip", "concat"): ("CLIP", "RGB+Mag", 4), ("dino", "concat"): ("DINOv3", "RGB+Mag", 4),
            ("dino", "srm_fourier"): ("DINOv3", "RGB+SRM+Mag+HP", 7), ("resnet", "concat"): ("ResNet-18", "RGB+Mag", 4),
            ("dino", "srm_fourier_all"): ("DINOv3", "RGB+SRM+Fourier-all", 9),
            ("xception", "concat"): ("Xception", "RGB+Mag", 4),
            ("dino", "srm_only_fourier_all"): ("DINOv3", "SRM+Fourier-all (no RGB)", 6),
            ("dino", "magnitude"): ("DINOv3", "Magnitude only", 1)}
frg = fr.groupby(["family", "mode"])
lines = [r"\begin{tabular}{llc c ccccc c}", r"\toprule",
         r"Model & Input & Ch. & $n$ & Clean & Test-Hard & DF-40 & Celeb-DF & FF++ & Avg-5\\", r"\midrule"]
fr_rows = []
for (fam, mode), (nm, inp, ch) in FR_NAMES.items():
    s = frg.get_group((fam, mode))
    v = [agg(s, c) for c in ("test_clean_auc", "test_hard_auc", "df40_p1_auc", "celeb_video_auc", "ffpp_video_auc", "avg5")]
    fr_rows.append((nm, inp, ch, len(s), v))
fr_rows.sort(key=lambda r: -r[4][5][0])
bestc = [max(r[4][i][0] for r in fr_rows) for i in range(6)]
for nm, inp, ch, n, v in fr_rows:
    lines.append(" & ".join([nm, inp, str(ch), str(n)] + [pm(m, s, m == bestc[i]) for i, (m, s) in enumerate(v)]) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_fourier_robust.tex", wrap("\n".join(lines)))
NUM["fourierBestAvg"] = f"{fr_rows[0][4][5][0]:.3f}"
NUM["fourierBestHard"] = f"{bestc[1]:.3f}"
NUM["fourierMagOnlyHard"] = f"{[r for r in fr_rows if r[1] == 'Magnitude only'][0][4][1][0]:.3f}"

# --------------------------------------------------------------------------------------------------
# 3. Lateral fusion (Zero-Conv, FiLM, Multi-Branch)
# --------------------------------------------------------------------------------------------------
lat = pd.read_csv(DATA / "tabela_consolidada_fusao_lateral_5seeds.csv")
base = pd.read_csv(DATA / "resultados_fusao_lateral_e_moe.csv")
bl = base[base.grupo.str.startswith("Baseline")].set_index("modelo_id")


def b5(mid: str) -> float:
    return float(bl.loc[mid, "media_5_benchmarks"])


# 5-seed baselines (frozen-backbone checkpoints are single seed-42 models; comparing against the 5-seed mean of the
# same configuration separates the fusion effect from seed luck -- DINOv3 seed 42 is below its own 5-seed mean)
ffpp_c = pd.read_csv(DATA / "tabela_consolidada_mffi_on_ffpp_5seeds.csv")


def baseline5(fam: str):
    s_ = d[(d.family == fam) & (d["mode"] == "none") & (d.regime == "finetune_robust")]
    f_ = ffpp_c[(ffpp_c.family == fam) & (ffpp_c["mode"] == "none") & (ffpp_c.regime == "finetune_robust")]
    ff = float(f_.video_auc.iloc[0].split("±")[0])
    vals = [s_.test_clean_auc.mean() * 100, s_.test_hard_auc.mean() * 100, s_.df40_p1_auc.mean() * 100,
            s_.celeb_video_auc.mean() * 100, ff]
    return vals + [float(np.mean(vals))]


B5 = {"clip": baseline5("clip"), "dino": baseline5("dino")}
clip_base5 = B5["clip"][5]
NUM["clipBaseAvgFive"] = f"{B5['clip'][5] / 100:.3f}"
NUM["dinoBaseAvgFive"] = f"{B5['dino'][5] / 100:.3f}"
clip_rb = d[(d.family == "clip") & (d["mode"] == "none") & (d.regime == "finetune_robust")]

FUS = {"zero_conv": "Zero-Conv", "film": "FiLM", "multibranch_zero_conv": "Multi-Branch"}
AUX = {"fft_mag": "Mag", "fft_highpass": "HP", "fft_phase": "Phase", "srm_only": "SRM", "fourier_all_srm": "Fourier+SRM",
       "fft_highpass+srm_only": "HP+SRM", "fft_mag+fft_highpass+srm_only": "Mag+HP+SRM",
       "fft_mag+fft_highpass+fft_phase+srm_only": "Mag+HP+Phase+SRM"}
lines = [r"\begin{tabular}{lll c c ccccc c r}", r"\toprule",
         r"Backbone & Fusion & Side input & $n$ & $+$Params & Clean & Test-Hard & DF-40 & Celeb-DF & FF++ & Avg-5 & $\Delta$\\",
         r"\midrule"]
fwd = lat[lat.tier.isin([1, 2, 3])].copy()


def bline(label, desc, n, row):
    return (f"{label} & {desc} & --- & {n} & 0 & " + " & ".join(f"{x / 100:.3f}" for x in row[:5]) +
            f" & {row[5] / 100:.3f} & --- \\\\")


for bk, key, mid in (("DINOv3", "dino", "dino_rgb"), ("CLIP", "clip", "clip_rgb")):
    sub = fwd[fwd.family == key].sort_values("media_5_auc_mean", ascending=False)
    bm = bl.loc[mid]
    lines.append(bline(bk + r"$^{\ddagger}$", "alone (5-seed mean)", 5, B5[key]))
    lines.append(bline(bk + r"$^{\ddagger}$", "alone (the frozen seed-42 model)", 1,
                       [bm.test_auc, bm.test_hard_auc, bm.df40_auc, bm.celeb_df_video_auc, bm.ffpp_video_auc, bm.media_5_benchmarks]))
    for _, r in sub.iterrows():
        n = int(r.n_seeds)

        def f(mu, sd):
            return pm(mu / 100, (sd / 100) if n > 1 else None, nd=3)

        delta = r.media_5_auc_mean - B5[key][5]
        lines.append(" & ".join([bk, FUS[r.fusion_mode], AUX[r.aux_mode], str(n), f"{r.added_overhead_pct:.2f}\\%",
                                 f(r.clean_auc_mean, r.clean_auc_std), f(r.hard_auc_mean, r.hard_auc_std),
                                 f(r.df40_auc_mean, r.df40_auc_std), f(r.celeb_auc_mean, r.celeb_auc_std),
                                 f(r.ffpp_auc_mean, r.ffpp_auc_std), f(r.media_5_auc_mean, r.media_5_auc_std),
                                 f"{delta / 100:+.3f}"]) + r"\\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines.append(r"\end{tabular}")
write("tab_lateral.tex", wrap("\n".join(lines), r"\textwidth"))

# reverse direction (frozen SRM/Fourier backbone + RGB side branch)
rev = lat[lat.tier == 4].copy()
bmap = {"d_srm_zc_rgb": "dino_srm", "r18_srm_zc_rgb": "r18_srm", "d_hp_zc_rgb": "dino_hp", "d_mag_zc_rgb": "dino_mag",
        "d_sfall_zc_rgb": "dino_sfall"}
bname = {"dino_srm": "DINOv3 SRM-only", "r18_srm": "ResNet-18 SRM-only", "dino_hp": "DINOv3 High-Pass",
         "dino_mag": "DINOv3 Magnitude", "dino_sfall": "DINOv3 SRM+Fourier-all"}
lines = [r"\begin{tabular}{l c ccccc c}", r"\toprule",
         r"Frozen non-RGB backbone & $+$Params & Clean & Test-Hard & DF-40 & Celeb-DF & FF++ & Avg-5 (alone $\rightarrow$ $+$RGB)\\",
         r"\midrule"]
for _, r in rev.sort_values("media_5_auc_mean", ascending=False).iterrows():
    bm = bl.loc[bmap[r.tag]]
    lines.append(" & ".join([bname[bmap[r.tag]], f"{r.added_overhead_pct:.2f}\\%"] +
                            [f"{x / 100:.3f}" for x in (r.clean_auc_mean, r.hard_auc_mean, r.df40_auc_mean, r.celeb_auc_mean, r.ffpp_auc_mean)] +
                            [f"{bm.media_5_benchmarks / 100:.3f} $\\rightarrow$ {r.media_5_auc_mean / 100:.3f}"]) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_lateral_reverse.tex", wrap("\n".join(lines)))

zc = lat[lat.tag == "clip_zc_mag"].iloc[0]
fm = lat[lat.tag == "clip_fm_hp"].iloc[0]
dz = lat[lat.tag == "dino_zc_hp"].iloc[0]
NUM["zcClipHard"] = f"{zc.hard_auc_mean / 100:.3f}"
NUM["zcClipTest"] = f"{zc.clean_auc_mean / 100:.3f}"
NUM["zcClipAvg"] = f"{zc.media_5_auc_mean / 100:.3f}"
NUM["zcClipAvgStd"] = f"{zc.media_5_auc_std / 100:.3f}"
NUM["zcClipDelta"] = f"{(zc.media_5_auc_mean - B5['clip'][5]) / 100:+.3f}"
NUM["zcClipParams"] = f"{zc.added_overhead_pct:.2f}"
NUM["zcClipAdded"] = f"{zc.added_params_M:.2f}"
NUM["fmClipAvg"] = f"{fm.media_5_auc_mean / 100:.3f}"
NUM["fmClipHard"] = f"{fm.hard_auc_mean / 100:.3f}"
NUM["dinoZcHpAvg"] = f"{dz.media_5_auc_mean / 100:.3f}"
NUM["dinoZcHpDF"] = f"{dz.df40_auc_mean / 100:.3f}"
NUM["dinoBaseAvg"] = f"{b5('dino_rgb') / 100:.3f}"
NUM["dinoZcHpDelta"] = f"{(dz.media_5_auc_mean - B5['dino'][5]) / 100:+.3f}"
NUM["dinoSeedFortyTwoHard"] = f"{bl.loc['dino_rgb', 'test_hard_auc'] / 100:.3f}"
NUM["nLateralSingleSeed"] = str(int((lat.n_seeds == 1).sum()))
NUM["nLateralCfg"] = str(len(lat))

# --------------------------------------------------------------------------------------------------
# 4. Ensembles
# --------------------------------------------------------------------------------------------------
en = pd.read_csv(DATA / "benchmark_4groups_top2_top4.csv")
GROUP = {"Espacial Robusto": "Spatial, robust RGB", "Espacial Convencional": "Spatial, conventional RGB",
         "Híbrido Multidomínio": "Hybrid (RGB+SRM / RGB+Fourier)", "Não-RGB (SRM e Frequência)": "Non-RGB (SRM / frequency)"}
STRAT = {"geometric": "geometric mean", "optimal_weights": "optimal weights", "stacking": "stacking"}
MEMB = {"DINOv3 RGB": "D", "CLIP RGB": "C", "MobileNetV3 RGB": "M", "Xception RGB": "X", "ResNet-18 RGB": "R",
        "DINOv3 RGB+SRM": "D+SRM", "DINOv3 RGB+Fourier": "D+F", "CLIP RGB+SRM": "C+SRM", "ResNet-18 RGB+Fourier": "R+F",
        "ResNet-18 SRM-only": "R-SRM", "DINOv3 Fourier 3-Bandas": "D-HP", "DINOv3 SRM-only": "D-SRM", "DINOv3 Magnitude": "D-Mag"}


def members(s: str) -> str:
    parts = [p.strip() for p in s.split(" + ")]
    return ", ".join(MEMB.get(p, p) for p in parts)


lines = [r"\begin{tabular}{l c l l ccccc cc}", r"\toprule",
         r"Committee family & $K$ & Members$^{a}$ & Fusion & Test & Test-Hard & DF-40 & Celeb-DF & Hard rec.$^{b}$ & DF-40 P2 rec.$^{b}$\\", r"\midrule"]
bt = {c: en[c].max() for c in ("Test_AUC", "Test_Hard_AUC", "DF40_AUC", "Celeb_Video_AUC")}
for g, sub in en.groupby("Grupo", sort=False):
    for i, (_, r) in enumerate(sub.iterrows()):
        def b(c):
            return pm(r[c] / 100, None, abs(r[c] - bt[c]) < 1e-9)
        lines.append(" & ".join([GROUP[g] if i == 0 else "", str(r.K), members(r.Membros), STRAT[r.Estratégia], b("Test_AUC"),
                                 b("Test_Hard_AUC"), b("DF40_AUC"), b("Celeb_Video_AUC"), f"{r.Test_Hard_Rec / 100:.3f}", f"{r.DF40_P2_Rec / 100:.3f}"]) + r"\\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines.append(r"\end{tabular}")
write("tab_ensembles.tex", wrap("\n".join(lines), r"\textwidth"))
e_t = en.loc[en.Test_AUC.idxmax()]
e_h = en.loc[en.Test_Hard_AUC.idxmax()]
NUM["ensBestTest"] = f"{e_t.Test_AUC / 100:.3f}"
NUM["ensBestTestHard"] = f"{e_h.Test_Hard_AUC / 100:.3f}"
NUM["ensHybridHard"] = f"{e_t.Test_Hard_AUC / 100:.3f}"
NUM["ensSpatialTest"] = f"{e_h.Test_AUC / 100:.3f}"
NUM["ensSpatialPTwoRec"] = f"{e_h.DF40_P2_Rec / 100:.3f}"
NUM["ensHybridPTwoRec"] = f"{e_t.DF40_P2_Rec / 100:.3f}"
NUM["ensSpatialHardRec"] = f"{e_h.Test_Hard_Rec / 100:.3f}"
NUM["ensSpatialDF"] = f"{e_h.DF40_AUC / 100:.3f}"
NUM["ensHybridCeleb"] = f"{e_t.Celeb_Video_AUC / 100:.3f}"
NUM["ensNonRgbCeleb"] = f"{en[en.Grupo.str.startswith('Não')].Celeb_Video_AUC.max() / 100:.3f}"
NUM["ensNonRgbHard"] = f"{en[en.Grupo.str.startswith('Não')].Test_Hard_AUC.max() / 100:.3f}"
NUM["ensConvHard"] = f"{en[en.Grupo == 'Espacial Convencional'].Test_Hard_AUC.max() / 100:.3f}"
NUM["ensTopTwoSpatialValAuc"] = f"{e_h.Val_AUC / 100:.3f}"
# best single model (any config) for the progression figure
single_best_test = d[d.regime.isin(["finetune", "finetune_robust"])].groupby(["family", "mode", "regime"]).test_clean_auc.mean().max()
single_best_hard = d[d.regime.isin(["finetune", "finetune_robust"])].groupby(["family", "mode", "regime"]).test_hard_auc.mean().max()
NUM["singleBestTest"] = f"{single_best_test:.3f}"
NUM["singleBestHard"] = f"{single_best_hard:.3f}"

# --------------------------------------------------------------------------------------------------
# 5. Comparison with published MFFI results
# --------------------------------------------------------------------------------------------------
sota = [
    ("Xception~\\cite{miao2025mffi}", "MFFI", "0.852", "0.708", "published"),
    ("RFM~\\cite{miao2025mffi}", "MFFI", "0.849", "0.720", "published"),
    ("SRM~\\cite{miao2025mffi}", "MFFI", "0.877", "0.580", "published"),
    ("SPSL~\\cite{miao2025mffi}", "MFFI", "0.846", "0.714", "published"),
    ("DeFakerOne~\\cite{defakerone2026}$^{\\dagger}$", "12.5M multi-domain", "0.961", "n/r", "published"),
    ("Conf.\\ version: Xception, RGB (scratch)", "MFFI", "0.884", "0.609", "conf"),
    ("Conf.\\ version: DINOv3 frozen, RGB", "MFFI", "0.809", "0.726", "conf"),
    (f"DINOv3 RGB+SRM, robust fine-tuning (5 seeds)", "MFFI",
     f"{SRM_ROWS[('dino', 'srm')][0][0]:.3f}", f"{SRM_ROWS[('dino', 'srm')][1][0]:.3f}", "ours"),
    ("CLIP + Zero-Conv(Mag) (5 seeds)", "MFFI", f"{zc.clean_auc_mean / 100:.3f}", f"{zc.hard_auc_mean / 100:.3f}", "ours"),
    ("Ensemble: hybrid Top-3 (geometric mean)", "MFFI", f"\\textbf{{{e_t.Test_AUC / 100:.3f}}}", f"{e_t.Test_Hard_AUC / 100:.3f}", "ours"),
    ("Ensemble: spatial Top-2 (geometric mean)", "MFFI", f"{e_h.Test_AUC / 100:.3f}", f"\\textbf{{{e_h.Test_Hard_AUC / 100:.3f}}}", "ours"),
]
lines = [r"\begin{tabular}{l l cc}", r"\toprule", r"Method & Training data & Test & Test-Hard\\", r"\midrule"]
prev = None
for m, td, t, h, grp in sota:
    if prev and grp != prev:
        lines.append(r"\midrule")
    lines.append(f"{m} & {td} & {t} & {h}\\\\")
    prev = grp
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_sota.tex", wrap("\n".join(lines)))

# --------------------------------------------------------------------------------------------------
# 6. Cross-dataset (MFFI-trained): Celeb-DF, DF-40, FF++
# --------------------------------------------------------------------------------------------------
def first_num(s: str) -> float:
    return float(str(s).split("±")[0])


lines = [r"\begin{tabular}{llc ccc}", r"\toprule", r"Model & Input & $n$ & Celeb-DF (video) & DF-40 (P1) & FF++ c23 (video)\\", r"\midrule"]
CROSS = [("dino", "none"), ("dino", "srm"), ("clip", "none"), ("clip", "srm"), ("vit", "none"), ("resnet", "none"),
         ("mobilenet", "none"), ("xception", "none"), ("xception", "srm")]
xr = {}
for fam, mode in CROSS:
    s = rb[(rb.family == fam) & (rb["mode"] == mode)]
    f = ffpp_c[(ffpp_c.family == fam) & (ffpp_c["mode"] == mode) & (ffpp_c.regime == "finetune_robust")]
    cv, dv = agg(s, "celeb_video_auc"), agg(s, "df40_p1_auc")
    fv = first_num(f.video_auc.iloc[0]) / 100, float(str(f.video_auc.iloc[0]).split("±")[1]) / 100
    xr[(fam, mode)] = (cv, dv, fv)
for fam, mode in CROSS:
    cv, dv, fv = xr[(fam, mode)]
    lines.append(" & ".join([FAMN[fam], MODE_NAME[mode], str(len(rb[(rb.family == fam) & (rb['mode'] == mode)])),
                             pm(*cv), pm(*dv), pm(*fv)]) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_cross_mffi.tex", wrap("\n".join(lines)))
NUM["xClipDF"] = f"{xr[('clip', 'none')][1][0]:.3f}"
NUM["xClipSrmFF"] = f"{xr[('clip', 'srm')][2][0]:.3f}"
NUM["xDinoSrmCeleb"] = f"{xr[('dino', 'srm')][0][0]:.3f}"
NUM["xDinoRgbCeleb"] = f"{xr[('dino', 'none')][0][0]:.3f}"
NUM["xClipRgbFF"] = f"{xr[('clip', 'none')][2][0]:.3f}"

# Reverse direction: trained on FF++ c23
rv = pd.read_csv(DATA / "tabela_consolidada_ffpp_cross_dataset_5seeds.csv")
lines = [r"\begin{tabular}{llcc ccccc}", r"\toprule",
         r"Model & Input & $n$ & Col.$^{a}$ & FF++ test & Celeb-DF & DF-40 & MFFI Test & MFFI Test-Hard\\", r"\midrule"]
order = ["resnet", "xception", "mobilenet", "vit", "clip", "dino"]
rv["o"] = rv.family.map({k: i for i, k in enumerate(order)})
rvs = rv[rv.family != "mobilenet"].sort_values(["o", "mode"])
for _, r in rvs.iterrows():
    cells = [pm(first_num(r[c]) / 100, float(str(r[c]).split("±")[1]) / 100) for c in
             ("ffpp_test_auc", "celeb_video_auc", "df40_auc", "mffi_clean_auc", "mffi_hard_auc")]
    lines.append(" & ".join([FAMN[r.family], MODE_NAME.get(r["mode"], r["mode"]), str(int(r.n_seeds)),
                             str(int(r.n_seeds_colapsadas_treino))] + cells) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_cross_ffpp.tex", wrap("\n".join(lines), r"\textwidth"))
NUM["ffppResnetSrm"] = f"{first_num(rv[(rv.family == 'resnet') & (rv['mode'] == 'srm')].ffpp_test_auc.iloc[0]) / 100:.3f}"
NUM["ffppResnetSrmOnlyCeleb"] = f"{first_num(rv[(rv.family == 'resnet') & (rv['mode'] == 'srm_only')].celeb_video_auc.iloc[0]) / 100:.3f}"
NUM["ffppResnetNoneMffiHard"] = f"{first_num(rv[(rv.family == 'resnet') & (rv['mode'] == 'none')].mffi_hard_auc.iloc[0]) / 100:.3f}"

# --------------------------------------------------------------------------------------------------
# 7. Multi-domain mixture of experts (trained from scratch with robust augmentation)
# --------------------------------------------------------------------------------------------------
moe = base[base.grupo.str.startswith("MoE")].copy()
moe["fam"] = moe.modelo_id.str.extract(r"moe_(\w+?)_k")[0]
moe["k"] = moe.modelo_id.str.extract(r"_k(\d)")[0].astype(int)
lines = [r"\begin{tabular}{lc c ccccc c}", r"\toprule",
         r"Backbone & $K$ experts & $n$ & Clean & Test-Hard & DF-40 & Celeb-DF & FF++ & Avg-5\\", r"\midrule"]
for (fam, k), s in moe.groupby(["fam", "k"]):
    cells = [pm(s[c].mean() / 100, (s[c].std(ddof=1) / 100) if len(s) > 1 else None) for c in
             ("test_auc", "test_hard_auc", "df40_auc", "celeb_df_video_auc", "ffpp_video_auc", "media_5_benchmarks")]
    lines.append(" & ".join([{"dino": "DINOv3", "mobilenet": "MobileNetV3"}[fam], str(k), str(len(s))] + cells) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_moe.tex", wrap("\n".join(lines)))
mm = moe[moe.fam == "mobilenet"]
NUM["moeMobHardBest"] = f"{mm.groupby('k').test_hard_auc.mean().max() / 100:.3f}"
NUM["moeMobTestBest"] = f"{mm.groupby('k').test_auc.mean().max() / 100:.3f}"
NUM["moeMobAvgBest"] = f"{mm.groupby('k').media_5_benchmarks.mean().max() / 100:.3f}"
NUM["nMoeRuns"] = str(len(moe))

# --------------------------------------------------------------------------------------------------
# 8. Figures
# --------------------------------------------------------------------------------------------------
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
colors = {"conf": "#8c8c8c", "finetune": "#2a6f97", "finetune_robust": "#c1121f"}
labels = {"conf": "Conference (scratch / frozen)", "finetune": "Fine-tuned", "finetune_robust": "Fine-tuned + robust aug."}
mk = {"xception": "o", "resnet": "s", "mobilenet": "^", "vit": "D", "clip": "P", "dino": "*"}
fig, ax = plt.subplots(figsize=(4.4, 4.2))
lo = 0.58
ax.plot([lo, 1], [lo, 1], ls="--", lw=0.7, color="#bbbbbb", zorder=0)
for key, name in FAM:
    r = REG[key]
    pts = {"conf": (r["conf"][0], r["conf"][2]), "finetune": (r["finetune"][0], r["finetune"][2]),
           "finetune_robust": (r["finetune_robust"][0], r["finetune_robust"][2])}
    for reg, (x, y) in pts.items():
        ax.scatter(x, y, marker=mk[key], s=62 if key == "dino" else 34, color=colors[reg], edgecolor="white", linewidth=0.4, zorder=3)
    ax.plot([pts["conf"][0], pts["finetune"][0], pts["finetune_robust"][0]], [pts["conf"][1], pts["finetune"][1], pts["finetune_robust"][1]],
            lw=0.5, color="#dddddd", zorder=1)
ax.set_xlabel("Test (clean) ROC-AUC")
ax.set_ylabel("Test-Hard (degraded) ROC-AUC")
ax.set_xlim(0.58, 0.96)
ax.set_ylim(0.58, 0.90)
h1 = [plt.Line2D([], [], marker="o", ls="", color=colors[k], label=labels[k]) for k in colors]
h2 = [plt.Line2D([], [], marker=mk[k], ls="", color="#555555", label=n) for k, n in FAM]
l1 = ax.legend(handles=h1, loc="upper left", frameon=False, fontsize=7)
ax.add_artist(l1)
ax.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=7, ncol=3)
fig.tight_layout()
fig.savefig(FIG / "fig_test_vs_hard.pdf")
plt.close(fig)

# progression figure: published best -> conference -> single fine-tuned -> lateral fusion -> ensemble
stages = ["Best published\n(MFFI-trained)", "Conference\n(this group)", "Fine-tuned\nbest single\n(per column)", "Lateral fusion\n(CLIP+Zero-Conv)", "Ensemble\n(best per column)"]
test_v = [0.877, 0.884, float(NUM["singleBestTest"]), zc.clean_auc_mean / 100, e_t.Test_AUC / 100]
hard_v = [0.720, 0.726, float(NUM["singleBestHard"]), zc.hard_auc_mean / 100, e_h.Test_Hard_AUC / 100]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
x = np.arange(len(stages))
w = 0.38
b1 = ax.bar(x - w / 2, test_v, w, color="#2a6f97", label="Test (clean)")
b2 = ax.bar(x + w / 2, hard_v, w, color="#c1121f", label="Test-Hard (degraded)")
for bars in (b1, b2):
    for rct in bars:
        ax.text(rct.get_x() + rct.get_width() / 2, rct.get_height() + 0.006, f"{rct.get_height():.3f}", ha="center", fontsize=6.5)
ax.set_xticks(x)
ax.set_xticklabels(stages, fontsize=7)
ax.set_ylim(0.6, 1.0)
ax.set_ylabel("ROC-AUC")
ax.legend(frameon=False, loc="upper left", fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(FIG / "fig_progression.pdf")
plt.close(fig)

# --------------------------------------------------------------------------------------------------
# 9. Export numbers as macros + audit dump
# --------------------------------------------------------------------------------------------------
mac = ["% AUTO-GENERATED by scripts/build_tables.py -- do not edit by hand"]
for k, v in sorted(NUM.items()):
    mac.append(rf"\newcommand{{\num{k[0].upper() + k[1:]}}}{{{v}}}")
write("numbers.tex", "\n".join(mac))
(ROOT / "data" / "_numbers_audit.json").write_text(json.dumps(NUM, indent=1, sort_keys=True), encoding="utf-8")
print(json.dumps(NUM, indent=1, sort_keys=True))
