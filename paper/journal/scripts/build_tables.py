#!/usr/bin/env python3
"""Build every table and headline number of the journal extension from ``paper/journal/data``.

Nothing in the manuscript tables is typed by hand: each ``tables/*.tex`` file is produced here from the CSV
exports of the experiment branches (``feat/moe-multidomain-scratch`` catalogue, 2026-12-08).  Data access and the
conventions (canonical seeds, mean/std, bare values for single runs) live in ``common.py``; figures are made by
``make_figures.py``.

Usage:  python scripts/build_tables.py            (from paper/journal)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403

NUM: dict[str, str] = {}


def write(name: str, body: str) -> None:
    (TAB / name).write_text(body + "\n", encoding="utf-8")


def wrap(tabular: str, width: str = r"\linewidth") -> str:
    return rf"\resizebox{{{width}}}{{!}}{{%" + "\n" + tabular + "}"


def f3(x: float) -> str:
    return f"{x:.3f}"


def best_flags(vals: list[float], lower: bool = False) -> list[bool]:
    ok = [v for v in vals if not np.isnan(v)]
    b = (min(ok) if lower else max(ok)) if ok else None
    return [(not np.isnan(v)) and v == b for v in vals]


# ==================================================================================================
# 1. Model by model: scratch/frozen (conference) vs fine-tuning vs robust fine-tuning (RGB input)
# ==================================================================================================
REG = {}
for key, _ in FAM:
    REG[key] = {"conf": CONF[key], "ft": stats(key, "none", "finetune", True), "rb": stats(key, "none", "finetune_robust", True)}
cols = {"c_t": [REG[k]["conf"][0] for k, _ in FAM], "c_h": [REG[k]["conf"][2] for k, _ in FAM],
        "f_t": [REG[k]["ft"]["test"][0] for k, _ in FAM], "f_h": [REG[k]["ft"]["hard"][0] for k, _ in FAM],
        "r_t": [REG[k]["rb"]["test"][0] for k, _ in FAM], "r_h": [REG[k]["rb"]["hard"][0] for k, _ in FAM]}
bmax = {k: max(v) for k, v in cols.items()}
gmin_f = min(REG[k]["ft"]["test"][0] - REG[k]["ft"]["hard"][0] for k, _ in FAM)
gmin_r = min(REG[k]["rb"]["test"][0] - REG[k]["rb"]["hard"][0] for k, _ in FAM)
lines = [r"\begin{tabular}{l cc cc cc cc}", r"\toprule",
         r"& \multicolumn{2}{c}{Conference (scratch / frozen)} & \multicolumn{2}{c}{Fine-tuned} & "
         r"\multicolumn{2}{c}{Fine-tuned + robust aug.} & \multicolumn{2}{c}{Gap (Test$-$Hard)}\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Model & Test & Test-Hard & Test & Test-Hard & Test & Test-Hard & Fine-tuned & Robust\\", r"\midrule"]
for key, _ in FAM:
    c, f, g = REG[key]["conf"], REG[key]["ft"], REG[key]["rb"]
    gf, gr = f["test"][0] - f["hard"][0], g["test"][0] - g["hard"][0]
    lines.append(" & ".join([
        FAMN[key],
        pm(c[0], c[1], c[0] == bmax["c_t"]), pm(c[2], c[3], c[2] == bmax["c_h"]),
        cell(f["test"], f["test"][0] == bmax["f_t"]), cell(f["hard"], f["hard"][0] == bmax["f_h"]),
        cell(g["test"], g["test"][0] == bmax["r_t"]), cell(g["hard"], g["hard"][0] == bmax["r_h"]),
        pm(gf, None, gf == gmin_f), pm(gr, None, gr == gmin_r)]) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_regimes.tex", wrap("\n".join(lines)))
R = REG
NUM.update({
    "robustDinoHard": f3(R["dino"]["rb"]["hard"][0]), "robustClipHard": f3(R["clip"]["rb"]["hard"][0]),
    "ftDinoTest": f3(R["dino"]["ft"]["test"][0]), "ftDinoHard": f3(R["dino"]["ft"]["hard"][0]),
    "ftClipTest": f3(R["clip"]["ft"]["test"][0]),
    "robustDinoTest": f3(R["dino"]["rb"]["test"][0]), "robustClipTest": f3(R["clip"]["rb"]["test"][0]),
    "robustXceptionHard": f3(R["xception"]["rb"]["hard"][0]),
    "ftXceptionTest": f3(R["xception"]["ft"]["test"][0]),
    "robustGapMin": f3(min(R[k]["rb"]["test"][0] - R[k]["rb"]["hard"][0] for k, _ in FAM)),
    "robustGapMax": f3(max(R[k]["rb"]["test"][0] - R[k]["rb"]["hard"][0] for k, _ in FAM)),
    "ftGapMin": f3(min(R[k]["ft"]["test"][0] - R[k]["ft"]["hard"][0] for k, _ in FAM)),
    "ftGapMax": f3(max(R[k]["ft"]["test"][0] - R[k]["ft"]["hard"][0] for k, _ in FAM)),
})
for k, _ in FAM:
    NUM[f"robustGain{k.capitalize()}"] = f"{R[k]['rb']['hard'][0] - R[k]['ft']['hard'][0]:+.3f}"

# ==================================================================================================
# 2. Appendix: representations under conventional fine-tuning (complex spectrum not tabulated)
# ==================================================================================================
MODES_FT = ["none", "magnitude", "phase", "concat", "frequency_3", "concat_frequency"]


def repr_table(metric: str, fname: str) -> None:
    c = {(fam, m): stats(fam, m, "finetune", True)[metric] for fam, _ in FAM for m in MODES_FT}
    best = {fam: max(c[(fam, m)][0] for m in MODES_FT) for fam, _ in FAM}
    lines = [r"\begin{tabular}{l" + "c" * len(FAM) + "}", r"\toprule",
             "Representation & " + " & ".join(n for _, n in FAM) + r"\\", r"\midrule"]
    for m in MODES_FT:
        lines.append(MODE_NAME[m] + " & " + " & ".join(cell(c[(fam, m)], c[(fam, m)][0] == best[fam]) for fam, _ in FAM) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(fname, wrap("\n".join(lines)))


repr_table("hard", "tab_repr_hard.tex")
repr_table("test", "tab_repr_clean.tex")

# ==================================================================================================
# 3. Appendix: SRM inputs under robust fine-tuning
# ==================================================================================================
lines = [r"\begin{tabular}{ll cccc c}", r"\toprule", r"Model & Input & Test & Test-Hard & Gap & Celeb-DF & FF++\\", r"\midrule"]
SRM = {}
for fam, name in FAM:
    first = True
    for m in ("none", "srm", "srm_only"):
        st = stats(fam, m, "finetune_robust")
        if st["n"] == 0:
            continue
        SRM[(fam, m)] = st
        gap = st["gap"]
        lines.append(" & ".join([name if first else "", MODE_NAME[m], cell(st["test"]), cell(st["hard"]),
                                 cell(gap), cell(st["celeb"]), cell(st["ffpp"])]) + r"\\")
        first = False
    lines.append(r"\addlinespace[1pt]")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_srm.tex", wrap("\n".join(lines)))
NUM.update({"srmDinoHard": f3(SRM[("dino", "srm")]["hard"][0]), "srmDinoTest": f3(SRM[("dino", "srm")]["test"][0]),
            "srmDinoCeleb": f3(SRM[("dino", "srm")]["celeb"][0]), "srmDinoFF": f3(SRM[("dino", "srm")]["ffpp"][0]),
            "srmClipHard": f3(SRM[("clip", "srm")]["hard"][0]), "srmClipFF": f3(SRM[("clip", "srm")]["ffpp"][0]),
            "xDinoRgbCeleb": f3(SRM[("dino", "none")]["celeb"][0]), "xDinoRgbFF": f3(SRM[("dino", "none")]["ffpp"][0]),
            "xClipRgbFF": f3(SRM[("clip", "none")]["ffpp"][0]), "xClipRgbCeleb": f3(SRM[("clip", "none")]["celeb"][0])})

# ==================================================================================================
# 4. Appendix: Fourier and combined inputs under robust fine-tuning (early concatenation)
# ==================================================================================================
fr["cross"] = fr[["celeb_video_auc", "ffpp_video_auc"]].mean(axis=1)
FR_NAMES = {("clip", "concat"): ("CLIP", "RGB+Mag", 4), ("dino", "concat"): ("DINOv3", "RGB+Mag", 4),
            ("dino", "srm_fourier"): ("DINOv3", "RGB+SRM+Mag+HP", 7), ("resnet", "concat"): ("ResNet-18", "RGB+Mag", 4),
            ("dino", "srm_fourier_all"): ("DINOv3", "RGB+SRM+Fourier-all", 9), ("xception", "concat"): ("Xception", "RGB+Mag", 4),
            ("dino", "srm_only_fourier_all"): ("DINOv3", "SRM+Fourier-all (no RGB)", 6), ("dino", "magnitude"): ("DINOv3", "Magnitude only", 1)}
frg = fr.groupby(["family", "mode"])
rows_fr = []
for (fam, mode), (nm, inp, ch) in FR_NAMES.items():
    s = frg.get_group((fam, mode))
    v = [mstd(s[c]) for c in ("test_clean_auc", "test_hard_auc", "celeb_video_auc", "ffpp_video_auc", "cross")]
    rows_fr.append((nm, inp, ch, v, False))
for fam in ("clip", "dino"):
    st = baseline_robust(fam)
    rows_fr.append((FAMS[fam] if fam == "clip" else "DINOv3", "RGB (reference)", 3,
                    [st["test"], st["hard"], st["celeb"], st["ffpp"], (cross_avg(st), NAN, 5)], True))
rows_fr.sort(key=lambda r: (-r[3][1][0]))
bestc = [max(r[3][i][0] for r in rows_fr if not r[4]) for i in range(5)]
lines = [r"\begin{tabular}{llc ccccc}", r"\toprule", r"Model & Input & Ch. & Test & Test-Hard & Celeb-DF & FF++ & Cross mean\\", r"\midrule"]
for nm, inp, ch, v, ref in rows_fr:
    lines.append(" & ".join([nm, inp, str(ch)] + [cell(t, (not ref) and t[0] == bestc[i]) for i, t in enumerate(v)]) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_fourier_robust.tex", wrap("\n".join(lines)))
frd = {(r[0], r[1]): r[3] for r in rows_fr}
NUM["fourierBestHard"] = f3(max(r[3][1][0] for r in rows_fr if not r[4]))
NUM["fourierBestCross"] = f3(max(r[3][4][0] for r in rows_fr if not r[4]))
NUM["fourierAllNineCross"] = f3(frd[("DINOv3", "RGB+SRM+Fourier-all")][4][0])

# ==================================================================================================
# 5. Lateral fusion (appendix table) and cross means
# ==================================================================================================
B = {"clip": baseline_robust("clip"), "dino": baseline_robust("dino")}
for k in B:
    B[k]["cross"] = cross_avg(B[k])
NUM.update({"clipBaseCross": f3(B["clip"]["cross"]), "dinoBaseCross": f3(B["dino"]["cross"]),
            "clipBaseHard": f3(B["clip"]["hard"][0]), "dinoBaseHard": f3(B["dino"]["hard"][0])})
FUS = {"zero_conv": "Zero-Conv", "film": "FiLM", "multibranch_zero_conv": "Multi-Branch"}
AUX = {"fft_mag": "Mag", "fft_highpass": "HP", "fft_phase": "Phase", "srm_only": "SRM", "fourier_all_srm": "Fourier+SRM",
       "fft_highpass+srm_only": "HP+SRM", "fft_mag+fft_highpass+srm_only": "Mag+HP+SRM",
       "fft_mag+fft_highpass+fft_phase+srm_only": "Mag+HP+Phase+SRM"}
lines = [r"\begin{tabular}{lll c cccc cc}", r"\toprule",
         r"Backbone & Fusion & Side input & $+$Params & Test & Test-Hard & Celeb-DF & FF++ & $\Delta$Hard & $\Delta$Cross\\", r"\midrule"]
fwd = lat[lat.tier.isin([1, 2, 3])]
LAT = {}
for bk, key in (("DINOv3", "dino"), ("CLIP", "clip")):
    b = B[key]
    lines.append(" & ".join([bk, "alone (5 seeds)", "---", "0", cell(b["test"]), cell(b["hard"]), cell(b["celeb"]), cell(b["ffpp"]), "---", "---"]) + r"\\")
    for _, r in fwd[fwd.family == key].sort_values("media_5_auc_mean", ascending=False).iterrows():
        lr = lat_row(r.tag)
        cr = np.mean([lr["celeb"][0], lr["ffpp"][0]])
        dh, dc = lr["hard"][0] - b["hard"][0], cr - b["cross"]
        LAT[r.tag] = {**lr, "dh": dh, "dc": dc, "cross": cr, "family": key}
        lines.append(" & ".join([bk, FUS[r.fusion_mode], AUX[r.aux_mode], f"{r.added_overhead_pct:.2f}\\%", cell(lr["test"]), cell(lr["hard"]),
                                 cell(lr["celeb"]), cell(lr["ffpp"]), f"{dh:+.3f}", f"{dc:+.3f}"]) + r"\\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines.append(r"\end{tabular}")
write("tab_lateral.tex", wrap("\n".join(lines), r"\textwidth"))

rev = lat[lat.tier == 4]
bl = lat_runs[lat_runs.grupo.str.startswith("Baseline")].set_index("modelo_id")
bmap = {"d_srm_zc_rgb": "dino_srm", "r18_srm_zc_rgb": "r18_srm", "d_hp_zc_rgb": "dino_hp", "d_mag_zc_rgb": "dino_mag", "d_sfall_zc_rgb": "dino_sfall"}
bname = {"dino_srm": "DINOv3 SRM-only", "r18_srm": "ResNet-18 SRM-only", "dino_hp": "DINOv3 High-Pass",
         "dino_mag": "DINOv3 Magnitude", "dino_sfall": "DINOv3 SRM+Fourier-all"}
lines = [r"\begin{tabular}{l c cccc cc}", r"\toprule",
         r"Frozen non-RGB backbone & $+$Params & Test & Test-Hard & Celeb-DF & FF++ & Cross mean (alone) & Cross mean ($+$RGB)\\", r"\midrule"]
REVD = {}
for _, r in rev.sort_values("media_5_auc_mean", ascending=False).iterrows():
    b = bl.loc[bmap[r.tag]]
    c0 = np.nanmean([b.celeb_df_video_auc, b.ffpp_video_auc]) / 100
    c1 = np.mean([r.celeb_auc_mean, r.ffpp_auc_mean]) / 100
    REVD[bmap[r.tag]] = (c0, c1)
    lines.append(" & ".join([bname[bmap[r.tag]], f"{r.added_overhead_pct:.2f}\\%"] +
                            [f3(x / 100) for x in (r.clean_auc_mean, r.hard_auc_mean, r.celeb_auc_mean, r.ffpp_auc_mean)] +
                            [f3(c0), f3(c1)]) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_lateral_reverse.tex", wrap("\n".join(lines)))

zc, fm, dz = LAT["clip_zc_mag"], LAT["clip_fm_hp"], LAT["dino_zc_hp"]
NUM.update({"zcClipHard": f3(zc["hard"][0]), "zcClipTest": f3(zc["test"][0]), "zcClipCelebV": f3(zc["celeb"][0]),
            "zcClipFFv": f3(zc["ffpp"][0]), "zcClipCross": f3(zc["cross"]), "zcClipCrossStd": f3(float(lat[lat.tag == "clip_zc_mag"].media_5_auc_std.iloc[0]) / 100),
            "zcClipDH": f"{zc['dh']:+.3f}", "zcClipDC": f"{zc['dc']:+.3f}", "zcClipParams": f"{zc['params_pct']:.2f}", "zcClipAdded": f"{zc['params_M']:.2f}",
            "zcClipN": str(zc["n"]), "fmClipDC": f"{fm['dc']:+.3f}", "dinoZcHpDC": f"{dz['dc']:+.3f}", "dinoZcHpDH": f"{dz['dh']:+.3f}",
            "latDinoDCmin": f"{min(v['dc'] for v in LAT.values() if v['family'] == 'dino'):+.3f}",
            "latDinoDCmax": f"{max(v['dc'] for v in LAT.values() if v['family'] == 'dino'):+.3f}",
            "latClipDCmin": f"{min(v['dc'] for v in LAT.values() if v['family'] == 'clip'):+.3f}",
            "latClipDCmax": f"{max(v['dc'] for v in LAT.values() if v['family'] == 'clip'):+.3f}"})

# ==================================================================================================
# 6. Ensembles (compact)
# ==================================================================================================
STRAT = {"geometric": "geometric mean", "optimal_weights": "optimal weights", "stacking": "stacking"}
MEMB = {"DINOv3 RGB": "D", "CLIP RGB": "C", "MobileNetV3 RGB": "M", "Xception RGB": "X", "ResNet-18 RGB": "R",
        "DINOv3 RGB+SRM": "D+SRM", "DINOv3 RGB+Fourier": "D+F", "CLIP RGB+SRM": "C+SRM", "ResNet-18 RGB+Fourier": "R+F",
        "ResNet-18 SRM-only": "R-SRM", "DINOv3 Fourier 3-Bandas": "D-HP", "DINOv3 SRM-only": "D-SRM", "DINOv3 Magnitude": "D-Mag"}


def members(s: str) -> str:
    return ", ".join(MEMB.get(p.strip(), p.strip()) for p in s.split(" + "))


en = en.copy()
en["gap"] = (en.Test_AUC - en.Test_Hard_AUC) / 100
bt = {c: en[c].max() for c in ("Test_AUC", "Test_Hard_AUC", "Celeb_Video_AUC", "Test_Hard_Rec", "DF40_P2_Rec")}
lines = [r"\begin{tabular}{l c l l cccc cc}", r"\toprule",
         r"Committee family & $K$ & Members$^{a}$ & Fusion & Test & Test-Hard & Gap & Celeb-DF & Hard rec.$^{b}$ & DF-40 rec.$^{b}$\\", r"\midrule"]
for g, sub in en.groupby("Grupo", sort=False):
    for i, (_, r) in enumerate(sub.iterrows()):
        def b(c, div=100):
            return pm(r[c] / div, None, abs(r[c] - bt[c]) < 1e-9, 3)
        lines.append(" & ".join([GROUP_EN[g] if i == 0 else "", str(r.K), members(r.Membros), STRAT[r.Estratégia], b("Test_AUC"),
                                 b("Test_Hard_AUC"), f3(r.gap), b("Celeb_Video_AUC"), b("Test_Hard_Rec"), b("DF40_P2_Rec")]) + r"\\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines.append(r"\end{tabular}")
write("tab_ensembles.tex", wrap("\n".join(lines), r"\textwidth"))
e_t, e_h = en.loc[en.Test_AUC.idxmax()], en.loc[en.Test_Hard_AUC.idxmax()]
nr = en[en.Grupo.str.startswith("Não")]
hy = en[en.Grupo == "Híbrido Multidomínio"]
sp = en[en.Grupo == "Espacial Robusto"]
cv = en[en.Grupo == "Espacial Convencional"]
NUM.update({
    "ensBestTest": f3(e_t.Test_AUC / 100), "ensBestTestHard": f3(e_h.Test_Hard_AUC / 100),
    "ensHybridHard": f3(e_t.Test_Hard_AUC / 100), "ensSpatialTest": f3(e_h.Test_AUC / 100),
    "ensSpatialPTwoRec": f3(e_h.DF40_P2_Rec / 100), "ensHybridPTwoRec": f3(e_t.DF40_P2_Rec / 100),
    "ensSpatialHardRec": f3(e_h.Test_Hard_Rec / 100), "ensHybridHardRec": f3(e_t.Test_Hard_Rec / 100),
    "ensHybridCeleb": f3(e_t.Celeb_Video_AUC / 100), "ensSpatialCeleb": f3(e_h.Celeb_Video_AUC / 100),
    "ensNonRgbCeleb": f3(nr.Celeb_Video_AUC.max() / 100), "ensNonRgbHard": f3(nr.Test_Hard_AUC.max() / 100),
    "ensConvHard": f3(cv.Test_Hard_AUC.max() / 100), "ensConvTest": f3(cv.loc[cv.Test_Hard_AUC.idxmax()].Test_AUC / 100),
    "ensTopTwoSpatialValAuc": f3(e_h.Val_AUC / 100),
    "ensSpatialGap": f3((e_h.Test_AUC - e_h.Test_Hard_AUC) / 100), "ensHybridGap": f3((e_t.Test_AUC - e_t.Test_Hard_AUC) / 100),
    "ensBestGap": f3(en.gap.min()), "ensMaxPTwoRec": f3(en.DF40_P2_Rec.max() / 100),
    "ensSpatialK3Hard": f3(sp[sp.K == 3].Test_Hard_AUC.iloc[0] / 100), "ensConvK3Hard": f3(cv[cv.K == 3].Test_Hard_AUC.iloc[0] / 100),
    "ensHybridK2Hard": f3(hy[hy.K == 2].Test_Hard_AUC.iloc[0] / 100), "ensHybridK3Hard": f3(hy[hy.K == 3].Test_Hard_AUC.iloc[0] / 100),
})
single_cfg = d[d.regime.isin(["finetune", "finetune_robust"])].groupby(["family", "mode", "regime"])
NUM["singleBestTest"] = f3(single_cfg.test_clean_auc.mean().max())
NUM["singleBestHard"] = f3(single_cfg.test_hard_auc.mean().max())

# ==================================================================================================
# 7. Gap table: how much each technique loses between Test and Test-Hard
# ==================================================================================================
GAPROWS = []  # (block, label, stat dict)


def add(block, label, st):
    GAPROWS.append((block, label, st))


add("Conference", "Xception RGB (scratch)", {"test": (CONF["xception"][0], CONF["xception"][1], 3), "hard": (CONF["xception"][2], CONF["xception"][3], 3)})
add("Conference", "DINOv3 RGB (frozen)", {"test": (CONF["dino"][0], CONF["dino"][1], 3), "hard": (CONF["dino"][2], CONF["dino"][3], 3)})
add("Single models", "DINOv3 RGB, fine-tuned", REG["dino"]["ft"])
add("Single models", "DINOv3 RGB, fine-tuned + robust aug.", REG["dino"]["rb"])
add("Single models", "CLIP RGB, fine-tuned + robust aug.", REG["clip"]["rb"])
add("Single models", "DINOv3 RGB+SRM, robust", SRM[("dino", "srm")])
add("Added layers", "CLIP + Zero-Conv(Mag)", LAT["clip_zc_mag"])
add("Added layers", "DINOv3 + Zero-Conv(HP)", LAT["dino_zc_hp"])
mo = moe_stat("mobilenet", 6)
add("Added layers", "MoE MobileNetV3, $K{=}6$", mo)
for g in ("Espacial Convencional", "Espacial Robusto", "Híbrido Multidomínio", "Não-RGB (SRM e Frequência)"):
    r = ens_best(g)
    add("Ensembles", f"{GROUP_EN[g]}, Top-{int(r.K)}", ens_stat(r))
gaps = [st["test"][0] - st["hard"][0] for _, _, st in GAPROWS]
tests = [st["test"][0] for _, _, st in GAPROWS]
hards = [st["hard"][0] for _, _, st in GAPROWS]
bg, bt_, bh = best_flags(gaps, True), best_flags(tests), best_flags(hards)
lines = [r"\begin{tabular}{l l ccc}", r"\toprule", r"Group & Model & Test & Test-Hard & Gap\\", r"\midrule"]
prev = None
for i, (blk, lab, st) in enumerate(GAPROWS):
    if prev and blk != prev:
        lines.append(r"\midrule")
    lines.append(" & ".join([blk if blk != prev else "", lab, cell(st["test"], bt_[i]), cell(st["hard"], bh[i]), pm(gaps[i], None, bg[i])]) + r"\\")
    prev = blk
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_gap.tex", wrap("\n".join(lines)))
pd.DataFrame([{"block": b_, "label": l_, "test": st["test"][0], "hard": st["hard"][0], "gap": g_}
              for (b_, l_, st), g_ in zip(GAPROWS, gaps)]).to_csv(TAB / "_gap_rows.csv", index=False)
NUM["gapConfDino"] = f3(gaps[1]); NUM["gapConfXcep"] = f3(gaps[0])
NUM["gapDinoFt"] = f3(gaps[2]); NUM["gapDinoRb"] = f3(gaps[3]); NUM["gapDinoSrm"] = f3(gaps[5]); NUM["gapClipZc"] = f3(gaps[6])
NUM["gapMoe"] = f3(gaps[8])

# ==================================================================================================
# 8. Published baselines and the conference version
# ==================================================================================================
sota = [
    ("Xception~\\cite{miao2025mffi}", "MFFI", "0.852", "0.708", "published"),
    ("RFM~\\cite{miao2025mffi}", "MFFI", "0.849", "0.720", "published"),
    ("SRM~\\cite{miao2025mffi}", "MFFI", "0.877", "0.580", "published"),
    ("SPSL~\\cite{miao2025mffi}", "MFFI", "0.846", "0.714", "published"),
    ("DeFakerOne~\\cite{defakerone2026}$^{\\dagger}$", "12.5M multi-domain", "0.961", "n/r", "published"),
    ("Conf.\\ version: Xception, RGB (scratch)", "MFFI", "0.884", "0.609", "conf"),
    ("Conf.\\ version: DINOv3 frozen, RGB", "MFFI", "0.809", "0.726", "conf"),
    ("DINOv3 RGB+SRM, robust fine-tuning", "MFFI", f3(SRM[("dino", "srm")]["test"][0]), f3(SRM[("dino", "srm")]["hard"][0]), "ours"),
    ("CLIP + Zero-Conv(Mag)", "MFFI", f3(zc["test"][0]), f3(zc["hard"][0]), "ours"),
    ("Ensemble: hybrid Top-3 (geometric mean)", "MFFI", f"\\textbf{{{e_t.Test_AUC / 100:.3f}}}", f3(e_t.Test_Hard_AUC / 100), "ours"),
    ("Ensemble: spatial Top-2 (geometric mean)", "MFFI", f3(e_h.Test_AUC / 100), f"\\textbf{{{e_h.Test_Hard_AUC / 100:.3f}}}", "ours"),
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

# ==================================================================================================
# 9. Cross-dataset (MFFI-trained): Celeb-DF and FF++ AUC
# ==================================================================================================
CROSS_SINGLE = [("dino", "none"), ("dino", "srm"), ("dino", "srm_only"), ("clip", "none"), ("clip", "srm"), ("vit", "none"), ("vit", "srm"),
                ("resnet", "none"), ("resnet", "srm_only"), ("mobilenet", "none"), ("xception", "none"), ("xception", "srm")]
XR = {}
lines = [r"\begin{tabular}{l l ccc}", r"\toprule", r"Group & Model (input) & Celeb-DF (video) & FF++ c23 (video) & Mean\\", r"\midrule"]
rows_x = []
for fam, mode in CROSS_SINGLE:
    st = stats(fam, mode, "finetune_robust")
    rows_x.append(("Single models, robust fine-tuning", f"{FAMS[fam]} ({MODE_NAME[mode]})", st["celeb"], st["ffpp"], cross_avg(st)))
    XR[(fam, mode)] = st
for tag, lab in (("clip_zc_mag", "CLIP + Zero-Conv(Mag)"), ("dino_zc_hp", "DINOv3 + Zero-Conv(HP)")):
    rows_x.append(("Added layers", lab, LAT[tag]["celeb"], LAT[tag]["ffpp"], LAT[tag]["cross"]))
mo6 = moe_stat("mobilenet", 6)
rows_x.append(("Added layers", "MoE MobileNetV3, $K{=}6$", mo6["celeb"], mo6["ffpp"], float(np.mean([mo6["celeb"][0], mo6["ffpp"][0]]))))
for g in ("Espacial Robusto", "Híbrido Multidomínio", "Não-RGB (SRM e Frequência)"):
    r = ens_best(g)
    rows_x.append(("Ensembles (FF++ not evaluated)", f"{GROUP_EN[g]}, Top-{int(r.K)}", (r.Celeb_Video_AUC / 100, NAN, 1), (NAN, NAN, 0), NAN))
bc = best_flags([r[2][0] for r in rows_x])
bf = best_flags([r[3][0] for r in rows_x])
bm = best_flags([r[4] for r in rows_x])
prev = None
for i, (blk, lab, c, f, m) in enumerate(rows_x):
    if prev and blk != prev:
        lines.append(r"\midrule")
    lines.append(" & ".join([blk if blk != prev else "", lab, cell(c, bc[i]), cell(f, bf[i]), pm(m, None, bm[i])]) + r"\\")
    prev = blk
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_cross.tex", wrap("\n".join(lines)))
NUM.update({"xBestCeleb": f3(max(r[2][0] for r in rows_x)), "xBestFF": f3(max(r[3][0] for r in rows_x if not np.isnan(r[3][0]))),
            "xDinoSrmCeleb": f3(XR[("dino", "srm")]["celeb"][0]), "xClipSrmFF": f3(XR[("clip", "srm")]["ffpp"][0]),
            "xDinoSrmCeleb": f3(XR[("dino", "srm")]["celeb"][0]),
            "xCelebMin": f3(min(r[2][0] for r in rows_x[:12])), "xCelebMax": f3(max(r[2][0] for r in rows_x[:12])),
            "xFFMin": f3(min(r[3][0] for r in rows_x[:12])), "xFFMax": f3(max(r[3][0] for r in rows_x[:12])),
            "xSrmOnlyDinoCeleb": f3(XR[("dino", "srm_only")]["celeb"][0]), "xSrmOnlyResnetCeleb": f3(XR[("resnet", "srm_only")]["celeb"][0])})

# ==================================================================================================
# 10. DF-40 recall (official P2 protocol: 650,549 fakes, validation threshold)
# ==================================================================================================
DF_ROWS = []
for fam, mode in [("dino", "none"), ("clip", "none"), ("vit", "none"), ("resnet", "none"), ("mobilenet", "none"), ("xception", "none"),
                  ("dino", "srm"), ("clip", "srm"), ("vit", "srm"), ("mobilenet", "srm"), ("xception", "srm"),
                  ("dino", "srm_only"), ("resnet", "srm_only"), ("xception", "srm_only")]:
    st = stats(fam, mode, "finetune_robust")
    DF_ROWS.append(("Single models, robust fine-tuning", f"{FAMS[fam]} ({MODE_NAME[mode]})", st["df40_micro"], st["df40_macro"]))
for g in ("Espacial Robusto", "Híbrido Multidomínio", "Não-RGB (SRM e Frequência)"):
    r = ens_best(g)
    DF_ROWS.append(("Ensembles", f"{GROUP_EN[g]}, Top-{int(r.K)}", (r.DF40_P2_Rec / 100, NAN, 1), (NAN, NAN, 0)))
bi = best_flags([r[2][0] for r in DF_ROWS])
ba = best_flags([r[3][0] for r in DF_ROWS])
lines = [r"\begin{tabular}{l l cc}", r"\toprule", r"Group & Model (input) & Recall, all fakes (micro) & Recall, mean over 24 techniques (macro)\\", r"\midrule"]
prev = None
for i, (blk, lab, mi, ma) in enumerate(DF_ROWS):
    if prev and blk != prev:
        lines.append(r"\midrule")
    lines.append(" & ".join([blk if blk != prev else "", lab, cell(mi, bi[i]), cell(ma, ba[i])]) + r"\\")
    prev = blk
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_df40.tex", wrap("\n".join(lines)))
NUM.update({"dfMicroMin": f3(min(r[2][0] for r in DF_ROWS[:14])), "dfMicroMax": f3(max(r[2][0] for r in DF_ROWS[:14])),
            "dfBestSingleMicro": f3(max(r[2][0] for r in DF_ROWS[:14])),
            "dfDinoRgbMicro": f3(stats("dino", "none", "finetune_robust")["df40_micro"][0]),
            "dfDinoSrmMicro": f3(stats("dino", "srm", "finetune_robust")["df40_micro"][0]),
            "dfXceptionMicro": f3(stats("xception", "none", "finetune_robust")["df40_micro"][0])})

# ==================================================================================================
# 11. Recall across partitions at the validation-chosen threshold
# ==================================================================================================
RC = []
for fam, mode, lab in [("dino", "none", "DINOv3 RGB"), ("clip", "none", "CLIP RGB"), ("dino", "srm", "DINOv3 RGB+SRM"),
                       ("vit", "none", "ViT-B/16 RGB"), ("resnet", "none", "ResNet-18 RGB"), ("mobilenet", "none", "MobileNetV3 RGB"),
                       ("xception", "none", "Xception RGB")]:
    st = stats(fam, mode, "finetune_robust")
    RC.append(("Single models, robust", lab, st))
for g in ("Espacial Robusto", "Híbrido Multidomínio", "Não-RGB (SRM e Frequência)"):
    r = ens_best(g)
    RC.append(("Ensembles", f"{GROUP_EN[g]}, Top-{int(r.K)}", ens_stat(r)))
lines = [r"\begin{tabular}{l l ccccc cc c}", r"\toprule",
         r"& & \multicolumn{3}{c}{Recall (fake class)} & \multicolumn{2}{c}{Celeb-DF} & \multicolumn{2}{c}{Hard / DF-40}\\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Group & Model & Validation & Test & Test-Hard & Recall & Specificity & Test-Hard specificity & DF-40 recall\\", r"\midrule"]
prev = None
for blk, lab, st in RC:
    if prev and blk != prev:
        lines.append(r"\midrule")
    lines.append(" & ".join([blk if blk != prev else "", lab, *[pm(st[k][0], None, nd=2) for k in ("val_rec", "test_rec", "hard_rec", "celeb_rec", "celeb_spec", "hard_spec", "df40_micro")]]) + r"\\")
    prev = blk
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_recall.tex", wrap("\n".join(lines)))
NUM["recDinoVal"] = f3(RC[0][2]["val_rec"][0]); NUM["recDinoTest"] = f3(RC[0][2]["test_rec"][0])
NUM["recDinoHard"] = f3(RC[0][2]["hard_rec"][0]); NUM["recDinoCeleb"] = f3(RC[0][2]["celeb_rec"][0])

# ==================================================================================================
# 12. Appendix: multi-domain MoE
# ==================================================================================================
lines = [r"\begin{tabular}{lc cccc}", r"\toprule", r"Backbone & $K$ experts & Test & Test-Hard & Celeb-DF & FF++\\", r"\midrule"]
for (fam, k), _ in moe.groupby(["fam", "k"]):
    st = moe_stat(fam, k)
    lines.append(" & ".join([{"dino": "DINOv3", "mobilenet": "MobileNetV3"}[fam], str(k), cell(st["test"]), cell(st["hard"]), cell(st["celeb"]), cell(st["ffpp"])]) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_moe.tex", wrap("\n".join(lines)))
mm = {k: moe_stat("mobilenet", k) for k in (3, 4, 5, 6)}
NUM.update({"moeMobHardBest": f3(max(v["hard"][0] for v in mm.values())), "moeMobTestBest": f3(max(v["test"][0] for v in mm.values())),
            "moeMobTestK6": f3(mm[6]["test"][0]), "moeMobHardK6": f3(mm[6]["hard"][0])})
# router diagnostics (mean weight per expert on the clean test split)
rt = routing[routing.split == "test_clean"].copy()
exp_cols = ["rgb", "mag", "phase", "srm", "edge", "highpass"]
mob = rt[rt.modelo_id.str.startswith("moe_mobilenet")]
k6 = mob[mob.modelo_id == "moe_mobilenet_k6"]
NUM["routerK6TopTwo"] = f3(float((k6.rgb + k6.srm).mean()))
NUM["routerK6OtherMax"] = f3(float(k6[["mag", "phase", "edge", "highpass"]].max().max()))
k3 = mob[mob.modelo_id == "moe_mobilenet_k3"].set_index("seed")
NUM["routerK3SrmS42"] = f3(float(k3.loc[42, "srm"])); NUM["routerK3RgbS42"] = f3(float(k3.loc[42, "rgb"]))
NUM["routerK3SrmS123"] = f3(float(k3.loc[123, "srm"])); NUM["routerK3RgbS123"] = f3(float(k3.loc[123, "rgb"]))
dk6 = rt[rt.modelo_id == "moe_dino_k6"].iloc[0]
NUM["routerDinoK6Edge"] = f3(float(dk6.edge)); NUM["routerDinoK6Mag"] = f3(float(dk6.mag)); NUM["routerDinoK6Rgb"] = f3(float(dk6.rgb))
# input dependence: largest change of any expert weight between the five evaluation sets, per model/seed
spread = routing.groupby(["modelo_id", "seed"])[[c for c in exp_cols if c in routing]].agg(lambda s: s.max() - s.min()).max(axis=1)
NUM["routerSpreadMedian"] = f3(float(spread.median())); NUM["routerSpreadMax"] = f3(float(spread.max()))

# ==================================================================================================
# 13. Experimental campaigns (counted from the exports)
# ==================================================================================================
fr_raw = pd.read_csv(DATA / "benchmark_fourier_robust_por_semente.csv")
n_main, n_fr, n_lat, n_moe = len(raw), len(fr_raw), int(lat.n_seeds.sum()), len(moe)
n_total = n_main + n_fr + n_lat + n_moe
n_ffpp_eval = int(ffpp_c.n_seeds.sum())
lines = [r"\begin{tabular}{@{}p{7.2cm}rl@{}}", r"\toprule", r"Campaign & Runs & Reported in\\", r"\midrule",
         rf"MFFI: scratch, fine-tuning, robust fine-tuning, SRM inputs (6 families) & {n_main} & \cref{{tab:regimes}}, \cref{{app:tables}}\\",
         rf"MFFI: Fourier and SRM inputs, robust fine-tuning & {n_fr} & \cref{{app:tables}}\\",
         rf"MFFI: lateral fusion on frozen backbones (Zero-Conv, FiLM, multi-branch) & {n_lat} & \cref{{app:tables}}\\",
         rf"MFFI: multi-domain mixture of experts, from scratch & {n_moe} & \cref{{sec:results:review}}, \cref{{app:tables}}\\",
         r"\midrule", rf"Trained models & {n_total} &\\",
         rf"Additional MFFI$\rightarrow$FF++ evaluations of the trained models & {n_ffpp_eval} & \cref{{sec:results:cross}}\\",
         r"Ensembles: exhaustive validation search over saved predictions & 12 selected & \cref{sec:results:gap}\\",
         r"\bottomrule", r"\end{tabular}"]
write("tab_campaigns.tex", "\n".join(lines))
NUM.update({"nTrainedModels": str(n_total), "nFfppEval": str(n_ffpp_eval), "nMainRuns": str(n_main)})

_x, _dn, _cl = stats("xception", "none", "finetune_robust"), stats("dino", "none", "finetune_robust"), stats("clip", "none", "finetune_robust")
NUM.update({"xcepHardSpec": f3(_x["hard_spec"][0]), "xcepHardRec": f3(_x["hard_rec"][0]), "xcepCelebSpec": f3(_x["celeb_spec"][0]),
            "xcepCelebRec": f3(_x["celeb_rec"][0]), "xcepValRec": f3(_x["val_rec"][0]), "xcepDfMacro": f3(_x["df40_macro"][0]),
            "dinoCelebSpec": f3(_dn["celeb_spec"][0]), "dinoHardSpec": f3(_dn["hard_spec"][0]), "dinoCelebRec": f3(_dn["celeb_rec"][0]),
            "clipCelebSpec": f3(_cl["celeb_spec"][0]), "clipCelebRec": f3(_cl["celeb_rec"][0]), "clipHardSpec": f3(_cl["hard_spec"][0])})
_cols = [c for c in ["rgb", "mag", "phase", "srm", "edge", "highpass"] if c in routing]
_top = routing.assign(top=routing[_cols].idxmax(axis=1)).groupby(["modelo_id", "seed"]).top.nunique()
NUM["routerFlips"] = str(int((_top > 1).sum())); NUM["routerModels"] = str(len(_top))

# Effect of the robust policy on transfer: conventional vs robust fine-tuning, RGB input
lines = [r"\begin{tabular}{l cc cc cc}", r"\toprule",
         r"& \multicolumn{2}{c}{Test-Hard AUC} & \multicolumn{2}{c}{Celeb-DF AUC} & \multicolumn{2}{c}{DF-40 recall}\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Model & Fine-tuned & + robust & Fine-tuned & + robust & Fine-tuned & + robust\\", r"\midrule"]
for fam, nm in FAM:
    a, b = stats(fam, "none", "finetune"), stats(fam, "none", "finetune_robust")
    lines.append(f"{nm} & " + " & ".join(cell(x[k]) for k in ("hard", "celeb", "df40_micro") for x in (a, b)) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_aug_transfer.tex", wrap("\n".join(lines)))

# DF-40 recall by generator paradigm (mean over the techniques of each paradigm; same models as the per-technique figure)
_pm = [("dino_rgb_robust", "DINOv3 RGB"), ("dino_srm", "DINOv3 RGB+SRM"), ("dino_srm_only", "DINOv3 SRM-only"), ("vit_rgb_robust", "ViT-B/16 RGB"),
       ("resnet_rgb_robust", "ResNet-18 RGB"), ("mobilenet_rgb_robust", "MobileNetV3 RGB"), ("xception_rgb_robust", "Xception RGB"), ("clip_srm", "CLIP RGB+SRM")]
_par = ["Face swap", "Avatar / reenactment", "Editing / T2I", "GAN synthesis", "Diffusion"]
_t = {m: tech_recall(m).groupby("paradigm").recall.mean() for m, _ in _pm}
_k = tech_recall(_pm[0][0]).groupby("paradigm").technique.count()
lines = [r"\begin{tabular}{l ccccc}", r"\toprule", "Model & " + " & ".join(rf"{p_} ({_k[p_]})" for p_ in _par) + r"\\", r"\midrule"]
_cols = {p_: [_t[m][p_] for m, _ in _pm] for p_ in _par}
for i, (m, nm) in enumerate(_pm):
    lines.append(nm + " & " + " & ".join(pm(_cols[p_][i], None, bold=_cols[p_][i] == max(_cols[p_]), nd=2) for p_ in _par) + r"\\")
lines += [r"\midrule", "Mean over models & " + " & ".join(pm(float(np.mean(_cols[p_])), None, nd=2) for p_ in _par) + r"\\", r"\bottomrule", r"\end{tabular}"]
write("tab_df40_paradigm.tex", wrap("\n".join(lines)))
_allt = pd.concat([tech_recall(m).assign(model=m) for m, _ in _pm]).groupby("technique").recall.mean().sort_values()
NUM["dfHardestTech"], NUM["dfHardestRec"] = _allt.index[0], f3(_allt.iloc[0])
NUM["dfEasiestTech"], NUM["dfEasiestRec"] = _allt.index[-1], f3(_allt.iloc[-1])

NUM["srmDinoCelebGain"] = f"{float(NUM['xDinoSrmCeleb']) - float(NUM['xDinoRgbCeleb']):+.3f}"

# ==================================================================================================
# 14. Export the numbers as macros + audit dump
# ==================================================================================================
mac = ["% AUTO-GENERATED by scripts/build_tables.py -- do not edit by hand"]
_DIG = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))
for k, v in sorted(NUM.items()):
    k_ = "".join(_DIG.get(ch, ch) for ch in k)  # LaTeX control-sequence names cannot contain digits
    mac.append(rf"\newcommand{{\num{k_[0].upper() + k_[1:]}}}{{{v}}}")
write("numbers.tex", "\n".join(mac))
(DATA / "_numbers_audit.json").write_text(json.dumps(NUM, indent=1, sort_keys=True), encoding="utf-8")
print(json.dumps(NUM, indent=1, sort_keys=True))
