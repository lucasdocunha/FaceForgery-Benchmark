"""Shared data access for ``build_tables.py`` and ``make_figures.py``.

Every number of the manuscript is read from the CSV exports in ``paper/journal/data`` through the helpers below,
so that tables, figures and text cannot disagree.  Conventions:

* canonical seeds are {42, 123, 2024, 7, 2025}; extra seed-987 runs are ignored;
* a statistic is returned as ``(mean, std, n)`` on a 0..1 scale; ``std`` is the sample standard deviation (ddof=1)
  and is NaN when ``n == 1`` (the tables then print the bare value, without a +/- part);
* runs whose training collapsed to a constant predictor (validation AUC < 0.55) are excluded from the RGB
  regime statistics (``drop_collapsed=True``).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, TAB, FIG = ROOT / "data", ROOT / "tables", ROOT / "figures"
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
S5 = [42, 123, 2024, 7, 2025]
NAN = float("nan")

FAM = [("xception", "Xception"), ("resnet", "ResNet-18"), ("mobilenet", "MobileNetV3"),
       ("vit", "ViT-B/16"), ("clip", "CLIP ViT-B/16"), ("dino", "DINOv3")]
FAMN = dict(FAM)
FAMS = {"xception": "Xception", "resnet": "ResNet-18", "mobilenet": "MobileNetV3", "vit": "ViT-B/16", "clip": "CLIP",
        "dino": "DINOv3"}
MODE_NAME = {"none": "RGB", "magnitude": "Log-Magnitude", "phase": "Phase", "complex": "Complex Spectrum",
             "concat": "RGB+Mag", "frequency_3": "High-Pass Spectrum", "concat_frequency": "RGB+Freq",
             "srm": "RGB+SRM", "srm_only": "SRM-only"}

# Conference version (SIBGRAPI 2026, three seeds): RGB input, Test / Test-Hard ROC-AUC (mean, std)
CONF = {"xception": (0.884, 0.0091, 0.609, 0.0196), "resnet": (0.846, 0.0201, 0.635, 0.0001),
        "mobilenet": (0.839, 0.0313, 0.594, 0.0001), "vit": (0.624, 0.0412, 0.608, 0.0273),
        "clip": (0.750, 0.0043, 0.619, 0.0006), "dino": (0.809, 0.0046, 0.726, 0.0000)}

# --------------------------------------------------------------------------------------------------
raw = pd.read_csv(DATA / "benchmark_mffi_316_modelos_por_semente.csv")
d = raw[raw.seed.isin(S5)].copy()
d["collapsed"] = d.val_auc < 0.55
ffpp_c = pd.read_csv(DATA / "tabela_consolidada_mffi_on_ffpp_5seeds.csv")
lat = pd.read_csv(DATA / "tabela_consolidada_fusao_lateral_5seeds.csv")
lat_runs = pd.read_csv(DATA / "resultados_fusao_lateral_e_moe.csv")
en = pd.read_csv(DATA / "benchmark_4groups_top2_top4.csv")
fr = pd.read_csv(DATA / "benchmark_fourier_robust_por_semente.csv")
fr = fr[fr.seed.isin(S5)].copy()
tech = pd.read_csv(DATA / "df40_all_fakes_seeds_summary_by_technique.csv").set_index("model_name")
tech_n = pd.read_csv(DATA / "df40_all_fakes_progress_matrix_by_technique.csv").set_index("tecnica")["n_amostras"]
routing = pd.read_csv(DATA / "diagnostico_moe_routing_weights.csv")


def mstd(series: pd.Series) -> tuple[float, float, int]:
    v = series.dropna()
    n = len(v)
    return (float(v.mean()) if n else NAN, float(v.std(ddof=1)) if n > 1 else NAN, n)


def parse_ms(s) -> tuple[float, float]:
    """'74.37 ± 2.26' (percent) -> (0.7437, 0.0226)."""
    a, b = str(s).replace("%", "").split("±")
    return float(a) / 100, float(b) / 100


def ffpp_stat(fam: str, mode: str, regime: str = "finetune_robust", col: str = "video_auc"):
    f = ffpp_c[(ffpp_c.family == fam) & (ffpp_c["mode"] == mode) & (ffpp_c.regime == regime)]
    if f.empty:
        return (NAN, NAN, 0)
    m, s = parse_ms(f[col].iloc[0])
    return (m, s, int(f.n_seeds.iloc[0]))


# per-technique DF-40 recall ----------------------------------------------------------------------------
_TECH_COLS = {}
for c in tech.columns[1:]:  # column 0 is n_seeds
    mm = re.match(r"^(.*) \((.*)\)$", c)
    _TECH_COLS[c] = (mm.group(1), mm.group(2))
PARADIGM_EN = {"Avatares & Reencenação": "Avatar / reenactment", "Difusão": "Diffusion", "Edição / T2I": "Editing / T2I",
               "Síntese GAN": "GAN synthesis", "Troca Facial": "Face swap"}
_n_by_lower = {k.lower(): v for k, v in tech_n.items()}


def tech_recall(model: str) -> pd.DataFrame:
    """Per-technique recall (0..1) of one model name of the DF-40 all-fakes export, with paradigm and weights."""
    row = tech.loc[model]
    out = []
    for c, (name, par) in _TECH_COLS.items():
        out.append((name, PARADIGM_EN[par], float(str(row[c]).split("±")[0]) / 100, _n_by_lower[name.lower()]))
    return pd.DataFrame(out, columns=["technique", "paradigm", "recall", "n"])


# The audit found that half-precision overflow corrupted some DF-40 all-fakes files of CLIP; the per-technique export of the
# robust RGB CLIP model is one of them (recall 0.24, constant-predictor-like), so it is not used.
CORRUPT_DF40 = {"clip_rgb_robust"}


def df40_recall(fam: str, mode: str, regime: str = "finetune_robust"):
    """(micro, macro) as (mean, std, n) from the per-seed export; falls back on the per-technique export."""
    s = d[(d.family == fam) & (d["mode"] == mode) & (d.regime == regime)]
    mi, ma = mstd(s.df40_p2_recall_micro_650k), mstd(s.df40_p2_recall_macro_24tec)
    if mi[2] >= 3:
        return mi, ma
    name = {("none", "finetune_robust"): f"{fam}_rgb_robust", ("none", "finetune"): f"{fam}_rgb",
            ("srm", "finetune_robust"): f"{fam}_srm", ("srm_only", "finetune_robust"): f"{fam}_srm_only"}.get((mode, regime))
    if name in tech.index and name not in CORRUPT_DF40:
        t = tech_recall(name)
        return ((float((t.recall * t.n).sum() / t.n.sum()), NAN, int(tech.loc[name, "n_seeds"])),
                (float(t.recall.mean()), NAN, int(tech.loc[name, "n_seeds"])))
    return mi, ma


def stats(fam: str, mode: str, regime: str, drop_collapsed: bool = False) -> dict:
    s = d[(d.family == fam) & (d["mode"] == mode) & (d.regime == regime)]
    if drop_collapsed:
        s = s[~s.collapsed]
    out = {"test": mstd(s.test_clean_auc), "hard": mstd(s.test_hard_auc), "celeb": mstd(s.celeb_video_auc),
           "val_rec": mstd(s.val_recall), "test_rec": mstd(s.test_clean_recall), "hard_rec": mstd(s.test_hard_recall),
           "celeb_rec": mstd(s.celeb_video_recall), "celeb_spec": mstd(s.celeb_video_specificity),
           "hard_spec": mstd(s.test_hard_specificity), "n": len(s)}
    out["ffpp"] = ffpp_stat(fam, mode, regime)
    mi, ma = df40_recall(fam, mode, regime)
    out["df40_micro"], out["df40_macro"] = mi, ma
    gaps = s.test_clean_auc - s.test_hard_auc
    out["gap"] = mstd(gaps)
    return out


def cross_avg(st: dict) -> float:
    return float(np.nanmean([st["celeb"][0], st["ffpp"][0]])) if not np.isnan(st["ffpp"][0]) else NAN


# lateral fusion --------------------------------------------------------------------------------------------
def baseline_robust(fam: str) -> dict:
    return stats(fam, "none", "finetune_robust")


def lat_row(tag: str) -> dict:
    r = lat[lat.tag == tag].iloc[0]
    n = int(r.n_seeds)

    def g(m, s):
        return (r[m] / 100, (r[s] / 100) if n > 1 else NAN, n)

    return {"test": g("clean_auc_mean", "clean_auc_std"), "hard": g("hard_auc_mean", "hard_auc_std"),
            "celeb": g("celeb_auc_mean", "celeb_auc_std"), "ffpp": g("ffpp_auc_mean", "ffpp_auc_std"),
            "n": n, "params_pct": float(r.added_overhead_pct), "params_M": float(r.added_params_M), "row": r}


# ensembles ---------------------------------------------------------------------------------------------------
GROUP_EN = {"Espacial Robusto": "Spatial, robust RGB", "Espacial Convencional": "Spatial, conventional RGB",
            "Híbrido Multidomínio": "Hybrid (RGB+SRM / RGB+Fourier)", "Não-RGB (SRM e Frequência)": "Non-RGB (SRM / frequency)"}


def ens_best(group: str) -> pd.Series:
    sub = en[en.Grupo == group]
    return sub.loc[(sub.Test_AUC + sub.Test_Hard_AUC).idxmax()]


def ens_stat(r: pd.Series) -> dict:
    return {"test": (r.Test_AUC / 100, NAN, 1), "hard": (r.Test_Hard_AUC / 100, NAN, 1),
            "celeb": (r.Celeb_Video_AUC / 100, NAN, 1), "ffpp": (NAN, NAN, 0),
            "val_rec": (r.Val_Rec / 100, NAN, 1), "test_rec": (r.Test_Rec / 100, NAN, 1),
            "hard_rec": (r.Test_Hard_Rec / 100, NAN, 1), "celeb_rec": (r.Celeb_Video_Rec / 100, NAN, 1),
            "celeb_spec": (NAN, NAN, 0), "hard_spec": (NAN, NAN, 0),
            "df40_micro": (r.DF40_P2_Rec / 100, NAN, 1)}


# mixture of experts -------------------------------------------------------------------------------------------
moe = lat_runs[lat_runs.grupo.str.startswith("MoE")].copy()
moe["fam"] = moe.modelo_id.str.extract(r"moe_(\w+?)_k")[0]
moe["k"] = moe.modelo_id.str.extract(r"_k(\d)")[0].astype(int)


def moe_stat(fam: str, k: int) -> dict:
    s = moe[(moe.fam == fam) & (moe.k == k)]
    g = lambda c: mstd(s[c] / 100)  # noqa: E731
    return {"test": g("test_auc"), "hard": g("test_hard_auc"), "celeb": g("celeb_df_video_auc"), "ffpp": g("ffpp_video_auc")}


# formatting -------------------------------------------------------------------------------------------------------
def pm(m: float, s: float | None = None, bold: bool = False, nd: int = 3) -> str:
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "--"
    txt = f"{m:.{nd}f}"
    if bold:
        txt = rf"\textbf{{{txt}}}"
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return txt
    return rf"{txt}{{\scriptsize$\pm${s:.{nd}f}}}"


def cell(t, bold: bool = False, nd: int = 3) -> str:
    return pm(t[0], t[1], bold, nd)
