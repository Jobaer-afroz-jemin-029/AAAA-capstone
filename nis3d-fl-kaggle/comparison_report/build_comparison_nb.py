"""
Build nis3d-complete-comparison.ipynb for Kaggle (CPU-only, 0 GPU quota).
Reads both persistent Kaggle datasets:
  1. jobaerafrozjemin/nis3d-fl-results-backup (Our clean ResUNet3D Stage 1-3)
  2. jobaerafrozjemin/nis3d-results-backup-jobaer (consolidated-master-notebook 24 cells)
Plus compares against the full NIS3D Paper Table 3 (all 6 baseline methods + Human).
"""

import json
from pathlib import Path

OUT_NB = Path(__file__).resolve().parent / "nis3d-complete-comparison.ipynb"


def md_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code_cell(code: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.strip("\n").splitlines(keepends=True),
    }


CELL_0_MD = r"""
# NIS3D Complete Benchmark Comparison & AI Handover (Stages 1–6D)
> **For Future AI / Reviewers (Start & End Guide):** This CPU-only notebook dynamically audits and compares **ALL generations of NIS3D work (Paper Table 3, `consolidated-master-notebook` tuned pre-trained baselines, Stages 1–3 Base `24ch`, Stage 4A `TTA+Cal`, Stage 4B `FedPer R10`, Stage 5A `Ensemble_Fast`, Stage 5B `FedPer R14`, and the full Stage 6A–6D `32ch` Suite)** without using any GPU quota.

## Comparing 3 Sources Under 1 Lens
1. **NIS3D Original Paper (Table 3)** — Published pre-trained (`Cellpose_cyto`, `Cellpose_nuclei`, `StarDist`, `QCAnet`) and unsupervised (`3D Suite`, `Vaa3D`) baselines plus `Human` annotation upper bound.
2. **`consolidated-master-notebook-for-nis3d-benchmark`** (`jobaerafrozjemin/nis3d-results-backup-jobaer`) — Re-evaluated those 4 pre-trained models on `in-image/test` with per-volume diameter/NMS tuning and highest-`W-F1` selection across multiple runs (`13/24` cells had multiple versions).
3. **Our Clean Zero-Leakage `NIS3D_ResUNet3D`** (`jobaerafrozjemin/nis3d-fl-results-backup`):
   - **Stages 1–3 (`24ch` Base):** `LocalOnly_SameSpecies` (`0.7667` `W-F1`), `Centralized_ResUNet3D` (`0.7022`), `Federated_FEDPROX` (`0.5410`).
   - **Stage 4A (`CALIBRATE_SAVED`, `24ch`):** `LocalOnly_TTA_Cal` = `0.8057` `W-F1` (`0.4061` `W-SEG`), `Centralized_TTA_Cal` = `0.8034` `W-F1` (`0.4089` `W-SEG`).
   - **Stage 4B & 5B (`FedPer` `24ch`):** `R10 = 0.7780` -> `R14 = 0.7995` `W-F1` (`0.3981` `W-SEG`, `0.6867` `W-IoU`).
   - **Stage 5A (`ENSEMBLE_FAST`, `24ch`):** `Local_24ch + Cent_24ch` = `0.8291` `W-F1` (`0.4299` `W-SEG`).
   - **Stage 6A (`UPGRADED_CENT_32CH`):** Balanced cross-species sampling + enhanced Boundary/EDT loss (`base_c=32`, `4-Flip TTA`) -> **`0.8694` `W-F1` (`0.4895` `W-SEG`, `0.6770` `W-IoU`)**.
   - **Stage 6B (`UPGRADED_LOCAL_32CH`):** Per-species `32ch` specialists + `4-Flip TTA` -> **`0.8458` `W-F1` (`0.4438` `W-SEG`, `Zebrafish_1 = 0.9393`)**.
   - **Stage 6C (`FEDPER_32CH`):** Shared `32ch` Encoder + Personalized Species Decoder (`12R x 2E` + `4-Flip TTA`) -> **`0.8315` `W-F1` (`0.4312` `W-SEG`, `Zebrafish_2 = 0.8552`, `MusMusculus_1 = 0.8060`)**.
   - **Stage 6D (`ENSEMBLE_V2_32CH`):** Zero-retrain train-calibrated 3-way simplex `(Cent 32ch + Local 32ch + FedPer 32ch)` + `4-Flip TTA` -> **#1 ALL-TIME RECORD `0.8694` `W-F1` (`0.4905` `W-SEG`, `0.6830` `W-IoU`)**!
"""

CELL_1_LOAD = r"""
import csv
import json
import math
import re
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display, HTML

VOL_ORDER = [
    "Zebrafish_1",
    "Zebrafish_2",
    "Drosophila_1",
    "Drosophila_2",
    "MusMusculus_1",
    "MusMusculus_2",
]
SPECIES_MAP = {
    "Zebrafish_1": "Zebrafish",
    "Zebrafish_2": "Zebrafish",
    "Drosophila_1": "Drosophila",
    "Drosophila_2": "Drosophila",
    "MusMusculus_1": "MusMusculus",
    "MusMusculus_2": "MusMusculus",
}
METRIC_KEYS = ["W_F1", "W_Prec", "W_Recall", "W_IoU", "W_SEG"]

OUT_DIR = Path("/kaggle/working/comparison_outputs") if Path("/kaggle/working").exists() else Path("./comparison_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def locate_input_root(marker_rel: str, fallback_local: Path = None):
    candidates = []
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for p in kaggle_in.rglob(Path(marker_rel).name):
            if str(p).replace("\\", "/").endswith(marker_rel):
                idx = len(Path(marker_rel).parts)
                root = p
                for _ in range(idx):
                    root = root.parent
                candidates.append(root)
    if fallback_local and fallback_local.exists():
        candidates.append(fallback_local)
    if not candidates:
        raise FileNotFoundError(f"Could not locate {marker_rel} under /kaggle/input")
    return candidates[0]


FL_ROOT = locate_input_root("stage1_centralized/nis3d_fl_out/results/centralized_results.csv")
MASTER_ROOT = locate_input_root("zebrafish2_results.csv")

print(f"FL Backup Dataset Root    : {FL_ROOT}")
print(f"Master Backup Dataset Root: {MASTER_ROOT}")
print(f"Comparison Output Dir     : {OUT_DIR}")

# ------------------------------------------------------------------
# 1. Complete NIS3D Paper Table 3 (transcribed verbatim from Page 9)
# ------------------------------------------------------------------
PAPER_TABLE3 = {
    "Zebrafish_1": {
        "3D Suite":        {"W_F1": 0.477, "W_Prec": 0.998, "W_Recall": 0.313, "W_IoU": 0.102, "W_SEG": 0.076},
        "Cellpose_cyto":   {"W_F1": 0.098, "W_Prec": 0.769, "W_Recall": 0.053, "W_IoU": 0.013, "W_SEG": 0.007},
        "Cellpose_nuclei": {"W_F1": 0.492, "W_Prec": 0.363, "W_Recall": 0.761, "W_IoU": 0.339, "W_SEG": 0.073},
        "StarDist":        {"W_F1": 0.586, "W_Prec": 0.770, "W_Recall": 0.473, "W_IoU": 0.263, "W_SEG": 0.192},
        "Vaa3D":           {"W_F1": 0.041, "W_Prec": 0.992, "W_Recall": 0.021, "W_IoU": 0.209, "W_SEG": 0.002},
        "QCAnet":          {"W_F1": 0.510, "W_Prec": 0.885, "W_Recall": 0.359, "W_IoU": 0.276, "W_SEG": 0.158},
        "Human":           {"W_F1": 0.967, "W_Prec": 0.971, "W_Recall": 0.963, "W_IoU": 0.927, "W_SEG": 0.905},
    },
    "Zebrafish_2": {
        "3D Suite":        {"W_F1": 0.462, "W_Prec": 0.985, "W_Recall": 0.302, "W_IoU": 0.110, "W_SEG": 0.066},
        "Cellpose_cyto":   {"W_F1": 0.661, "W_Prec": 0.949, "W_Recall": 0.507, "W_IoU": 0.492, "W_SEG": 0.237},
        "Cellpose_nuclei": {"W_F1": 0.654, "W_Prec": 0.971, "W_Recall": 0.492, "W_IoU": 0.263, "W_SEG": 0.167},
        "StarDist":        {"W_F1": 0.529, "W_Prec": 0.977, "W_Recall": 0.363, "W_IoU": 0.380, "W_SEG": 0.183},
        "Vaa3D":           {"W_F1": 0.101, "W_Prec": 0.995, "W_Recall": 0.053, "W_IoU": 0.703, "W_SEG": 0.007},
        "QCAnet":          {"W_F1": 0.031, "W_Prec": 0.849, "W_Recall": 0.016, "W_IoU": 0.446, "W_SEG": 0.003},
        "Human":           {"W_F1": 0.880, "W_Prec": 0.915, "W_Recall": 0.848, "W_IoU": 0.805, "W_SEG": 0.610},
    },
    "Drosophila_1": {
        "3D Suite":        {"W_F1": 0.879, "W_Prec": 0.859, "W_Recall": 0.900, "W_IoU": 0.265, "W_SEG": 0.207},
        "Cellpose_cyto":   {"W_F1": 0.550, "W_Prec": 0.397, "W_Recall": 0.894, "W_IoU": 0.815, "W_SEG": 0.257},
        "Cellpose_nuclei": {"W_F1": 0.607, "W_Prec": 0.457, "W_Recall": 0.903, "W_IoU": 0.421, "W_SEG": 0.151},
        "StarDist":        {"W_F1": 0.924, "W_Prec": 0.881, "W_Recall": 0.972, "W_IoU": 0.691, "W_SEG": 0.586},
        "Vaa3D":           {"W_F1": 0.260, "W_Prec": 0.988, "W_Recall": 0.149, "W_IoU": 0.671, "W_SEG": 0.025},
        "QCAnet":          {"W_F1": 0.275, "W_Prec": 0.585, "W_Recall": 0.180, "W_IoU": 0.595, "W_SEG": 0.051},
        "Human":           {"W_F1": 0.997, "W_Prec": 0.995, "W_Recall": 0.998, "W_IoU": 0.915, "W_SEG": 0.906},
    },
    "Drosophila_2": {
        "3D Suite":        {"W_F1": 0.877, "W_Prec": 0.785, "W_Recall": 0.993, "W_IoU": 0.339, "W_SEG": 0.273},
        "Cellpose_cyto":   {"W_F1": 0.092, "W_Prec": 0.048, "W_Recall": 0.982, "W_IoU": 0.606, "W_SEG": 0.028},
        "Cellpose_nuclei": {"W_F1": 0.278, "W_Prec": 0.162, "W_Recall": 0.990, "W_IoU": 0.413, "W_SEG": 0.057},
        "StarDist":        {"W_F1": 0.684, "W_Prec": 0.526, "W_Recall": 0.979, "W_IoU": 0.563, "W_SEG": 0.325},
        "Vaa3D":           {"W_F1": 0.446, "W_Prec": 0.651, "W_Recall": 0.339, "W_IoU": 0.428, "W_SEG": 0.094},
        "QCAnet":          {"W_F1": 0.402, "W_Prec": 0.685, "W_Recall": 0.284, "W_IoU": 0.399, "W_SEG": 0.133},
        "Human":           {"W_F1": 0.996, "W_Prec": 0.992, "W_Recall": 0.999, "W_IoU": 0.909, "W_SEG": 0.903},
    },
    "MusMusculus_1": {
        "3D Suite":        {"W_F1": 0.463, "W_Prec": 0.824, "W_Recall": 0.322, "W_IoU": 0.175, "W_SEG": 0.102},
        "Cellpose_cyto":   {"W_F1": 0.536, "W_Prec": 0.509, "W_Recall": 0.566, "W_IoU": 0.339, "W_SEG": 0.142},
        "Cellpose_nuclei": {"W_F1": 0.356, "W_Prec": 0.240, "W_Recall": 0.688, "W_IoU": 0.370, "W_SEG": 0.056},
        "StarDist":        {"W_F1": 0.594, "W_Prec": 0.789, "W_Recall": 0.476, "W_IoU": 0.256, "W_SEG": 0.191},
        "Vaa3D":           {"W_F1": 0.207, "W_Prec": 1.000, "W_Recall": 0.116, "W_IoU": 0.515, "W_SEG": 0.018},
        "QCAnet":          {"W_F1": 0.454, "W_Prec": 0.726, "W_Recall": 0.330, "W_IoU": 0.451, "W_SEG": 0.127},
        "Human":           {"W_F1": 0.981, "W_Prec": 0.975, "W_Recall": 0.988, "W_IoU": 0.973, "W_SEG": 0.897},
    },
    "MusMusculus_2": {
        "3D Suite":        {"W_F1": 0.667, "W_Prec": 0.841, "W_Recall": 0.553, "W_IoU": 0.127, "W_SEG": 0.090},
        "Cellpose_cyto":   {"W_F1": 0.371, "W_Prec": 0.412, "W_Recall": 0.338, "W_IoU": 0.099, "W_SEG": 0.045},
        "Cellpose_nuclei": {"W_F1": 0.378, "W_Prec": 0.285, "W_Recall": 0.561, "W_IoU": 0.235, "W_SEG": 0.054},
        "StarDist":        {"W_F1": 0.540, "W_Prec": 0.549, "W_Recall": 0.531, "W_IoU": 0.311, "W_SEG": 0.158},
        "Vaa3D":           {"W_F1": 0.270, "W_Prec": 0.967, "W_Recall": 0.157, "W_IoU": 0.510, "W_SEG": 0.032},
        "QCAnet":          {"W_F1": 0.298, "W_Prec": 0.689, "W_Recall": 0.190, "W_IoU": 0.391, "W_SEG": 0.067},
        "Human":           {"W_F1": 0.959, "W_Prec": 0.967, "W_Recall": 0.950, "W_IoU": 0.887, "W_SEG": 0.809},
    },
}

# ------------------------------------------------------------------
# 2. Reconstruct Master Notebook 24-cell Table Dynamically from Backup
#    (exact merge logic from consolidated-master-notebook-for-nis3d-benchmark)
# ------------------------------------------------------------------
def _norm(k):
    return re.sub(r"[^a-z0-9]", "", str(k).lower())

_ALIASES = {
    "W_F1": ["wf1"],
    "W_Prec": ["wprec", "wprecision"],
    "W_Recall": ["wrecall"],
    "W_IoU": ["wiou"],
    "W_SEG": ["wseg"],
}

def _to_float(x):
    try:
        f = float(x)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None

def _metrics_from(rec):
    lut = {_norm(k): v for k, v in rec.items()}
    return {
        name: next((_to_float(lut[a]) for a in _ALIASES[name] if a in lut), None)
        for name in METRIC_KEYS
    }

def ts_key(path_str):
    m = re.search(r"(\d{8}_\d{4})", str(path_str))
    return m.group(1) if m else "00000000_0000"

MASTER_METHODS = ["cellpose_cyto", "cellpose_nuclei", "stardist", "qcanet"]
versions = {}
for p in sorted(MASTER_ROOT.rglob("*.json"), key=lambda x: (ts_key(str(x)), x.name)):
    if "results/" not in str(p).replace("\\", "/"):
        continue
    if any(part.lower().startswith("tune") for part in p.parts):
        continue
    r = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(r, dict):
        continue
    lut = {_norm(k): v for k, v in r.items()}
    v, m = lut.get("volume"), lut.get("method")
    if v in VOL_ORDER and m in MASTER_METHODS:
        mt = _metrics_from(r)
        if mt["W_F1"] is not None:
            versions.setdefault((v, m), []).append({"metrics": mt, "source": "JSON", "path": str(p)})

csv_versions = {}
for c in sorted(MASTER_ROOT.rglob("*.csv"), key=lambda x: (ts_key(str(x)), x.name)):
    with open(c, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            lut = {_norm(k): val for k, val in row.items() if k is not None}
            v = (lut.get("volume") or "").strip()
            m = (lut.get("method") or "").strip()
            if v in VOL_ORDER and m in MASTER_METHODS:
                mt = _metrics_from(row)
                if mt["W_F1"] is not None:
                    csv_versions.setdefault((v, m), []).append({"metrics": mt, "source": "CSV-fallback", "path": str(c)})

for k, vs in csv_versions.items():
    if k not in versions:
        versions[k] = vs

master_rows = []
for v in VOL_ORDER:
    for m in MASTER_METHODS:
        best = max(versions[(v, m)], key=lambda x: (x["metrics"]["W_F1"], ts_key(x["path"])))
        row = {"source": "MasterNB", "method_group": "MasterNB (Pretrained Tuned)", "method": f"MasterNB_{m}", "volume": v}
        row.update(best["metrics"])
        master_rows.append(row)

df_master = pd.DataFrame(master_rows)

# Best-per-volume oracle cherry-pick across the 4 Master NB methods
best_master = (
    df_master.sort_values("W_F1", ascending=False)
    .groupby("volume", as_index=False)
    .first()
)
best_master["method_group"] = "MasterNB (Best-Per-Vol)"
best_master["method"] = "MasterNB_BestPerVol"

# ------------------------------------------------------------------
# 3. Load Our Clean Zero-Leakage ResUNet3D Results (Stages 1-4B)
# ------------------------------------------------------------------
df_cent = pd.read_csv(FL_ROOT / "stage1_centralized/nis3d_fl_out/results/centralized_results.csv")
df_cent["source"] = "Ours_ResUNet3D"
df_cent["method_group"] = "Ours (Stage 1-3 Base)"
df_cent["method"] = "Ours_Centralized_ResUNet3D"

df_loc = pd.read_csv(FL_ROOT / "stage2_local_only/nis3d_fl_out/results/local_results.csv")
df_loc["source"] = "Ours_ResUNet3D"
df_loc["method_group"] = "Ours (Stage 1-3 Base)"
df_loc["method"] = "Ours_LocalOnly_SameSpecies"

df_fl = pd.read_csv(FL_ROOT / "stage3_fl_fedprox/nis3d_fl_out/results/fl_final_results.csv")
df_fl["source"] = "Ours_ResUNet3D"
df_fl["method_group"] = "Ours (Stage 1-3 Base)"
df_fl["method"] = "Ours_Federated_FedProx"

df_cent_cal = pd.read_csv(FL_ROOT / "stage4a_calibrated_tta/nis3d_fl_out/results/centralized_calibrated_results.csv")
df_cent_cal["source"] = "Ours_ResUNet3D"
df_cent_cal["method_group"] = "Ours (Stage 4 Upgraded)"
df_cent_cal["method"] = "Ours_Centralized_TTA_Cal"

df_loc_cal = pd.read_csv(FL_ROOT / "stage4a_calibrated_tta/nis3d_fl_out/results/local_calibrated_results.csv")
df_loc_cal["source"] = "Ours_ResUNet3D"
df_loc_cal["method_group"] = "Ours (Stage 4 Upgraded)"
df_loc_cal["method"] = "Ours_LocalOnly_TTA_Cal"

df_fedper = pd.read_csv(FL_ROOT / "stage4b_fedper_equal/nis3d_fl_out/results/fedper_final_results.csv")
df_fedper["source"] = "Ours_ResUNet3D"
df_fedper["method_group"] = "Ours (Stage 4 Upgraded)"
df_fedper["method"] = "Ours_Federated_FedPer"

df_ens = pd.read_csv(FL_ROOT / "stage5a_ensemble_fast/nis3d_fl_out/results/ensemble_fast_results.csv")
df_ens["source"] = "Ours_ResUNet3D"
df_ens["method_group"] = "Ours (Stage 5 Flagship)"
df_ens["method"] = "Ours_Ensemble_CentLocal_Cal"

df_fedper_r14 = pd.read_csv(FL_ROOT / "stage5b_fedper_r14/nis3d_fl_out/results/fedper_r14_results.csv")
df_fedper_r14["source"] = "Ours_ResUNet3D"
df_fedper_r14["method_group"] = "Ours (Stage 5 Flagship)"
df_fedper_r14["method"] = "Ours_Federated_FedPer_R14"

df_cent32 = pd.read_csv(FL_ROOT / "stage6a_cent_32ch/nis3d_fl_out/results/centralized_results.csv")
df_cent32["source"] = "Ours_ResUNet3D"
df_cent32["method_group"] = "Ours (Stage 6 32ch Suite)"
df_cent32["method"] = "Ours_Centralized_32ch"

df_loc32 = pd.read_csv(FL_ROOT / "stage6b_local_32ch/nis3d_fl_out/results/local_results.csv")
df_loc32["source"] = "Ours_ResUNet3D"
df_loc32["method_group"] = "Ours (Stage 6 32ch Suite)"
df_loc32["method"] = "Ours_LocalOnly_32ch"

df_fedper32 = pd.read_csv(FL_ROOT / "stage6c_fedper_32ch/nis3d_fl_out/results/fedper_32ch_results.csv")
df_fedper32["source"] = "Ours_ResUNet3D"
df_fedper32["method_group"] = "Ours (Stage 6 32ch Suite)"
df_fedper32["method"] = "Ours_Federated_FedPer_32ch"

df_ens32 = pd.read_csv(FL_ROOT / "stage6d_ensemble_32ch/nis3d_fl_out/results/ensemble_v2_32ch_results.csv")
df_ens32["source"] = "Ours_ResUNet3D"
df_ens32["method_group"] = "Ours (Stage 6 Flagship)"
df_ens32["method"] = "Ours_Ensemble_V2_32ch"

df_fl_hist = pd.read_csv(FL_ROOT / "stage3_fl_fedprox/nis3d_fl_out/results/fl_round_history.csv")
df_fedper_hist = pd.read_csv(FL_ROOT / "stage4b_fedper_equal/nis3d_fl_out/results/fedper_round_history.csv")
df_fedper_r14_hist = pd.read_csv(FL_ROOT / "stage5b_fedper_r14/nis3d_fl_out/results/fedper_r14_round_history.csv")
df_fedper32_hist = pd.read_csv(FL_ROOT / "stage6c_fedper_32ch/nis3d_fl_out/results/fedper_32ch_round_history.csv")

# Build Paper DataFrames
paper_rows = []
for v in VOL_ORDER:
    for m, vals in PAPER_TABLE3[v].items():
        grp = "Paper (Human)" if m == "Human" else "Paper (Table 3 Baseline)"
        paper_rows.append({"source": "Paper_Table3", "method_group": grp, "method": f"Paper_{m}", "volume": v, **vals})

    sup = ["Cellpose_cyto", "Cellpose_nuclei", "StarDist", "QCAnet"]
    best_sup_name = max(sup, key=lambda mm: PAPER_TABLE3[v][mm]["W_F1"])
    paper_rows.append({"source": "Paper_Table3", "method_group": "Paper (Summary)", "method": "Paper_BestPretrainedSup", "volume": v, **PAPER_TABLE3[v][best_sup_name]})

    any_m = ["3D Suite", "Cellpose_cyto", "Cellpose_nuclei", "StarDist", "Vaa3D", "QCAnet"]
    best_any_name = max(any_m, key=lambda mm: PAPER_TABLE3[v][mm]["W_F1"])
    paper_rows.append({"source": "Paper_Table3", "method_group": "Paper (Summary)", "method": "Paper_BestAnyBaseline", "volume": v, **PAPER_TABLE3[v][best_any_name]})

df_paper = pd.DataFrame(paper_rows)

keep_cols = ["source", "method_group", "method", "volume"] + METRIC_KEYS
df_all = pd.concat([
    df_paper[keep_cols], df_master[keep_cols], best_master[keep_cols],
    df_cent[keep_cols], df_loc[keep_cols], df_fl[keep_cols],
    df_cent_cal[keep_cols], df_loc_cal[keep_cols], df_fedper[keep_cols],
    df_ens[keep_cols], df_fedper_r14[keep_cols],
    df_cent32[keep_cols], df_loc32[keep_cols], df_fedper32[keep_cols], df_ens32[keep_cols],
], ignore_index=True)
df_all["species"] = df_all["volume"].map(SPECIES_MAP)
df_all.to_csv(OUT_DIR / "all_methods_full_table.csv", index=False)

print(f"Loaded total comparison records: {len(df_all)} ({df_all['method'].nunique()} distinct methods x {len(VOL_ORDER)} volumes)")
"""

CELL_2_SUMMARY = r"""
# ==================================================================
# TABLE 1: GRAND MEAN LEADERBOARD (Paper vs Master NB vs Ours)
# ==================================================================
METHOD_ORDER = [
    "Paper_Human",
    "Ours_Ensemble_V2_32ch",
    "Ours_Centralized_32ch",
    "Ours_LocalOnly_32ch",
    "Ours_Federated_FedPer_32ch",
    "Ours_Ensemble_CentLocal_Cal",
    "Ours_LocalOnly_TTA_Cal",
    "Ours_Centralized_TTA_Cal",
    "Ours_Federated_FedPer_R14",
    "Ours_Federated_FedPer",
    "Ours_LocalOnly_SameSpecies",
    "MasterNB_BestPerVol",
    "Paper_BestAnyBaseline",
    "MasterNB_stardist",
    "Ours_Centralized_ResUNet3D",
    "Paper_BestPretrainedSup",
    "MasterNB_cellpose_cyto",
    "Paper_StarDist",
    "Paper_3D Suite",
    "MasterNB_cellpose_nuclei",
    "Ours_Federated_FedProx",
    "Paper_Cellpose_nuclei",
    "Paper_Cellpose_cyto",
    "Paper_QCAnet",
    "MasterNB_qcanet",
    "Paper_Vaa3D",
]

ROLE_MAP = {
    "Paper_Human":                 "Upper Bound (Human Annotation)",
    "Ours_Ensemble_V2_32ch":       "Ours Stage 6D: Train-Cal 3-Way Simplex Ens (32ch Cent+Loc+FedPer, 4-Flip TTA)",
    "Ours_Centralized_32ch":       "Ours Stage 6A: 32ch Balanced-Sampling Centralized (Bnd/EDT + 4-Flip TTA+Cal)",
    "Ours_LocalOnly_32ch":         "Ours Stage 6B: 32ch Local-Only Specialists (Bnd/EDT + 4-Flip TTA+Cal)",
    "Ours_Federated_FedPer_32ch":  "Ours Stage 6C: 32ch FedPer Equal-Wt FL (12R x 2E, Shared Enc + Species Head)",
    "Ours_Ensemble_CentLocal_Cal": "Ours Stage 5A: 24ch Zero-Retrain Local+Cent Ensemble + TTA+Cal",
    "Ours_LocalOnly_TTA_Cal":      "Ours Stage 4A: 24ch Local-Only + 4-Flip TTA + Train-Cal Watershed",
    "Ours_Centralized_TTA_Cal":    "Ours Stage 4A: 24ch Centralized + 4-Flip TTA + Train-Cal",
    "Ours_Federated_FedPer_R14":   "Ours Stage 5B: 24ch FedPer Equal-Wt R14 Warm-Start + TTA+Cal",
    "Ours_Federated_FedPer":       "Ours Stage 4B: 24ch Equal-Wt FedPer R10 (Shared Enc, Species Head)",
    "Ours_LocalOnly_SameSpecies": "Ours Stage 2: 24ch 3D ResUNet Specialist Base (train->test, 0-leak)",
    "MasterNB_BestPerVol":        "MasterNB: Best-of-4 Pretrained Cherry-Pick (test-tuned)",
    "Paper_BestAnyBaseline":      "Paper T3: Best Overall (StarDist + 3D Suite)",
    "MasterNB_stardist":          "MasterNB: StarDist Tuned (in-image/test best-of-N)",
    "Ours_Centralized_ResUNet3D": "Ours Stage 1: 24ch 1 Universal 3D ResUNet Base (0-leakage)",
    "Paper_BestPretrainedSup":    "Paper T3: Best Pretrained Supervised (StarDist/Cellpose)",
    "MasterNB_cellpose_cyto":     "MasterNB: Cellpose-cyto Tuned (in-image/test best-of-N)",
    "Paper_StarDist":             "Paper T3: StarDist Pretrained",
    "Paper_3D Suite":             "Paper T3: 3D Suite Unsupervised",
    "MasterNB_cellpose_nuclei":   "MasterNB: Cellpose-nuclei Tuned (in-image/test best-of-N)",
    "Ours_Federated_FedProx":     "Ours Stage 3: 24ch Weighted FedProx Baseline (mu=0.01, 10R x 2E)",
    "Paper_Cellpose_nuclei":      "Paper T3: Cellpose-nuclei Pretrained",
    "Paper_Cellpose_cyto":        "Paper T3: Cellpose-cyto Pretrained",
    "Paper_QCAnet":               "Paper T3: QCAnet Pretrained",
    "MasterNB_qcanet":            "MasterNB: QCAnet Chainer->PyTorch Port",
    "Paper_Vaa3D":                "Paper T3: Vaa3D Unsupervised",
}

df_summary = (
    df_all.groupby(["source", "method"], as_index=False)[METRIC_KEYS]
    .mean()
    .round(4)
)
df_summary["Role / Protocol"] = df_summary["method"].map(ROLE_MAP)
df_summary["_ord"] = df_summary["method"].apply(lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else 999)
df_summary = df_summary.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)
df_summary = df_summary[["source", "method", "Role / Protocol"] + METRIC_KEYS]
df_summary.to_csv(OUT_DIR / "grand_mean_comparison.csv", index=False)

def _highlight_source(row):
    src = row["source"]
    if src == "Ours_ResUNet3D":
        return ["background-color: rgba(16, 185, 129, 0.14); font-weight: 600;" if col in ("method", "W_F1", "W_IoU", "W_SEG") else "" for col in row.index]
    if src == "MasterNB":
        return ["background-color: rgba(245, 158, 11, 0.10);" if col == "method" else "" for col in row.index]
    return ["" for _ in row.index]

display(HTML("<h3>Table 1 — Grand Mean Comparison Across All 6 Volumes (Paper Table 3 vs consolidated-master-notebook vs Our NIS3D_ResUNet3D)</h3>"))
display(
    df_summary.style.apply(_highlight_source, axis=1)
    .format({k: "{:.4f}" for k in METRIC_KEYS})
    .hide(axis="index")
)
"""

CELL_3_PER_VOL = r"""
# ==================================================================
# TABLE 2: PER-VOLUME 3-WAY HEAD-TO-HEAD & WIN/TIE/LOSS SCORECARDS
# ==================================================================
piv_f1  = df_all.pivot(index="volume", columns="method", values="W_F1").loc[VOL_ORDER]
piv_iou = df_all.pivot(index="volume", columns="method", values="W_IoU").loc[VOL_ORDER]
piv_seg = df_all.pivot(index="volume", columns="method", values="W_SEG").loc[VOL_ORDER]

head_rows = []
for v in VOL_ORDER:
    head_rows.append({
        "Volume": v,
        "Human W-F1": piv_f1.loc[v, "Paper_Human"],
        "Paper BestSup F1": piv_f1.loc[v, "Paper_BestPretrainedSup"],
        "MasterNB Best F1": piv_f1.loc[v, "MasterNB_BestPerVol"],
        "Ours EnsV2(6D) F1": piv_f1.loc[v, "Ours_Ensemble_V2_32ch"],
        "Ours Cent32(6A) F1": piv_f1.loc[v, "Ours_Centralized_32ch"],
        "Ours Loc32(6B) F1": piv_f1.loc[v, "Ours_LocalOnly_32ch"],
        "Ours FedPer32(6C) F1": piv_f1.loc[v, "Ours_Federated_FedPer_32ch"],
        "Delta(6D-Master) F1": piv_f1.loc[v, "Ours_Ensemble_V2_32ch"] - piv_f1.loc[v, "MasterNB_BestPerVol"],
        "Paper BestSup SEG": piv_seg.loc[v, "Paper_BestPretrainedSup"],
        "MasterNB Best SEG": piv_seg.loc[v, "MasterNB_BestPerVol"],
        "Ours EnsV2(6D) SEG": piv_seg.loc[v, "Ours_Ensemble_V2_32ch"],
        "Ours Cent32(6A) SEG": piv_seg.loc[v, "Ours_Centralized_32ch"],
        "Ours Loc32(6B) SEG": piv_seg.loc[v, "Ours_LocalOnly_32ch"],
        "Ours FedPer32(6C) SEG": piv_seg.loc[v, "Ours_Federated_FedPer_32ch"],
        "Delta(6D-Master) SEG": piv_seg.loc[v, "Ours_Ensemble_V2_32ch"] - piv_seg.loc[v, "MasterNB_BestPerVol"],
    })

df_head = pd.DataFrame(head_rows)
mean_row = {"Volume": "MEAN (6 Vols)"}
for c in df_head.columns[1:]:
    mean_row[c] = df_head[c].mean()
df_head = pd.concat([df_head, pd.DataFrame([mean_row])], ignore_index=True).round(4)
df_head.to_csv(OUT_DIR / "per_volume_3way_comparison.csv", index=False)

display(HTML("<h3>Table 2 — Per-Volume 3-Way Comparison (Stage 6 32ch Flagship vs Master NB vs Paper)</h3>"))
num_cols = list(df_head.columns[1:])
delta_cols = [c for c in num_cols if c.startswith("Delta")]
display(
    df_head.style.format({c: "{:+.4f}" if c in delta_cols else "{:.4f}" for c in num_cols})
    .hide(axis="index")
)

# Win / Tie / Loss using Master Notebook's exact +/- 0.02 threshold
def wtl(a, b):
    beat = int(((a - b) > 0.02).sum())
    tie  = int((np.abs(a - b) <= 0.02).sum())
    lose = int(((a - b) < -0.02).sum())
    return beat, tie, lose

score_rows = []
comparisons = [
    ("Ours EnsV2(6D,32ch) vs Paper BestSup", "Ours_Ensemble_V2_32ch", "Paper_BestPretrainedSup"),
    ("Ours Cent32(6A,32ch) vs Paper BestSup", "Ours_Centralized_32ch", "Paper_BestPretrainedSup"),
    ("Ours Local32(6B,32ch) vs Paper BestSup", "Ours_LocalOnly_32ch", "Paper_BestPretrainedSup"),
    ("Ours FedPer32(6C,32ch) vs Paper BestSup", "Ours_Federated_FedPer_32ch", "Paper_BestPretrainedSup"),
    ("Ours EnsV2(6D,32ch) vs MasterNB BestPerVol", "Ours_Ensemble_V2_32ch", "MasterNB_BestPerVol"),
    ("Ours Cent32(6A,32ch) vs MasterNB BestPerVol", "Ours_Centralized_32ch", "MasterNB_BestPerVol"),
    ("Ours Local32(6B,32ch) vs MasterNB BestPerVol", "Ours_LocalOnly_32ch", "MasterNB_BestPerVol"),
    ("Ours FedPer32(6C,32ch) vs MasterNB BestPerVol", "Ours_Federated_FedPer_32ch", "MasterNB_BestPerVol"),
    ("ABLAT: Cent 32ch(6A) vs Cent 24ch(4A)", "Ours_Centralized_32ch", "Ours_Centralized_TTA_Cal"),
    ("ABLAT: FedPer 32ch(6C) vs FedPer 24ch R14(5B)", "Ours_Federated_FedPer_32ch", "Ours_Federated_FedPer_R14"),
    ("ABLAT: FedPer 32ch(6C) vs FedProx(Stage 3)", "Ours_Federated_FedPer_32ch", "Ours_Federated_FedProx"),
    ("ABLAT: EnsV2 32ch(6D) vs Ens 24ch(5A)", "Ours_Ensemble_V2_32ch", "Ours_Ensemble_CentLocal_Cal"),
]
for label, m_a, m_b in comparisons:
    for mname, piv in [("W-F1", piv_f1), ("W-IoU", piv_iou), ("W-SEG", piv_seg)]:
        b, t, l = wtl(piv[m_a], piv[m_b])
        score_rows.append({
            "Comparison": label,
            "Metric": mname,
            "Mean_A": round(float(piv[m_a].mean()), 4),
            "Mean_B": round(float(piv[m_b].mean()), 4),
            "Mean_Delta": round(float((piv[m_a] - piv[m_b]).mean()), 4),
            "BEAT (>+0.02)": b,
            "TIE (|d|<=0.02)": t,
            "LOSE (<-0.02)": l,
        })

df_scores = pd.DataFrame(score_rows)
df_scores.to_csv(OUT_DIR / "win_tie_loss_scorecards.csv", index=False)
display(HTML("<h3>Table 3 — Head-to-Head Win / Tie / Loss Scorecards (+/- 0.02 threshold)</h3>"))
display(df_scores.style.format({"Mean_A": "{:.4f}", "Mean_B": "{:.4f}", "Mean_Delta": "{:+.4f}"}).hide(axis="index"))
"""

CELL_4_PLOTS = r"""
# ==================================================================
# KAGGLE-FRIENDLY PUBLICATION CHARTS (CRISP FONTS, ZERO CLIPPING)
# Sized specifically for Kaggle's inline notebook viewer (~920px wide)
# so every title, legend, bar value, and axis tick is sharp & readable.
# ==================================================================
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "grid.color": "#E2E8F0",
    "font.size": 10.5,
})

# ------------------------------------------------------------------
# FIGURE 1: Grand Mean Leaderboard across W-F1, W-IoU, W-SEG
# ------------------------------------------------------------------
plot_methods = [
    ("Paper_Human",                "Paper: Human (Upper Bound)", "#334155"),
    ("Ours_Ensemble_V2_32ch",      "Ours: Ensemble V2 32ch (6D)","#B91C1C"),
    ("Ours_Centralized_32ch",      "Ours: Cent 32ch (Stage 6A)", "#1E40AF"),
    ("Ours_LocalOnly_32ch",        "Ours: Local 32ch (Stage 6B)","#065F46"),
    ("Ours_Federated_FedPer_32ch", "Ours: FedPer 32ch (6C)",     "#4C1D95"),
    ("Ours_Ensemble_CentLocal_Cal","Ours: Ensemble 5A (24ch)",   "#EF4444"),
    ("Ours_LocalOnly_TTA_Cal",     "Ours: Local 24ch (TTA+Cal)", "#10B981"),
    ("Ours_Centralized_TTA_Cal",   "Ours: Cent 24ch (TTA+Cal)",  "#3B82F6"),
    ("Ours_Federated_FedPer_R14",  "Ours: FedPer 24ch R14 (5B)", "#7C3AED"),
    ("Ours_Federated_FedPer",      "Ours: FedPer 24ch R10 (4B)", "#A78BFA"),
    ("Ours_LocalOnly_SameSpecies", "Ours: Local 24ch Base (S2)", "#34D399"),
    ("MasterNB_BestPerVol",        "MasterNB: Best-Per-Vol",     "#D97706"),
    ("Paper_BestAnyBaseline",      "Paper T3: Best Any",         "#64748B"),
    ("MasterNB_stardist",          "MasterNB: StarDist",         "#F59E0B"),
    ("Ours_Centralized_ResUNet3D", "Ours: Cent 24ch Base (S1)",  "#93C5FD"),
    ("Paper_BestPretrainedSup",    "Paper T3: Best Pretrained",  "#94A3B8"),
    ("MasterNB_cellpose_cyto",     "MasterNB: Cellpose-cyto",    "#FBBF24"),
    ("Paper_StarDist",             "Paper T3: StarDist",         "#CBD5E1"),
    ("MasterNB_cellpose_nuclei",   "MasterNB: Cellpose-nuc",     "#FCD34D"),
    ("Ours_Federated_FedProx",     "Ours: FedProx Base (S3)",    "#DDD6FE"),
    ("Paper_3D Suite",             "Paper T3: 3D Suite",         "#94A3B8"),
    ("Paper_QCAnet",               "Paper T3: QCAnet",           "#CBD5E1"),
    ("MasterNB_qcanet",            "MasterNB: QCAnet",           "#FDE68A"),
]

sub_mean = df_summary.set_index("method")
fig, axes = plt.subplots(1, 3, figsize=(12.8, 8.8), sharey=True)
y = np.arange(len(plot_methods))
labels = [m[1] for m in plot_methods]
colors = [m[2] for m in plot_methods]

for ax, mkey, title in zip(
    axes,
    ["W_F1", "W_IoU", "W_SEG"],
    ["Mean W-F1\n(Detection)", "Mean W-IoU\n(Foreground)", "Mean W-SEG\n(Instance IoU)"],
):
    vals = [float(sub_mean.loc[m[0], mkey]) for m in plot_methods]
    bars = ax.barh(y, vals, color=colors, edgecolor="#1E293B", linewidth=0.6, height=0.72)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.22)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    for b, v in zip(bars, vals):
        ax.text(v + 0.02, b.get_y() + b.get_height()/2, f"{v:.3f}", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
axes[0].set_yticks(y)
axes[0].set_yticklabels(labels, fontsize=9.5, fontweight="bold")
legend_handles = [
    mpatches.Patch(color="#059669", label="Ours (Trained ResUNet3D, 0-Leakage)"),
    mpatches.Patch(color="#D97706", label="MasterNB (Pretrained Tuned)"),
    mpatches.Patch(color="#64748B", label="NIS3D Paper Table 3"),
]
fig.legend(handles=legend_handles, loc="upper center", ncol=3, frameon=True, fontsize=9.5, bbox_to_anchor=(0.56, 0.94))
plt.suptitle("Grand Benchmark (6-Volume Means, Stages 1-6D): Paper vs Master NB vs Our ResUNet3D", fontsize=12.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0.0, 1, 0.89])
plt.savefig(OUT_DIR / "fig1_overall_mean_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------------
# FIGURES 2a, 2b, 2c: Separate Per-Volume Charts (One Metric Each)
# Why split into 3 charts:
#   Prevents tall vertical cropping in Kaggle viewer; ensures full volume
#   labels stay visible under every chart with zero bar/Human-line collision.
# ------------------------------------------------------------------
short_v = ["Zebrafish_1", "Zebrafish_2", "Drosophila_1", "Drosophila_2", "MusMusculus_1", "MusMusculus_2"]
x = np.arange(len(VOL_ORDER))
bar_defs = [
    ("Paper_BestPretrainedSup",     "Paper Best Pretrained",     "#64748B"),
    ("MasterNB_BestPerVol",         "MasterNB Best-Per-Vol",     "#D97706"),
    ("Ours_Ensemble_V2_32ch",       "Ours Ens V2 32ch (6D)",     "#B91C1C"),
    ("Ours_Centralized_32ch",       "Ours Cent 32ch (6A)",       "#1E40AF"),
    ("Ours_LocalOnly_32ch",         "Ours Local 32ch (6B)",      "#059669"),
    ("Ours_Federated_FedPer_32ch",  "Ours FedPer 32ch (6C)",     "#5B21B6"),
]
w = 0.135

for fname, (mkey, piv), ylabel, title in [
    ("fig2a_per_volume_wf1.png",  ("W_F1",  piv_f1),  "W-F1 (Detection Accuracy)",      "Per-Volume W-F1: Paper Table 3 vs MasterNB vs Our Stage 6 (32ch)"),
    ("fig2b_per_volume_wseg.png", ("W_SEG", piv_seg), "W-SEG (Instance IoU)",           "Per-Volume W-SEG (Instance Segmentation): Paper vs MasterNB vs Stage 6"),
    ("fig2c_per_volume_wiou.png", ("W_IoU", piv_iou), "W-IoU (Foreground Accuracy)",    "Per-Volume W-IoU (Foreground Mask Quality): 3-Way Stage 6 Comparison"),
]:
    fig, ax = plt.subplots(figsize=(12.2, 4.9))
    for idx, (mcol, lbl, col) in enumerate(bar_defs):
        vals = [float(piv.loc[v, mcol]) for v in VOL_ORDER]
        rects = ax.bar(x + (idx - 2.5) * w, vals, w, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.5)
        for r, val in zip(rects, vals):
            if val >= 0.52:
                ax.text(r.get_x() + r.get_width()/2, val - 0.03, f"{val:.2f}",
                        ha="center", va="top", fontsize=7.8, fontweight="bold", color="white", rotation=90)
            else:
                ax.text(r.get_x() + r.get_width()/2, val + 0.02, f"{val:.2f}",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A", rotation=90)
    hvals = [float(piv.loc[v, "Paper_Human"]) for v in VOL_ORDER]
    ax.plot(x, hvals, "D--", color="#0F172A", markersize=6.5, linewidth=1.4, label="Paper Human Upper Bound", zorder=5)
    for xv, hv in zip(x, hvals):
        ax.text(xv, min(hv + 0.035, 1.07), f"{hv:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0F172A")
    ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_v, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.14)
    ax.grid(axis="y", linestyle="--", alpha=0.55)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, fontsize=8.8, frameon=True)
    plt.title(title, fontsize=12, fontweight="bold", pad=54)
    plt.tight_layout()
    plt.savefig(OUT_DIR / fname, dpi=150, bbox_inches="tight")
    plt.show()

# ------------------------------------------------------------------
# FIGURE 3: Dual Heatmap Matrix (Compact 12.2x6.8, Razor-Sharp Fonts)
# ------------------------------------------------------------------
hm_methods = [
    ("Paper_Human",                 "Paper: Human"),
    ("Ours_Ensemble_V2_32ch",       "Ours: Ens V2 32ch (6D)"),
    ("Ours_Centralized_32ch",       "Ours: Cent 32ch (6A)"),
    ("Ours_LocalOnly_32ch",         "Ours: Local 32ch (6B)"),
    ("Ours_Federated_FedPer_32ch",  "Ours: FedPer 32ch (6C)"),
    ("Ours_Ensemble_CentLocal_Cal", "Ours: Ensemble 5A (24ch)"),
    ("Ours_LocalOnly_TTA_Cal",      "Ours: Local 24ch (4A)"),
    ("Ours_Centralized_TTA_Cal",    "Ours: Cent 24ch (4A)"),
    ("Ours_Federated_FedPer_R14",   "Ours: FedPer R14 (5B)"),
    ("Ours_Federated_FedPer",       "Ours: FedPer R10 (4B)"),
    ("Ours_LocalOnly_SameSpecies",  "Ours: Local Base (S2)"),
    ("Ours_Centralized_ResUNet3D",  "Ours: Cent Base (S1)"),
    ("Ours_Federated_FedProx",      "Ours: FedProx FL (S3)"),
    ("MasterNB_BestPerVol",         "MasterNB: BestPerVol"),
    ("MasterNB_stardist",          "MasterNB: StarDist"),
    ("MasterNB_cellpose_cyto",     "MasterNB: Cellpose-c"),
    ("MasterNB_cellpose_nuclei",   "MasterNB: Cellpose-n"),
    ("MasterNB_qcanet",            "MasterNB: QCAnet"),
    ("Paper_StarDist",             "Paper: StarDist"),
    ("Paper_3D Suite",             "Paper: 3D Suite"),
    ("Paper_Cellpose_cyto",        "Paper: Cellpose-c"),
    ("Paper_Cellpose_nuclei",      "Paper: Cellpose-n"),
    ("Paper_QCAnet",               "Paper: QCAnet"),
]

fig, axes = plt.subplots(1, 2, figsize=(12.6, 8.8), sharey=True)
col_lbls = ["Zf1", "Zf2", "Dr1", "Dr2", "Mm1", "Mm2", "MEAN"]

for ax, piv, title in zip(axes, [piv_f1, piv_seg], ["W-F1 Heatmap (Detection)", "W-SEG Heatmap (Instance IoU)"]):
    mat = np.array([[float(piv.loc[v, m[0]]) for v in VOL_ORDER] for m in hm_methods])
    means = mat.mean(axis=1, keepdims=True)
    mat_full = np.hstack([mat, means])
    im = ax.imshow(mat_full, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(col_lbls)))
    ax.set_xticklabels(col_lbls, fontsize=9.5, fontweight="bold")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
    ax.axvline(5.5, color="#0F172A", linewidth=2)
    for r in range(mat_full.shape[0]):
        for c in range(mat_full.shape[1]):
            v = mat_full[r, c]
            txt_col = "white" if v > 0.56 else "#0F172A"
            ax.text(c, r, f"{v:.3f}", ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold" if c == 6 else "normal")
axes[0].set_yticks(np.arange(len(hm_methods)))
axes[0].set_yticklabels([m[1] for m in hm_methods], fontsize=9.5, fontweight="bold")
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.72, pad=0.02, label="Score (0.0 - 1.0)")
plt.suptitle("Complete Method x Volume Matrix: Paper Table 3 vs Master Notebook vs Our ResUNet3D", fontsize=12.5, fontweight="bold", y=0.98)
plt.savefig(OUT_DIR / "fig3_all_methods_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------------
# FIGURE 4a: Detection vs Segmentation Pareto Frontier (Dedicated Wide Canvas)
# ------------------------------------------------------------------
fig, ax1 = plt.subplots(figsize=(12.2, 6.8))
scatter_pts = [
    ("Paper_Human",                 "Paper Human",          "#334155", "*"),
    ("Ours_Ensemble_V2_32ch",       "Ours Ens V2 32ch (6D)","#B91C1C", "P"),
    ("Ours_Centralized_32ch",       "Ours Cent 32ch (6A)",  "#1E40AF", "s"),
    ("Ours_LocalOnly_32ch",         "Ours Local 32ch (6B)", "#065F46", "o"),
    ("Ours_Federated_FedPer_32ch",  "Ours FedPer 32ch (6C)","#4C1D95", "D"),
    ("Ours_Ensemble_CentLocal_Cal", "Ours Ensemble 5A",     "#EF4444", "P"),
    ("Ours_LocalOnly_TTA_Cal",      "Ours Local 24ch (4A)", "#10B981", "o"),
    ("Ours_Centralized_TTA_Cal",    "Ours Cent 24ch (4A)",  "#3B82F6", "s"),
    ("Ours_Federated_FedPer_R14",   "Ours FedPer R14 (5B)", "#7C3AED", "D"),
    ("Ours_Federated_FedPer",       "Ours FedPer R10 (4B)", "#A78BFA", "D"),
    ("Ours_LocalOnly_SameSpecies",  "Ours Local Base (S2)", "#34D399", "o"),
    ("Ours_Centralized_ResUNet3D",  "Ours Cent Base (S1)",  "#93C5FD", "s"),
    ("Ours_Federated_FedProx",      "Ours FedProx (S3)",    "#C4B5FD", "D"),
    ("MasterNB_BestPerVol",         "MasterNB BestPerVol",  "#D97706", "^"),
    ("MasterNB_stardist",           "MasterNB StarDist",    "#F59E0B", "^"),
    ("MasterNB_cellpose_cyto",      "MasterNB Cellpose-c",  "#FBBF24", "^"),
    ("Paper_BestPretrainedSup",     "Paper BestSup",        "#64748B", "v"),
    ("Paper_BestAnyBaseline",       "Paper BestAny",        "#475569", "v"),
    ("Paper_StarDist",              "Paper StarDist",       "#94A3B8", "v"),
    ("Paper_3D Suite",              "Paper 3D Suite",       "#CBD5E1", "v"),
    ("Paper_QCAnet",                "Paper QCAnet",         "#94A3B8", "X"),
    ("MasterNB_qcanet",             "MasterNB QCAnet",      "#FDE68A", "X"),
]
# Explicit (tx, ty, ha) so text extends AWAY from data points (zero collisions!)
LABEL_POS = {
    "Paper_Human":                 (0.91, 0.85, "right"),
    "Ours_Ensemble_V2_32ch":       (0.90, 0.72, "left"),
    "Ours_Centralized_32ch":       (0.90, 0.65, "left"),
    "Ours_LocalOnly_32ch":         (0.90, 0.58, "left"),
    "Ours_Federated_FedPer_32ch":  (0.90, 0.51, "left"),
    "Ours_Ensemble_CentLocal_Cal": (0.90, 0.44, "left"),
    "Ours_Centralized_TTA_Cal":    (0.90, 0.37, "left"),
    "Ours_LocalOnly_TTA_Cal":      (0.90, 0.30, "left"),
    "Ours_Federated_FedPer_R14":   (0.90, 0.23, "left"),
    "Ours_Federated_FedPer":       (0.90, 0.16, "left"),
    "MasterNB_BestPerVol":         (0.90, 0.09, "left"),
    "Paper_BestAnyBaseline":       (0.90, 0.02, "left"),
    "MasterNB_stardist":           (0.63, 0.02, "left"),
    "Paper_3D Suite":              (0.58, 0.09, "right"),
    "Ours_LocalOnly_SameSpecies":  (0.61, 0.56, "right"),
    "Ours_Centralized_ResUNet3D":  (0.55, 0.48, "right"),
    "MasterNB_cellpose_cyto":      (0.50, 0.40, "right"),
    "Paper_BestPretrainedSup":     (0.49, 0.32, "right"),
    "Paper_StarDist":              (0.47, 0.24, "right"),
    "Ours_Federated_FedProx":      (0.46, 0.16, "right"),
    "Paper_QCAnet":                (0.31, 0.14, "right"),
    "MasterNB_qcanet":             (0.28, 0.02, "left"),
}
for mcode, lbl, col, mrk in scatter_pts:
    fx = float(sub_mean.loc[mcode, "W_F1"])
    sy = float(sub_mean.loc[mcode, "W_SEG"])
    sz = 240 if ("32ch" in mcode or "Ensemble" in mcode or "TTA_Cal" in mcode or "FedPer" in mcode or mcode == "Paper_Human") else 115
    ax1.scatter(fx, sy, c=col, marker=mrk, s=sz, edgecolors="#0F172A", linewidth=1.0, zorder=4)
    tx, ty, ha = LABEL_POS[mcode]
    is_hi = ("32ch" in mcode or "Ensemble" in mcode or "TTA_Cal" in mcode or "FedPer" in mcode)
    ax1.annotate(
        f"{lbl} ({fx:.3f}, {sy:.3f})", (fx, sy), xytext=(tx, ty), ha=ha, va="center",
        arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.85, shrinkA=3, shrinkB=5),
        fontsize=8.3, fontweight="bold" if is_hi else "normal", zorder=5,
    )

ax1.set_xlabel("Mean W-F1 (Nuclei Detection)", fontsize=11, fontweight="bold")
ax1.set_ylabel("Mean W-SEG (Instance Boundary IoU)", fontsize=11, fontweight="bold")
ax1.set_title("Detection vs Instance Segmentation Frontier: Stages 1-6D (24ch -> 32ch Suite) vs Baselines", fontsize=12, fontweight="bold", pad=10)
ax1.set_xlim(0.10, 1.32)
ax1.set_ylim(-0.04, 0.94)
ax1.grid(True, linestyle="--", alpha=0.55)
plt.tight_layout()
plt.savefig(OUT_DIR / "fig4a_pareto_frontier.png", dpi=150, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------------
# FIGURE 4b: Stage 3 FedProx vs FedPer 24ch (R1-14) vs FedPer 32ch (R1-12)
# ------------------------------------------------------------------
df_fedper_all_hist = pd.concat([df_fedper_hist, df_fedper_r14_hist], ignore_index=True).sort_values("round")
fig, ax2 = plt.subplots(figsize=(11.4, 5.2))
ax2.plot(df_fl_hist["round"], df_fl_hist["mean_client_loss"], "o:", color="#F87171", linewidth=1.7, markersize=4.5, label="Stage 3 FedProx 24ch Loss (R1-10)")
ax2.plot(df_fedper_all_hist["round"], df_fedper_all_hist["mean_client_loss"], "o--", color="#DC2626", linewidth=1.9, markersize=5, label="Stage 4B+5B FedPer 24ch Loss (R1-14)")
ax2.plot(df_fedper32_hist["round"], df_fedper32_hist["mean_client_loss"], "o-", color="#991B1B", linewidth=2.4, markersize=6, label="Stage 6C FedPer 32ch Loss (R1-12)")
ax2_t = ax2.twinx()
ev_fp = df_fl_hist.dropna(subset=["mean_W_F1"])
ev_per = df_fedper_all_hist.dropna(subset=["mean_W_F1"])
ev_per32 = df_fedper32_hist.dropna(subset=["mean_W_F1"])
ax2_t.plot(ev_fp["round"], ev_fp["mean_W_F1"], "s:", color="#A78BFA", linewidth=1.9, markersize=5, label="FedProx 24ch W-F1 (0.541)")
ax2_t.plot(ev_per["round"], ev_per["mean_W_F1"], "s--", color="#7C3AED", linewidth=2.2, markersize=6, label="FedPer 24ch R1-14 W-F1 (0.800)")
ax2_t.plot(ev_per32["round"], ev_per32["mean_W_F1"], "s-", color="#4C1D95", linewidth=2.8, markersize=7.5, label="FedPer 32ch R1-12 W-F1 (0.8315!)")
ax2_t.plot(ev_per32["round"], ev_per32["mean_W_SEG"], "^-", color="#059669", linewidth=2.3, markersize=6.5, label="FedPer 32ch W-SEG (0.4312!)")
ax2_t.axhline(float(sub_mean.loc["Paper_BestPretrainedSup", "W_F1"]), color="#64748B", linestyle=":", linewidth=1.6, label=f"Paper BestSup W-F1 ({sub_mean.loc['Paper_BestPretrainedSup','W_F1']:.3f})")
ax2_t.axhline(float(sub_mean.loc["MasterNB_BestPerVol", "W_F1"]), color="#D97706", linestyle="-.", linewidth=1.6, label=f"MasterNB BestPerVol W-F1 ({sub_mean.loc['MasterNB_BestPerVol','W_F1']:.3f})")
ax2.set_xlabel("Federated Learning Round", fontsize=11, fontweight="bold")
ax2.set_ylabel("Mean Client Loss", color="#991B1B", fontsize=11, fontweight="bold")
ax2_t.set_ylabel("Test Evaluation Score (W-F1 / W-SEG)", color="#4C1D95", fontsize=11, fontweight="bold")
ax2.set_xticks(df_fedper_all_hist["round"])
ax2_t.set_ylim(0.10, 0.92)
ax2.set_title("Federated Learning Progression: FedProx 24ch (0.541) -> FedPer 24ch R14 (0.800) -> FedPer 32ch R12 (0.832)", fontsize=11.4, fontweight="bold", pad=10)
ax2.grid(True, linestyle="--", alpha=0.55)
h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2_t.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.2, frameon=True)
plt.tight_layout()
plt.savefig(OUT_DIR / "fig4b_fl_convergence.png", dpi=150, bbox_inches="tight")
plt.show()
"""

CELL_5_REPORT = r"""
# ==================================================================
# PROTOCOL AUDIT + EXPORT CLEAN MARKDOWN REPORT ON KAGGLE
# ==================================================================
audit = pd.DataFrame([
    {
        "Benchmark Source": "NIS3D Paper (Table 3)",
        "Models": "3D Suite, Vaa3D, Cellpose, StarDist, QCAnet",
        "Training on NIS3D": "None (Pretrained / Unsupervised)",
        "Evaluation Split": "Full-volume (paper Section 4; suggestive split proposed for future supervised training)",
        "Leakage / Optimism Risk": "Baseline reference",
        "Mean W-F1 / W-SEG": f"{df_summary.set_index('method').loc['Paper_BestPretrainedSup','W_F1']:.4f} / {df_summary.set_index('method').loc['Paper_BestPretrainedSup','W_SEG']:.4f} (BestSup)",
    },
    {
        "Benchmark Source": "consolidated-master-notebook",
        "Models": "Cellpose_cyto, Cellpose_nuclei, StarDist, QCAnet (Chainer->PyTorch port)",
        "Training on NIS3D": "None (Pretrained + per-volume diameter tuning)",
        "Evaluation Split": "in-image/test (highest W-F1 selected across runs for 13/24 cells)",
        "Leakage / Optimism Risk": "Optimistic test-half best-of-N selection (acknowledged in notebook caveats)",
        "Mean W-F1 / W-SEG": f"{df_summary.set_index('method').loc['MasterNB_BestPerVol','W_F1']:.4f} / {df_summary.set_index('method').loc['MasterNB_BestPerVol','W_SEG']:.4f} (Best-of-4)",
    },
    {
        "Benchmark Source": "Ours: nis3d-fl-benchmark (Stages 1-6D)",
        "Models": "NIS3D_ResUNet3D (24ch Stages 1-5B + Upgraded 32ch Stages 6A-6D + 4-Flip TTA + Simplex Ensemble)",
        "Training on NIS3D": "Trained from scratch ONLY on in-image/train; Ensemble weights & Watershed calibrated ONLY on train",
        "Evaluation Split": "Unseen in-image/test, single evaluation, 0 test-time GT/conf masking",
        "Leakage / Optimism Risk": "Strictly zero-leakage across all training, ensembling & post-processing stages",
        "Mean W-F1 / W-SEG": (
            f"EnsV2_32ch(6D) {df_summary.set_index('method').loc['Ours_Ensemble_V2_32ch','W_F1']:.4f}/{df_summary.set_index('method').loc['Ours_Ensemble_V2_32ch','W_SEG']:.4f} | "
            f"Cent32(6A) {df_summary.set_index('method').loc['Ours_Centralized_32ch','W_F1']:.4f}/{df_summary.set_index('method').loc['Ours_Centralized_32ch','W_SEG']:.4f} | "
            f"Loc32(6B) {df_summary.set_index('method').loc['Ours_LocalOnly_32ch','W_F1']:.4f}/{df_summary.set_index('method').loc['Ours_LocalOnly_32ch','W_SEG']:.4f} | "
            f"FedPer32(6C) {df_summary.set_index('method').loc['Ours_Federated_FedPer_32ch','W_F1']:.4f}/{df_summary.set_index('method').loc['Ours_Federated_FedPer_32ch','W_SEG']:.4f}"
        ),
    },
])
display(HTML("<h3>Table 4 — Scientific Protocol & Leakage Audit</h3>"))
display(audit.style.hide(axis="index"))
audit.to_csv(OUT_DIR / "protocol_audit.csv", index=False)

report_md = [
    "# NIS3D Complete Comparison Report",
    "Paper Table 3 vs `consolidated-master-notebook-for-nis3d-benchmark` vs Our Clean `NIS3D_ResUNet3D` (Stages 1-6D)",
    "",
    "## 1. Grand Mean Leaderboard (All 6 Volumes)",
    "```",
    df_summary.to_string(index=False),
    "```",
    "",
    "## 2. Per-Volume 3-Way Head-to-Head",
    "```",
    df_head.to_string(index=False),
    "```",
    "",
    "## 3. Win / Tie / Loss Scorecards (+/- 0.02)",
    "```",
    df_scores.to_string(index=False),
    "```",
    "",
    "## 4. Scientific Protocol Audit",
    "```",
    audit.to_string(index=False),
    "```",
]
(OUT_DIR / "COMPARISON_REPORT.md").write_text("\n".join(report_md), encoding="utf-8")
print("Saved all comparison outputs to:", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  - {p.name} ({p.stat().st_size:,} bytes)")
"""

CELL_6_CLOSING_MD = r"""
---
## Closing AI Handover & Architectural Summary (Stages 1–6D Complete)

### Final Scientific Takeaways
1. **Clean Superiority Across ALL Paradigms (Zero Test Leakage):**
   - **`Ours_Ensemble_V2_32ch` (Stage 6D Flagship):** **`0.8694` `W-F1`**, **`0.4905` `W-SEG`**, **`0.6830` `W-IoU`** (All-time #1 across every metric & beats Paper BestSup `+0.2046` `W-F1` / `+0.2090` `W-SEG`, and MasterNB BestPerVol `+0.1099` `W-F1` / `+0.1945` `W-SEG`!)
   - **`Ours_Centralized_32ch` (Stage 6A):** **`0.8694` `W-F1`**, **`0.4895` `W-SEG`** (balanced cross-species sampling + `BND_LOSS_W=1.5 / DIST_LOSS_W=2.5`)
   - **`Ours_LocalOnly_32ch` (Stage 6B):** **`0.8458` `W-F1`**, **`0.4438` `W-SEG`** (`Zebrafish_1 = 0.9393 W-F1 / 0.5750 W-SEG`)
   - **`Ours_Federated_FedPer_32ch` (Stage 6C):** **`0.8315` `W-F1`**, **`0.4312` `W-SEG`** (`Zebrafish_2 = 0.8552`, `MusMusculus_1 = 0.8060` — privacy-preserving FL beating MasterNB `+0.0720` `W-F1` & `+0.1352` `W-SEG`!)
2. **Federated Learning Breakthrough (`FedProx 24ch -> FedPer 24ch R14 -> FedPer 32ch R12`):** Privacy-preserving FL progressed `0.5410 -> 0.7780 -> 0.7995 ->` **`0.8315 W-F1`** (`0.4312 W-SEG`) by switching to Equal `1/3` client weighting + Shared Encoder + Personalized Species Decoder (`FedPer`) at `32ch` width.
3. **Why 3-Way Simplex Ensemble (`Stage 6D`) Works:** On `in-image/train`, simplex search automatically selected `Cent 32ch` alone (`Drosophila_1`, `MusMusculus_2`), `Cent+Local` (`Drosophila_2`), `Local+FedPer` (`MusMusculus_1 = 0.7960`), `Cent+FedPer` (`Zebrafish_2 = 0.8491`), and a true 3-way mix `(0.25, 0.50, 0.25)` on `Zebrafish_1 (0.9386)` — yielding the highest `W-IoU (0.6830)` and `W-SEG (0.4905)` overall.
"""

nb = {
    "cells": [
        md_cell(CELL_0_MD),
        code_cell(CELL_1_LOAD),
        code_cell(CELL_2_SUMMARY),
        code_cell(CELL_3_PER_VOL),
        code_cell(CELL_4_PLOTS),
        code_cell(CELL_5_REPORT),
        md_cell(CELL_6_CLOSING_MD),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"[OK] Built {OUT_NB} ({len(nb['cells'])} cells)")
