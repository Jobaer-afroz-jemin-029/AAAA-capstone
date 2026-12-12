"""
NIS3D Post-Run Stage Consolidation & Summary Script (Stages 1-6D)
=================================================================
What this script does:
  Merges local backup outputs from ALL quota-safe Kaggle GPU stages
  (Stage 1 Base, Stage 2 Local, Stage 3 FedProx, Stage 4A TTA+Cal, Stage 4B FedPer,
   Stage 5A Ensemble Fast, Stage 5B FedPer R14, Stage 6A Cent 32ch, Stage 6B Local 32ch,
   Stage 6C FedPer 32ch, Stage 6D Ensemble V2 32ch)
  together with NIS3D Paper Table 3 references into `consolidated_final/`:
    - FINAL_CONSOLIDATED_TABLE.csv (78 rows: 13 methods x 6 unseen test volumes)
    - FINAL_MEAN_SUMMARY.csv       (6-volume mean comparison)
    - FINAL_REPORT.md              (AI/human handover summary)

Research Vision Context:
  Designed so each training stage runs independently on Kaggle T4 without session
  timeouts, backs up artifacts both locally and to `jobaerafrozjemin/nis3d-fl-results-backup`,
  and feeds directly into `comparison_report/nis3d-complete-comparison.ipynb` for
  complete 3-way evaluation against Paper Table 3 and `consolidated-master-notebook`.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
BACKUPS = BASE / "backups"
OUT = BASE / "consolidated_final"
OUT.mkdir(parents=True, exist_ok=True)

VOL_ORDER = [
    "Zebrafish_1",
    "Zebrafish_2",
    "Drosophila_1",
    "Drosophila_2",
    "MusMusculus_1",
    "MusMusculus_2",
]

# Read Stage 1, 2, 3, 4A, 4B CSVs produced strictly on unseen in-image/test split
df_cent = pd.read_csv(BACKUPS / "stage1_centralized" / "nis3d_fl_out" / "results" / "centralized_results.csv")
df_loc = pd.read_csv(BACKUPS / "stage2_local_only" / "nis3d_fl_out" / "results" / "local_results.csv")
df_fl = pd.read_csv(BACKUPS / "stage3_fl_fedprox" / "nis3d_fl_out" / "results" / "fl_final_results.csv")
df_fl["tag"] = "Federated_FEDPROX"

df_cent_cal = pd.read_csv(BACKUPS / "stage4a_calibrated_tta" / "nis3d_fl_out" / "results" / "centralized_calibrated_results.csv")
df_loc_cal = pd.read_csv(BACKUPS / "stage4a_calibrated_tta" / "nis3d_fl_out" / "results" / "local_calibrated_results.csv")
df_fedper = pd.read_csv(BACKUPS / "stage4b_fedper_equal" / "nis3d_fl_out" / "results" / "fedper_final_results.csv")
df_fedper["tag"] = "Federated_FEDPER_Equal_Cal"

df_ens = pd.read_csv(BACKUPS / "stage5a_ensemble_fast" / "nis3d_fl_out" / "results" / "ensemble_fast_results.csv")
df_ens["tag"] = "Ensemble_Fast_TTA"
df_fedper_r14 = pd.read_csv(BACKUPS / "stage5b_fedper_r14" / "nis3d_fl_out" / "results" / "fedper_r14_results.csv")
df_fedper_r14["tag"] = "Federated_FEDPER_R14_Cal"

df_cent32 = pd.read_csv(BACKUPS / "stage6a_cent_32ch" / "nis3d_fl_out" / "results" / "centralized_results.csv")
df_cent32["tag"] = "Centralized_32ch_TTA_Cal"
df_loc32 = pd.read_csv(BACKUPS / "stage6b_local_32ch" / "nis3d_fl_out" / "results" / "local_results.csv")
df_loc32["tag"] = "LocalOnly_32ch_TTA_Cal"
df_fedper32 = pd.read_csv(BACKUPS / "stage6c_fedper_32ch" / "nis3d_fl_out" / "results" / "fedper_32ch_results.csv")
df_fedper32["tag"] = "Federated_FEDPER_32ch_TTA_Cal"
df_ens32 = pd.read_csv(BACKUPS / "stage6d_ensemble_32ch" / "nis3d_fl_out" / "results" / "ensemble_v2_32ch_results.csv")
df_ens32["tag"] = "Ensemble_V2_32ch_TTA"

# Paper Table 3 best pre-trained method per volume (from NIS3D PDF Table 3)
PAPER_BEST = {
    "Zebrafish_1":   {"method": "StarDist (Paper T3)",      "W_F1": 0.586, "W_Prec": 0.770, "W_Recall": 0.473, "W_IoU": 0.263, "W_SEG": 0.192},
    "Zebrafish_2":   {"method": "Cellpose_cyto (Paper T3)", "W_F1": 0.661, "W_Prec": 0.949, "W_Recall": 0.507, "W_IoU": 0.492, "W_SEG": 0.237},
    "Drosophila_1":  {"method": "StarDist (Paper T3)",      "W_F1": 0.924, "W_Prec": 0.881, "W_Recall": 0.972, "W_IoU": 0.691, "W_SEG": 0.586},
    "Drosophila_2":  {"method": "StarDist (Paper T3)",      "W_F1": 0.684, "W_Prec": 0.526, "W_Recall": 0.979, "W_IoU": 0.563, "W_SEG": 0.325},
    "MusMusculus_1": {"method": "StarDist (Paper T3)",      "W_F1": 0.594, "W_Prec": 0.789, "W_Recall": 0.476, "W_IoU": 0.256, "W_SEG": 0.191},
    "MusMusculus_2": {"method": "StarDist (Paper T3)",      "W_F1": 0.540, "W_Prec": 0.549, "W_Recall": 0.531, "W_IoU": 0.311, "W_SEG": 0.158},
}

paper_rows = []
for v in VOL_ORDER:
    p = PAPER_BEST[v]
    paper_rows.append({
        "tag": "Paper_Table3_BestPretrained",
        "volume": v,
        "split": "full-vol (paper)",
        "W_F1": p["W_F1"],
        "W_Prec": p["W_Prec"],
        "W_Recall": p["W_Recall"],
        "W_IoU": p["W_IoU"],
        "W_SEG": p["W_SEG"],
        "note": p["method"],
    })
df_paper = pd.DataFrame(paper_rows)

df_ours = pd.concat([
    df_cent, df_loc, df_fl,
    df_cent_cal, df_loc_cal, df_fedper,
    df_ens, df_fedper_r14,
    df_cent32, df_loc32, df_fedper32, df_ens32,
], ignore_index=True)
df_ours["note"] = ""
df_all = pd.concat([df_paper, df_ours], ignore_index=True)

cols = ["tag", "volume", "split", "W_F1", "W_Prec", "W_Recall", "W_IoU", "W_SEG", "FP", "n_det", "n_gt_defined", "n_matched", "time_s", "note"]
for c in cols:
    if c not in df_all.columns:
        df_all[c] = np.nan
df_all = df_all[cols]

out_csv = OUT / "FINAL_CONSOLIDATED_TABLE.csv"
df_all.to_csv(out_csv, index=False)
print(f"[OK] Saved {out_csv}")

ALL_TAGS = [
    "Ensemble_V2_32ch_TTA",
    "Centralized_32ch_TTA_Cal",
    "LocalOnly_32ch_TTA_Cal",
    "Federated_FEDPER_32ch_TTA_Cal",
    "Ensemble_Fast_TTA",
    "LocalOnly_TTA_Cal",
    "Centralized_TTA_Cal",
    "Federated_FEDPER_R14_Cal",
    "Federated_FEDPER_Equal_Cal",
    "LocalOnly_SameSpecies",
    "Paper_Table3_BestPretrained",
    "Centralized_ResUNet3D",
    "Federated_FEDPROX",
]

# Mean summary across all 6 volumes
summary_rows = []
for tag in ALL_TAGS:
    sub = df_all[df_all["tag"] == tag]
    summary_rows.append({
        "Method": tag,
        "Mean_W_F1": round(float(sub["W_F1"].mean()), 4),
        "Mean_W_Prec": round(float(sub["W_Prec"].mean()), 4),
        "Mean_W_Recall": round(float(sub["W_Recall"].mean()), 4),
        "Mean_W_IoU": round(float(sub["W_IoU"].mean()), 4),
        "Mean_W_SEG": round(float(sub["W_SEG"].mean()), 4),
    })
df_sum = pd.DataFrame(summary_rows)
df_sum.to_csv(OUT / "FINAL_MEAN_SUMMARY.csv", index=False)
print("\n=== MEAN ACROSS ALL 6 VOLUMES ===")
print(df_sum.to_string(index=False))

# Generate clean comparison chart if matplotlib is available
try:
    import matplotlib.pyplot as plt
    tags_plot = ["Paper_Table3_BestPretrained", "Federated_FEDPER_32ch_TTA_Cal", "LocalOnly_32ch_TTA_Cal", "Centralized_32ch_TTA_Cal", "Ensemble_V2_32ch_TTA"]
    labels_short = {
        "Paper_Table3_BestPretrained": "Paper Pretrained Best",
        "Federated_FEDPER_32ch_TTA_Cal": "FedPer 32ch (Stage 6C)",
        "LocalOnly_32ch_TTA_Cal": "Local 32ch (Stage 6B)",
        "Centralized_32ch_TTA_Cal": "Cent 32ch (Stage 6A)",
        "Ensemble_V2_32ch_TTA": "Ensemble V2 32ch (Stage 6D)",
    }
    colors = ["#94A3B8", "#8B5CF6", "#10B981", "#2563EB", "#DC2626"]
    short_vol = {"Zebrafish_1": "Zf1", "Zebrafish_2": "Zf2", "Drosophila_1": "Dr1",
                 "Drosophila_2": "Dr2", "MusMusculus_1": "Mm1", "MusMusculus_2": "Mm2"}

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), sharey=True)
    x = np.arange(len(VOL_ORDER))
    w = 0.16
    for ax, metric in zip(axes, ["W_F1", "W_IoU", "W_SEG"]):
        for idx, (t, col) in enumerate(zip(tags_plot, colors)):
            vals = [float(df_all[(df_all["tag"] == t) & (df_all["volume"] == v)][metric].iloc[0]) for v in VOL_ORDER]
            ax.bar(x + (idx - 2.0) * w, vals, w, label=labels_short[t], color=col)
        ax.set_title(metric.replace("_", "-"), fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([short_vol[v] for v in VOL_ORDER])
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    plt.suptitle("NIS3D Clean Benchmark (Stages 1-6D): Paper Best vs 32ch FedPer / Local / Cent / Ensemble V2", fontsize=13, fontweight="bold")
    plt.tight_layout()
    chart_path = OUT / "final_all_methods_comparison.png"
    plt.savefig(chart_path, dpi=140)
    plt.close()
    print(f"[OK] Saved {chart_path}")
except Exception as e:
    print(f"[WARN] Could not render chart locally: {e}")

# Write FINAL_REPORT.md
piv_f1 = df_all.pivot(index="volume", columns="tag", values="W_F1").loc[VOL_ORDER, ALL_TAGS]
piv_seg = df_all.pivot(index="volume", columns="tag", values="W_SEG").loc[VOL_ORDER, ALL_TAGS]

lines = [
    "# NIS3D Final Consolidated Benchmark Report (Stages 1-6D, Zero-Leakage)",
    "",
    "## Setup & Scientific Integrity",
    "- **Dataset**: NIS3D (`in-image` official split: train on `in-image/train`, evaluate on unseen `in-image/test`).",
    "- **Preprocessing**: `Zebrafish_1` (`2.5 x 0.43 x 0.43 um`) resampled to `1.0 um` isotropic; volume-level `1-99` percentile normalization.",
    "- **Masking Integrity**: Background (`conf==0`) kept in training (`weight=1.0`); undefined masks (`conf==1`) excluded in loss (`weight=0.0`) and evaluation (`>50%` overlap rule). Zero test-time GT/conf masking.",
    "- **Base Models (Stages 1-5B)**: `NIS3D_ResUNet3D` (`base_c=24`, `InstanceNorm3d`, 3 heads: Foreground + Boundary + Padded EDT Center Distance) + Gaussian sliding window + Watershed.",
    "- **Stage 4A Upgrade (`CALIBRATE_SAVED`)**: 4-flip Test-Time Augmentation (`TTA`) + zero-leakage `in-image/train`-calibrated Watershed post-processing.",
    "- **Stage 4B Upgrade (`FEDPER_EQUAL`)**: 3 Non-IID species clients with Equal `1/3` Weighting + Personalized Species Decoder (`FedPer`), `mu=0.005`, Rounds 1-10.",
    "- **Stage 5A Upgrade (`ENSEMBLE_FAST`)**: Zero-retrain per-volume `in-image/train`-selected `Local + Centralized` probability ensemble (`alpha_local`) + TTA.",
    "- **Stage 5B Upgrade (`FEDPER_WARMSTART`)**: Warm-started from Stage 4B R10 for Rounds 11-14 (`lr=3e-4` cosine decay) + TTA + Train-Calibrated Watershed.",
    "- **Stage 6A (`UPGRADED_CENT_32CH`)**: Higher-capacity `base_c=32` + `BALANCED_SAMPLING` across species + `BND_LOSS_W=1.5 / DIST_LOSS_W=2.5` + `4-Flip TTA` + train-calibrated Watershed.",
    "- **Stage 6B (`UPGRADED_LOCAL_32CH`)**: Higher-capacity `base_c=32` per-species specialists + `4-Flip TTA` + train-calibrated Watershed.",
    "- **Stage 6C (`FEDPER_32CH`)**: Shared `32ch` Encoder + Personalized Species Decoder (`FedPer` Equal `1/3` weight, `12R x 2E`) + `4-Flip TTA` + train-calibrated Watershed.",
    "- **Stage 6D (`ENSEMBLE_V2_32CH`)**: Train-calibrated 3-way simplex ensemble `(w_cent32, w_loc32, w_fed32)` + `4-Flip TTA` on unseen `in-image/test`.",
    "",
    "## Mean Metrics Across All 6 Volumes",
    "```",
    df_sum.to_string(index=False),
    "```",
    "",
    "## Per-Volume W-F1 Comparison",
    "```",
    piv_f1.round(4).to_string(),
    "```",
    "",
    "## Per-Volume W-SEG Comparison",
    "```",
    piv_seg.round(4).to_string(),
    "```",
]
(OUT / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
print(f"[OK] Saved {OUT / 'FINAL_REPORT.md'}")

# ------------------------------------------------------------------
# AI Handover Note:
#   For full 3-way comparison including `consolidated-master-notebook`
#   and rendered Kaggle charts, see:
#     `comparison_report/nis3d-complete-comparison.ipynb`
#   For Stage 4 vision (Equal-Weight FL / FedPer / cross-image split),
#   see the top/bottom handover cells inside `nis3d-fl-benchmark.ipynb`.
# ------------------------------------------------------------------
