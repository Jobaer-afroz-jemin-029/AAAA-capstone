# NIS3D Project - Implementation Log

**Project**       : Reproduce + Improve NIS3D Benchmark (Dense 3D Nuclei Image Segmentation)
**Base Paper**    : "NIS3D: A Completely Annotated Benchmark for Dense 3D Nuclei Image Segmentation"
**Base Notebook** : Md Sajadul Islam's "Nuclei Segmentation" (Kaggle)
**Started**       : 2026-09-28

This file is **APPEND-ONLY**. Never delete or overwrite previous entries.
New entries must be appended at the bottom.

---

## Entry format (use for every new session)

    ## [YYYY-MM-DD HH:MM] SESSION N - <title>
    - Status            : DONE / PARTIAL / FAILED
    - GPU hours used    : X.X h
    - Kaggle Dataset    : <slug> or none
    - Summary           : ...
    - Patches applied   : ...
    - Files touched     : ...
    - Warnings          : ...
    - Errors            : ...
    - Next session      : ...

---

## Session Log

### [2026-09-28] Setup - Project kickoff and planning
- **Status**         : DONE
- **GPU hours used** : 0.0 h
- **Summary**        :
  - Reviewed two candidate notebooks (Md. Amir Hamza Khan's fork and Md Sajadul Islam's original).
  - Rejected Amir's notebook because:
      * Data leakage - trained on all 6 volumes, evaluated on Drosophila_1 (in training set).
      * Voxel-level Dice/IoU instead of paper's W-F1 / W-SEG.
      * No undefined-mask (conf==1) handling.
      * No anisotropic spacing handling for Zebrafish_1.
      * No official split protocol (in-image / cross-image).
      * Federated Learning evaluation leaked into each client's own validation set.
  - Accepted Sajadul's notebook because:
      * Lazy TiffFile header inspection - no OOM.
      * Percentile normalization via strided subsampling.
      * Anisotropic resampling for Zebrafish_1 (2.5x0.43x0.43 um -> 1 um isotropic).
      * Patch extraction (64x128x128) fg+bg -> memmap (5.32 GB, 1014 patches).
      * Correct metrics: W-F1, W-Prec, W-Recall, W-IoU, W-SEG (confidence-weighted).
      * QCAnet Chainer -> PyTorch port, shape-verified.
      * Follows the official split protocol.
  - Decision: fork Sajadul's notebook, fix 3 known bugs (BUG-1, BUG-2, BUG-3) in Session 2.
- **Files touched**  : none (analysis only)
- **Next session**   : Session 1 - Preprocessing (CPU-only).

### [2026-09-28] SESSION 1 - Preprocessing (CPU-only)
- **Status**         : DONE
- **GPU hours used** : 0.0 h (accelerator=None, CPU-only)
- **Kaggle Dataset** : jobaerafrozjemin/nis3d-patches-public
- **URL**            : https://www.kaggle.com/datasets/jobaerafrozjemin/nis3d-patches-public
- **License**        : CC0-1.0
- **File count**     : 63 (60 .npy + stats.json + index.json + manifest.json)
- **Total size**     : 5.32 GB

#### Patches extracted

    Set   | Volume        | N (fg+bg) | Work shape       | Inst kept    | fg%   | conf1% | conf>=2%
    ------|---------------|-----------|------------------|--------------|-------|--------|----------
    train | Drosophila_1  | 88+8      | (198, 978, 493)  | 848/848      | 18.26 | 0.00   | 18.26
    train | Drosophila_2  | 88+8      | (200, 978, 493)  | 240/240      | 8.75  | 0.00   | 8.75
    train | MusMusculus_1 | 110+10    | (70, 2024, 977)  | 860/860      | 22.40 | 17.66  | 4.74
    train | MusMusculus_2 | 110+10    | (65, 1356, 775)  | 796/796      | 29.81 | 24.44  | 5.37
    train | Zebrafish_1   | 220+20    | (425, 826, 413)  | 2991/2996    | 10.19 | 0.05   | 10.14
    train | Zebrafish_2   | 76+8      | (201, 333, 166)  | 3572/3572    | 39.85 | 24.94  | 14.91
    test  | Drosophila_1  | 22+2      | (198, 978, 494)  | 911/911      | 18.27 | 0.00   | 18.27
    test  | Drosophila_2  | 88+8      | (200, 978, 494)  | 278/278      | 9.19  | 0.00   | 9.19
    test  | MusMusculus_1 | 22+2      | (70, 2024, 977)  | 1269/1269    | 28.54 | 21.78  | 6.75
    test  | MusMusculus_2 | 110+10    | (65, 1356, 776)  | 805/805      | 9.24  | 3.30   | 5.94
    test  | Zebrafish_1   | 22+2      | (425, 826, 413)  | 9944/9950    | 17.91 | 0.16   | 17.76
    test  | Zebrafish_2   | 58+8      | (201, 333, 167)  | 2666/2666    | 20.66 | 2.78   | 17.88

Total: 1014 patches, 5.32 GB, ~296 seconds wall time (CPU).

#### Verification results

- Total patches verified: 1014 - ALL OK
- Raw-vs-saved alignment check (Drosophila_1/train): max |img diff| = 0.000000, max |gt diff| = 0 - PERFECT
- CPU-only smoke test passed (CUDA not available, as expected).
- Confidence values observed: {0, 1, 2, 3, 4} - expected range.
- GT / confidence foreground consistency - OK.

#### Patches applied to nuclei-session1-preprocessing.ipynb

    Patch tag            | Description                                                          | Result
    ---------------------|----------------------------------------------------------------------|--------
    session1_cpu_only    | Created CPU-only notebook (markdown + CELL 1-4), dropped GPU cells   | DONE
    cpu_safe_cell4       | Made CELL 4's GPU smoke test CPU-safe (skip if device_count < 2)     | DONE
    add_dataset_cell     | Added CELL 5 (dataset-metadata.json + Kaggle API datasets create)    | DONE

#### Workflow followed

1. Forked Sajadul's notebook -> nuclei-session1-preprocessing.ipynb.
2. Applied session1_cpu_only patch - kept only preprocessing cells.
3. Applied cpu_safe_cell4 patch - made CELL 4 CPU-safe.
4. Set Kaggle accelerator = None.
5. Ran CELL 1 -> 2 -> 3 -> 4 (CPU-only, ~5 minutes).
6. Applied add_dataset_cell patch - added CELL 5.
7. Ran CELL 5 - dataset nis3d-patches-public created (Private).
8. Made dataset Public via Kaggle UI -> Settings -> Visibility -> Public.
   - Issue: Public toggle did not respond in normal Chrome.
   - Fix: worked in a different browser (browser/UI glitch).
9. Expired the leaked API key (KGAT_c25ea324c07...) after use.

#### Important constants

- PATCH = (64, 128, 128) (Z, Y, X)
- TARGET_SP = 1.0 um isotropic
- SPACING["Zebrafish_1"] = (2.5, 0.43, 0.43) um, others (1.0, 1.0, 1.0)
- BG_FRAC = 0.10
- MIN_SEP = (16, 32, 32)
- JITTER  = (8, 16, 16)
- Confidence codes: 0=bg, 1=undefined (ignore), 2=1/3, 3=2/3, 4=3/3

#### Warnings

- API key was hardcoded in the notebook output at one point (now expired).
- Kaggle Public toggle has a UI glitch in some browsers.

#### Errors

- Incompatible Dataset Type when updating a Kernel-Output-type dataset via API.
  Fix: create a new Files-type dataset instead.
- FileNotFoundError: .../dataset-metadata.json after session reset.
  Fix: not needed once dataset existed.

- **Next session**   : Session 2 - Baseline reproduction (GPU).

### [YYYY-MM-DD] SESSION 2 - Baseline reproduction (GPU)
- **Status**         : TODO
- **Planned GPU hours**: ~3 h
- **Input**          : nis3d-patches-public + /kaggle/input/datasets/zone17/nis3d-v2
- **Planned changes**:
  - BUG-1: stardist del x -> try/except NameError: del xs
  - BUG-2: cellpose_cyto batch_size=8 -> 2, min_size=15 -> 30
  - BUG-3: DIAM_OVERRIDE = {...} per-volume diameter tuning
- **Planned output** : nis3d-baseline-v1 (predictions + metrics vs paper Table 3)

### [YYYY-MM-DD] SESSION 3 - StarDist 3D fine-tune (GPU)
- **Status**         : TODO
- **Planned GPU hours**: ~6 h
- **Input**          : nis3d-patches-public
- **Split**          : cross-image (train *_2, test *_1)
- **Loss**           : confidence-weighted, exclude conf==1 voxels
- **Config**         : n_rays=96, grid=(2,2,2), patch=(32,128,128)
- **Planned output** : nis3d-stardist-v1 (weights + training log + val metrics)

### [YYYY-MM-DD] SESSION 4 - Cellpose + U-Net 3D fine-tune (GPU)
- **Status**         : TODO
- **Planned GPU hours**: ~3 h
- **Input**          : nis3d-patches-public + nis3d-stardist-v1
- **Planned output** : nis3d-cellpose-unet-v1

### [YYYY-MM-DD] SESSION 5 - Full evaluation + ablation (GPU)
- **Status**         : TODO
- **Planned GPU hours**: ~3 h
- **Ablations**:
  - (a) with vs without confidence weighting
  - (b) with vs without anisotropic resampling
  - (c) with vs without undefined mask handling
- **Planned output** : nis3d-final-v1 + plots + ablation table

### [YYYY-MM-DD] SESSION 6 - Federated Learning (GPU)
- **Status**         : TODO
- **Planned GPU hours**: ~2 h
- **Input**          : nis3d-patches-public + nis3d-stardist-v1 (init weights)
- **Strategy**       : FedAvg + FedBN, 5 clients (one per volume)
- **Evaluation**     : hold-out test set (NOT each client's own val set)
- **Planned output** : nis3d-fl-v1 + fl_results.json + final_global_weights.pkl

---

## Master checklist

- [x] Setup - notebook analysis, decision
- [x] Session 1 - Preprocessing (CPU, 1014 patches, 5.32 GB)
- [x] Session 1 - Dataset nis3d-patches-public created and made Public
- [x] Session 1 - Leaked API key expired
- [ ] Session 2 - Baseline reproduction (GPU)
- [ ] Session 3 - StarDist 3D fine-tune
- [ ] Session 4 - Cellpose + U-Net 3D fine-tune
- [ ] Session 5 - Full evaluation + ablation
- [ ] Session 6 - Federated Learning

## GPU budget tracker

    Session | Planned | Actual | Notes
    --------|---------|--------|---------------------------
    1       | 0.0 h   | 0.0 h  | CPU-only (accelerator=None)
    2       | 3.0 h   |        | baseline runner
    3       | 6.0 h   |        | StarDist fine-tune
    4       | 3.0 h   |        | Cellpose + U-Net fine-tune
    5       | 3.0 h   |        | evaluation + ablation
    6       | 2.0 h   |        | Federated Learning
    Total   | 17.0 h  | 0.0 h  | Kaggle weekly quota: 30 h

## Kaggle Datasets produced

    Slug                                     | Session | Type  | Size    | Visibility | URL
    -----------------------------------------|---------|-------|---------|------------|-----
    jobaerafrozjemin/nis3d-patches-public    | 1       | Files | 5.32 GB | Public     | https://www.kaggle.com/datasets/jobaerafrozjemin/nis3d-patches-public

## Known issues / gotchas

1. Kaggle Public toggle sometimes unresponsive - try a different browser or incognito.
2. Kernel-Output-type datasets cannot be updated via API - create a Files-type dataset instead.
3. API keys are exposed in notebook outputs - always expire after use, prefer Kaggle Secrets.
4. Zebrafish_1 is anisotropic (2.5x0.43x0.43 um) - must resample to 1 um isotropic.
5. Kaggle sessions do not persist - always commit notebook to produce a Kaggle Dataset version.
6. GPU quota resets weekly (Saturday 00:00 UTC), 30 h/week.

## References

- Paper: NIS3D: A Completely Annotated Benchmark for Dense 3D Nuclei Image Segmentation
- Base notebook: Md Sajadul Islam's "Nuclei Segmentation" on Kaggle
- Rejected notebook: Md. Amir Hamza Khan's fork (data leakage + wrong metrics)
- QCAnet port: Chainer -> PyTorch, verified instance F1 = 1.0000 on the official example

---

## End of log

### [2026-09-28 21:45:26] SESSION 2 - Baseline reproduction (patched)
- **Status**         : PATCHED (awaiting GPU run)
- **Patch tag**      : session2_baseline
- **Patch UID**      : 20260928_214526_session2_baseline_5e4e59
- **Applied**        : 4
- **Skipped**        : 0
- **Files touched**  : nuclei-segmentation.ipynb (cell e73050ce only)
- **Fixes**          :
    * BUG-2: cellpose_cyto batch_size 8 -> 2, min_size 15 -> 30
    * BUG-1: del x -> try/except NameError
    * BUG-3: DIAM_OVERRIDE dict added before cfg
- **Next**           : run TASK 2 CELL 1-8 on Kaggle GPU (accelerator=GPU T4x2)
                        then update this entry with actual W-F1 / W-SEG per volume.
- **Backup**         : C:\Users\Acer\OneDrive\Documents\Desktop\New folder\AAAA-capstone\.patch_backups\nuclei-segmentation.ipynb\nuclei-segmentation.ipynb.bak_20260928_214526_session2_baseline

### [2026-09-28 23:15:01] SESSION 2 - Paper-method patch
- Status         : DONE
- Patch tag      : paper_method
- Patch UID      : 20260928_231501_paper_method_02479a
- Target         : nuclei-segmentation.ipynb (cell e73050ce)
- Changes        : 3-plane 2D inference for nuclei; chunked 3D for cyto; stardist z-downsample preserved
- Backup folder  : C:\Users\Acer\OneDrive\Documents\Desktop\New folder\AAAA-capstone\.patch_backups
- Backup file    : C:\Users\Acer\OneDrive\Documents\Desktop\New folder\AAAA-capstone\.patch_backups\nuclei-segmentation.ipynb.bak_20260928_231501_paper_method
- Next           : Run CELL 8 on Kaggle GPU (Zebrafish_2), compare vs paper Table 3.

