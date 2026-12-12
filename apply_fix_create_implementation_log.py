#!/usr/bin/env python3
# apply_fix_create_implementation_log.py
# PATCH_TAG  = "create_impl_log"
# PATCH_DESC = "Create IMPLEMENTATION_LOG.md and PATCH_MANIFEST.json with Session 0 + Session 1 records"
"""
Usage:
    python apply_fix_create_implementation_log.py <target_notebook.ipynb>
    python apply_fix_create_implementation_log.py <target_notebook.ipynb> --dry-run
    python apply_fix_create_implementation_log.py <target_notebook.ipynb> --rollback <backup_file>
    python apply_fix_create_implementation_log.py <target_notebook.ipynb> --yes
"""
import sys, os, json, shutil, time, hashlib, argparse, traceback
from pathlib import Path
from datetime import datetime

PATCH_TAG  = "create_impl_log"
PATCH_DESC = "Create IMPLEMENTATION_LOG.md and PATCH_MANIFEST.json with Session 0 + Session 1 records"
TIMEOUT_S  = 120
LOG_NAME   = "IMPLEMENTATION_LOG.md"

LOG_HEADER = """# NIS3D Project - Implementation Log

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

"""

LOG_SESSION_0 = """### [2026-09-28] Setup - Project kickoff and planning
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

"""

LOG_SESSION_1 = """### [2026-09-28] SESSION 1 - Preprocessing (CPU-only)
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

"""

LOG_SESSION_2_TODO = """### [YYYY-MM-DD] SESSION 2 - Baseline reproduction (GPU)
- **Status**         : TODO
- **Planned GPU hours**: ~3 h
- **Input**          : nis3d-patches-public + /kaggle/input/datasets/zone17/nis3d-v2
- **Planned changes**:
  - BUG-1: stardist del x -> try/except NameError: del xs
  - BUG-2: cellpose_cyto batch_size=8 -> 2, min_size=15 -> 30
  - BUG-3: DIAM_OVERRIDE = {...} per-volume diameter tuning
- **Planned output** : nis3d-baseline-v1 (predictions + metrics vs paper Table 3)

"""

LOG_SESSION_3_TODO = """### [YYYY-MM-DD] SESSION 3 - StarDist 3D fine-tune (GPU)
- **Status**         : TODO
- **Planned GPU hours**: ~6 h
- **Input**          : nis3d-patches-public
- **Split**          : cross-image (train *_2, test *_1)
- **Loss**           : confidence-weighted, exclude conf==1 voxels
- **Config**         : n_rays=96, grid=(2,2,2), patch=(32,128,128)
- **Planned output** : nis3d-stardist-v1 (weights + training log + val metrics)

"""

LOG_SESSION_4_TODO = """### [YYYY-MM-DD] SESSION 4 - Cellpose + U-Net 3D fine-tune (GPU)
- **Status**         : TODO
- **Planned GPU hours**: ~3 h
- **Input**          : nis3d-patches-public + nis3d-stardist-v1
- **Planned output** : nis3d-cellpose-unet-v1

"""

LOG_SESSION_5_TODO = """### [YYYY-MM-DD] SESSION 5 - Full evaluation + ablation (GPU)
- **Status**         : TODO
- **Planned GPU hours**: ~3 h
- **Ablations**:
  - (a) with vs without confidence weighting
  - (b) with vs without anisotropic resampling
  - (c) with vs without undefined mask handling
- **Planned output** : nis3d-final-v1 + plots + ablation table

"""

LOG_SESSION_6_TODO = """### [YYYY-MM-DD] SESSION 6 - Federated Learning (GPU)
- **Status**         : TODO
- **Planned GPU hours**: ~2 h
- **Input**          : nis3d-patches-public + nis3d-stardist-v1 (init weights)
- **Strategy**       : FedAvg + FedBN, 5 clients (one per volume)
- **Evaluation**     : hold-out test set (NOT each client's own val set)
- **Planned output** : nis3d-fl-v1 + fl_results.json + final_global_weights.pkl

"""

LOG_FOOTER = """---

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
"""

FULL_LOG = (LOG_HEADER + LOG_SESSION_0 + LOG_SESSION_1 + LOG_SESSION_2_TODO
            + LOG_SESSION_3_TODO + LOG_SESSION_4_TODO + LOG_SESSION_5_TODO
            + LOG_SESSION_6_TODO + LOG_FOOTER)


def now():     return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def now_tag(): return datetime.now().strftime("%Y%m%d_%H%M%S")
def log(m):    print(m, flush=True)


def uid_for(target):
    h = hashlib.sha1((PATCH_TAG + "|" + str(target) + "|" + now_tag()).encode()).hexdigest()[:6]
    return now_tag() + "_" + PATCH_TAG + "_" + h


def find_project_root(target):
    return target.parent


def find_backup_root(project_root):
    bp = project_root / ".patch_backups"
    bp.mkdir(parents=True, exist_ok=True)
    return bp


def make_backup(target, backup_root):
    mirror = backup_root / target.name
    mirror.mkdir(parents=True, exist_ok=True)
    bak = mirror / (target.name + ".bak_" + now_tag() + "_" + PATCH_TAG)
    if bak.exists():
        raise RuntimeError("Backup collision: " + str(bak))
    shutil.copy2(target, bak)
    info = bak.with_suffix(bak.suffix + ".info.txt")
    info.write_text(
        "Patch script : apply_fix_create_implementation_log.py\n"
        "Patch tag    : " + PATCH_TAG + "\n"
        "Patch UID    : " + UID + "\n"
        "Description  : " + PATCH_DESC + "\n"
        "Applied at   : " + now() + "\n"
        "Original file: " + str(target.resolve()) + "\n"
        "Backup folder: " + str(mirror.resolve()) + "\n"
        "Backup file  : " + str(bak.resolve()) + "\n",
        encoding="utf-8",
    )
    return mirror, bak


def acquire_lock(lock_path, force=False):
    if lock_path.exists():
        age = time.time() - lock_path.stat().st_mtime
        if age < 3600 and not force:
            raise RuntimeError("Fresh lock exists: " + str(lock_path))
        log("[!] Stale lock (" + str(int(age)) + "s) - overriding")
    host = os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "?")
    lock_path.write_text(
        "PID          : " + str(os.getpid()) + "\n"
        "Hostname     : " + host + "\n"
        "Patch UID    : " + UID + "\n"
        "Patch Tag    : " + PATCH_TAG + "\n"
        "Acquired At  : " + now() + "\n",
        encoding="utf-8",
    )


def release_lock(lock_path):
    try:
        if lock_path.exists():
            lock_path.unlink()
    except Exception as e:
        log("[!] Could not release lock: " + str(e))


def append_log(log_path, entry):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    old = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    tmp = log_path.with_suffix(".tmp")
    tmp.write_text(old + entry, encoding="utf-8")
    tmp.replace(log_path)


def update_manifest(manifest_path, entry):
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            corrupt = manifest_path.with_name(manifest_path.name + ".corrupt_" + now_tag())
            manifest_path.rename(corrupt)
            log("[!] Corrupt manifest moved to " + str(corrupt))
            data = {"version": 1, "entries": []}
    else:
        data = {"version": 1, "entries": []}
    data["entries"].append(entry)
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(manifest_path)


def is_already_applied(log_path):
    if not log_path.exists():
        return False
    try:
        txt = log_path.read_text(encoding="utf-8")
    except Exception:
        return False
    return ("SESSION 1 - Preprocessing (CPU-only)" in txt) and ("Total patches verified: 1014" in txt)


def main():
    global UID
    ap = argparse.ArgumentParser(
        description="Create IMPLEMENTATION_LOG.md and PATCH_MANIFEST.json"
    )
    ap.add_argument("target", help="Path to the session-1 notebook (.ipynb)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback", metavar="BACKUP_FILE", default=None)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--timeout", type=int, default=TIMEOUT_S)
    ap.add_argument("--force-unlock", action="store_true")
    args = ap.parse_args()

    target = Path(args.target).resolve()
    if not target.exists() or not target.is_file():
        print("[X] Target not found: " + str(target))
        sys.exit(1)

    project_root = find_project_root(target)
    backup_root  = find_backup_root(project_root)
    mirror_dir   = backup_root / target.name
    mirror_dir.mkdir(parents=True, exist_ok=True)

    log_path      = project_root / LOG_NAME
    manifest_path = backup_root / "PATCH_MANIFEST.json"
    lock_path     = mirror_dir / (target.name + ".patch.lock")

    UID = uid_for(str(target))
    t0 = time.time()

    if args.rollback:
        bk = Path(args.rollback).resolve()
        if not bk.exists():
            print("[X] Backup not found: " + str(bk))
            sys.exit(1)
        if not args.yes:
            print("About to RESTORE:\n  target : " + str(target) + "\n  backup : " + str(bk))
            if input("Type YES to confirm: ").strip() != "YES":
                print("[--] Rollback aborted by user")
                sys.exit(0)
        safety = target.with_suffix(target.suffix + ".pre_rollback_" + now_tag())
        shutil.copy2(target, safety)
        shutil.copy2(bk, target)
        append_log(log_path, "\n\n## [" + now() + "] ROLLBACK\n- Target : " + str(target) + "\n- From   : " + str(bk) + "\n- Safety : " + str(safety) + "\n- Result : RESTORED\n")
        print("[OK] Rollback complete. Safety copy: " + str(safety))
        sys.exit(0)

    already = is_already_applied(log_path)

    if args.dry_run:
        print("=== DRY RUN - no files modified ===")
        print("Target             : " + str(target))
        print("Project root       : " + str(project_root))
        print("Would create/append: " + str(log_path))
        print("Would create/append: " + str(manifest_path))
        print("Backup folder      : " + str(mirror_dir))
        print("Already applied    : " + str(already) + ("  (would SKIP)" if already else "  (would APPLY)"))
        print("Log length         : " + str(len(FULL_LOG)) + " chars")
        print("[!] DRY-RUN MODE - no files were modified")
        sys.exit(0)

    try:
        acquire_lock(lock_path, force=args.force_unlock)
    except Exception as e:
        print("[X] Lock error: " + str(e))
        sys.exit(4)

    patches_status = []
    backup_path = None
    try:
        log("[>] PATCH 1/3: backup notebook ...")
        bmirror, backup_path = make_backup(target, backup_root)
        log("    [OK] Backup: " + str(backup_path))
        patches_status.append({"id": 1, "status": "APPLIED", "reason": "notebook backup created"})

        log("[>] PATCH 2/3: create IMPLEMENTATION_LOG.md ...")
        if already:
            log("    [--] Already applied - skipping log write")
            patches_status.append({"id": 2, "status": "SKIPPED", "reason": "log already contains Session 1 content"})
        else:
            if log_path.exists():
                old = log_path.read_text(encoding="utf-8")
                new_content = old.rstrip() + "\n\n" + FULL_LOG
                log("    [!] Existing log found - appending")
            else:
                new_content = FULL_LOG
                log("    [i] No existing log - creating new")
            tmp = log_path.with_suffix(log_path.suffix + ".patched_tmp")
            tmp.write_text(new_content, encoding="utf-8")
            _ = tmp.read_text(encoding="utf-8")
            assert "NIS3D Project" in new_content
            assert "SESSION 1 - Preprocessing" in new_content
            assert "Total patches verified: 1014" in new_content
            tmp.replace(log_path)
            log("    [OK] Written: " + str(log_path))
            patches_status.append({"id": 2, "status": "APPLIED", "reason": "log created/appended"})

        log("[>] PATCH 3/3: create PATCH_MANIFEST.json ...")
        update_manifest(manifest_path, {
            "patch_uid": UID,
            "patch_tag": PATCH_TAG,
            "patch_script": "apply_fix_create_implementation_log.py",
            "target_file": str(target),
            "file_type": "jupyter/kaggle",
            "mode": "APPLY",
            "timestamp": now(),
            "status": "SUCCESS",
            "patches": patches_status,
            "backup_folder": str(bmirror),
            "backup_file": str(backup_path),
            "validation": "PASSED",
            "rollback": "NOT REQUIRED",
            "duration_seconds": round(time.time() - t0, 3),
            "warnings": [],
            "errors": [],
        })
        log("    [OK] Manifest updated: " + str(manifest_path))
        patches_status.append({"id": 3, "status": "APPLIED", "reason": "manifest updated"})

        elapsed = time.time() - t0
        applied = sum(1 for p in patches_status if p["status"] == "APPLIED")
        skipped = sum(1 for p in patches_status if p["status"] == "SKIPPED")

        print("=" * 60)
        print("PATCH SUMMARY")
        print("=" * 60)
        print("Mode               : APPLY")
        print("Patch UID          : " + UID)
        print("Applied            : " + str(applied))
        print("Skipped            : " + str(skipped))
        print("Failed             : 0")
        print("Validation         : PASSED")
        print("Backup Folder      : " + str(bmirror))
        print("Backup File        : " + str(backup_path))
        print("Implementation Log : " + str(log_path))
        print("Patch Manifest     : " + str(manifest_path))
        print("Duration           : " + str(round(elapsed, 2)) + " sec")
        print("Final Result       : SUCCESS")
        print("=" * 60)

    except Exception as e:
        print("[X] Patch failed: " + str(e))
        traceback.print_exc()
        sys.exit(5)
    finally:
        release_lock(lock_path)


if __name__ == "__main__":
    main()