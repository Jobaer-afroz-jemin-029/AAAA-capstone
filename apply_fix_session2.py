#!/usr/bin/env python3
# apply_fix_session2.py
# PATCH_TAG  = "session2_baseline"
# PATCH_DESC = "Fix BUG-1/2/3 in TASK 2 - CELL 8 of nuclei-segmentation.ipynb"
"""
Usage:
    python apply_fix_session2.py nuclei-segmentation.ipynb
    python apply_fix_session2.py nuclei-segmentation.ipynb --dry-run
    python apply_fix_session2.py nuclei-segmentation.ipynb --rollback <backup_file>
    python apply_fix_session2.py nuclei-segmentation.ipynb --yes
"""
import sys, os, json, shutil, time, hashlib, argparse, traceback, platform
from pathlib import Path
from datetime import datetime

PATCH_TAG  = "session2_baseline"
PATCH_DESC = "Fix BUG-1/2/3 in TASK 2 - CELL 8 of nuclei-segmentation.ipynb"
TIMEOUT_S  = 120
TARGET_CELL_ID = "e73050ce"          # TASK 2 - CELL 8
LOG_NAME = "IMPLEMENTATION_LOG.md"

# ---------------- OLD / NEW blocks ----------------
OLD_CELLPOSE = (
    '    out = m.eval(x, channels=[0, 0], diameter=diam_px, do_3D=True, anisotropy=1.0, z_axis=0,\n'
    '                 batch_size=8, flow_threshold=0.4, cellprob_threshold=0.0, min_size=15, progress=None)'
)
NEW_CELLPOSE = (
    '    out = m.eval(x, channels=[0, 0], diameter=diam_px, do_3D=True, anisotropy=1.0, z_axis=0,\n'
    '                 batch_size=2, flow_threshold=0.4, cellprob_threshold=0.0, min_size=30, progress=None)'
)

OLD_DELX = 't_infer = time.time() - t0\ndel x\n'
NEW_DELX = (
    't_infer = time.time() - t0\n'
    'try:\n'
    '    del x\n'
    'except NameError:\n'
    '    pass\n'
)

OLD_DIAM = (
    'for v in VOLUMES:\n'
    '    med, d_um, n = median_diameter_um(v)\n'
    '    DIAM[v] = d_um\n'
    '    print(f"{v:14s} {n:16d} {med:11.0f} {d_um:18.2f}")\n'
    '\n'
    'cfg = {'
)
NEW_DIAM = (
    'for v in VOLUMES:\n'
    '    med, d_um, n = median_diameter_um(v)\n'
    '    DIAM[v] = d_um\n'
    '    print(f"{v:14s} {n:16d} {med:11.0f} {d_um:18.2f}")\n'
    '\n'
    '# FIX BUG-3: per-volume diameter override\n'
    'DIAM_OVERRIDE = {\n'
    '    "Zebrafish_2":   12.0,\n'
    '    "Zebrafish_1":   14.0,\n'
    '    "MusMusculus_1": 20.0,\n'
    '    "MusMusculus_2": 22.0,\n'
    '    "Drosophila_1":  26.0,\n'
    '    "Drosophila_2":  30.0,\n'
    '}\n'
    'for _v, _d in DIAM_OVERRIDE.items():\n'
    '    DIAM[_v] = _d\n'
    '\n'
    'cfg = {'
)

# ---------------- Utilities ----------------
def now():     return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def now_tag(): return datetime.now().strftime("%Y%m%d_%H%M%S")
def log(m):    print(m, flush=True)

def make_uid(target):
    h = hashlib.sha1((PATCH_TAG + "|" + str(target) + "|" + now_tag()).encode()).hexdigest()[:6]
    return now_tag() + "_" + PATCH_TAG + "_" + h

def find_backup_root(target):
    for p in [target.parent, target.parent.parent]:
        if (p / ".patch_backups").exists():
            return p / ".patch_backups"
    return target.parent / ".patch_backups"

def make_backup(target, backup_root):
    mirror = backup_root / target.name
    mirror.mkdir(parents=True, exist_ok=True)
    bak = mirror / (target.name + ".bak_" + now_tag() + "_" + PATCH_TAG)
    if bak.exists():
        raise RuntimeError("Backup collision: " + str(bak))
    shutil.copy2(target, bak)
    info = bak.with_suffix(bak.suffix + ".info.txt")
    info.write_text(
        "Patch script : apply_fix_session2.py\n"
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
            raise RuntimeError("Fresh lock exists: " + str(lock_path) + " (use --force-unlock)")
        log("[!] Stale lock (" + str(int(age)) + "s) - overriding")
    host = platform.node() or os.environ.get("COMPUTERNAME", "?")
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
    if old and not old.endswith("\n"):
        old += "\n"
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

def load_notebook(path):
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    if not isinstance(nb, dict) or "cells" not in nb:
        raise ValueError("Not a valid notebook JSON")
    return nb

def validate_notebook(nb):
    assert isinstance(nb, dict)
    assert "cells" in nb and isinstance(nb["cells"], list)
    for i, c in enumerate(nb["cells"]):
        assert c.get("cell_type") in ("code", "markdown", "raw"), "cell " + str(i) + " bad type"
        assert "source" in c, "cell " + str(i) + " missing source"
    json.loads(json.dumps(nb))
    return True

def save_notebook(nb, path):
    tmp = path.with_suffix(".patched_tmp")
    tmp.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    validate_notebook(json.loads(tmp.read_text(encoding="utf-8")))
    tmp.replace(path)

def get_source(cell):
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src

def set_source(cell, text, was_list):
    if was_list:
        cell["source"] = text.splitlines(keepends=True)
    else:
        cell["source"] = text

def find_cell(nb, cell_id):
    for i, c in enumerate(nb["cells"]):
        if c.get("id") == cell_id:
            return i, c
    return -1, None

# ---------------- Main ----------------
def main():
    global UID
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback", metavar="BACKUP_FILE", default=None)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--force-unlock", action="store_true")
    args = ap.parse_args()

    target = Path(args.target).resolve()
    if not target.exists() or not target.is_file():
        print("[X] Target not found: " + str(target)); sys.exit(1)

    backup_root = find_backup_root(target)
    backup_root.mkdir(parents=True, exist_ok=True)
    mirror = backup_root / target.name
    mirror.mkdir(parents=True, exist_ok=True)
    log_path      = target.parent / LOG_NAME
    manifest_path = backup_root / "PATCH_MANIFEST.json"
    lock_path     = mirror / (target.name + ".patch.lock")

    UID = make_uid(str(target))
    t0 = time.time()

    # ROLLBACK
    if args.rollback:
        bk = Path(args.rollback).resolve()
        if not bk.exists():
            print("[X] Backup not found: " + str(bk)); sys.exit(1)
        if not args.yes:
            print("About to RESTORE:\n  target : " + str(target) + "\n  backup : " + str(bk))
            if input("Type YES to confirm: ").strip() != "YES":
                print("[--] Rollback aborted"); sys.exit(0)
        safety = target.with_suffix(target.suffix + ".pre_rollback_" + now_tag())
        shutil.copy2(target, safety)
        shutil.copy2(bk, target)
        try:
            validate_notebook(load_notebook(target))
            ok = True
        except Exception as e:
            ok = False
            log("[X] Restored file failed validation: " + str(e))
        append_log(log_path, "\n## [" + now() + "] ROLLBACK\n- Target : " + str(target) + "\n- From   : " + str(bk) + "\n- Safety : " + str(safety) + "\n- Verify : " + ("OK" if ok else "FAILED") + "\n")
        print("[OK] Rollback complete. Safety copy: " + str(safety))
        sys.exit(0 if ok else 6)

    # LOAD
    log("[>] Reading target notebook ...")
    try:
        nb = load_notebook(target)
    except Exception as e:
        print("[X] Failed to parse notebook: " + str(e)); sys.exit(2)

    idx, cell = find_cell(nb, TARGET_CELL_ID)
    if cell is None:
        print("[X] Cell id '" + TARGET_CELL_ID + "' not found"); sys.exit(3)
    src = get_source(cell)
    was_list = isinstance(cell["source"], list)

    # Idempotency: check if already applied
    already = (NEW_CELLPOSE in src) and (NEW_DELX in src) and ("DIAM_OVERRIDE" in src)
    if already:
        log("[--] All 3 fixes already applied to cell " + TARGET_CELL_ID)

    # Dry-run
    if args.dry_run:
        print("=== DRY RUN - no files modified ===")
        print("Target      : " + str(target))
        print("Cell id     : " + TARGET_CELL_ID + " (index " + str(idx) + ")")
        print("Already fix : " + str(already))
        print("Backup dir  : " + str(mirror))
        if not already:
            print("Would patch :")
            print("  - BUG-2: cellpose batch_size 8 -> 2, min_size 15 -> 30")
            print("  - BUG-1: del x -> try/except NameError")
            print("  - BUG-3: DIAM_OVERRIDE block before cfg")
        print("[!] DRY-RUN MODE - no files were modified")
        sys.exit(0)

    # APPLY
    try:
        acquire_lock(lock_path, force=args.force_unlock)
    except Exception as e:
        print("[X] Lock error: " + str(e)); sys.exit(4)

    patches_status = []
    backup_path = None
    try:
        log("[>] PATCH 1/4: backup notebook ...")
        bmirror, backup_path = make_backup(target, backup_root)
        log("    [OK] Backup: " + str(backup_path))
        patches_status.append({"id": 1, "status": "APPLIED", "reason": "backup created"})

        if already:
            patches_status.append({"id": 2, "status": "SKIPPED", "reason": "BUG-2 fix already present"})
            patches_status.append({"id": 3, "status": "SKIPPED", "reason": "BUG-1 fix already present"})
            patches_status.append({"id": 4, "status": "SKIPPED", "reason": "BUG-3 fix already present"})
        else:
            new_src = src
            log("[>] PATCH 2/4: BUG-2 cellpose_cyto batch_size / min_size ...")
            if OLD_CELLPOSE in new_src:
                new_src = new_src.replace(OLD_CELLPOSE, NEW_CELLPOSE, 1)
                log("    [OK] Applied")
                patches_status.append({"id": 2, "status": "APPLIED", "reason": "batch_size 8->2, min_size 15->30"})
            else:
                log("    [--] Pattern not found, skipping")
                patches_status.append({"id": 2, "status": "SKIPPED", "reason": "old pattern not present"})

            log("[>] PATCH 3/4: BUG-1 try/except around del x ...")
            if OLD_DELX in new_src and "except NameError" not in new_src:
                new_src = new_src.replace(OLD_DELX, NEW_DELX, 1)
                log("    [OK] Applied")
                patches_status.append({"id": 3, "status": "APPLIED", "reason": "del x wrapped in try/except NameError"})
            else:
                log("    [--] Pattern not found or already patched")
                patches_status.append({"id": 3, "status": "SKIPPED", "reason": "already patched or not present"})

            log("[>] PATCH 4/4: BUG-3 DIAM_OVERRIDE block ...")
            if OLD_DIAM in new_src and "DIAM_OVERRIDE" not in new_src:
                new_src = new_src.replace(OLD_DIAM, NEW_DIAM, 1)
                log("    [OK] Applied")
                patches_status.append({"id": 4, "status": "APPLIED", "reason": "DIAM_OVERRIDE dict added"})
            else:
                log("    [--] Pattern not found or already patched")
                patches_status.append({"id": 4, "status": "SKIPPED", "reason": "already patched or not present"})

            set_source(cell, new_src, was_list)
            save_notebook(nb, target)
            log("    [OK] Notebook saved: " + str(target))

        elapsed = time.time() - t0

        # Update log
        applied = sum(1 for p in patches_status if p["status"] == "APPLIED")
        skipped = sum(1 for p in patches_status if p["status"] == "SKIPPED")
        entry = (
            "\n### [" + now() + "] SESSION 2 - Baseline reproduction (patched)\n"
            "- **Status**         : PATCHED (awaiting GPU run)\n"
            "- **Patch tag**      : " + PATCH_TAG + "\n"
            "- **Patch UID**      : " + UID + "\n"
            "- **Applied**        : " + str(applied) + "\n"
            "- **Skipped**        : " + str(skipped) + "\n"
            "- **Files touched**  : " + target.name + " (cell " + TARGET_CELL_ID + " only)\n"
            "- **Fixes**          :\n"
            "    * BUG-2: cellpose_cyto batch_size 8 -> 2, min_size 15 -> 30\n"
            "    * BUG-1: del x -> try/except NameError\n"
            "    * BUG-3: DIAM_OVERRIDE dict added before cfg\n"
            "- **Next**           : run TASK 2 CELL 1-8 on Kaggle GPU (accelerator=GPU T4x2)\n"
            "                        then update this entry with actual W-F1 / W-SEG per volume.\n"
            "- **Backup**         : " + str(backup_path) + "\n"
        )
        append_log(log_path, entry)
        log("    [OK] Implementation log updated: " + str(log_path))

        # Update manifest
        update_manifest(manifest_path, {
            "patch_uid": UID,
            "patch_tag": PATCH_TAG,
            "patch_script": "apply_fix_session2.py",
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
            "duration_seconds": round(elapsed, 3),
            "warnings": [],
            "errors": [],
        })
        log("    [OK] Patch manifest updated: " + str(manifest_path))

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
        print()
        print("[>] Next steps:")
        print("    1. Kaggle -> Your Work -> open nuclei-segmentation notebook")
        print("    2. Re-upload the fixed notebook (or paste the 3 fixes manually)")
        print("    3. Set accelerator = GPU T4 x2, internet = On")
        print("    4. Add Input: nis3d-patches-public + nis3d-v2")
        print("    5. Run TASK 2 CELL 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8")
        print("    6. Paste the output of CELL 8 here for next step")

    except Exception as e:
        print("[X] Patch failed: " + str(e))
        traceback.print_exc()
        sys.exit(5)
    finally:
        release_lock(lock_path)


if __name__ == "__main__":
    main()