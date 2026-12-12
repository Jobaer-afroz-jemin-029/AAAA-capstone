#!/usr/bin/env python3
# apply_fix_session1.py
# PATCH_TAG = "session1_cpu_only"
# PATCH_DESC = "Create CPU-only Session-1 preprocessing notebook from Sajadul's notebook"
"""
Usage:
    python apply_fix_session1.py <target_notebook.ipynb>
    python apply_fix_session1.py <target_notebook.ipynb> --dry-run
    python apply_fix_session1.py <target_notebook.ipynb> --rollback <backup_file>

Creates a NEW notebook with only preprocessing cells (cells 1-4) so it can be
run on Kaggle with accelerator=None (no GPU quota used). Original notebook is
NEVER modified; it is backed up and preserved.
"""
import sys, os, json, shutil, time, hashlib, argparse, traceback, signal
from pathlib import Path
from datetime import datetime

PATCH_TAG  = "session1_cpu_only"
PATCH_DESC = "Create CPU-only Session-1 preprocessing notebook"
TIMEOUT_S  = 300

# ---------- Utilities ----------
def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def now_tag():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def log_line(msg):
    print(msg, flush=True)

def uid(target):
    h = hashlib.sha1(f"{PATCH_TAG}|{target}|{now_tag()}".encode()).hexdigest()[:6]
    return f"{now_tag()}_{PATCH_TAG}_{h}"

# ---------- Backup folder (mirrored) ----------
def find_backup_root(target: Path) -> Path:
    # project root: parent of target if it contains a notebook
    for p in [target.parent, target.parent.parent]:
        if (p / ".patch_backups").exists() or any(p.glob("*.ipynb")):
            return p / ".patch_backups"
    return target.parent / ".patch_backups"

def make_backup(target: Path, backup_root: Path):
    rel = target.name
    mirror = backup_root / rel
    mirror.mkdir(parents=True, exist_ok=True)
    stamp = now_tag()
    bak = mirror / f"{target.name}.bak_{stamp}_{PATCH_TAG}"
    if bak.exists():
        raise RuntimeError(f"Backup collision: {bak}")
    shutil.copy2(target, bak)
    info = bak.with_suffix(bak.suffix + ".info.txt")
    info.write_text(
        f"Patch script : apply_fix_session1.py\n"
        f"Patch tag    : {PATCH_TAG}\n"
        f"Patch UID    : {UID}\n"
        f"Description  : {PATCH_DESC}\n"
        f"Applied at   : {now()}\n"
        f"Original file: {target.resolve()}\n"
        f"Backup folder: {mirror.resolve()}\n"
        f"Backup file  : {bak.resolve()}\n"
    )
    return mirror, bak

# ---------- Lock ----------
def acquire_lock(lock_path: Path):
    if lock_path.exists():
        age = time.time() - lock_path.stat().st_mtime
        if age < 3600:
            raise RuntimeError(f"Lock exists (fresh): {lock_path}")
        log_line(f"[!] Stale lock detected ({age:.0f}s old), overriding")
    lock_path.write_text(
        f"PID        : {os.getpid()}\n"
        f"Hostname   : {os.uname().nodename if hasattr(os,'uname') else '?'}\n"
        f"Patch UID  : {UID}\n"
        f"Patch tag  : {PATCH_TAG}\n"
        f"Acquired at: {now()}\n"
    )

def release_lock(lock_path: Path):
    try:
        if lock_path.exists():
            lock_path.unlink()
    except Exception as e:
        log_line(f"[!] Could not release lock: {e}")

# ---------- Log ----------
def append_log(log_path: Path, entry: str):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        old = log_path.read_text(encoding="utf-8", errors="replace")
    else:
        old = "# Implementation Log — append only\n\n"
    tmp = log_path.with_suffix(".tmp")
    tmp.write_text(old + entry, encoding="utf-8")
    tmp.replace(log_path)

# ---------- Manifest ----------
def update_manifest(manifest_path: Path, entry: dict):
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text())
        except Exception:
            corrupt = manifest_path.with_name(manifest_path.name + f".corrupt_{now_tag()}")
            manifest_path.rename(corrupt)
            log_line(f"[!] Corrupt manifest moved to {corrupt}")
            data = {"version": 1, "entries": []}
    else:
        data = {"version": 1, "entries": []}
    data["entries"].append(entry)
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(manifest_path)

# ---------- Notebook helpers ----------
def load_notebook(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    if not isinstance(nb, dict) or "cells" not in nb:
        raise ValueError("Not a valid notebook JSON")
    for i, c in enumerate(nb["cells"]):
        if "cell_type" not in c:
            raise ValueError(f"Cell {i} missing cell_type")
    return nb

def validate_notebook(nb: dict):
    assert isinstance(nb, dict)
    assert "cells" in nb and isinstance(nb["cells"], list)
    for i, c in enumerate(nb["cells"]):
        assert c.get("cell_type") in ("code", "markdown", "raw"), f"cell {i} bad type"
        assert "source" in c, f"cell {i} missing source"
        if c["cell_type"] == "code":
            assert "outputs" in c
    # serialization round-trip
    json.loads(json.dumps(nb))
    return True

def save_notebook(nb: dict, path: Path):
    tmp = path.with_suffix(".patched_tmp")
    tmp.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    # read back and validate
    reparsed = json.loads(tmp.read_text(encoding="utf-8"))
    validate_notebook(reparsed)
    tmp.replace(path)

# ---------- Core patch ----------
KEEP_IDS = {"7f714e9c", "263caec1", "5841acd4", "2f7724e0", "6407b173"}
# 7f714e9c = "Preprocessing" markdown
# 263caec1 = CELL 1 (setup)
# 5841acd4 = CELL 2 (stats)
# 2f7724e0 = CELL 3 (patch extraction)
# 6407b173 = CELL 4 (verification)

def build_session1_notebook(orig_nb: dict) -> dict:
    cells = [c for c in orig_nb["cells"] if c.get("id") in KEEP_IDS]
    if len(cells) != 5:
        raise RuntimeError(f"Expected 5 keep-cells, found {len(cells)}")
    # strip outputs on copy so run is fresh
    new_cells = []
    for c in cells:
        c2 = json.loads(json.dumps(c))
        if c2["cell_type"] == "code":
            c2["outputs"] = []
            c2["execution_count"] = None
        new_cells.append(c2)
    new_nb = {
        "cells": new_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "kaggle": {
                "accelerator": "none",
                "dataSources": [{"sourceType": "datasetVersion", "sourceId": 20050724}],
                "isInternetEnabled": True,
                "isGpuEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    validate_notebook(new_nb)
    return new_nb

# ---------- Main ----------
def main():
    global UID
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback", metavar="BACKUP_FILE", default=None)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--timeout", type=int, default=TIMEOUT_S)
    args = ap.parse_args()

    target = Path(args.target).resolve()
    if not target.exists() or not target.is_file():
        print(f"[X] Target not found: {target}")
        sys.exit(1)

    backup_root = find_backup_root(target)
    backup_root.mkdir(parents=True, exist_ok=True)
    mirror = backup_root / target.name
    log_path = backup_root / "IMPLEMENTATION_LOG.md"
    manifest_path = backup_root / "PATCH_MANIFEST.json"
    lock_path = mirror / f"{target.name}.patch.lock"
    mirror.mkdir(parents=True, exist_ok=True)

    UID = uid(str(target))
    t0 = time.time()

    # ---------- ROLLBACK MODE ----------
    if args.rollback:
        bk = Path(args.rollback).resolve()
        if not bk.exists():
            print(f"[X] Backup not found: {bk}")
            sys.exit(1)
        if not args.yes:
            print(f"About to RESTORE {target} FROM {bk}")
            ans = input("Type YES to confirm: ").strip()
            if ans != "YES":
                print("[--] Rollback aborted by user")
                sys.exit(0)
        safety = target.with_suffix(target.suffix + f".pre_rollback_{now_tag()}")
        shutil.copy2(target, safety)
        shutil.copy2(bk, target)
        entry = f"""
## [{now()}] ROLLBACK
- Target : {target}
- From   : {bk}
- Safety : {safety}
- Result : RESTORED
"""
        append_log(log_path, entry)
        print(f"[OK] Rollback complete. Safety copy at {safety}")
        sys.exit(0)

    # ---------- LOAD NOTEBOOK ----------
    log_line("[>] Reading target notebook ...")
    try:
        orig = load_notebook(target)
    except Exception as e:
        print(f"[X] Failed to parse notebook: {e}")
        sys.exit(2)

    # idempotency check: does companion file already exist?
    session1_path = target.parent / "nuclei-session1-preprocessing.ipynb"

    if args.dry_run:
        try:
            new_nb = build_session1_notebook(orig)
        except Exception as e:
            print(f"[X] Dry-run build failed: {e}")
            sys.exit(3)
        kept = [c.get("id") for c in new_nb["cells"]]
        dropped = [c.get("id") for c in orig["cells"] if c.get("id") not in KEEP_IDS]
        print("=== DRY RUN — no files modified ===")
        print(f"Would create : {session1_path}")
        print(f"Would keep   : {kept}")
        print(f"Would drop   : {dropped}")
        print(f"Cells kept   : {len(kept)} | dropped: {len(dropped)}")
        entry = f"""
## [{now()}] DRY-RUN
- Target : {target}
- Output : {session1_path}
- Mode   : DRY-RUN
- Kept   : {kept}
- Dropped: {dropped}
- Final  : DRY-RUN (no file written)
"""
        append_log(log_path, entry)
        print("[!] DRY-RUN MODE — no files were modified")
        sys.exit(0)

    # ---------- APPLY MODE ----------
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(130))
    try:
        acquire_lock(lock_path)
    except Exception as e:
        print(f"[X] Lock error: {e}")
        sys.exit(4)

    patches_status = []
    backup_path = None
    try:
        # PATCH 1: backup original notebook
        log_line("[>] PATCH 1/2: backup original notebook")
        bmirror, backup_path = make_backup(target, backup_root)
        log_line(f"    [OK] Backup: {backup_path}")
        patches_status.append({"id": 1, "status": "APPLIED", "reason": "backup created"})

        # PATCH 2: write new session1 notebook
        log_line("[>] PATCH 2/2: build session1 notebook")
        if session1_path.exists() and session1_path.with_suffix(".patched_tmp").exists() is False:
            # idempotent: if exists already with same content, skip
            try:
                existing = load_notebook(session1_path)
                if {c.get("id") for c in existing["cells"]} == KEEP_IDS:
                    log_line("    [--] Session1 notebook already exists and matches; skipping")
                    patches_status.append({"id": 2, "status": "SKIPPED", "reason": "already applied"})
                    new_nb = existing
                    write_new = False
                else:
                    write_new = True
            except Exception:
                write_new = True
        else:
            write_new = True

        if write_new:
            new_nb = build_session1_notebook(orig)
            save_notebook(new_nb, session1_path)
            log_line(f"    [OK] Wrote: {session1_path}")
            patches_status.append({"id": 2, "status": "APPLIED", "reason": "created session1 notebook"})

        elapsed = time.time() - t0

        # Update log
        entry = f"""
## [{now()}] APPLY
- Target  : {target}
- Output  : {session1_path}
- Patch   : {PATCH_TAG} ({UID})
- Backup  : {backup_path}
- Kept cells : {sorted(KEEP_IDS)}
- Elapsed : {elapsed:.2f}s
- Result  : SUCCESS
"""
        append_log(log_path, entry)

        # Update manifest
        update_manifest(manifest_path, {
            "patch_uid": UID,
            "patch_tag": PATCH_TAG,
            "patch_script": "apply_fix_session1.py",
            "target_file": str(target),
            "output_file": str(session1_path),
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

        print("=" * 60)
        print("PATCH SUMMARY")
        print("=" * 60)
        print(f"Mode               : APPLY")
        print(f"Patch UID          : {UID}")
        print(f"Applied            : 2")
        print(f"Skipped            : {sum(1 for p in patches_status if p['status']=='SKIPPED')}")
        print(f"Failed             : 0")
        print(f"Validation         : PASSED")
        print(f"Backup Folder      : {bmirror}")
        print(f"Backup File        : {backup_path}")
        print(f"Implementation Log : {log_path}")
        print(f"Patch Manifest     : {manifest_path}")
        print(f"Duration           : {elapsed:.2f} sec")
        print(f"Final Result       : SUCCESS")
        print("=" * 60)
        print()
        print(f"[>] Next: upload '{session1_path.name}' to Kaggle as a new notebook,")
        print("    set Accelerator = None, Run All, then Save Version (Commit).")

    except Exception as e:
        elapsed = time.time() - t0
        print(f"[X] Patch failed: {e}")
        traceback.print_exc()
        entry = f"""
## [{now()}] FAILED
- Target : {target}
- Patch  : {PATCH_TAG} ({UID})
- Error  : {e}
- Backup : {backup_path}
- Result : FAILED
"""
        append_log(log_path, entry)
        update_manifest(manifest_path, {
            "patch_uid": UID, "patch_tag": PATCH_TAG,
            "patch_script": "apply_fix_session1.py",
            "target_file": str(target), "file_type": "jupyter/kaggle",
            "mode": "APPLY", "timestamp": now(),
            "status": "FAILED", "patches": patches_status,
            "backup_folder": str(mirror), "backup_file": str(backup_path),
            "validation": "SKIPPED", "rollback": "NOT REQUIRED",
            "duration_seconds": round(elapsed, 3),
            "warnings": [], "errors": [str(e)],
        })
        sys.exit(5)
    finally:
        release_lock(lock_path)


if __name__ == "__main__":
    main()