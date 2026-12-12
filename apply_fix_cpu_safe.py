#!/usr/bin/env python3
# apply_fix_cpu_safe.py
# PATCH_TAG = "cpu_safe_cell4"
# PATCH_DESC = "Make CELL 4 verification GPU-optional (CPU-safe)"
"""
Usage:
    python apply_fix_cpu_safe.py <target_notebook.ipynb>
    python apply_fix_cpu_safe.py <target_notebook.ipynb> --dry-run
    python apply_fix_cpu_safe.py <target_notebook.ipynb> --rollback <backup_file>
"""
import sys, os, json, shutil, time, hashlib, argparse, traceback
from pathlib import Path
from datetime import datetime

PATCH_TAG  = "cpu_safe_cell4"
PATCH_DESC = "Make CELL 4 verification GPU-optional (CPU-safe)"
TARGET_CELL_ID = "6407b173"

OLD_BLOCK = '''t0 = time.time()
for v, dev in [("Zebrafish_1", "cuda:0"), ("MusMusculus_1", "cuda:1")]:
    shp, mean_i, valid_frac = batch_to_gpu(v, torch.device(dev))
    print(f"  {dev} <- {v}: batch {tuple(shp)}, mean intensity {mean_i:.4f}, valid(conf!=1) voxels {100*valid_frac:.1f}%")
torch.cuda.synchronize(0); torch.cuda.synchronize(1)
print(f"Both GPUs batch-load time: {time.time()-t0:.2f}s")'''

NEW_BLOCK = '''t0 = time.time()
_has_cuda = hasattr(torch, "cuda") and torch.cuda.is_available() and torch.cuda.device_count() >= 2
if _has_cuda:
    for v, dev in [("Zebrafish_1", "cuda:0"), ("MusMusculus_1", "cuda:1")]:
        shp, mean_i, valid_frac = batch_to_gpu(v, torch.device(dev))
        print(f"  {dev} <- {v}: batch {tuple(shp)}, mean intensity {mean_i:.4f}, valid(conf!=1) voxels {100*valid_frac:.1f}%")
    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    print(f"Both GPUs batch-load time: {time.time()-t0:.2f}s")
else:
    _n = torch.cuda.device_count() if hasattr(torch, "cuda") else 0
    print(f"  [i] CUDA not available (device_count={_n}) -- running CPU-only smoke test")
    for v in ["Zebrafish_1", "MusMusculus_1"]:
        shp, mean_i, valid_frac = batch_to_gpu(v, torch.device("cpu"))
        print(f"  cpu <- {v}: batch {tuple(shp)}, mean intensity {mean_i:.4f}, valid(conf!=1) voxels {100*valid_frac:.1f}%")
    print(f"CPU batch-load time: {time.time()-t0:.2f}s")'''

# ---------- utils ----------
def now(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def now_tag(): return datetime.now().strftime("%Y%m%d_%H%M%S")
def log(msg): print(msg, flush=True)

def find_backup_root(target: Path) -> Path:
    for p in [target.parent, target.parent.parent]:
        if (p / ".patch_backups").exists():
            return p / ".patch_backups"
    return target.parent / ".patch_backups"

def make_backup(target: Path, backup_root: Path):
    mirror = backup_root / target.name
    mirror.mkdir(parents=True, exist_ok=True)
    bak = mirror / f"{target.name}.bak_{now_tag()}_{PATCH_TAG}"
    if bak.exists():
        raise RuntimeError(f"Backup collision: {bak}")
    shutil.copy2(target, bak)
    info = bak.with_suffix(bak.suffix + ".info.txt")
    info.write_text(
        f"Patch script : apply_fix_cpu_safe.py\n"
        f"Patch tag    : {PATCH_TAG}\n"
        f"Patch UID    : {UID}\n"
        f"Description  : {PATCH_DESC}\n"
        f"Applied at   : {now()}\n"
        f"Original file: {target.resolve()}\n"
        f"Backup folder: {mirror.resolve()}\n"
        f"Backup file  : {bak.resolve()}\n"
    )
    return mirror, bak

def acquire_lock(lock_path: Path):
    if lock_path.exists():
        age = time.time() - lock_path.stat().st_mtime
        if age < 3600:
            raise RuntimeError(f"Fresh lock exists: {lock_path}")
        log(f"[!] Stale lock ({age:.0f}s), overriding")
    lock_path.write_text(f"PID: {os.getpid()}\nUID: {UID}\nAt: {now()}\n")

def release_lock(lock_path: Path):
    try:
        if lock_path.exists(): lock_path.unlink()
    except Exception as e:
        log(f"[!] Could not release lock: {e}")

def append_log(log_path: Path, entry: str):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    old = log_path.read_text(encoding="utf-8") if log_path.exists() else "# Implementation Log — append only\n\n"
    tmp = log_path.with_suffix(".tmp")
    tmp.write_text(old + entry, encoding="utf-8")
    tmp.replace(log_path)

def update_manifest(manifest_path: Path, entry: dict):
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text())
        except Exception:
            corrupt = manifest_path.with_name(manifest_path.name + f".corrupt_{now_tag()}")
            manifest_path.rename(corrupt)
            data = {"version": 1, "entries": []}
    else:
        data = {"version": 1, "entries": []}
    data["entries"].append(entry)
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(manifest_path)

def load_notebook(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    if "cells" not in nb:
        raise ValueError("Not a valid notebook")
    return nb

def validate_notebook(nb: dict):
    assert isinstance(nb, dict) and isinstance(nb.get("cells"), list)
    for i, c in enumerate(nb["cells"]):
        assert c.get("cell_type") in ("code", "markdown", "raw"), f"cell {i} bad type"
        assert "source" in c, f"cell {i} missing source"
    json.loads(json.dumps(nb))
    return True

def save_notebook(nb: dict, path: Path):
    tmp = path.with_suffix(".patched_tmp")
    tmp.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    validate_notebook(json.loads(tmp.read_text(encoding="utf-8")))
    tmp.replace(path)

def get_source(cell) -> str:
    src = cell["source"]
    if isinstance(src, list):
        return "".join(src)
    return src

def set_source(cell, text: str):
    # preserve original format
    if isinstance(cell["source"], list):
        cell["source"] = [text]
    else:
        cell["source"] = text

def find_cell(nb: dict, cell_id: str):
    for i, c in enumerate(nb["cells"]):
        if c.get("id") == cell_id:
            return i, c
    return -1, None

# ---------- main ----------
def main():
    global UID
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback", metavar="BACKUP_FILE", default=None)
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    target = Path(args.target).resolve()
    if not target.exists():
        print(f"[X] Target not found: {target}"); sys.exit(1)

    backup_root = find_backup_root(target)
    backup_root.mkdir(parents=True, exist_ok=True)
    log_path = backup_root / "IMPLEMENTATION_LOG.md"
    manifest_path = backup_root / "PATCH_MANIFEST.json"
    mirror = backup_root / target.name
    lock_path = mirror / f"{target.name}.patch.lock"
    mirror.mkdir(parents=True, exist_ok=True)
    UID = f"{now_tag()}_{PATCH_TAG}_{hashlib.sha1(f'{target}|{now_tag()}'.encode()).hexdigest()[:6]}"

    # ROLLBACK
    if args.rollback:
        bk = Path(args.rollback).resolve()
        if not bk.exists():
            print(f"[X] Backup not found: {bk}"); sys.exit(1)
        if not args.yes:
            print(f"Restore {target} from {bk}? Type YES:")
            if input().strip() != "YES":
                print("[--] Aborted"); sys.exit(0)
        safety = target.with_suffix(target.suffix + f".pre_rollback_{now_tag()}")
        shutil.copy2(target, safety); shutil.copy2(bk, target)
        append_log(log_path, f"\n## [{now()}] ROLLBACK\n- From: {bk}\n- Safety: {safety}\n- Result: RESTORED\n")
        print(f"[OK] Restored. Safety copy: {safety}"); sys.exit(0)

    log("[>] Reading target notebook ...")
    try:
        nb = load_notebook(target)
    except Exception as e:
        print(f"[X] Parse failed: {e}"); sys.exit(2)

    idx, cell = find_cell(nb, TARGET_CELL_ID)
    if cell is None:
        print(f"[X] Cell id '{TARGET_CELL_ID}' not found"); sys.exit(3)
    src = get_source(cell)

    if NEW_BLOCK.strip() in src and OLD_BLOCK.strip() not in src:
        print(f"[--] PATCH already applied to cell {TARGET_CELL_ID} -- skipping")
        append_log(log_path, f"\n## [{now()}] SKIPPED\n- Cell already patched\n- UID: {UID}\n")
        sys.exit(0)

    if OLD_BLOCK.strip() not in src:
        print(f"[X] Old block not found in cell {TARGET_CELL_ID}")
        print("----- first 300 chars of cell -----")
        print(src[:300])
        sys.exit(4)

    if args.dry_run:
        new_src = src.replace(OLD_BLOCK, NEW_BLOCK)
        print("=== DRY RUN ===")
        print(f"Would modify cell id : {TARGET_CELL_ID} (index {idx})")
        print(f"Old block length     : {len(OLD_BLOCK)} chars")
        print(f"New block length     : {len(NEW_BLOCK)} chars")
        print(f"Delta                : +{len(NEW_BLOCK)-len(OLD_BLOCK)} chars")
        print(f"Would backup to      : {mirror}")
        append_log(log_path, f"\n## [{now()}] DRY-RUN\n- Cell: {TARGET_CELL_ID}\n- UID: {UID}\n")
        print("[!] DRY-RUN MODE -- no files written"); sys.exit(0)

    # APPLY
    acquire_lock(lock_path)
    try:
        log("[>] Backup original notebook ...")
        bmirror, backup_path = make_backup(target, backup_root)
        log(f"    [OK] {backup_path}")

        log("[>] Patching CELL 4 ...")
        new_src = src.replace(OLD_BLOCK, NEW_BLOCK)
        set_source(cell, new_src)

        log("[>] Validating & saving ...")
        save_notebook(nb, target)
        log(f"    [OK] Saved {target}")

        append_log(log_path, f"""
## [{now()}] APPLY
- Target : {target}
- Cell   : {TARGET_CELL_ID} (index {idx})
- Patch  : {PATCH_TAG} ({UID})
- Backup : {backup_path}
- Result : SUCCESS
""")
        update_manifest(manifest_path, {
            "patch_uid": UID, "patch_tag": PATCH_TAG,
            "patch_script": "apply_fix_cpu_safe.py",
            "target_file": str(target), "file_type": "jupyter/kaggle",
            "mode": "APPLY", "timestamp": now(), "status": "SUCCESS",
            "patches": [{"id": 1, "status": "APPLIED", "reason": "GPU block made CPU-safe"}],
            "backup_folder": str(bmirror), "backup_file": str(backup_path),
            "validation": "PASSED", "rollback": "NOT REQUIRED",
            "duration_seconds": 0, "warnings": [], "errors": [],
        })

        print("=" * 60)
        print("PATCH SUMMARY")
        print("=" * 60)
        print(f"Mode          : APPLY")
        print(f"Patch UID     : {UID}")
        print(f"Applied       : 1")
        print(f"Skipped       : 0")
        print(f"Failed        : 0")
        print(f"Validation    : PASSED")
        print(f"Backup Folder : {bmirror}")
        print(f"Backup File   : {backup_path}")
        print(f"Log           : {log_path}")
        print(f"Manifest      : {manifest_path}")
        print(f"Final Result  : SUCCESS")
        print("=" * 60)

    except Exception as e:
        print(f"[X] FAILED: {e}")
        traceback.print_exc()
        append_log(log_path, f"\n## [{now()}] FAILED\n- Error: {e}\n- UID: {UID}\n")
        sys.exit(5)
    finally:
        release_lock(lock_path)

if __name__ == "__main__":
    main()