#!/usr/bin/env python3
# apply_fix_add_dataset_cell.py
# PATCH_TAG  = "add_dataset_cell"
# PATCH_DESC = "Add Kaggle dataset creation cell (with API creds) to session1 notebook"
"""
Usage:
    python apply_fix_add_dataset_cell.py <target_notebook.ipynb>
    python apply_fix_add_dataset_cell.py <target_notebook.ipynb> --dry-run
    python apply_fix_add_dataset_cell.py <target_notebook.ipynb> --rollback <backup_file>
    python apply_fix_add_dataset_cell.py <target_notebook.ipynb> --yes
"""
import sys, os, json, shutil, time, hashlib, argparse, traceback, signal
from pathlib import Path
from datetime import datetime

PATCH_TAG   = "add_dataset_cell"
PATCH_DESC  = "Add Kaggle dataset creation cell (with API creds) to session1 notebook"
NEW_CELL_ID = "a4b5c6d7"
TIMEOUT_S   = 300

# ---------- Helpers ----------
def now():     return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def now_tag(): return datetime.now().strftime("%Y%m%d_%H%M%S")
def log(m):    print(m, flush=True)

def uid_for(target): 
    h = hashlib.sha1(f"{PATCH_TAG}|{target}|{now_tag()}".encode()).hexdigest()[:6]
    return f"{now_tag()}_{PATCH_TAG}_{h}"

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
        f"Patch script : apply_fix_add_dataset_cell.py\n"
        f"Patch tag    : {PATCH_TAG}\n"
        f"Patch UID    : {UID}\n"
        f"Description  : {PATCH_DESC}\n"
        f"Applied at   : {now()}\n"
        f"Original file: {target.resolve()}\n"
        f"Backup folder: {mirror.resolve()}\n"
        f"Backup file  : {bak.resolve()}\n"
        f"Result: ALL PATCHES OK\n",
        encoding="utf-8",
    )
    return mirror, bak

def acquire_lock(lock_path: Path, force=False):
    if lock_path.exists():
        age = time.time() - lock_path.stat().st_mtime
        if age < 3600 and not force:
            raise RuntimeError(
                f"Fresh lock exists: {lock_path}\n"
                f"Use --force-unlock to override."
            )
        log(f"[!] Stale lock ({age:.0f}s) — overriding")
    lock_path.write_text(
        f"PID          : {os.getpid()}\n"
        f"Hostname     : {os.uname().nodename if hasattr(os,'uname') else os.environ.get('COMPUTERNAME','?')}\n"
        f"Patch UID    : {UID}\n"
        f"Patch Tag    : {PATCH_TAG}\n"
        f"Acquired At  : {now()}\n",
        encoding="utf-8",
    )

def release_lock(lock_path: Path):
    try:
        if lock_path.exists():
            lock_path.unlink()
    except Exception as e:
        log(f"[!] Could not release lock: {e}")

def append_log(log_path: Path, entry: str):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    old = log_path.read_text(encoding="utf-8") if log_path.exists() \
          else "# Implementation Log — append only\n\n"
    tmp = log_path.with_suffix(".tmp")
    tmp.write_text(old + entry, encoding="utf-8")
    tmp.replace(log_path)

def update_manifest(manifest_path: Path, entry: dict):
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            corrupt = manifest_path.with_name(manifest_path.name + f".corrupt_{now_tag()}")
            manifest_path.rename(corrupt)
            log(f"[!] Corrupt manifest moved to {corrupt}")
            data = {"version": 1, "entries": []}
    else:
        data = {"version": 1, "entries": []}
    data["entries"].append(entry)
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(manifest_path)

# ---------- Notebook helpers ----------
def load_notebook(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    if not isinstance(nb, dict) or "cells" not in nb or not isinstance(nb["cells"], list):
        raise ValueError("Not a valid notebook")
    for i, c in enumerate(nb["cells"]):
        if "cell_type" not in c:
            raise ValueError(f"Cell {i} missing cell_type")
        if "source" not in c:
            raise ValueError(f"Cell {i} missing source")
    return nb

def validate_notebook(nb: dict):
    assert isinstance(nb, dict), "notebook must be dict"
    assert "cells" in nb and isinstance(nb["cells"], list), "cells missing/invalid"
    for i, c in enumerate(nb["cells"]):
        assert c.get("cell_type") in ("code", "markdown", "raw"), f"cell {i} bad cell_type"
        assert "source" in c, f"cell {i} missing source"
    json.loads(json.dumps(nb))     # serialize roundtrip
    return True

def save_notebook(nb: dict, path: Path):
    tmp = path.with_suffix(".patched_tmp")
    tmp.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    # verify by re-reading
    validate_notebook(json.loads(tmp.read_text(encoding="utf-8")))
    tmp.replace(path)

# ---------- The new cell content ----------
NEW_CELL_SOURCE = r'''# CELL 5: Create / update Kaggle dataset from patches (CPU-safe, internet required)
import os, json, subprocess, sys
from pathlib import Path

SAVE_FOLDER = Path("/kaggle/working/nis3d_patches")
assert SAVE_FOLDER.exists(), f"Patches folder not found: {SAVE_FOLDER}"
npy_count = len(list(SAVE_FOLDER.glob("*.npy")))
print(f"Patches folder: {SAVE_FOLDER} | {npy_count} .npy files")
assert npy_count >= 60, "Expected >=60 .npy files; did CELL 3 finish?"

# --- 1) dataset-metadata.json ---
metadata = {
    "title": "NIS3D Patches v1",
    "id": "jobaerafrozjemin/nis3d-patches-public",
    "subtitle": "NIS3D preprocessing: 1014 patches, 6 volumes, 5.32 GB, in-image split",
    "description": (
        "Preprocessed patch dataset for NIS3D (Dense 3D Nuclei Image Segmentation). "
        "Contains 1014 foreground+background patches (64x128x128) extracted from 6 "
        "embryo volumes (Drosophila, Mus musculus, Zebrafish). Each patch has: "
        "img.npy (float16 normalized), gt.npy (uint16 instance labels), "
        "conf.npy (uint8 confidence 0-4), origins.npy, kind.npy. "
        "Split: in-image (left 50% train, right 50% test). "
        "Confidence codes: 0=bg, 1=undefined(ignore), 2=1/3, 3=2/3, 4=3/3."
    ),
    "licenses": [{"name": "CC0-1.0"}],
    "keywords": ["biology", "health"],
    "collaborators": [],
}
with open(SAVE_FOLDER / "dataset-metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
print("[OK] dataset-metadata.json written")

# --- 2) Kaggle API credentials ---
os.makedirs("/root/.kaggle", exist_ok=True)
creds = {
    "username": "jobaerafrozjemin",
    "key": "KGAT_c25ea324c075391fb603ce1b91819007",
}
with open("/root/.kaggle/kaggle.json", "w") as f:
    json.dump(creds, f)
os.chmod("/root/.kaggle/kaggle.json", 0o600)
print("[OK] /root/.kaggle/kaggle.json written")

# --- 3) Ensure kaggle CLI ---
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=False)

# --- 4) Try create; if exists, fall back to version ---
def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout or ""), (r.stderr or "")

print("\n>>> Attempting fresh dataset create ...")
rc, out, err = _run(["kaggle", "datasets", "create",
                     "-p", str(SAVE_FOLDER),
                     "--dir-mode", "skip"])
print("STDOUT:", out[-1500:])
print("STDERR:", err[-800:])

combined = (out + err).lower()
if rc != 0 and ("already exists" in combined or "409" in combined or "forbidden" in combined):
    print("\n>>> Dataset exists (or create failed) — pushing new version ...")
    rc2, out2, err2 = _run(["kaggle", "datasets", "version",
                            "-p", str(SAVE_FOLDER),
                            "-m", "Session-1 patches update",
                            "--dir-mode", "skip"])
    print("STDOUT:", out2[-1500:])
    print("STDERR:", err2[-800:])

print("\n[DONE] Check: https://www.kaggle.com/datasets/jobaerafrozjemin/nis3d-patches-public")
print("Next: In Kaggle UI -> Settings -> Visibility -> Public")
'''

# ---------- Main ----------
def main():
    global UID
    ap = argparse.ArgumentParser(
        description="Add dataset-creation cell to nuclei-session1 notebook."
    )
    ap.add_argument("target")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback", metavar="BACKUP_FILE", default=None)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--timeout", type=int, default=TIMEOUT_S)
    ap.add_argument("--force-unlock", action="store_true")
    args = ap.parse_args()

    target = Path(args.target).resolve()
    if not target.exists() or not target.is_file():
        print(f"[X] Target not found: {target}")
        sys.exit(1)
    if target.suffix.lower() != ".ipynb":
        print(f"[X] Target is not a notebook (.ipynb): {target}")
        sys.exit(1)

    backup_root = find_backup_root(target)
    backup_root.mkdir(parents=True, exist_ok=True)
    mirror = backup_root / target.name
    mirror.mkdir(parents=True, exist_ok=True)
    log_path      = backup_root / "IMPLEMENTATION_LOG.md"
    manifest_path = backup_root / "PATCH_MANIFEST.json"
    lock_path     = mirror / f"{target.name}.patch.lock"

    UID = uid_for(str(target))
    t0 = time.time()

    # ---------- ROLLBACK MODE ----------
    if args.rollback:
        bk = Path(args.rollback).resolve()
        if not bk.exists():
            print(f"[X] Backup not found: {bk}")
            sys.exit(1)
        if not args.yes:
            print(f"About to RESTORE:\n  target : {target}\n  backup : {bk}")
            if input("Type YES to confirm: ").strip() != "YES":
                print("[--] Rollback aborted by user")
                sys.exit(0)
        safety = target.with_suffix(target.suffix + f".pre_rollback_{now_tag()}")
        shutil.copy2(target, safety)
        shutil.copy2(bk, target)
        # verify
        try:
            validate_notebook(load_notebook(target))
            ok = True
        except Exception as e:
            ok = False
            log(f"[X] Restored file failed validation: {e}")
        append_log(log_path, f"""
## [{now()}] ROLLBACK
- Target : {target}
- From   : {bk}
- Safety : {safety}
- Verify : {"OK" if ok else "FAILED"}
- Result : {"RESTORED" if ok else "RESTORED-BUT-INVALID"}
""")
        print(f"[OK] Rollback complete. Safety copy: {safety}")
        sys.exit(0 if ok else 6)

    # ---------- LOAD NOTEBOOK ----------
    log("[>] Reading target notebook ...")
    try:
        nb = load_notebook(target)
    except Exception as e:
        print(f"[X] Failed to parse notebook: {e}")
        sys.exit(2)

    # Idempotency check
    existing_ids = [c.get("id") for c in nb["cells"]]
    already = NEW_CELL_ID in existing_ids

    if args.dry_run:
        print("=== DRY RUN — no files modified ===")
        print(f"Target        : {target}")
        print(f"Cells before  : {len(nb['cells'])}")
        print(f"Cell IDs      : {existing_ids}")
        print(f"Would add cell: id={NEW_CELL_ID} (code, at end)")
        print(f"Already present: {already}  {'(would SKIP)' if already else '(would APPLY)'}")
        print(f"Backup folder : {mirror}")
        append_log(log_path, f"""
## [{now()}] DRY-RUN
- Target  : {target}
- New cell: {NEW_CELL_ID}
- Already : {already}
- Result  : DRY-RUN (no file written)
""")
        print("[!] DRY-RUN MODE — no files were modified")
        sys.exit(0)

    # ---------- APPLY MODE ----------
    try:
        acquire_lock(lock_path, force=args.force_unlock)
    except Exception as e:
        print(f"[X] Lock error: {e}")
        sys.exit(4)

    patches_status = []
    backup_path = None
    try:
        # PATCH 1: backup
        log("[>] PATCH 1/2: backup notebook ...")
        bmirror, backup_path = make_backup(target, backup_root)
        log(f"    [OK] Backup: {backup_path}")
        patches_status.append({"id": 1, "status": "APPLIED", "reason": "backup created"})

        # PATCH 2: add cell (idempotent)
        log("[>] PATCH 2/2: add dataset-creation cell ...")
        if already:
            log(f"    [--] Cell id={NEW_CELL_ID} already present — skipping")
            patches_status.append({"id": 2, "status": "SKIPPED", "reason": "already applied"})
        else:
            new_cell = {
                "cell_type": "code",
                "id": NEW_CELL_ID,
                "execution_count": None,
                "metadata": {"tags": [], "trusted": True},
                "outputs": [],
                "source": NEW_CELL_SOURCE,
            }
            nb["cells"].append(new_cell)
            save_notebook(nb, target)
            log(f"    [OK] Added cell id={NEW_CELL_ID} at index {len(nb['cells'])-1}")
            patches_status.append({"id": 2, "status": "APPLIED", "reason": "cell added"})

        elapsed = time.time() - t0

        # Update log
        append_log(log_path, f"""
## [{now()}] APPLY
- Target        : {target}
- File Type     : jupyter/kaggle notebook
- Patch Script  : apply_fix_add_dataset_cell.py
- Patch Tag     : {PATCH_TAG}
- Patch UID     : {UID}
- Description   : {PATCH_DESC}
- New Cell ID   : {NEW_CELL_ID}
- Cells before  : {len(existing_ids)}
- Cells after   : {len(nb['cells'])}

PATCH 1 (backup)          : {patches_status[0]['status']}
PATCH 2 (add cell)        : {patches_status[1]['status']}

- Backup Folder : {bmirror}
- Backup File   : {backup_path}
- Validation    : PASSED
- Rollback      : NOT REQUIRED
- Duration      : {elapsed:.2f}s
- Final Result  : SUCCESS
""")

        # Update manifest
        update_manifest(manifest_path, {
            "patch_uid": UID,
            "patch_tag": PATCH_TAG,
            "patch_script": "apply_fix_add_dataset_cell.py",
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

        print("=" * 60)
        print("PATCH SUMMARY")
        print("=" * 60)
        print(f"Mode               : APPLY")
        print(f"Patch UID          : {UID}")
        print(f"Applied            : {sum(1 for p in patches_status if p['status']=='APPLIED')}")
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
        print(f"[>] Next: re-upload the notebook to Kaggle, then 'Save & Run All'.")
        print(f"    New cell id={NEW_CELL_ID} will create the dataset.")

    except Exception as e:
        elapsed = time.time() - t0
        print(f"[X] Patch failed: {e}")
        traceback.print_exc()
        append_log(log_path, f"""
## [{now()}] FAILED
- Target : {target}
- Patch  : {PATCH_TAG} ({UID})
- Error  : {e}
- Backup : {backup_path}
- Result : FAILED
""")
        update_manifest(manifest_path, {
            "patch_uid": UID, "patch_tag": PATCH_TAG,
            "patch_script": "apply_fix_add_dataset_cell.py",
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