#!/usr/bin/env python3
"""
apply_fix_paper_method.py

Patch NIS3D baseline notebook (Sajadul's original) to implement the paper's
Cellpose methodology (3-plane 2D inference) plus safe Cellpose-cyto chunked 3D
inference.

Usage:
    python apply_fix_paper_method.py <notebook.ipynb> [options]

Options:
    --dry-run                 Show planned changes, do not modify
    --rollback <backup_file>  Restore from a specific backup
    --yes                     Skip confirmation for rollback
    --timeout <seconds>       Max runtime (default 900)
    --force-unlock            Override a stale lock
"""
import argparse
import hashlib
import json
import os
import shutil
import signal
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

PATCH_TAG = "paper_method"
PATCH_DESC = (
    "Implement paper's Cellpose methodology (3-plane 2D inference for nuclei; "
    "chunked 3D for cyto) inside CELL 8 RUNNER. StarDist z-downsample preserved."
)
TARGET_CELL_ID = "e73050ce"

# -------------------------------------------------------------------
# Exact OLD/NEW marker strings inside the notebook source
# -------------------------------------------------------------------
OLD_RUNNER_HEADER = "RUNNER = r'''"
OLD_RUNNER_TAIL   = "'''\n(BASE / \"run_job.py\").write_text(RUNNER)"

NEW_RUNNER = r'''RUNNER = r"""
import sys, os, json, time
import numpy as np, tifffile
from skimage.segmentation import watershed
from scipy import ndimage

method, vol = sys.argv[1], sys.argv[2]
cfg = json.load(open("/kaggle/working/baseline/config.json"))
OUT = cfg["out_dir"]
sys.path.insert(0, "/kaggle/working"); sys.path.insert(0, cfg["qc_dir"])
from nis3d_metrics import evaluate

t_all = time.time()
files = cfg["test"][vol]
raw = tifffile.imread(files["img"])
gt = tifffile.imread(files["gt"]).astype(np.int32)
conf = tifffile.imread(files["conf"])
native = raw.shape
sp = cfg["spacing"][vol]
work = tuple(int(round(n * s / 1.0)) for n, s in zip(native, sp))
diam_px = cfg["diam_um"][vol]

if work != native:
    import torch, torch.nn.functional as F
    x = torch.from_numpy(raw.astype(np.float32)).cuda()[None, None]
    x = F.interpolate(x, size=(native[0], work[1], work[2]), mode="area")
    x = F.interpolate(x, size=work, mode="trilinear", align_corners=False)
    x = x[0, 0].cpu().numpy(); del raw
    import torch as _t; _t.cuda.empty_cache()
else:
    x = raw.astype(np.float32); del raw
print(f"[{method}|{vol}] native={native} work={work} diam_px={diam_px:.2f}", flush=True)

def nn_idx(n_from, n_to):
    return np.minimum(((np.arange(n_to) + 0.5) * n_from / n_to).astype(np.int64), n_from - 1)

# ============================================================
# 3-plane 2D inference (paper's Cellpose 3D extension)
# ============================================================
def cellpose_3plane_2d(x_norm, diam_px, model_type):
    from cellpose import models
    import torch
    m = models.CellposeModel(gpu=True, model_type=model_type)

    def run_2d_slices(vol_3d):
        prob = np.zeros(vol_3d.shape, dtype=np.float32)
        n = vol_3d.shape[0]
        for i in range(n):
            sl = vol_3d[i]
            out = m.eval(sl, channels=[0, 0], diameter=diam_px,
                         do_3D=False, progress=None)
            mask = np.asarray(out[0])
            prob[i] = (mask > 0).astype(np.float32)
            if i % 50 == 0:
                torch.cuda.empty_cache()
        return prob

    print("  XY view...", flush=True)
    P_xy = run_2d_slices(x_norm)
    print("  XZ view...", flush=True)
    P_xz = run_2d_slices(x_norm.transpose(1, 0, 2)).transpose(1, 0, 2)
    print("  YZ view...", flush=True)
    P_yz = run_2d_slices(x_norm.transpose(2, 0, 1)).transpose(1, 2, 0)

    P_avg = (P_xy + P_xz + P_yz) / 3.0
    binary = P_avg > 0.5
    if binary.sum() == 0:
        return np.zeros(x_norm.shape, dtype=np.int32), P_avg

    from skimage.feature import peak_local_max
    dist = ndimage.distance_transform_edt(binary)
    coords = peak_local_max(dist, min_distance=3, labels=binary, exclude_border=False)
    markers = np.zeros(binary.shape, dtype=np.int32)
    for i, c in enumerate(coords, 1):
        markers[tuple(c)] = i
    lab = watershed(-dist, markers, mask=binary).astype(np.int32)
    cnt = np.bincount(lab.ravel())
    lab[(cnt < 15)[lab]] = 0
    u = np.unique(lab); lab = np.searchsorted(u, lab).astype(np.int32)
    return lab, P_avg

x_norm = (x - x.min()) / (x.max() - x.min() + 1e-8)

t0 = time.time()
extra = {}
lab = None

if method == "cellpose_nuclei":
    lab, _ = cellpose_3plane_2d(x_norm, diam_px, "nuclei")
    extra["method_used"] = "3plane-2D"

elif method == "cellpose_cyto":
    from cellpose import models
    import torch
    m = models.CellposeModel(gpu=True, model_type="cyto")
    Z = x_norm.shape[0]
    chunk_z = 32
    lab = np.zeros(x_norm.shape, dtype=np.int32)
    max_id = 0
    for z0 in range(0, Z, chunk_z):
        z1 = min(z0 + chunk_z, Z)
        zo0 = max(0, z0 - 4); zo1 = min(Z, z1 + 4)
        chunk = x_norm[zo0:zo1]
        out = m.eval(chunk, channels=[0, 0], diameter=diam_px, do_3D=True,
                     anisotropy=1.0, z_axis=0, batch_size=1, min_size=15,
                     progress=None)
        chunk_lab = np.asarray(out[0]).astype(np.int32)
        inner = chunk_lab[(z0-zo0):(z1-zo0)].copy()
        inner[inner > 0] += max_id
        lab[z0:z1] = inner
        max_id = int(lab.max())
        torch.cuda.empty_cache()
    u = np.unique(lab); lab = np.searchsorted(u, lab).astype(np.int32)
    extra["method_used"] = "chunked-3D"

elif method == "stardist":
    os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    from stardist.models import StarDist3D
    from csbdeep.utils import normalize
    model = StarDist3D.from_pretrained("3D_demo")
    Z = x.shape[0]; n = Z // 2
    xs = (x[0:2 * n:2] + x[1:2 * n:2]) * 0.5
    xs = normalize(xs, 1, 99.8, axis=(0, 1, 2)).astype(np.float32)
    if xs.size > 50_000_000:
        res = model.predict_instances_big(xs, axes="ZYX",
            block_size=(64, 256, 256), min_overlap=(16, 32, 32),
            context=(16, 32, 32), show_progress=False)
        ls = res[0] if isinstance(res, tuple) else res
    else:
        ls, _ = model.predict_instances(xs,
            n_tiles=model._guess_n_tiles(xs), show_tile_progress=False)
    ls = np.asarray(ls).astype(np.int32)
    lab = ls[np.minimum(np.arange(Z) // 2, n - 1)]
    extra["method_used"] = "z-downsample-2x"

elif method == "qcanet":
    import torch, qcanet_infer
    dev = torch.device("cuda:0")
    bn = cfg["qc_bn_mode"]
    nsn, ndn = qcanet_infer.load_qcanet(cfg["qc_dir"], dev, bn)
    lab, _, _ = qcanet_infer.qcanet_segment(
        x, nsn, ndn, dev, bn_mode=bn, resolution=(1.0, 1.0, 1.0),
        patch=96, stride=48, delete=0, scaling=True)
    lab = lab.astype(np.int32)
    extra["method_used"] = "original-port"

else:
    raise ValueError(method)

t_infer = time.time() - t0
try:
    del x
except NameError:
    pass

if lab.shape != native:
    lab = lab[nn_idx(lab.shape[0], native[0])]
    lab = lab[:, nn_idx(lab.shape[1], native[1]), :]
    lab = lab[:, :, nn_idx(lab.shape[2], native[2])]
assert lab.shape == gt.shape, (lab.shape, gt.shape)

t1 = time.time()
res = evaluate(lab, gt, conf)
t_eval = time.time() - t1
np.savez_compressed(f"{OUT}/preds/{method}__{vol}.npz", labels=lab)
res.update(method=method, volume=vol, t_infer_s=t_infer, t_eval_s=t_eval,
           t_total_s=time.time()-t_all, diam_px=diam_px,
           shape_native=list(native), shape_work=list(work), **extra)
json.dump(res, open(f"{OUT}/results/{method}__{vol}.json", "w"), indent=1)
print("DONE", json.dumps({k:(round(v,4) if isinstance(v,float) else v)
       for k,v in res.items() if k.startswith("W_") or k.startswith("n_") or k=="FP"}), flush=True)
"""

(BASE / "run_job.py").write_text(RUNNER)'''

# -------------------------------------------------------------------
# Utilities
# -------------------------------------------------------------------
def log(msg, kind="i"):
    sym = {"ok": "[OK]", "skip": "[--]", "err": "[X]", "warn": "[!]",
           "info": "[i]", "prog": "[>]"}.get(kind, "[i]")
    print(f"{sym} {msg}", flush=True)


def sha1_short(s):
    return hashlib.sha1(s.encode("utf-8", "replace")).hexdigest()[:6]


def now_stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def get_source_str(cell):
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(src)
    return src


def set_source(cell, text):
    if isinstance(cell.get("source"), list):
        cell["source"] = text.splitlines(keepends=True)
    else:
        cell["source"] = text


def find_backup_root(target: Path) -> Path:
    for parent in [target.parent, *target.parents]:
        candidate = parent / ".patch_backups"
        if candidate.is_dir():
            return candidate
    bf = target.parent / ".patch_backups"
    bf.mkdir(parents=True, exist_ok=True)
    return bf


def mirror_backup_dir(backup_root: Path, target: Path) -> Path:
    try:
        rel = target.resolve().relative_to(Path.cwd().resolve())
        bdir = backup_root / rel.parent
    except Exception:
        bdir = backup_root / target.name
    bdir.mkdir(parents=True, exist_ok=True)
    return bdir


def acquire_lock(lock_path: Path, patch_uid: str, force: bool = False):
    if lock_path.exists():
        age = time.time() - lock_path.stat().st_mtime
        if age < 3600 and not force:
            try:
                print(lock_path.read_text())
            except Exception:
                pass
            raise RuntimeError("Lock held (<1h). Use --force-unlock to override.")
        log(f"Stale lock ({age/60:.0f} min) - overriding", "warn")
    lock_path.write_text(
        f"PID          : {os.getpid()}\n"
        f"Hostname     : {os.uname().nodename if hasattr(os, 'uname') else 'unknown'}\n"
        f"Patch UID    : {patch_uid}\n"
        f"Patch Tag    : {PATCH_TAG}\n"
        f"Acquired At  : {now_iso()}\n"
    )


def release_lock(lock_path: Path):
    try:
        if lock_path.exists():
            lock_path.unlink()
    except Exception:
        pass


def append_log(log_path: Path, entry: str):
    existing = log_path.read_text(encoding="utf-8") if log_path.exists() else \
        "# NIS3D Project - Implementation Log\n\n"
    new = existing + "\n" + entry + "\n"
    tmp = log_path.with_suffix(log_path.suffix + ".tmp")
    tmp.write_text(new, encoding="utf-8")
    _ = tmp.read_text(encoding="utf-8")
    os.replace(tmp, log_path)


def update_manifest(manifest_path: Path, entry: dict):
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "entries" not in data:
                raise ValueError("Bad manifest structure")
        except Exception as e:
            log(f"Manifest corrupted ({e}); preserving as .corrupt_*", "warn")
            corrupt = manifest_path.with_name(
                manifest_path.name + ".corrupt_" + now_stamp())
            shutil.move(str(manifest_path), str(corrupt))
            data = {"version": 1, "entries": []}
    else:
        data = {"version": 1, "entries": []}
    data["entries"].append(entry)
    tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _ = json.loads(tmp.read_text(encoding="utf-8"))
    os.replace(tmp, manifest_path)


# -------------------------------------------------------------------
# Core patch logic
# -------------------------------------------------------------------
def apply_patch(nb_path: Path, dry_run: bool, timeout: int, force_unlock: bool):
    if not nb_path.exists():
        log(f"Target not found: {nb_path}", "err")
        return 3
    if nb_path.is_dir():
        log(f"Target is a directory: {nb_path}", "err")
        return 3

    t_start = time.time()
    patch_uid = f"{now_stamp()}_{PATCH_TAG}_{sha1_short(str(nb_path) + PATCH_DESC)}"

    try:
        raw = nb_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = nb_path.read_text(encoding="utf-8-sig")

    try:
        nb = json.loads(raw)
    except Exception as e:
        log(f"Notebook is not valid JSON: {e}", "err")
        return 4

    cells = nb.get("cells", [])
    if not isinstance(cells, list):
        log("Notebook has no valid 'cells' list", "err")
        return 4

    target = None
    for cell in cells:
        if cell.get("id") == TARGET_CELL_ID:
            target = cell
            break
    if target is None:
        for cell in cells:
            if cell.get("cell_type") == "code":
                s = get_source_str(cell)
                if "Baseline job runner" in s and "run_job.py" in s:
                    target = cell
                    break
    if target is None:
        log(f"Target cell not found (id={TARGET_CELL_ID})", "err")
        return 5

    src = get_source_str(target)

    if 'extra["method_used"] = "3plane-2D"' in src:
        log("Patch already applied (marker found) - skipping", "skip")
        return 0

    # Locate the RUNNER block boundaries
    i0 = src.find(OLD_RUNNER_HEADER)
    if i0 < 0:
        log("RUNNER header not found in target cell", "err")
        return 6
    i1 = src.find(OLD_RUNNER_TAIL, i0)
    if i1 < 0:
        log("RUNNER tail not found in target cell", "err")
        return 6
    i1 += len(OLD_RUNNER_TAIL)

    new_src = src[:i0] + NEW_RUNNER + src[i1:]

    # Sanity: Python syntax must compile
    try:
        compile(new_src, str(nb_path) + "::cell", "exec")
    except SyntaxError as e:
        log(f"Patched cell has SyntaxError: {e}", "err")
        return 7

    if dry_run:
        log("DRY-RUN: cell would be modified", "info")
        print("=" * 70)
        print("OLD (first 500 chars of block):")
        print(src[i0:i0+500])
        print("-" * 70)
        print("NEW (first 500 chars):")
        print(NEW_RUNNER[:500])
        print("=" * 70)
        log("DRY-RUN - no files were modified", "warn")
        return 0

    backup_root = find_backup_root(nb_path)
    bdir = mirror_backup_dir(backup_root, nb_path)
    bname = f"{nb_path.name}.bak_{now_stamp()}_{PATCH_TAG}"
    bfile = bdir / bname
    if bfile.exists():
        log(f"Backup collision: {bfile}", "err")
        return 8
    shutil.copy2(nb_path, bfile)
    log(f"Backup created: {bfile}", "ok")

    info = bdir / (bname + ".info.txt")
    info.write_text(
        f"Patch script     : apply_fix_paper_method.py\n"
        f"Patch tag        : {PATCH_TAG}\n"
        f"Patch UID        : {patch_uid}\n"
        f"Description      : {PATCH_DESC}\n"
        f"Applied at       : {now_iso()}\n"
        f"Original file    : {nb_path.resolve()}\n"
        f"Backup folder    : {bdir.resolve()}\n"
        f"Backup file      : {bfile.resolve()}\n",
        encoding="utf-8",
    )

    lock = bdir / (nb_path.name + ".patch.lock")
    acquire_lock(lock, patch_uid, force=force_unlock)

    rollback_needed = False
    err_msg = ""
    try:
        set_source(target, new_src)

        out_text = json.dumps(nb, ensure_ascii=False, indent=1)
        tmp = nb_path.with_suffix(nb_path.suffix + ".patched_tmp")
        tmp.write_text(out_text, encoding="utf-8")

        check = json.loads(tmp.read_text(encoding="utf-8"))
        assert isinstance(check.get("cells"), list), "cells missing"

        os.replace(tmp, nb_path)
        log("Notebook updated", "ok")

        with info.open("a", encoding="utf-8") as fh:
            fh.write("Result: ALL PATCHES OK\n")

        duration = time.time() - t_start
        print("\n" + "=" * 60)
        print("PATCH SUMMARY")
        print("=" * 60)
        print(f"Mode               : APPLY")
        print(f"Patch UID          : {patch_uid}")
        print(f"Applied            : 1")
        print(f"Skipped            : 0")
        print(f"Failed             : 0")
        print(f"Warnings           : 0")
        print(f"Validation         : PASSED")
        print(f"Backup Folder      : {bdir.resolve()}")
        print(f"Backup File        : {bfile.resolve()}")
        print(f"Implementation Log : {(nb_path.parent / 'IMPLEMENTATION_LOG.md').resolve()}")
        print(f"Patch Manifest     : {(backup_root / 'PATCH_MANIFEST.json').resolve()}")
        print(f"Duration           : {duration:.2f} sec")
        print(f"Final Result       : SUCCESS")
        print("=" * 60)
        return 0

    except Exception as e:
        rollback_needed = True
        err_msg = str(e)
        log(f"Exception during patch: {e}", "err")
        traceback.print_exc()
        return 9
    finally:
        if rollback_needed:
            log("Rolling back from backup...", "warn")
            try:
                shutil.copy2(bfile, nb_path)
                log("Rollback OK", "ok")
            except Exception as re:
                log(f"ROLLBACK FAILED: {re}", "err")
        release_lock(lock)

        entry = (
            f"### [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
            f"SESSION 2 - Paper-method patch\n"
            f"- Status         : {'DONE' if not rollback_needed else 'FAILED'}\n"
            f"- Patch tag      : {PATCH_TAG}\n"
            f"- Patch UID      : {patch_uid}\n"
            f"- Target         : {nb_path.name} (cell {TARGET_CELL_ID})\n"
            f"- Changes        : 3-plane 2D inference for nuclei; "
            f"chunked 3D for cyto; stardist z-downsample preserved\n"
            f"- Backup folder  : {bdir.resolve()}\n"
            f"- Backup file    : {bfile.resolve()}\n"
            f"- Next           : Run CELL 8 on Kaggle GPU (Zebrafish_2), "
            f"compare vs paper Table 3.\n"
        )
        try:
            log_path = nb_path.parent / "IMPLEMENTATION_LOG.md"
            append_log(log_path, entry)
            log(f"Log updated: {log_path}", "ok")
        except Exception as le:
            log(f"LOG UPDATE FAILED: {le}", "err")

        try:
            manifest = backup_root / "PATCH_MANIFEST.json"
            update_manifest(manifest, {
                "patch_uid": patch_uid,
                "patch_tag": PATCH_TAG,
                "patch_script": "apply_fix_paper_method.py",
                "target_file": str(nb_path.resolve()),
                "file_type": "jupyter_notebook",
                "mode": "APPLY",
                "timestamp": now_iso(),
                "status": "SUCCESS" if not rollback_needed else "FAILED",
                "patches": [{
                    "id": 1,
                    "status": "APPLIED" if not rollback_needed else "FAILED",
                    "reason": "paper 3-plane method" if not rollback_needed else err_msg,
                }],
                "backup_folder": str(bdir.resolve()),
                "backup_file": str(bfile.resolve()),
                "validation": "PASSED" if not rollback_needed else "FAILED",
                "rollback": "SUCCESS" if rollback_needed else "NOT REQUIRED",
                "duration_seconds": round(time.time() - t_start, 3),
                "warnings": [],
                "errors": [] if not rollback_needed else [err_msg],
            })
        except Exception as me:
            log(f"MANIFEST UPDATE FAILED: {me}", "err")


def do_rollback(nb_path: Path, backup_file: Path, yes: bool):
    if not backup_file.exists():
        log(f"Backup not found: {backup_file}", "err")
        return 3
    if not yes:
        print(f"About to restore {backup_file} -> {nb_path}")
        print("Press ENTER to continue, Ctrl+C to abort.")
        try:
            input()
        except KeyboardInterrupt:
            log("Aborted by user", "warn")
            return 1
    safety = nb_path.with_name(nb_path.name + ".broken_" + now_stamp())
    shutil.copy2(nb_path, safety)
    log(f"Safety copy of current state: {safety}", "info")
    shutil.copy2(backup_file, nb_path)
    log("Rollback done", "ok")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="Path to notebook (.ipynb)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback", metavar="BACKUP_FILE")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--force-unlock", action="store_true")
    args = ap.parse_args()

    nb = Path(args.target).expanduser().resolve()

    if args.rollback:
        return do_rollback(nb, Path(args.rollback).expanduser().resolve(), args.yes)

    if args.dry_run:
        return apply_patch(nb, dry_run=True, timeout=args.timeout,
                           force_unlock=args.force_unlock)

    try:
        def _timeout(sig, frame):
            raise TimeoutError(f"Patch exceeded {args.timeout}s")
        signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(args.timeout)
    except Exception:
        pass

    try:
        return apply_patch(nb, dry_run=False, timeout=args.timeout,
                           force_unlock=args.force_unlock)
    except TimeoutError as te:
        log(str(te), "err")
        return 124
    finally:
        try:
            signal.alarm(0)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())