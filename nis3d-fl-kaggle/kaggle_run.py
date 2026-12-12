"""
Kaggle automation helper for nis3d-fl-kaggle.

Loads credentials from local .env (NEVER prints tokens/keys), updates
kernel-metadata.json dynamically, and lets you check, switch modes, push,
monitor live 0-100% progress, download outputs, and back up to a persistent
Kaggle Dataset.

Usage:
    python kaggle_run.py check
    python kaggle_run.py set-mode CENTRALIZED_ONLY
    python kaggle_run.py push [--no-run]
    python kaggle_run.py status
    python kaggle_run.py progress
    python kaggle_run.py output
    python kaggle_run.py watch [--interval 20]
    python kaggle_run.py backup --stage stage1_centralized
"""

import argparse
import html
import json
import os
import re
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

# Prevent blocking SSL/HTTP reads from stalling watch indefinitely
socket.setdefaulttimeout(25)

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
META_PATH = BASE_DIR / "kernel-metadata.json"
OUT_ROOT = BASE_DIR / "outputs"
BACKUP_ROOT = BASE_DIR / "backups"
KG_DS_ROOT = BASE_DIR / "kaggle_backup_dataset"
PCT_RE = re.compile(r"@PCT@\s*(\d+)\|(?:\[[^\]]*\]\s*\d+%\s*\|\s*)?(.*)")
VALID_MODES = (
    "SMOKE_TEST",
    "CENTRALIZED_ONLY",
    "LOCAL_ONLY",
    "FL_ONLY",
    "CENTRALIZED_AND_FL",
    "CALIBRATE_SAVED",
    "FEDPER_EQUAL",
    "UPGRADED_CENT_32CH",
    "UPGRADED_LOCAL_32CH",
    "ENSEMBLE_HMAX",
    "ENSEMBLE_FAST",
    "FEDPER_WARMSTART",
    "FEDPER_32CH",
    "ENSEMBLE_V2_32CH",
)


def load_auth_env():
    """Load .env from this folder without exposing values."""
    if not ENV_PATH.exists():
        print(f"[ERROR] Missing {ENV_PATH}")
        print(f"Copy {BASE_DIR / '.env.example'} to {ENV_PATH} and fill in your Kaggle API token.")
        sys.exit(1)

    load_dotenv(dotenv_path=ENV_PATH, override=True)

    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()

    placeholders = {"", "your_kaggle_username", "your_kaggle_api_key", "your_token_here"}
    has_token = token not in placeholders
    has_legacy = (user not in placeholders) and (key not in placeholders)

    if not has_token and not has_legacy:
        print("[ERROR] Neither KAGGLE_API_TOKEN nor (KAGGLE_USERNAME + KAGGLE_KEY) is set in .env.")
        sys.exit(1)

    if user in placeholders:
        os.environ.pop("KAGGLE_USERNAME", None)
    if key in placeholders:
        os.environ.pop("KAGGLE_KEY", None)
    if token in placeholders:
        os.environ.pop("KAGGLE_API_TOKEN", None)


def get_api():
    """Authenticate KaggleApi cleanly using .env credentials."""
    load_auth_env()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    resolved_user = api.config_values.get(api.CONFIG_NAME_USER) or os.environ.get("KAGGLE_USERNAME")
    if not resolved_user:
        print("[ERROR] Could not resolve Kaggle username from credentials.")
        sys.exit(1)
    return api, resolved_user


def sync_metadata(username: str) -> str:
    """Update kernel-metadata.json id using username + KAGGLE_KERNEL_SLUG."""
    slug = os.environ.get("KAGGLE_KERNEL_SLUG", "nis3d-fl-benchmark").strip() or "nis3d-fl-benchmark"
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    kernel_id = f"{username}/{slug}"
    meta["id"] = kernel_id
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return kernel_id


def cmd_set_mode(args):
    nb_path = BASE_DIR / json.loads(META_PATH.read_text(encoding="utf-8"))["code_file"]
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    replaced = False
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        new_src, n = re.subn(r'(?m)^MODE\s*=\s*"[A-Z0-9_]+"', f'MODE = "{args.mode}"', src, count=1)
        if n > 0:
            c["source"] = new_src.splitlines(keepends=True)
            replaced = True
            break
    if not replaced:
        print("[ERROR] Could not find MODE = '...' in notebook.")
        sys.exit(1)
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Updated {nb_path.name} -> MODE = \"{args.mode}\"", flush=True)


def cmd_check(_args):
    api, user = get_api()
    kernel_id = sync_metadata(user)
    print(f"[OK] Authenticated as Kaggle user: {user}")
    print(f"[OK] Configured kernel ID       : {kernel_id}")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    for ds in meta.get("dataset_sources", []):
        try:
            files = api.dataset_list_files(ds)
            n_files = len(getattr(files, "files", []) or [])
            print(f"[OK] Dataset accessible         : {ds} ({n_files} top items)")
        except Exception as e:
            print(f"[WARN] Dataset check failed for {ds}: {e}")


def cmd_push(args):
    api, user = get_api()
    kernel_id = sync_metadata(user)
    nb_path = BASE_DIR / json.loads(META_PATH.read_text(encoding="utf-8"))["code_file"]
    json.loads(nb_path.read_text(encoding="utf-8"))

    print(f"[PUSH] Pushing {nb_path.name} -> {kernel_id} (no_run={args.no_run})...", flush=True)
    resp = api.kernels_push(str(BASE_DIR), no_run=args.no_run)
    print(f"[OK] Response ref: {getattr(resp, 'ref', kernel_id)}", flush=True)
    print(f"[URL] https://www.kaggle.com/code/{kernel_id}", flush=True)


def get_status(api, kernel_id: str):
    st = api.kernels_status(kernel_id)
    status_val = getattr(st, "status", None)
    status_str = str(status_val).split(".")[-1].lower() if status_val is not None else str(st).lower()
    fail_msg = getattr(st, "failure_message", None) or getattr(st, "failureMessage", None)
    return status_str, fail_msg


def fetch_live_progress(api, kernel_id: str, timeout_sec: float = 5.0):
    """Read available live SSE/log lines from Kaggle and parse @PCT@ markers."""
    lines = []

    def reader():
        try:
            for ev in api.kernels_logs_stream(kernel_id):
                data = ev.get("data", "")
                if data:
                    lines.append(data.rstrip("\n"))
        except Exception:
            pass

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    t.join(timeout=timeout_sec)

    pct = 0
    stage = "Starting / Waiting in Kaggle queue"
    clean_logs = []
    for ln in lines:
        txt = ln
        if ln.lstrip().startswith("{") or ln.lstrip().startswith(",{"):
            try:
                obj = json.loads(ln.lstrip(","))
                txt = str(obj.get("data", ln)).rstrip("\n")
            except Exception:
                txt = ln
        m = PCT_RE.search(txt)
        if m:
            pct = max(pct, min(100, int(m.group(1))))
            stage = m.group(2).strip() or stage
        if txt.strip():
            clean_logs.append(txt)

    return pct, stage, clean_logs[-12:]


def format_bar(pct: int, width: int = 20) -> str:
    filled = int(round(width * pct / 100.0))
    return "#" * filled + "-" * (width - filled)


def write_live_dashboard(slug: str, kernel_id: str, status_str: str, pct: int, stage: str, recent_logs):
    out_dir = OUT_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    if "complete" in status_str and pct < 100:
        pct = 100
        stage = "Completed on Kaggle"
    elif "queued" in status_str and pct == 0:
        stage = "Queued on Kaggle (waiting for GPU)"

    payload = {
        "kernel_id": kernel_id,
        "status": status_str,
        "pct": pct,
        "bar": format_bar(pct),
        "stage": stage,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "recent_logs": recent_logs,
    }
    (out_dir / "live_progress.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    badge_color = "#16a34a" if "complete" in status_str else "#dc2626" if "error" in status_str else "#2563eb"
    logs_html = "\n".join(html.escape(x) for x in recent_logs) or "(waiting for logs...)"
    dashboard_html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="5">
  <title>NIS3D FL Live Progress ({pct}%)</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
    .wrap {{ max-width: 760px; margin: 0 auto; background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 22px; }}
    .row {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
    .badge {{ background: {badge_color}; color: #fff; font-weight: 700; font-size: 12px; padding: 4px 10px; border-radius: 999px; text-transform: uppercase; }}
    .pct {{ font-size: 34px; font-weight: 800; font-variant-numeric: tabular-nums; }}
    .track {{ width: 100%; height: 18px; background: #0f172a; border-radius: 999px; overflow: hidden; margin: 14px 0; border: 1px solid #334155; }}
    .fill {{ width: {pct}%; height: 100%; background: linear-gradient(90deg, #3b82f6, #10b981); transition: width .3s ease; }}
    .stage {{ font-size: 15px; color: #cbd5e1; margin-bottom: 14px; }}
    pre {{ background: #020617; color: #94a3b8; padding: 12px; border-radius: 8px; font-size: 12px; overflow-x: auto; max-height: 280px; }}
    .meta {{ font-size: 12px; color: #94a3b8; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="row">
      <div>
        <div style="font-weight:700;font-size:18px;">NIS3D Federated Learning — Kaggle Live Progress</div>
        <div class="meta">{html.escape(kernel_id)} | Updated: {payload['updated_at']} (auto-refreshes every 5s)</div>
      </div>
      <span class="badge">{html.escape(status_str)}</span>
    </div>
    <div class="row" style="margin-top:16px;">
      <div class="pct">{pct}% <span style="font-size:16px;color:#94a3b8;font-weight:500;">/ 100%</span></div>
    </div>
    <div class="track"><div class="fill"></div></div>
    <div class="stage">Current stage: <strong>{html.escape(stage)}</strong></div>
    <pre>{logs_html}</pre>
  </div>
</body>
</html>
"""
    (out_dir / "live_status.html").write_text(dashboard_html, encoding="utf-8")
    return payload


def cmd_status(_args):
    api, user = get_api()
    kernel_id = sync_metadata(user)
    status_str, fail_msg = get_status(api, kernel_id)
    print(f"[{kernel_id}] status = {status_str}", flush=True)
    if fail_msg:
        print(f"Failure message: {fail_msg}", flush=True)


def cmd_progress(_args):
    api, user = get_api()
    kernel_id = sync_metadata(user)
    slug = kernel_id.split("/", 1)[1]
    status_str, fail_msg = get_status(api, kernel_id)
    pct, stage, recent = fetch_live_progress(api, kernel_id, timeout_sec=5.0)
    payload = write_live_dashboard(slug, kernel_id, status_str, pct, stage, recent)
    print(f"[{payload['bar']}] {payload['pct']:3d}% / 100% | status={status_str} | {payload['stage']}", flush=True)
    if fail_msg:
        print(f"Failure message: {fail_msg}", flush=True)


def cmd_output(_args):
    import time as _time

    api, user = get_api()
    kernel_id = sync_metadata(user)
    slug = kernel_id.split("/", 1)[1]
    out_dir = OUT_ROOT / slug
    print(f"[DOWNLOAD] Fetching outputs for {kernel_id} -> {out_dir}", flush=True)
    outfiles = []
    last_err = None
    for attempt in range(1, 5):
        try:
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            outfiles, _ = api.kernels_output(kernel_id, path=str(out_dir), force=True, quiet=False)
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Download attempt {attempt}/4 failed: {type(exc).__name__}: {exc}", flush=True)
            if attempt < 4:
                _time.sleep(5)
    if last_err is not None:
        raise last_err
    print(f"[OK] Downloaded {len(outfiles)} file(s).", flush=True)
    log_path = out_dir / f"{slug}.log"
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        print("--- Tail of execution log (last 25 lines) ---", flush=True)
        for ln in lines[-25:]:
            print(ln, flush=True)


def cmd_quota(_args):
    api, user = get_api()
    with api.build_kaggle_client() as kaggle:
        q = kaggle.kernels.kernels_api_client.get_accelerator_quota_statistics()
    q_dict = q.to_dict() if hasattr(q, "to_dict") else json.loads(str(q))
    gpu = q_dict.get("gpuQuota", {})
    used_s = float(str(gpu.get("timeUsed", "0")).replace(".0s", "").replace("s", "") or 0.0)
    tot_s = float(str(gpu.get("totalTimeAllowed", "21600")).replace(".0s", "").replace("s", "") or 21600.0)
    used_h = used_s / 3600.0
    rem_api_s = max(0.0, tot_s - used_s)
    rem_30h_s = max(0.0, 30.0 * 3600.0 - used_s)
    print(
        f"[QUOTA | {user}] Used: {used_h:.2f}h ({used_s/60:.1f} min) | "
        f"Verified 30h Remaining: {rem_30h_s/3600:.2f}h ({rem_30h_s/60:.0f} min) | "
        f"API-Field Cap ({tot_s/3600:.0f}h): {rem_api_s/60:.1f} min | Refresh: {q_dict.get('quotaRefreshTime')}",
        flush=True,
    )


def cmd_watch(args):
    api, user = get_api()
    kernel_id = sync_metadata(user)
    slug = kernel_id.split("/", 1)[1]
    max_sec = max(60, int(getattr(args, "max_minutes", 45) * 60))
    t_start = time.time()
    consec_errs = 0
    print(f"[WATCH] Polling {kernel_id} every {args.interval}s (max {max_sec//60}m, live dashboard: outputs/{slug}/live_status.html)...", flush=True)
    while True:
        try:
            status_str, fail_msg = get_status(api, kernel_id)
            pct, stage, recent = fetch_live_progress(api, kernel_id, timeout_sec=5.0)
            payload = write_live_dashboard(slug, kernel_id, status_str, pct, stage, recent)
            consec_errs = 0
            ts = time.strftime("%H:%M:%S")
            print(f"  [{ts}] [{payload['bar']}] {payload['pct']:3d}%/100% | {status_str} | {payload['stage']}", flush=True)
            if "complete" in status_str or "error" in status_str or "cancel" in status_str:
                if fail_msg:
                    print(f"[ERROR] Failure message: {fail_msg}", flush=True)
                break
        except Exception as e:
            consec_errs += 1
            ts = time.strftime("%H:%M:%S")
            print(f"  [{ts}] [WARN] transient poll error ({consec_errs}): {e}", flush=True)
            if consec_errs >= 8:
                raise RuntimeError(f"Aborting watch after {consec_errs} consecutive poll failures") from e
        if time.time() - t_start > max_sec:
            raise TimeoutError(f"Watch reached --max-minutes={args.max_minutes} limit while Kaggle status was still active.")
        time.sleep(args.interval)
    if "complete" not in status_str:
        raise RuntimeError(f"Kaggle run ended with status={status_str}: {fail_msg}")
    cmd_output(args)


def cmd_backup(args):
    """Save outputs to local backups/<stage>/ and upload/update persistent Kaggle Dataset."""
    api, user = get_api()
    kernel_id = sync_metadata(user)
    slug = kernel_id.split("/", 1)[1]
    src_out = OUT_ROOT / slug
    if not src_out.exists():
        print(f"[ERROR] No downloaded outputs found at {src_out}")
        sys.exit(1)

    stage_name = args.stage.strip()
    stage_dst = BACKUP_ROOT / stage_name
    stage_dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_out, stage_dst, dirs_exist_ok=True)
    print(f"[OK] Local stage backup saved -> {stage_dst}", flush=True)

    # Also build combined dataset folder for Kaggle persistent backup
    KG_DS_ROOT.mkdir(parents=True, exist_ok=True)
    stage_kg = KG_DS_ROOT / stage_name
    if stage_kg.exists():
        shutil.rmtree(stage_kg)
    shutil.copytree(src_out, stage_kg)

    ds_slug = "nis3d-fl-results-backup"
    ds_id = f"{user}/{ds_slug}"
    ds_meta = {
        "title": "NIS3D FL Results Backup",
        "id": ds_id,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (KG_DS_ROOT / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8")

    if args.no_upload:
        print(f"[OK] Prepared local Kaggle dataset folder (skip upload): {KG_DS_ROOT}", flush=True)
        return

    exists = False
    try:
        api.dataset_list_files(ds_id)
        exists = True
    except Exception:
        exists = False

    if exists:
        print(f"[UPLOAD] Updating Kaggle Dataset {ds_id} (stage={stage_name})...", flush=True)
        api.dataset_create_version(
            str(KG_DS_ROOT),
            version_notes=f"Add/update stage backup: {stage_name} ({time.strftime('%Y-%m-%d %H:%M')})",
            quiet=False,
            convert_to_csv=False,
            dir_mode="zip",
        )
    else:
        print(f"[UPLOAD] Creating new Kaggle Dataset {ds_id} (stage={stage_name})...", flush=True)
        api.dataset_create_new(
            str(KG_DS_ROOT),
            public=False,
            quiet=False,
            convert_to_csv=False,
            dir_mode="zip",
        )
    print(f"[OK] Kaggle Dataset backup upload finished: https://www.kaggle.com/datasets/{ds_id}", flush=True)
    for _ in range(24):
        try:
            st = str(api.dataset_status(ds_id)).lower()
            if "ready" in st:
                print(f"[OK] Kaggle Dataset status verified: {st}", flush=True)
                break
        except Exception:
            pass
        time.sleep(5)


def main():
    p = argparse.ArgumentParser(description="Kaggle CLI runner for NIS3D FL")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="Verify .env auth and dataset access")
    sub.add_parser("quota", help="Show live Kaggle weekly GPU quota remaining")

    p_mode = sub.add_parser("set-mode", help="Set notebook MODE cleanly")
    p_mode.add_argument("mode", choices=VALID_MODES)

    p_push = sub.add_parser("push", help="Push notebook and trigger Kaggle GPU run")
    p_push.add_argument("--no-run", action="store_true", help="Quick-save without running")

    sub.add_parser("status", help="Check current Kaggle run status")
    sub.add_parser("progress", help="Show 0-100%% live progress & update live_status.html")
    sub.add_parser("output", help="Download all outputs and logs")

    p_watch = sub.add_parser("watch", help="Wait with live 0-100%% progress, then download outputs")
    p_watch.add_argument("--interval", type=int, default=20, help="Poll interval seconds")
    p_watch.add_argument("--max-minutes", type=int, default=45, help="Hard watchdog timeout in minutes")

    p_bak = sub.add_parser("backup", help="Save stage backup locally + upload to Kaggle Dataset")
    p_bak.add_argument("--stage", required=True, help="Stage name, e.g. stage1_centralized")
    p_bak.add_argument("--no-upload", action="store_true", help="Local backup only")

    args = p.parse_args()
    dispatch = {
        "check": cmd_check,
        "quota": cmd_quota,
        "set-mode": cmd_set_mode,
        "push": cmd_push,
        "status": cmd_status,
        "progress": cmd_progress,
        "output": cmd_output,
        "watch": cmd_watch,
        "backup": cmd_backup,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
