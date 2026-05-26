#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _ensure_matplotlib():
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan_json", required=True, help="scan grid output json")
    ap.add_argument("--out_png", required=True, help="output png path")
    ap.add_argument("--title", default="Proposal Variants (AP50 vs Detector Confidence)")
    args = ap.parse_args()

    scan_path = Path(args.scan_json)
    if not scan_path.exists():
        raise SystemExit(f"scan json not found: {scan_path}")
    payload = json.loads(scan_path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    if not results:
        raise SystemExit("scan json has no results")

    if not _ensure_matplotlib():
        # Best-effort install for plotting
        import subprocess
        print("[plot] matplotlib not found; installing...", file=sys.stderr)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "matplotlib"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # group by hook
    by_hook: dict[str, list[dict]] = {}
    for r in results:
        by_hook.setdefault(r["hook"], []).append(r)

    out_path = Path(args.out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    for hook, rows in sorted(by_hook.items()):
        rows = sorted(rows, key=lambda x: x["det_conf"])
        th = [r["det_conf"] for r in rows]
        best_variant = [r["best_variant_ap50"] for r in rows]
        yolo_only = [r["yolo_only_ap50"] for r in rows]
        ax.plot(th, best_variant, marker="o", label=f"{hook} best variant")
        ax.plot(th, yolo_only, marker="x", linestyle="--", label=f"{hook} yolo_only")

    ax.set_xlabel("det_conf")
    ax.set_ylabel("AP50")
    ax.set_title(args.title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(str(out_path))


if __name__ == "__main__":
    main()
