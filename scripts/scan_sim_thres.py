#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def run_eval(args: list[str]) -> dict:
    cmd = [sys.executable, str(_ROOT / "scripts" / "eval_proposals.py")] + args
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"eval_proposals failed:\n{p.stderr}")
    # last JSON block
    lines = [ln for ln in p.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("no output from eval_proposals")
    # find last line that starts with '{'
    json_start = None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].lstrip().startswith("{"):
            json_start = i
            break
    if json_start is None:
        raise RuntimeError("could not find JSON output")
    payload = "\n".join(lines[json_start:])
    return json.loads(payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_cfg", required=True)
    ap.add_argument("--joint_cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--yolo_weights", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split", default="val")
    ap.add_argument("--hooks", default="model.15")
    ap.add_argument("--thres", default="0.15,0.25,0.35,0.45", help="comma-separated detector confidence values to scan")
    ap.add_argument("--out_json", default="runs_multimodal/hook_conf_scan.json")
    args = ap.parse_args()

    thresholds = [float(x) for x in args.thres.split(",") if x.strip()]
    hooks = [h.strip() for h in args.hooks.split(",") if h.strip()]

    results = []
    best = {"metric": "best_variant.proposal_metrics.ap50", "value": -1, "hook": None, "det_conf": None, "variant": None}

    for hook in hooks:
        for t in thresholds:
            out = run_eval([
                "--dataset_cfg", args.dataset_cfg,
                "--joint_cfg", args.joint_cfg,
                "--ckpt", args.ckpt,
                "--yolo_weights", args.yolo_weights,
                "--device", args.device,
                "--split", args.split,
                "--hook", hook,
                "--det_conf", str(t),
            ])
            variants = out.get("variants", {})
            best_variant = None
            best_variant_ap50 = -1.0
            for name, payload in variants.items():
                ap50 = float(payload.get("proposal_metrics", {}).get("ap50", 0.0))
                if ap50 > best_variant_ap50:
                    best_variant_ap50 = ap50
                    best_variant = name
            rec = {
                "hook": hook,
                "det_conf": t,
                "best_variant": best_variant,
                "best_variant_ap50": best_variant_ap50,
                "yolo_only_ap50": float(variants.get("yolo_only", {}).get("proposal_metrics", {}).get("ap50", 0.0)),
                "variants": variants,
            }
            results.append(rec)
            if best_variant_ap50 > best["value"]:
                best.update({"value": best_variant_ap50, "hook": hook, "det_conf": t, "variant": best_variant})

    payload = {"best": best, "results": results}
    out_path = _ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
