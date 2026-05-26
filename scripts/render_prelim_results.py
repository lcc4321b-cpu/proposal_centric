#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pcor.paths import repo_root, resolve_path


VARIANT_LABELS = {
    "yolo_only": "YOLO-only",
    "yolo_image_refine": "YOLO+Image",
    "yolo_lidar_static": "YOLO+LiDAR static",
    "yolo_temporal_only": "YOLO+Temporal",
    "yolo_lidar_visibility": "YOLO+LiDAR+visibility",
    "yolo_lidar_visibility_temporal": "YOLO+LiDAR+visibility+temporal",
}

BUCKET_ORDER = ["v0_40", "v40_60", "v60_80", "v80_100", "unknown"]
HEAVY_BUCKETS = {"v0_40", "v40_60"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate prelim charts, tables, cases, and summary from eval JSON.")
    ap.add_argument("--eval_json", nargs="+", required=True, help="one or more eval JSON files; later files override duplicate variants")
    ap.add_argument("--frames_json", default="", help="optional per-frame dump from eval_proposals.py --frames_json")
    ap.add_argument("--dataset_smoke_json", default="", help="optional dataset smoke report")
    ap.add_argument("--runs_dir", default="runs_prelim")
    ap.add_argument("--output_dir", default="docs/prelim")
    ap.add_argument("--focus_variants", default="yolo_only,yolo_lidar_static,yolo_lidar_visibility,yolo_lidar_visibility_temporal")
    ap.add_argument("--before_variant", default="yolo_only")
    ap.add_argument("--after_variant", default="yolo_lidar_visibility")
    ap.add_argument("--bucket_metric", choices=["ap50", "recall", "proposal_recall", "precision"], default="recall")
    ap.add_argument("--summary_md", default="", help="defaults to <output_dir>/prelim_summary.md")
    return ap.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def variant_label(name: str) -> str:
    return VARIANT_LABELS.get(name, name)


def merge_eval_payloads(paths: list[Path]) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "sources": [str(p) for p in paths],
        "variants": {},
        "protocol": {},
        "proposal_source": None,
        "frames_evaluated": None,
    }
    for path in paths:
        payload = read_json(path)
        if not merged["protocol"] and isinstance(payload.get("protocol"), dict):
            merged["protocol"] = payload["protocol"]
        if merged["proposal_source"] is None:
            merged["proposal_source"] = payload.get("proposal_source")
        if merged["frames_evaluated"] is None:
            merged["frames_evaluated"] = payload.get("frames_evaluated")
        merged["variants"].update(payload.get("variants", {}))
    return merged


def build_rows(merged: dict[str, Any], focus_variants: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in focus_variants:
        payload = merged["variants"].get(variant)
        if not payload:
            continue
        metrics = payload.get("proposal_metrics", {})
        rows.append(
            {
                "variant": variant,
                "label": variant_label(variant),
                "ap50": float(metrics.get("ap50", 0.0)),
                "recall": float(metrics.get("recall", 0.0)),
                "proposal_recall": float(metrics.get("proposal_recall", 0.0)),
                "precision": float(metrics.get("precision", 0.0)),
                "gt_total": int(metrics.get("gt_total", 0)),
                "proposal_total": int(metrics.get("proposal_total", 0)),
                "matched_gt": int(metrics.get("matched_gt", 0)),
            }
        )
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["variant", "label", "ap50", "recall", "proposal_recall", "precision", "gt_total", "proposal_total", "matched_gt"],
        )
        writer.writeheader()
        writer.writerows(rows)


def format_pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def make_markdown_table(rows: list[dict[str, Any]]) -> str:
    header = "| 变体 | AP50 | Recall | Proposal Recall | Precision | GT | Proposals |\n| --- | --- | --- | --- | --- | --- | --- |"
    body = []
    for row in rows:
        body.append(
            "| "
            + " | ".join(
                [
                    row["label"],
                    format_pct(row["ap50"]),
                    format_pct(row["recall"]),
                    format_pct(row["proposal_recall"]),
                    format_pct(row["precision"]),
                    str(row["gt_total"]),
                    str(row["proposal_total"]),
                ]
            )
            + " |"
        )
    return "\n".join([header] + body)


def plot_overall(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    labels = [row["label"] for row in rows]
    metrics = ["ap50", "recall", "proposal_recall"]
    metric_names = ["AP50", "Recall", "Proposal Recall"]
    x = np.arange(len(labels))
    width = 0.22

    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, metric in enumerate(metrics):
        values = [row[metric] for row in rows]
        ax.bar(x + (idx - 1) * width, values, width=width, label=metric_names[idx])
        for xi, value in zip(x + (idx - 1) * width, values):
            ax.text(xi, value + 0.01, f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    ax.set_ylim(0.0, max(1.0, max(max(row[m] for row in rows) for m in metrics) + 0.12))
    ax.set_ylabel("Score")
    ax.set_title("Proposal-Centric Overall Comparison")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_visibility_buckets(merged: dict[str, Any], focus_variants: list[str], metric: str, path: Path) -> None:
    variants = [v for v in focus_variants if v in merged["variants"]]
    if not variants:
        return

    buckets = []
    seen = set()
    for bucket in BUCKET_ORDER:
        if any(bucket in merged["variants"][variant].get("visibility_buckets", {}) for variant in variants):
            buckets.append(bucket)
            seen.add(bucket)
    for variant in variants:
        for bucket in merged["variants"][variant].get("visibility_buckets", {}):
            if bucket not in seen:
                buckets.append(bucket)
                seen.add(bucket)
    if not buckets:
        return

    x = np.arange(len(buckets))
    width = 0.8 / max(1, len(variants))
    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, variant in enumerate(variants):
        values = []
        for bucket in buckets:
            bucket_payload = merged["variants"][variant].get("visibility_buckets", {}).get(bucket, {})
            values.append(float(bucket_payload.get(metric, 0.0)))
        offset = (idx - (len(variants) - 1) / 2.0) * width
        ax.bar(x + offset, values, width=width, label=variant_label(variant))

    ax.set_xticks(x)
    ax.set_xticklabels(buckets)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel(metric)
    ax.set_title(f"Visibility Bucket {metric}")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def best_heavy_bucket_observation(merged: dict[str, Any], before_variant: str, after_variant: str, metric: str) -> str:
    before = merged["variants"].get(before_variant, {})
    after = merged["variants"].get(after_variant, {})
    if not before or not after:
        return f"未能同时找到 {before_variant} 与 {after_variant}，无法生成重遮挡 bucket 观察。"

    best_bucket = None
    best_delta = None
    for bucket in HEAVY_BUCKETS:
        before_value = float(before.get("visibility_buckets", {}).get(bucket, {}).get(metric, 0.0))
        after_value = float(after.get("visibility_buckets", {}).get(bucket, {}).get(metric, 0.0))
        delta = after_value - before_value
        if best_delta is None or delta > best_delta:
            best_delta = delta
            best_bucket = bucket

    if best_bucket is None or best_delta is None:
        return "当前 eval JSON 中没有可用的重遮挡 bucket 指标。"
    before_value = float(before.get("visibility_buckets", {}).get(best_bucket, {}).get(metric, 0.0))
    after_value = float(after.get("visibility_buckets", {}).get(best_bucket, {}).get(metric, 0.0))
    if best_delta > 0:
        return (
            f"在重遮挡 bucket `{best_bucket}` 上，`{variant_label(after_variant)}` 的 {metric} "
            f"由 {before_value:.3f} 提升到 {after_value:.3f}，出现正向趋势。"
        )
    return (
        f"当前重遮挡 bucket 中尚未看到稳定正增益；最佳 bucket 为 `{best_bucket}`，"
        f"{metric} 从 {before_value:.3f} 变化到 {after_value:.3f}。"
    )


def load_dataset_smoke(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return read_json(path)


def make_dataset_scale_text(smoke: dict[str, Any] | None) -> list[str]:
    if not smoke:
        return ["- mini 数据规模：待服务器运行 `scripts/smoke_pair_dataset.py` 后自动回填。"]
    lines = [
        f"- mini 数据规模：非空 scene {int(smoke.get('total_non_empty_scenes', 0))} 个，pair {int(smoke.get('total_pairs', 0))} 个。",
    ]
    for split_name, payload in (smoke.get("splits") or {}).items():
        scene_stats = payload.get("scene_stats", {})
        probe = payload.get("probe", {})
        lines.append(
            f"- `{split_name}`：scene={int(scene_stats.get('scenes_total', 0))}，"
            f"非空 scene={int(scene_stats.get('non_empty_scenes', 0))}，"
            f"meta={int(scene_stats.get('scenes_with_meta', 0))}，"
            f"visibility={int(scene_stats.get('scenes_with_visibility', 0))}，"
            f"lidar/meta/vis smoke={bool(probe.get('has_lidar')) and bool(probe.get('has_meta')) and bool(probe.get('has_visibility'))}。"
        )
    return lines


def write_summary_markdown(
    path: Path,
    merged: dict[str, Any],
    rows: list[dict[str, Any]],
    smoke: dict[str, Any] | None,
    before_variant: str,
    after_variant: str,
    bucket_metric: str,
    overall_chart: Path,
    visibility_chart: Path,
    success_case: Path,
    failure_case: Path,
) -> None:
    protocol = merged.get("protocol") or {}
    lines = [
        "# 先期成果",
        "",
        "## 当前实验协议",
        f"- 主评测使用 `proposal_source={merged.get('proposal_source')}`，不使用 GT-box oracle 作为主结论。",
        f"- 唯一帧去重：{bool(protocol.get('unique_frames_only', False))}；visibility bucket：{bool(protocol.get('visibility_bucket_enabled', False))}。",
        f"- 当前主对比链路：`{variant_label(before_variant)}` vs `YOLO+LiDAR static` vs `{variant_label(after_variant)}`。",
        "",
        "## mini 数据规模",
        *make_dataset_scale_text(smoke),
        "",
        "## baseline 设置",
        "- YOLO-only：detector/proposal 驱动主评测。",
        "- Proposal head：`freeze_yolo=true`，短轮次 head-only 趋势训练。",
        "- LiDAR static：关闭 visibility gate 与 temporal；LiDAR+visibility：开启 gate；temporal 仅作第二优先级附加结果。",
        "",
        "## 核心结果表",
        make_markdown_table(rows),
        "",
        "## 重遮挡 bucket 观察",
        f"- {best_heavy_bucket_observation(merged, before_variant, after_variant, bucket_metric)}",
        "",
        "## 当前局限与下一步",
        "- 当前数据仍是 mini 规模，结论以趋势验证为主，不作为最终定量结论。",
        "- YOLO 与 proposal head 都只做了短训练，尚未完成更长 schedule、超参扫描与多 seed 复核。",
        "- 下一步优先扩充 scene 数、稳定 visibility bucket 增益，再决定 temporal memory 是否进入主结果页。",
        "",
        "## 产物",
        f"- 总体对比图：![overall]({overall_chart.resolve()})",
        f"- visibility bucket 图：![visibility]({visibility_chart.resolve()})",
    ]
    if success_case.exists():
        lines.append(f"- 成功恢复案例：![success]({success_case.resolve()})")
    if failure_case.exists():
        lines.append(f"- 失败案例：![failure]({failure_case.resolve()})")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def fit_image(image: np.ndarray, target_height: int = 720) -> np.ndarray:
    if image.shape[0] == 0 or image.shape[1] == 0:
        return image
    scale = target_height / float(image.shape[0])
    new_size = (max(1, int(round(image.shape[1] * scale))), target_height)
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)


def resolve_record_xyxy(frame: dict[str, Any], record: dict[str, Any]) -> list[float]:
    xyxy = [float(v) for v in record.get("xyxy", [0, 0, 0, 0])]
    if frame.get("box_space") != "letterbox":
        return xyxy
    letterbox = frame.get("letterbox") or {}
    scale = float(letterbox.get("scale", 1.0))
    pad = letterbox.get("pad", [0.0, 0.0])
    orig_size = letterbox.get("orig_size", [0, 0])
    if len(xyxy) != 4 or len(pad) < 2:
        return xyxy
    x1, y1, x2, y2 = xyxy
    pad_x = float(pad[0])
    pad_y = float(pad[1])
    x1 = (x1 - pad_x) / max(scale, 1e-6)
    x2 = (x2 - pad_x) / max(scale, 1e-6)
    y1 = (y1 - pad_y) / max(scale, 1e-6)
    y2 = (y2 - pad_y) / max(scale, 1e-6)
    if len(orig_size) >= 2:
        w = max(1.0, float(orig_size[0]))
        h = max(1.0, float(orig_size[1]))
        x1 = min(max(0.0, x1), w - 1.0)
        x2 = min(max(0.0, x2), w - 1.0)
        y1 = min(max(0.0, y1), h - 1.0)
        y2 = min(max(0.0, y2), h - 1.0)
    return [x1, y1, x2, y2]


def draw_variant_panel(frame: dict[str, Any], variant: str) -> np.ndarray:
    image_path = frame.get("image_path") or ""
    image = cv2.imread(image_path)
    if image is None:
        image = np.full((720, 960, 3), 245, dtype=np.uint8)
        cv2.putText(image, f"Missing image: {Path(image_path).name}", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 180), 2, cv2.LINE_AA)

    panel = image.copy()
    variant_payload = frame.get("variants", {}).get(variant, {})
    matched = set(int(i) for i in variant_payload.get("matched_gt_indices", []))
    gt_rows = frame.get("gt", [])

    for gt in gt_rows:
        x1, y1, x2, y2 = [int(round(v)) for v in resolve_record_xyxy(frame, gt)]
        bucket = gt.get("visibility_bucket", "unknown")
        idx = int(gt.get("index", -1))
        color = (40, 170, 40) if idx in matched else ((0, 140, 255) if bucket in HEAVY_BUCKETS else (30, 30, 220))
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            panel,
            f"GT{idx} {bucket}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    predictions = list(variant_payload.get("predictions", []))
    predictions.sort(key=lambda row: float(row.get("score", 0.0)), reverse=True)
    shown = [row for row in predictions if float(row.get("score", 0.0)) >= 0.25][:12]
    if not shown:
        shown = predictions[:8]
    for pred in shown:
        x1, y1, x2, y2 = [int(round(v)) for v in resolve_record_xyxy(frame, pred)]
        score = float(pred.get("score", 0.0))
        cv2.rectangle(panel, (x1, y1), (x2, y2), (220, 120, 20), 2)
        cv2.putText(
            panel,
            f"P{int(pred.get('index', -1))} {score:.2f}",
            (x1, min(max(24, y1 + 18), panel.shape[0] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 120, 20),
            1,
            cv2.LINE_AA,
        )

    panel = fit_image(panel, target_height=720)
    metrics = variant_payload.get("metrics", {})
    header = np.full((84, panel.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(header, variant_label(variant), (24, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2, cv2.LINE_AA)
    cv2.putText(
        header,
        f"Recall={float(metrics.get('recall', 0.0)):.3f}  AP-like matched={int(metrics.get('matched_gt', 0))}/{int(metrics.get('gt_total', 0))}",
        (24, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([header, panel])


def select_cases(frames_payload: dict[str, Any], before_variant: str, after_variant: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    frames = frames_payload.get("frames", [])
    best_success = None
    best_success_key = None
    best_success_score = (-1, -1.0)
    best_failure = None
    best_failure_score = (-1, -1.0)

    for frame in frames:
        variants = frame.get("variants", {})
        if before_variant not in variants or after_variant not in variants:
            continue
        heavy_gt = {int(gt.get("index", -1)) for gt in frame.get("gt", []) if gt.get("visibility_bucket") in HEAVY_BUCKETS}
        if not heavy_gt:
            continue

        before_matched = set(int(i) for i in variants[before_variant].get("matched_gt_indices", []))
        after_matched = set(int(i) for i in variants[after_variant].get("matched_gt_indices", []))
        recovered = heavy_gt & after_matched - before_matched
        missed_after = heavy_gt - after_matched
        recall_delta = float(variants[after_variant].get("metrics", {}).get("recall", 0.0)) - float(
            variants[before_variant].get("metrics", {}).get("recall", 0.0)
        )

        success_score = (len(recovered), recall_delta)
        if success_score > best_success_score:
            best_success_score = success_score
            best_success = frame
            best_success_key = frame.get("key")

        failure_score = (len(missed_after), recall_delta)
        if failure_score > best_failure_score and frame.get("key") != best_success_key:
            best_failure_score = failure_score
            best_failure = frame

    return best_success, best_failure


def render_case(frame: dict[str, Any], before_variant: str, after_variant: str, path: Path, title: str) -> None:
    before_panel = draw_variant_panel(frame, before_variant)
    after_panel = draw_variant_panel(frame, after_variant)
    spacer = np.full((before_panel.shape[0], 24, 3), 255, dtype=np.uint8)
    canvas = np.hstack([before_panel, spacer, after_panel])
    title_bar = np.full((72, canvas.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(title_bar, title, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2, cv2.LINE_AA)
    out = np.vstack([title_bar, canvas])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out)


def write_cases_markdown(path: Path, success_frame: dict[str, Any] | None, failure_frame: dict[str, Any] | None, success_img: Path, failure_img: Path) -> None:
    lines = ["# 案例", ""]
    if success_frame is not None and success_img.exists():
        lines.extend(
            [
                "## 成功恢复案例",
                f"- scene: `{success_frame.get('scene_name', 'unknown')}`",
                f"- frame: `{Path(success_frame.get('image_path', '')).name}`",
                f"- 图：![success]({success_img.resolve()})",
                "",
            ]
        )
    if failure_frame is not None and failure_img.exists():
        lines.extend(
            [
                "## 失败案例",
                f"- scene: `{failure_frame.get('scene_name', 'unknown')}`",
                f"- frame: `{Path(failure_frame.get('image_path', '')).name}`",
                f"- 图：![failure]({failure_img.resolve()})",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = repo_root()
    eval_paths = [resolve_path(p, root) for p in args.eval_json]
    merged = merge_eval_payloads(eval_paths)
    focus_variants = [v.strip() for v in args.focus_variants.split(",") if v.strip()]
    rows = build_rows(merged, focus_variants)
    if not rows:
        raise RuntimeError("No focus variants found in the provided eval JSON files.")

    runs_dir = resolve_path(args.runs_dir, root)
    output_dir = resolve_path(args.output_dir, root)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    merged_eval_path = runs_dir / "prelim_eval_merged.json"
    merged_eval_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    csv_path = runs_dir / "prelim_metrics_table.csv"
    write_csv(rows, csv_path)

    overall_chart = output_dir / "overall_metrics.png"
    visibility_chart = output_dir / "visibility_buckets.png"
    plot_overall(rows, overall_chart)
    plot_visibility_buckets(merged, focus_variants, args.bucket_metric, visibility_chart)

    frames_payload = None
    success_case_path = output_dir / "case_success.png"
    failure_case_path = output_dir / "case_failure.png"
    if args.frames_json:
        frames_path = resolve_path(args.frames_json, root)
        if frames_path.exists():
            frames_payload = read_json(frames_path)
            success_frame, failure_frame = select_cases(frames_payload, args.before_variant, args.after_variant)
            if success_frame is not None:
                render_case(
                    success_frame,
                    before_variant=args.before_variant,
                    after_variant=args.after_variant,
                    path=success_case_path,
                    title="成功恢复案例",
                )
            if failure_frame is not None:
                render_case(
                    failure_frame,
                    before_variant=args.before_variant,
                    after_variant=args.after_variant,
                    path=failure_case_path,
                    title="失败案例",
                )
            write_cases_markdown(output_dir / "cases.md", success_frame, failure_frame, success_case_path, failure_case_path)

    summary_md = resolve_path(args.summary_md, root) if args.summary_md else output_dir / "prelim_summary.md"
    smoke = load_dataset_smoke(resolve_path(args.dataset_smoke_json, root) if args.dataset_smoke_json else None)
    write_summary_markdown(
        path=summary_md,
        merged=merged,
        rows=rows,
        smoke=smoke,
        before_variant=args.before_variant,
        after_variant=args.after_variant,
        bucket_metric=args.bucket_metric,
        overall_chart=overall_chart,
        visibility_chart=visibility_chart,
        success_case=success_case_path,
        failure_case=failure_case_path,
    )
    print(
        json.dumps(
            {
                "merged_eval_json": str(merged_eval_path),
                "metrics_csv": str(csv_path),
                "overall_chart": str(overall_chart),
                "visibility_chart": str(visibility_chart),
                "summary_md": str(summary_md),
                "success_case": str(success_case_path) if success_case_path.exists() else None,
                "failure_case": str(failure_case_path) if failure_case_path.exists() else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
