#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pcor.paths import repo_root, resolve_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Append one prelim-results slide to the defense PPT.")
    ap.add_argument("--pptx", default="docs/sitp_pcor_defense.pptx")
    ap.add_argument("--summary_md", default="docs/prelim/prelim_summary.md")
    ap.add_argument("--overall_chart", default="docs/prelim/overall_metrics.png")
    ap.add_argument("--visibility_chart", default="docs/prelim/visibility_buckets.png")
    ap.add_argument("--success_case", default="docs/prelim/case_success.png")
    ap.add_argument("--failure_case", default="docs/prelim/case_failure.png")
    ap.add_argument("--out_pptx", default="docs/prelim/sitp_pcor_defense_prelim.pptx")
    return ap.parse_args()


def require_pptx():
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
    except Exception as exc:
        raise RuntimeError(
            "python-pptx is required to append the prelim slide.\n"
            "Install project deps first, for example:\n"
            "  pip install -r requirements.txt\n"
            f"Original import error: {exc}"
        ) from exc
    return Presentation, Inches, Pt


def extract_summary_lines(path: Path) -> list[str]:
    lines = []
    if not path.exists():
        return ["先运行 render_prelim_results.py 生成 summary markdown。"]
    for raw in path.read_text(encoding="utf-8").splitlines():
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith("- "):
            lines.append(text[2:].strip())
        elif text.startswith("|"):
            continue
        else:
            lines.append(text)
        if len(lines) >= 10:
            break
    return lines or ["先运行 render_prelim_results.py 生成 summary markdown。"]


def add_picture_if_exists(slide, path: Path, left, top, width) -> None:
    if path.exists():
        slide.shapes.add_picture(str(path), left, top, width=width)


def main() -> None:
    args = parse_args()
    Presentation, Inches, Pt = require_pptx()
    root = repo_root()
    pptx_path = resolve_path(args.pptx, root)
    out_path = resolve_path(args.out_pptx, root)
    summary_path = resolve_path(args.summary_md, root)
    overall_chart = resolve_path(args.overall_chart, root)
    visibility_chart = resolve_path(args.visibility_chart, root)
    success_case = resolve_path(args.success_case, root)
    failure_case = resolve_path(args.failure_case, root)

    prs = Presentation(str(pptx_path))
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    title_box = slide.shapes.add_textbox(Inches(0.4), Inches(0.2), Inches(5.5), Inches(0.7))
    title_tf = title_box.text_frame
    title_tf.text = "先期成果"
    title_tf.paragraphs[0].font.size = Pt(26)
    title_tf.paragraphs[0].font.bold = True

    bullet_box = slide.shapes.add_textbox(Inches(0.4), Inches(1.0), Inches(4.4), Inches(5.8))
    bullet_tf = bullet_box.text_frame
    bullet_tf.word_wrap = True
    summary_lines = extract_summary_lines(summary_path)
    bullet_tf.text = summary_lines[0]
    bullet_tf.paragraphs[0].font.size = Pt(15)
    for line in summary_lines[1:]:
        p = bullet_tf.add_paragraph()
        p.text = line
        p.level = 0
        p.font.size = Pt(13)

    add_picture_if_exists(slide, overall_chart, Inches(4.9), Inches(0.9), Inches(4.0))
    add_picture_if_exists(slide, visibility_chart, Inches(9.0), Inches(0.9), Inches(4.0))
    add_picture_if_exists(slide, success_case, Inches(4.9), Inches(4.0), Inches(4.0))
    add_picture_if_exists(slide, failure_case, Inches(9.0), Inches(4.0), Inches(4.0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(str(out_path))


if __name__ == "__main__":
    main()
