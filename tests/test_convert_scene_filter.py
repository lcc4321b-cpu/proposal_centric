from __future__ import annotations

import io
import tarfile
from pathlib import Path

from scripts.convert_nuscenes_to_proposal_yolo import filter_scenes_by_name, resolve_image_size
from scripts.convert_nuscenes_to_proposal_yolo import DatasetAssetResolver
from pcor.archive_utils import format_archive_uri


def test_filter_scenes_by_name_keeps_only_allowlisted_scenes() -> None:
    scenes = [
        {"name": "scene-0001"},
        {"name": "scene-0894"},
        {"name": "scene-1110"},
    ]
    split_by_scene = {
        "scene-0001": "train",
        "scene-0894": "train",
        "scene-1110": "val",
    }

    filtered_scenes, filtered_splits = filter_scenes_by_name(
        scenes=scenes,
        split_by_scene=split_by_scene,
        allowed_names={"scene-0894", "scene-1110"},
    )

    assert [scene["name"] for scene in filtered_scenes] == ["scene-0894", "scene-1110"]
    assert filtered_splits == {
        "scene-0894": "train",
        "scene-1110": "val",
    }


class _FailResolver:
    def open_image(self, member: str, image_cls):
        raise AssertionError(f"open_image should not be called for {member}")


def test_resolve_image_size_prefers_sample_data_dimensions() -> None:
    sample_data = {
        "filename": "samples/CAM_FRONT/example.jpg",
        "width": 1600,
        "height": 900,
    }

    image_w, image_h = resolve_image_size(sample_data, asset_resolver=_FailResolver(), image_cls=object())

    assert (image_w, image_h) == (1600, 900)


def test_flush_image_exports_streams_archive_members(tmp_path: Path) -> None:
    archive_path = tmp_path / "blob.tgz"
    with tarfile.open(archive_path, "w:gz") as tf:
        payloads = {
            "samples/CAM_FRONT/a.jpg": b"aaa",
            "samples/CAM_FRONT/b.jpg": b"bbb",
        }
        for member_name, data in payloads.items():
            info = tarfile.TarInfo(name=member_name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    resolver = DatasetAssetResolver(root=tmp_path, archives=[archive_path], archives_only=True)
    out_a = tmp_path / "out" / "a.jpg"
    out_b = tmp_path / "out" / "b.jpg"
    out_a.parent.mkdir(parents=True, exist_ok=True)
    resolver.queue_image_export(
        "samples/CAM_FRONT/a.jpg",
        out_a,
        copy_image=False,
        resolved_source=format_archive_uri(archive_path, "samples/CAM_FRONT/a.jpg"),
    )
    resolver.queue_image_export(
        "samples/CAM_FRONT/b.jpg",
        out_b,
        copy_image=False,
        resolved_source=format_archive_uri(archive_path, "samples/CAM_FRONT/b.jpg"),
    )

    resolver.flush_image_exports()

    assert out_a.read_bytes() == b"aaa"
    assert out_b.read_bytes() == b"bbb"
